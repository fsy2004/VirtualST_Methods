"""Exact graph-supported nonlinear response producer (OPEN_CONSTRUCTION).

Alternative to the occupancy/configuration decoder, not an appended branch.
No material loading, fitting, scientific execution or initialization on import.
Calibration, initialization ancestry and saved predictor transactions are callers'
responsibility. Raw response is the design: gene amplitude is never discarded.
"""
from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from .encoder import EncodedScene, ImageEvidenceEncoder


MODEL_FAMILY = "native_graph_response_v1"
SELF_EDGE_RULE = "canonical_undirected_both_directions_plus_self_once_sorted_v1"


def _finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError("nonfinite graph response " + name)


class _OrderedGather(torch.autograd.Function):
    """Fixed gather whose adjoint sums repeated senders in a fixed order.

    CUDA advanced-index backward otherwise uses floating atomic scatter-add.
    Unique index_copy below has no repeated destinations. The sums stay in
    autograd, so higher derivatives through the finite calibration are retained.
    """
    @staticmethod
    def forward(ctx, values, indices):
        flat = indices.reshape(-1)
        order = torch.argsort(flat, stable=True)
        unique, counts = torch.unique_consecutive(flat[order],return_counts=True)
        ctx.save_for_backward(order,unique)
        ctx.counts = counts.detach().cpu().tolist()
        ctx.input_shape = values.shape
        return values.index_select(0,flat).reshape(*indices.shape,*values.shape[1:])

    @staticmethod
    def backward(ctx, gradient):
        order,unique = ctx.saved_tensors
        flat = gradient.reshape(-1,*ctx.input_shape[1:]).index_select(0,order)
        sums = torch.stack([part.sum(0) for part in flat.split(ctx.counts,dim=0)])
        return gradient.new_zeros(ctx.input_shape).index_copy(0,unique,sums), None


@dataclass(frozen=True)
class GraphResponseOutput:
    raw_response: Tensor             # [N,G], design for finite scalar calibration
    probability: Tensor              # [N,G], full-U normalized spatial shape
    amplitude: Tensor                # [G], sum_U raw_response
    context: EncodedScene


class _ReplayContext:
    # Reusable across retained-graph VJPs; not a single-use generator context.
    def __init__(self, model):
        self.model = model
        self.previous = []

    def __enter__(self):
        self.previous.append(self.model._replaying)
        self.model._replaying = True
        return self

    def __exit__(self, *args):
        self.model._replaying = self.previous.pop()
        return False


class GraphResponseModel(nn.Module):
    """Shared gene/receiver nonlinear messages over every declared graph edge.

    An existing ImageEvidenceEncoder may be supplied by identity (e.g. the actual
    NativeContextModel.encoder); otherwise its public guarded constructor is used.
    This class neither fabricates original-tail ancestry nor qualifies random
    weights. It retains all lawful EncodedScene paths, including second moments.

    Receiver blocks use padded sorted adjacency and evaluate every true edge.
    Padding is explicitly charged, masked before normalization and never sampled.
    Ordinary deterministic tensor contractions/reductions avoid atomic scatter
    accumulation in this producer. Cross-device bitwise equality is not claimed.
    """
    def __init__(self, *, encoder, n_genes, graph_recipe_id, hidden=32,
                 message_rank=8, gene_width=8, gene_chunk=64, receiver_chunk=32,
                 score_bound=8., value_bound=1., query_bound=1., eta_bound=8.,
                 checkpoint_response=True,
                 max_context_values=30_000_000, max_response_values=8_000_000,
                 max_native_values=30_000_000, max_pair_visits=100_000_000,
                 model_family=MODEL_FAMILY, self_edge_rule=SELF_EDGE_RULE,
                 precision_policy="encoder32_context64_v1"):
        super().__init__()
        values = locals().copy()
        for name in ("n_genes", "hidden", "message_rank", "gene_width", "gene_chunk",
                     "receiver_chunk", "max_context_values", "max_response_values",
                     "max_native_values", "max_pair_visits"):
            value = values[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("positive integer graph response " + name + " required")
        if (not isinstance(graph_recipe_id, str) or not graph_recipe_id
                or model_family != MODEL_FAMILY or self_edge_rule != SELF_EDGE_RULE
                or precision_policy != "encoder32_context64_v1"
                or not isinstance(checkpoint_response, bool)):
            raise ValueError("explicit graph identity, family, self-edge and precision policy required")
        if isinstance(score_bound, bool) or not isinstance(score_bound, (int, float)) or not math.isfinite(score_bound) or not 0 < score_bound <= 30:
            raise ValueError("finite score bound in (0,30] required")
        for name in ("value_bound", "query_bound", "eta_bound"):
            value = values[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError("finite positive graph response " + name + " required")
        logit_envelope = eta_bound+2*math.sqrt(message_rank)*value_bound*query_bound
        if not math.isfinite(logit_envelope) or logit_envelope>30:
            raise ValueError("bounded response logit envelope must not exceed 30")
        if isinstance(encoder, ImageEvidenceEncoder):
            self.encoder = encoder
        elif isinstance(encoder, dict):
            self.encoder = ImageEvidenceEncoder(**encoder)
        else:
            raise ValueError("actual ImageEvidenceEncoder or its explicit config required")
        if self.encoder.mode not in ("native_descriptor", "native_prefix"):
            raise ValueError("graph response requires original native evidence mode")
        self.config = {name: copy.deepcopy(value) for name, value in values.items()
                       if name not in ("self", "__class__", "values", "encoder")}
        self.config["encoder"] = copy.deepcopy(self.encoder.config)
        self.n_genes = n_genes
        self.coefficient_count = self.basis_count = 1
        for name in ("gene_chunk", "receiver_chunk", "message_rank", "score_bound",
                     "value_bound", "query_bound", "eta_bound",
                     "checkpoint_response", "max_context_values", "max_response_values",
                     "max_native_values", "max_pair_visits"):
            setattr(self, name, values[name])
        h = self.encoder.hidden
        # Direct references to full/captured summaries plus summary_features are
        # intentional. On real contexts their duplicated moment information is
        # lawful; no field is substituted by a detached/reconstructed surrogate.
        local_width, summary_width = 3*h+3, 8*h+2
        self.gene_embeddings = nn.Parameter(.05*torch.randn(n_genes, gene_width))
        self.response_gate = nn.Parameter(torch.full((n_genes,), .5))
        self.value_map = nn.Linear(local_width, message_rank)
        self.key_map = nn.Linear(local_width, message_rank)
        self.receiver_map = nn.Linear(local_width+summary_width, hidden)
        self.mean_map = nn.Linear(message_rank, hidden, bias=False)
        self.gene_map = nn.Linear(gene_width, hidden, bias=False)
        self.query_map = nn.Linear(hidden, message_rank)
        self.eta_map = nn.Linear(hidden, 1)
        self.score_receiver = nn.Linear(local_width, message_rank)
        self.score_gene = nn.Linear(gene_width, message_rank, bias=False)
        self.edge_gene = nn.Linear(gene_width, 3)
        self.reset_work()

    def refresh_config(self):
        self.config["encoder"] = copy.deepcopy(self.encoder.config)
        return self.config

    def apply_precision_policy(self, device="cpu"):
        self.to(device=device, dtype=torch.float64)
        self.encoder.to(device=device, dtype=torch.float32)
        self.refresh_config()
        return self

    def precision_state(self):
        state = {}
        for name, value in self.state_dict().items():
            expected = torch.float32 if name.startswith("encoder.") else torch.float64
            if value.is_floating_point() and value.dtype != expected:
                raise ValueError("graph response mixed precision role mismatch: " + name)
            state[name] = str(value.dtype)
        return dict(policy=self.config["precision_policy"], state_dtypes=state)

    def reset_work(self):
        self.encoder.reset_work()
        self._replaying = False
        self.work = dict(design_calls=0, topology_builds=0, topology_cpu_edges=0,
                         context_values=0, true_pair_visits=0, padded_pair_visits=0,
                         replay_true_pair_visits=0, replay_padded_pair_visits=0,
                         response_blocks=0, replay_blocks=0, response_checkpoints=0,
                         native_gene_values=0, neighborhood_value_visits=0,
                         replay_neighborhood_value_visits=0)

    def work_snapshot(self):
        return dict(model=copy.deepcopy(self.work), encoder=copy.deepcopy(self.encoder.work),
                    edge_rule=SELF_EDGE_RULE, exact_support=True,
                    derivative="literal_autograd_checkpoint_replay_no_detached_means_or_summaries",
                    pair_unit="one directed edge including self times one gene",
                    padding_charged_separately=True, physical_atoms=False,
                    peak_allocated_bytes="unmeasured", exact_kernel_work="unmeasured")

    def regularization_loss(self):
        # The raw f scale is bounded by response_envelope independently of all
        # learned weights, preventing f->infinity / c->0 ridge escape. Priors
        # beyond this bounded model belong to the consumer, not a hidden loss.
        return self.gene_embeddings.new_zeros(())

    def response_envelope(self):
        """Parameter-independent mathematical bounds, not measured amplitudes.

        A neighborhood mean of bounded values is bounded by the same box.
        The response logit is therefore in [-L,L]. Every positive weighted mean
        f inherits these bounds; no trainable rescaling evades coefficient ridge
        by sending the response to infinity. This restricts the model class.
        """
        limit = self.eta_bound+2*math.sqrt(self.message_rank)*self.query_bound*self.value_bound
        return dict(logit_absolute_bound=limit,
                    raw_response_lower_bound=math.log1p(math.exp(-limit)),
                    raw_response_upper_bound=limit+math.log1p(math.exp(-limit)),
                    amplitude_bound="N times raw response bounds",
                    interpretation="finite model envelope; not output clipping or biological units")

    def _context_view(self, context):
        self.encoder.assert_current(context)
        context.geometry.validate()
        if context.source_kind != "native_index" or context.atom_features is not None:
            raise ValueError("graph response requires statistical native indices, never atoms")
        parameter = self.gene_embeddings
        names = ("unit_features", "native_features", "native_second_moment",
                 "native_geometry_features", "full_summary", "capture_summary", "summary_features")
        fields = {}
        n, h = len(context.native_ids), self.encoder.hidden
        expected = ((n,h), (n,h), (n,h), (n,3), (2*h,), (2*h,), (4*h+2,))
        for name, shape in zip(names, expected):
            value = getattr(context, name)
            if value.shape != shape or value.device != parameter.device:
                raise ValueError("canonical graph response context shape/device mismatch: " + name)
            _finite(name, value)
            fields[name] = value.to(dtype=parameter.dtype)
        return replace(context, **fields)

    def _adjacency(self, context):
        # Only fixed integer geometry is copied to CPU. Learned features and
        # neighbor means remain attached on their original device throughout.
        n = len(context.native_ids)
        rows = [[i] for i in range(n)]
        pairs = context.geometry.edge_index.detach().cpu().t().tolist()
        for i, j in pairs:
            rows[i].append(j)
            rows[j].append(i)
        rows = [sorted(row) for row in rows]
        self.work["topology_builds"] += 1
        self.work["topology_cpu_edges"] += len(pairs)
        return rows

    def _block(self, local, summary, values, keys, receivers, senders, mask, edge_features, first, last):
        # Each actual edge is visited once per gene in this receiver/gene block.
        suffix = "replay_" if self._replaying else ""
        g = last-first
        self.work[suffix+"true_pair_visits"] += int(mask.sum())*g
        self.work[suffix+"padded_pair_visits"] += mask.numel()*g
        self.work["replay_blocks" if self._replaying else "response_blocks"] += 1
        self.work[suffix+"neighborhood_value_visits"] += mask.numel()*self.message_rank
        v = _OrderedGather.apply(values,senders)
        count = mask.sum(-1, keepdim=True).to(v.dtype)
        mean = (v*mask[...,None]).sum(1)/count
        gene = self.gene_embeddings[first:last]
        receiver = self.receiver_map(torch.cat((local[receivers], summary.expand(receivers.numel(),-1)), -1))
        shared_gene = self.gene_map(gene)
        query = self.query_bound*torch.tanh(self.query_map(torch.tanh(receiver[:,None,:]+shared_gene[None,:,:])))
        eta = self.eta_bound*torch.tanh(self.eta_map(torch.tanh(receiver[:,None,:]+self.mean_map(mean)[:,None,:]+shared_gene[None,:,:])).squeeze(-1))
        # A projected finite parameterization admits exactly t=0 and t=1.
        # This is a model gate map, not clipping of responses or gradients.
        _finite("response gate", self.response_gate[first:last])
        gate = self.response_gate[first:last].clamp(0,1)
        interaction = torch.einsum("rgd,rkd->rkg", query, v-mean[:,None,:])/math.sqrt(self.message_rank)
        response = F.softplus(eta[:,None,:]+gate[None,None,:]*interaction)
        score_query = torch.tanh(self.score_receiver(local[receivers])[:,None,:]+self.score_gene(gene)[None,:,:])
        raw_score = (torch.einsum("rgd,rkd->rkg", score_query, _OrderedGather.apply(keys,senders))/math.sqrt(self.message_rank)
                     + torch.einsum("rkd,gd->rkg", edge_features, self.edge_gene(gene)))
        score = self.score_bound*torch.tanh(raw_score)
        # Every row has its true self edge. Mask only padded placeholders.
        maximum = score.masked_fill(~mask[...,None], -torch.inf).amax(1,keepdim=True)
        positive = torch.exp(score-maximum)*mask[...,None]
        result = (positive*response).sum(1)/positive.sum(1)
        _finite("raw positive response", result)
        if bool((result<=0).any()):
            raise FloatingPointError("graph response positivity lost; no output floor/clipping")
        return result

    def native_design(self, context, first=0, last=None):
        """Return raw positive f[N,Gblock], retaining gene-specific amplitude.

        Computes all canonical rows before any consumer query slicing. Consumers
        wanting a one-column per-gene design should use f[...,None], not a
        gene-shared ShapeOutput basis. Each call charges every recomputed pass.
        """
        last = self.n_genes if last is None else last
        if (isinstance(first,bool) or isinstance(last,bool) or not isinstance(first,int)
                or not isinstance(last,int) or not 0<=first<last<=self.n_genes):
            raise ValueError("ordered graph response gene interval outside panel")
        context = self._context_view(context)
        n = len(context.native_ids)
        if n*(last-first)>self.max_native_values:
            raise ValueError("raw graph response output storage cap exceeded")
        rows = self._adjacency(context)
        if sum(map(len,rows))*(last-first)>self.max_pair_visits:
            raise ValueError("exact graph response pair visits exceed declared per-call cap")
        local = torch.cat((context.unit_features, context.native_features,
                           context.native_second_moment, context.native_geometry_features), -1)
        summary = torch.cat((context.full_summary, context.capture_summary, context.summary_features), -1)
        if local.numel()+summary.numel()+2*n*self.message_rank>self.max_context_values:
            raise ValueError("graph response context storage cap exceeded")
        self.work["context_values"] += local.numel()+summary.numel()
        values = self.value_bound*torch.tanh(self.value_map(local))
        keys = self.key_map(local)
        coordinates = context.geometry.unit_coordinates.to(local)
        coordinate_scale = context.geometry.coordinate_scale
        outputs = []
        for start in range(0,n,self.receiver_chunk):
            stop = min(start+self.receiver_chunk,n)
            block_rows = rows[start:stop]
            degree = max(map(len,block_rows))
            r = stop-start
            receivers = torch.arange(start,stop,device=local.device)
            senders = torch.tensor([row+[start+i]*(degree-len(row)) for i,row in enumerate(block_rows)],dtype=torch.long,device=local.device)
            mask = torch.arange(degree,device=local.device)[None,:] < torch.tensor([len(row) for row in block_rows],device=local.device)[:,None]
            delta = (coordinates[senders]-coordinates[receivers,None])/coordinate_scale
            edge_features = torch.cat((delta.tanh(),torch.log1p(delta.square().sum(-1,keepdim=True))),-1)
            blocks = []
            for gene_first in range(first,last,self.gene_chunk):
                gene_last = min(gene_first+self.gene_chunk,last)
                # Conservative live scalar envelope for attention/response and
                # shared receiver/gene states; parameter/encoder memory separate.
                estimate = 12*r*degree*(gene_last-gene_first)+4*r*(gene_last-gene_first)*(self.config["hidden"]+self.message_rank)+4*r*degree*self.message_rank
                if estimate>self.max_response_values:
                    raise ValueError("exact padded receiver/gene activation cap exceeded")
                def compute(local_,summary_,values_,keys_, receivers_=receivers,
                            senders_=senders,mask_=mask,edge_=edge_features,
                            first_=gene_first,last_=gene_last):
                    return self._block(local_,summary_,values_,keys_,receivers_,senders_,mask_,edge_,first_,last_)
                if self.checkpoint_response and torch.is_grad_enabled():
                    self.work["response_checkpoints"] += 1
                    # Full deterministic replay allows honest block work counts;
                    # no early-stop partial recomputation is hidden by counters.
                    with set_checkpoint_early_stop(False):
                        block = checkpoint(compute,local,summary,values,keys,use_reentrant=False,
                                           preserve_rng_state=False,
                                           context_fn=lambda: (nullcontext(),_ReplayContext(self)))
                else:
                    block = compute(local,summary,values,keys)
                blocks.append(block)
            outputs.append(torch.cat(blocks,-1))
        result = torch.cat(outputs,0)
        self.work["design_calls"] += 1
        self.work["native_gene_values"] += result.numel()
        return result

    def shape_from_context(self, context, *, gene_start=0, gene_stop=None):
        raw = self.native_design(context,gene_start,gene_stop)
        amplitude = raw.sum(0)
        _finite("full canonical amplitude",amplitude)
        return GraphResponseOutput(raw,raw/amplitude[None,:],amplitude,context)

    def shapes(self, scene, scaler, *, gene_start=0, gene_stop=None):
        return self.shape_from_context(self.encoder(scene,scaler),gene_start=gene_start,gene_stop=gene_stop)


def model_from_config(config):
    """Guarded constructor; no initialization-ancestry or material shortcuts."""
    return GraphResponseModel(**copy.deepcopy(config))
