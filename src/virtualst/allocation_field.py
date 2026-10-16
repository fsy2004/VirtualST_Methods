"""Conserved, image-only native-count means with shared split contrasts.

Each gene has its own conserved flow: sibling probabilities are a softmax of
log native-support sizes plus shared image-program contrasts. A disjoint H-only
branch predicts the gene's total expected captured count. The flat control uses
the same modules and total architecture, with one softmax over the full support.
Partial observation masks couple total and allocation learning; independently
fitted tree/flat models therefore need not have identical learned totals.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .compiled_circuit import compile_tree
from .feature_identity import feature_identity
from .model import Prediction
from .molecular_field import image_region_tree, _mean_offset, _validate_pairs
from .observation import native_count_score
from .operator_features import FullImageDictionary


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class AllocationFieldOptions:
    programs: int = 4
    hidden_width: int = 24
    fourier_width: int = 32
    bandwidth: float = 1.
    seed: int = 20261016
    steps: int = 80
    learning_rate: float = .002
    weight_decay: float = .0001
    mean_floor: float = 1e-8
    mode: str = 'tree'

    def validate(self):
        for name in ('programs', 'hidden_width', 'steps'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError('positive integer '+name+' required')
        if type(self.fourier_width) is not int or self.fourier_width < 0:
            raise ValueError('nonnegative integer Fourier width required')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63-10000:
            raise ValueError('bounded nonnegative seed required')
        for name in ('bandwidth', 'learning_rate', 'mean_floor'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError('finite positive '+name+' required')
        if (isinstance(self.weight_decay, bool)
                or not isinstance(self.weight_decay, (int, float))
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0):
            raise ValueError('finite nonnegative weight decay required')
        if self.mode not in ('tree', 'flat'):
            raise ValueError('tree or flat allocation mode required')


@dataclass(frozen=True)
class ConservedFlow:
    log_allocation: torch.Tensor  # N,G: unit-sum gene allocation on full support
    node_log_mass: torch.Tensor  # V,G: allocation mass, root log mass is zero
    log_child_probability: torch.Tensor  # V-1,G: normalized among siblings


def conserved_tree_flow(parent, leaf_nodes, child_log_score, *, topology=None):
    """Normalize sibling scores and propagate unit gene mass exactly in log space.

Scores are ordered by child node minus one. This pure differentiable operation
accepts arbitrary valid rooted trees, including a singleton. It has O(VG) work
and storage, with depth/degree batching rather than a loop over individual nodes.
The caller includes its log native-size baseline in ``child_log_score``.
"""
    if topology is None:
        topology = compile_tree(parent, leaf_nodes)
    elif (not torch.equal(topology.parent, parent)
          or not torch.equal(topology.leaf_nodes, leaf_nodes)):
        raise ValueError('allocation topology parent/native leaf ordering differs')
    if (not isinstance(child_log_score, torch.Tensor)
            or child_log_score.device.type != 'cpu'
            or child_log_score.dtype != torch.float64
            or child_log_score.ndim != 2 or child_log_score.shape[1] < 1
            or child_log_score.shape[0] != len(parent)-1
            or not torch.isfinite(child_log_score).all()):
        raise ValueError('finite CPU float64 child-by-gene scores required')
    width = child_log_score.shape[1]
    levels = [child_log_score.new_zeros((1, width))]
    edges = []
    for depth in range(len(topology.nodes_by_depth)-1):
        children, probabilities = [], []
        for bucket in topology.child_buckets[depth]:
            log_probability = child_log_score[bucket.edge_indices].log_softmax(1)
            log_mass = levels[depth][bucket.parent_positions, None, :] + log_probability
            children.append(log_mass.flatten(0, 1))
            probabilities.append(log_probability.flatten(0, 1))
        restore = topology.restore_children[depth]
        levels.append(torch.cat(children, 0)[restore])
        edges.append(torch.cat(probabilities, 0)[restore])
    node_log_mass = torch.cat(levels, 0)[topology.restore_nodes]
    log_child_probability = (torch.cat(edges, 0)[topology.restore_edges]
        if edges else child_log_score.new_empty((0, width)))
    return ConservedFlow(node_log_mass[leaf_nodes], node_log_mass, log_child_probability)


def masked_total_allocation_terms(log_total, log_allocation, observation):
    """Exact masked native score decomposition, with no fabricated missing zeros.

For each gene Q=sum_observed q and S=sum_observed Y, the unnormalized score is
T*Q-S*log(T)-sum_observed Y*log(q). Only fully observed genes have Q=1, so only
they admit a total/allocation separation independent of the predicted shape.
This diagnostic returns per-gene terms; fitting uses native_count_score directly.
"""
    shape = observation.counts.shape
    if (log_allocation.shape != shape or log_total.shape != (shape[1],)
            or observation.observed.shape != shape or observation.observed.dtype != torch.bool
            or log_total.device != log_allocation.device
            or observation.counts.device != log_allocation.device
            or observation.observed.device != log_allocation.device
            or not torch.isfinite(log_total).all() or not torch.isfinite(log_allocation).all()):
        raise ValueError('finite aligned total/allocation/count mask required')
    mask = observation.observed
    selected = observation.counts[mask]
    if not torch.isfinite(selected).all() or torch.any(selected < 0):
        raise ValueError('finite nonnegative selected native counts required')
    safe_counts = torch.zeros_like(log_allocation).masked_scatter(mask, selected)
    allocation = log_allocation.exp()
    q_observed = torch.where(mask, allocation, torch.zeros_like(allocation)).sum(0)
    totals = safe_counts.sum(0)
    total_score = log_total.exp()*q_observed-totals*log_total
    allocation_score = -(safe_counts*log_allocation).sum(0)
    if not torch.isfinite(total_score).all() or not torch.isfinite(allocation_score).all():
        raise FloatingPointError('nonfinite masked mass/allocation score; not clipped')
    return dict(total_score=total_score, allocation_score=allocation_score,
                observed_mass=q_observed, observed_counts=totals,
                complete_genes=mask.all(0))


@dataclass(frozen=True)
class AllocationQueryState:
    case_id: str
    support_ids: tuple[str, ...]
    log_total: torch.Tensor
    log_allocation: torch.Tensor
    program_scores: torch.Tensor
    leaf_program_scores: torch.Tensor
    node_log_mass: torch.Tensor
    log_child_probability: torch.Tensor
    model_id: str


def _pool_regions(hidden, tree):
    topology = tree.topology
    sizes = tree.sizes.to(hidden)
    sums = [None]*len(topology.nodes_by_depth)
    for depth in reversed(range(len(sums))):
        values = hidden.new_zeros((len(topology.nodes_by_depth[depth]), hidden.shape[1]))
        values = values.index_add(0, topology.leaf_positions[depth], hidden[topology.leaf_rows[depth]])
        if depth+1 < len(sums):
            values = values.index_add(0, topology.parent_positions[depth+1], sums[depth+1])
        sums[depth] = values
    return torch.cat(sums, 0)[topology.restore_nodes]/sizes[:, None]


class AllocationField(torch.nn.Module):
    """Complete conserved count-mean estimator; no teacher or joint-count fit.

The K shared coordinates are signed image contrasts, not K nonnegative density
components or biological cell types. Each gene has a separate flow through every
tree split. All native leaves are normalized once, before any gene query.
"""
    schema = 'virtualst-conserved-allocation-field-v1'

    def __init__(self, feature_width, gene_ids, *, assay, support, feature_source,
                 options, fit_case_ids=(), fit_groups=()):
        super().__init__()
        options.validate()
        if (isinstance(gene_ids, (str, bytes)) or not gene_ids
                or any(not isinstance(gene, str) or not gene for gene in gene_ids)
                or len(set(gene_ids)) != len(gene_ids)):
            raise ValueError('unique nonempty trained gene IDs required')
        if not all(isinstance(value, str) and value for value in (assay, support, feature_source)):
            raise ValueError('explicit assay/support/image producer required')
        self.gene_ids = tuple(gene_ids)
        self.assay, self.support, self.feature_source = assay, support, feature_source
        self.options = options
        self.fit_case_ids, self.fit_groups = tuple(fit_case_ids), tuple(fit_groups)
        self.fit_feature_sources, self.report, self.model_id = {}, {}, None
        self.dictionary = FullImageDictionary(feature_width,
            fourier_width=options.fourier_width, bandwidth=options.bandwidth,
            seed=options.seed, dtype=torch.float64)
        d, k = options.hidden_width, options.programs
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options.seed)
            def encoder():
                return torch.nn.Sequential(
                    torch.nn.Linear(self.dictionary.output_width, d, dtype=torch.float64),
                    torch.nn.SiLU(), torch.nn.Linear(d, d, dtype=torch.float64), torch.nn.SiLU())
            # Only fixed dictionary buffers are shared across these two branches.
            self.total_encoder = encoder()
            self.total_readout = torch.nn.Linear(d, len(self.gene_ids), dtype=torch.float64)
            self.allocation_encoder = encoder()
            self.split_program = torch.nn.Sequential(
                torch.nn.Linear(2*d+2, d, dtype=torch.float64), torch.nn.SiLU(),
                torch.nn.Linear(d, k, bias=False, dtype=torch.float64))
            self.gene_contrasts = torch.nn.Parameter(.05*torch.randn(len(self.gene_ids), k,
                                                                    dtype=torch.float64))
        self.register_buffer('offset', torch.zeros(len(self.gene_ids), dtype=torch.float64))
        with torch.no_grad():
            self.total_readout.weight.zero_()
            self.total_readout.bias.zero_()
            # Asymmetric V and zero final program projection avoid a zero-zero
            # bilinear stationary point while giving an exact uniform start.
            self.split_program[-1].weight.zero_()
        self._gene_index = {gene: index for index, gene in enumerate(self.gene_ids)}

    @classmethod
    def _initialized(cls, pairs, options):
        first, observation = pairs[0]
        model = cls(first.features.shape[1], observation.gene_ids,
            assay=first.assay, support=first.support, feature_source=feature_identity(first),
            options=options, fit_case_ids=tuple(image.case_id for image, _ in pairs),
            fit_groups=tuple(sorted({image.source_group for image, _ in pairs})))
        model.dictionary.fit(tuple(image for image, _ in pairs))
        model.fit_feature_sources = {image.case_id: image.feature_source for image, _ in pairs}
        with torch.no_grad():
            model.offset.copy_(_mean_offset(pairs, options.mean_floor))
        return model

    def _field(self, phi, tree):
        n = len(phi)
        log_total = math.log(n)+self.offset+self.total_readout(self.total_encoder(phi.mean(0)))
        hidden = self.allocation_encoder(phi)
        pooled = _pool_regions(hidden, tree)
        if self.options.mode == 'tree':
            sizes = tree.sizes.to(hidden)
            if len(tree.parent) > 1:
                parent = tree.parent[1:]
                ratios = torch.stack(((sizes[1:]/sizes[parent]).log(), (sizes[1:]/n).log()), 1)
                programs = self.split_program(torch.cat((pooled[1:], pooled[parent], ratios), 1))
                child_scores = sizes[1:, None].log()+programs@self.gene_contrasts.T
            else:
                programs = hidden.new_empty((0, self.options.programs))
                child_scores = hidden.new_empty((0, len(self.gene_ids)))
            flow = conserved_tree_flow(tree.parent, tree.leaf_nodes, child_scores, topology=tree.topology)
            log_allocation = flow.log_allocation
        else:
            ratios = hidden.new_full((n, 2), -math.log(n))
            programs = self.split_program(torch.cat((hidden, pooled[0].expand_as(hidden), ratios), 1))
            log_allocation = (programs@self.gene_contrasts.T).log_softmax(0)
            # The flat control has one root and N native leaves. A singleton
            # shares its root/leaf and therefore has no child probability.
            nodes = torch.cat((hidden.new_zeros((1, len(self.gene_ids))), log_allocation), 0) if n > 1 else log_allocation
            flow = ConservedFlow(log_allocation, nodes,
                log_allocation if n > 1 else hidden.new_empty((0, len(self.gene_ids))))
        log_mean = log_total[None, :]+log_allocation
        mean = log_mean.exp()
        if (not torch.isfinite(log_total).all() or not torch.isfinite(log_total.exp()).all()
                or torch.any(log_total.exp() <= 0) or not torch.isfinite(log_mean).all()
                or not torch.isfinite(mean).all() or torch.any(mean <= 0)):
            raise FloatingPointError('nonfinite/nonpositive H-only total or count mean; not clipped')
        return log_total, flow, programs, log_mean

    def _prepare(self, pairs):
        return tuple((image, observation, self.dictionary(image).detach(), image_region_tree(image))
                     for image, observation in pairs)

    @classmethod
    def fit(cls, training_cases, *, options=None, guard=None):
        options = options or AllocationFieldOptions()
        options.validate()
        pairs = _validate_pairs(training_cases)
        if guard is not None:
            guard()
        model = cls._initialized(pairs, options)
        prepared = model._prepare(pairs)
        groups = Counter(image.source_group for image, _ in pairs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate,
                                     weight_decay=options.weight_decay)
        history, start = [], time.perf_counter()
        for step in range(options.steps):
            if guard is not None:
                guard()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for image, observation, phi, tree in prepared:
                if guard is not None:
                    guard()
                log_mean = model._field(phi, tree)[3]
                score = native_count_score(log_mean, observation)
                losses.append(score/(len(groups)*groups[image.source_group]))
            objective = torch.stack(losses).sum()
            if not torch.isfinite(objective):
                raise FloatingPointError('nonfinite allocation fitting objective; no clipping/retry')
            objective.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()):
                raise FloatingPointError('nonfinite allocation fitting gradient')
            optimizer.step()
            history.append(dict(step=step+1, objective_before_update=float(objective.detach())))
            if guard is not None:
                guard()
        trace = dict(steps=options.steps, seconds=time.perf_counter()-start, history=history,
            objective='unchanged masked raw native Poisson mean score',
            weighting='equal sources, equal sections within source, equal observed cells within section')
        model._seal(dict(kind='H-only conserved native-count mean', mode=options.mode,
            training=trace, teaching=False, teacher_folds=[], joint_term=False, soft_targets=False,
            native_target='assay captured-count mean on declared supports',
            total='N * fitting-only per-gene mean offset * exp(global H-only readout)',
            total_allocation_parameters='disjoint trainable branches; shared fixed image dictionary',
            partial_mask='native marginal score couples total and observed allocation mass',
            graph_regions='H-only graph-BFS computational regions, not physical segmentation',
            source_exclusion='not applicable: no teacher; all declared fitting sources train this estimator',
            source_independence='declared groups; unknown patient aliases remain unknown',
            efficacy='unmeasured'))
        return model

    def configuration(self):
        return dict(schema=self.schema, feature_width=self.dictionary.feature_width,
            gene_ids=list(self.gene_ids), assay=self.assay, support=self.support,
            feature_source=self.feature_source, options=asdict(self.options),
            dictionary=self.dictionary.configuration(), fit_case_ids=list(self.fit_case_ids),
            fit_groups=list(self.fit_groups), fit_feature_sources=self.fit_feature_sources, report=self.report)

    def _identity(self):
        digest = sha256(_json(self.configuration()).encode())
        for name, tensor in sorted(self.state_dict().items()):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(_json(dict(shape=list(array.shape), dtype=str(array.dtype))).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def _seal(self, report):
        self.report = json.loads(_json(report))
        self.model_id = self._identity()
        self.eval()

    def _fitted(self):
        if (not self.model_id or not self.fit_groups or not self.fit_case_ids
                or self.dictionary.fit_groups != self.fit_groups
                or self.dictionary.fit_case_ids != self.fit_case_ids
                or self._identity() != self.model_id):
            raise ValueError('fit identity/ancestry missing or fitted parameters changed')

    @torch.no_grad()
    def infer(self, image):
        self._fitted()
        image.validate()
        if (image.assay != self.assay or image.support != self.support
                or feature_identity(image) != self.feature_source
                or image.features.device.type != 'cpu' or image.features.dtype != torch.float64):
            raise ValueError('image deployment contract differs')
        tree = image_region_tree(image)
        total, flow, programs, _ = self._field(self.dictionary(image), tree)
        if self.options.mode == 'tree':
            leaf_programs = (programs[tree.leaf_nodes-1] if len(image.support_ids) > 1
                else programs.new_zeros((1, self.options.programs)))
        else:
            leaf_programs = programs
        return AllocationQueryState(image.case_id, image.support_ids, total,
            flow.log_allocation, programs, leaf_programs, flow.node_log_mass,
            flow.log_child_probability, self.model_id)

    @torch.no_grad()
    def query(self, state, gene_queries):
        self._fitted()
        if not isinstance(state, AllocationQueryState) or state.model_id != self.model_id:
            raise ValueError('query state belongs to another fitted model')
        if isinstance(gene_queries, (str, bytes)):
            raise ValueError('explicit ordered gene query sequence required')
        genes = tuple(gene_queries)
        if (not genes or len(set(genes)) != len(genes)
                or any(gene not in self._gene_index for gene in genes)):
            raise ValueError('unique nonempty trained-panel gene queries required')
        n, g = len(state.support_ids), len(self.gene_ids)
        if (not state.case_id or n < 1 or len(set(state.support_ids)) != n
                or state.log_total.shape != (g,) or state.log_allocation.shape != (n, g)
                or state.leaf_program_scores.shape != (n, self.options.programs)
                or not torch.isfinite(state.log_total).all()
                or not torch.isfinite(state.log_allocation).all()
                or not torch.isfinite(state.leaf_program_scores).all()):
            raise ValueError('query state total/native support alignment differs')
        indices = [self._gene_index[gene] for gene in genes]
        log_mean = state.log_total[None, indices]+state.log_allocation[:, indices]
        return Prediction(state.case_id, state.support_ids, genes, log_mean, state.leaf_program_scores,
            dict(model_id=self.model_id, inputs='H-only conserved full-support allocation',
                 assay=self.assay, support=self.support, allocation_mode=self.options.mode,
                 shared_programs=self.options.programs,
                 state='native leaf terminal-split program contrasts; singleton zeros',
                 predicted_total=state.log_total[indices].exp().tolist(),
                 normalization='all native supports per gene; no gene-query renormalization'))

    def predict(self, image, gene_queries):
        return self.query(self.infer(image), gene_queries)

    def save(self, path):
        self._fitted()
        arrays = {name: value.detach().cpu().numpy() for name, value in self.state_dict().items()}
        arrays['metadata_json'] = np.asarray(_json(self.configuration()))
        arrays['model_id'] = np.asarray(self.model_id)
        path = Path(path)
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        return sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_sha256):
        path, limit = Path(path), 64*1024*1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('allocation artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if (len({member.filename for member in members}) != len(members)
                    or sum(member.file_size for member in members) > limit):
                raise ValueError('allocation archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2*1024*1024:
                raise ValueError('allocation metadata limit')
            meta = json.loads(str(saved['metadata_json']))
            if meta['schema'] != cls.schema:
                raise ValueError('unknown allocation schema')
            options = AllocationFieldOptions(**meta['options'])
            model = cls(meta['feature_width'], meta['gene_ids'], options=options,
                **{key: meta[key] for key in ('assay', 'support', 'feature_source', 'fit_case_ids', 'fit_groups')})
            expected = model.state_dict()
            if set(saved.files) != {*expected, 'metadata_json', 'model_id'}:
                raise ValueError('allocation artifact members differ')
            restored = {}
            for name, tensor in expected.items():
                array = saved[name]
                if array.shape != tuple(tensor.shape) or array.dtype != tensor.numpy().dtype:
                    raise ValueError('allocation array shape/dtype differs')
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite allocation artifact')
                restored[name] = torch.from_numpy(array.copy())
            model.load_state_dict(restored)
            model.fit_feature_sources = meta['fit_feature_sources']
            model.dictionary.set_fit_ancestry(meta['fit_groups'], meta['fit_case_ids'])
            if model.dictionary.configuration() != meta['dictionary']:
                raise ValueError('allocation dictionary conventions differ')
            model._seal(meta['report'])
            model._fitted()
            if model.model_id != str(saved['model_id']):
                raise ValueError('allocation content identity differs')
        return model
