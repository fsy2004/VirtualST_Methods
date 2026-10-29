"""Family S: complete component formation and canonical captured-total/shape.

Source-only construction. Conditional coefficient fitting lives in profile_fit.
No RNA, target total, scene posterior or file loader enters this model forward.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .evidence import SceneEvidence, EvidenceScaler, SceneGeometry
from .encoder import ImageEvidenceEncoder, EncodedScene, _indices
from ..formation_capture.cooperative import CooperativeFormationCapture
from ..formation_capture.core import _finite, sparse_project


class _FullTableFormation(CooperativeFormationCapture):
    """Reuse full state/field/capture primitives; replace only profile family.

    Per-gene state/configuration softmax is a true S shape gauge. It is not
    applied to the old unnormalized-output model, which remains unchanged.
    """
    def __init__(self, *, n_features, n_genes, n_states, n_channels, hidden,
                 occupancy, interaction_bound, solver, gene_chunk, perturbation):
        super().__init__(n_features, n_genes, n_states, n_channels, hidden,
                         occupancy=occupancy, prior_mode="external",
                         interaction_bound=interaction_bound, solver=solver,
                         gene_chunk=gene_chunk)
        del self.profile_base
        del self.profile_main
        del self.profile_pair
        self.table_logits = nn.Parameter(perturbation * torch.randn(n_states, self.n_configurations, n_genes))

    def reset_work(self):
        super().reset_work()
        self.work.update(full_profile_calls=0,full_profile_values=0)

    def profiles(self):
        sender, receiver = self._positive(self.raw_sender), self._positive(self.raw_receiver)
        self.work["full_profile_calls"] += 1
        self.work["full_profile_values"] += self.table_logits.numel()
        table = self.table_logits.flatten(0, 1).softmax(0).reshape_as(self.table_logits)
        return sender / sender.sum(0, keepdim=True), receiver / receiver.sum(0, keepdim=True), table

    def selected_rates(self,w,*,gene_start,gene_stop,features,areas,edge_index,edge_weight,contact,capture):
        """Exact gene block; full component state/fields and profile gauge remain.

        The per-gene profile normalization has no cross-gene denominator.
        This is computation slicing, not fitting a changed gene panel.
        """
        coeff,profiles=self._coefficients(w,features=features,areas=areas,
            edge_index=edge_index,edge_weight=edge_weight,contact=contact)
        chunks=[]
        for start in range(gene_start,gene_stop,self.gene_chunk):
            stop=min(start+self.gene_chunk,gene_stop)
            chunks.append(sparse_project(capture,coeff@profiles[:,start:stop]))
            self.work["capture_blocks"]+=1
        return torch.cat(chunks,-1)


def _contact(g: SceneGeometry) -> Tensor:
    """Declared immediate contact: row-normalized supplied undirected graph.

    Isolated rows are zero. This operator is formation context, never C0.
    """
    i, j = g.edge_index
    row, col = torch.cat((i, j)), torch.cat((j, i))
    values = torch.cat((g.edge_weight, g.edge_weight))
    degree = g.areas.new_zeros(g.areas.numel()).index_add(0, row, values)
    norm = values / degree[row]
    return torch.sparse_coo_tensor(torch.stack((row, col)), norm,
                                  (g.areas.numel(), g.areas.numel()),
                                  dtype=g.areas.dtype, device=g.areas.device).coalesce()


@dataclass(frozen=True)
class ShapeOutput:
    q: Tensor                    # [L,I,G], canonical spatial probabilities
    mixture: Tensor              # [L]
    basis: Tensor                # [M], sums to covered relative area
    normalization: Tensor        # [L,G], sum of unnormalized captured formation
    context: EncodedScene


class TotalShapeModel(nn.Module):
    """Joint ordered-H -> full component shapes -> global density prototypes.

    Component-major coefficient flattening: j=l*M+m. Coefficients are global
    fitted buffers, not free scene parameters. `generic` is an equally informed
    positive shape alternative, without dormant molecular parameters.
    """
    def __init__(self, *, encoder: dict, n_genes: int, components: int = 4,
                 basis_count: int = 8, total_mode: str = "shared",
                 shape_kind: str = "molecular", n_states: int = 4,
                 n_channels: int = 3, component_width: int = 8,
                 shape_width: int = 64, occupancy: str = "independent",
                 interaction_bound: float = 4., solver: dict | None = None,
                 gene_chunk: int = 128, perturbation: float = .02,
                 positive_floor: float = 1e-8,
                 max_component_atom_values: int = 50_000_000,
                 max_component_native_values: int = 50_000_000):
        super().__init__()
        dims = dict(n_genes=n_genes, components=components, basis_count=basis_count,
                    n_states=n_states, n_channels=n_channels, component_width=component_width,
                    shape_width=shape_width, gene_chunk=gene_chunk,
                    max_component_atom_values=max_component_atom_values,
                    max_component_native_values=max_component_native_values)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in dims.values()):
            raise ValueError("positive finite integer dimensions/caps required")
        if not 1 <= components <= 32 or not 1 <= basis_count <= 128 or components*basis_count > 512:
            raise ValueError("finite S limits: L<=32, M<=128, L*M<=512")
        if n_states < 2 or not 2 <= n_channels <= 8:
            raise ValueError("formation requires S>=2 and 2<=K<=8")
        configuration_count=n_channels+1 if occupancy=="exclusive" else 2**n_channels
        if shape_kind=="molecular" and n_states*configuration_count*n_genes>max_component_atom_values:
            raise ValueError("full response table exceeds explicit shape storage cap")
        if total_mode not in ("shared", "component") or shape_kind not in ("molecular", "generic"):
            raise ValueError("explicit S total/shape modes required")
        if occupancy not in ("independent", "pairwise", "exclusive"):
            raise ValueError("unknown occupancy family")
        if not (math.isfinite(perturbation) and 0 < perturbation <= .5 and math.isfinite(positive_floor) and 0 < positive_floor < 1):
            raise ValueError("declared small nonzero initialization and positive floor required")
        if encoder.get("mode") not in ("ordered_patch", "ordered_tokens"):
            raise ValueError("S requires genuine E1 ordered microdomain evidence")
        self.encoder = ImageEvidenceEncoder(**encoder)
        h = self.encoder.hidden
        self.n_genes, self.components, self.basis_count = n_genes, components, basis_count
        self.total_mode, self.shape_kind, self.n_states = total_mode, shape_kind, n_states
        self.positive_floor = positive_floor
        self.max_component_atom_values = max_component_atom_values
        self.max_component_native_values = max_component_native_values
        self.component_embeddings = nn.Parameter(.2 * torch.randn(components, component_width))
        source_width = 3*h + component_width
        self.state_or_shape = nn.Sequential(nn.Linear(source_width, shape_width), nn.SiLU(),
                                            nn.Linear(shape_width, n_states if shape_kind == "molecular" else n_genes))
        self.mixture_net = (nn.Sequential(nn.Linear(4*h+2, shape_width), nn.SiLU(), nn.Linear(shape_width, components))
                            if components>1 else None)
        self.basis_net = (nn.Sequential(nn.Linear(4*h+2, shape_width), nn.SiLU(), nn.Linear(shape_width, basis_count))
                          if basis_count>1 else None)
        with torch.no_grad():
            last = self.state_or_shape[-1]
            last.weight.uniform_(-perturbation/math.sqrt(shape_width), perturbation/math.sqrt(shape_width))
            last.bias.zero_()
            if shape_kind == "molecular":
                last.bias[0] = math.log(math.expm1(1-positive_floor))
            else:
                last.bias.fill_(math.log(math.expm1(1-positive_floor)))
        if shape_kind == "molecular":
            self.formation = _FullTableFormation(n_features=h, n_genes=n_genes,
                n_states=n_states, n_channels=n_channels, hidden=shape_width,
                occupancy=occupancy, interaction_bound=interaction_bound,
                solver=solver, gene_chunk=gene_chunk, perturbation=perturbation)
        else:
            self.formation = None
        self.coefficient_count = basis_count if total_mode == "shared" else components*basis_count
        self.register_buffer("density_coefficients", torch.zeros(n_genes, self.coefficient_count))
        self.register_buffer("coefficients_ready", torch.tensor(False))
        self.config = dict(encoder=copy.deepcopy(self.encoder.config), **dims,
            total_mode=total_mode, shape_kind=shape_kind, occupancy=occupancy,
            interaction_bound=interaction_bound, solver=copy.deepcopy(solver),
            perturbation=perturbation, positive_floor=positive_floor)
        self.reset_work()

    def reset_work(self):
        self.encoder.reset_work()
        if self.formation is not None:
            self.formation.reset_work()
        self.work = dict(shape_attempts=0, shape_returns=0, component_atom_visits=0,
                         component_native_values=0, contact_edge_visits=0,
                         generic_gene_values=0, source_decoder_values=0, normalization_values=0, mean_calls=0)

    def work_snapshot(self):
        return dict(model=copy.deepcopy(self.work), encoder=copy.deepcopy(self.encoder.work),
                    formation=None if self.formation is None else copy.deepcopy(self.formation.work))

    def shape_from_context(self, context: EncodedScene, *, gene_start:int=0,
                           gene_stop:int|None=None) -> ShapeOutput:
        self.encoder.assert_current(context)
        x = context.require_atoms()
        gene_stop=self.n_genes if gene_stop is None else gene_stop
        if not 0<=gene_start<gene_stop<=self.n_genes:
            raise ValueError("internal gene block outside the saved full panel")
        g, l, n = context.geometry, self.components, gene_stop-gene_start
        if g.source_kind != "microdomain":
            raise ValueError("S source measure requires microdomain geometry")
        a, i = x.shape[0], len(g.native_ids)
        qstates = self.formation.n_configurations*self.n_states if self.formation is not None else self.n_genes
        source_width=3*x.shape[1]+self.component_embeddings.shape[1]
        if l*a*max(qstates, n,source_width,self.state_or_shape[0].out_features) > self.max_component_atom_values or l*i*n > self.max_component_native_values:
            raise ValueError("full component work/storage cap exceeded; no silent component truncation")
        self.work["shape_attempts"] += 1
        self.work["component_atom_visits"] += l*a
        features = torch.cat((x[None].expand(l,-1,-1), context.full_summary[None,None].expand(l,a,-1),
                              self.component_embeddings[:,None].expand(-1,a,-1)), -1)
        output = self.state_or_shape(features)
        self.work["source_decoder_values"]+=output.numel()
        if self.formation is not None:
            density = F.softplus(output[...,0]) + self.positive_floor
            w = torch.cat(((g.areas.log()[None] + density.log())[...,None], output[...,1:]), -1)
            self.work["contact_edge_visits"] += 2*g.edge_index.shape[1]
            raw = self.formation.selected_rates(w,gene_start=gene_start,gene_stop=gene_stop,
                features=x, areas=g.areas, edge_index=g.edge_index,
                edge_weight=g.edge_weight, contact=_contact(g), capture=g.capture)
        else:
            psi = g.areas[None,:,None]*(F.softplus(output[...,gene_start:gene_stop])+self.positive_floor)
            self.work["generic_gene_values"] += psi.numel()
            raw = torch.sparse.mm(g.capture, psi.permute(1,0,2).reshape(a,l*n)).reshape(i,l,n).permute(1,0,2)
        normalization = raw.sum(1)
        _finite("S unnormalized native formation", raw)
        if not bool((raw > 0).all()) or not bool((normalization > 0).all()):
            raise FloatingPointError("S positive formation/normalization lost")
        q = raw/normalization[:,None,:]
        mixture = (self.mixture_net(context.summary_features).softmax(-1)
                   if self.mixture_net is not None else x.new_ones(1))
        basis = g.covered_area*(self.basis_net(context.summary_features).softmax(-1)
                               if self.basis_net is not None else x.new_ones(1))
        for name, value in (("shape",q),("mixture",mixture),("basis",basis)):
            _finite(name,value)
        self.work["component_native_values"] += raw.numel()
        self.work["normalization_values"] += normalization.numel()
        self.work["shape_returns"] += 1
        return ShapeOutput(q,mixture,basis,normalization,context)

    def shapes(self, scene: SceneEvidence, scaler: EvidenceScaler, *, gene_start:int=0,
               gene_stop:int|None=None) -> ShapeOutput:
        if scene.geometry.source_kind != "microdomain":
            raise ValueError("E0 native descriptors cannot be fabricated as S atoms")
        return self.shape_from_context(self.encoder(scene,scaler),gene_start=gene_start,gene_stop=gene_stop)

    def mean_from_shapes(self, shapes: ShapeOutput, coefficients: Tensor | None = None) -> Tensor:
        self.encoder.assert_current(shapes.context)
        c = self.density_coefficients if coefficients is None else coefficients
        if coefficients is None and not bool(self.coefficients_ready):
            raise ValueError("global density coefficients have not been fitted")
        if c.shape != (self.n_genes,self.coefficient_count) or c.dtype!=shapes.q.dtype or c.device!=shapes.q.device or not bool(torch.isfinite(c).all()) or bool((c<0).any()):
            raise ValueError("finite nonnegative global coefficient matrix required")
        self.work["mean_calls"] += 1
        if self.total_mode == "shared":
            total = c@shapes.basis
            mean = (shapes.mixture[:,None,None]*shapes.q).sum(0)*total[None,:]
        else:
            total = torch.einsum("glm,m->lg",c.reshape(self.n_genes,self.components,self.basis_count),shapes.basis)
            mean = (shapes.mixture[:,None,None]*shapes.q*total[:,None,:]).sum(0)
        _finite("S native mean",mean)
        return mean
    def set_coefficients(self, c: Tensor):
        if c.shape != self.density_coefficients.shape or c.dtype != self.density_coefficients.dtype or c.device != self.density_coefficients.device or not bool(torch.isfinite(c).all()) or bool((c<0).any()):
            raise ValueError("saved global coefficient contract mismatch")
        with torch.no_grad():
            self.density_coefficients.copy_(c)
            self.coefficients_ready.fill_(True)

    def forward(self, scene: SceneEvidence, scaler: EvidenceScaler, *, native_ids: tuple[str,...] | None = None,
                gene_indices: Tensor | None = None) -> Tensor:
        shapes = self.shapes(scene,scaler)
        mean = self.mean_from_shapes(shapes)
        rows = _indices(scene.geometry.native_ids,native_ids,mean.device)
        mean = mean[rows]
        if gene_indices is not None:
            if gene_indices.dtype != torch.long or gene_indices.ndim != 1 or gene_indices.device != mean.device or gene_indices.numel()<1 or bool((gene_indices<0).any()) or bool((gene_indices>=self.n_genes).any()) or gene_indices.unique().numel()!=gene_indices.numel():
                raise ValueError("ordered unique saved-panel gene indices required")
            mean = mean[:,gene_indices]
        return mean


def initialize_total_shape(*, seed:int, config:dict, dtype:torch.dtype=torch.float64,
                           device="cpu") -> TotalShapeModel:
    """Explicit reproducible initialization without altering caller RNG state."""
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**63:
        raise ValueError("explicit finite initialization seed required")
    if dtype not in (torch.float32,torch.float64):
        raise ValueError("float32/float64 required")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=TotalShapeModel(**config).to(dtype=dtype,device=device)
    model.initialization_seed=seed
    return model
