"""D405 Transition3-4 bounded binary-programme predictor. UNSELECTED prototype.

Canonical imports only. No data/weights/network access and no scientific run.
Native supports are supplied HField objects; E0 crops are not asserted cells.
"""
from dataclasses import asdict, dataclass
import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from work.research_hub_20261016.d405_joint_teacher_model import (
    HField, TrainingField, FeatureScaler, WholeHEncoder, ModelConfig,
)


@dataclass(frozen=True)
class ProgrammeConfig:
    programmes: int = 4
    representation: int = 8
    gene_block: int = 32
    parameter_bound: float = 8.
    potential_bound: float = 8.
    q_bound: float = 12.
    b_bound: float = 10.
    w_bound: float = 1.
    r_lower: float = .1
    r_upper: float = 100.
    source_shape: float = 3.
    edge_zero: bool = False
    checkpoint_blocks: bool = True

    def validate(self):
        for key in ('programmes', 'representation', 'gene_block'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError('positive integer architecture/block sizes required')
        if self.programmes > 32 or self.representation > 128:
            raise ValueError('finite prototype architecture caps P<=32, f<=128')
        for key in ('parameter_bound', 'potential_bound', 'q_bound', 'b_bound',
                    'w_bound', 'r_lower', 'r_upper', 'source_shape'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError('positive finite model bounds required')
        if self.r_lower >= self.r_upper or self.q_bound < self.potential_bound:
            raise ValueError('ordered dispersion bounds; q box contains prior')
        # A restriction on exact rate RANGE, never clipping an individual rate.
        if self.b_bound + self.programmes*self.w_bound > 100.:
            raise ValueError('declared exact-rate range exceeds prototype cap')
        if type(self.edge_zero) is not bool or type(self.checkpoint_blocks) is not bool:
            raise ValueError('boolean removal/checkpoint flags required')

    def encoder_config(self):
        return ModelConfig(K=self.representation, parameter_bound=self.parameter_bound)


def chain_log_partition(node, edge):
    """Exact log-sum-product; leading axes broadcast, last axis indexes bits.

    Binary states {0,1}; edge p multiplies z_p z_(p+1). No enumeration, no
    max-product and no discarded normalizing offsets.
    """
    if node.ndim < 1 or node.shape[-1] < 1 or edge.shape[-1] != node.shape[-1]-1:
        raise ValueError('binary chain node/edge shape mismatch')
    if node.dtype != torch.float64 or edge.dtype != torch.float64:
        raise ValueError('partition arithmetic requires float64')
    zero, one = torch.zeros_like(node[..., 0]), node[..., 0]
    for p in range(1, node.shape[-1]):
        zero, one = torch.logaddexp(zero, one), node[..., p] + torch.logaddexp(zero, one+edge[..., p-1])
    return torch.logaddexp(zero, one)


def chain_moments(node, edge, create_graph=True):
    """Derivative moments include edges; higher derivatives enable q learning."""
    with torch.enable_grad():
        u = node if node.requires_grad else node.detach().requires_grad_(True)
        v = edge if edge.requires_grad else edge.detach().requires_grad_(True)
        A = chain_log_partition(u, v)
        rho, pair = torch.autograd.grad(A.sum(), (u, v), create_graph=create_graph,
                                        retain_graph=True, allow_unused=True)
        if pair is None:  # P=1, genuine empty edge family
            pair = torch.zeros_like(v)
    return A, rho, pair


def _tilted_mean(node, edge, weights, intercept):
    base = chain_log_partition(node, edge)
    tilted = chain_log_partition(node[:, None, :]+weights[None, :, :], edge[:, None, :])
    return torch.exp(intercept[None, :]+tilted-base[:, None])


def tilted_mean(node, edge, weights, intercept, checkpoint_blocks=True):
    # Each invocation is one gene block. Checkpoint messages rather than retain
    # every n*block*P activation; no empirical memory qualification is implied.
    if checkpoint_blocks and torch.is_grad_enabled() and any(t.requires_grad for t in (node, edge, weights, intercept)):
        return checkpoint(_tilted_mean, node, edge, weights, intercept, use_reentrant=False)
    return _tilted_mean(node, edge, weights, intercept)


class ProgrammePredictor(nn.Module):
    """H-only population mean: independent mean-one T and xi integrated out."""
    def __init__(self, config, panel, scaler):
        super().__init__()
        config.validate()
        if not panel or len(set(panel)) != len(panel) or any(not isinstance(g, str) or not g for g in panel):
            raise ValueError('unique ordered nonempty panel required')
        self.config, self.panel, self.scaler = config, tuple(panel), scaler
        self.encoder = WholeHEncoder(config.encoder_config()).to(dtype=torch.float32)
        self.node_head = nn.Linear(config.representation, config.programmes, dtype=torch.float64)
        self.edge_head = (nn.Linear(config.representation, config.programmes-1, dtype=torch.float64)
                          if config.programmes > 1 and not config.edge_zero else None)
        self.b = nn.Parameter(torch.zeros(len(panel), dtype=torch.float64))
        self.W = nn.Parameter(torch.zeros(len(panel), config.programmes, dtype=torch.float64))

    def prior(self, field, target_ids=None):
        # Full native H geometry and all-key context remain inside the reused
        # encoder even for target subsets. f is a learned simplex restriction.
        f = self.encoder(field, self.scaler, target_ids).exp()
        B = self.config.potential_bound
        node = B*torch.tanh(self.node_head(f)/B)
        edge = (B*torch.tanh(self.edge_head(f)/B) if self.edge_head is not None
                else node.new_zeros((len(node), self.config.programmes-1)))
        return node, edge

    def forward(self, field, target_ids=None):
        if type(field) is not HField:
            raise ValueError('prediction accepts HField only, never TrainingField/RNA')
        node, edge = self.prior(field, target_ids)
        return torch.cat([tilted_mean(node, edge, self.W[g:g+self.config.gene_block],
                                      self.b[g:g+self.config.gene_block], self.config.checkpoint_blocks)
                          for g in range(0, len(self.panel), self.config.gene_block)], dim=1)

    @torch.no_grad()
    def project_(self):
        c = self.config
        for name, p in self.named_parameters():
            bound = c.b_bound if name == 'b' else c.w_bound if name == 'W' else c.parameter_bound
            p.clamp_(-bound, bound)


class LocalDispersion(nn.Module):
    """Training-only learned Gamma inverse dispersion; absent from query state."""
    def __init__(self, config, genes, initial=3.):
        super().__init__()
        if not math.isfinite(initial) or not config.r_lower <= initial <= config.r_upper:
            raise ValueError('dispersion initial value outside declared bounds')
        self.config = config
        self.r = nn.Parameter(torch.full((genes,), initial, dtype=torch.float64))

    @torch.no_grad()
    def project_(self):
        self.r.clamp_(self.config.r_lower, self.config.r_upper)


def prediction_state(predictor, ancestry):
    """No q-tree, source posteriors, dispersion, counts, masks or optimizer."""
    if not isinstance(ancestry, Mapping) or not ancestry:
        raise ValueError('explicit fitted/selection/source ancestry required')
    return dict(schema='d405.programme.predictor.v039', config=asdict(predictor.config),
                panel=list(predictor.panel), feature_identity=predictor.scaler.feature_identity,
                scaler_mean=predictor.scaler.mean.detach().cpu().clone(),
                scaler_scale=predictor.scaler.scale.detach().cpu().clone(),
                scaler_fitting_field_ids=list(predictor.scaler.fitting_field_ids),
                ancestry=dict(ancestry),
                predictor_tensors={k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()})


def predictor_from_state(state):
    allowed = {'schema', 'config', 'panel', 'feature_identity', 'scaler_mean', 'scaler_scale',
               'scaler_fitting_field_ids', 'ancestry', 'predictor_tensors'}
    if not isinstance(state, Mapping) or set(state) != allowed or state['schema'] != 'd405.programme.predictor.v039':
        raise ValueError('strict prediction-only schema')
    if not isinstance(state['ancestry'], Mapping) or not state['ancestry']:
        raise ValueError('missing ancestry')
    scaler = FeatureScaler(state['scaler_mean'].clone(), state['scaler_scale'].clone(),
                           state['feature_identity'], tuple(state['scaler_fitting_field_ids']))
    if (scaler.mean.dtype != torch.float32 or scaler.scale.dtype != torch.float32
            or scaler.mean.shape != (768,) or scaler.scale.shape != (768,)
            or not bool(torch.isfinite(scaler.mean).all()) or not bool(torch.isfinite(scaler.scale).all())
            or not bool((scaler.scale > 0).all()) or not scaler.feature_identity or not scaler.fitting_field_ids):
        raise ValueError('invalid frozen preprocessing')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        predictor = ProgrammePredictor(ProgrammeConfig(**state['config']), state['panel'], scaler)
    tensors = state['predictor_tensors']
    if not isinstance(tensors, Mapping) or set(tensors) != set(predictor.state_dict()):
        raise ValueError('prediction tensor key closure differs')
    for name, target in predictor.state_dict().items():
        x = tensors[name]
        bound = predictor.config.b_bound if name == 'b' else predictor.config.w_bound if name == 'W' else predictor.config.parameter_bound
        if (type(x) is not torch.Tensor or x.dtype != target.dtype or x.shape != target.shape
                or x.device.type != 'cpu' or not bool(torch.isfinite(x).all()) or not bool((x.abs() <= bound).all())):
            raise ValueError('saved tensor dtype/shape/finiteness/bounds mismatch: '+name)
    predictor.load_state_dict(tensors, strict=True)
    return predictor.eval()


@torch.no_grad()
def predict_from_state(state, h_field, target_ids=None):
    return predictor_from_state(state)(h_field, target_ids)
