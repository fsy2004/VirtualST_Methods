"""UNSELECTED standalone overlapping conditional-allocation whole predictor.

Enumerates all 2**P configurations, P<=6. No query counts, total, source ID,
posterior or programme labels. E0 descriptors are not cells.
"""
from dataclasses import asdict, dataclass
from collections.abc import Mapping
import itertools
import math
import torch
from torch import nn

from work.research_hub_20261016.d405_joint_teacher_model import (
    HField, TrainingField, FeatureScaler, WholeHEncoder, ModelConfig,
)


@dataclass(frozen=True)
class OverlapConfig:
    programmes: int = 2
    representation: int = 8
    gene_block: int = 32
    parameter_bound: float = 8.
    potential_bound: float = 4.
    auxiliary_bound: float = 4.
    b_bound: float = 10.
    w_bound: float = 1.
    total_lower: float = .0001
    total_upper: float = 10000.
    edge_zero: bool = False
    free_flat: bool = False
    flat_prior: bool = True
    residual_bound: float = 4.

    def validate(self):
        for name, cap in (('programmes', 6), ('representation', 128), ('gene_block', 10000)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= cap:
                raise ValueError('finite positive architecture cap exceeded: '+name)
        for name in ('parameter_bound', 'potential_bound', 'auxiliary_bound', 'b_bound',
                     'w_bound', 'total_lower', 'total_upper', 'residual_bound'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('positive finite model bounds')
        if self.total_lower >= self.total_upper:
            raise ValueError('ordered positive total bounds')
        for name in ('edge_zero', 'free_flat', 'flat_prior'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('boolean control required')
        if (self.b_bound+self.programmes*self.w_bound+self.residual_bound > 100
                or self.auxiliary_bound*(self.programmes+1)+self.residual_bound > 100
                or self.potential_bound*(2*self.programmes-1)+2*self.residual_bound > 100):
            raise ValueError('finite natural-rate/energy prototype range exceeded')

    def encoder_config(self):
        return ModelConfig(K=self.representation, parameter_bound=self.parameter_bound)


class OverlapPredictor(nn.Module):
    def __init__(self, config, panel, auxiliary, scaler):
        super().__init__()
        config.validate()
        if (len(panel) < 2 or len(set(panel)) != len(panel) or any(not isinstance(g, str) or not g for g in panel)
                or len(auxiliary) < 2 or len(set(auxiliary)) != len(auxiliary) or not set(auxiliary).issubset(panel)):
            raise ValueError('unique full panel and fixed ordered auxiliary block >=2')
        self.config, self.panel, self.auxiliary, self.scaler = config, tuple(panel), tuple(auxiliary), scaler
        self.A = tuple(self.panel.index(g) for g in auxiliary)
        self.B = tuple(g for g in range(len(panel)) if g not in self.A)
        P, R, K = config.programmes, config.representation, 2**config.programmes
        z = torch.tensor(list(itertools.product((0., 1.), repeat=P)), dtype=torch.float64)
        self.register_buffer('configurations', z)
        self.register_buffer('edge_statistics', z[:, :-1]*z[:, 1:])
        self.encoder = WholeHEncoder(config.encoder_config()).to(dtype=torch.float32)
        self.node_head = nn.Linear(R, P, dtype=torch.float64)
        self.edge_head = nn.Linear(R, P-1, dtype=torch.float64) if P > 1 and not config.edge_zero else None
        self.total_head = nn.Linear(R, 1, dtype=torch.float64)
        # Auxiliary row0 is identically zero: reference softmax shift gauge.
        self.v = nn.Parameter(torch.zeros(len(self.A)-1, dtype=torch.float64))
        self.U = nn.Parameter(torch.zeros(len(self.A)-1, P, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(len(self.B), dtype=torch.float64))
        self.W = nn.Parameter(torch.zeros(len(self.B), P, dtype=torch.float64))
        self.flat_auxiliary = (nn.Parameter(torch.zeros(K, len(self.A)-1, dtype=torch.float64)) if config.free_flat else None)
        self.flat_lograte = (nn.Parameter(torch.zeros(K, len(self.B), dtype=torch.float64)) if config.free_flat else None)
        # Retain tree energy route; add arbitrary per-state affine H energies.
        # Reference configuration0 energy residual is fixed0 (softmax gauge).
        with torch.random.fork_rng(devices=[]):
            self.flat_gate = nn.Linear(R, K-1, dtype=torch.float64) if config.free_flat and config.flat_prior else None
            if self.flat_gate is not None:
                nn.init.zeros_(self.flat_gate.weight)
                nn.init.zeros_(self.flat_gate.bias)

    def maps(self, field, target_ids=None):
        if type(field) is not HField:
            raise ValueError('prediction accepts full HField only')
        f = self.encoder(field, self.scaler, target_ids).exp()
        B = self.config.potential_bound
        eta = B*torch.tanh(self.node_head(f)/B)
        J = (B*torch.tanh(self.edge_head(f)/B) if self.edge_head is not None
             else f.new_zeros((len(f), self.config.programmes-1)))
        energy = eta@self.configurations.T+J@self.edge_statistics.T
        if self.flat_gate is not None:
            energy = energy+torch.cat((f.new_zeros((len(f), 1)), self.flat_gate(f)), dim=1)
        logprior = torch.log_softmax(energy, dim=1)
        d = self.config.total_lower+(self.config.total_upper-self.config.total_lower)*torch.sigmoid(self.total_head(f).squeeze(-1))
        return f, logprior, d

    def auxiliary_logprob(self):
        logits = self.v[None, :]+self.configurations@self.U.T
        if self.flat_auxiliary is not None:
            logits = logits+self.flat_auxiliary
        logits = torch.cat((logits.new_zeros((len(logits), 1)), logits), dim=1)
        return torch.log_softmax(logits, dim=1)

    def state_logrates(self, begin=0, stop=None):
        stop = len(self.B) if stop is None else stop
        rate = self.b[None, begin:stop]+self.configurations@self.W[begin:stop].T
        if self.flat_lograte is not None:
            rate = rate+self.flat_lograte[:, begin:stop]
        return rate

    def native_from_maps(self, f, logprior, d):
        probability = logprior.exp()
        aux = d[:, None]*(probability@self.auxiliary_logprob().exp())
        pieces = []
        for g in range(0, len(self.B), self.config.gene_block):
            # Exact enumeration is equivalent to exp[b+A(eta+W,J)-A(eta,J)]
            # in structured mode; free_flat also uses the same state integral.
            pieces.append(probability@self.state_logrates(g, g+self.config.gene_block).exp())
        target = torch.cat(pieces, dim=1) if pieces else f.new_empty((len(f), 0))
        cols = {g: aux[:, j] for j, g in enumerate(self.A)}
        cols.update({g: target[:, j] for j, g in enumerate(self.B)})
        return torch.stack([cols[g] for g in range(len(self.panel))], dim=1)

    def forward(self, field, target_ids=None):
        return self.native_from_maps(*self.maps(field, target_ids))

    def bound_for(self, name):
        c = self.config
        if name in ('v', 'U'):
            return c.auxiliary_bound
        if name == 'b':
            return c.b_bound
        if name == 'W':
            return c.w_bound
        if name.startswith('flat_'):
            return c.residual_bound
        return c.parameter_bound

    @torch.no_grad()
    def project_(self):
        for name, p in self.named_parameters():
            p.clamp_(-self.bound_for(name), self.bound_for(name))

    def extra_flat_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters() if name.startswith('flat_'))


def prediction_state(predictor, ancestry):
    if not isinstance(ancestry, Mapping) or not ancestry:
        raise ValueError('fitting/selection ancestry required')
    return dict(schema='d405.overlap.predictor.v039', config=asdict(predictor.config),
                panel=list(predictor.panel), auxiliary=list(predictor.auxiliary),
                configuration_order='lexicographic binary tuples, leftmost bit slowest', reference_auxiliary_row=0,
                feature_identity=predictor.scaler.feature_identity,
                scaler_mean=predictor.scaler.mean.detach().cpu().clone(), scaler_scale=predictor.scaler.scale.detach().cpu().clone(),
                scaler_fitting_field_ids=list(predictor.scaler.fitting_field_ids), ancestry=dict(ancestry),
                predictor_tensors={k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()})


def predictor_from_state(state):
    keys = {'schema', 'config', 'panel', 'auxiliary', 'configuration_order', 'reference_auxiliary_row', 'feature_identity',
            'scaler_mean', 'scaler_scale', 'scaler_fitting_field_ids', 'ancestry', 'predictor_tensors'}
    if not isinstance(state, Mapping) or set(state) != keys or state['schema'] != 'd405.overlap.predictor.v039':
        raise ValueError('strict prediction-only schema')
    if (state['configuration_order'] != 'lexicographic binary tuples, leftmost bit slowest'
            or state['reference_auxiliary_row'] != 0 or not isinstance(state['ancestry'], Mapping) or not state['ancestry']):
        raise ValueError('configuration/gauge/ancestry contract')
    scaler = FeatureScaler(state['scaler_mean'].clone(), state['scaler_scale'].clone(), state['feature_identity'], tuple(state['scaler_fitting_field_ids']))
    if (scaler.mean.dtype != torch.float32 or scaler.scale.dtype != torch.float32
            or scaler.mean.shape != (768,) or scaler.scale.shape != (768,)
            or not bool(torch.isfinite(scaler.mean).all()) or not bool(torch.isfinite(scaler.scale).all())
            or not bool((scaler.scale > 0).all()) or not scaler.feature_identity or not scaler.fitting_field_ids):
        raise ValueError('invalid frozen scaler')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = OverlapPredictor(OverlapConfig(**state['config']), state['panel'], state['auxiliary'], scaler)
    tensors = state['predictor_tensors']
    if not isinstance(tensors, Mapping) or set(tensors) != set(model.state_dict()):
        raise ValueError('tensor key closure differs')
    parameters = dict(model.named_parameters())
    for name, target in model.state_dict().items():
        x = tensors[name]
        if (type(x) is not torch.Tensor or x.dtype != target.dtype or x.shape != target.shape
                or x.device.type != 'cpu' or not bool(torch.isfinite(x).all())):
            raise ValueError('saved tensor shape/dtype/finiteness '+name)
        if name in parameters:
            if not bool((x.abs() <= model.bound_for(name)).all()):
                raise ValueError('saved parameter outside bound '+name)
        elif not torch.equal(x, target):
            raise ValueError('saved deterministic configuration changed '+name)
    model.load_state_dict(tensors, strict=True)
    return model.eval()


@torch.no_grad()
def predict_from_state(state, h_field, target_ids=None):
    return predictor_from_state(state)(h_field, target_ids)
