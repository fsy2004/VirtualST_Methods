"""Standalone conditional-allocation alternative; UNSELECTED source prototype.

Two unknown auxiliary emissions teach one H activity. All panel outputs retain
native scale. No source posterior, query total or RNA is a prediction input.
"""
from dataclasses import asdict, dataclass
from collections.abc import Mapping
import math
import torch
from torch import nn

from work.research_hub_20261016.d405_joint_teacher_model import (
    HField, TrainingField, FeatureScaler, WholeHEncoder, ModelConfig,
)


@dataclass(frozen=True)
class AllocationConfig:
    representation: int = 8
    parameter_bound: float = 8.
    probability_floor: float = .01
    emission_gap: float = .05
    mean_lower: float = .0001
    mean_upper: float = 10000.
    total_lower: float = .0001
    total_upper: float = 10000.
    free_B: bool = False
    nested_B: bool = False
    residual_parameter_bound: float = 2.

    def validate(self):
        if type(self.representation) is not int or not 1 <= self.representation <= 128:
            raise ValueError('bounded positive representation size')
        for k in ('parameter_bound', 'probability_floor', 'emission_gap', 'mean_lower',
                  'mean_upper', 'total_lower', 'total_upper', 'residual_parameter_bound'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError('positive finite bounds required')
        if not 0 < self.probability_floor < .5 or self.emission_gap >= 1-2*self.probability_floor:
            raise ValueError('ordered interior emission feasibility')
        if (self.mean_lower >= self.mean_upper or self.total_lower >= self.total_upper
                or type(self.free_B) is not bool or type(self.nested_B) is not bool):
            raise ValueError('ordered mean bounds and boolean control')
        if self.free_B and self.nested_B:
            raise ValueError('independent free_B and nested_B are exclusive alternatives')
        if self.residual_parameter_bound > 20.:
            raise ValueError('finite residual coefficient cap <=20 keeps exp bounded')

    def encoder_config(self):
        return ModelConfig(K=self.representation, parameter_bound=self.parameter_bound)


class AllocationPredictor(nn.Module):
    def __init__(self, config, panel, auxiliary, scaler):
        super().__init__()
        config.validate()
        if (len(panel) < 2 or len(set(panel)) != len(panel)
                or any(not isinstance(g, str) or not g for g in panel)
                or len(auxiliary) != 2 or len(set(auxiliary)) != 2 or not set(auxiliary).issubset(panel)):
            raise ValueError('unique full panel and fixed ordered auxiliary gene pair')
        self.config, self.panel, self.auxiliary, self.scaler = config, tuple(panel), tuple(auxiliary), scaler
        self.A = tuple(self.panel.index(g) for g in self.auxiliary)
        self.B = tuple(g for g in range(len(panel)) if g not in self.A)
        self.encoder = WholeHEncoder(config.encoder_config()).to(dtype=torch.float32)
        self.activity_head = nn.Linear(config.representation, 1, dtype=torch.float64)
        self.total_head = nn.Linear(config.representation, 1, dtype=torch.float64)
        self.emission_raw = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.c = (nn.Parameter(torch.ones(len(self.B), 2, dtype=torch.float64))
                  if not config.free_B else None)
        # An optional control must not advance the shared initializer RNG.
        with torch.random.fork_rng(devices=[]):
            self.free_B_head = (nn.Linear(config.representation, len(self.B), dtype=torch.float64)
                                if config.free_B and self.B else None)
            self.nested_B_head = (nn.Linear(config.representation+1, len(self.B), dtype=torch.float64)
                                  if config.nested_B and self.B else None)
            if self.nested_B_head is not None:
                nn.init.zeros_(self.nested_B_head.weight)
                nn.init.zeros_(self.nested_B_head.bias)

    def emissions(self):
        eps, gap = self.config.probability_floor, self.config.emission_gap
        p0 = eps+(1-2*eps-gap)*torch.sigmoid(self.emission_raw[0])
        p1 = p0+gap+(1-eps-p0-gap)*torch.sigmoid(self.emission_raw[1])
        return torch.stack((p0, p1))

    def representation(self, field, target_ids=None):
        if type(field) is not HField:
            raise ValueError('HField only; no counts, totals, masks or source inference')
        return self.encoder(field, self.scaler, target_ids).exp()

    def maps(self, field, target_ids=None):
        f = self.representation(field, target_ids)
        eps = self.config.probability_floor
        a = eps+(1-2*eps)*torch.sigmoid(self.activity_head(f).squeeze(-1))
        d = self.config.total_lower+(self.config.total_upper-self.config.total_lower)*torch.sigmoid(self.total_head(f).squeeze(-1))
        return f, a, d

    def native_from_maps(self, f, a, d):
        p = self.emissions()
        allocation = (1-a)*p[0]+a*p[1]
        aux = torch.stack((d*allocation, d*(1-allocation)), dim=1)
        if self.config.free_B:
            target = (self.config.mean_lower+(self.config.mean_upper-self.config.mean_lower)*torch.sigmoid(self.free_B_head(f))
                      if self.B else f.new_empty((len(f), 0)))
        else:
            target = (1-a[:, None])*self.c[:, 0]+a[:, None]*self.c[:, 1]
            if self.nested_B_head is not None:
                residual = self.nested_B_head(torch.cat((f, a[:, None]), dim=1))
                target = nested_bounded_response(target, residual, self.config.mean_lower, self.config.mean_upper)
        cols = {self.A[j]: aux[:, j] for j in range(2)}
        cols.update({g: target[:, j] for j, g in enumerate(self.B)})
        return torch.stack([cols[g] for g in range(len(self.panel))], dim=1)

    def forward(self, field, target_ids=None):
        return self.native_from_maps(*self.maps(field, target_ids))

    @torch.no_grad()
    def project_(self):
        for name, p in self.named_parameters():
            if name == 'c':
                p.clamp_(self.config.mean_lower, self.config.mean_upper)
            elif name.startswith('nested_B_head.'):
                p.clamp_(-self.config.residual_parameter_bound, self.config.residual_parameter_bound)
            else:
                p.clamp_(-self.config.parameter_bound, self.config.parameter_bound)


def nested_bounded_response(base, residual, lower, upper):
    """Smooth rational odds tilt, exact zero-residual containment.

    x/[x+(1-x)exp(-r)]-x equals
    x*(1-x)*[-expm1(-r)]/[x+(1-x)exp(-r)]. The latter is exactly zero at
    r=0 without branching away its NONZERO interior residual derivative.
    Endpoints stay fixed; no logit(0), logit(1), or prediction clipping.
    """
    x = (base-lower)/(upper-lower)
    exponential = torch.exp(-residual)
    denominator = x+(1-x)*exponential
    difference = x*(1-x)*(-torch.expm1(-residual))/denominator
    return base+(upper-lower)*difference


def prediction_state(predictor, ancestry):
    if not isinstance(ancestry, Mapping) or not ancestry:
        raise ValueError('explicit fitting/selection ancestry required')
    return dict(schema='d405.allocation.predictor.v039', config=asdict(predictor.config),
                panel=list(predictor.panel), auxiliary=list(predictor.auxiliary),
                feature_identity=predictor.scaler.feature_identity,
                scaler_mean=predictor.scaler.mean.detach().cpu().clone(),
                scaler_scale=predictor.scaler.scale.detach().cpu().clone(),
                scaler_fitting_field_ids=list(predictor.scaler.fitting_field_ids), ancestry=dict(ancestry),
                predictor_tensors={k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()})


def predictor_from_state(state):
    keys = {'schema', 'config', 'panel', 'auxiliary', 'feature_identity', 'scaler_mean',
            'scaler_scale', 'scaler_fitting_field_ids', 'ancestry', 'predictor_tensors'}
    if not isinstance(state, Mapping) or set(state) != keys or state['schema'] != 'd405.allocation.predictor.v039':
        raise ValueError('strict prediction-only artifact schema')
    if not isinstance(state['ancestry'], Mapping) or not state['ancestry']:
        raise ValueError('fitting ancestry missing')
    scaler = FeatureScaler(state['scaler_mean'].clone(), state['scaler_scale'].clone(), state['feature_identity'], tuple(state['scaler_fitting_field_ids']))
    if (scaler.mean.dtype != torch.float32 or scaler.scale.dtype != torch.float32
            or scaler.mean.shape != (768,) or scaler.scale.shape != (768,)
            or not bool(torch.isfinite(scaler.mean).all()) or not bool(torch.isfinite(scaler.scale).all())
            or not bool((scaler.scale > 0).all()) or not scaler.feature_identity or not scaler.fitting_field_ids):
        raise ValueError('invalid frozen preprocessing')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        predictor = AllocationPredictor(AllocationConfig(**state['config']), state['panel'], state['auxiliary'], scaler)
    tensors = state['predictor_tensors']
    if not isinstance(tensors, Mapping) or set(tensors) != set(predictor.state_dict()):
        raise ValueError('tensor key closure mismatch')
    for name, target in predictor.state_dict().items():
        x = tensors[name]
        c = predictor.config
        bound = c.residual_parameter_bound if name.startswith('nested_B_head.') else c.parameter_bound
        lower, upper = (c.mean_lower, c.mean_upper) if name == 'c' else (-bound, bound)
        if (type(x) is not torch.Tensor or x.dtype != target.dtype or x.shape != target.shape
                or x.device.type != 'cpu' or not bool(torch.isfinite(x).all())
                or not bool(((x >= lower) & (x <= upper)).all())):
            raise ValueError('invalid saved tensor '+name)
    predictor.load_state_dict(tensors, strict=True)
    return predictor.eval()


@torch.no_grad()
def predict_from_state(state, h_field, target_ids=None):
    return predictor_from_state(state)(h_field, target_ids)
