"""UNEXECUTED D405 prototype: whole-H simplex and separate native mean A f.

Canonical import: work.research_hub_20261016.d405_joint_teacher_model
No foundation encoder, descriptor extraction, file/data reader or scientific run.
The source-private teacher is training-only; m is NOT the mean of an asserted
unseen-source density. Working MAR: observation is ignorable conditional on the
admitted H/source. Transport of the native conditional mean remains an assumption.
"""
from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import nn


def require_tensor(x, dtype, shape=None):
    if not isinstance(x, torch.Tensor) or x.dtype != dtype or x.device.type != "cpu":
        raise ValueError(f"CPU {dtype} tensor required")
    if shape is not None and tuple(x.shape) != tuple(shape):
        raise ValueError("tensor shape mismatch")


@dataclass(frozen=True)
class HField:
    """Lawful full-field input. No RNA, mask, source ID or teacher attribute.

    positions are recorded coordinates, not physical calibrated distances.
    feature_identity identifies the descriptor recipe; payload_sha256 is supplied
    provenance, not an independent integrity verification by this constructor.
    """
    field_id: str
    support_ids: tuple[str, ...]
    features: torch.Tensor
    positions: torch.Tensor
    feature_identity: str
    payload_sha256: str

    def validate(self, feature_dim=768):
        n = len(self.support_ids)
        if not self.field_id or not self.feature_identity or n < 1 or len(set(self.support_ids)) != n or any(not isinstance(x, str) or not x for x in self.support_ids):
            raise ValueError("nonempty unique H support IDs and identities required")
        if len(self.payload_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.payload_sha256.lower()):
            raise ValueError("explicit feature-payload SHA256 provenance required")
        require_tensor(self.features, torch.float32, (n, feature_dim))
        require_tensor(self.positions, torch.float64, (n, 2))
        if not bool(torch.isfinite(self.features).all()) or not bool(torch.isfinite(self.positions).all()):
            raise ValueError("finite H features/recorded positions required")


@dataclass(frozen=True)
class TrainingField:
    h: HField
    source_id: str
    panel: tuple[str, ...]
    counts: torch.Tensor
    observed: torch.Tensor

    def validate(self):
        self.h.validate()
        if not isinstance(self.source_id, str) or not self.source_id or not self.panel or any(not isinstance(g, str) or not g for g in self.panel) or len(set(self.panel)) != len(self.panel):
            raise ValueError("explicit source isolation ID and unique ordered panel required")
        require_tensor(self.counts, torch.float64, (len(self.h.support_ids), len(self.panel)))
        require_tensor(self.observed, torch.bool, self.counts.shape)
        if self.counts.requires_grad:
            raise ValueError("observed count targets are fixed data, never parameters")
        y = self.counts[self.observed]
        if not bool(torch.isfinite(y).all()) or not bool((y >= 0).all()) or not bool((y == y.floor()).all()):
            raise ValueError("observed entries must be finite nonnegative integer counts")

    @classmethod
    def align_counts(cls, h, source_id, panel, count_support_ids, count_panel, values, observed):
        """Keyed left join preserving ALL H nodes; absent rows/genes NaN/false.

        Supplied observed zeros remain observed. Source count rows outside the H
        field are rejected; gene columns outside the declared panel may exist.
        Unobserved sentinel values are never used in arithmetic or copied as zero.
        """
        h.validate()
        if len(set(count_support_ids)) != len(count_support_ids) or len(set(count_panel)) != len(count_panel):
            raise ValueError("duplicate count row/gene keys")
        require_tensor(values, torch.float64, (len(count_support_ids), len(count_panel)))
        require_tensor(observed, torch.bool, values.shape)
        if not set(count_support_ids).issubset(h.support_ids):
            raise ValueError("count rows outside declared full H field")
        rows, genes = {s: i for i, s in enumerate(count_support_ids)}, {s: i for i, s in enumerate(count_panel)}
        y = torch.full((len(h.support_ids), len(panel)), float("nan"), dtype=torch.float64)
        mask = torch.zeros(y.shape, dtype=torch.bool)
        for i, key in enumerate(h.support_ids):
            if key not in rows:
                continue
            for g, gene in enumerate(panel):
                if gene in genes and bool(observed[rows[key], genes[gene]]):
                    y[i, g] = values[rows[key], genes[gene]]
                    mask[i, g] = True
        obj = cls(h, source_id, tuple(panel), y, mask)
        obj.validate()
        return obj


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 768
    width: int = 64
    local_blocks: int = 2
    heads: int = 4
    neighbors: int = 16
    feedforward: int = 128
    K: int = 4
    L: int = 2
    geometry_chunk: int = 64
    query_chunk: int = 64
    key_chunk: int = 256
    parameter_bound: float = 8.
    A_upper: float = 100000.
    mean_lower: float = .000001
    mean_upper: float = 100000.
    shape_lower: float = .001
    shape_upper: float = 10000.
    private_bound: float = 3.

    def validate(self):
        if (self.feature_dim, self.width, self.local_blocks, self.heads, self.neighbors, self.feedforward) != (768, 64, 2, 4, 16, 128):
            raise ValueError("this prototype implements the declared 768/64/2/4/16/128 architecture")
        if any(type(x) is not int or x < 1 for x in (self.K, self.L, self.geometry_chunk, self.query_chunk, self.key_chunk)):
            raise ValueError("positive finite architecture/chunk counts required")
        for x in (self.parameter_bound, self.A_upper):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("positive finite parameter bounds required")
        if not math.isfinite(self.private_bound) or self.private_bound < 0:
            raise ValueError("finite nonnegative private bound (zero nests shared teacher)")
        if not all(math.isfinite(x) for x in (self.mean_lower, self.mean_upper, self.shape_lower, self.shape_upper)) or not 0 < self.mean_lower < self.mean_upper or not 0 < self.shape_lower < self.shape_upper:
            raise ValueError("positive ordered teacher bounds required")


@dataclass(frozen=True)
class FeatureScaler:
    mean: torch.Tensor
    scale: torch.Tensor
    feature_identity: str
    fitting_field_ids: tuple[str, ...]

    @classmethod
    def fit(cls, fields: Sequence[TrainingField], floor=1e-5):
        """Source-equal descriptor moments, from fitting H only (all nodes).

        Caller partition contract is validated by fit.py BEFORE this call.
        No held/source query descriptors contribute to these fitted moments.
        """
        if not fields or not math.isfinite(floor) or floor <= 0:
            raise ValueError("nonempty fitting fields and positive scale floor")
        for t in fields:
            t.validate()
        identities = {t.h.feature_identity for t in fields}
        if len(identities) != 1:
            raise ValueError("descriptor recipes differ")
        means, seconds = [], []
        for source in sorted({t.source_id for t in fields}):
            xs = [t.h.features.to(torch.float64) for t in fields if t.source_id == source]
            n = sum(len(x) for x in xs)
            means.append(sum(x.sum(0) for x in xs) / n)
            seconds.append(sum((x*x).sum(0) for x in xs) / n)
        mean = torch.stack(means).mean(0)
        variance = (torch.stack(seconds).mean(0) - mean*mean).clamp_min(floor*floor)
        return cls(mean.to(torch.float32), variance.sqrt().to(torch.float32), next(iter(identities)), tuple(t.h.field_id for t in fields))

    def apply(self, field):
        field.validate()
        require_tensor(self.mean, torch.float32, (768,))
        require_tensor(self.scale, torch.float32, (768,))
        if field.feature_identity != self.feature_identity or not bool(torch.isfinite(self.mean).all()) or not bool(torch.isfinite(self.scale).all()) or not bool((self.scale > 0).all()):
            raise ValueError("frozen scaler/recipe contract")
        x = (field.features - self.mean) / self.scale
        if not bool(torch.isfinite(x).all()):
            raise ValueError("descriptor standardization overflow")
        return x


def relative_positions(field):
    p = field.positions - field.positions.mean(0)
    # Whole-field H-only computational coordinate scaling, not physical units.
    return (p / p.abs().max().clamp_min(1.)).to(torch.float32)


def neighborhood(field, config):
    """Exact nearest16 excluding self, then self; distance ties by support ID.

    Distance matrices are geometry_chunk x full-field. No H node is removed.
    N<17 uses every other node plus self. No physical distance claim.
    """
    order = sorted(range(len(field.support_ids)), key=lambda i: field.support_ids[i])
    key_order = torch.tensor(order, dtype=torch.long)
    k = min(config.neighbors, len(order)-1)
    rows = []
    for begin in range(0, len(order), config.geometry_chunk):
        qi = torch.arange(begin, min(begin+config.geometry_chunk, len(order)))
        distance = ((field.positions[qi, None] - field.positions[key_order][None])**2).sum(-1)
        distance[qi[:, None] == key_order[None]] = float("inf")
        chosen = key_order[torch.argsort(distance, dim=1, stable=True)[:, :k]]
        rows.append(torch.cat([qi[:, None], chosen], dim=1))
    return torch.cat(rows, dim=0)


class LocalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.depth = config.heads, config.width//config.heads
        self.norm1 = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3*config.width)
        self.relative_bias = nn.Linear(2, config.heads, bias=False)
        self.out = nn.Linear(config.width, config.width)
        self.norm2 = nn.LayerNorm(config.width)
        self.ff = nn.Sequential(nn.Linear(config.width, config.feedforward), nn.GELU(), nn.Linear(config.feedforward, config.width))

    def forward(self, x, pos, neighbors):
        n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.reshape(n, self.heads, self.depth)
        k = k[neighbors].reshape(n, neighbors.shape[1], self.heads, self.depth)
        v = v[neighbors].reshape_as(k)
        logits = (q[:, None]*k).sum(-1)/math.sqrt(self.depth)
        logits = logits + self.relative_bias(pos[neighbors]-pos[:, None])
        weights = torch.softmax(logits, dim=1)
        x = x + self.out((weights[..., None]*v).sum(1).reshape(n, width))
        return x + self.ff(self.norm2(x))


class WholeHEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.feature_dim, config.width)
        self.blocks = nn.ModuleList([LocalAttention(config) for _ in range(config.local_blocks)])
        self.cross_norm = nn.LayerNorm(config.width)
        self.cross_q = nn.Linear(config.width, config.width)
        self.cross_kv = nn.Linear(config.width, 2*config.width)
        self.cross_out = nn.Linear(config.width, config.width)
        self.gate = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, config.width), nn.GELU(), nn.Linear(config.width, config.K))

    def forward(self, field, scaler, target_ids=None):
        if type(field) is not HField:
            raise ValueError("query requires HField, never TrainingField")
        field.validate(self.config.feature_dim)
        x = self.projection(scaler.apply(field))
        pos, neighbors = relative_positions(field), neighborhood(field, self.config)
        for block in self.blocks:
            x = block(x, pos, neighbors)
        lookup = {s: i for i, s in enumerate(field.support_ids)}
        ids = field.support_ids if target_ids is None else tuple(target_ids)
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(lookup):
            raise ValueError("unique query IDs within the full H field required")
        ix = torch.tensor([lookup[s] for s in ids], dtype=torch.long)
        base = x[ix]
        cfg = self.config
        head_dim = cfg.width//cfg.heads
        q = self.cross_q(self.cross_norm(base)).reshape(len(ix), cfg.heads, head_dim)
        k, v = self.cross_kv(self.cross_norm(x)).chunk(2, dim=-1)
        k, v = k.reshape(len(x), cfg.heads, head_dim), v.reshape(len(x), cfg.heads, head_dim)
        outputs = []
        for qb in range(0, len(q), cfg.query_chunk):
            qq = q[qb:qb+cfg.query_chunk]
            maximum = torch.full((len(qq), cfg.heads), -float("inf"), dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros((len(qq), cfg.heads, head_dim), dtype=torch.float32)
            # Differentiable online softmax over ALL keys, no top-k approximation.
            for kb in range(0, len(k), cfg.key_chunk):
                kk, vv = k[kb:kb+cfg.key_chunk], v[kb:kb+cfg.key_chunk]
                scores = torch.einsum("qhd,khd->qhk", qq, kk)/math.sqrt(head_dim)
                next_max = torch.maximum(maximum, scores.max(-1).values)
                old_scale = torch.exp(maximum-next_max)
                exponent = torch.exp(scores-next_max[..., None])
                numerator = numerator*old_scale[..., None] + torch.einsum("qhk,khd->qhd", exponent, vv)
                denominator = denominator*old_scale + exponent.sum(-1)
                maximum = next_max
            outputs.append((numerator/denominator[..., None]).reshape(len(qq), cfg.width))
        mixed = base + self.cross_out(torch.cat(outputs, dim=0))
        # float32 H representation, explicit float64 count/native boundary.
        return torch.log_softmax(self.gate(mixed).to(torch.float64), dim=-1)


class NativePredictor(nn.Module):
    """Standalone lawful predictor; no teacher parameters or source argument."""
    def __init__(self, config, panel, scaler):
        super().__init__()
        config.validate()
        if not panel or any(not isinstance(g, str) or not g for g in panel) or len(set(panel)) != len(panel):
            raise ValueError("nonempty ordered unique panel required")
        self.config, self.panel, self.scaler = config, tuple(panel), scaler
        self.encoder = WholeHEncoder(config).to(dtype=torch.float32)
        self.A = nn.Parameter(torch.ones((len(panel), config.K), dtype=torch.float64))

    def gate_logprob(self, field, target_ids=None):
        return self.encoder(field, self.scaler, target_ids)

    def forward(self, field, target_ids=None):
        return self.gate_logprob(field, target_ids).exp() @ self.A.T

    @torch.no_grad()
    def project_(self):
        for p in self.encoder.parameters():
            p.clamp_(-self.config.parameter_bound, self.config.parameter_bound)
        self.A.clamp_(0., self.config.A_upper)


class PrivateCountTeacher(nn.Module):
    """Shared templates + bounded source deviations; no H-dependent emissions."""
    def __init__(self, config, genes, sources):
        super().__init__()
        if not sources or any(not isinstance(s, str) or not s for s in sources) or len(set(sources)) != len(sources):
            raise ValueError("unique fitting source map required")
        self.config, self.sources = config, tuple(sources)
        D, K, L, G = len(sources), config.K, config.L, genes
        self.base_rho = nn.Parameter(torch.zeros(K, L, dtype=torch.float64))
        self.base_log_mean = nn.Parameter(torch.zeros(K, L, G, dtype=torch.float64))
        self.base_log_shape = nn.Parameter(torch.zeros(K, L, G, dtype=torch.float64))
        self.delta_rho = nn.Parameter(torch.zeros(D, K, L, dtype=torch.float64))
        self.delta_log_mean = nn.Parameter(torch.zeros(D, K, L, G, dtype=torch.float64))
        self.delta_log_shape = nn.Parameter(torch.zeros(D, K, L, G, dtype=torch.float64))

    def source_parameters(self, source):
        if source not in self.sources:
            raise ValueError("no density/private state defined for unseen source")
        d, c = self.sources.index(source), self.config
        rho = torch.log_softmax(self.base_rho+self.delta_rho[d], dim=1)
        mu = (self.base_log_mean+self.delta_log_mean[d]).clamp(math.log(c.mean_lower), math.log(c.mean_upper)).exp()
        phi = (self.base_log_shape+self.delta_log_shape[d]).clamp(math.log(c.shape_lower), math.log(c.shape_upper)).exp()
        return rho, mu, phi

    def logjoint(self, logf, field):
        field.validate()
        require_tensor(logf, torch.float64, (len(field.h.support_ids), self.config.K))
        rho, mu, phi = self.source_parameters(field.source_id)
        joints = []
        for i in range(len(logf)):
            obs = field.observed[i]
            y = field.counts[i, obs]  # no NaN * 0, including all-missing rows.
            m, s = mu[..., obs], phi[..., obs]
            pmf = (torch.lgamma(y+s)-torch.lgamma(s)-torch.lgamma(y+1)
                   + s*(torch.log(s)-torch.log(s+m)) + y*(torch.log(m)-torch.log(s+m)))
            joints.append(logf[i, :, None]+rho+pmf.sum(-1))
        return torch.stack(joints)

    @torch.no_grad()
    def project_(self):
        c = self.config
        self.base_rho.clamp_(-c.parameter_bound, c.parameter_bound)
        self.base_log_mean.clamp_(math.log(c.mean_lower), math.log(c.mean_upper))
        self.base_log_shape.clamp_(math.log(c.shape_lower), math.log(c.shape_upper))
        for p in (self.delta_rho, self.delta_log_mean, self.delta_log_shape):
            p.clamp_(-c.private_bound, c.private_bound)


def prediction_state(predictor, fitting_feature_identities):
    """Tensor/plain-data artifact only. Excludes teacher/probes/Y/masks/source map."""
    return {"schema": "d405.predictor.v1", "config": asdict(predictor.config),
            "panel": list(predictor.panel), "feature_identity": predictor.scaler.feature_identity,
            "scaler_mean": predictor.scaler.mean.detach().clone(),
            "scaler_scale": predictor.scaler.scale.detach().clone(),
            "scaler_fitting_field_ids": list(predictor.scaler.fitting_field_ids),
            "fitting_feature_identities": list(fitting_feature_identities),
            "predictor_tensors": {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}}


def predictor_from_state(state: Mapping):
    allowed = {"schema", "config", "panel", "feature_identity", "scaler_mean", "scaler_scale", "scaler_fitting_field_ids", "fitting_feature_identities", "predictor_tensors"}
    if set(state) != allowed or state["schema"] != "d405.predictor.v1":
        raise ValueError("strict predictor-only artifact schema")
    scaler = FeatureScaler(state["scaler_mean"].clone(), state["scaler_scale"].clone(), state["feature_identity"], tuple(state["scaler_fitting_field_ids"]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        predictor = NativePredictor(ModelConfig(**state["config"]), tuple(state["panel"]), scaler)
    tensors = state["predictor_tensors"]
    for name, v in predictor.state_dict().items():
        if name not in tensors or tensors[name].dtype != v.dtype or tensors[name].shape != v.shape or not bool(torch.isfinite(tensors[name]).all()):
            raise ValueError("saved dtype/shape/finiteness mismatch")
    predictor.load_state_dict(tensors, strict=True)
    for name, p in predictor.named_parameters():
        bound = predictor.config.A_upper if name == "A" else predictor.config.parameter_bound
        if not bool((p.abs() <= bound).all()) or (name == "A" and not bool((p >= 0).all())):
            raise ValueError("saved predictor outside fitted bounds")
    return predictor


@torch.no_grad()
def predict_from_state(state, h_field, target_ids=None):
    """Only fitted artifact + full H/authorized metadata. No query-source ID."""
    model = predictor_from_state(state)
    model.eval()
    return model(h_field, target_ids)
