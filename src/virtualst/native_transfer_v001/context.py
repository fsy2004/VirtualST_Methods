"""H-only native pooling and explicit, fixed-inventory context packs.

No function in this module reads ``targets`` or ``observed``.  A support
aggregation counter denotes one paired mass/vector COO pooling operation.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from collections.abc import Mapping

import torch


CONTEXT_RULE = "sha256(native-transfer-context-v001|seed|case_id|support_id)_ascending_lexical_ties"
NORMALIZATION = "h/max(l2_norm(h),1e-12);native_W_sum/original_positive_row_mass"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return sha256(_canonical(value)).hexdigest()


def _tensor_record(tensor):
    value = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
    return {"shape": list(value.shape), "dtype": "float64", "sha256": sha256(value.numpy().tobytes()).hexdigest()}


def _count(cost, key, amount=1):
    if cost is not None:
        if not isinstance(cost, dict):
            raise TypeError("cost must be a mutable dictionary")
        cost[key] = cost.get(key, 0) + amount


def _identifier(value, name):
    if not isinstance(value, str) or not value or value.strip() != value or any(ord(c) < 32 for c in value):
        raise ValueError(f"{name} must be a nonempty trimmed identifier")
    return value


def _h_contract(case):
    """Check only legal H/geometry fields, including for truth-throwing proxies."""
    for name in ("case_id", "patient_id", "feature_identity"):
        _identifier(getattr(case, name), name)
    features = case.features
    if not isinstance(features, torch.Tensor) or features.dtype not in (torch.float32, torch.float64):
        raise TypeError("features must be a float32/float64 tensor")
    if features.ndim != 2 or min(features.shape) < 1 or not bool(torch.isfinite(features).all()):
        raise ValueError("features must be finite nonempty [atoms,dimensions]")
    if type(case.n_supports) is not int or case.n_supports < 1:
        raise ValueError("n_supports must be positive")
    ids = tuple(case.support_ids)
    if len(ids) != case.n_supports or len(set(ids)) != len(ids):
        raise ValueError("support_ids must be unique and match n_supports")
    for support_id in ids:
        _identifier(support_id, "support_id")
    row, col, weight = case.row, case.col, case.weight
    for index in (row, col):
        if not isinstance(index, torch.Tensor) or index.dtype != torch.int64 or index.ndim != 1:
            raise TypeError("COO indices must be int64 vectors")
        if index.device != features.device:
            raise ValueError("H and COO must share a device")
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (torch.float32, torch.float64):
        raise TypeError("COO weights must be float32/float64")
    if weight.ndim != 1 or weight.shape != row.shape or col.shape != row.shape or weight.numel() == 0:
        raise ValueError("COO vectors must have equal nonempty shape")
    if weight.device != features.device or weight.requires_grad:
        raise ValueError("COO weights must be fixed and share H device")
    if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
        raise ValueError("COO weights must be finite and nonnegative")
    if bool((row < 0).any()) or bool((row >= case.n_supports).any()):
        raise ValueError("COO row outside support inventory")
    if bool((col < 0).any()) or bool((col >= features.shape[0]).any()):
        raise ValueError("COO column outside atom inventory")
    return ids


def native_support_vectors(case, *, cost=None):
    """Normalize each atom, then apply exact COO weights and original row mass."""
    _h_contract(case)
    _count(cost, "support_aggregation_calls")
    with torch.no_grad():
        h = case.features.detach().to(dtype=torch.float64)
        weight = case.weight.detach().to(dtype=torch.float64)
        e = h / torch.linalg.vector_norm(h, dim=1, keepdim=True).clamp_min(1e-12)
        mass = h.new_zeros(case.n_supports).index_add_(0, case.row, weight)
        if not bool(torch.isfinite(mass).all()) or bool((mass <= 0).any()):
            raise ValueError("each native support must have finite positive original mass")
        summed = h.new_zeros((case.n_supports, h.shape[1])).index_add_(
            0, case.row, weight[:, None] * e.index_select(0, case.col))
        vectors = summed / mass[:, None]
        if not bool(torch.isfinite(vectors).all()):
            raise ValueError("native support vectors must be finite")
        return vectors.detach().clone(), mass.detach().clone()


@dataclass(frozen=True)
class ContextPack:
    """Owned H-only full inventory, deterministic selected IDs, and fixed mean."""
    case_id: str
    patient_id: str
    feature_identity: str
    support_ids: tuple[str, ...]
    vectors: torch.Tensor
    masses: torch.Tensor
    chosen_ids: tuple[str, ...]
    mean: torch.Tensor
    context_size: int
    seed: int
    identity: str

    @property
    def m(self):
        return self.mean

    def _payload(self):
        return {"schema": "virtualst.native_transfer.context.v001", "case_id": self.case_id,
                "patient_id": self.patient_id, "feature_identity": self.feature_identity,
                "support_ids": list(self.support_ids), "chosen_ids": list(self.chosen_ids),
                "context_size": self.context_size, "seed": self.seed, "rule": CONTEXT_RULE,
                "normalization": NORMALIZATION, "vectors": _tensor_record(self.vectors),
                "masses": _tensor_record(self.masses), "mean": _tensor_record(self.mean)}

    def metadata(self):
        if type(self.context_size) is not int or self.context_size < 1 or type(self.seed) is not int:
            raise ValueError("invalid fixed context protocol")
        for name in ("case_id", "patient_id", "feature_identity"):
            _identifier(getattr(self, name), name)
        if len(self.support_ids) < self.context_size or len(set(self.support_ids)) != len(self.support_ids):
            raise ValueError("context requires a unique complete support inventory")
        for name in self.support_ids:
            _identifier(name, "support_id")
        expected = tuple(sorted(self.support_ids, key=lambda name: (
            sha256(f"native-transfer-context-v001|{self.seed}|{self.case_id}|{name}".encode()).hexdigest(), name))[:self.context_size])
        if self.chosen_ids != expected:
            raise ValueError("context selected IDs do not match the fixed hash rule")
        for value in (self.vectors, self.masses, self.mean):
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float64 or value.requires_grad or not bool(torch.isfinite(value).all()):
                raise ValueError("context arrays must be finite detached float64 tensors")
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.support_ids) or self.vectors.shape[1] < 1:
            raise ValueError("invalid context inventory vector shape")
        if self.masses.shape != (len(self.support_ids),) or bool((self.masses <= 0).any()):
            raise ValueError("invalid context inventory positive masses")
        if self.mean.shape != (self.vectors.shape[1],) or self.mean.device != self.vectors.device or self.masses.device != self.vectors.device:
            raise ValueError("context arrays must share one valid feature dimension/device")
        indices = torch.tensor([self.support_ids.index(name) for name in expected], dtype=torch.int64, device=self.vectors.device)
        if not torch.equal(self.mean, self.vectors.index_select(0, indices).mean(dim=0)):
            raise ValueError("context mean must be the fixed selected-inventory mean")
        payload = self._payload()
        if _digest(payload) != self.identity:
            raise ValueError("context pack content changed after construction")
        return dict(payload, identity=self.identity)

    def validate_query(self, case, v, mass):
        self.metadata()  # Detect mutation of a supposedly fixed context input.
        ids = _h_contract(case)
        if (case.case_id, case.patient_id, case.feature_identity) != (self.case_id, self.patient_id, self.feature_identity):
            raise ValueError("query case/patient/base-feature identity differs from explicit context")
        if not isinstance(v, torch.Tensor) or not isinstance(mass, torch.Tensor):
            raise TypeError("query vectors and masses must be tensors")
        if v.shape != (case.n_supports, self.vectors.shape[1]) or mass.shape != (case.n_supports,):
            raise ValueError("query vectors/masses have invalid shape")
        lookup = {name: index for index, name in enumerate(self.support_ids)}
        if any(name not in lookup for name in ids):
            raise ValueError("query support is absent from the declared full inventory")
        indices = torch.tensor([lookup[name] for name in ids], dtype=torch.int64, device=self.vectors.device)
        # Fixed machine-precision tolerance permits equivalent COO edge order.
        tolerance = 32 * torch.finfo(torch.float64).eps
        expected_v = self.vectors.index_select(0, indices).to(v.device)
        expected_mass = self.masses.index_select(0, indices).to(mass.device)
        if not torch.allclose(v.to(torch.float64), expected_v, rtol=tolerance, atol=tolerance):
            raise ValueError("query support vectors differ from declared context inventory")
        if not torch.allclose(mass.to(torch.float64), expected_mass, rtol=tolerance, atol=tolerance):
            raise ValueError("query masses differ from declared context inventory")


def make_context(case, *, context_size=16, seed=20261018, cost=None):
    """Freeze a context without consulting target presence, values, or masks."""
    if type(context_size) is not int or context_size < 1 or type(seed) is not int:
        raise ValueError("context_size must be positive and seed must be an integer")
    ids = _h_contract(case)
    if len(ids) < context_size:
        raise ValueError("fewer supports than context_size; duplicate padding is forbidden")
    _count(cost, "context_calls")
    vectors, masses = native_support_vectors(case, cost=cost)
    chosen = tuple(sorted(ids, key=lambda name: (
        sha256(f"native-transfer-context-v001|{seed}|{case.case_id}|{name}".encode()).hexdigest(), name))[:context_size])
    indices = torch.tensor([ids.index(name) for name in chosen], dtype=torch.int64, device=vectors.device)
    mean = vectors.index_select(0, indices).mean(dim=0).detach().clone()
    pack = ContextPack(case.case_id, case.patient_id, case.feature_identity, ids, vectors, masses,
                       chosen, mean, context_size, seed, "")
    object.__setattr__(pack, "identity", _digest(pack._payload()))
    return pack


def _context_map(cases, contexts):
    if isinstance(contexts, Mapping):
        if any(case.case_id not in contexts for case in cases):
            raise ValueError("explicit context is required for every fitting case")
        return {case.case_id: contexts[case.case_id] for case in cases}
    values = tuple(contexts)
    if len(values) != len(cases):
        raise ValueError("one explicit context is required per fitting case")
    result = {value.case_id: value for value in values if isinstance(value, ContextPack)}
    if len(result) != len(values) or set(result) != {case.case_id for case in cases}:
        raise ValueError("contexts must uniquely match fitting case IDs")
    return result
