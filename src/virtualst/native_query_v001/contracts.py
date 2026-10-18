"""Count-free image inputs and owned fitting state for native query learning."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from collections.abc import Mapping

import torch


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def identity(value):
    return sha256(canonical(value)).hexdigest()


def checked_ids(values, name):
    values = tuple(values)
    if (not values or len(set(values)) != len(values)
            or any(not isinstance(x, str) or not x or len(x) > 512 for x in values)):
        raise ValueError(f"Nonempty unique {name} required")
    return values


def _tensor(value, shape, dtype, name, *, device="cpu", finite=True):
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype
            or tuple(value.shape) != tuple(shape) or str(value.device) != device
            or (finite and not bool(torch.isfinite(value).all()))):
        raise ValueError(f"Invalid {name}: expected finite {dtype} {shape} on {device}")


@dataclass(frozen=True, eq=False)
class NativeHOnlyBatch:
    case_id: str
    patient_id: str
    support_ids: tuple[str, ...]
    local_views: torch.Tensor
    context_views: torch.Tensor
    native_weights: torch.Tensor
    token_positions: torch.Tensor
    geometry: torch.Tensor
    input_recipe_id: str
    geometry_feature_names: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "support_ids", checked_ids(self.support_ids, "support IDs"))
        object.__setattr__(self, "geometry_feature_names",
                           checked_ids(self.geometry_feature_names, "geometry features"))
        self.validate()

    def validate(self):
        if any(not isinstance(x, str) or not x or len(x) > 512
               for x in (self.case_id, self.patient_id, self.input_recipe_id)):
            raise ValueError("Explicit case/patient/input-recipe identities required")
        checked_ids(self.support_ids, "support IDs")
        names = checked_ids(self.geometry_feature_names, "geometry features")
        n = len(self.support_ids)
        _tensor(self.local_views, (n, 3, 224, 224), torch.float32, "local views")
        _tensor(self.context_views, (n, 3, 224, 224), torch.float32, "context views")
        _tensor(self.native_weights, (n, 196), torch.float64, "native weights")
        _tensor(self.token_positions, (n, 196, 2), torch.float64, "token positions")
        _tensor(self.geometry, (n, len(names)), torch.float64, "geometry")
        if self.native_weights.requires_grad or self.geometry.requires_grad or self.token_positions.requires_grad:
            raise ValueError("Declared geometry is fixed, not a learned target-derived input")
        mass = self.native_weights.sum(1)
        if bool((self.native_weights < 0).any()) or bool((mass <= 0).any()):
            raise ValueError("Nonnegative weights and positive native row mass required")
        if "log_native_mass" not in names:
            raise ValueError("Geometry must explicitly include log_native_mass")
        if not torch.allclose(self.geometry[:, names.index("log_native_mass")], mass.log(),
                              atol=1e-10, rtol=1e-10):
            raise ValueError("Geometry/native mass disagreement")
        return self

    def select(self, indices):
        index = torch.as_tensor(indices, dtype=torch.int64, device="cpu")
        if (index.ndim != 1 or index.numel() == 0 or len(set(index.tolist())) != len(index)
                or bool((index < 0).any()) or bool((index >= len(self.support_ids)).any())):
            raise ValueError("Nonempty distinct in-range support indices required")
        return NativeHOnlyBatch(self.case_id, self.patient_id,
            tuple(self.support_ids[i] for i in index.tolist()),
            self.local_views.index_select(0, index), self.context_views.index_select(0, index),
            self.native_weights.index_select(0, index), self.token_positions.index_select(0, index),
            self.geometry.index_select(0, index), self.input_recipe_id, self.geometry_feature_names)

    @property
    def n_supports(self):
        return len(self.support_ids)


@dataclass(frozen=True, eq=False)
class NativeTrainingCase:
    image: NativeHOnlyBatch
    gene_ids: tuple[str, ...]
    counts: torch.Tensor
    observed: torch.Tensor

    def __post_init__(self):
        object.__setattr__(self, "gene_ids", checked_ids(self.gene_ids, "assay gene IDs"))
        self.validate()

    def validate(self):
        if not isinstance(self.image, NativeHOnlyBatch):
            raise TypeError("A separate NativeHOnlyBatch is required")
        self.image.validate()
        genes = checked_ids(self.gene_ids, "assay gene IDs")
        shape = (self.image.n_supports, len(genes))
        _tensor(self.counts, shape, torch.float64, "fitting counts", finite=False)
        _tensor(self.observed, shape, torch.bool, "observed mask")
        if self.counts.requires_grad or self.observed.requires_grad:
            raise ValueError("Fitting observations are fixed")
        if (not torch.equal(torch.isnan(self.counts), ~self.observed)
                or not bool(torch.isfinite(self.counts[self.observed]).all())
                or bool((self.counts[self.observed] < 0).any())):
            raise ValueError("Finite nonnegative observed values and NaN only at missing entries required")
        return self

    @property
    def case_id(self):
        return self.image.case_id

    @property
    def patient_id(self):
        return self.image.patient_id


class FittedPreprocessing:
    """Owned detached state; public tensors/metadata are returned as copies."""
    def __init__(self, gene_ids, group_index, scales, initial_means,
                 global_scale_squared, metadata):
        self.gene_ids = checked_ids(gene_ids, "fitted gene IDs")
        g = len(self.gene_ids)
        _tensor(group_index, (g,), torch.int64, "group membership")
        _tensor(scales, (g,), torch.float64, "input scales")
        _tensor(initial_means, (g,), torch.float64, "initial means")
        if any(x.requires_grad or x.grad_fn is not None for x in (scales, initial_means)):
            raise ValueError("Preprocessing is detached fitting state")
        groups = sorted(set(group_index.tolist()))
        if groups != list(range(len(groups))) or bool((scales < 1).any()) or bool((initial_means < 0).any()):
            raise ValueError("Contiguous nonempty groups, scales>=1 and nonnegative initial means required")
        if (isinstance(global_scale_squared, bool) or not isinstance(global_scale_squared, (int, float))
                or not math.isfinite(global_scale_squared) or global_scale_squared < 1):
            raise ValueError("Finite fitted global scale squared>=1 required")
        if not isinstance(metadata, Mapping):
            raise TypeError("JSON fitting metadata mapping required")
        raw = canonical(dict(metadata))
        if len(raw) > 8 * 1024**2:
            raise ValueError("Fitting metadata size limit")
        value = json.loads(raw)
        if value.get("gene_ids") != list(self.gene_ids):
            raise ValueError("Metadata and fitted gene order differ")
        self._group_index = group_index.detach().clone()
        self._scales = scales.detach().clone()
        self._initial_means = initial_means.detach().clone()
        self.global_scale_squared = float(global_scale_squared)
        self._metadata_json = raw.decode("utf-8")

    @property
    def group_index(self):
        return self._group_index.clone()

    @property
    def scales(self):
        return self._scales.clone()

    @property
    def initial_means(self):
        return self._initial_means.clone()

    @property
    def group_count(self):
        return int(self._group_index.max()) + 1

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    def state_dict(self):
        return dict(group_index=self.group_index, scales=self.scales, initial_means=self.initial_means)

    @classmethod
    def from_state(cls, gene_ids, state, *, global_scale_squared, metadata):
        if not isinstance(state, Mapping) or set(state) != {"group_index", "scales", "initial_means"}:
            raise ValueError("Exact preprocessing state keys required")
        return cls(gene_ids=gene_ids, global_scale_squared=global_scale_squared,
                   metadata=metadata, **state)

    @property
    def identity(self):
        arrays = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
                           sha256=sha256(value.contiguous().numpy().tobytes()).hexdigest())
                  for key, value in self.state_dict().items()}
        return identity(dict(gene_ids=self.gene_ids, arrays=arrays,
                             global_scale_squared=self.global_scale_squared, metadata=self.metadata))


@dataclass(frozen=True, eq=False)
class EncodedNative:
    local: torch.Tensor
    context: torch.Tensor
    weights: torch.Tensor
    positions: torch.Tensor
    geometry: torch.Tensor


@dataclass(frozen=True, eq=False)
class QueryOutput:
    mean: torch.Tensor
    initial_mean: torch.Tensor
    group_mean: torch.Tensor
