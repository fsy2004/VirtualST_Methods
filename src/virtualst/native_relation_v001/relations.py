"""Current-state, two-pass PMRI moments and the exact streamed reference VJP.

All gene moments use that patient's complete gene-specific observed support set.
Only frozen prefixes may be cached.  Probe outputs and reference image graphs
are never retained in this compiler; the trainer regenerates reference graphs.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import time

import torch

from ..native_query_v001.contracts import (
    FittedPreprocessing, NativeTrainingCase, canonical,
)
from .preprocessing import align_case


@dataclass(frozen=True, eq=False)
class RelationMoments:
    a: torch.Tensor
    v: torch.Tensor
    C: torch.Tensor
    b: torch.Tensor
    n: torch.Tensor
    available: torch.Tensor
    patient_ids: tuple[str, ...]
    metadata: dict
    x_anchor: torch.Tensor
    x_offset_mean: torch.Tensor
    y_anchor: torch.Tensor
    y_offset_mean: torch.Tensor

    def __post_init__(self):
        patients = tuple(self.patient_ids)
        if (not patients or len(set(patients)) != len(patients)
                or any(not isinstance(p, str) or not p for p in patients)):
            raise ValueError("Nonempty unique moment patient IDs required")
        if not isinstance(self.a, torch.Tensor) or self.a.ndim != 3:
            raise ValueError("Moment a must have shape [P,G,L]")
        shape = tuple(self.a.shape)
        if shape[0] != len(patients) or shape[1] < 1 or shape[2] < 1:
            raise ValueError("Moment dimensions disagree with patient IDs")
        for name in ("a", "v", "C", "x_anchor", "x_offset_mean"):
            self._own_tensor(name, shape, torch.float64)
        for name in ("b", "y_anchor", "y_offset_mean"):
            self._own_tensor(name, shape[:2], torch.float64)
        self._own_tensor("n", shape[:2], torch.int64)
        self._own_tensor("available", shape[:2], torch.bool)
        if bool((self.n < 0).any()) or bool((self.v < 0).any()):
            raise ValueError("Moment sample counts/variances must be nonnegative")
        if not torch.equal(self.available, self.n >= 2):
            raise ValueError("Moment availability must be exactly n>=2")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("JSON moment metadata required")
        object.__setattr__(self, "patient_ids", patients)
        object.__setattr__(self, "metadata", json.loads(canonical(dict(self.metadata))))

    def _own_tensor(self, name, shape, dtype):
        value = getattr(self, name)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != dtype or tuple(value.shape) != tuple(shape)
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Invalid CPU {dtype} moment tensor {name}")
        object.__setattr__(self, name, value.detach().clone())

    @property
    def model_device(self):
        return self.metadata.get("model_device", "cpu")


def _array_sha(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _versions(model):
    """Detect parameter/buffer mutation between passes without hashing images."""
    entries = []
    for kind in ("named_parameters", "named_buffers"):
        method = getattr(model, kind, None)
        if callable(method):
            entries.extend((kind, name, id(value), value._version)
                           for name, value in method())
    return tuple(entries)


def _deadline(value):
    if value is None:
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        raise ValueError("deadline must be an absolute monotonic time")
    return float(value)


def _check_deadline(deadline, costs):
    if time.monotonic() >= deadline:
        error = TimeoutError("Incomplete current-state relation moment compilation")
        error.costs = dict(costs)
        raise error


def _charge(model, costs, name, amount=1):
    costs[name] = costs.get(name, 0) + amount
    destination = getattr(model, "costs", None)
    if isinstance(destination, dict):
        key = "moment_" + name
        destination[key] = destination.get(key, 0) + amount


def _probe(model, case, caches, width):
    cache = None if caches is None else caches.get(case.case_id)
    with torch.no_grad():
        value = model.probe(case.image, prefix_cache=cache)
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
            or value.ndim != 2 or value.shape[0] != case.image.n_supports
            or value.shape[1] < 1 or (width is not None and value.shape[1] != width)
            or not bool(torch.isfinite(value).all())):
        raise ValueError("Probe must return finite float64 [N,L] with fixed positive L")
    return value.detach().to(device="cpu", dtype=torch.float64)


def accumulate_moments(model, cases, preprocessing, caches=None, *, deadline=None):
    """Compile current probes in two deterministic no-grad, case-streamed passes.

    The deadline is absolute time.monotonic().  Its incomplete-pass exception
    carries partial costs; model.costs is updated when that mapping is present.
    Metadata binds observed membership by exact aligned mask/count hashes and
    support identities, without retaining fitting targets or probe arrays.
    """
    deadline = _deadline(deadline)
    started = time.monotonic()
    costs = dict(probe_case_forwards=0, probe_support_forwards=0,
                 passes_started=0, passes_completed=0)
    _check_deadline(deadline, costs)
    if not isinstance(preprocessing, FittedPreprocessing):
        raise TypeError("FittedPreprocessing required")
    try:
        cases = tuple(cases)
    except TypeError as error:
        raise TypeError("Fitting NativeTrainingCase iterable required") from error
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting NativeTrainingCase objects required")
    if caches is not None and not isinstance(caches, Mapping):
        raise TypeError("Prefix caches must be a case_id mapping")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Moment case IDs must be unique")
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    patient_ids = tuple(sorted({case.patient_id for case in cases}))
    patient_index = {patient: index for index, patient in enumerate(patient_ids)}
    p, g = len(patient_ids), len(preprocessing.gene_ids)
    n = torch.zeros((p, g), dtype=torch.int64)
    y_anchor = torch.zeros((p, g), dtype=torch.float64)
    y_offset_sum = torch.zeros_like(y_anchor)
    y_minimum = torch.full_like(y_anchor, math.inf)
    y_maximum = torch.full_like(y_anchor, -math.inf)
    width = None
    x_anchor = x_offset_sum = None
    x_minimum = x_maximum = None
    ancestry = []
    ancestry_by_case = {}
    first_probe_hashes = {}
    state_versions = _versions(model)
    model_device = "cpu"

    _charge(model, costs, "passes_started")
    for case in cases:
        _check_deadline(deadline, costs)
        if _versions(model) != state_versions:
            raise RuntimeError("Model state changed during moment compilation")
        counts, observed = align_case(case, preprocessing)
        zeta = _probe(model, case, caches, width)
        _charge(model, costs, "probe_case_forwards")
        _charge(model, costs, "probe_support_forwards", case.image.n_supports)
        if width is None:
            width = zeta.shape[1]
            x_anchor = torch.zeros((p, g, width), dtype=torch.float64)
            x_offset_sum = torch.zeros_like(x_anchor)
            x_minimum = torch.full_like(x_anchor, math.inf)
            x_maximum = torch.full_like(x_anchor, -math.inf)
            parameters = getattr(model, "parameters", None)
            if callable(parameters):
                first_parameter = next(iter(parameters()), None)
                if first_parameter is not None:
                    model_device = str(first_parameter.device)
        first_probe_hashes[case.case_id] = _array_sha(zeta)
        row = patient_index[case.patient_id]
        for gene in range(g):
            take = observed[:, gene]
            number = int(take.sum())
            if not number:
                continue
            x = zeta[take]
            y = counts[take, gene]
            if n[row, gene] == 0:
                x_anchor[row, gene] = x[0]
                y_anchor[row, gene] = y[0]
            x_offset_sum[row, gene] += (x - x_anchor[row, gene]).sum(0)
            y_offset_sum[row, gene] += (y - y_anchor[row, gene]).sum()
            x_minimum[row, gene] = torch.minimum(x_minimum[row, gene], x.amin(0))
            x_maximum[row, gene] = torch.maximum(x_maximum[row, gene], x.amax(0))
            y_minimum[row, gene] = torch.minimum(y_minimum[row, gene], y.amin())
            y_maximum[row, gene] = torch.maximum(y_maximum[row, gene], y.amax())
            n[row, gene] += number
        case_ancestry = dict(case_id=case.case_id, patient_id=case.patient_id,
            support_ids=list(case.image.support_ids), assay_gene_ids=list(case.gene_ids),
            aligned_gene_ids=list(preprocessing.gene_ids),
            observed_entries_by_gene=observed.sum(0).tolist(),
            aligned_counts_sha256=_array_sha(counts),
            aligned_observed_sha256=_array_sha(observed),
            current_probe_sha256=first_probe_hashes[case.case_id])
        ancestry.append(case_ancestry)
        ancestry_by_case[case.case_id] = case_ancestry
        del zeta, counts, observed
        _check_deadline(deadline, costs)
    _charge(model, costs, "passes_completed")
    denominator = n.clamp_min(1).to(torch.float64)
    x_offset_mean = x_offset_sum / denominator[..., None]
    y_offset_mean = y_offset_sum / denominator
    a = x_anchor + x_offset_mean
    b = y_anchor + y_offset_mean
    variance_sum = torch.zeros_like(a)
    covariance_sum = torch.zeros_like(a)

    _charge(model, costs, "passes_started")
    for case in cases:
        _check_deadline(deadline, costs)
        if _versions(model) != state_versions:
            raise RuntimeError("Model state changed during moment compilation")
        counts, observed = align_case(case, preprocessing)
        expected_ancestry = ancestry_by_case[case.case_id]
        if (_array_sha(counts) != expected_ancestry["aligned_counts_sha256"]
                or _array_sha(observed) != expected_ancestry["aligned_observed_sha256"]):
            raise RuntimeError("Observed fitting set changed between moment passes")
        zeta = _probe(model, case, caches, width)
        _charge(model, costs, "probe_case_forwards")
        _charge(model, costs, "probe_support_forwards", case.image.n_supports)
        if _array_sha(zeta) != first_probe_hashes[case.case_id]:
            raise RuntimeError("Relation probe must be deterministic at one fixed model state")
        row = patient_index[case.patient_id]
        for gene in range(g):
            if n[row, gene] < 2:
                continue
            take = observed[:, gene]
            if not bool(take.any()):
                continue
            centered_x = (zeta[take] - x_anchor[row, gene]) - x_offset_mean[row, gene]
            centered_y = (counts[take, gene] - y_anchor[row, gene]) - y_offset_mean[row, gene]
            variance_sum[row, gene] += centered_x.square().sum(0)
            covariance_sum[row, gene] += (centered_x * centered_y[:, None]).sum(0)
        del zeta, counts, observed
        _check_deadline(deadline, costs)
    _charge(model, costs, "passes_completed")
    if _versions(model) != state_versions:
        raise RuntimeError("Model state changed during moment compilation")
    costs["seconds"] = time.monotonic() - started
    result = RelationMoments(a=a, v=variance_sum / denominator[..., None],
        C=covariance_sum / denominator[..., None], b=b, n=n, available=n >= 2,
        patient_ids=patient_ids, x_anchor=x_anchor, x_offset_mean=x_offset_mean,
        y_anchor=y_anchor, y_offset_mean=y_offset_mean,
        metadata=dict(schema="virtualst.native_relation_moments.v001",
            patient_ids=list(patient_ids), gene_ids=list(preprocessing.gene_ids),
            preprocessing_identity=preprocessing.identity, model_device=model_device,
            model_dtype="torch.float64", centering="first_observed_anchor_then_mean_offset",
            moment_definitions="coordinatewise_population_a_v_C_b_on_gene_specific_observed_sets",
            availability="n>=2", probe_passes=2, costs=costs,
            observed_set_ancestry=ancestry,
            degenerate_flags=dict(
                axis_order="patient_gene_probe_coordinate; gene axes follow gene_ids",
                constant_observed_counts=((n >= 2) & (y_minimum == y_maximum)).tolist(),
                constant_probe_coordinates=((n >= 2)[..., None]
                    & (x_minimum == x_maximum)).tolist(),
                zero_probe_variance_coordinates=((n >= 2)[..., None]
                    & (variance_sum == 0)).tolist(),
                zero_centered_relation=((n >= 2)
                    & (covariance_sum == 0).all(-1)).tolist(),
                precision="exact input equality for constants; float64 numerical zero for moments; no threshold or availability change"),
            retained_reference_image_graphs=0, retained_reference_probe_arrays=0))
    _check_deadline(deadline, costs)
    return result


def _adjoint(value, name, moments, row):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"Floating tensor {name} adjoint required")
    if tuple(value.shape) == tuple(moments.a.shape):
        value = value[row]
    elif tuple(value.shape) != tuple(moments.a.shape[1:]):
        raise ValueError(f"{name} must have [P,G,L] or this patient's [G,L] shape")
    value = value.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Nonfinite {name} adjoint")
    return value


def moment_vjp(moments, patient_id, zeta_cpu, counts, observed, da, dv, dC):
    """Sum R1 over observed genes; missing NaNs never enter arithmetic.

    da/dv/dC are total downstream moment adjoints, either [P,G,L] or [G,L].
    The output is detached CPU64 [N,L], to backward through a fresh probe graph.
    Stable stored anchor offsets implement zeta-a and Y-b even when the rounded
    public a/b cannot represent the smaller centering offset.
    """
    if not isinstance(moments, RelationMoments):
        raise TypeError("RelationMoments required")
    try:
        row = moments.patient_ids.index(patient_id)
    except ValueError as error:
        raise ValueError("Unknown moment patient ID") from error
    width = moments.a.shape[2]
    if (not isinstance(zeta_cpu, torch.Tensor) or zeta_cpu.device.type != "cpu"
            or zeta_cpu.dtype != torch.float64 or zeta_cpu.ndim != 2
            or zeta_cpu.shape[1] != width or not bool(torch.isfinite(zeta_cpu).all())):
        raise ValueError("Finite CPU64 probe [N,L] required")
    shape = (zeta_cpu.shape[0], moments.a.shape[1])
    if (not isinstance(counts, torch.Tensor) or counts.device.type != "cpu"
            or counts.dtype != torch.float64 or tuple(counts.shape) != shape
            or not isinstance(observed, torch.Tensor) or observed.device.type != "cpu"
            or observed.dtype != torch.bool or tuple(observed.shape) != shape):
        raise ValueError("Aligned CPU64 counts/CPU bool mask [N,G] required")
    if (not torch.equal(torch.isnan(counts), ~observed)
            or not bool(torch.isfinite(counts[observed]).all())
            or bool((counts[observed] < 0).any())):
        raise ValueError("Finite nonnegative observed counts and missing-only NaNs required")
    if bool((observed.sum(0) > moments.n[row]).any()):
        raise ValueError("Case observed membership exceeds the patient's compiled set")
    da, dv, dC = (_adjoint(value, name, moments, row)
                  for value, name in ((da, "da"), (dv, "dv"), (dC, "dC")))
    zeta_cpu = zeta_cpu.detach()
    counts = counts.detach()
    output = torch.zeros_like(zeta_cpu)
    with torch.no_grad():
        for gene in range(shape[1]):
            if not bool(moments.available[row, gene]):
                continue
            take = observed[:, gene]
            if not bool(take.any()):
                continue
            centered_x = (zeta_cpu[take] - moments.x_anchor[row, gene]) - moments.x_offset_mean[row, gene]
            centered_y = (counts[take, gene] - moments.y_anchor[row, gene]) - moments.y_offset_mean[row, gene]
            number = moments.n[row, gene].to(torch.float64)
            output[take] += (da[gene] + 2 * dv[gene] * centered_x
                             + dC[gene] * centered_y[:, None]) / number
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Nonfinite relation reference VJP")
    return output
