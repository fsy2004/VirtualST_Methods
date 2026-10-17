"""Deterministic training-only initial parameters; no optimization is performed.

Missing entries receive only the declared beta prior in the initializer.  That
completion never replaces the record's targets or observation mask in fitting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import math
import time
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class InitializationReceipt:
    method: str
    training_record_identity: str
    fit_source_groups: tuple[str, ...]
    held_source_groups: tuple[str, ...]
    selected_rows: tuple[int, ...]
    beta: float
    missing_fill: str
    amplitude_units: str
    profile_sha256: str
    initializer_calls: int = 1
    profile_initializations: int = 1
    neural_initializations: int = 0
    neural_forward_calls: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def validate_fit_sources(record, allowed_fit_sources: Iterable[str], held_sources=()):
    """Check source ancestry before consuming count values."""
    allowed = tuple(sorted(set(str(x) for x in allowed_fit_sources)))
    held = tuple(sorted(set(str(x) for x in held_sources)))
    if not allowed or any(not x for x in allowed + held):
        raise ValueError("nonempty allowed fitting source identities are required")
    if set(allowed) & set(held):
        raise ValueError("fitting and held source groups overlap")
    source = str(record.image.source_group)
    if source not in allowed or source in held:
        raise ValueError("training record source is outside the allowed fitting sources")
    record.validate_binding()
    return allowed, held


def _record_identity(record) -> str:
    value = record.identity
    return str(value() if callable(value) else value)


def initialize_profiles_from_training(
    record, n_profiles: int, *, allowed_fit_sources, held_sources=(), beta=0.001
):
    """Select deterministic diverse observable row compositions with prior fill.

    Start with the first eligible row, then greedily maximize squared distance to
    the closest selected composition; ties use row order. If K exceeds the number
    of eligible rows, cycle those rows. No fitted gene completion is introduced.
    """
    start = time.monotonic()
    allowed, held = validate_fit_sources(record, allowed_fit_sources, held_sources)
    if isinstance(n_profiles, bool) or int(n_profiles) != n_profiles or n_profiles < 1:
        raise ValueError("n_profiles must be a positive integer")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("a finite positive profile beta prior is required")
    y = np.asarray(record.targets, dtype=np.float64)
    observed = np.asarray(record.observed, dtype=bool)
    weights = np.asarray(record.weights, dtype=np.float64)
    candidates = np.flatnonzero(observed.any(axis=1) & (weights > 0))
    if candidates.size == 0:
        raise ValueError("initialization requires a positively weighted observed row")
    filled = np.where(observed[candidates], y[candidates], 0.0) + float(beta)
    compositions = filled / filled.sum(axis=1, keepdims=True)
    chosen_local = [0]
    while len(chosen_local) < min(int(n_profiles), len(candidates)):
        distances = np.min(
            ((compositions[:, None, :] - compositions[chosen_local][None, :, :]) ** 2).sum(axis=2),
            axis=1,
        )
        distances[chosen_local] = -1.0
        chosen_local.append(int(np.argmax(distances)))
    rows = tuple(int(candidates[chosen_local[k % len(chosen_local)]]) for k in range(int(n_profiles)))
    B = np.stack([(np.where(observed[i], y[i], 0.0) + beta) for i in rows])
    B /= B.sum(axis=1, keepdims=True)
    B = np.frombuffer(np.ascontiguousarray(B, dtype=np.float64).tobytes(), dtype=np.float64).reshape(B.shape)
    receipt = InitializationReceipt(
        method="deterministic_diverse_observed_rows_beta_prior",
        training_record_identity=_record_identity(record),
        fit_source_groups=allowed, held_source_groups=held, selected_rows=rows,
        beta=float(beta), missing_fill="missing=beta; observed=count+beta; initialization_only",
        amplitude_units="not_initialized", profile_sha256=hashlib.sha256(B.tobytes()).hexdigest(),
        seconds=time.monotonic() - start,
    )
    return B, receipt


def initialize_from_training(record, model, *, allowed_fit_sources, held_sources=(), beta=0.001):
    """Set B and one common amplitude scale, preserving all seeded neural gates.

    Weighted prior-filled panel totals and the current A*a totals determine one
    scalar amplitude multiplier. Thus a is expressed per declared A unit even
    when support row masses differ. This is an initialization convention for
    missing genes, not an estimate substituted into the fitting objective.
    """
    start = time.monotonic()
    B, receipt = initialize_profiles_from_training(
        record, model.n_profiles, allowed_fit_sources=allowed_fit_sources,
        held_sources=held_sources, beta=beta,
    )
    if B.shape[1] != model.n_genes:
        raise ValueError("model and training panel have different gene dimensions")
    model.eval()
    model.set_profiles(B)
    pixels = torch.as_tensor(np.array(record.image.pixels, copy=True), dtype=torch.float64)
    with torch.no_grad():
        a = model.components(pixels)["a"].detach().cpu().numpy().reshape(-1, 1)
    native_total = np.asarray(record.image.operator.forward(a), dtype=np.float64).reshape(-1)
    observed = np.asarray(record.observed, dtype=bool)
    y = np.asarray(record.targets, dtype=np.float64)
    weights = np.asarray(record.weights, dtype=np.float64)
    eligible = observed.any(axis=1) & (weights > 0)
    # Prior mass is used for all genes, including missing entries, solely here.
    filled_totals = (np.where(observed, y, 0.0) + float(beta)).sum(axis=1)
    numerator = float(np.dot(weights[eligible], filled_totals[eligible]))
    denominator = float(np.dot(weights[eligible], native_total[eligible]))
    if numerator <= 0 or denominator <= 0 or not math.isfinite(numerator / denominator):
        raise ValueError("initial amplitude is nonpositive or nonfinite")
    old_bias = float(model.amplitude_head.bias.detach().cpu().reshape(-1)[0])
    model.set_amplitude_bias(old_bias + math.log(numerator / denominator))
    receipt = replace(
        receipt, amplitude_units="selected_panel_counts_per_declared_A_reference_unit",
        neural_initializations=1, neural_forward_calls=1, seconds=time.monotonic() - start,
    )
    # The immutable receipt contains metadata only; B and learned bias live in model state.
    model._initialization_receipt = receipt
    return receipt
