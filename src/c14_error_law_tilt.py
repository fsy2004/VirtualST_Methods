"""C14-A1: finite-particle, report-targeted native error-law tilting.

This module evaluates supplied native packets. It creates no scientific law,
patient roles, particles, report bank, or measurements. All arrays use
[support, program] order; particles add a leading particle axis.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import math
import time
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


DELTA = 1e-8
RIDGES = (1e-4, 1e-2, 1.0)
EPSILONS = (0.02, 0.05, 0.10, 0.20)
ARMS = ("base", "shared_native", "flex_native", "flex_event_native",
        "direct", "candidate")
KINDS = ("C", "G", "H")


def _finite(x: object, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _fraction(x: object) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, str)):
        return Fraction(x)
    raise ValueError("linear coefficients and thresholds require exact rationals")


@dataclass(frozen=True)
class Atom:
    id: str
    template_id: str
    kind: str
    supports: tuple[str, ...]
    threshold: Fraction
    direction: str = "gt"  # gt or lt
    strict: bool = True
    linear_terms: tuple[tuple[str, str, Fraction], ...] = ()
    variance_program: tuple[tuple[str, float], ...] = ()
    variance_area: tuple[tuple[str, float], ...] = ()
    refinement_family: str | None = None
    nonleaf: bool = False


@dataclass(frozen=True)
class Report:
    id: str
    atom_ids: tuple[str, ...]
    template_id: str = ""  # verified/replaced by the canonical atom-template set


@dataclass(frozen=True)
class Packet:
    patient_id: str
    role: str
    source_hash: str
    predictor_hash: str
    particle_hash: str
    measurement_transform_id: str
    support_ids: tuple[str, ...]
    program_ids: tuple[str, ...]
    areas: object
    physical_costs: object
    mu: object
    particles: object
    particle_ids: tuple[str, ...]
    base_weights: object
    atoms: tuple[Atom, ...]
    reports: tuple[Report, ...]
    aliases: Mapping[str, str]
    frozen_template_scales: Mapping[str, float]
    cost_cap: float
    truth: object | None = None


def _operator_key(atom: Atom, include_threshold: bool = True) -> tuple:
    if atom.kind in ("C", "G"):
        terms: dict[tuple[str, str], Fraction] = {}
        for support, program, coefficient in atom.linear_terms:
            key = (support, program)
            terms[key] = terms.get(key, Fraction(0)) + _fraction(coefficient)
        terms = {k: v for k, v in terms.items() if v}
        if not terms:
            raise ValueError("linear atom has zero operator")
        ordered = tuple(sorted(terms.items()))
        pivot = abs(ordered[0][1])
        normalized = tuple((key, coefficient / pivot) for key, coefficient in ordered)
        threshold = _fraction(atom.threshold) / pivot
        base = (atom.kind, atom.direction, normalized, tuple(sorted(atom.supports)))
    elif atom.kind == "H":
        programs = tuple(sorted((p, float(v)) for p, v in atom.variance_program))
        areas = tuple(sorted((s, float(v)) for s, v in atom.variance_area))
        base = (atom.kind, atom.direction, tuple(sorted(atom.supports)),
                programs, areas, "population")
        threshold = _fraction(atom.threshold)
    else:
        raise ValueError("unknown atom kind")
    return base + ((threshold, atom.strict) if include_threshold else ())


def _validate_atom(atom: Atom, packet: Packet) -> None:
    if not atom.id or not atom.template_id or atom.kind not in KINDS:
        raise ValueError("atom requires canonical ID, template and C/G/H kind")
    if atom.direction not in ("gt", "lt") or not isinstance(atom.strict, bool):
        raise ValueError("invalid atom threshold convention")
    if not atom.supports or len(set(atom.supports)) != len(atom.supports):
        raise ValueError("atom supports must be unique and nonempty")
    if not set(atom.supports) <= set(packet.support_ids):
        raise ValueError("atom references unknown physical support")
    if atom.kind in ("C", "G"):
        if atom.variance_program or atom.variance_area:
            raise ValueError("linear atom has variance metadata")
        if set(s for s, _, _ in atom.linear_terms) != set(atom.supports):
            raise ValueError("linear support/operator mismatch")
        if not set(p for _, p, _ in atom.linear_terms) <= set(packet.program_ids):
            raise ValueError("linear atom references unknown program")
    else:
        if atom.linear_terms:
            raise ValueError("variance atom has linear terms")
        if (len({s for s, _ in atom.variance_area}) != len(atom.variance_area)
                or len({p for p, _ in atom.variance_program}) != len(atom.variance_program)):
            raise ValueError("duplicate variance support/program weight")
        if set(s for s, _ in atom.variance_area) != set(atom.supports):
            raise ValueError("variance support/area mismatch")
        if set(p for p, _ in atom.variance_program) != set(packet.program_ids):
            raise ValueError("variance program transform must be explicit")
        a = _finite([v for _, v in atom.variance_area], "variance area")
        v = _finite([v for _, v in atom.variance_program], "program transform")
        if np.any(a < 0) or not np.isclose(a.sum(), 1, atol=1e-12, rtol=0) or not np.any(v):
            raise ValueError("variance requires normalized areas and nonzero transform")
    _operator_key(atom)


def canonicalize(packet: Packet, *, allow_empty: bool = False) -> Packet:
    """Validate packet, then resolve declared aliases and report refinements.

    Alias metadata must match the entire predicate and physical support cost.
    Threshold refinements are collapsed within a report, preserving weak-only
    reports as distinct possible actions. Atom descriptors use only atoms in
    the resulting unique complete-report library.
    """
    if packet.role not in ("fit", "tune", "cal", "eval", "deploy"):
        raise ValueError("undeclared patient role")
    if any(not x for x in (packet.patient_id, packet.source_hash,
                          packet.predictor_hash, packet.particle_hash,
                          packet.measurement_transform_id)):
        raise ValueError("packet identity/provenance is required")
    ns, ng = len(packet.support_ids), len(packet.program_ids)
    if not ns or not ng or len(set(packet.support_ids)) != ns or len(set(packet.program_ids)) != ng:
        raise ValueError("support/program IDs must be nonempty unique")
    area = _finite(packet.areas, "areas")
    costs = _finite(packet.physical_costs, "physical costs")
    mu = _finite(packet.mu, "nominal field")
    y = _finite(packet.particles, "particles")
    pi = _finite(packet.base_weights, "base weights")
    if area.shape != (ns,) or np.any(area <= 0) or costs.shape != (ns,) or np.any(costs < 0):
        raise ValueError("invalid area/cost arrays")
    if mu.shape != (ns, ng) or y.ndim != 3 or y.shape[1:] != mu.shape:
        raise ValueError("native arrays must be support-by-program")
    k = len(y)
    if not 1 <= k <= 64 or len(packet.particle_ids) != k or len(set(packet.particle_ids)) != k:
        raise ValueError("K must be 1..64 with unique particle IDs")
    if pi.shape != (k,) or np.any(pi <= 0) or not np.isclose(pi.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("base particle weights must be positive and sum to one")
    if not np.isfinite(packet.cost_cap) or packet.cost_cap < 0:
        raise ValueError("physical cost cap must be nonnegative")
    truth = None if packet.truth is None else _finite(packet.truth, "native truth")
    if truth is not None and truth.shape != mu.shape:
        raise ValueError("truth/native geometry mismatch")
    if packet.role in ("fit", "tune", "cal", "eval") and truth is None:
        raise ValueError("supervised role requires native truth")
    order = np.argsort(np.asarray(packet.particle_ids), kind="stable")
    ids = tuple(packet.particle_ids[int(i)] for i in order)
    y, pi = y[order].copy(), pi[order].copy()
    pi /= pi.sum()  # accepted <=1e-12 representational roundoff only
    raw_atoms = {a.id: a for a in packet.atoms}
    if len(raw_atoms) != len(packet.atoms) or len(raw_atoms) > 64:
        raise ValueError("atom IDs must be unique and count <=64")
    for atom in raw_atoms.values():
        _validate_atom(atom, packet)
        if not atom_truth(atom, mu, packet):
            raise ValueError("nominal field must satisfy every declared atom")
    aliases = dict(packet.aliases)
    if not set(aliases) <= set(raw_atoms) or not set(aliases.values()) <= set(raw_atoms):
        raise ValueError("alias manifest references unknown atom")
    def representative(aid: str) -> str:
        seen = set()
        while aid in aliases:
            if aid in seen:
                raise ValueError("alias cycle")
            seen.add(aid)
            aid = aliases[aid]
        return aid
    for aid in aliases:
        a, b = raw_atoms[aid], raw_atoms[representative(aid)]
        if (_operator_key(a) != _operator_key(b) or a.nonleaf != b.nonleaf
                or sum(costs[packet.support_ids.index(s)] for s in a.supports)
                != sum(costs[packet.support_ids.index(s)] for s in b.supports)):
            raise ValueError("alias full predicate/support cost conflict")
    families: dict[str, tuple] = {}
    for a in raw_atoms.values():
        if a.refinement_family is not None:
            key = _operator_key(a, include_threshold=False)
            old = families.setdefault(a.refinement_family, key)
            if old != key:
                raise ValueError("conflicting refinement-family metadata")
    if len(packet.reports) > 64:
        raise ValueError("report library exceeds64")
    canonical_reports: dict[tuple[str, ...], Report] = {}
    for report in packet.reports:
        if not report.id or not report.atom_ids:
            raise ValueError("complete report needs ID and atoms")
        if not set(report.atom_ids) <= set(raw_atoms):
            raise ValueError("report references unknown atom")
        resolved = {representative(aid) for aid in report.atom_ids}
        by_family: dict[str, str] = {}
        keep: set[str] = set()
        for aid in sorted(resolved):
            a = raw_atoms[aid]
            if a.refinement_family is None:
                keep.add(aid)
                continue
            prev = by_family.get(a.refinement_family)
            if prev is None:
                by_family[a.refinement_family] = aid
            else:
                b = raw_atoms[prev]
                av, bv = _operator_key(a)[-2], _operator_key(b)[-2]
                # Same family fixes direction/operator. At equal threshold,
                # strict is the stronger predicate.
                stronger = (av > bv if a.direction == "gt" else av < bv)
                if av == bv:
                    stronger = a.strict and not b.strict
                if stronger:
                    by_family[a.refinement_family] = aid
        keep.update(by_family.values())
        key = tuple(sorted(keep))
        template = "&".join(sorted(raw_atoms[i].template_id for i in key))
        canonical_reports.setdefault(key, Report("R:" + "|".join(key), key, template))
    reports = tuple(sorted(canonical_reports.values(), key=lambda r: r.id))
    if not reports and not allow_empty:
        raise ValueError("empty fit/tune report family")
    active_ids = sorted({aid for r in reports for aid in r.atom_ids})
    active_atoms = tuple(raw_atoms[aid] for aid in active_ids)
    if len(active_atoms) > 64:
        raise ValueError("canonical atom bank exceeds64")
    for a in (area, costs, mu, y, pi, truth):
        if a is not None:
            a.setflags(write=False)
    return replace(packet, areas=area, physical_costs=costs, mu=mu,
                   particles=y, particle_ids=ids, base_weights=pi,
                   truth=truth, atoms=active_atoms, reports=reports,
                   aliases={}, frozen_template_scales=dict(packet.frozen_template_scales))


def atom_margin(atom: Atom, field: np.ndarray, packet: Packet) -> float:
    ix = {s: i for i, s in enumerate(packet.support_ids)}
    jx = {g: j for j, g in enumerate(packet.program_ids)}
    if atom.kind in ("C", "G"):
        key = _operator_key(atom)
        terms = key[2]
        value = sum(float(coef) * field[ix[s], jx[g]] for (s, g), coef in terms)
        threshold = float(key[-2])
    else:
        areas = dict(atom.variance_area)
        programs = dict(atom.variance_program)
        values = np.asarray([sum(v * field[ix[s], jx[g]] for g, v in programs.items())
                             for s in atom.supports])
        weights = np.asarray([areas[s] for s in atom.supports])
        mean = float(np.dot(weights, values))
        value = float(np.dot(weights, (values - mean) ** 2))
        threshold = float(_fraction(atom.threshold))
    return value - threshold if atom.direction == "gt" else threshold - value


def atom_truth(atom: Atom, field: np.ndarray, packet: Packet) -> bool:
    margin = atom_margin(atom, field, packet)
    return margin > 0 if atom.strict else margin >= 0


def weighted_median(values: object, weights: object) -> float:
    v, w = _finite(values, "median values"), _finite(weights, "median weights")
    if v.ndim != 1 or w.shape != v.shape or len(v) == 0 or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("invalid weighted median inputs")
    order = np.argsort(v, kind="stable")
    j = int(np.searchsorted(np.cumsum(w[order]) / w.sum(), .5, side="left"))
    return float(v[order[min(j, len(v) - 1)]])


def weighted_mad(values: object, weights: object) -> float:
    med = weighted_median(values, weights)
    return weighted_median(np.abs(_finite(values, "MAD values") - med), weights)


def _mean_sd(rows: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = weights / weights.sum()
    mean = weights @ rows
    sd = np.sqrt(weights @ ((rows - mean) ** 2))
    sd[np.all(rows == rows[0], axis=0)] = 0.
    return mean, sd


@dataclass(frozen=True)
class Scales:
    native: np.ndarray
    atom: Mapping[str, float]
    phi_mean: np.ndarray
    phi_sd: np.ndarray
    psi_mean: np.ndarray
    psi_sd: np.ndarray


def _raw_phi(packet: Packet, atom_scales: Mapping[str, float]) -> np.ndarray:
    margins = [atom_margin(a, packet.mu, packet) / atom_scales[a.template_id]
               for a in packet.atoms]
    return np.asarray([1., float(np.median(margins)),
                       math.log1p(float(np.sum(packet.areas)))])


def _raw_psi(packet: Packet, native_scale: np.ndarray) -> np.ndarray:
    area = packet.areas / packet.areas.sum()
    displacement = (packet.particles - packet.mu) / native_scale[None, None, :]
    mean = np.einsum("s,ksp->k", area, displacement) / len(packet.program_ids)
    square = np.einsum("s,ksp->k", area, displacement ** 2) / len(packet.program_ids)
    cols = [mean, square]
    for kind in KINDS:
        atoms = [a for a in packet.atoms if a.kind == kind]
        cols.append(np.asarray([np.mean([not atom_truth(a, y, packet) for a in atoms])
                                if atoms else 0. for y in packet.particles]))
    cols.append(np.asarray([np.mean([not all(atom_truth(next(a for a in packet.atoms if a.id == aid), y, packet)
                                                for aid in r.atom_ids) for r in packet.reports])
                            if packet.reports else 0. for y in packet.particles]))
    return np.column_stack(cols)


def fit_scales(packets: Sequence[Packet]) -> Scales:
    if not packets or any(p.role != "fit" or not p.reports for p in packets):
        raise ValueError("nonempty weighting-fit role required")
    if len({p.patient_id for p in packets}) != len(packets):
        raise ValueError("duplicate fit patient")
    program_ids = packets[0].program_ids
    if any(p.program_ids != program_ids or p.measurement_transform_id != packets[0].measurement_transform_id
           for p in packets):
        raise ValueError("native programs/transform disagree")
    native = []
    for j in range(len(program_ids)):
        values, weights = [], []
        for p in packets:
            values.extend((p.truth[:, j] - p.mu[:, j]).tolist())
            weights.extend((p.areas / p.areas.sum() / len(packets)).tolist())
        native.append(max(weighted_mad(values, weights), 1e-6))
    native = np.asarray(native)
    templates = sorted({a.template_id for p in packets for a in p.atoms})
    atom_scale: dict[str, float] = {}
    for template in templates:
        values, weights = [], []
        for p in packets:
            matching = [a for a in p.atoms if a.template_id == template]
            if matching:
                values.extend(atom_margin(a, p.truth, p) for a in matching)
                weights.extend([1 / (len(packets) * len(matching))] * len(matching))
        atom_scale[template] = max(weighted_mad(values, weights), 1e-6)
    for p in packets:
        for template, value in p.frozen_template_scales.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError("invalid frozen atom scale")
            atom_scale.setdefault(template, float(value))
    phi_rows = np.vstack([_raw_phi(p, atom_scale) for p in packets])
    phi_mean, phi_sd = _mean_sd(phi_rows[:, 1:], np.ones(len(packets)))
    psi_rows = np.vstack([_raw_psi(p, native) for p in packets])
    psi_weights = np.concatenate([p.base_weights / len(packets) for p in packets])
    psi_mean, psi_sd = _mean_sd(psi_rows, psi_weights)
    return Scales(native, atom_scale, phi_mean, phi_sd, psi_mean, psi_sd)


def descriptors(packet: Packet, scales: Scales) -> tuple[np.ndarray, np.ndarray]:
    atom_scales = dict(scales.atom)
    for template, value in packet.frozen_template_scales.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError("invalid independently frozen atom scale")
        if template in atom_scales and not np.isclose(value, atom_scales[template], atol=0, rtol=1e-12):
            raise ValueError("packet atom scale conflicts with fitted scale")
        atom_scales.setdefault(template, float(value))
    missing = {a.template_id for a in packet.atoms} - atom_scales.keys()
    if missing:
        raise ValueError(f"unseen atom templates lack frozen scale: {sorted(missing)}")
    raw_phi = _raw_phi(packet, atom_scales)
    phi = np.r_[1., np.divide(raw_phi[1:] - scales.phi_mean, scales.phi_sd,
                             out=np.zeros(2), where=scales.phi_sd > 0)]
    raw_psi = _raw_psi(packet, scales.native)
    psi = np.divide(raw_psi - scales.psi_mean, scales.psi_sd,
                    out=np.zeros_like(raw_psi), where=scales.psi_sd > 0)
    return phi, psi


@dataclass(frozen=True)
class Prepared:
    packet: Packet
    phi: np.ndarray
    psi: np.ndarray
    atom_events: np.ndarray  # [atom, particle]
    report_events: np.ndarray  # [report, particle]
    atom_labels: np.ndarray | None
    report_labels: np.ndarray | None
    native_log_kernel: np.ndarray | None
    atom_features: np.ndarray
    report_features: np.ndarray
    atom_costs: np.ndarray
    report_costs: np.ndarray


def support_union_cost(packet: Packet, atom_ids: Sequence[str]) -> float:
    atom_map = {a.id: a for a in packet.atoms}
    supports = {s for aid in atom_ids for s in atom_map[aid].supports}
    return float(sum(packet.physical_costs[packet.support_ids.index(s)] for s in supports))


def _direct_base_features(packet: Packet, phi: np.ndarray, event: np.ndarray,
                          margins: np.ndarray, atom_ids: Sequence[str],
                          cost: float) -> np.ndarray:
    atom_map = {a.id: a for a in packet.atoms}
    atoms = [atom_map[i] for i in atom_ids]
    m = np.min(margins, axis=0)
    mean = float(packet.base_weights @ m)
    sd = math.sqrt(float(packet.base_weights @ ((m - mean) ** 2)))
    k = len(atoms)
    fractions = [sum(a.kind == kind for a in atoms) / k for kind in KINDS]
    fractions.append(sum(a.nonleaf for a in atoms) / k)
    f = np.asarray([1., phi[1], phi[2], float(packet.base_weights @ event),
                    mean, sd, cost / packet.cost_cap if packet.cost_cap > 0 else 0.,
                    float(k), *fractions])
    return np.r_[f, phi[1] * f[3:12], phi[2] * f[3:12]]


def prepare(packet: Packet, scales: Scales) -> Prepared:
    phi, psi = descriptors(packet, scales)
    atoms = packet.atoms
    ai = {a.id: i for i, a in enumerate(atoms)}
    atom_events = np.asarray([[atom_truth(a, y, packet) for y in packet.particles]
                              for a in atoms], dtype=np.float64).reshape(len(atoms), len(packet.particles))
    report_events = np.asarray([np.prod(atom_events[[ai[aid] for aid in r.atom_ids]], axis=0)
                                for r in packet.reports], dtype=np.float64).reshape(len(packet.reports), len(packet.particles))
    atom_labels = report_labels = ell = None
    if packet.truth is not None:
        atom_labels = np.asarray([atom_truth(a, packet.truth, packet) for a in atoms], dtype=np.float64)
        report_labels = np.asarray([np.prod(atom_labels[[ai[aid] for aid in r.atom_ids]])
                                    for r in packet.reports], dtype=np.float64)
        displacement = (packet.truth[None, :, :] - packet.particles) / scales.native[None, None, :]
        norm = np.log(2 * np.pi * scales.native ** 2)
        ell = -.5 * np.sum(displacement ** 2 + norm[None, None, :], axis=(1, 2))
    atom_margins = np.asarray([[atom_margin(a, y, packet) / scales.atom.get(
        a.template_id, packet.frozen_template_scales.get(a.template_id, np.nan))
        for y in packet.particles] for a in atoms]).reshape(len(atoms), len(packet.particles))
    atom_costs = np.asarray([support_union_cost(packet, (a.id,)) for a in atoms])
    report_costs = np.asarray([support_union_cost(packet, r.atom_ids) for r in packet.reports])
    atom_features = np.asarray([_direct_base_features(packet, phi, atom_events[i],
        atom_margins[i:i+1], (a.id,), atom_costs[i]) for i, a in enumerate(atoms)]).reshape(len(atoms), 30)
    report_features = np.asarray([_direct_base_features(packet, phi, report_events[i],
        atom_margins[[ai[aid] for aid in r.atom_ids]], r.atom_ids, report_costs[i])
        for i, r in enumerate(packet.reports)]).reshape(len(packet.reports), 30)
    return Prepared(packet, phi, psi, atom_events, report_events, atom_labels,
                    report_labels, ell, atom_features, report_features,
                    atom_costs, report_costs)


def _probability_loss(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed BCE and exact derivative with respect to unsmoothed p."""
    z = (p + DELTA) / (1 + 2 * DELTA)
    loss = -y * np.log(z) - (1 - y) * np.log1p(-z)
    derivative = (z - y) / (z * (1 - z) * (1 + 2 * DELTA))
    return loss, derivative


def unsmoothed_log_score(p: np.ndarray, y: np.ndarray) -> float:
    p, y = _probability_roundoff_guard(p), np.asarray(y)
    correct = np.where(y == 1, p, 1 - p)
    if np.any(correct == 0):
        return math.inf
    return float(-np.mean(np.log(correct)))


def _probability_roundoff_guard(values: object) -> np.ndarray:
    """Remove only <=1e-12 floating summation error, identically for all arms."""
    a = _finite(values, "event probabilities")
    if np.any(a < -1e-12) or np.any(a > 1 + 1e-12):
        raise ValueError("probability outside [0,1] beyond numerical roundoff")
    return np.clip(a, 0., 1.)


def parameter_count(arm: str, particle_count: int) -> int:
    if arm in ("candidate", "shared_native"):
        return 18
    if arm in ("flex_native", "flex_event_native"):
        return 18 + 3 * (particle_count - 1)
    raise ValueError("arm has no native tilt parameters")


def _weights(prep: Prepared, parameters: np.ndarray, arm: str) -> tuple[np.ndarray, np.ndarray]:
    k = len(prep.packet.particle_ids)
    theta = parameters[:18].reshape(3, 6)
    logits = np.log(prep.packet.base_weights) + prep.psi @ theta.T @ prep.phi
    if arm in ("flex_native", "flex_event_native"):
        logits = logits.copy()
        logits[1:] += parameters[18:].reshape(k - 1, 3) @ prep.phi
    logw = logits - logsumexp(logits)
    return np.exp(logw), logw


def native_objective_gradient(prepared: Sequence[Prepared], arm: str,
                              parameters: object, ridge: float) -> tuple[float, np.ndarray]:
    """Equal-patient objective and analytic gradient for a native-tilt arm."""
    if not prepared or arm not in ("candidate", "shared_native", "flex_native", "flex_event_native"):
        raise ValueError("invalid native fit")
    d = parameter_count(arm, len(prepared[0].packet.particle_ids))
    x = _finite(parameters, "parameters")
    if x.shape != (d,) or any(len(p.packet.particle_ids) != len(prepared[0].packet.particle_ids)
                           or p.packet.particle_ids != prepared[0].packet.particle_ids for p in prepared):
        raise ValueError("native dimensions/particle identities disagree")
    event_factor = 1. if arm in ("candidate", "flex_event_native") else 0.
    native_factor = .01 if event_factor else 1.
    objective = ridge * float(x @ x) / 2
    gradient = ridge * x.copy()
    for prep in prepared:
        if prep.report_labels is None or prep.native_log_kernel is None or not len(prep.packet.reports):
            raise ValueError("fit patient lacks report/native truth")
        w, logw = _weights(prep, x, arm)
        dz = np.zeros_like(w)
        if event_factor:
            q = prep.report_events @ w
            losses, deriv = _probability_loss(q, prep.report_labels)
            objective += float(np.mean(losses)) / len(prepared)
            dz += ((deriv / len(q)) @ (prep.report_events - q[:, None])) * w / len(prepared)
        d_native = prep.packet.mu.size
        posterior = np.exp(logw + prep.native_log_kernel - logsumexp(logw + prep.native_log_kernel))
        objective += native_factor * float(-logsumexp(logw + prep.native_log_kernel)) / (len(prepared) * d_native)
        dz += native_factor * (w - posterior) / (len(prepared) * d_native)
        gradient[:18] += np.outer(prep.phi, dz @ prep.psi).ravel()
        if d > 18:
            gradient[18:] += np.outer(dz[1:], prep.phi).ravel()
    return objective, gradient


@dataclass(frozen=True)
class FeatureScaler:
    mean: np.ndarray
    sd: np.ndarray


def fit_feature_scaler(prepared: Sequence[Prepared], head: str) -> FeatureScaler:
    if not prepared or head not in ("atom", "report"):
        raise ValueError("nonempty direct fitting head required")
    rows, weights = [], []
    for prep in prepared:
        f = prep.atom_features if head == "atom" else prep.report_features
        if not len(f):
            raise ValueError("empty fit object family")
        rows.append(f)
        weights.extend([1 / (len(prepared) * len(f))] * len(f))
    mean, sd = _mean_sd(np.vstack(rows), np.asarray(weights))
    mean[[0, 8, 9, 10, 11]] = 0.
    sd[[0, 8, 9, 10, 11]] = 1.
    return FeatureScaler(mean, sd)


def standardized_features(features: np.ndarray, scaler: FeatureScaler) -> np.ndarray:
    return np.divide(features - scaler.mean, scaler.sd,
                     out=np.zeros_like(features), where=scaler.sd > 0)


def _templates(prepared: Sequence[Prepared], head: str) -> tuple[str, ...]:
    return tuple(sorted({obj.template_id for p in prepared for obj in
                         (p.packet.atoms if head == "atom" else p.packet.reports)}))


def _direct_design(prep: Prepared, head: str, scaler: FeatureScaler,
                   templates: tuple[str, ...]) -> np.ndarray:
    obj = prep.packet.atoms if head == "atom" else prep.packet.reports
    features = prep.atom_features if head == "atom" else prep.report_features
    if not set(o.template_id for o in obj) <= set(templates):
        raise ValueError("unseen direct template lacks frozen coefficient")
    tail = np.zeros((len(obj), max(0, len(templates) - 1)))
    for i, o in enumerate(obj):
        j = templates.index(o.template_id)
        if j:
            tail[i, j - 1] = 1
    return np.column_stack((standardized_features(features, scaler), tail))


def direct_objective_gradient(prepared: Sequence[Prepared], head: str,
                              scaler: FeatureScaler, templates: tuple[str, ...],
                              parameters: object, ridge: float) -> tuple[float, np.ndarray]:
    x = _finite(parameters, "direct parameters")
    if x.shape != (30 + len(templates) - 1,):
        raise ValueError("direct coefficient dimension mismatch")
    objective = ridge * float(x @ x) / 2
    gradient = ridge * x.copy()
    for prep in prepared:
        design = _direct_design(prep, head, scaler, templates)
        labels = prep.atom_labels if head == "atom" else prep.report_labels
        if labels is None or not len(labels):
            raise ValueError("direct fit lacks labels/objects")
        p = expit(design @ x)
        losses, derivative = _probability_loss(p, labels)
        objective += float(np.mean(losses)) / len(prepared)
        gradient += design.T @ (derivative * p * (1 - p)) / (len(prepared) * len(labels))
    return objective, gradient


@dataclass(frozen=True)
class StartReceipt:
    arm: str
    ridge: float
    start: int
    success: bool
    objective: float | None
    message: str


def _optimize(fn, count: int, arm: str, ridge: float) -> tuple[np.ndarray, tuple[StartReceipt, ...]]:
    basis = .02 * np.cos(np.arange(1, count + 1))
    starts = (np.zeros(count), basis, -basis)
    eligible: list[tuple[float, float, tuple[float, ...], np.ndarray]] = []
    receipts = []
    for i, start in enumerate(starts):
        try:
            result = minimize(fn, start, method="L-BFGS-B", jac=True,
                              bounds=[(-8., 8.)] * count,
                              options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-7})
            x = np.asarray(result.x)
            value, gradient = fn(x)
            ok = bool(result.success and np.isfinite(x).all() and np.isfinite(value)
                      and np.isfinite(gradient).all() and np.all(np.abs(x) <= 8 + 1e-12))
            receipts.append(StartReceipt(arm, ridge, i, ok, float(value) if np.isfinite(value) else None,
                                         str(result.message)))
            if ok:
                eligible.append((float(value), float(np.linalg.norm(x)), tuple(x), x.copy()))
        except Exception as exc:
            receipts.append(StartReceipt(arm, ridge, i, False, None, repr(exc)))
    if not eligible:
        raise RuntimeError(f"all optimizer starts invalid for {arm}, ridge={ridge}: {receipts}")
    minimum = min(item[0] for item in eligible)
    candidates = [item for item in eligible if item[0] <= minimum + 1e-10]
    return min(candidates, key=lambda item: (item[1], item[2]))[3], tuple(receipts)


@dataclass(frozen=True)
class Model:
    arm: str
    ridge: float | None
    parameters: np.ndarray | None
    atom_parameters: np.ndarray | None = None
    report_parameters: np.ndarray | None = None
    atom_scaler: FeatureScaler | None = None
    report_scaler: FeatureScaler | None = None
    atom_templates: tuple[str, ...] = ()
    report_templates: tuple[str, ...] = ()


def probabilities(prep: Prepared, model: Model) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return raw atom, corrected report, raw report probabilities."""
    if model.arm == "direct":
        xa = _direct_design(prep, "atom", model.atom_scaler, model.atom_templates)
        xr = _direct_design(prep, "report", model.report_scaler, model.report_templates)
        atom = expit(xa @ model.atom_parameters)
        raw = expit(xr @ model.report_parameters)
        index = {a.id: i for i, a in enumerate(prep.packet.atoms)}
        corrected = np.asarray([min(raw[j], *(atom[index[aid]] for aid in r.atom_ids))
                                for j, r in enumerate(prep.packet.reports)])
        return atom, corrected, raw
    w = prep.packet.base_weights if model.arm == "base" else _weights(prep, model.parameters, model.arm)[0]
    return prep.atom_events @ w, prep.report_events @ w, None


def _tune_score(prepared: Sequence[Prepared], model: Model) -> float:
    scores = []
    for prep in prepared:
        _, reports, _ = probabilities(prep, model)
        scores.append(unsmoothed_log_score(reports, prep.report_labels))
    return float(np.mean(scores))


@dataclass(frozen=True)
class FitBundle:
    scales: Scales
    models: Mapping[str, Model]
    starts: tuple[StartReceipt, ...]
    tuning_scores: Mapping[str, Mapping[float, float]]
    predictor_hash: str
    measurement_transform_id: str
    fit_patient_ids: tuple[str, ...]
    tune_patient_ids: tuple[str, ...]
    particle_ids: tuple[str, ...]
    program_ids: tuple[str, ...]


def fit_six(fit_packets: Sequence[Packet], tune_packets: Sequence[Packet]) -> FitBundle:
    """Fit exactly the candidate, base law and five genuine controls."""
    fit = [canonicalize(p) for p in fit_packets]
    tune = [canonicalize(p) for p in tune_packets]
    if not fit or not tune or any(p.role != "fit" for p in fit) or any(p.role != "tune" for p in tune):
        raise ValueError("separate nonempty fit/tuning roles required")
    ids = [p.patient_id for p in fit + tune]
    if len(ids) != len(set(ids)):
        raise ValueError("fit/tuning patient overlap")
    predictor = fit[0].predictor_hash
    transform = fit[0].measurement_transform_id
    if any(p.predictor_hash != predictor or p.measurement_transform_id != transform for p in fit + tune):
        raise ValueError("common independently frozen predictor/transform required")
    if any(p.particle_ids != fit[0].particle_ids for p in fit + tune):
        raise ValueError("canonical named particle dictionary differs")
    if any(p.program_ids != fit[0].program_ids for p in fit + tune):
        raise ValueError("program identities/order differ")
    scales = fit_scales(fit)
    fprep, tprep = [prepare(p, scales) for p in fit], [prepare(p, scales) for p in tune]
    a_scaler, r_scaler = fit_feature_scaler(fprep, "atom"), fit_feature_scaler(fprep, "report")
    a_templates, r_templates = _templates(fprep, "atom"), _templates(fprep, "report")
    models: dict[str, Model] = {"base": Model("base", None, None)}
    starts: list[StartReceipt] = []
    scores: dict[str, dict[float, float]] = {}
    for arm in ARMS:
        if arm == "base":
            continue
        ridge_models: dict[float, Model] = {}
        scores[arm] = {}
        for ridge in RIDGES:
            if arm == "direct":
                a_count, r_count = 30 + len(a_templates) - 1, 30 + len(r_templates) - 1
                afn = lambda x, ridge=ridge: direct_objective_gradient(fprep, "atom", a_scaler, a_templates, x, ridge)
                rfn = lambda x, ridge=ridge: direct_objective_gradient(fprep, "report", r_scaler, r_templates, x, ridge)
                xa, ar = _optimize(afn, a_count, "direct_atom", ridge)
                xr, rr = _optimize(rfn, r_count, "direct_report", ridge)
                starts.extend(ar + rr)
                model = Model(arm, ridge, None, xa, xr, a_scaler, r_scaler,
                              a_templates, r_templates)
            else:
                count = parameter_count(arm, len(fit[0].particle_ids))
                fn = lambda x, arm=arm, ridge=ridge: native_objective_gradient(fprep, arm, x, ridge)
                x, receipts = _optimize(fn, count, arm, ridge)
                starts.extend(receipts)
                model = Model(arm, ridge, x)
            ridge_models[ridge] = model
            scores[arm][ridge] = _tune_score(tprep, model)
        finite = [(score, -ridge, ridge) for ridge, score in scores[arm].items() if np.isfinite(score)]
        if not finite:
            raise RuntimeError(f"all tuning scores infinite for {arm}")
        # Preserve the specified absolute 1e-10 tie rule without bucketing edges.
        minimum = min(x[0] for x in finite)
        chosen = max(ridge for ridge, score in scores[arm].items()
                     if np.isfinite(score) and score <= minimum + 1e-10)
        models[arm] = ridge_models[chosen]
    return FitBundle(scales, models, tuple(starts), scores, predictor, transform,
                     tuple(p.patient_id for p in fit), tuple(p.patient_id for p in tune),
                     fit[0].particle_ids, fit[0].program_ids)


def model_identity(bundle: FitBundle, arm: str) -> str:
    """Stable in-memory calibration binding, including arrays and fitted scales."""
    if arm not in bundle.models:
        raise ValueError("unknown fitted arm")
    h = hashlib.sha256()
    model = bundle.models[arm]
    for item in (arm, bundle.predictor_hash, bundle.measurement_transform_id,
                 bundle.fit_patient_ids, bundle.tune_patient_ids,
                 bundle.particle_ids, bundle.program_ids, model.ridge,
                 model.atom_templates, model.report_templates,
                 tuple(sorted(bundle.scales.atom.items()))):
        h.update(repr(item).encode("utf-8"))
        h.update(b"\0")
    for array in (bundle.scales.native, bundle.scales.phi_mean, bundle.scales.phi_sd,
                  bundle.scales.psi_mean, bundle.scales.psi_sd,
                  model.parameters, model.atom_parameters, model.report_parameters,
                  None if model.atom_scaler is None else model.atom_scaler.mean,
                  None if model.atom_scaler is None else model.atom_scaler.sd,
                  None if model.report_scaler is None else model.report_scaler.mean,
                  None if model.report_scaler is None else model.report_scaler.sd):
        if array is None:
            h.update(b"NONE\0")
        else:
            a = np.asarray(array, dtype="<f8")
            h.update(repr(a.shape).encode("ascii"))
            h.update(a.tobytes(order="C"))
    return h.hexdigest()


@dataclass(frozen=True)
class SpanAudit:
    in_span: bool
    residual: float
    rank: int
    tolerance: float


def event_span_audit(old_events: object, new_event: object) -> SpanAudit:
    """Audit an event vector against the old events plus the simplex row."""
    old = _finite(old_events, "old event vectors")
    new = _finite(new_event, "new event vector")
    if old.ndim != 2 or new.ndim != 1 or old.shape[1] != len(new):
        raise ValueError("event span dimensions disagree")
    matrix = np.vstack((np.ones(len(new)), old))
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    tol = 1e-10 * singular[0]
    rank = int(np.sum(singular > tol))
    projection = vh[:rank].T @ (vh[:rank] @ new)
    residual = float(np.linalg.norm(new - projection))
    return SpanAudit(residual <= tol, residual, rank, float(tol))


@dataclass(frozen=True)
class Proposal:
    report_id: str
    atom_ids: tuple[str, ...]
    utility: float
    cost: float
    rho: float
    score: float


@dataclass(frozen=True)
class ProcedureResult:
    completed: bool
    elapsed_seconds: float
    proposals: tuple[Proposal, ...]
    reason: str | None
    raw_report_probabilities: tuple[float, ...]
    corrected_report_probabilities: tuple[float, ...]


def _proposal_order(p: Proposal) -> tuple:
    return (-p.utility, p.cost, p.rho, p.report_id)


def choose_after_quantile(proposals: Sequence[Proposal], quantile: float) -> Proposal | None:
    """Highest-utility actually generated proposal with strict score > q."""
    eligible = [p for p in proposals if p.score > quantile]
    return min(eligible, key=_proposal_order) if eligible else None


def _enumerate_proposals(prep: Prepared, atom_prob: np.ndarray,
                         report_prob: np.ndarray) -> tuple[Proposal, ...]:
    atom_prob = _probability_roundoff_guard(atom_prob)
    report_prob = _probability_roundoff_guard(report_prob)
    if len(atom_prob) != len(prep.packet.atoms) or len(report_prob) != len(prep.packet.reports):
        raise ValueError("probability/report dimension mismatch")
    atom_index = {a.id: i for i, a in enumerate(prep.packet.atoms)}
    reports = []
    for i, r in enumerate(prep.packet.reports):
        cost = float(prep.report_costs[i])
        if cost > prep.packet.cost_cap:
            continue
        utility = float(sum(atom_prob[atom_index[aid]] for aid in r.atom_ids))
        rho = float(1 - report_prob[i])
        reports.append(Proposal(r.id, r.atom_ids, utility, cost, rho,
                                float(report_prob[i])))
    selected: dict[str, Proposal] = {}
    for epsilon in EPSILONS:
        eligible = [p for p in reports if p.rho <= epsilon]
        if eligible:
            best = min(eligible, key=_proposal_order)
            selected[best.report_id] = best
    return tuple(sorted(selected.values(), key=_proposal_order))


def propose(bundle: FitBundle, arm: str, packet: Packet, *,
            timeout_seconds: float = 1., clock=time.perf_counter) -> ProcedureResult:
    """Run the whole deterministic deployment algorithm or suppress it.

    The timeout never returns an intermediate subset. Calibration and new
    patients call this same function with fresh per-patient tables.
    """
    if arm not in bundle.models or not 0 < timeout_seconds <= 1:
        raise ValueError("unfitted arm or invalid one-second limit")
    start = clock()
    try:
        if packet.role not in ("cal", "eval", "deploy"):
            raise ValueError("report procedure requires calibration/evaluation/deployment role")
        if packet.predictor_hash != bundle.predictor_hash or packet.measurement_transform_id != bundle.measurement_transform_id:
            raise ValueError("packet predictor/transform differs from frozen fit")
        p = canonicalize(packet, allow_empty=True)
        if p.particle_ids != bundle.particle_ids or p.program_ids != bundle.program_ids:
            raise ValueError("particle/program identities differ from frozen fit")
        if not p.reports:
            elapsed = clock() - start
            if elapsed > timeout_seconds:
                return ProcedureResult(False, elapsed, (), "timeout", (), ())
            return ProcedureResult(True, elapsed, (), None, (), ())
        prep = prepare(p, bundle.scales)
        atom, corrected, raw = probabilities(prep, bundle.models[arm])
        atom = _probability_roundoff_guard(atom)
        corrected = _probability_roundoff_guard(corrected)
        raw = None if raw is None else _probability_roundoff_guard(raw)
        proposals = _enumerate_proposals(prep, atom, corrected)
        elapsed = clock() - start
        if elapsed > timeout_seconds:
            return ProcedureResult(False, elapsed, (), "timeout", (), ())
        return ProcedureResult(True, elapsed, proposals, None,
                               tuple(float(x) for x in (corrected if raw is None else raw)),
                               tuple(float(x) for x in corrected))
    except Exception as exc:
        elapsed = clock() - start
        return ProcedureResult(False, elapsed, (), f"invalid:{exc}", (), ())


def max_bad_score(procedure: ProcedureResult, packet: Packet) -> float:
    if not procedure.completed or packet.truth is None:
        raise ValueError("incomplete procedure/native calibration truth")
    atoms = {a.id: a for a in packet.atoms}
    bad = [p.score for p in procedure.proposals
           if any(not atom_truth(atoms[aid], packet.truth, packet) for aid in p.atom_ids)]
    return max(bad, default=-math.inf)


def max_bad_quantile(scores: Sequence[float], alpha: float = .05) -> float:
    if not scores or not 0 < alpha < 1 or any(math.isnan(x) for x in scores):
        raise ValueError("invalid calibration scores")
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    return math.inf if rank > n else float(sorted(scores)[rank - 1])


@dataclass(frozen=True)
class Calibration:
    valid: bool
    quantile: float | None
    patient_scores: tuple[float, ...]
    calls: tuple[ProcedureResult, ...]
    reason: str | None
    arm: str
    model_identity: str
    patient_ids: tuple[str, ...]


def calibrate(bundle: FitBundle, arm: str, packets: Sequence[Packet], *,
              timeout_seconds: float = 1., clock=time.perf_counter) -> Calibration:
    if not packets or any(p.role != "cal" for p in packets):
        raise ValueError("independent nonempty calibration patients required")
    identity = model_identity(bundle, arm)
    prior = set(bundle.fit_patient_ids + bundle.tune_patient_ids)
    ids = [p.patient_id for p in packets]
    if len(set(ids)) != len(ids) or prior.intersection(ids):
        raise ValueError("calibration patient overlap")
    calls: list[ProcedureResult] = []
    scores: list[float] = []
    for p in packets:
        call = propose(bundle, arm, p, timeout_seconds=timeout_seconds, clock=clock)
        calls.append(call)
        if not call.completed:
            return Calibration(False, None, tuple(scores), tuple(calls),
                               f"calibration-invalid:{p.patient_id}:{call.reason}",
                               arm, identity, tuple(ids))
        scores.append(max_bad_score(call, p))
    return Calibration(True, max_bad_quantile(scores), tuple(scores), tuple(calls), None,
                       arm, identity, tuple(ids))


@dataclass(frozen=True)
class Release:
    report_id: str | None
    atom_ids: tuple[str, ...]
    utility: float
    cost: float
    score: float | None
    abstained: bool
    reason: str | None
    procedure: ProcedureResult | None


def release(bundle: FitBundle, arm: str, packet: Packet, calibration: Calibration, *,
            timeout_seconds: float = 1., clock=time.perf_counter) -> Release:
    if packet.role not in ("eval", "deploy"):
        raise ValueError("release requires evaluation/deployment role")
    if calibration.arm != arm or calibration.model_identity != model_identity(bundle, arm):
        raise ValueError("calibration arm/model binding mismatch")
    if packet.patient_id in calibration.patient_ids:
        raise ValueError("calibration patient cannot be deployed as new patient")
    if not calibration.valid or calibration.quantile is None:
        return Release(None, (), 0., 0., None, True, "invalid-calibration", None)
    if packet.patient_id in set(bundle.fit_patient_ids + bundle.tune_patient_ids):
        raise ValueError("deployment patient overlaps fit/tuning")
    procedure = propose(bundle, arm, packet, timeout_seconds=timeout_seconds, clock=clock)
    if not procedure.completed:
        return Release(None, (), 0., 0., None, True, procedure.reason, procedure)
    best = choose_after_quantile(procedure.proposals, calibration.quantile)
    if best is None:
        return Release(None, (), 0., 0., None, True, "no-strictly-above-quantile-proposal", procedure)
    return Release(best.report_id, best.atom_ids, best.utility, best.cost,
                   best.score, False, None, procedure)
