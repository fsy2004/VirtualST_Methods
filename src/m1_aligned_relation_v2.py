"""D141 finite aligned relation ridge and the three frozen fresh controls.

Pure learner: no project data adapter, file access, RNA, report/query input, or
optimizer.  Function signatures, exact structural nulls, and certificates are
prospective.  A failed certificate raises NumericalUncertainty; no retry,
jitter, eigenvalue cutoff, numerical-rank deletion, or zero fallback occurs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, MutableMapping
import platform

import numpy as np
import scipy
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.spatial import cKDTree

ARMS = ("ALIGNED28", "NATIVE28", "EDGE_GAUSSIAN_FINITE",
        "NEIGHBOR_GLOBAL_NATIVE_FINITE")
LAMBDAS = (.01, .1)
TOLERANCE = 1e-10
FEATURE_WIDTH = 8
LANDMARK_LIMIT = 128
HE_ORDER = ("depth", "anchor", "tumor", "stroma")
SOURCE_PINS = {
    "revision_md": "c19bd649b724fe63ccafd3e35a27596e6ccf8cd6e9b06343b845e9455a9ad432",
    "revision_json": "56de9c5241ec3a8b178f655bb1245640eddf63a51eab95235650ad96b3828b7e",
    "critic_md": "bec04df4153719b9e817157954b029954f287d8ed4d7aa583467ac66a74624c6",
    "critic_json": "2b1b66c1646924f230bec53eba7a29af2cf1c0a1fc3e5690874009a6b87ed1df",
}
SOFTWARE = {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "random": "PCG64/standard_normal/C-row-major/seed42"}
PAIRS = tuple((a, b) for a in range(8) for b in range(a + 1, 8))
BASES = np.zeros((28, 8, 8), dtype=np.float64)
for _k, (_a, _b) in enumerate(PAIRS):
    BASES[_k, _a, _b] = 1.
    BASES[_k, _b, _a] = -1.


def _add(c: MutableMapping[str, int], name: str, amount: int = 1) -> None:
    c[name] = int(c.get(name, 0)) + int(amount)


def _mm(a: np.ndarray, b: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    """Source-observable dense matmul and scalar multiply-add dimension count."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("_mm accepts matrices only")
    _add(c, "dense_matmul_calls")
    _add(c, "dense_matmul_multiply_adds", a.shape[0] * a.shape[1] * b.shape[1])
    return a @ b


def _mv(a: np.ndarray, b: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    _add(c, "dense_matvec_calls")
    _add(c, "dense_matvec_multiply_adds", a.shape[0] * a.shape[1])
    return a @ b


class ContractError(ValueError):
    pass


class NumericalUncertainty(RuntimeError):
    def __init__(self, message: str, diagnostics: Mapping[str, Any]):
        super().__init__(message)
        self.diagnostics = dict(diagnostics)


def _finite(a: np.ndarray, label: str) -> None:
    if not np.isfinite(a).all():
        raise ContractError(f"{label} must be finite")


def _image(image: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {"patient", "native_ids", "embeddings", "he_metadata",
               "grid_coordinates", "source_pins"}
    if set(image) - allowed or not allowed.difference({"source_pins"}) <= set(image):
        raise ContractError("image fields must be image-only and match the exact contract")
    patient, ids = image["patient"], image["native_ids"]
    if not isinstance(patient, str) or not patient or not isinstance(ids, tuple):
        raise ContractError("patient is a nonempty str and native_ids is a tuple")
    if len(ids) < 2 or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ContractError("complete native IDs must be unique nonempty strings, N>=2")
    out = {"patient": patient, "native_ids": ids,
           "source_pins": dict(image.get("source_pins", {}))}
    for key, width in (("embeddings", 768), ("he_metadata", 4), ("grid_coordinates", 2)):
        a = np.asarray(image[key], dtype=np.float64)
        if a.shape != (len(ids), width):
            raise ContractError(f"{key} shape must be N by {width}")
        _finite(a, key)
        out[key] = a.copy()
    he = out["he_metadata"]
    if np.any(he[:, 0] < 0) or not np.isin(he[:, 1:], (0., 1.)).all():
        raise ContractError("depth must be nonnegative; anchor/tumor/stroma must be binary")
    if np.any((he[:, 1] == 0) & (he[:, 0] != 0)):
        raise ContractError("undefined/unanchored depth must already be represented as zero")
    return out


def _truth(truth: Mapping[str, Any], image: Mapping[str, Any]) -> dict[str, Any]:
    if set(truth) != {"patient", "native_ids", "y_fraction", "valid"}:
        raise ContractError("truth fields must match the exact separate contract")
    if truth["patient"] != image["patient"] or truth["native_ids"] != image["native_ids"]:
        raise ContractError("truth/image patient, native ID and row-order join must be exact")
    y = np.asarray(truth["y_fraction"], dtype=np.float64)
    valid = np.asarray(truth["valid"])
    n = len(image["native_ids"])
    if y.shape != (n,) or valid.shape != (n,) or valid.dtype != np.bool_:
        raise ContractError("truth must provide N fractions and a boolean valid vector")
    if valid.sum() < 2 or not np.isfinite(y[valid]).all() or not np.isnan(y[~valid]).all():
        raise ContractError("each F patient needs >=2 valid finite labels; all invalid labels stay NaN")
    return {"y_fraction": y.copy(), "valid": valid.copy()}


def _relative_residual(a: np.ndarray, x: np.ndarray, b: np.ndarray,
                       c: MutableMapping[str, int]) -> float:
    residual = _mv(a, x, c) - b
    denominator = np.linalg.norm(a) * np.linalg.norm(x) + np.linalg.norm(b)
    return float(np.linalg.norm(residual) / denominator) if denominator else float(np.linalg.norm(residual))


def _spd_solve(a: np.ndarray, b: np.ndarray, c: MutableMapping[str, int],
               label: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Fresh original equation check; LAPACK/BLAS internals remain opaque."""
    _finite(a, label + " matrix")
    _finite(b, label + " rhs")
    symmetry = float(np.linalg.norm(a - a.T) / max(1., np.linalg.norm(a)))
    diagnostics: dict[str, Any] = {"label": label, "dimension": len(b),
                                  "symmetry_residual": symmetry, "coefficient_available": False}
    if symmetry > TOLERANCE:
        raise NumericalUncertainty("matrix symmetry failed", diagnostics)
    try:
        _add(c, "cholesky_calls")
        _add(c, "cholesky_dimension_cubes", len(b) ** 3)
        factor = cholesky(a, lower=True, check_finite=False)
        _add(c, "spd_solve_calls")
        _add(c, "triangular_solve_calls", 2)
        _add(c, "triangular_solve_dimension_squares", 2 * len(b) ** 2)
        x = cho_solve((factor, True), b, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise NumericalUncertainty("SPD factorization failed", diagnostics) from exc
    diagnostics.update(coefficient_available=True, coefficient=x.copy(), spd=True,
                       original_equation_normalized_residual=_relative_residual(a, x, b, c))
    if not np.isfinite(x).all() or diagnostics["original_equation_normalized_residual"] > TOLERANCE:
        raise NumericalUncertainty("fresh original equation residual failed", diagnostics)
    return x, {k: v for k, v in diagnostics.items() if k != "coefficient"}


def _whiten(k: np.ndarray, c: MutableMapping[str, int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Full distinct-function Gram span, equivalent to structural Moore-Penrose.

    Exact zero/sign-duplicate functions have already been quotiented. No other
    singularity is removed; its inability to certify gives UNKNOWN.
    """
    _finite(k, "landmark Gram")
    symmetry = float(np.linalg.norm(k - k.T) / max(1., np.linalg.norm(k)))
    diagnostics = {"symmetry_residual": symmetry, "coefficient_available": False,
                   "structural_rule": "exact zero/sign-duplicate functions only"}
    if symmetry > TOLERANCE:
        raise NumericalUncertainty("landmark symmetry failed", diagnostics)
    try:
        _add(c, "landmark_cholesky_calls")
        _add(c, "cholesky_calls")
        _add(c, "cholesky_dimension_cubes", len(k) ** 3)
        l = cholesky(k, lower=True, check_finite=False)
        _add(c, "triangular_solve_calls")
        _add(c, "triangular_solve_dimension_cubes", len(k) ** 3)
        w = solve_triangular(l.T, np.eye(len(k)), lower=False, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise NumericalUncertainty("full landmark span is not numerically certified SPD", diagnostics) from exc
    projected = _mm(_mm(w.T, k, c), w, c)
    fresh = float(np.linalg.norm(projected - np.eye(len(k))) / max(1., np.sqrt(len(k))))
    equation = float(np.linalg.norm(_mm(l.T, w, c) - np.eye(len(k))) /
                     max(1., np.linalg.norm(l) * np.linalg.norm(w)))
    diagnostics.update(spd=True, whitening_residual=fresh,
                       original_equation_normalized_residual=equation, span_dimension=len(k))
    if not np.isfinite(w).all() or max(fresh, equation) > TOLERANCE:
        diagnostics["whitening_available"] = True
        diagnostics["whitening"] = w.copy()
        raise NumericalUncertainty("full-span/minimum-norm residual failed", diagnostics)
    return w, diagnostics


@dataclass
class Preparation:
    fit_ids: tuple[str, ...]
    nuisance: dict[str, Any]
    patients: dict[str, dict[str, Any]]
    arm_cache: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Model:
    arm: str
    ridge_lambda: float
    fit_ids: tuple[str, ...]
    nuisance: dict[str, Any]
    block: dict[str, Any]
    coefficient: np.ndarray
    G: np.ndarray
    g: np.ndarray
    certificate: dict[str, Any]


def _transform(image: Mapping[str, Any], nuisance: Mapping[str, Any],
               c: MutableMapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
    raw = np.concatenate((image["embeddings"], image["he_metadata"]), axis=1)
    x = ((raw - nuisance["image_mean"])[:, nuisance["keep_columns"]] /
         nuisance["image_scale"][nuisance["keep_columns"]])
    _add(c, "image_transform_calls")
    _add(c, "image_transform_rows", len(x))
    _add(c, "image_transform_elements", raw.size + x.size)
    z = np.tanh(_mm(x, nuisance["R"].T, c))
    _add(c, "tanh_elements", z.size)
    return x, z


def _baseline_values(x: np.ndarray, nuisance: Mapping[str, Any],
                     c: MutableMapping[str, int]) -> np.ndarray:
    d = x.shape[1]
    slopes = nuisance["baseline_slopes"]
    pred = nuisance["baseline_intercept"] + _mv(x, slopes[:d], c)
    pred = pred + float(np.mean(x, axis=0) @ slopes[d:])
    _add(c, "baseline_context_dot_multiply_adds", d)
    return nuisance["sigma"] * pred


def prepare(F_images: Mapping[str, Mapping[str, Any]],
            F_truth: Mapping[str, Mapping[str, Any]], fit_ids: tuple[str, ...],
            counters: MutableMapping[str, int]) -> Preparation:
    """ONE baseline fit callback, including an attempted contract failure."""
    _add(counters, "callbacks_started")
    _add(counters, "baseline_fit_callbacks")
    try:
        if not isinstance(fit_ids, tuple) or not fit_ids or fit_ids != tuple(sorted(set(fit_ids))):
            raise ContractError("fit_ids must be a nonempty sorted unique tuple")
        if set(F_images) != set(fit_ids) or set(F_truth) != set(fit_ids):
            raise ContractError("F image and truth keys must equal the exact fit role; extras forbidden")
        patients: dict[str, dict[str, Any]] = {}
        raw_arrays = []
        for p in fit_ids:
            image = _image(F_images[p])
            if image["patient"] != p:
                raise ContractError("mapping patient key must join the image patient")
            truth = _truth(F_truth[p], image)
            patients[p] = {"image": image, **truth}
            raw_arrays.append(np.concatenate((image["embeddings"], image["he_metadata"]), axis=1))
        mean = np.mean([a.mean(axis=0) for a in raw_arrays], axis=0)
        variance = np.mean([np.mean((a - mean) ** 2, axis=0) for a in raw_arrays], axis=0)
        # Repair1: only zero embedding columns are dropped; append all metadata.
        keep = np.concatenate((variance[:768] != 0, np.ones(4, dtype=bool)))
        scale = np.sqrt(variance)
        # Scale only nonconstant metadata; constant metadata remains raw.
        constant_metadata = np.flatnonzero(variance[768:] == 0) + 768
        mean[constant_metadata] = 0.
        scale[constant_metadata] = 1.
        d = int(keep.sum())
        R = np.random.Generator(np.random.PCG64(42)).standard_normal((8, d))
        if d:
            R /= np.sqrt(d)
        _add(counters, "projection_draws", R.size)
        ys = [patients[p]["y_fraction"][patients[p]["valid"]] for p in fit_ids]
        mu_y = float(np.mean([y.mean() for y in ys]))
        sigma = max(float(np.sqrt(np.mean([np.mean((y - mu_y) ** 2) for y in ys]))), 1e-6)
        nuisance: dict[str, Any] = {"image_mean": mean, "image_scale": scale,
            "keep_columns": keep, "R": R, "sigma": sigma, "response_mean": mu_y,
            "fit_ids": fit_ids, "he_order": HE_ORDER, "software": dict(SOFTWARE),
            "source_pins": dict(SOURCE_PINS),
            "fit_image_pins": {p: patients[p]["image"]["source_pins"] for p in fit_ids}}
        xi_arrays, scaled_y, weights = [], [], []
        P = len(fit_ids)
        for p in fit_ids:
            obj = patients[p]
            x, z = _transform(obj["image"], nuisance, counters)
            obj.update(x=x, z=z, context=np.concatenate((x.mean(axis=0), z.mean(axis=0))))
            v = obj["valid"]
            xi = np.concatenate((x[v], np.broadcast_to(x.mean(axis=0), (int(v.sum()), d))), axis=1)
            xi_arrays.append(xi)
            scaled_y.append(obj["y_fraction"][v] / sigma)
            weights.append(np.full(int(v.sum()), 1. / (P * int(v.sum()))))
        xi = np.concatenate(xi_arrays)
        yy = np.concatenate(scaled_y)
        weight = np.concatenate(weights)
        xbar = _mv(xi.T, weight, counters)
        ybar = float(weight @ yy)
        xc, yc = xi - xbar, yy - ybar
        if 2 * d:
            G = _mm(xc.T, weight[:, None] * xc, counters)
            g = _mv(xc.T, weight * yc, counters)
            slopes, cert = _spd_solve(G + .01 * np.eye(2 * d), g, counters, "baseline slopes")
        else:
            slopes = np.empty(0)
            cert = {"dimension": 0, "spd": "empty penalized slope space",
                    "original_equation_normalized_residual": 0.}
        nuisance.update(baseline_slopes=slopes, baseline_intercept=ybar - float(xbar @ slopes),
                        baseline_certificate=cert, baseline_dimension=2 * d)
        for obj in patients.values():
            obj["baseline"] = _baseline_values(obj["x"], nuisance, counters)
            v = obj["valid"]
            obj["residual"] = (obj["y_fraction"][v] - obj["baseline"][v]) / sigma
        _add(counters, "accepted_baseline_fits")
        return Preparation(fit_ids, nuisance, patients)
    except Exception:
        _add(counters, "failed_baseline_fits")
        raise


def _potential(z: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    mu = z.mean(axis=0)
    q = np.einsum("kab,a->kb", BASES, mu)
    _add(c, "candidate_basis_contractions", 28 * 64)
    return _mm(z, q.T, c)


def _cycle_stats(z: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    w = z - z.mean(axis=0)
    S = _mm(w.T, w, c)
    # 28x28x8x8 fixed contractions, never a native-pair matrix.
    h = .5 * np.einsum("kab,ac,lcd,bd->kl", BASES, S, BASES, S, optimize=True)
    _add(c, "candidate_cycle_contractions")
    _add(c, "candidate_cycle_nominal_multiplications", 28 * 28 * 8 ** 4)
    return h


def _basic_stats(prep: Preparation, aligned: bool, c: MutableMapping[str, int]) -> dict[str, Any]:
    G, g, c0 = np.zeros((28, 28)), np.zeros(28), 0.
    for obj in prep.patients.values():
        v, r = obj["valid"], obj["residual"]
        n = len(r)
        m = n * (n - 1) / 2
        q = _potential(obj["z"], c)[v]
        qc, rc = q - q.mean(axis=0), r - r.mean()
        H = n * _mm(qc.T, qc, c)
        if aligned:
            H += _cycle_stats(obj["z"][v], c)
        G += H / m
        g += n * _mv(qc.T, rc, c) / m
        c0 += n * float(rc @ rc) / m
        _add(c, "patient_correction_moment_calls")
    P = len(prep.fit_ids)
    return {"G": G / P, "g": g / P, "c0": c0 / P,
            "gaussian_dimension": 0, "energy": None}


def _squared(a: np.ndarray, b: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    # Pairwise only N-by-L or L-by-L, never all-native pair Gram.
    _add(c, "kernel_distance_elements", len(a) * len(b) * a.shape[1])
    d = np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2 * _mm(a, b.T, c)
    # Exact equal vectors have exactly zero metric; negative roundoff in a
    # squared distance is clipped to its mathematical lower bound, not jitter.
    return np.maximum(d, 0.)


def _kernel(a: np.ndarray, b: np.ndarray, bandwidth: float,
            c: MutableMapping[str, int]) -> np.ndarray:
    if bandwidth == 0:
        return np.ones((len(a), len(b)))
    out = np.exp(-_squared(a, b, c) / (2 * bandwidth))
    _add(c, "kernel_exp_elements", out.size)
    return out


def _trace_bandwidth(arrays: list[np.ndarray]) -> float:
    mean = np.mean([a.mean(axis=0) for a in arrays], axis=0)
    return 2 * float(np.mean([np.mean(np.sum((a - mean) ** 2, axis=1)) for a in arrays]))


def _context_bandwidth(contexts: list[np.ndarray]) -> float:
    distinct = sorted(set(tuple(v.tolist()) for v in contexts))
    if len(distinct) < 2:
        return 0.
    vals = [sum((a - b) ** 2 for a, b in zip(distinct[i], distinct[j]))
            for i in range(len(distinct)) for j in range(i + 1, len(distinct))]
    return float(np.mean(vals))


def _farthest_points(x: np.ndarray, ids: tuple[str, ...], maximum: int,
                     c: MutableMapping[str, int]) -> list[int]:
    # Structural identical endpoint functions are one representative; rows are
    # still all present in every moment and prediction.
    unique: dict[tuple[float, ...], int] = {}
    for i in sorted(range(len(ids)), key=lambda i: ids[i]):
        unique.setdefault(tuple(x[i].tolist()), i)
    remaining = list(unique.values())
    if not remaining:
        return []
    selected = [min(remaining, key=lambda i: ids[i])]
    remaining.remove(selected[0])
    mind = {i: float(np.sum((x[i] - x[selected[0]]) ** 2)) for i in remaining}
    while remaining and len(selected) < maximum:
        chosen = min(remaining, key=lambda i: (-mind[i], ids[i]))
        selected.append(chosen)
        remaining.remove(chosen)
        for i in remaining:
            mind[i] = min(mind[i], float(np.sum((x[i] - x[chosen]) ** 2)))
            _add(c, "landmark_distance_elements", x.shape[1])
    _add(c, "point_landmark_candidates", len(unique))
    return selected


def _edge_landmarks(prep: Preparation, c: MutableMapping[str, int]) -> dict[str, Any]:
    hx = _trace_bandwidth([o["x"] for o in prep.patients.values()])
    hm = _context_bandwidth([o["context"] for o in prep.patients.values()])
    candidates, unique, zero, duplicates = [], {}, 0, 0
    for p, obj in prep.patients.items():
        ids, x, context = obj["image"]["native_ids"], obj["x"], obj["context"]
        selected = _farthest_points(x, ids, 16, c)
        for aa in range(len(selected)):
            for bb in range(aa + 1, len(selected)):
                i, j = sorted((selected[aa], selected[bb]), key=lambda u: ids[u])
                a, b = tuple(x[i].tolist()), tuple(x[j].tolist())
                if a == b or hx == 0:
                    zero += 1
                    continue
                low, high = sorted((a, b))
                signature = (low, high, tuple(context.tolist()) if hm else ())
                item = {"id": (p, ids[i], ids[j]), "a": x[i], "b": x[j], "context": context,
                        "structural_sign": 1 if a == low else -1}
                if signature in unique:
                    duplicates += 1
                else:
                    unique[signature] = item
    candidates = sorted(unique.values(), key=lambda o: o["id"])
    if not candidates:
        return {"landmark_ids": (), "hx": hx, "hm": hm, "structural_zero_count": zero,
                "structural_duplicate_count": duplicates, "span_dimension": 0}
    selected = [candidates.pop(0)]
    def distance(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
        direct = np.sum((a["a"] - b["a"]) ** 2) + np.sum((a["b"] - b["b"]) ** 2)
        reverse = np.sum((a["a"] - b["b"]) ** 2) + np.sum((a["b"] - b["a"]) ** 2)
        _add(c, "landmark_distance_elements", 4 * len(a["a"]) + len(a["context"]))
        return float(min(direct, reverse) + np.sum((a["context"] - b["context"]) ** 2))
    mind = {item["id"]: distance(item, selected[0]) for item in candidates}
    while candidates and len(selected) < LANDMARK_LIMIT:
        item = min(candidates, key=lambda a: (-mind[a["id"]], a["id"]))
        selected.append(item)
        candidates.pop(next(i for i, candidate in enumerate(candidates) if candidate is item))
        for other in candidates:
            mind[other["id"]] = min(mind[other["id"]], distance(other, item))
    a, b, context = (np.stack([item[key] for item in selected]) for key in ("a", "b", "context"))
    km = _kernel(context, context, hm, c)
    k = .5 * (_kernel(a, a, hx, c) * _kernel(b, b, hx, c) -
              _kernel(a, b, hx, c) * _kernel(b, a, hx, c)) * km
    w, cert = _whiten(k, c)
    return {"landmark_ids": tuple(item["id"] for item in selected),
            "landmark_a": a, "landmark_b": b, "landmark_context": context,
            "hx": hx, "hm": hm, "landmark_Gram": k, "whitening": w,
            "span_certificate": cert, "structural_zero_count": zero,
            "structural_duplicate_count": duplicates, "span_dimension": len(selected)}


def _endpoint_columns(obj: Mapping[str, Any], block: Mapping[str, Any],
                      c: MutableMapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
    km = _kernel(obj["context"][None, :], block["landmark_context"], block["hm"], c)[0]
    a = _kernel(obj["x"], block["landmark_a"], block["hx"], c)
    b = _kernel(obj["x"], block["landmark_b"], block["hx"], c)
    # Context/2 is absorbed in a, so pair column = a_i*b_j-b_i*a_j.
    a *= .5 * km[None, :]
    return a, b


def _wedge_gram(a: np.ndarray, b: np.ndarray, c: MutableMapping[str, int]) -> np.ndarray:
    aa, bb, ab = _mm(a.T, a, c), _mm(b.T, b, c), _mm(a.T, b, c)
    _add(c, "edge_factored_gram_calls")
    return aa * bb - ab * ab.T


def _edge_stats(prep: Preparation, c: MutableMapping[str, int]) -> dict[str, Any]:
    block = _edge_landmarks(prep, c)
    L, P = block["span_dimension"], len(prep.fit_ids)
    if not L:
        out = _basic_stats(prep, True, c)
        return {**out, **block, "gaussian_dimension": 0, "energy": 0.}
    w = block["whitening"]
    energy = 0.
    columns = {}
    for p, obj in prep.patients.items():
        a, b = _endpoint_columns(obj, block, c)
        columns[p] = (a, b)
        n = len(a)
        full = _wedge_gram(a, b, c) / (n * (n - 1) / 2)
        energy += float(np.trace(_mm(_mm(w.T, full, c), w, c))) / P
    if energy <= 0 or not np.isfinite(energy):
        # Nonzero independent edge functions on their own landmark endpoints
        # must have positive energy; exact zero is already structural.
        raise NumericalUncertainty("nonzero edge span has uncertified positive image energy",
                                   {"energy": energy, "coefficient_available": False})
    w = w / np.sqrt(energy)
    block.update(energy=energy, normalized_whitening=w, gaussian_dimension=L)
    G, g, c0 = np.zeros((L + 28, L + 28)), np.zeros(L + 28), 0.
    for p, obj in prep.patients.items():
        a, b = columns[p]
        v, r = obj["valid"], obj["residual"]
        n, m = len(r), len(r) * (len(r) - 1) / 2
        u = a.mean(axis=0)[None, :] * b - b.mean(axis=0)[None, :] * a
        U = _mm(u, w, c)[v]
        Q = _potential(obj["z"], c)[v]
        T = np.concatenate((U, Q), axis=1)
        Tc, rc = T - T.mean(axis=0), r - r.mean()
        H = n * _mm(Tc.T, Tc, c)
        ac, bc = a[v] - a[v].mean(axis=0), b[v] - b[v].mean(axis=0)
        cyc = _wedge_gram(ac, bc, c)
        H[:L, :L] += _mm(_mm(w.T, cyc, c), w, c)
        zc = obj["z"][v] - obj["z"][v].mean(axis=0)
        az, bz = _mm(ac.T, zc, c), _mm(bc.T, zc, c)
        mixed = np.stack([az[:, aa] * bz[:, bb] - az[:, bb] * bz[:, aa] for aa, bb in PAIRS], axis=1)
        mixed = _mm(w.T, mixed, c)
        H[:L, L:] += mixed
        H[L:, :L] += mixed.T
        H[L:, L:] += _cycle_stats(obj["z"][v], c)
        G += H / (m * P)
        g += n * _mv(Tc.T, rc, c) / (m * P)
        c0 += n * float(rc @ rc) / (m * P)
        _add(c, "patient_correction_moment_calls")
    return {**block, "G": G, "g": g, "c0": c0}


def _neighbors(image: Mapping[str, Any], c: MutableMapping[str, int]) -> list[list[int]]:
    xy, ids = image["grid_coordinates"], image["native_ids"]
    n, k = len(ids), min(4, len(ids) - 1)
    tree = cKDTree(xy)
    _add(c, "neighbor_tree_builds")
    adjacent = [set() for _ in ids]
    for i in range(n):
        distances, _ = tree.query(xy[i], k=k + 1)
        radius = np.nextafter(float(np.max(np.atleast_1d(distances))), np.inf)
        candidates = tree.query_ball_point(xy[i], radius)
        candidates = [j for j in candidates if j != i]
        _add(c, "neighbor_tree_queries")
        _add(c, "neighbor_radius_queries")
        _add(c, "neighbor_exact_distance_elements", 2 * len(candidates))
        ordered = sorted(candidates, key=lambda j: (float(np.sum((xy[j] - xy[i]) ** 2)), ids[j]))
        if len(ordered) < k:
            raise NumericalUncertainty("native four-neighbor geometry query incomplete",
                                       {"patient": image["patient"], "native_id": ids[i]})
        for j in ordered[:k]:
            adjacent[i].add(j)
            adjacent[j].add(i)
    return [sorted(row, key=lambda j: ids[j]) for row in adjacent]


def _descriptor(obj: Mapping[str, Any], c: MutableMapping[str, int]) -> list[np.ndarray]:
    neighbors = _neighbors(obj["image"], c)
    x, z = obj["x"], obj["z"]
    nx = np.stack([x[row].mean(axis=0) for row in neighbors])
    nz = np.stack([z[row].mean(axis=0) for row in neighbors])
    degree = np.array([len(row) / max(1, len(x) - 1) for row in neighbors])[:, None]
    _add(c, "neighbor_mean_elements", sum(map(len, neighbors)) * (x.shape[1] + 8))
    return [x, z, np.broadcast_to(obj["context"], (len(x), len(obj["context"]))), nx, nz, degree]


def _native_landmarks(prep: Preparation, descriptors: Mapping[str, list[np.ndarray]],
                      c: MutableMapping[str, int]) -> dict[str, Any]:
    bandwidths = [_context_bandwidth([o["context"] for o in prep.patients.values()]) if j == 2
                  else _trace_bandwidth([descriptors[p][j] for p in prep.fit_ids]) for j in range(6)]
    unique, duplicate = {}, 0
    for p in prep.fit_ids:
        for i, native_id in sorted(enumerate(prep.patients[p]["image"]["native_ids"]), key=lambda t: t[1]):
            sig = tuple(tuple(descriptors[p][j][i].tolist()) if bandwidths[j] else () for j in range(6))
            if sig in unique:
                duplicate += 1
            else:
                unique[sig] = (p, native_id, i)
    by_patient = {p: [] for p in prep.fit_ids}
    for item in sorted(unique.values()):
        by_patient[item[0]].append(item)
    selected = []
    minimum = {}
    def distance(a: tuple, b: tuple) -> float:
        total = 0.
        for j in range(6):
            va, vb = descriptors[a[0]][j][a[2]], descriptors[b[0]][j][b[2]]
            total += float(np.sum((va - vb) ** 2))
            _add(c, "landmark_distance_elements", len(va))
        return total
    while len(selected) < LANDMARK_LIMIT and any(by_patient.values()):
        for p in prep.fit_ids:
            choices = by_patient[p]
            if not choices or len(selected) == LANDMARK_LIMIT:
                continue
            if not selected:
                chosen = min(choices, key=lambda item: item[:2])
            else:
                chosen = min(choices, key=lambda item: (-minimum[item[:2]], item[:2]))
            selected.append(chosen)
            choices.remove(chosen)
            for others in by_patient.values():
                for item in others:
                    dist = distance(item, chosen)
                    minimum[item[:2]] = min(minimum.get(item[:2], np.inf), dist)
    blocks = [np.stack([descriptors[p][j][i] for p, _, i in selected]) for j in range(6)]
    k = np.ones((len(selected), len(selected)))
    for j in range(6):
        k *= _kernel(blocks[j], blocks[j], bandwidths[j], c)
    w, cert = _whiten(k, c)
    return {"landmark_ids": tuple((p, i) for p, i, _ in selected),
            "landmark_blocks": blocks, "bandwidths": bandwidths, "landmark_Gram": k,
            "whitening": w, "span_certificate": cert,
            "structural_duplicate_count": duplicate, "span_dimension": len(selected)}


def _native_columns(descriptor: list[np.ndarray], block: Mapping[str, Any],
                    c: MutableMapping[str, int]) -> np.ndarray:
    out = np.ones((len(descriptor[0]), block["span_dimension"]))
    for j in range(6):
        out *= _kernel(descriptor[j], block["landmark_blocks"][j], block["bandwidths"][j], c)
    return out


def _center_rows(a: np.ndarray) -> np.ndarray:
    # An exactly repeated image-only function is structurally constant, even
    # when floating mean summation would manufacture a nonzero roundoff row.
    if np.array_equal(a, np.broadcast_to(a[0], a.shape)):
        return np.zeros_like(a)
    return a - a.mean(axis=0)


def _native_stats(prep: Preparation, c: MutableMapping[str, int]) -> dict[str, Any]:
    desc = {p: _descriptor(obj, c) for p, obj in prep.patients.items()}
    block = _native_landmarks(prep, desc, c)
    L, P = block["span_dimension"], len(prep.fit_ids)
    features, energy = {}, 0.
    for p in prep.fit_ids:
        raw = _native_columns(desc[p], block, c)
        phi = _mm(raw, block["whitening"], c)
        phi = _center_rows(phi)
        features[p] = phi
        energy += float(np.mean(np.sum(phi ** 2, axis=1))) / P
    if not np.isfinite(energy) or energy < 0:
        raise NumericalUncertainty("native Gaussian image energy uncertified", {"energy": energy})
    if energy == 0:
        # Exact image-only centered block zero. RKHS projection still recorded;
        # no row/label is removed and the exact candidate block stays intact.
        block.update(energy=0., gaussian_dimension=0, normalized_whitening=np.zeros((L, 0)))
        return {**_basic_stats(prep, False, c), **block}
    block.update(energy=energy, gaussian_dimension=L,
                 normalized_whitening=block["whitening"] / np.sqrt(energy))
    G, g, c0 = np.zeros((L + 28, L + 28)), np.zeros(L + 28), 0.
    for p, obj in prep.patients.items():
        v, r = obj["valid"], obj["residual"]
        T = np.concatenate((features[p] / np.sqrt(energy), _potential(obj["z"], c)), axis=1)[v]
        Tc, rc = T - T.mean(axis=0), r - r.mean()
        n, m = len(r), len(r) * (len(r) - 1) / 2
        G += n * _mm(Tc.T, Tc, c) / (m * P)
        g += n * _mv(Tc.T, rc, c) / (m * P)
        c0 += n * float(rc @ rc) / (m * P)
        _add(c, "patient_correction_moment_calls")
    return {**block, "G": G, "g": g, "c0": c0}


def fit(preparation: Preparation, arm: str, ridge_lambda: float,
        counters: MutableMapping[str, int]) -> Model:
    """ONE correction callback; two frozen lambda values, no new fit menu."""
    _add(counters, "callbacks_started")
    _add(counters, "correction_fit_callbacks")
    _add(counters, "arm_callback_" + str(arm))
    try:
        if arm not in ARMS or ridge_lambda not in LAMBDAS:
            raise ContractError("unknown arm or lambda outside frozen ordered menu")
        if arm not in preparation.arm_cache:
            if arm in ("ALIGNED28", "NATIVE28"):
                block = _basic_stats(preparation, arm == "ALIGNED28", counters)
            elif arm == "EDGE_GAUSSIAN_FINITE":
                block = _edge_stats(preparation, counters)
            else:
                block = _native_stats(preparation, counters)
            preparation.arm_cache[arm] = block
            _add(counters, "arm_statistics_constructions")
        else:
            block = preparation.arm_cache[arm]
            _add(counters, "arm_statistics_reuses")
        G, g = block["G"], block["g"]
        coef, cert = _spd_solve(G + ridge_lambda * np.eye(len(g)), g, counters, arm)
        _add(counters, "accepted_correction_fits")
        return Model(arm, float(ridge_lambda), preparation.fit_ids, preparation.nuisance,
                     block, coef, G, g, cert)
    except Exception:
        _add(counters, "failed_correction_fits")
        raise


def predict(model: Model, target_image: Mapping[str, Any],
            counters: MutableMapping[str, int]) -> dict[str, Any]:
    """Image-only full native field; one final clip, no truth/query arguments."""
    _add(counters, "prediction_calls")
    image = _image(target_image)
    x, z = _transform(image, model.nuisance, counters)
    obj = {"image": image, "x": x, "z": z,
           "context": np.concatenate((x.mean(axis=0), z.mean(axis=0)))}
    Q = _potential(z, counters)
    L = model.block["gaussian_dimension"]
    if L:
        if model.arm == "EDGE_GAUSSIAN_FINITE":
            a, b = _endpoint_columns(obj, model.block, counters)
            u = a.mean(axis=0)[None, :] * b - b.mean(axis=0)[None, :] * a
            phi = _mm(u, model.block["normalized_whitening"], counters)
        else:
            raw = _native_columns(_descriptor(obj, counters), model.block, counters)
            phi = _mm(raw, model.block["normalized_whitening"], counters)
            phi = _center_rows(phi)
        Q = np.concatenate((phi, Q), axis=1)
    correction = _mv(Q, model.coefficient, counters)
    raw_field = _baseline_values(x, model.nuisance, counters) + model.nuisance["sigma"] * correction
    if not np.isfinite(raw_field).all():
        raise NumericalUncertainty("complete deployed field is nonfinite",
                                   {"patient": image["patient"], "coefficient_available": True})
    clipped = np.clip(raw_field, 0., 1.)
    _add(counters, "field_clip_elements", len(clipped))
    _add(counters, "prediction_rows", len(clipped))
    _add(counters, "accepted_predictions")
    return {"patient": image["patient"], "native_ids": image["native_ids"],
            "raw_field": raw_field, "clipped_field": clipped,
            "correction_field": correction, "status": "CERTIFIED_FINITE_FIELD"}


def model_state(model: Model) -> dict[str, Any]:
    """No I/O. Pack flat arrays and JSON-compatible metadata for root snapshots."""
    arrays: dict[str, np.ndarray] = {}
    def pack(value: Any, path: str) -> Any:
        if isinstance(value, np.ndarray):
            arrays[path] = value.copy()
            return {"__array__": path}
        if isinstance(value, Mapping):
            return {str(k): pack(v, path + "__" + str(k)) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return {"__sequence__": [pack(v, path + "__" + str(i)) for i, v in enumerate(value)],
                    "tuple": isinstance(value, tuple)}
        if isinstance(value, np.generic):
            return value.item()
        return value
    metadata = pack({"arm": model.arm, "ridge_lambda": model.ridge_lambda,
        "fit_ids": model.fit_ids, "nuisance": model.nuisance, "block": model.block,
        "coefficient": model.coefficient, "G": model.G, "g": model.g,
        "certificate": model.certificate}, "model")
    return {"arrays": arrays, "metadata": metadata}


def model_from_state(state: Mapping[str, Any]) -> Model:
    """Reconstruct saved F objects only; no fit, solve, label or data access."""
    def unpack(value: Any) -> Any:
        if isinstance(value, Mapping) and "__array__" in value:
            return np.asarray(state["arrays"][value["__array__"]]).copy()
        if isinstance(value, Mapping) and "__sequence__" in value:
            seq = [unpack(v) for v in value["__sequence__"]]
            return tuple(seq) if value["tuple"] else seq
        if isinstance(value, Mapping):
            return {k: unpack(v) for k, v in value.items()}
        return value
    return Model(**unpack(state["metadata"]))
