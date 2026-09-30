"""Prospective M1-A and matched numerical controls; no scientific runner.

H&E-only features and role objects are separate from native RNA supervision.
All graph/query objects are fixed inputs. The exact quadratic solver is standard
weighted ridge, not a new mathematical or empirical efficacy claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import hashlib
from typing import Sequence

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu


# Content-addressed reuse is identical for every family. Root clears this at
# each role transition; fitted target/output objects never enter this cache.
_RIDGE_CACHE = OrderedDict()
_RIDGE_CACHE_LIMIT = 2
_RIDGE_CACHE_MAX_BYTES = 256 * 1024 ** 2
_RIDGE_CACHE_BYTES = 0
_RIDGE_CACHE_STATS = {"hits": 0, "misses": 0, "evictions": 0}


def clear_ridge_cache(reset_stats=True):
    """Release all decomposition arrays before changing the fitting role."""
    global _RIDGE_CACHE_BYTES
    _RIDGE_CACHE.clear()
    _RIDGE_CACHE_BYTES = 0
    if reset_stats:
        for name in _RIDGE_CACHE_STATS:
            _RIDGE_CACHE_STATS[name] = 0


def configure_ridge_cache(max_entries=2, max_bytes=256 * 1024 ** 2):
    """Configure bounded reuse (at most four entries); clear old role state."""
    global _RIDGE_CACHE_LIMIT, _RIDGE_CACHE_MAX_BYTES
    if not isinstance(max_entries, (int, np.integer)) or not 0 <= max_entries <= 4:
        raise ValueError("ridge cache supports zero to four entries")
    if not isinstance(max_bytes, (int, np.integer)) or max_bytes < 0:
        raise ValueError("cache byte limit must be a nonnegative integer")
    clear_ridge_cache()
    _RIDGE_CACHE_LIMIT, _RIDGE_CACHE_MAX_BYTES = int(max_entries), int(max_bytes)


def ridge_cache_info():
    return {**_RIDGE_CACHE_STATS, "entries": len(_RIDGE_CACHE), "bytes": _RIDGE_CACHE_BYTES,
            "max_entries": _RIDGE_CACHE_LIMIT, "max_bytes": _RIDGE_CACHE_MAX_BYTES}


def _weighted_design_decomposition(design, alpha, use_cache=True):
    global _RIDGE_CACHE_BYTES
    key = None
    if use_cache and _RIDGE_CACHE_LIMIT and _RIDGE_CACHE_MAX_BYTES:
        content = hashlib.sha256()
        content.update(str(design.shape).encode("ascii"))
        content.update(memoryview(design).cast("B"))
        content.update(memoryview(alpha).cast("B"))
        key = content.digest()
        if key in _RIDGE_CACHE:
            _RIDGE_CACHE_STATS["hits"] += 1
            value = _RIDGE_CACHE.pop(key)
            _RIDGE_CACHE[key] = value
            return value
        _RIDGE_CACHE_STATS["misses"] += 1
    value = linalg.svd(np.sqrt(alpha)[:, None] * design, full_matrices=False, check_finite=False)
    if key is not None:
        size = sum(array.nbytes for array in value)
        if size <= _RIDGE_CACHE_MAX_BYTES:
            while _RIDGE_CACHE and (len(_RIDGE_CACHE) >= _RIDGE_CACHE_LIMIT or
                                    _RIDGE_CACHE_BYTES + size > _RIDGE_CACHE_MAX_BYTES):
                _, evicted = _RIDGE_CACHE.popitem(last=False)
                _RIDGE_CACHE_BYTES -= sum(array.nbytes for array in evicted)
                _RIDGE_CACHE_STATS["evictions"] += 1
            for array in value:
                array.setflags(write=False)
            _RIDGE_CACHE[key] = value
            _RIDGE_CACHE_BYTES += size
    return value


def _matrix(value, name, columns=None):
    out = np.array(value, dtype=float, order="C", copy=True)
    if out.ndim != 2 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite matrix")
    if columns is not None and out.shape[1] != columns:
        raise ValueError(f"{name} has incompatible columns")
    out.setflags(write=False)
    return out


def _vector(value, name, length=None, nonnegative=False):
    out = np.array(value, dtype=float, copy=True)
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite vector")
    if length is not None and len(out) != length:
        raise ValueError(f"{name} has incompatible length")
    if nonnegative and np.any(out < 0):
        raise ValueError(f"{name} must be nonnegative")
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class RoleMetadata:
    fit_groups: tuple[str, ...]
    tune_groups: tuple[str, ...]
    evaluation_groups: tuple[str, ...]

    def __post_init__(self):
        roles = []
        for name in ("fit_groups", "tune_groups", "evaluation_groups"):
            values = tuple(getattr(self, name))
            if any(not isinstance(v, str) or not v for v in values):
                raise ValueError("role group IDs must be nonempty strings")
            if len(values) != len(set(values)):
                raise ValueError("duplicate group in role")
            object.__setattr__(self, name, values)
            roles.append(set(values))
        if not roles[0] or any(roles[i] & roles[j] for i in range(3) for j in range(i)):
            raise ValueError("fit/tune/evaluation groups must be disjoint; fit is nonempty")

    def require_fit(self, groups):
        values = tuple(groups)
        if not values or not set(values).issubset(self.fit_groups):
            raise ValueError("fitter received a non-fitting group")

    def require_known(self, group):
        if group not in self.fit_groups + self.tune_groups + self.evaluation_groups:
            raise ValueError("group is absent from declared roles")


@dataclass(frozen=True)
class ImageSites:
    group_id: str
    image_features: np.ndarray
    neighborhood_features: np.ndarray
    coordinates: np.ndarray

    def __post_init__(self):
        x = _matrix(self.image_features, "image_features")
        n = _matrix(self.neighborhood_features, "neighborhood_features", x.shape[1])
        xy = _matrix(self.coordinates, "coordinates")
        if not self.group_id or not len(x) or len(n) != len(x) or len(xy) != len(x):
            raise ValueError("image site/group dimensions disagree")
        for name, value in (("image_features", x), ("neighborhood_features", n), ("coordinates", xy)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class GraphSupport:
    n_nodes: int
    edges: np.ndarray
    edge_weights: np.ndarray
    normalize_degree: bool = True

    def __post_init__(self):
        raw = np.asarray(self.edges)
        if raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
            raise ValueError("edges must have two finite integer columns")
        if not np.equal(raw, np.floor(raw)).all():
            raise ValueError("edges must contain integer indices")
        e = np.array(raw, dtype=np.int64, copy=True)
        if not isinstance(self.n_nodes, (int, np.integer)) or self.n_nodes < 1:
            raise ValueError("n_nodes must be positive")
        if len(e) and (np.any(e < 0) or np.any(e >= self.n_nodes) or np.any(e[:, 0] == e[:, 1])):
            raise ValueError("invalid graph endpoint")
        if len({tuple(sorted(pair)) for pair in e.tolist()}) != len(e):
            raise ValueError("duplicate unoriented graph edge")
        weights = _vector(self.edge_weights, "edge_weights", len(e))
        if np.any(weights <= 0):
            raise ValueError("geometry edge weights must be positive")
        if self.normalize_degree and len(e):
            weights = weights / (2 * weights.sum() / self.n_nodes)
        e.setflags(write=False)
        weights.setflags(write=False)
        object.__setattr__(self, "edges", e)
        object.__setattr__(self, "edge_weights", weights)

    def incidence(self):
        rows = np.repeat(np.arange(len(self.edges)), 2)
        values = np.tile([1., -1.], len(self.edges))
        return sparse.csr_matrix((values, (rows, self.edges.ravel())), shape=(len(self.edges), self.n_nodes))


@dataclass(frozen=True)
class ReportBank:
    gamma: np.ndarray
    report_weights: np.ndarray

    def __post_init__(self):
        gamma = _matrix(self.gamma, "gamma")
        weights = _vector(self.report_weights, "report_weights", len(gamma), True)
        if np.any(gamma < 0) or not np.allclose(gamma.sum(axis=1), 1., atol=1e-12, rtol=0):
            raise ValueError("each gamma row must be nonnegative and sum to one")
        if len(gamma) and weights.sum() <= 0:
            raise ValueError("report weights must have positive total")
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "report_weights", weights)

    def operator(self, graph):
        if self.gamma.shape[1] != len(graph.edges):
            raise ValueError("report coupling/graph edge count disagrees")
        return np.asarray(graph.incidence().T @ self.gamma.T).T

    def marginals(self, graph):
        self.operator(graph)
        positive = np.zeros((len(self.gamma), graph.n_nodes))
        negative = np.zeros_like(positive)
        for k, (i, j) in enumerate(graph.edges):
            positive[:, i] += self.gamma[:, k]
            negative[:, j] += self.gamma[:, k]
        return positive, negative


def patient_equal_row_weights(groups, within_weights=None):
    """Each distinct group totals 1/P, irrespective of its row/slide count."""
    groups = tuple(groups)
    if not groups:
        raise ValueError("empty group rows")
    weights = np.ones(len(groups)) if within_weights is None else _vector(within_weights, "within_weights", len(groups), True)
    answer = np.zeros(len(groups))
    unique = tuple(dict.fromkeys(groups))
    for group in unique:
        indices = np.array([g == group for g in groups])
        total = weights[indices].sum()
        if total <= 0:
            raise ValueError("each group needs positive row weight")
        answer[indices] = weights[indices] / total / len(unique)
    return answer


def symmetric_context(phi, neighbor, coordinates, edges, distance_scale=1.):
    """No learned or RNA argument; reversal leaves each context unchanged."""
    i, j = np.asarray(edges, dtype=int).T
    distance = np.linalg.norm(coordinates[i] - coordinates[j], axis=1) / distance_scale
    return np.column_stack(((phi[i] + phi[j]) / 2, np.abs(phi[i] - phi[j]),
                            (neighbor[i] + neighbor[j]) / 2, distance))


def antisymmetric_tensor_features(phi, edges, context_basis):
    i, j = np.asarray(edges, dtype=int).T
    width = phi.shape[1] * np.asarray(context_basis).shape[1]
    return ((phi[i] - phi[j])[:, :, None] * np.asarray(context_basis)[:, None, :]).reshape(len(i), width)


@dataclass(frozen=True)
class FittedImageMap:
    roles: RoleMetadata
    fit_groups_used: tuple[str, ...]
    image_mean: np.ndarray
    image_scale: np.ndarray
    components: np.ndarray
    pc_scale: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    context_centers: np.ndarray
    context_bandwidth: float
    distance_scale: float
    fourier_weights: np.ndarray
    fourier_phase: np.ndarray

    @classmethod
    def fit(cls, slides: Sequence[ImageSites], graphs: Sequence[GraphSupport], roles: RoleMetadata,
            n_components=32, n_contexts=8, n_fourier=32, seed=7301):
        if not isinstance(roles, RoleMetadata):
            raise TypeError("RoleMetadata is required")
        roles.require_fit(s.group_id for s in slides)
        if len(slides) != len(graphs) or not 1 <= n_components <= 32 or not 0 <= n_contexts <= 8:
            raise ValueError("image-map dimensions/graph count exceed contract")
        if not 0 <= n_fourier <= 64:
            raise ValueError("random Fourier capacity must be between zero and 64")
        x = np.vstack([s.image_features for s in slides])
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.
        z = (x - mean) / scale
        _, singular, vt = linalg.svd(z, full_matrices=False, check_finite=False)
        k = min(n_components, x.shape[1], max(1, len(x) - 1))
        components = vt[:k].copy()
        # Deterministic eigenvector sign, including cross-BLAS reproducibility.
        for row in components:
            anchor = np.argmax(np.abs(row))
            if row[anchor] < 0:
                row *= -1
        pc_scale = singular[:k] / np.sqrt(len(x))
        pc_scale[pc_scale < 1e-12] = 1.
        distances = []
        for slide, graph in zip(slides, graphs):
            if len(slide.image_features) != graph.n_nodes:
                raise ValueError("image/graph node count disagrees")
            i, j = graph.edges.T
            distances.extend(np.linalg.norm(slide.coordinates[i] - slide.coordinates[j], axis=1).tolist())
        positive = np.asarray(distances)[np.asarray(distances) > 0]
        distance_scale = float(np.median(positive)) if len(positive) else 1.
        contexts = []
        for slide, graph in zip(slides, graphs):
            phi = ((slide.image_features - mean) / scale) @ components.T / pc_scale
            neighbor = ((slide.neighborhood_features - mean) / scale) @ components.T / pc_scale
            contexts.append(symmetric_context(phi, neighbor, slide.coordinates, graph.edges, distance_scale))
        raw = np.vstack(contexts)
        cmean = raw.mean(axis=0) if len(raw) else np.zeros(3 * k + 1)
        cscale = raw.std(axis=0) if len(raw) else np.ones(3 * k + 1)
        cscale[cscale < 1e-12] = 1.
        standardized = (raw - cmean) / cscale
        centers = []
        if len(raw) and n_contexts:
            first = int(np.argmin(np.sum(standardized ** 2, axis=1)))
            centers.append(standardized[first])
            nearest = np.sum((standardized - centers[0]) ** 2, axis=1)
            for _ in range(1, min(n_contexts, len(raw))):
                index = int(np.argmax(nearest))
                if nearest[index] <= 1e-20:
                    break
                centers.append(standardized[index])
                nearest = np.minimum(nearest, np.sum((standardized - centers[-1]) ** 2, axis=1))
        centers = np.asarray(centers).reshape(-1, 3 * k + 1)
        pair_distances = [np.linalg.norm(a - b) for i, a in enumerate(centers) for b in centers[:i]]
        bandwidth = float(np.median(pair_distances)) if pair_distances else 1.
        bandwidth = max(bandwidth, 1e-12)
        rng = np.random.default_rng(seed)
        frequencies = rng.normal(size=(2 * k, n_fourier)) / np.sqrt(2 * k)
        phases = rng.uniform(0, 2 * np.pi, n_fourier)
        arrays = (mean, scale, components, pc_scale, cmean, cscale, centers, frequencies, phases)
        for array in arrays:
            array.setflags(write=False)
        return cls(roles, tuple(dict.fromkeys(s.group_id for s in slides)), mean, scale, components,
                   pc_scale, cmean, cscale, centers, bandwidth, distance_scale, frequencies, phases)

    def transform(self, slide: ImageSites):
        self.roles.require_known(slide.group_id)
        if slide.image_features.shape[1] != len(self.image_mean):
            raise ValueError("encoder dimension changed")
        phi = ((slide.image_features - self.image_mean) / self.image_scale) @ self.components.T / self.pc_scale
        neighbor = ((slide.neighborhood_features - self.image_mean) / self.image_scale) @ self.components.T / self.pc_scale
        return phi, neighbor

    def context_basis(self, raw_context):
        raw_context = _matrix(raw_context, "raw_context", len(self.context_mean))
        normalized = (raw_context - self.context_mean) / self.context_scale
        distance2 = np.sum((normalized[:, None, :] - self.context_centers[None, :, :]) ** 2, axis=2)
        return np.column_stack((np.ones(len(normalized)), np.exp(-distance2 / (2 * self.context_bandwidth ** 2))))

    def fourier(self, phi, neighbor):
        if not len(self.fourier_phase):
            return np.empty((len(phi), 0))
        return np.sqrt(2 / len(self.fourier_phase)) * np.cos(np.column_stack((phi, neighbor)) @ self.fourier_weights + self.fourier_phase)


def integrate_relations(graph: GraphSupport, relations, rho):
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be strictly positive")
    v = _matrix(relations, "relations")
    if len(v) != len(graph.edges):
        raise ValueError("relation/graph edge count disagrees")
    b = graph.incidence()
    weighted_b = b.multiply(graph.edge_weights[:, None])
    system = (b.T @ weighted_b + rho * sparse.eye(graph.n_nodes)).tocsc()
    rhs = np.asarray(b.T @ (graph.edge_weights[:, None] * v))
    return splu(system).solve(rhs)


@dataclass(frozen=True)
class PreparedSlide:
    group_id: str
    phi: np.ndarray
    neighbor: np.ndarray
    node_basic: np.ndarray
    node_contextual: np.ndarray
    relations: np.ndarray
    integrated: np.ndarray
    operator: np.ndarray
    direct_report: np.ndarray
    graph: GraphSupport
    reports: ReportBank
    capacity: str


def prepare_slide(slide: ImageSites, graph: GraphSupport, reports: ReportBank,
                  feature_map: FittedImageMap, rho=1., capacity="full"):
    """Image/support-only deployment map; RNA cannot enter this signature."""
    if capacity not in ("small", "full") or len(slide.image_features) != graph.n_nodes:
        raise ValueError("invalid contextual capacity or graph/site shape")
    phi, neighbor = feature_map.transform(slide)
    raw = symmetric_context(phi, neighbor, slide.coordinates, graph.edges, feature_map.distance_scale)
    context = feature_map.context_basis(raw)
    v = antisymmetric_tensor_features(phi, graph.edges, context)
    h = integrate_relations(graph, v, rho)
    node_basic = np.column_stack((np.ones(len(phi)), phi, neighbor))
    incident = np.zeros((len(phi), context.shape[1]))
    degree = np.zeros(len(phi))
    for e, (i, j) in enumerate(graph.edges):
        for index in (i, j):
            incident[index] += graph.edge_weights[e] * context[e]
            degree[index] += graph.edge_weights[e]
    incident = incident / np.maximum(degree[:, None], 1e-12)
    # Isolated nodes retain a constant context and have no invented neighbors.
    incident[degree == 0, 0] = 1.
    base = np.column_stack((phi, neighbor))
    if capacity == "full":
        base = np.column_stack((base, feature_map.fourier(phi, neighbor)))
        interactions = (base[:, :, None] * incident[:, None, :]).reshape(len(phi), -1)
        node_contextual = np.column_stack((np.ones(len(phi)), base, incident[:, 1:], interactions))
    else:
        node_contextual = np.column_stack((np.ones(len(phi)), base, incident[:, 1:]))
    a = reports.operator(graph)
    positive, negative = reports.marginals(graph)
    pphi, nphi = positive @ phi, negative @ phi
    pn, nn = positive @ neighbor, negative @ neighbor
    mean_distance = reports.gamma @ raw[:, -1]
    region_context = np.column_stack(((pphi + nphi) / 2, np.abs(pphi - nphi), (pn + nn) / 2, mean_distance))
    region_basis = feature_map.context_basis(region_context)
    regional_difference = a @ base
    regional_tensor = (regional_difference[:, :, None] * region_basis[:, None, :]).reshape(len(a), base.shape[1] * region_basis.shape[1])
    direct = np.column_stack((reports.gamma @ v, a @ node_contextual, regional_tensor))
    if direct.shape[1] > 4096:
        raise ValueError("direct report capacity exceeded the frozen 4096 feature limit")
    return PreparedSlide(slide.group_id, phi, neighbor, node_basic, node_contextual,
                         v, h, a, direct, graph, reports, capacity)


def panel_program_metric(program_weights):
    w = _vector(program_weights, "program_weights")
    if not len(w):
        raise ValueError("empty panel")
    return np.outer(w, w) + np.eye(len(w)) / len(w)


def quadratic_objective(design, targets, coefficients, row_weights, ridge, output_metric=None):
    d, t, _, alpha, c = _ridge_inputs(design, targets, row_weights, ridge, output_metric)
    coefficients = _matrix(coefficients, "coefficients", t.shape[1])
    if len(coefficients) != d.shape[1]:
        raise ValueError("coefficient/design dimensions disagree")
    residual = d @ coefficients - t
    return float(np.einsum("rg,gh,rh,r->", residual, c, residual, alpha) + ridge * np.sum(coefficients ** 2))


def _ridge_inputs(design, targets, row_weights, ridge, output_metric):
    d = _matrix(design, "design")
    t = _matrix(targets, "targets")
    alpha = _vector(row_weights, "row_weights", len(d), True)
    if len(d) != len(t) or not len(d) or alpha.sum() <= 0:
        raise ValueError("ridge row dimensions/weights disagree")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be strictly positive")
    c = np.eye(t.shape[1]) if output_metric is None else _matrix(output_metric, "output_metric", t.shape[1])
    if c.shape != (t.shape[1], t.shape[1]) or not np.allclose(c, c.T, atol=1e-12, rtol=0):
        raise ValueError("output metric must be symmetric")
    if np.linalg.eigvalsh(c).min() <= 0:
        raise ValueError("output metric must be positive definite")
    return d, t, None, alpha, c


def fit_weighted_multioutput_ridge(design, targets, row_weights, ridge, output_metric=None, solver="eigen", use_cache=True):
    """Exact Frobenius-penalty ridge with a positive definite output metric.

    Thin-SVD avoids a large feature-square system for flexible direct heads.
    `kronecker` is an independent small-fixture audit, not the large-data path.
    """
    d, t, _, alpha, c = _ridge_inputs(design, targets, row_weights, ridge, output_metric)
    gram = d.T @ (alpha[:, None] * d) if solver == "kronecker" else None
    if solver == "kronecker":
        if d.shape[1] * t.shape[1] > 2048:
            raise ValueError("Kronecker audit restricted to small dimensions")
        rhs = d.T @ (alpha[:, None] * t) @ c
        system = np.kron(c.T, gram) + ridge * np.eye(d.shape[1] * t.shape[1])
        return linalg.solve(system, rhs.ravel(order="F"), assume_a="pos", check_finite=False).reshape(rhs.shape, order="F")
    if solver != "eigen":
        raise ValueError("unknown ridge solver")
    values, vectors = linalg.eigh(c, check_finite=False)
    root_alpha = np.sqrt(alpha)
    u, s, vt = _weighted_design_decomposition(d, alpha, use_cache)
    projected = u.T @ (root_alpha[:, None] * (t @ vectors))
    coefficient_eigen = vt.T @ ((s[:, None] * projected) / (s[:, None] ** 2 + ridge / values[None, :]))
    return coefficient_eigen @ vectors.T


@dataclass(frozen=True)
class NativeSupervision:
    group_id: str
    expression: np.ndarray
    observed_mask: np.ndarray | None = None

    def __post_init__(self):
        expression = np.array(self.expression, dtype=float, copy=True)
        if expression.ndim != 2 or not expression.shape[1] or np.isinf(expression).any():
            raise ValueError("expression must be a panel matrix without infinities")
        finite = np.isfinite(expression).all(axis=1)
        missing = np.isnan(expression).all(axis=1)
        if np.any(~(finite | missing)):
            raise ValueError("partly missing gene rows need an explicit panel policy, not silent deletion")
        observed = finite if self.observed_mask is None else np.array(self.observed_mask, dtype=bool, copy=True)
        if observed.ndim != 1 or len(observed) != len(expression) or np.any(observed & ~finite):
            raise ValueError("observed expression rows must be finite")
        expression.setflags(write=False)
        observed.setflags(write=False)
        object.__setattr__(self, "expression", expression)
        object.__setattr__(self, "observed_mask", observed)


def observed_report_targets(operator, supervision: NativeSupervision, baseline=None):
    """Return support-aware contrasts and availability; never zero-fill truth.

    A zero coefficient does not read its site's RNA. Unavailable rows retain
    NaN and cannot enter fitting. Baseline, when supplied, is subtracted only
    on observed RNA rows to form a supervised residual target.
    """
    a = _matrix(operator, "operator", len(supervision.expression))
    mask = supervision.observed_mask
    available = ~np.any(a[:, ~mask] != 0, axis=1)
    values = supervision.expression[mask]
    if baseline is not None:
        f0 = _matrix(baseline, "baseline", supervision.expression.shape[1])
        if f0.shape != supervision.expression.shape:
            raise ValueError("baseline/truth shape mismatch")
        values = values - f0[mask]
    target = np.full((len(a), supervision.expression.shape[1]), np.nan)
    target[available] = a[available][:, mask] @ values
    return target, available


def training_availability(prepared, supervision):
    """Small audit records for effective supervision, with all graph nodes kept."""
    records = []
    for slide, truth in zip(prepared, supervision):
        _, available = observed_report_targets(slide.operator, truth)
        i, j = slide.graph.edges.T
        records.append({"group_id": slide.group_id, "graph_nodes": slide.graph.n_nodes,
                        "observed_native_sites": int(truth.observed_mask.sum()),
                        "registered_reports": len(slide.operator), "available_reports": int(available.sum()),
                        "supervised_edges": int(np.sum(truth.observed_mask[i] & truth.observed_mask[j]))})
    return records


def _check_training(prepared, supervision, roles):
    if not isinstance(roles, RoleMetadata):
        raise TypeError("RoleMetadata is required")
    roles.require_fit(s.group_id for s in prepared)
    if len(prepared) != len(supervision):
        raise ValueError("supervision/slide count disagrees")
    panel_size = supervision[0].expression.shape[1]
    for slide, truth in zip(prepared, supervision):
        if slide.group_id != truth.group_id or truth.expression.shape != (slide.graph.n_nodes, panel_size):
            raise ValueError("native supervision identity/shape mismatch")


def _stack_native(designs, targets, groups, centered_weight=0.):
    if not np.isfinite(centered_weight) or centered_weight < 0:
        raise ValueError("centered weight must be nonnegative")
    row_groups = [group for group, design in zip(groups, designs) for _ in range(len(design))]
    within = np.concatenate([np.full(len(d), 1 / len(d)) for d in designs])
    weights = patient_equal_row_weights(row_groups, within)
    d, t = np.vstack(designs), np.vstack(targets)
    if centered_weight:
        cd = np.vstack([x - x.mean(axis=0) for x in designs])
        ct = np.vstack([y - y.mean(axis=0) for y in targets])
        d, t = np.vstack((d, cd)), np.vstack((t, ct))
        weights = np.concatenate((weights, centered_weight * weights))
    return d, t, weights


def fit_native_field(prepared, supervision, roles, ridge, centered_weight=0., contextual=False):
    _check_training(prepared, supervision, roles)
    if any(not y.observed_mask.any() for y in supervision):
        raise ValueError("native fitting group has no observed sites")
    designs = [(s.node_contextual if contextual else s.node_basic)[y.observed_mask] for s, y in zip(prepared, supervision)]
    d, t, alpha = _stack_native(designs, [y.expression[y.observed_mask] for y in supervision],
                                [s.group_id for s in prepared], centered_weight)
    return fit_weighted_multioutput_ridge(d, t, alpha, ridge)


def predict_native_field(slide, coefficients, contextual=False):
    return (slide.node_contextual if contextual else slide.node_basic) @ coefficients


def residual_field(baseline, integrated, coefficients):
    baseline = _matrix(baseline, "baseline")
    correction = np.asarray(integrated) @ np.asarray(coefficients)
    if correction.shape != baseline.shape:
        raise ValueError("residual/baseline shape mismatch")
    return baseline + correction


def _report_design(slide, family):
    if family == "A_REPORT_RELATIONAL":
        return slide.operator @ slide.integrated
    if family == "B_RAW_REPORT":
        return slide.reports.gamma @ slide.relations
    if family == "REPORT_WEIGHTED_NODE":
        return slide.operator @ slide.node_basic
    if family == "REPORT_WEIGHTED_CONTEXTUAL_NODE":
        return slide.operator @ slide.node_contextual
    if family == "CONTEXTUAL_DIRECT_REPORT":
        return slide.direct_report
    raise ValueError("unknown report family")


def fit_report_residual(prepared, supervision, baselines, roles, program_weights, ridge,
                        family="A_REPORT_RELATIONAL", native_weight=0., centered_weight=0.):
    _check_training(prepared, supervision, roles)
    if len(baselines) != len(prepared):
        raise ValueError("baseline/slide count mismatch")
    c = panel_program_metric(program_weights)
    groups, within, designs, targets = [], [], [], []
    residuals = []
    for s, y, f0 in zip(prepared, supervision, baselines):
        f0 = _matrix(f0, "baseline", y.expression.shape[1])
        if f0.shape != y.expression.shape:
            raise ValueError("baseline/truth shape mismatch")
        residuals.append((y.expression - f0)[y.observed_mask])
        report_target, available = observed_report_targets(s.operator, y, f0)
        if available.any():
            designs.append(_report_design(s, family)[available])
            targets.append(report_target[available])
            groups.extend([s.group_id] * int(available.sum()))
            within.extend(s.reports.report_weights[available].tolist())
    if not designs:
        raise ValueError("report fit has no available measured reports")
    alpha = patient_equal_row_weights(groups, within)
    d, t = np.vstack(designs), np.vstack(targets)
    if native_weight or centered_weight:
        if family not in ("REPORT_WEIGHTED_NODE", "REPORT_WEIGHTED_CONTEXTUAL_NODE"):
            raise ValueError("native anchors require a common node field")
        if native_weight <= 0 or centered_weight < 0:
            raise ValueError("native anchor weight must be positive")
        nd = [(s.node_basic if family == "REPORT_WEIGHTED_NODE" else s.node_contextual)[y.observed_mask]
              for s, y in zip(prepared, supervision)]
        if any(not len(x) for x in nd):
            raise ValueError("native anchor group has no observed sites")
        xd, yt, na = _stack_native(nd, residuals, [s.group_id for s in prepared], centered_weight)
        d, t, alpha = np.vstack((d, xd)), np.vstack((t, yt)), np.concatenate((alpha, native_weight * na))
    return fit_weighted_multioutput_ridge(d, t, alpha, ridge, c)


def predict_report_residual(slide, baseline, coefficients, family="A_REPORT_RELATIONAL"):
    return slide.operator @ np.asarray(baseline) + _report_design(slide, family) @ coefficients


def fit_same_h_native(prepared, supervision, baselines, roles, ridge, centered_weight=0.):
    _check_training(prepared, supervision, roles)
    if len(baselines) != len(prepared):
        raise ValueError("baseline/slide count mismatch")
    residuals = []
    for y, f0 in zip(supervision, baselines):
        baseline = _matrix(f0, "baseline", y.expression.shape[1])
        if baseline.shape != y.expression.shape:
            raise ValueError("baseline/truth shape mismatch")
        if not y.observed_mask.any():
            raise ValueError("native fitting group has no observed sites")
        residuals.append((y.expression - baseline)[y.observed_mask])
    d, t, alpha = _stack_native([s.integrated[y.observed_mask] for s, y in zip(prepared, supervision)], residuals,
                                [s.group_id for s in prepared], centered_weight)
    return fit_weighted_multioutput_ridge(d, t, alpha, ridge)


def fit_contextual_program(prepared, supervision, roles, program_weights, ridge, centered_weight=0.):
    _check_training(prepared, supervision, roles)
    w = _vector(program_weights, "program_weights", supervision[0].expression.shape[1])
    if any(not y.observed_mask.any() for y in supervision):
        raise ValueError("native fitting group has no observed sites")
    d, t, alpha = _stack_native([s.node_contextual[y.observed_mask] for s, y in zip(prepared, supervision)],
                                [(y.expression[y.observed_mask] @ w)[:, None] for y in supervision],
                                [s.group_id for s in prepared], centered_weight)
    return fit_weighted_multioutput_ridge(d, t, alpha, ridge)


def predict_contextual_program(slide, coefficients):
    return (slide.operator @ slide.node_contextual @ coefficients).ravel()


@dataclass(frozen=True)
class CoastMatchedFit:
    node_coefficients: np.ndarray
    edge_coefficients: np.ndarray


def fit_coast_matched(prepared, supervision, roles, program_weights, ridge, edge_weight=1., contextual=True):
    """Joint shared-parameter native/raw-edge objective; transparent adaptation.

    Native prediction X U; raw edge prediction B X U + V W. Both heads see
    all native and geometry-edge labels; raw relations need not be integrable.
    """
    _check_training(prepared, supervision, roles)
    if not np.isfinite(edge_weight) or edge_weight <= 0:
        raise ValueError("edge objective weight must be positive")
    nd = [s.node_contextual if contextual else s.node_basic for s in prepared]
    if any(not y.observed_mask.any() for y in supervision):
        raise ValueError("native fitting group has no observed sites")
    native_d = [np.column_stack((x, np.zeros((len(x), s.relations.shape[1]))))[y.observed_mask]
                for x, s, y in zip(nd, prepared, supervision)]
    native_x, native_t, native_a = _stack_native(native_d, [y.expression[y.observed_mask] for y in supervision], [s.group_id for s in prepared])
    edge_d, edge_t, edge_groups, within = [], [], [], []
    for x, s, y in zip(nd, prepared, supervision):
        i, j = s.graph.edges.T
        valid = y.observed_mask[i] & y.observed_mask[j]
        if not valid.any():
            continue
        b = s.graph.incidence()
        edge_d.append(np.column_stack((b @ x, s.relations))[valid])
        edge_t.append(y.expression[i[valid]] - y.expression[j[valid]])
        edge_groups.extend([s.group_id] * int(valid.sum()))
        within.extend((s.graph.edge_weights[valid] / s.graph.edge_weights[valid].sum()).tolist())
    if not edge_d:
        raise ValueError("COAST-style control needs at least one fitting edge")
    edge_a = patient_equal_row_weights(edge_groups, within)
    d, t = np.vstack((native_x, np.vstack(edge_d))), np.vstack((native_t, np.vstack(edge_t)))
    alpha = np.concatenate((native_a, edge_weight * edge_a))
    coefficients = fit_weighted_multioutput_ridge(d, t, alpha, ridge, panel_program_metric(program_weights))
    ncols = nd[0].shape[1]
    return CoastMatchedFit(coefficients[:ncols], coefficients[ncols:])


def predict_coast_matched(slide, fitted, contextual=True):
    x = slide.node_contextual if contextual else slide.node_basic
    raw_edge = slide.graph.incidence() @ x @ fitted.node_coefficients + slide.relations @ fitted.edge_coefficients
    return slide.reports.gamma @ raw_edge


def prospective_config_grid(family):
    """Finite distinct proposals; root freezes final grids before outcomes."""
    if family == "RIDGE":
        return tuple({"ridge": x} for x in (.1, 1., 10.))
    if family in ("A_REPORT_RELATIONAL", "SAME_H_NATIVE", "SAME_H_CENTERED"):
        return tuple({"rho": r, "ridge": x} for r in (.1, 1.) for x in (.01, .1, 1.))
    if family == "CGL":
        return tuple({"ridge": x, "centered_weight": c} for x in (.1, 1., 10.) for c in (.1, 1.))
    if family in ("CONTEXTUAL_PROGRAM_NODE", "CONTEXTUAL_DIRECT_REPORT"):
        return tuple({"ridge": x, "capacity": c} for x in (.01, .1, 1.) for c in ("small", "full"))
    if family in ("REPORT_WEIGHTED_NODE", "REPORT_WEIGHTED_CONTEXTUAL_NODE"):
        return tuple({"ridge": x, "native_weight": n, "centered_weight": 1.} for x in (.01, .1, 1.) for n in (.1, 1.))
    if family == "COAST_RAW_EDGE_NATIVE":
        return tuple({"ridge": x, "edge_weight": e} for x in (.01, .1, 1.) for e in (.1, 1.))
    if family == "B_RAW_REPORT":
        return tuple({"ridge": x} for x in (.01, .1, 1.))
    raise ValueError("unknown grid family")
