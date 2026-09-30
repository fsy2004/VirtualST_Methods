"""Shared-context conservative multiscale binomial mean field, new S4 candidate.

Independent implementation; no external code copied. Spatial mass conservation,
multiscale/count fitting and tree regression are established ideas (Kolaczyk &
Nowak 2004; Nunes & Nason 2009; see construction report). This H&E-conditioned
learner is a proposed empirical adaptation, not a theorem or reproduction.
No target counts/library enter predict_count_field. fit_count_field must only
be called inside a prospectively frozen fitting role/card.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

EPSILON = 1e-8


@dataclass
class CountFieldExample:
    features: np.ndarray
    geometry: np.ndarray
    mass: np.ndarray
    counts: np.ndarray
    library: np.ndarray
    operators: np.ndarray | None = None


def _support(features, geometry, mass):
    x, g, m = (np.asarray(v, dtype=float) for v in (features, geometry, mass))
    if x.ndim != 2 or g.shape != (len(x), 2) or m.shape != (len(x),) or not len(x):
        raise ValueError("Paired nonempty native H&E/geometry/mass required")
    if not all(np.isfinite(v).all() for v in (x, g, m)) or np.any(m <= 0):
        raise ValueError("Finite descriptors and positive lawful spatial masses required")
    total = m.sum()
    if not np.isfinite(total):
        raise ValueError("Spatial mass sum is not finite")
    return x, g, m / total


def build_hierarchy(features, geometry, mass, *, max_depth=None):
    """Weighted geometry splits never separate tied locations by row index.

    Permutation and mass-preserving duplicate refinement leave the tree's
    spatial atoms/contexts unchanged. Identical locations form one terminal
    atom; differing observations at one location are not finer support.
    """
    x, g, m = _support(features, geometry, mass)
    if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 0):
        raise ValueError("max_depth is None or a nonnegative integer")
    nodes = []

    def grow(ids, depth):
        index = len(nodes)
        weights = m[ids] / m[ids].sum()
        node = {"ids": ids, "mass": float(m[ids].sum()), "depth": depth,
                "mean": weights @ x[ids], "left": None, "right": None}
        nodes.append(node)
        if len(ids) <= 1 or (max_depth is not None and depth >= max_depth):
            return index
        spread = np.ptp(g[ids], axis=0)
        axis = int(np.argmax(spread))
        values, inverse = np.unique(g[ids, axis], return_inverse=True)
        if len(values) < 2:
            return index
        grouped_mass = np.bincount(inverse, weights=m[ids], minlength=len(values))
        distances = np.abs(np.cumsum(grouped_mass)[:-1] - node["mass"] / 2)
        # Deterministic lower-coordinate tie rule. Roundoff in summation order
        # must not choose a different geometric tree after permutation.
        tolerance = max(1e-15, node["mass"] * 1e-12)
        cut = int(np.flatnonzero(distances <= distances.min() + tolerance)[0])
        left_ids, right_ids = ids[inverse <= cut], ids[inverse > cut]
        left, right = grow(left_ids, depth + 1), grow(right_ids, depth + 1)
        ratio = nodes[left]["mass"] / node["mass"]
        difference = nodes[left]["mean"] - nodes[right]["mean"]
        node.update(left=left, right=right, ratio=float(ratio),
                    context=np.r_[1., node["mean"], difference, np.abs(difference),
                                  ratio, node["mass"], float(depth)])
        return index

    grow(np.arange(len(x)), 0)
    root_context = np.r_[1., m @ x, m @ (x * x)]
    levels = max((n["depth"] for n in nodes if n["left"] is not None), default=-1) + 1
    return {"nodes": nodes, "root_context": root_context, "mass": m,
            "native_sites": len(x), "levels": levels, "context_size": 3 * x.shape[1] + 4}


def feasible_detail(parent, ratio, *, epsilon=EPSILON):
    if not (epsilon <= parent <= 1 - epsilon and 0 < ratio < 1):
        raise ValueError("Interior spatial split and bounded probability required")
    lower = max((epsilon - parent) / (1 - ratio), (parent - (1 - epsilon)) / ratio)
    upper = min(((1 - epsilon) - parent) / (1 - ratio), (parent - epsilon) / ratio)
    return float(lower), float(upper)


def _decode_torch(hierarchy, root_parameter, detail_parameter):
    import torch
    dtype = root_parameter.dtype
    root_context = torch.as_tensor(hierarchy["root_context"], dtype=dtype)
    parent = EPSILON + (1 - 2 * EPSILON) * torch.sigmoid(root_context @ root_parameter)
    native = [None] * hierarchy["native_sites"]
    node_values = []

    def visit(index, probability):
        node = hierarchy["nodes"][index]
        node_values.append((index, probability))
        if node["left"] is None:
            for j in node["ids"]:
                native[j] = probability
            return
        r = node["ratio"]
        lower = torch.maximum((EPSILON - probability) / (1 - r),
                              (probability - (1 - EPSILON)) / r)
        upper = torch.minimum(((1 - EPSILON) - probability) / (1 - r),
                              (probability - EPSILON) / r)
        width = upper - lower
        if float(width.detach()) <= 1e-15:
            delta = probability * 0
        else:
            context = torch.as_tensor(node["context"], dtype=dtype)
            score = context @ detail_parameter[node["depth"]]
            # Centered logistic maps score=0 to delta=0, respecting asymmetric
            # feasible bounds. Free score covers the interval's interior.
            offset = torch.log(-lower) - torch.log(upper)
            delta = lower + width * torch.sigmoid(score + offset)
        visit(node["left"], probability + (1 - r) * delta)
        visit(node["right"], probability - r * delta)

    visit(0, parent)
    return torch.stack(native), node_values


def predict_count_field(model, features, geometry, mass, *, return_nodes=False):
    """H&E-only conditional mean fraction; library/count/query absent."""
    import torch
    x = (np.asarray(features, dtype=float) - model["feature_center"]) / model["feature_scale"]
    hierarchy = build_hierarchy(x, geometry, mass, max_depth=model["max_depth"])
    if hierarchy["levels"] > len(model["detail_parameter"]):
        raise ValueError("Deployment hierarchy exceeds frozen depth parameter bank")
    field, values = _decode_torch(hierarchy,
        torch.as_tensor(model["root_parameter"], dtype=torch.float64),
        torch.as_tensor(model["detail_parameter"], dtype=torch.float64))
    output = field.detach().numpy()
    return (output, hierarchy, {i: float(v.detach()) for i, v in values}) if return_nodes else output


def binomial_objective(probability, counts, library):
    """Native composite NLL per observed trial; constants independent of pi omitted."""
    p, c, l = (np.asarray(v, dtype=float) for v in (probability, counts, library))
    if p.shape != c.shape or c.shape != l.shape or not len(p):
        raise ValueError("Paired nonempty probabilities/counts/library required")
    if not all(np.isfinite(v).all() for v in (p, c, l)) or np.any(l < 1) or np.any(c < 0) or np.any(c > l):
        raise ValueError("Invalid native count observation")
    if np.any(c != np.floor(c)) or np.any(l != np.floor(l)) or np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("Integer counts and interior probabilities required")
    return float(-(c * np.log(p) + (l - c) * np.log1p(-p)).sum() / l.sum())


def fit_count_field(examples, *, max_depth=4, detail_penalty=0.01, maxiter=200):
    """Shared H&E node-context learner, callable only after a scientific freeze.

    Two scientific tuning knobs: maximum depth and detail_penalty. Report
    weight=1 and tiny root stabilization=1e-6 are fixed implementation choices.
    L affects only fitting likelihood, never spatial mass or prediction.
    Patient-equal composite NLL + equal-operator squared error. This is not
    an iid-coordinate coverage theorem or a count-likelihood reproduction.
    """
    import torch
    from scipy.optimize import minimize
    if not examples or max_depth is None or max_depth < 0 or detail_penalty < 0:
        raise ValueError("Nonempty fitting role, finite depth and nonnegative penalty required")
    supports = [_support(e.features, e.geometry, e.mass) for e in examples]
    dimension = supports[0][0].shape[1]
    if any(x.shape[1] != dimension for x, _, _ in supports):
        raise ValueError("Shared H&E feature contract required")
    center = np.mean([m @ x for x, _, m in supports], axis=0)
    variance = np.mean([m @ ((x - center) ** 2) for x, _, m in supports], axis=0)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.
    trees = [build_hierarchy((x - center) / scale, g, m, max_depth=max_depth) for x, g, m in supports]
    root_size, context_size = 1 + 2 * dimension, 3 * dimension + 4
    observed = []
    for e, tree in zip(examples, trees):
        c, l = np.asarray(e.counts, dtype=float), np.asarray(e.library, dtype=float)
        binomial_objective(np.full(len(c), .5), c, l)
        if len(c) != tree["native_sites"]:
            raise ValueError("Native observation support mismatch")
        a = np.empty((0, len(c))) if e.operators is None else np.asarray(e.operators, dtype=float)
        if a.ndim != 2 or a.shape[1] != len(c) or not np.isfinite(a).all():
            raise ValueError("Invalid fitting operator bank")
        observed.append(tuple(torch.as_tensor(v, dtype=torch.float64) for v in (c, l, a)))
    size = root_size + max_depth * context_size
    initial = np.zeros(size)
    pooled = np.mean([float((c / l).mean()) for c, l, _ in observed])
    pooled = np.clip(pooled, 1e-5, 1 - 1e-5)
    initial[0] = np.log(pooled / (1 - pooled))

    def objective(vector):
        parameter = torch.tensor(vector, dtype=torch.float64, requires_grad=True)
        root, detail = parameter[:root_size], parameter[root_size:].reshape(max_depth, context_size)
        loss = root.square().sum() * 1e-6
        if max_depth:
            weights = torch.arange(1, max_depth + 1, dtype=torch.float64)
            loss = loss + detail_penalty * (detail.square().sum(1) * weights).sum()
        for tree, (c, l, a) in zip(trees, observed):
            probability, _ = _decode_torch(tree, root, detail)
            native = -(c * torch.log(probability) + (l - c) * torch.log1p(-probability)).sum() / l.sum()
            report = (a @ (probability - c / l)).square().mean() if len(a) else native * 0
            loss = loss + (native + report) / len(examples)
        loss.backward()
        return float(loss.detach()), parameter.grad.detach().numpy()

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError("Count-field optimization incomplete: " + str(result.message))
    return {"root_parameter": result.x[:root_size],
            "detail_parameter": result.x[root_size:].reshape(max_depth, context_size),
            "feature_center": center, "feature_scale": scale, "max_depth": max_depth,
            "detail_penalty": detail_penalty, "objective": float(result.fun),
            "fit_patients": len(examples), "optimizer_iterations": int(result.nit),
            "status": "FITTING_RESULT_ONLY_NO_COVERAGE_OR_EFFICACY_CLAIM"}
