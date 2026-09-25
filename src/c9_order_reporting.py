"""Frozen C9 ordinal reporting fixture: native-order learners and common policy.

All region IDs in public records are one based. Array indices are zero based.
This module has no data access or side effects at import time.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logsumexp, ndtr, ndtri, softmax
from scipy.stats import beta as beta_dist


REGIONS = tuple(range(1, 5))
TRIPLES = tuple(itertools.combinations(REGIONS, 3))
ORDERS = tuple(itertools.permutations(REGIONS))
ACTIONS = tuple(sorted(a for triple in TRIPLES for a in itertools.permutations(triple)))
PAIRS = tuple(itertools.combinations(range(4), 2))
ACTION_TRIPLE = np.array([TRIPLES.index(tuple(sorted(a))) for a in ACTIONS], dtype=np.int8)
ORDER_INDEX = {order: i for i, order in enumerate(ORDERS)}
ACTION_INDEX = {action: i for i, action in enumerate(ACTIONS)}
TRIPLE_ACTION_BY_ORDER = np.array(
    [[ACTION_INDEX[tuple(v for v in order if v in triple)] for order in ORDERS]
     for triple in TRIPLES], dtype=np.int8
)
COMPAT = np.array(
    [[int(tuple(v for v in order if v in action) == action) for order in ORDERS]
     for action in ACTIONS], dtype=np.float64
)
ATOM_TRUTH = np.array(
    [[int(order.index(a[0]) < order.index(a[1])),
      int(order.index(a[1]) < order.index(a[2]))] for a in ACTIONS for order in ORDERS],
    dtype=np.int8,
).reshape(24, 24, 2)
PAIR_SUM = ATOM_TRUTH.sum(axis=2).astype(np.float64)
T = np.array([-1.5, -0.5, 0.5, 1.5])
G = np.array([-1.0, 1.0, -1.0, 1.0])
BETA_STAR = np.array([4.5, 2.0, 1.0])
GRID = np.array(list(itertools.product(np.linspace(-1, 1, 9), repeat=2)))
CENTERS = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=2)))
TUNE_ACTIONS = np.array([i for i, a in enumerate(ACTIONS) if tuple(sorted(a)) in TRIPLES[:2]])
EVAL_ACTIONS = np.array([i for i, a in enumerate(ACTIONS) if tuple(sorted(a)) in TRIPLES[2:]])
SETTINGS = {
    "ORDER-PL": tuple((v,) for v in (0.0, 0.001, 0.01, 0.1, 1.0)),
    "PAIR-PL": tuple((v,) for v in (0.0, 0.001, 0.01, 0.1, 1.0)),
    "GAUSS-PROBIT": tuple((v,) for v in (0.0, 0.001, 0.01, 0.1, 1.0)),
    "GAUSS-SHRINK": tuple(itertools.product((0.001, 0.01, 0.1, 1.0), (0.25, 0.75, 1.0))),
    "NATIVE-SOFTMAX": tuple((v,) for v in (0.001, 0.01, 0.1, 1.0, 10.0)),
    "QUERY-SOFTMAX": tuple((v,) for v in (0.001, 0.01, 0.1, 1.0, 10.0)),
    "KERNEL-NATIVE": tuple(itertools.product((0.25, 0.5, 1.0, 2.0, math.inf), (0.0, 0.01, 0.05, 0.2))),
}
LEARNED = tuple(SETTINGS)
ALL_ARMS = LEARNED + ("ORACLE",)


def h_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.stack((np.broadcast_to(T, (len(x), 4)), x[:, 0, None] * T,
                     x[:, 1, None] * G), axis=2)


def phi_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    a, b = x[:, 0], x[:, 1]
    polynomial = np.stack((np.ones(len(x)), a, b, a * a, a * b, b * b), axis=1)
    radial = np.exp(-np.sum((x[:, None, :] - CENTERS[None, :, :]) ** 2, axis=2) / 2)
    return np.concatenate((polynomial, radial), axis=1)


def observed_orders(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 4 or not np.isfinite(y).all():
        raise ValueError("native Y must be a finite n by 4 array")
    if np.any(np.diff(np.sort(y, axis=1), axis=1) == 0):
        raise ValueError("unexplained exact native tie")
    return np.argsort(-y, axis=1).astype(np.int8) + 1


def order_indices(order: np.ndarray) -> np.ndarray:
    return np.array([ORDER_INDEX[tuple(row)] for row in order], dtype=np.int8)


def role_arrays(seed: int, process: str, role: int, n: int) -> dict:
    process_index = {"SUPPORTIVE": 0, "NULL": 1, "HOSTILE": 2}[process]
    rng = np.random.default_rng(np.random.SeedSequence([seed, process_index, role]))
    context = rng.integers(0, 81, size=n)
    x = GRID[context]
    uniform = rng.uniform(low=1e-12, high=1 - 1e-12, size=n)
    offset = 8 * np.tan(np.pi * (uniform - 0.5))
    scale = np.exp(1.25 * rng.normal(size=n))
    utility = h_features(x) @ BETA_STAR
    if process == "SUPPORTIVE":
        latent = utility + rng.gumbel(size=(n, 4))
    elif process == "NULL":
        latent = rng.gumbel(size=(n, 4))
    else:
        e = rng.normal(size=(n, 4))
        v = rng.normal(size=n)
        latent = utility + e + 3 * v[:, None] * G
    y = offset[:, None] + scale[:, None] * latent
    order = observed_orders(y)
    return {"x": x, "y": y, "context": context.astype(np.int8), "order": order,
            "order_id": order_indices(order), "patient_id": np.arange(n, dtype=np.int32),
            "role_id": np.full(n, role, dtype=np.int8)}


def pl_probabilities(h: np.ndarray, beta: np.ndarray) -> np.ndarray:
    u = h @ beta
    logp = np.zeros((len(h), 24))
    for k, perm in enumerate(ORDERS):
        idx = np.array(perm) - 1
        for j in range(3):
            logp[:, k] += u[:, idx[j]] - logsumexp(u[:, idx[j:]], axis=1)
    p = np.exp(logp)
    if not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ArithmeticError("PL probabilities fail normalization")
    return p


def pl_objective(beta: np.ndarray, h: np.ndarray, order: np.ndarray,
                 penalty: float) -> tuple[float, np.ndarray]:
    n = len(h)
    ordered = np.take_along_axis(h, (order - 1)[:, :, None], axis=1)
    u = ordered @ beta
    loss = 0.0
    grad = np.zeros(3)
    for j in range(3):
        tail = u[:, j:]
        loss += np.mean(logsumexp(tail, axis=1) - u[:, j])
        weight = softmax(tail, axis=1)
        grad += np.mean(np.einsum("np,npd->nd", weight, ordered[:, j:, :]) - ordered[:, j, :], axis=0)
    return loss + penalty * np.dot(beta, beta) / 2, grad + penalty * beta


def pair_objective(beta: np.ndarray, h: np.ndarray, order: np.ndarray,
                   penalty: float, kind: str) -> tuple[float, np.ndarray]:
    pos = np.argsort(order, axis=1)
    diff = np.stack([h[:, i, :] - h[:, j, :] for i, j in PAIRS], axis=1)
    signs = np.stack([np.where(pos[:, i] < pos[:, j], 1.0, -1.0) for i, j in PAIRS], axis=1)
    signed = signs * (diff @ beta)
    if kind == "PAIR-PL":
        loss = np.logaddexp(0, -signed)
        d = -expit(-signed)
    else:
        z = signed / math.sqrt(2)
        logcdf = log_ndtr(z)
        loss = -logcdf
        d = -np.exp(-z * z / 2 - math.log(2 * math.pi) / 2 - logcdf) / math.sqrt(2)
    gradient = np.mean((d * signs)[:, :, None] * diff, axis=(0, 1))
    return float(np.mean(loss) + penalty * np.dot(beta, beta) / 2), gradient + penalty * beta


def softmax_probabilities(phi: np.ndarray, w: np.ndarray) -> np.ndarray:
    logits = np.concatenate((phi @ w.reshape(23, 15).T, np.zeros((len(phi), 1))), axis=1)
    return softmax(logits, axis=1)


def softmax_objective(w_flat: np.ndarray, phi: np.ndarray, order_id: np.ndarray,
                      penalty: float, kind: str) -> tuple[float, np.ndarray]:
    n = len(phi)
    p = softmax_probabilities(phi, w_flat)
    if kind == "NATIVE-SOFTMAX":
        mass = p[np.arange(n), order_id]
        residual = p.copy()
        residual[np.arange(n), order_id] -= 1
        loss = -np.mean(np.log(np.clip(mass, 1e-300, None)))
    else:
        residual = np.zeros_like(p)
        loss = 0.0
        # Complete native order supplies all four restricted triples.
        for triple_index in range(4):
            target_action = TRIPLE_ACTION_BY_ORDER[triple_index, order_id]
            masks = COMPAT[target_action]
            mass = np.sum(p * masks, axis=1)
            if np.any(mass <= 0):
                raise ArithmeticError("zero restricted-order probability")
            loss -= np.mean(np.log(mass)) / 4
            residual += (p - p * masks / mass[:, None]) / 4
    gradient = (residual[:, :23].T @ phi) / n
    w = w_flat.reshape(23, 15)
    return float(loss + penalty * np.sum(w * w) / 2), (gradient + penalty * w).ravel()


def rank_normal_fit(phi: np.ndarray, order: np.ndarray, penalty: float,
                    shrinkage: float) -> tuple[np.ndarray, np.ndarray]:
    position = np.argsort(order - 1, axis=1)
    rank = 4 - position  # ascending ranks 1..4
    z = ndtri((rank - 0.5) / 4)
    d = np.eye(15)
    d[0, 0] = 0
    coef = np.linalg.solve(phi.T @ phi / len(phi) + penalty * d, phi.T @ z / len(phi))
    residual = z - phi @ coef
    s = residual.T @ residual / len(phi)
    cov = (1 - shrinkage) * s + shrinkage * np.diag(np.diag(s))
    cov += 1e-6 * max(np.trace(s) / 4, 1) * np.eye(4)
    if np.linalg.eigvalsh(cov).min() < -1e-12:
        raise ArithmeticError("Gaussian covariance is not PSD")
    return coef, cov


def kernel_probabilities(x_fit: np.ndarray, order_id: np.ndarray,
                         bandwidth: float, mixing: float) -> np.ndarray:
    if math.isinf(bandwidth):
        weight = np.ones((81, len(x_fit)))
    else:
        dist2 = np.sum((GRID[:, None, :] - x_fit[None, :, :]) ** 2, axis=2)
        weight = np.exp(-dist2 / (2 * bandwidth * bandwidth))
    weight /= np.sum(weight, axis=1, keepdims=True)
    p = np.zeros((81, 24))
    for k in range(24):
        p[:, k] = weight @ (order_id == k).astype(float)
    p = (1 - mixing) * p + mixing / 24
    return p


def gaussian_joint_positive(mean: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """P(D1>0,D2>0) by a 1D conditional-normal integral, with its error."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if np.linalg.eigvalsh(cov).min() < -1e-9:
        raise ArithmeticError("contrast covariance not PSD")
    vx, vy = float(cov[0, 0]), float(cov[1, 1])
    if vx <= 1e-14 and vy <= 1e-14:
        return float(mean[0] > 0 and mean[1] > 0), 0.0
    if vx <= 1e-14:
        return (float(ndtr(mean[1] / math.sqrt(vy))) if mean[0] > 0 else 0.0), 0.0
    if vy <= 1e-14:
        return (float(ndtr(mean[0] / math.sqrt(vx))) if mean[1] > 0 else 0.0), 0.0
    sx = math.sqrt(vx)
    conditional_var = max(vy - cov[0, 1] ** 2 / vx, 0.0)
    low = -mean[0] / sx
    slope = cov[0, 1] / sx
    if conditional_var <= 1e-14:
        if abs(slope) <= 1e-14:
            return (float(ndtr(-low)) if mean[1] > 0 else 0.0), 0.0
        threshold = -mean[1] / slope
        if slope > 0:
            return float(ndtr(-max(low, threshold))), 0.0
        return float(max(ndtr(threshold) - ndtr(low), 0.0)), 0.0
    scond = math.sqrt(conditional_var)
    def integrand(z: float) -> float:
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * float(ndtr((mean[1] + slope * z) / scond))
    # Infinite-bound quadrature can return zero if the lower endpoint lies far
    # below the central normal mass. Both omitted tails beyond +/-10 have
    # total mass at most 2*Phi(-10), regardless of the conditional probability.
    tail_bound = 2 * float(ndtr(-10.0))
    if low >= 10:
        return 0.0, float(ndtr(-low))
    left = max(low, -10.0)
    transition = -mean[1] / slope if abs(slope) > 1e-14 else math.inf
    split = sorted({point for point in (0.0, transition) if left < point < 10.0})
    answer, quad_error = quad(integrand, left, 10.0, points=split,
                              epsabs=1e-9, epsrel=1e-9, limit=200)
    error = quad_error + tail_bound
    if error > 1e-8 or not -1e-10 <= answer <= 1 + 1e-10:
        raise ArithmeticError(f"Gaussian joint quadrature: value={answer}, error={error}")
    return float(np.clip(answer, 0, 1)), float(error)


def gaussian_action_tables(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return context by action joint probabilities and exact marginal sums."""
    mean = np.asarray(mean, dtype=float)
    pgood = np.empty((len(mean), 24))
    pair_sum = np.empty_like(pgood)
    max_error = 0.0
    for a_id, (i, j, k) in enumerate(ACTIONS):
        d = np.array([[int(r == i) - int(r == j) for r in REGIONS],
                      [int(r == j) - int(r == k) for r in REGIONS]], dtype=float)
        dcov = d @ cov @ d.T
        sd = np.sqrt(np.maximum(np.diag(dcov), 0))
        dm = mean @ d.T
        p1 = np.where(sd[0] > 0, ndtr(dm[:, 0] / sd[0]), (dm[:, 0] > 0).astype(float))
        p2 = np.where(sd[1] > 0, ndtr(dm[:, 1] / sd[1]), (dm[:, 1] > 0).astype(float))
        pair_sum[:, a_id] = p1 + p2
        for row in range(len(mean)):
            pgood[row, a_id], error = gaussian_joint_positive(dm[row], dcov)
            max_error = max(max_error, error)
    return pgood, pair_sum, max_error


def law_tables(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.any(p < -1e-12) or not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ArithmeticError("invalid native order law")
    return p @ COMPAT.T, p @ PAIR_SUM.T


def tune_loss(pgood: np.ndarray, tune: dict) -> float:
    target = []
    for triple in TRIPLES[:2]:
        target.append(np.array([ACTION_INDEX[tuple(v for v in row if v in triple)]
                                for row in tune["order"]], dtype=np.int8))
    value = np.stack([pgood[tune["context"], target[j]] for j in range(2)], axis=1)
    return float(-np.mean(np.log(np.maximum(value, 1e-12))))


def tie_key(arm: str, setting: tuple) -> tuple:
    if arm == "KERNEL-NATIVE":
        return (-setting[0], -setting[1])
    return tuple(-v for v in setting)


def fit_arm(arm: str, fit: dict, tune: dict, diagnostic_sink: list | None = None) -> dict:
    h_fit = h_features(fit["x"])
    h_grid = h_features(GRID)
    phi_fit = phi_features(fit["x"])
    phi_grid = phi_features(GRID)
    settings = []
    best = None
    for setting in SETTINGS[arm]:
        diagnostic = {"setting": [None if math.isinf(v) else v for v in setting]}
        if diagnostic_sink is not None:
            diagnostic_sink.append(diagnostic)
        if arm in ("ORDER-PL", "PAIR-PL", "GAUSS-PROBIT"):
            if arm == "ORDER-PL":
                objective = lambda b: pl_objective(b, h_fit, fit["order"], setting[0])
            else:
                objective = lambda b: pair_objective(b, h_fit, fit["order"], setting[0], arm)
            result = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B",
                              bounds=[(-12, 12)] * 3,
                              options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
            diagnostic.update({"success": bool(result.success), "status": int(result.status),
                               "message": str(result.message), "nit": int(result.nit),
                               "nfev": int(result.nfev), "objective": float(result.fun)})
            if not result.success or not np.isfinite(result.x).all():
                raise ArithmeticError(f"{arm} {setting} optimizer failure: {diagnostic}")
            param = result.x
            if arm == "GAUSS-PROBIT":
                mu = h_grid @ param
                pgood, secondary, error = gaussian_action_tables(mu, np.eye(4))
                diagnostic["quad_max_error"] = error
            else:
                pgood, secondary = law_tables(pl_probabilities(h_grid, param))
        elif arm == "GAUSS-SHRINK":
            coef, cov = rank_normal_fit(phi_fit, fit["order"], *setting)
            param = {"coefficient": coef, "covariance": cov}
            pgood, secondary, error = gaussian_action_tables(phi_grid @ coef, cov)
            diagnostic.update({"success": True, "status": 0, "quad_max_error": error,
                               "min_eigenvalue": float(np.linalg.eigvalsh(cov).min())})
        elif arm in ("NATIVE-SOFTMAX", "QUERY-SOFTMAX"):
            objective = lambda w: softmax_objective(w, phi_fit, fit["order_id"], setting[0], arm)
            result = minimize(objective, np.zeros(23 * 15), jac=True, method="L-BFGS-B",
                              options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
            diagnostic.update({"success": bool(result.success), "status": int(result.status),
                               "message": str(result.message), "nit": int(result.nit),
                               "nfev": int(result.nfev), "objective": float(result.fun)})
            if not result.success or not np.isfinite(result.x).all():
                raise ArithmeticError(f"{arm} {setting} optimizer failure: {diagnostic}")
            param = result.x.reshape(23, 15)
            pgood, secondary = law_tables(softmax_probabilities(phi_grid, param))
        else:
            param = {"bandwidth": setting[0], "mixing": setting[1]}
            pgood, secondary = law_tables(kernel_probabilities(fit["x"], fit["order_id"], *setting))
            diagnostic.update({"success": True, "status": 0})
        diagnostic["tune_loss"] = tune_loss(pgood, tune)
        settings.append(diagnostic)
        current = (diagnostic["tune_loss"], tie_key(arm, setting))
        if best is None or current[0] < best[0][0] - 1e-12 or (
            abs(current[0] - best[0][0]) <= 1e-12 and current[1] < best[0][1]
        ):
            best = (current, setting, param, pgood, secondary)
    _, selected, param, pgood, secondary = best
    return {"arm": arm, "setting": selected, "parameter": param,
            "diagnostics": settings, "pgood": pgood, "secondary": secondary}


def oracle_model(process: str) -> dict:
    if process == "SUPPORTIVE":
        pgood, secondary = law_tables(pl_probabilities(h_features(GRID), BETA_STAR))
    elif process == "NULL":
        pgood, secondary = law_tables(np.full((81, 24), 1 / 24))
    else:
        u = h_features(GRID) @ BETA_STAR
        pgood, secondary, _ = gaussian_action_tables(u, np.eye(4) + 9 * np.outer(G, G))
    return {"arm": "ORACLE", "setting": (), "parameter": None,
            "diagnostics": [], "pgood": pgood, "secondary": secondary}


def select_actions(pgood: np.ndarray, secondary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.empty(len(pgood), dtype=np.int8)
    score = np.empty(len(pgood))
    for row in range(len(pgood)):
        best = int(EVAL_ACTIONS[0])
        for action in EVAL_ACTIONS[1:]:
            if pgood[row, action] > pgood[row, best] or (
                pgood[row, action] == pgood[row, best]
                and secondary[row, action] > secondary[row, best]
            ):
                best = int(action)
        chosen[row] = best
        score[row] = pgood[row, best]
    return chosen, score


def native_truth(y: np.ndarray, action_ids: np.ndarray) -> np.ndarray:
    actions = np.asarray(ACTIONS, dtype=np.int8)[action_ids] - 1
    i, j, k = actions[:, 0], actions[:, 1], actions[:, 2]
    rows = np.arange(len(y))
    return np.stack((y[rows, i] > y[rows, j], y[rows, j] > y[rows, k]), axis=1)


def calibration_threshold(scores: np.ndarray, bad: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, float]:
    values = np.where(bad, scores, -math.inf)
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    threshold = math.inf if rank > len(values) else float(np.sort(values)[rank - 1])
    return values, threshold


def apply_policy(model: dict, calibration: dict, evaluation: dict) -> tuple[dict, dict]:
    action, score = select_actions(model["pgood"], model["secondary"])
    c_action = action[calibration["context"]]
    c_score = score[calibration["context"]]
    c_truth = native_truth(calibration["y"], c_action)
    t, q = calibration_threshold(c_score, ~np.all(c_truth, axis=1))
    e_action = action[evaluation["context"]]
    e_score = score[evaluation["context"]]
    emitted = e_score > q
    truth = native_truth(evaluation["y"], e_action)
    selected = np.where(emitted, e_action, -1).astype(np.int8)
    utility = emitted.astype(np.int8) * truth.sum(axis=1).astype(np.int8)
    wrong = emitted.astype(np.int8) * (2 - truth.sum(axis=1)).astype(np.int8)
    bad = emitted & ~np.all(truth, axis=1)
    support = np.zeros(len(emitted), dtype=np.uint8)
    for action_id in EVAL_ACTIONS:
        mask = selected == action_id
        support[mask] = sum(1 << (v - 1) for v in ACTIONS[int(action_id)])
    cost = emitted.astype(np.int8) * 3
    if np.any((selected >= 0) & (np.bitwise_count(support) != 3)):
        raise AssertionError("selected gradient footprint != 3")
    return ({"action": c_action, "score": c_score, "truth": c_truth,
             "bad": ~np.all(c_truth, axis=1), "T": t, "q": q},
            {"action": selected, "prethreshold_action": e_action, "score": e_score,
             "truth": truth, "emitted": emitted, "utility": utility,
             "wrong": wrong, "bad": bad, "support_mask": support, "cost": cost,
             "q": q, "context_action": action, "context_score": score})


def binomial_intervals(k: int, n: int) -> dict:
    low95 = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    high95 = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    low99 = 0.0 if k == 0 else float(beta_dist.ppf(0.01, k, n - k + 1))
    return {"two_sided_95": [low95, high95], "one_sided_99_lower": low99}


def paired_bootstrap(candidate: np.ndarray, control: np.ndarray, seed: int,
                     control_index: int) -> dict:
    difference = candidate.astype(int) - control.astype(int)
    if np.any(~np.isin(difference, (-2, -1, 0, 1, 2))):
        raise AssertionError("utility difference outside prespecified support")
    counts = np.bincount(difference + 2, minlength=5)
    rng = np.random.default_rng(seed + 700000 + control_index)
    draws = rng.multinomial(len(difference), counts / len(difference), size=10000)
    means = draws @ np.arange(-2, 3) / len(difference)
    return {"counts_minus2_to_plus2": counts.tolist(), "mean": float(np.mean(difference)),
            "lower_bonferroni": float(np.quantile(means, 0.05 / 6, method="linear")),
            "analysis_seed": seed + 700000 + control_index, "draws": 10000}
