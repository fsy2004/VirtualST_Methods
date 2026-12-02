"""Native-scale tissue metrics and paired patient uncertainty for Round 1."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


METRICS = ('top50_hvg_pcc', 'top250_hvg_pcc', 'spot_pcc', 'residual_spot_pcc',
           'total_mse', 'bias_mse', 'within_mse', 'mae', 'graph_ssim',
           'signed_edge_r', 'moran_abs_err')
LOWER = {'total_mse', 'bias_mse', 'within_mse', 'mae', 'moran_abs_err'}


@dataclass(frozen=True)
class TissueGraph:
    edges: np.ndarray
    boundary: np.ndarray
    windows: csr_matrix


def physical_edges(neighbors, morphology):
    n, k = neighbors.shape
    edges = np.sort(np.column_stack((np.repeat(np.arange(n), k), neighbors.ravel())), axis=1)
    edges = np.unique(edges, axis=0)
    i, j = edges.T
    jump = np.square(morphology[i] - morphology[j]).sum(1)
    order = np.argsort(-jump, kind='stable')[:int(np.ceil(len(edges) / 4))]
    vertices = np.arange(n)
    row, col = np.r_[i, j, vertices], np.r_[j, i, vertices]
    adjacency = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    windows = adjacency @ adjacency
    windows.data[:] = 1
    windows = windows.multiply(1 / np.asarray(windows.sum(1))).tocsr()
    return TissueGraph(edges, edges[order], windows)


def corr(x, y, axis=0, *, centered=True):
    if centered:
        x, y = x - x.mean(axis, keepdims=True), y - y.mean(axis, keepdims=True)
    else:
        x, y = np.asarray(x), np.asarray(y)
    numer = (x * y).sum(axis)
    energy = (x * x).sum(axis) * (y * y).sum(axis)
    return np.clip(np.divide(numer, np.sqrt(energy), out=np.zeros_like(numer),
                             where=energy > 0), -1, 1)


def _mean(values, valid):
    return float(values[valid].mean()) if np.any(valid) else None


def graph_ssim(pred, truth, windows, dynamic_range):
    mx, my = windows @ pred, windows @ truth
    vx = np.maximum(windows @ (pred * pred) - mx * mx, 0)
    vy = np.maximum(windows @ (truth * truth) - my * my, 0)
    covariance = windows @ (pred * truth) - mx * my
    c1, c2 = (.01 * dynamic_range) ** 2, (.03 * dynamic_range) ** 2
    return (((2 * mx * my + c1) / (mx * mx + my * my + c1))
            * ((2 * covariance + c2) / (vx + vy + c2))).mean(0)


def moran_i(values, edges):
    v = values - values.mean(0)
    denom = np.square(v).sum(0)
    i, j = edges.T
    numer = (v[i] * v[j]).sum(0) * (len(v) / max(len(edges), 1))
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)


def slide_metrics(pred, truth, graph, train_mean, dynamic_range, top50):
    """Aggregate gene metrics within a slide, and spot PCC over assayed genes."""
    pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    valid = np.ptp(truth, axis=0) > 0
    gene_pcc = corr(pred, truth)
    residual_truth = truth - train_mean
    error = pred - truth
    offset = error.mean(0)
    gene_mse = np.square(error).mean(0)
    i, j = graph.boundary.T
    dx, dy = pred[i] - pred[j], truth[i] - truth[j]
    # Each edge is included in both directions, so its directed mean is zero.
    edge_valid = np.any(dy != 0, axis=0)
    scores = dict(top50_hvg_pcc=_mean(gene_pcc, valid & top50),
                  top250_hvg_pcc=_mean(gene_pcc, valid),
                  spot_pcc=_mean(corr(pred, truth, 1), np.ptp(truth, axis=1) > 0),
                  residual_spot_pcc=_mean(corr(pred - train_mean, residual_truth, 1),
                                          np.ptp(residual_truth, axis=1) > 0),
                  total_mse=float(gene_mse.mean()),
                  bias_mse=float(np.square(offset).mean()),
                  within_mse=float(np.square(error - offset).mean()),
                  mae=float(np.abs(error).mean()),
                  graph_ssim=float(graph_ssim(pred, truth, graph.windows, dynamic_range).mean()),
                  signed_edge_r=_mean(corr(dx, dy, centered=False), edge_valid),
                  moran_abs_err=_mean(np.abs(moran_i(pred, graph.edges) - moran_i(truth, graph.edges)), valid))
    diagnostics = dict(pcc=[round(float(v), 6) if ok else None for v, ok in zip(gene_pcc, valid)],
                       mse=gene_mse.round(6).tolist())
    return scores, diagnostics


def average_records(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['patient']].append(row)
    return {patient: {
        arm: _average_scores([row['scores'][arm] for row in slides])
        for arm in slides[0]['scores']
    } for patient, slides in sorted(grouped.items())}


def _average_scores(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def macro_scores(patients):
    arms = next(iter(patients.values()))
    return {arm: _average_scores([s[arm] for s in patients.values()]) for arm in arms}


def paired_bootstrap(patients, arm, baseline, seed, n_resamples=10_000):
    answer = {}
    for idx, key in enumerate(METRICS):
        pairs = [(r[arm][key], r[baseline][key]) for r in patients.values()]
        delta = np.array([a - b for a, b in pairs if a is not None and b is not None])
        if not len(delta):
            continue
        rng = np.random.default_rng(seed + idx)
        boot = delta[rng.integers(len(delta), size=(n_resamples, len(delta)))].mean(1)
        signed = -delta if key in LOWER else delta
        answer[key] = dict(delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                           wins=int((signed > 1e-8).sum()), ties=int((np.abs(delta) <= 1e-8).sum()),
                           n=len(delta))
    return answer
