"""Slide-relative endpoints and patient-paired summaries for V3 Step 1."""
from collections import defaultdict

import numpy as np


def fixed_edges(neighbors, blocks):
    """Use the top morphology-jump quartile of undirected physical 6-NN edges."""
    near = neighbors[:, :6]
    i, j = np.unique(np.sort(np.column_stack((np.repeat(np.arange(len(near)), near.shape[1]),
                                               near.ravel())), axis=1), axis=0).T
    jump = sum(np.square(x[i] - x[j]).mean(1) for x in blocks)
    rank = np.argsort(-jump, kind='stable')[:int(np.ceil(len(jump) / 4))]
    return i[rank], j[rank]


def normalized_columns(x):
    z = x - x.mean(0)
    norm = np.linalg.norm(z, axis=0)
    return z / np.maximum(norm, 1e-8), np.ptp(x, axis=0) > 0


def gene_metrics(pred, truth):
    p, p_var = normalized_columns(pred)
    t, t_var = normalized_columns(truth)
    corr = (p * t).sum(0) * p_var
    mse = np.square(pred - truth).mean(0)
    return np.where(t_var, corr, np.nan), mse


def finite_mean(values, axis=None):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    n = valid.sum(axis=axis)
    return np.where(n > 0, np.where(valid, values, 0).sum(axis=axis) / np.maximum(n, 1), np.nan)


def scalar_corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float(np.sum(x * y) / max(1e-12, np.linalg.norm(x) * np.linalg.norm(y)))


def slide_metrics(full_prediction, truth, available, unseen_truth, unseen_available,
                  krr, graph, paired, depth_quartile):
    pred = full_prediction[paired][:, available]
    corr, mse = gene_metrics(pred, truth)
    i, j = graph
    pair_index = np.cumsum(paired) - 1
    present = paired[i] & paired[j]
    i, j = pair_index[i[present]], pair_index[j[present]]
    p_edge, t_edge = pred[i] - pred[j], truth[i] - truth[j]
    e2_edge = scalar_corr(p_edge, t_edge) if len(i) else np.nan
    e2_beta = float(np.sum(p_edge * t_edge) / max(1e-12, np.sum(p_edge**2))) if len(i) else np.nan
    zn_pred, _ = normalized_columns(full_prediction)
    unseen_pred = (zn_pred @ krr)[paired][:, unseen_available]
    unseen_pcc = finite_mean(gene_metrics(unseen_pred, unseen_truth)[0]) if unseen_available.any() else np.nan
    p, _ = normalized_columns(p_edge)
    t, valid = normalized_columns(t_edge)
    p, t = p[:, valid], t[:, valid]
    upper = np.triu_indices(p.shape[1], k=1)
    mantel = scalar_corr((p.T @ p)[upper], (t.T @ t)[upper]) if len(upper[0]) else np.nan
    score = dict(e1_pcc=float(finite_mean(corr)), e1_mse=float(mse.mean()), e2_edge_r=e2_edge,
                 e2_beta_cal=e2_beta, e3_unseen_pcc=float(unseen_pcc), e4_mantel_r=mantel)
    rank_cut = np.array_split(np.arange(len(available))[::-1], 4)
    gene_quartiles = {}
    for q, ranks in enumerate(rank_cut, 1):
        in_q = np.isin(np.flatnonzero(available), ranks)
        gene_quartiles[f'Q{q}'] = [float(finite_mean(corr[in_q])), float(finite_mean(mse[in_q]))]
    depth_quartiles = {f'Q{q}': [score['e1_pcc'], score['e1_mse']] if q == depth_quartile
                       else [np.nan, np.nan] for q in range(1, 5)}
    per_gene = np.full((len(available), 2), np.nan)
    per_gene[available] = np.column_stack((corr, mse))
    return score, gene_quartiles, depth_quartiles, per_gene


def cohort_summary(ledger):
    """Equal slides within patient and, for external scoring, equal frozen fits within slide."""
    patients = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for record in ledger:
        for arm, (metrics, abundance, depth, _) in record['scores'].items():
            patients[record['patient']][arm][record['slide']].append((metrics, abundance, depth))
    result = {}
    for patient, arms in patients.items():
        result[patient] = {}
        for arm, slides in arms.items():
            rows = list(slides.values())
            keys = rows[0][0][0]
            score = {key: float(finite_mean([finite_mean([r[0][key] for r in one]) for one in rows]))
                     for key in keys}
            for index, label in enumerate(('abundance_quartiles', 'depth_quartiles'), 1):
                score[label] = {q: finite_mean([finite_mean([r[index][q][:2] for r in one], axis=0)
                                               for one in rows], axis=0).tolist()
                                for q in ('Q1', 'Q2', 'Q3', 'Q4')}
            result[patient][arm] = score
    return result


def macro_summary(patients):
    rows = list(patients.values())
    result = {}
    for arm in rows[0]:
        metrics = [r[arm] for r in rows]
        result[arm] = {}
        for key, value in metrics[0].items():
            if isinstance(value, dict):
                result[arm][key] = {}
                for q in value:
                    values = np.asarray([m[key][q] for m in metrics])
                    result[arm][key][q] = dict(mean=finite_mean(values, axis=0).tolist(),
                                               patients=np.isfinite(values).sum(0).tolist())
            else:
                result[arm][key] = float(finite_mean([m[key] for m in metrics]))
    return result


def paired_summary(patients, arm, control, seed):
    keys = [key for key, value in next(iter(patients.values()))[arm].items() if not isinstance(value, dict)]
    output = {}
    for key in keys:
        a, b = np.array([(p[arm][key], p[control][key]) for p in patients.values()]).T
        paired = np.isfinite(a) & np.isfinite(b)
        a, b = a[paired], b[paired]
        delta = a - b
        if key == 'e2_beta_cal':
            improvement = np.abs(b - 1) - np.abs(a - 1)
        else:
            improvement = -delta if key == 'e1_mse' else delta
        ci = [np.nan, np.nan]
        if len(delta):
            indices = np.random.default_rng(seed).integers(0, len(delta), size=(10_000, len(delta)))
            ci = np.quantile(delta[indices].mean(1), [.025, .975]).tolist()
        output[key] = dict(mean=float(finite_mean(delta)), ci95=ci, wins=int((improvement > 0).sum()),
                           pairs=len(delta))
    return output


def evaluate_gates(means, pairs, control):
    """Apply the locked plan's escalation thresholds to the Step 1 primary readout."""
    arm = 'V3_EBCalibrated'
    delta = pairs[control]
    mse_pct = 100 * (means[arm]['e1_mse'] / means[control]['e1_mse'] - 1)
    gates = dict(e1_minimum_gain=delta['e1_pcc']['mean'] >= .020,
                 e1_patient_wins=delta['e1_pcc']['wins'] >= 17,
                 e1_positive_ci_against_each_control=all(p['e1_pcc']['ci95'][0] > 0
                                                        for name, p in pairs.items() if name != 'V3_RawLogP'),
                 e2_no_degradation=delta['e2_edge_r']['mean'] >= 0,
                 mse_no_more_than_one_percent_worse=mse_pct <= 1)
    return dict(passed=all(gates.values()), strongest_e1_control=control,
                candidate=arm, tests=gates, relative_mse_percent=mse_pct,
                eb_mse_gain_ci_below_zero=pairs['V3_RawLogP']['e1_mse']['ci95'][1] < 0)
