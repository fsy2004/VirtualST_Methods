"""Seen-gene, donor-cross-fitted NB working precision for the atlas projector."""
import numpy as np


def fit_precision(records, genes):
    """Yield source sections with counts, native seen depth, OOF q and fractional pilot u.

    Each record supplies its own targets for assessment only. Its q and u must be
    fitted without that donor. 'cols' maps measured local columns into 'genes'.
    'weight' gives the equal-donor/equal-section probability of this record.
    """
    totals = np.zeros((7, len(genes)), dtype=np.float64)
    donor_support = {}
    for s in records:
        idx = np.asarray(s.cols)
        y = np.asarray(s.counts, dtype=np.float64)
        L = np.asarray(s.depth, dtype=np.float64)
        q, u = np.asarray(s.oof_q), np.asarray(s.oof_u)
        if (y.shape != u.shape or q.shape != (len(idx),) or len(set(idx)) != len(idx) or
                len(y) != len(L) or not np.isfinite(u).all() or np.any(y < 0) or s.weight <= 0):
            raise ValueError("invalid fit-only pilot record")
        rows = L > 0
        if not rows.any():
            continue
        y, L, u = y[rows], L[rows, None], u[rows]
        supported = q > 0
        q, idx = q[supported], idx[supported]
        y, u = y[:, supported], u[:, supported]
        m = L * q
        mu = m * np.maximum(0.001, 1 + u)
        x = y / m - 1
        xc, uc = x - x.mean(0), u - u.mean(0)
        center = 1 - 1 / len(y)
        stats = ((y/L).mean(0), (2*uc*xc - uc*uc).mean(0),
                 ((y-mu)**2-mu).mean(0), (mu*mu).mean(0),
                 center*(y/m**2).mean(0), center*(y*(y-1)/m**2).mean(0))
        totals[:6, idx] += s.weight * np.stack(stats)
        totals[6, idx] += s.weight
        donor_support.setdefault(s.donor, set()).update(idx.tolist())
    valid = totals[6] > 0
    if not valid.any():
        raise ValueError("no supported fitting genes")
    q, d, a, b, n0, n1 = totals[:6] / np.where(valid, totals[6], 1)
    donors = np.zeros(len(genes))
    for ids in donor_support.values():
        donors[list(ids)] += 1
    bins = np.searchsorted(np.quantile(q[valid], np.arange(1, 10)/10), q)
    def shrink(v):
        out = np.zeros_like(v)
        for k in np.unique(bins[valid]):
            mask = valid & (bins == k)
            out[mask] = (donors[mask]*v[mask] + 4*np.median(v[mask]))/(donors[mask]+4)
        return out
    alpha = np.clip(shrink(np.maximum(a, 0) / np.maximum(b, 1e-30)), 0, 10)
    noise = n0 + alpha / (1 + alpha) * n1
    signal = np.maximum(d, 0)
    rho = np.maximum(shrink(signal / np.maximum(signal + noise, 1e-30)), 0.001)
    return q, alpha, np.where(valid, rho, 0)


def fisher_weights(seen_depth, q, alpha, rho):
    """Torch tensors for a measured, positive-q column block of one source."""
    exposure = seen_depth[:, None] * q
    return rho * exposure / (1 + alpha * exposure)
