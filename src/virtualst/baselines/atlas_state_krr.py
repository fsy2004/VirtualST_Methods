"""Donor-weighted RBF state KRR in a Nyström basis; source rows only at fit."""
import torch


def fit_state_krr(x, target_mass, weight, centers, gamma, penalty, chunk=256, rna_yield=None):
    """x and centers use the same source-fitted H&E transform; gamma is inverse squared bandwidth."""
    if min(gamma, penalty) <= 0 or x.ndim != 2 or target_mass.ndim != 2:
        raise ValueError("Invalid kernel or input shapes")
    if x.shape[0] != len(weight) or len(weight) != len(target_mass):
        raise ValueError("Source rows misaligned")
    w = weight.to(torch.float64)
    if not (torch.isfinite(w).all() and (w > 0).all()):
        raise ValueError("Supply positive finite source weights")
    w = w / w.sum()
    if not torch.isfinite(target_mass).all() or (target_mass < 0).any() or (target_mass.sum(1) <= 0).any():
        raise ValueError("Empty or invalid source mass")
    p = target_mass.double() / target_mass.double().sum(1, keepdim=True)
    t = (p + 1e-4).log()
    t -= t.mean(1, keepdim=True)
    if rna_yield is not None:
        if rna_yield.shape != (len(x),) or not (torch.isfinite(rna_yield) & (rna_yield>0)).all():
            raise ValueError("Require positive, source-calibrated RNA yields at labeled nuclei")
        t = torch.cat((t,rna_yield.double().log()[:,None]),1)
    c = centers.contiguous()
    def kernel(v):
        return torch.exp(-gamma * torch.cdist(v, c).square()).double()
    # Factor the PSD landmark gram; duplicate or close centers may have a nullspace.
    vals, vecs = torch.linalg.eigh(kernel(c))
    keep = vals > vals[-1] * (1e-6 if c.dtype == torch.float32 else 1e-12)
    basis = vecs[:, keep] / vals[keep].sqrt()
    eye = torch.eye(int(keep.sum()), device=c.device, dtype=torch.float64)
    gram, rhs = penalty * eye, t.new_zeros(len(eye), t.shape[1])
    zbar, tbar = t.new_zeros(len(eye)), w @ t
    for start in range(0, len(x), chunk):
        sl = slice(start, start + chunk)
        z = kernel(x[sl]) @ basis
        wz = w[sl, None] * z
        gram += wz.T @ z
        rhs += wz.T @ t[sl]
        zbar += wz.sum(0)
    coef = torch.cholesky_solve(rhs - zbar[:, None] * tbar,
                                torch.linalg.cholesky(gram - torch.outer(zbar, zbar)))
    return c, gamma, basis @ coef, tbar - zbar @ coef


@torch.no_grad()
def _raw(fit, x):
    centers, gamma, coef, intercept = fit
    k = torch.exp(-gamma * torch.cdist(x, centers).square()).double()
    return k @ coef + intercept


def state_krr_image(fit, x):
    return _raw(fit,x).softmax(1)


def fine_krr_footprint(fit, tokens, area):
    """Fine-state/yield KRR fit; image-only padded tokens [spots,tokens,features] and aperture weights."""
    if tokens.ndim != 3 or area.shape != tokens.shape[:2] or (area<0).any() or (area.sum(1)<=0).any():
        raise ValueError("Invalid H&E-only aperture")
    v = _raw(fit,tokens.flatten(0,1)).reshape(*area.shape,-1)
    state = v[:,:,:-1].softmax(-1)
    logw = torch.where(area>0,area.log(),-torch.inf) + v[:,:,-1]
    return (state * logw.softmax(1)[:,:,None]).sum(1)


def source_deconvolution(counts, bank_observed, steps=120):
    """EM mixture fit on a measured source panel; accounts for unequal capture mass per state."""
    y, b = counts.double(), bank_observed.double()
    mass = b.sum(1)
    if (y < 0).any() or (y.sum(1) <= 0).any() or (mass <= 0).any():
        raise ValueError("Filter invalid training rows or diagnose unsupported source state")
    if not (torch.isfinite(b).all() and (b >= 0).all()):
        raise ValueError("Nonnegative donor-balanced atlas required")
    if ((b.sum(0) == 0) & (y.sum(0) > 0)).any():
        raise ValueError("Unrepresented measured gene has nonzero observations")
    signatures = b / mass[:, None]
    f = y / y.sum(1, keepdim=True)
    q = torch.ones_like(y[:, :1] * mass) / len(mass)
    for _ in range(steps):
        q *= (f / (q @ signatures).clamp_min(1e-30)) @ signatures.T
        q /= q.sum(1, keepdim=True).clamp_min(1e-30)
    pi = q / mass
    return pi / pi.sum(1, keepdim=True)
