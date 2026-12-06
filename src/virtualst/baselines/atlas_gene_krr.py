"""Transfer seen-only H&E predictions through an atlas gene RKHS, in spot batches."""
import torch
import torch.nn.functional as F


def gene_kernel(x, y, kind, gamma):
    if kind == "linear":
        return x @ y.T
    if kind == "rbf" and gamma > 0:
        return torch.exp(-gamma * torch.cdist(x, y).square())
    raise ValueError("Choose linear or positive-bandwidth RBF")


def fit_gene_krr(seen, landmarks, penalty, kind="rbf", bandwidth_multiplier=1.):
    """seen: G_seen x atlas components. Landmark IDs are source-seen indices."""
    if not 0 < penalty or not 0 < bandwidth_multiplier or len(landmarks) < 2:
        raise ValueError("Invalid ridge, bandwidth or landmark count")
    if not torch.isfinite(seen).all() or seen.ndim != 2:
        raise ValueError("Invalid source-seen atlas descriptors")
    mean, scale = seen.mean(0), seen.std(0,unbiased=False).clamp_min(1e-6)
    standardized = F.normalize((seen - mean)/scale, dim=1)
    centers = standardized[landmarks]
    d = torch.pdist(centers).square()
    positive = d[d>0]
    if kind == "rbf" and not len(positive):
        raise ValueError("No distinct source gene descriptors")
    gamma = float(bandwidth_multiplier/positive.median()) if kind == "rbf" else 1.
    K = gene_kernel(centers, centers, kind, gamma).double()
    vals, vecs = torch.linalg.eigh(K)
    keep = vals > vals[-1] * (1e-6 if seen.dtype == torch.float32 else 1e-12)
    if not keep.any():
        raise ValueError("No supported gene directions")
    basis = vecs[:,keep] / vals[keep].sqrt()
    z = gene_kernel(standardized, centers, kind, gamma).double() @ basis
    zmean = z.mean(0)
    z -= zmean
    gram = z.T @ z / len(z)
    gram.diagonal().add_(penalty)
    # Image-specific intercept is the mean over seen genes.
    lift = torch.cholesky_solve(z.T/len(z),torch.linalg.cholesky(gram)).T
    return mean,scale,centers,kind,gamma,basis,zmean,lift


@torch.no_grad()
def gene_krr_query(fit, image_pred_seen, atlas_query):
    mean,scale,centers,kind,gamma,basis,zmean,lift = fit
    q = F.normalize((atlas_query-mean)/scale,dim=1)
    zq = gene_kernel(q,centers,kind,gamma).double() @ basis
    return image_pred_seen.double() @ lift @ (zq-zmean).T + image_pred_seen.mean(1,keepdim=True)
