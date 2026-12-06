"""Independent source-only tangent-kernel challenge with shared fitted state weights."""
import torch
from virtualst.baselines.atlas_fisher_kernel import fit_fisher_kernel
from virtualst.data.atlas_precision import fisher_weights


@torch.no_grad()
def transferred_maps(model, slides, chart, workflow, query_image):
    _, _, q, rho, alpha = workflow
    rng = torch.Generator().manual_seed(42)
    centers = torch.cat([s.x[torch.randperm(len(s.x), generator=rng)[:4]] for s in slides])
    sigma = torch.pdist(centers.double()).square().median().clamp_min(1e-12)
    gram = torch.exp(-torch.cdist(centers.double(), centers.double()).square() / sigma)
    eig, vec = torch.linalg.eigh(gram)
    keep = eig > eig.max()*1e-8
    whiten = vec[:, keep] / eig[keep].sqrt()

    def image_basis(x):
        basis = torch.exp(-torch.cdist(x.double(), centers.double()).square()/sigma) @ whiten
        return torch.cat([basis.new_ones(len(x),1), basis], 1)

    def base_and_tangent(x, bank, phi):
        pi, _, _ = model.mixture(x, None)
        moments = pi @ chart.denom
        base = (pi @ bank) / moments[:, :1]
        average = moments[:, 1:] / moments[:, :1]
        return base, 0.25*base[:, :, None]*(phi.T[None] - average[:,None])

    blocks = []
    for slide in slides:
        base, jac = base_and_tangent(slide.x, chart.bank, chart.phi)
        w = fisher_weights(slide.d[:,0],q,alpha,rho)
        blocks.append((image_basis(slide.x), (jac/q[None,:,None]).double(),
                       ((slide.y-base)/q).double(), w.double()/(len(slides)*w.numel())))
    beta = fit_fisher_kernel(lambda: iter(blocks), blocks[0][0].shape[1], chart.phi.shape[0],
                             penalty=0.01, tol=1e-7)
    base, jac = base_and_tangent(query_image, chart.query_bank, chart.query_phi)
    return (base + ((image_basis(query_image) @ beta)[:,None] * jac).sum(-1)).clamp_min(0)
