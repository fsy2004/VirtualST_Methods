"""Numerical checks on registered PBMC pseudobulks and observed STNet tables."""
import json
import os
from types import SimpleNamespace

from fixture_inputs import HERE, ROOT, ST, atlas, np, pd
import torch
from scipy.stats import nchypergeom_fisher
from virtualst.baselines.atlas_fisher_kernel import fit_fisher_kernel
from virtualst.data.atlas_programs import denominator, fit_programs, swap_renal_bank
from virtualst.models.atlas_projector import CandidateArm, odds_nll

torch.set_num_threads(2)
torch.manual_seed(42)
genes, pb, labels, _ = atlas()
used = np.argsort(-pb.sum(0), kind="stable")[:512]
X = torch.tensor(pb[:, used] / pb[:, used].sum(1, keepdims=True), dtype=torch.float)
bank = torch.stack([X[[i for i, (_, _, k) in enumerate(labels) if k == state]].mean(0)
                    for state in sorted({k for _, _, k in labels})])
anchor = torch.zeros(512, dtype=torch.bool)
anchor[:8] = True
chart = fit_programs(X, bank, torch.ones(len(X)), anchor, steps=20)
phi = chart.query(X, bank, anchor)
orth = (bank @ phi.T).abs().max()
assert orth < 2e-6
assert (chart.coefficients >= 0).all() and torch.allclose(chart.coefficients.sum(1), torch.ones(64))
measured = torch.arange(0, 512, 2)
other = bank.flip(0)[:, measured].clone()
other /= other.sum(1, keepdim=True)
donors = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
swap = swap_renal_bank(bank, other, measured, donors)
assert torch.equal(swap[:2], bank[:2]) and torch.equal(swap[:, 1::2], bank[:, 1::2])
assert torch.allclose(swap.sum(1), bank.sum(1))
with np.load(ROOT / ST["kaiko_embeddings_dir"] / "BC23209_C1.npz") as slide:
    h = torch.tensor(slide["embeddings"][:96, :32].copy(), dtype=torch.float)
model = CandidateArm(h.shape[-1], states=len(bank))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)
tokens = h.reshape(24, 4, 32).to(dev)
area = torch.ones(24, 4, device=dev)
area[:, 3] = 0
def seal(e):
    model.bind(e, phi, denominator(e, phi))
    return model.predict_slide(SimpleNamespace(z=tokens, area=area))
strict = seal(bank)
guided = seal(swap)
closure = max(float((x.sum(1)-1).abs().max()) for x in (strict, guided))
assert closure < 1e-5 and torch.count_nonzero(guided-strict)
assert torch.allclose(guided, model.predict_slide(SimpleNamespace(z=tokens.flip(1),area=area.flip(1))))
site = pd.read_csv(ROOT/ST["raw_dir"]/"BC23209_C1_stdata.tsv.gz",sep="\t",index_col=0,nrows=32)
counts = site.to_numpy(dtype=np.int64)
idx = np.argsort(-counts.sum(0), kind="stable")[:32]
cells = np.stack([counts[0:16,idx[:16]], counts[0:16,idx[16:]], counts[16:32,idx[:16]],
                  counts[16:32,idx[16:]]],-1)
# Diagonals select distinct native genes and locations for each table.
tab = torch.from_numpy(np.stack([cells[i,i] for i in range(16)])).to(dev)
d = torch.linspace(-1.5,1.5,len(tab),dtype=torch.float64,device=dev,requires_grad=True)
nll = odds_nll(d,tab)
ref_loss = 0.
ref_grad = []
for delta,(a,b,c,e) in zip(d.detach().cpu(), tab.cpu().numpy()):
    if a+b+c+e == 0:
        ref_grad.append(0.)
        continue
    law = nchypergeom_fisher(int(a+b+c+e),int(a+b),int(a+c),np.exp(float(delta)))
    ref_loss -= law.logpmf(a)
    ref_grad.append(law.mean()-a)
nll.backward()
odds_err = abs(float(nll.detach())-ref_loss/len(tab))
grad_err = np.max(np.abs(d.grad.cpu().numpy()-np.asarray(ref_grad)/len(tab)))
assert odds_err < 1e-9 and grad_err < 1e-9
# Small true-image/atlas tensor design, full dense weighted normal equations as oracle.
a = h[:24,:4].double()
v = (strict.detach().cpu()[:,:12,None] * phi[:5,:12].T).double()
y = torch.tensor(counts[:24,idx[:12]],dtype=torch.float64)
w = (0.5 + y) / (1 + y)
coef = fit_fisher_kernel(lambda: [(a,v,y,w)],4,5, tol=1e-10)
design = (a[:,None,:,None]*v[:,:,None,:]).reshape(-1,20)
flat_w = w.reshape(-1,1)
oracle = torch.linalg.solve(design.T@(flat_w*design)+.01*torch.eye(20,dtype=a.dtype),
                            design.T@(flat_w*y.reshape(-1,1))).reshape(4,5)
parity = float((coef-oracle).abs().max())
assert parity < 1e-6
report = dict(device=dev, source_orthogonality_max=float(orth), relative_mass_closure_max=closure,
              rank=int((chart.singular_values>chart.singular_values[0]*1e-6).sum()),
              real_odds_nll_abs_error=odds_err, odds_gradient_abs_max=float(grad_err),
              fisher_kernel_coef_abs_error=parity, bank_swap="PBMC row permutation, algebra only")
(HERE/"algebra_receipt.json").write_text(json.dumps(report,indent=2))
print(report)
