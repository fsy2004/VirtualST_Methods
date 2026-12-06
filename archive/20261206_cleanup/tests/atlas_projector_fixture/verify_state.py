"""Local breast-only comparator fixture, including full-Gram parity on real image rows."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fixture_inputs import HERE, ROOT
from virtualst.baselines.atlas_state_krr import fine_krr_footprint, fit_state_krr, source_deconvolution, state_krr_image


torch.set_num_threads(3)
root, out = ROOT, HERE
manifest = json.loads((root / "DATA_MANIFEST.json").read_text())["datasets"]
base = root / manifest["STNet"]["counts_dir"]
images = root / manifest["STNet"]["kaiko_embeddings_dir"]
fit_names = ["BC23209_C1", "BC23268_C1", "BC23269_C1"]
hold = "BC23270_D2"
torch.manual_seed(42)
arr = np.load(os.environ["ATLAS_FIXTURE_WU_REFERENCE"], allow_pickle=False)
assert arr["donors"].tolist() == ["CID3941","CID3946","CID4461","CID4465"]
groups = [["Cancer Epithelial"], ["Normal Epithelial"], ["B-cells", "T-cells", "Plasmablasts"],
          ["Myeloid"], ["CAFs", "PVL"], ["Endothelial"]]
native = np.nan_to_num(np.expm1(arr["profiles"])) / 1e4
banks, supports = [], []
for labels in groups:
    ix = np.isin(arr["types"], labels)
    ng = arr["ncells"][:, ix].sum(1)
    weights = arr["umis"][:, ix]
    y = (weights[:, :, None] * native[:, ix]).sum(1)
    ok = (y.sum(1) > 0) & (ng >= 10)
    banks.append((y[ok] / y[ok].sum(1, keepdims=True)).mean(0))
    supports.append(int(ok.sum()))
bank = np.array(banks)
meta = [json.loads((base / s / "counts.json").read_text()) for s in fit_names]
refs = root / manifest["molecular_reference"]["geo_gse96583_batch2"]
mapping = pd.read_csv(refs / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None,
                      keep_default_na=False)
mapping = mapping[~mapping[0].duplicated(False) & ~mapping[1].duplicated(False)]
sym = dict(mapping.itertuples(index=False, name=None))
ridx = {g:i for i,g in enumerate(arr["genes"])}
common = set.intersection(*(set(m["gene_ids"]) for m in meta))
entries = [(g, ridx[sym[g]]) for g in sorted(common) if g in sym and sym[g] in ridx]
entries.sort(key=lambda e: -bank[:, e[1]].mean())
# Source atlas abundance only. Full-genome closure retained in the decoder.
genes = [g for g,_ in entries[:256]]
atlas = torch.tensor(bank[:, [i for _,i in entries[:256]]], dtype=torch.double)
def read_fit(s, m):
    a = np.load(base / s / "counts.npy", mmap_mode="r")
    j = {g:i for i,g in enumerate(m["gene_ids"])}
    with np.load(images / (s + ".npz")) as image:
        assert list(image["spot_ids"]) == m["retained_spot_ids"]
        x = torch.from_numpy(image["embeddings"].copy()).double()
    y = torch.from_numpy(a[:, [j[g] for g in genes]].astype("float64"))
    depths = y.sum(1)
    valid = depths > 0
    return x[valid], y[valid], depths
train = [read_fit(s, m) for s,m in zip(fit_names,meta)]
x = torch.cat([v[0] for v in train])
w = torch.cat([torch.ones(len(v[0]), dtype=torch.double)/(3*len(v[0])) for v in train])
m, sd = w @ x, (w @ x.square() - (w @ x).square()).clamp_min(1e-8).sqrt()
x = (x - m) / sd
y = torch.cat([v[1] for v in train])
pi = source_deconvolution(y, atlas)
idx = np.random.default_rng(42).choice(len(x), size=128, replace=False, p=w.numpy())
gamma = float(1 / torch.pdist(x[idx]).square().median())
fit = fit_state_krr(x, pi, w, x[idx], gamma, 1e-3)
# All locations in the cached H&E output are requested for this interface-only fixture.
with np.load(images / (hold + ".npz")) as image:
    hx = (torch.from_numpy(image["embeddings"]).double()-m)/sd
    hids = image["spot_ids"].tolist()
hpi = state_krr_image(fit,hx)
pred = (1e4 * (hpi @ atlas)).log1p().numpy()
np.save(out / "frozen_prediction.npy", pred)
hm = json.loads((base / hold / "counts.json").read_text())
assert hids == hm["retained_spot_ids"]
obs = np.load(base / hold / "counts.npy", mmap_mode="r")
hi = {g:i for i,g in enumerate(hm["gene_ids"])}
measured = [j for j,g in enumerate(genes) if g in hi]
all_depths = obs.sum(1, dtype=np.float64)
yy = obs[:, [hi[genes[j]] for j in measured]]
vv = all_depths > 0
truth = np.log1p(1e4 * yy[vv] / all_depths[vv, None])
pc = np.load(out / "frozen_prediction.npy")[vv][:,measured]
p0, y0 = pc-pc.mean(0), truth-truth.mean(0)
den = np.linalg.norm(p0,axis=0) * np.linalg.norm(y0,axis=0)
cors = (p0 * y0).sum(0) / np.where(den > 1e-10,den,1)

# Exact full RBF dual with free intercept (normalized training masses).
t = (pi[:80]+1e-4).log()
t -= t.mean(1,keepdim=True)
u = w[:80]/w[:80].sum()
sel_x = x[:80]
penalty = .001
k = torch.exp(-gamma*torch.cdist(sel_x,sel_x).square())
K = k + torch.diag(penalty/u)
v = torch.linalg.solve(K,torch.ones_like(u))
b = (v@t)/v.sum()
a = torch.linalg.solve(K,t-b)
kt = torch.exp(-gamma*torch.cdist(hx[:30],sel_x).square())
exact = (kt@a+b).softmax(1)
same = state_krr_image(fit_state_krr(sel_x,pi[:80],u,sel_x,gamma,penalty),hx[:30])
err = float((exact-same).abs().max())
assert err < 1e-8 and torch.allclose(hpi.sum(1),torch.ones(len(hpi),dtype=hpi.dtype))
yt = y.sum(1)
fit_with_yield = fit_state_krr(x,pi,w,x[idx],gamma,1e-3,rna_yield=yt/yt.median())
token_fixture = hx[:32].reshape(8,4,-1)
area = hx.new_tensor([1.,.5,0.,.75]).expand(8,-1)
pool = fine_krr_footprint(fit_with_yield,token_fixture,area)
reordered = fine_krr_footprint(fit_with_yield,token_fixture.flip(1),3*area.flip(1))
pool_err = float((pool-reordered).abs().max())
assert pool_err < 1e-10 and torch.allclose(pool.sum(1),torch.ones(8,dtype=pool.dtype))
rec = dict(fit_slides=fit_names,held_slide=hold,retained_spots=[len(v[0]) for v in train],
           held_spots=len(hx), atlas_donors=arr["donors"].tolist(),state_donor_support=supports,
           train_zero_fraction=[float((v[1]==0).double().mean()) for v in train],
           train_panel_median_depth=[float(v[2].median()) for v in train],
           held_native_gene_count=obs.shape[1],held_native_zero_fraction=1.-np.count_nonzero(obs)/obs.size,
           held_native_median_depth=float(np.median(all_depths)), measured_genes=len(measured),
           score_nonconstant=int((den>1e-10).sum()),held_pcc=float(cors.mean()),
           held_pcc_gene_deciles=np.quantile(cors,[.1,.5,.9]).tolist(),
           held_gene_mse_deciles=np.quantile(((pc-truth)**2).mean(0),[.1,.5,.9]).tolist(),
           retained_gamma=gamma,exact_vs_full_landmarks_abs_max=err,
           min_state_mass=float(hpi.min()),max_state_mass=float(hpi.max()),
           footprint_permutation_and_weight_scaling_error=pool_err)
(out / "state_receipt.json").write_text(json.dumps(rec, indent=2))
print(json.dumps(rec,indent=2))
