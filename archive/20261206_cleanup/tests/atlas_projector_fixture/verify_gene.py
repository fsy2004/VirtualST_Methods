"""Independent seen-only image KRR to RBF/linear gene-transfer interface fixture."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fixture_inputs import HERE, ROOT
import torch.nn.functional as F
from virtualst.baselines.atlas_gene_krr import fit_gene_krr, gene_krr_query


torch.set_num_threads(3)
here, root = HERE, ROOT
manifest = json.loads((root/"DATA_MANIFEST.json").read_text())["datasets"]
st = manifest["STNet"]
base, images = root/st["counts_dir"], root/st["kaiko_embeddings_dir"]
atlas = np.load(os.environ["ATLAS_FIXTURE_WU_REFERENCE"],allow_pickle=False)
assert atlas["donors"].tolist() == ["CID3941","CID3946","CID4461","CID4465"]
ref = root/manifest["molecular_reference"]["geo_gse96583_batch2"]
mapping = pd.read_csv(ref/"GSE96583_batch2.genes.tsv.gz",sep="\t",header=None,keep_default_na=False)
mapping = mapping[~mapping[0].duplicated(False) & ~mapping[1].duplicated(False)]
symid = {s:g for g,s in mapping.itertuples(index=False,name=None)}
ix = np.flatnonzero([s in symid for s in atlas["genes"]])
# One allowed atlas RNA descriptor per sufficiently supported donor-specific cell state.
profiles = np.nan_to_num(atlas["profiles"][atlas["ncells"]>=10])
order = ix[np.argsort(-profiles[:,ix].mean(0),kind="stable")][:256]
all_ids = np.array([symid[s] for s in atlas["genes"][order]])
held_index = np.sort(np.random.default_rng(42).choice(len(order),56,replace=False))
held = all_ids[held_index].tolist()
seen_index = np.setdiff1d(np.arange(len(order)),held_index)
seen = all_ids[seen_index].tolist()
names = ["BC23209_C1","BC23268_C1","BC23269_C1"]
hold = "BC23270_D2"
metas = [json.loads((base/n/"counts.json").read_text()) for n in names]
seen_index = [j for j in seen_index if all(all_ids[j] in m["gene_ids"] for m in metas)]
seen = all_ids[seen_index].tolist()
assert not set(held)&set(seen)
xs, ys, ws, depths = [],[],[],[]
for n,m in zip(names,metas):
    lookup = {g:j for j,g in enumerate(m["gene_ids"])}
    raw = np.load(base/n/"counts.npy",mmap_mode="r")
    y = raw[:,[lookup[g] for g in seen]].astype("float64")
    den = y.sum(1)
    ok = den > 0
    assert not set(held) & {g for g in seen}
    with np.load(images/(n+".npz")) as image:
        assert image["spot_ids"].tolist()==m["retained_spot_ids"]
        x = image["embeddings"][ok]
    xs.append(torch.tensor(x,dtype=torch.double))
    ys.append(torch.from_numpy(np.log1p(1e4*y[ok]/den[ok,None])))
    ws.append(torch.full((len(x),),1/(3*len(x)),dtype=torch.double))
    depths.append(float(np.median(den)))
x,y,w = torch.cat(xs),torch.cat(ys),torch.cat(ws)
m = w @ x
s = (w@(x-m).square()).clamp_min(1e-8).sqrt()
x = (x-m)/s
gamma = 1/torch.pdist(x[::5]).square().median()
k = torch.exp(-gamma*torch.cdist(x,x).square())
system = k + torch.diag(.001/w)
v = torch.linalg.solve(system,torch.ones_like(w))
b = v@y/v.sum()
coef = torch.linalg.solve(system,y-b)
with np.load(images/(hold+".npz")) as image:
    hx = (torch.tensor(image["embeddings"],dtype=torch.double)-m)/s
    hids = image["spot_ids"].tolist()
seen_pred = torch.exp(-gamma*torch.cdist(hx,x).square())@coef+b
ds = torch.tensor(profiles[:,order[seen_index]].T,dtype=torch.double)
dq = torch.tensor(profiles[:,order[held_index]].T,dtype=torch.double)
pred,errs={},{}
for kind in ("linear","rbf"):
    model = fit_gene_krr(ds,torch.arange(len(ds)),.01,kind)
    pred[kind] = gene_krr_query(model,seen_pred,dq).numpy()
    mu, scale, _,_,g,_,_,_ = model
    z,zq = F.normalize((ds-mu)/scale,dim=1),F.normalize((dq-mu)/scale,dim=1)
    kg = z @ z.T if kind=="linear" else torch.exp(-g*torch.cdist(z,z).square())
    ku = zq @ z.T if kind=="linear" else torch.exp(-g*torch.cdist(zq,z).square())
    A = kg + len(ds)*.01*torch.eye(len(ds),dtype=torch.double)
    a = torch.linalg.solve(A,torch.ones(len(ds),dtype=torch.double))
    intercept = a@seen_pred.T/a.sum()
    exact = ku @ torch.linalg.solve(A,seen_pred.T-intercept) + intercept
    errs[kind] = float(np.abs(exact.T.numpy()-pred[kind]).max())
    assert errs[kind] < 1e-8
np.savez(here/"gene_prediction.npz",**pred)
# Independent scoring starts after the candidate-independent panel and both methods are fixed.
qm = json.loads((base/hold/"counts.json").read_text())
assert hids == qm["retained_spot_ids"]
lookup = {g:j for j,g in enumerate(qm["gene_ids"])}
raw = np.load(base/hold/"counts.npy",mmap_mode="r")
den = raw[:,[lookup[g] for g in seen if g in lookup]].sum(1)
meas = [j for j,g in enumerate(held) if g in lookup]
qh = raw[:,[lookup[held[j]] for j in meas]]
ok = den>0
truth = np.log1p(1e4*qh[ok]/den[ok,None])
res={}
for kind,model_pred in np.load(here/"gene_prediction.npz").items():
    p = model_pred[ok][:,meas]
    X,Y = p-p.mean(0),truth-truth.mean(0)
    d = np.linalg.norm(X,axis=0)*np.linalg.norm(Y,axis=0)
    cors = (X*Y).sum(0)/np.where(d>1e-10,d,1)
    res[kind] = dict(pcc=float(cors.mean()),gene_pcc_q10_q50_q90=np.quantile(cors,[.1,.5,.9]).tolist(),
                     gene_mse_q10_q50_q90=np.quantile(((p-truth)**2).mean(0),[.1,.5,.9]).tolist())
rec = dict(fit=names,test=hold,fit_spots=[len(v) for v in xs],test_spots=len(hids),
           seen=len(seen),held_requested=len(held),held_measured=len(meas),valid_held_rows=int(ok.sum()),
           fit_seen_library_medians=depths,held_count_zeros=float((qh==0).mean()),
           withheld_genes_seed=42,wu_donors=atlas["donors"].tolist(),atlas_descriptors=ds.shape[1],
           direct_dual_parity=errs,results=res)
(here/"gene_receipt.json").write_text(json.dumps(rec,indent=2))
print(json.dumps(rec))
