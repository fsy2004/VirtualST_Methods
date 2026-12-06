"""Real data replay for both training stages, masking, sealing and matched baselines."""
import json
import subprocess
import sys
from types import SimpleNamespace as NS

from fixture_inputs import (HERE, ROOT, SIDS, ST, SEED, np, pd, read_inputs, read_allowed, inspect_section)
import torch

sys.path.insert(0,str(ROOT/"src"))

from virtualst.data.atlas_programs import fit_programs, denominator
from virtualst.data.atlas_precision import fit_precision, fisher_weights
from virtualst.models.atlas_projector import CandidateArm
from matched_fisher import transferred_maps
from virtualst.baselines.atlas_gene_krr import fit_gene_krr, gene_krr_query

torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
T = lambda a: torch.as_tensor(a,dtype=torch.float32)


def fit_content(sources, variant, held, support):
    slide_rows = []
    for paths, aliases, _, _, he, _ in sources[:3]:
        ids, members, counts, depth = read_allowed(paths[variant],set(held),aliases)
        singleton={next(iter(gs)):j for j,gs in enumerate(members) if len(gs)==1}
        permitted = set(singleton).intersection(support)
        library = depth[:,None]
        variance = np.log1p(10000*counts/np.maximum(library,1)).var(0)
        slide_rows.append((singleton,permitted,variance,counts,library,he))
    common=set.intersection(*(s[1] for s in slide_rows))
    panel=sorted(common,key=lambda g:(-sum(s[2][s[0][g]] for s in slide_rows),g))[:512]
    rows=[]
    for singleton,_,_,counts,depth,he in slide_rows:
        counts=counts[:,[singleton[g] for g in panel]]
        rows.append(NS(c=torch.as_tensor(counts),d=T(depth),h=T(he),y=T(counts/depth)))
    return panel, rows


def nuisance(slides):
    x,y=torch.cat([s.h for s in slides]), torch.cat([s.y for s in slides])
    center,scale=x.mean(0),x.std(0,unbiased=False).clamp_min(1e-5)
    records=[]
    for i,s in enumerate(slides):
        others=[r for j,r in enumerate(slides) if i!=j]
        xt,yt=torch.cat([r.h[:,:32] for r in others]),torch.cat([r.y for r in others])
        baseline=yt.mean(0).clamp_min(1e-8)
        p=img_ridge(xt,yt/baseline-1,s.h[:,:32])
        records.append(NS(cols=np.arange(s.c.shape[1]),counts=s.c.numpy(),depth=s.d[:,0].numpy(),
                     oof_q=baseline.numpy(),oof_u=p.numpy(),weight=1/len(slides),donor=SIDS[i].split("_")[0]))
    q,alpha,rho=fit_precision(records,range(y.shape[1]))
    return center,scale,T(q),T(rho),T(alpha)


def img_ridge(train,y,test):
    a=train.double(); v=test.double()
    mu=a.mean(0); sd=a.std(0,unbiased=False).clamp_min(1e-5)
    a=(a-mu)/sd; v=(v-mu)/sd
    gram=a@a.T/a.shape[1]
    gram.diagonal().add_(.1)
    target=y.double()-y.double().mean(0)
    dual=torch.cholesky_solve(target,torch.linalg.cholesky(gram))
    return (y.double().mean(0)+v@a.T/a.shape[1]@dual).float()


def atlas_objects(genes, pb, labels, atlas_id, seen, held):
    allowed = np.array([g not in held for g in genes],bool)
    prof=T(pb/np.maximum(pb[:,allowed].sum(1,keepdims=True),1))
    kinds=sorted(set(x[-1] for x in labels))
    bank=torch.stack([prof[[j for j,r in enumerate(labels) if r[-1]==k]].mean(0) for k in kinds])
    index=torch.tensor([atlas_id[g] for g in seen])
    heldidx=torch.tensor([atlas_id[g] for g in held])
    anchors=torch.zeros(len(genes),dtype=torch.bool)
    marked=(bank[:,index]/bank[:,index].sum(0).clamp_min(1e-20)).argmax(1)
    anchors[index[marked]]=True
    chart=fit_programs(prof[:,index], bank[:,index], torch.ones(len(prof)), anchors[index],rank=64,steps=20)
    pseen=chart.query(prof[:,index],bank[:,index],anchors[index])
    d=0.
    for block in torch.where(torch.as_tensor(allowed))[0].split(1024):
        d=d+denominator(bank[:,block],chart.query(prof[:,block],bank[:,block],anchors[block]))
    # Both models get the raw profile rows and derived coordinates as well as the H&E views.
    descriptors = lambda j,phi: torch.cat((prof[:,j]/prof[:,j].mean(0).clamp_min(1e-10),bank[:,j]/prof[:,j].mean(0).clamp_min(1e-10),phi)).T.contiguous()
    def open_public_query():
        phi = chart.query(prof[:,heldidx],bank[:,heldidx],anchors[heldidx])
        return bank[:,heldidx], phi, descriptors(heldidx,phi), prof[:,heldidx].mean(0)
    return NS(bank=bank[:,index],phi=pseen,denom=d,open_public_query=open_public_query,
              seen_desc=descriptors(index,pseen),chart=chart,anchor_count=int(anchors.sum()),pb_seen=int(allowed.sum()))



def train_model(slides, ax, workflow, device="cpu"):
    center,scale,q,rho,alpha=workflow
    donors=set(s.split("_")[0] for s in SIDS[:3])
    batches=[]; informative=[]
    for i,s in enumerate(slides):
        s.x=(s.h-center)/scale
        g=torch.Generator().manual_seed(7307+i)
        a,b=torch.randint(0,len(s.h),(2,600),generator=g); pool=q.argsort(descending=True)[:64]
        k,l=pool[torch.randint(0,len(pool),(2,600),generator=g)]
        tab=torch.stack((s.c[a,k],s.c[a,l],s.c[b,k],s.c[b,l]),1)
        aa,bb,cc,dd=tab.T; t=aa+cc
        ok=(torch.minimum(aa+bb,t)>(t-cc-dd).clamp_min(0))&(a!=b)&(k!=l)
        informative.append(int(ok.sum()))
        batches.append(NS(stage="state",donor=SIDS[i].split("_")[0],h=s.x,area=None,bank=ax.bank,
           indices=torch.stack((a,b,k,l),1)[ok],tables=tab[ok],cell=None,mass=None))
    for i,s in enumerate(slides):
        j=(i+1)%len(slides); o=slides[j]; m=s.d*q
        batches.append(NS(stage="program",donor=SIDS[i].split("_")[0],h=s.x,area=None,bank=ax.bank,
            phi=ax.phi,denom=ax.denom,precision=fisher_weights(s.d[:,0],q,alpha,rho),truth=s.y,q=q,keys=s.x[:,:32],
            other=(SIDS[j].split("_")[0],o.x[:,:32],o.y)))
    torch.manual_seed(42)
    model=CandidateArm(slides[0].h.shape[1],states=len(ax.bank)).to(device)
    for batch in batches:
        for key,value in vars(batch).items():
            if isinstance(value,torch.Tensor):
                setattr(batch,key,value.to(device))
        if getattr(batch,"other",None) is not None:
            donor, keys, truth = batch.other
            batch.other = donor,keys.to(device),truth.to(device)
    before={k:v.clone() for k,v in model.state_dict().items()}
    model.fit_fold(NS(fit_donors=donors,batches=batches[:3]*3+batches[3:]*3))
    for n,_ in model.named_parameters():
        assert torch.isfinite(model.state_dict()[n]).all() and (before[n]!=model.state_dict()[n]).any()
    return model,informative


def he_query(sid):
    with np.load(ROOT/ST["kaiko_embeddings_dir"]/(sid+".npz")) as z:
        ids=z["spot_ids"].astype(str)
        p=np.sort(np.random.default_rng(SEED).choice(len(ids),96,replace=False))
        return ids[p],T(z["embeddings"][p])


def score(sid,ids,held,source,preds):
    paths,aliases,*_=source
    names,_,_,d=read_allowed(paths[0],set(held),aliases)
    depth=pd.Series(d,index=names).loc[ids].to_numpy()
    present=set(pd.read_csv(paths[0],sep="\t",nrows=0).columns)&set(held)
    truth=pd.read_csv(paths[0],sep="\t",index_col=0,usecols=lambda c:c in present or c=="Unnamed: 0").loc[ids]
    rows=[]
    for j,gene in enumerate(held):
        if gene not in present:
            rows.append(dict(slide=sid,gene=gene,status="not_measured")); continue
        y=truth[gene].to_numpy()/depth
        if y.std()==0:
            rows.append(dict(slide=sid,gene=gene,status="constant_truth")); continue
        row=dict(slide=sid,gene=gene,status="scored")
        for label,value in preds.items():
            p=value[:,j].double().numpy()
            row[label+"_pcc"]=0. if p.std()<=1e-15 else float(np.corrcoef(y,p)[0,1])
            row[label+"_rmse"]=float(np.sqrt(((y-p)**2).mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    genes,pb,labels,atlas_id,_,held,sources,report=read_inputs()
    support=set(genes[pb.sum(0)>0]); outputs=[]
    for variant in [0,1]:
        panel,slides=fit_content(sources,variant,held,support)
        if variant==0:
            ax=atlas_objects(genes,pb,labels,atlas_id,panel,held)
        else:
            assert panel==panel0
        workflow=nuisance(slides)
        model,local_tables=train_model(slides,ax,workflow)
        ax.query_bank,ax.query_phi,ax.query_desc,ax.prior=ax.open_public_query()
        model.bind(ax.query_bank,ax.query_phi,ax.denom)
        xu=[he_query(sid) for sid in SIDS[3:]]
        x=torch.cat([v for _,v in xu])
        he=NS(z=(x-workflow[0])/workflow[1])
        with torch.no_grad():
            predictions=model.predict_slide(he)
        assert torch.isfinite(predictions).all()
        if variant==0:
            start_state={k:v.clone() for k,v in model.state_dict().items()}
            p0=predictions.clone(); panel0=panel
            workflow0=[a.clone() for a in workflow]
        else:
            assert all(torch.equal(a,b) for a,b in zip(workflow0,workflow))
            assert all(torch.equal(v,start_state[k]) for k,v in model.state_dict().items())
            assert torch.equal(predictions,p0)
    compact={"weights":model.state_dict(),"bank":ax.query_bank,"phi":ax.query_phi,"denom":ax.denom,"z":he.z}
    torch.save(compact,HERE/"fitted_payload.pt")
    subprocess.run([sys.executable,"-B",str(ROOT/"tests"/"atlas_projector_fixture"/"reload_predict.py"),str(HERE)],check=True)
    restored=torch.load(HERE/"reload_predictions.pt",weights_only=True)
    assert torch.equal(restored,predictions)
    preds={"candidate":predictions}; seen_maps=img_ridge(torch.cat([s.h for s in slides]),
                      torch.cat([s.y/workflow[2]-1 for s in slides]),x)
    for kind in ("linear","rbf"):
        fit=fit_gene_krr(ax.seen_desc,torch.arange(len(panel)),.01,kind)
        preds[kind]=(1+gene_krr_query(fit,seen_maps,ax.query_desc))*ax.prior
    preds["same_state_fisher"]=transferred_maps(model,slides,ax,workflow,he.z)
    with torch.no_grad():
        pi, z = model.latent(he.z)
        preds["state_only"]=(pi @ ax.query_bank)/(pi @ ax.denom[:, :1])
        report["program_modulation_abs_quantiles"] = torch.quantile(
            (0.25*(z @ ax.query_phi)).abs().flatten(),torch.tensor([0.5,0.9,1.])).tolist()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu_model,_=train_model(slides,ax,workflow,device="cuda")
        gpu_model.bind(ax.query_bank,ax.query_phi,ax.denom)
        gpu_preds=gpu_model.predict_slide(he)
        assert torch.isfinite(gpu_preds).all()
        report["cuda_fit"] = dict(steps=18, output_shape=list(gpu_preds.shape),
                                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                                  trained_cpu_gpu_max_abs=float((gpu_preds.cpu()-predictions).abs().max()))
    # Lock every predictor and ordered row/gene key before opening either held assay.
    sealed = {k:v.detach().contiguous().numpy().tobytes() for k,v in preds.items()}
    preds = {k:torch.from_numpy(np.frombuffer(sealed[k],dtype=v.numpy().dtype).reshape(v.shape).copy()) for k,v in preds.items()}
    for j,sid in enumerate(SIDS[3:]):
        source, diagnostic = inspect_section(sid,set(held))
        report["stnet"].append(diagnostic)
        sl=slice(96*j,96*(j+1))
        outputs.append(score(sid,xu[j][0],held,source,{k:v[sl] for k,v in preds.items()}))
    score_table=pd.concat(outputs,ignore_index=True)
    score_table.to_csv(HERE/"patient_gene.csv",index=False)
    tab=score_table[score_table.status=="scored"].groupby("slide")
    report.update(dict(torch=torch.__version__,trained=True,program_fit_steps=20,
        program_rank=int((ax.chart.singular_values>ax.chart.singular_values[0]*1e-6).sum()),
        eigenvalue_range=[float(ax.chart.singular_values.min()),float(ax.chart.singular_values.max())],
        allowed_atlas_features=ax.pb_seen,anchors=ax.anchor_count,odds_tables=local_tables,
        rho_minmax=[float(workflow[3].min()),float(workflow[3].max())],
        same_hvg_q_dispersion_snr_checkpoint_prediction=True,reload_without_rna=True,
        coverage=score_table.groupby(["slide","status"]).size().unstack(fill_value=0).to_dict("index"),
        means=tab[[k+"_pcc" for k in preds]].mean().to_dict("index"),
        gene_rmse_quantiles={sid:np.quantile(f.candidate_rmse,[0,.5,.9,1]).tolist() for sid,f in tab},
        error_outlier={sid:f.loc[f.candidate_rmse.idxmax(),"gene"] for sid,f in tab}))
    if torch.cuda.is_available():
        model.to("cuda")
        cf=model.predict_slide(NS(z=he.z.cuda())).cpu()
        torch.testing.assert_close(cf,predictions,rtol=1e-4,atol=1e-10)
        report["gpu"]={"device":torch.cuda.get_device_name(),"max_abs":float((cf-predictions).abs().max())}
    (HERE/"receipt.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("pbmc","stnet")},indent=2))

if __name__=="__main__":
    try:
        main()
    finally:
        for sid in SIDS:
            for variant in ("original","mutant"):
                (HERE/f"{sid}_{variant}.tsv").unlink(missing_ok=True)
        for temporary in ("fitted_payload.pt","reload_predictions.pt"):
            (HERE/temporary).unlink(missing_ok=True)
