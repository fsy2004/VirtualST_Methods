"""One prospectively frozen local real comparison; no data IO on import."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def verify(pin):
    p=ROOT/pin['path'];assert sha(p)==pin['sha256'],str(p);return p

def run(card_path):
    import numpy as np, torch, psutil
    from virtualst.molecular_image_state.model import Config,ImageCase,TrainingCase,Learner,Predictor
    torch.set_num_threads(1)
    card=load(card_path);card_sha=sha(card_path);out=ROOT/card['output'];out.mkdir(parents=True,exist_ok=False)
    for p in card['sources']:verify(p)
    for fold in card['folds'].values():verify(fold['packet'])
    for case in card['cases']:
        for pin in card['references'][case].values():verify(pin)
    process=psutil.Process();start=time.monotonic();phases=[];seals=[];fit_calls=0;peak=0
    def memory():
        nonlocal peak
        info=process.memory_info();private=getattr(info,'private',info.rss);peak=max(peak,private)
        if private>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('recorded local resource boundary reached')
    try:
        memory()
        for case in card['cases']:
            fold=card['folds'][case];packet=np.load(verify(fold['packet']),allow_pickle=False)
            assert set(k for k in packet.files if k.endswith('_y') or k.endswith('_mask'))=={c+s for c in fold['train'] for s in ('_y','_mask')}
            assert packet['panel'].tolist()==card['panel']
            train=[]
            for patient in fold['train']:
                assert packet[patient+'_ids'].tolist()==card['ids'][patient]
                image=ImageCase(torch.from_numpy(packet[patient+'_x'].copy()).double(),tuple(card['ids'][patient]))
                train.append(TrainingCase(image,torch.from_numpy(packet[patient+'_y'].copy()).double(),torch.from_numpy(packet[patient+'_mask'].copy()),patient))
            query=ImageCase(torch.from_numpy(packet[case+'_x'].copy()).double(),tuple(card['ids'][case]))
            assert query.features.shape==(36,770)
            for arm,overrides in card['arms'].items():
                memory();fit_start=time.monotonic();fit_calls+=1
                cfg=Config(**dict(card['config'],**overrides));model=Learner(cfg).double()
                # Native-unit intercept initialized only from fitting patients.
                mean=torch.stack([torch.where(c.mask,c.counts,torch.zeros_like(c.counts)).sum(0)/c.mask.sum(0) for c in train]).mean(0).clamp_min(1e-4)
                with torch.no_grad():
                    model.deployment.native.weight.zero_();model.deployment.native.bias.copy_(mean+torch.log(-torch.expm1(-mean)))
                logs=[]
                def progress(step,loss):
                    memory()
                    if time.monotonic()-fit_start>210:raise TimeoutError('210 second learning window')
                    if step in (1,25,50,75,100):logs.append(dict(step=step,objective=loss))
                predictor,history=model.fit(train,panel=card['panel'],steps=card['steps'],learning_rate=card['learning_rate'],progress=progress)
                folder=out/case/arm;folder.mkdir(parents=True);predictor.save(folder/'predictor.pt')
                del predictor,model
                query_start=time.monotonic();prediction=Predictor.load(folder/'predictor.pt').predict(query,draws=card['query_draws']).numpy()
                if time.monotonic()-query_start>30:raise TimeoutError('query30 seconds')
                assert np.isfinite(prediction).all() and (prediction>=0).all()
                np.savez(folder/'prediction.npz',prediction=prediction,ids=np.asarray(card['ids'][case]),panel=np.asarray(card['panel']))
                sealed=dict(case=case,arm=arm,path=str((folder/'prediction.npz').relative_to(ROOT)),sha256=sha(folder/'prediction.npz'))
                seals.append(sealed);phase=dict(case=case,arm=arm,seconds=time.monotonic()-fit_start,steps=len(history),loss=logs,first=history[0],last=history[-1],last10_mean=sum(history[-10:])/10)
                phases.append(phase);write(folder/'fit.json',phase)
                print(json.dumps(phase),flush=True)
            packet.close()
        write(out/'all_predictions_sealed.json',dict(card_sha256=card_sha,seals=seals))
        terminal=dict(status='ALL9_PREDICTIONS_SEALED',card_sha256=card_sha,fit_calls=fit_calls,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases)
    except Exception as error:
        terminal=dict(status='EXECUTION_INCOMPLETE_NO_SCORE',error=repr(error),card_sha256=card_sha,fit_calls=fit_calls,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases)
        write(out/'terminal.json',terminal);raise
    write(out/'terminal.json',terminal)
    return terminal

def score(card_path):
    import numpy as np
    card=load(card_path);out=ROOT/card['output'];seal=load(out/'all_predictions_sealed.json')
    assert seal['card_sha256']==sha(card_path) and len(seal['seals'])==9
    for p in seal['seals']:verify(p)
    score_dir=out/'score';score_dir.mkdir()
    audit=load(verify(card['truth_audit']));risks={};saved={}
    for case in card['cases']:
        target=next(x for x in audit['cases'] if x['case_id']==case)['converted_assay'];meta=load(verify(target['metadata']))
        rows={v:i for i,v in enumerate(meta['support_ids'])};genes={v:i for i,v in enumerate(meta['gene_ids'])}
        ix=np.ix_([rows[i] for i in card['ids'][case]],[genes[g] for g in card['panel']])
        y=np.array(np.load(verify(target['files']['counts']),mmap_mode='r',allow_pickle=False)[ix]);mask=np.array(np.load(verify(target['files']['observed']),mmap_mode='r',allow_pickle=False)[ix]);assert mask.dtype==np.bool_
        pack=dict(y=y,mask=mask,ids=np.asarray(card['ids'][case]),panel=np.asarray(card['panel']));risks[case]={}
        sources={a:out/case/a/'prediction.npz' for a in card['arms']}
        sources.update({a:verify(p) for a,p in card['references'][case].items()})
        for arm,path in sources.items():
            z=np.load(path,allow_pickle=False);assert z['ids'].tolist()==card['ids'][case] and z['panel'].tolist()==card['panel'];pred=z['prediction'];pack['pred_'+arm]=pred
            risks[case][arm]=float(np.mean((pred[mask]-y[mask])**2))
        p=score_dir/(case+'.npz');np.savez(p,**pack);saved[case]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p))
    avg={a:sum(r[a] for r in risks.values())/3 for a in risks['A1']};refs=list(card['references']['A1']);strong=min(refs,key=avg.get)
    result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='COMPLETE_FINITE_COMPARISON',card_sha256=sha(card_path),risks=risks,means=avg,strongest_reference=strong,gain=1-avg['C']/avg[strong],removal_gains={a:1-avg['C']/avg[a] for a in card['arms'] if a!='C'},saved=saved,scope='Repeatedly adaptive HER2ST A1/B1/D1,36ROI,256genes,native counts; not independent confirmation')
    write(score_dir/'result.json',result);print(json.dumps(result),flush=True);return result

def recheck(card_path):
    import numpy as np
    card=load(card_path);out=ROOT/card['output'];result=load(out/'score/result.json');risks={}
    for case,pin in result['saved'].items():
        z=np.load(verify(pin),allow_pickle=False);mask=z['mask'];risks[case]={}
        for arm in result['means']:
            risk=math.fsum((p-y)**2 for p,y in zip(z['pred_'+arm][mask].tolist(),z['y'][mask].tolist()))/int(mask.sum())
            assert math.isclose(risk,result['risks'][case][arm],rel_tol=1e-12,abs_tol=1e-12);risks[case][arm]=risk
    mean={a:math.fsum(r[a] for r in risks.values())/3 for a in result['means']};gain=1-mean['C']/mean[result['strongest_reference']];assert math.isclose(gain,result['gain'],abs_tol=1e-12)
    record=dict(status='SAVED_ONLY_FSUM_PASS',means=mean,gain=gain,refit=False,original_target_reads=0);write(out/'score/independent_check.json',record);print(json.dumps(record));return record

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','score','recheck']);parser.add_argument('card');args=parser.parse_args()
    globals()[args.mode](Path(args.card))
