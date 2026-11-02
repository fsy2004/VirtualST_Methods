"""Existing T10 output mean-path audit; no learner or prediction opportunity.

Run only after root's exact-source static review and release. Numerical inputs
are frozen state/H bank and previously fully scored saved copies. Only bounded
scalar summaries are persisted; no coefficient/prediction/target arrays written.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import zipfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
BASE='work/research_hub_20261016/'
OUT='work/diagnosis_mean_path_v046/run01'
CARD='protocols/d407_distribution_minimum_v045.json'
ADMISSION=BASE+'diagnosis_mean_path_admission_v046.json'
MODULE=BASE+'d407_distribution_response_v045.py'
MODULE_SHA='da7265dfca15bcc1047d7b900f96d7a34342dd64288473f7a6c0bee0f8ecd24b'
BANK_SHA='243f3a73822a1844493324069d7bcfde213f14d59d40ab8453ec995626628a22'
CASES=('A1','B1','D1')
GIB=1024**3


def require(condition,message):
    if not condition:
        raise ValueError(message)


def path(relative):
    p=(ROOT/relative).resolve()
    require(p.is_relative_to(ROOT),'sole repository path')
    return p


def read(relative):
    p=path(relative)
    require(p.suffix=='.json' and p.stat().st_size<=2*1024**2,'bounded metadata2MiB')
    return json.loads(p.read_text(encoding='utf-8-sig'))


class Guard:
    def __init__(self):
        import psutil
        self.psutil=psutil
        self.process=psutil.Process()
        self.start=time.monotonic()
        self.peak=0
        self.minimum=None
    def check(self,*args,**kwargs):
        available=int(self.psutil.virtual_memory().available)
        info=self.process.memory_info()
        private=int(getattr(info,'private',info.rss))
        self.peak=max(self.peak,private)
        self.minimum=available if self.minimum is None else min(self.minimum,available)
        require(available>=2*GIB and private+int(kwargs.get('allocate',0))<=1.5*GIB,'OS2GiB/private1.5GiB')
        require(time.monotonic()-self.start<180,'diagnostic total180s')


def sha(p,guard=None):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):
            if guard:
                guard.check()
            h.update(block)
    return h.hexdigest()


def record(p,guard=None):
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p,guard))


def finite(value):
    if isinstance(value,dict):
        return {k:finite(v) for k,v in value.items()}
    if isinstance(value,list):
        return [finite(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        raise ValueError('finite summary only')
    return value


def forbidden(*args,**kwargs):
    raise RuntimeError('NO_FIT_NO_PREDICT_NO_NEW_STATE_DIAGNOSTIC_ONLY')


def mean_path(np,M,bank,state,saved,case,guard):
    meta,a=M._validate_state(state)
    sources=[c for c in CASES if c!=case]
    require(meta['source_cases']==sources and meta['panel']==saved[case]['panel'].tolist(),'fixed state source order/panel')
    require(meta['whole_H_universe']=={c:saved[c]['ids'].tolist() for c in CASES},'full source/query ID universe')
    require((a['supported_patient_counts']==2).all(),'all source genes supported by2 patients')
    for j,patient in enumerate(sources):
        require(meta['source_ids'][j]==saved[patient]['ids'].tolist(),'source IDs')
        require(meta['source_mask_sha256'][j]==M.array_sha(saved[patient]['mask']),'saved source mask matches fitted state')
        require(meta['source_target_sha256'][j]==M.array_sha(saved[patient]['y']),'saved scored source truth matches fitted state')
    features={};embeddings={}
    for patient in CASES:
        rows=[i for i,c in enumerate(bank.meta['cases']) if c==patient]
        values=[]
        for row in rows:
            guard.check()
            values.append(M._embedding(bank,row,a,guard,qualification=True))
        raw_embedding=np.stack(values)
        embedding=(raw_embedding-a['embedding_mean'])/a['embedding_scale']
        embeddings[patient]=embedding
        features[patient]=M.features(embedding,meta['mode'])
        del values,raw_embedding
    B=a['B'];alpha=a['alpha'];ybar=[];zbar=[];mask_weight_checks={}
    for patient in sources:
        m=saved[patient]['mask'];y=saved[patient]['y'];n=m.sum(0)
        require((n>0).all(),'all genes supported')
        mask_weight_checks[patient]=float(np.max(np.abs(n/int(m.sum())-1/256)))
        ybar.append(np.where(m,y,0.).sum(0)/n)
        # Every gene uses its own observed row set; H transform still used all36.
        zbar.append((features[patient].T@m.astype(float)/n[None,:]).T)
    b=np.mean(ybar,axis=0)
    expected_alpha=np.mean([yp-np.einsum('gd,dg->g',zp,B) for yp,zp in zip(ybar,zbar)],axis=0)
    alpha_error=float(np.abs(expected_alpha-alpha).max())
    require(alpha_error<=1e-10,'exact equal-source centered intercept')
    target=saved[case];m=target['mask'];y=target['y'];n=m.sum(0);N=int(m.sum());weight=n/N
    qmean=np.where(m,y,0.).sum(0)/n
    zq=(features[case].T@m.astype(float)/n[None,:]).T
    zsource=np.mean(zbar,axis=0)
    raw=features[case]@B+alpha
    clipped=np.maximum(raw,0.)
    observed=target['pred_'+('C0' if meta['mode']=='additive_fe' else 'C')]
    output_error=float(np.abs(clipped-observed).max())
    require(output_error<=1e-10,'existing frozen output reconstruction')
    rawmean=np.where(m,raw,0.).sum(0)/n
    clipshift=np.where(m,np.maximum(-raw,0.),0.).sum(0)/n
    clippedmean=np.where(m,clipped,0.).sum(0)/n
    e=b-qmean
    shift=zq-zsource
    d=np.einsum('gd,dg->g',shift,B)
    identity_error=float(np.max(np.abs(clippedmean-qmean-(e+d+clipshift))))
    require(identity_error<=1e-10,'e+d+c exact clipped mean identity')
    def dot(x):
        return float(weight@x)
    terms=dict(e2=dot(e*e),d2=dot(d*d),c2=dot(clipshift*clipshift),two_ed=dot(2*e*d),two_ec=dot(2*e*clipshift),two_dc=dot(2*d*clipshift))
    known_bias=dot((np.where(m,observed,0.).sum(0)/n-qmean)**2)
    require(abs(math.fsum(terms.values())-known_bias)<=1e-10,'six exact bias terms')
    risk=math.fsum((float(v)-float(t))**2 for v,t in zip(clipped[m],y[m]))/N
    saved_risk=math.fsum((float(v)-float(t))**2 for v,t in zip(observed[m],y[m]))/N
    require(abs(risk-saved_risk)<=1e-10,'same original MSE')
    baseline_match=float(np.max(np.abs(target['pred_M']-b)))
    baseline_equal_source_condition=all(v<=1e-15 for v in mask_weight_checks.values())
    if baseline_equal_source_condition:
        require(baseline_match<=1e-10,'current mask/(P*Np) baseline agrees with equal source-gene means')
    blocks={}
    parts=[]
    for label,lo,hi in [('local',0,32),('context',32,64)]+([('interaction',64,1088)] if meta['mode']=='paired_fe' else []):
        value=np.einsum('gd,dg->g',shift[:,lo:hi],B[lo:hi])
        parts.append(value)
        blocks[label]=dict(signed_gene_weighted_mean=dot(value),gene_weighted_RMS=math.sqrt(dot(value*value)))
    require(float(np.abs(sum(parts)-d).max())<=1e-10,'block shift sum')
    feature_scale={}
    source_emb=np.concatenate([embeddings[p] for p in sources])
    query_emb=embeddings[case]
    for j,name in enumerate(('local','context')):
        feature_scale[name]=dict(source_all36_per_patient_RMS=float(np.sqrt(np.mean(source_emb[:,j]**2))),
            query_all36_RMS=float(np.sqrt(np.mean(query_emb[:,j]**2))),
            source_mean_square_shift=float(np.mean((query_emb[:,j].mean(0)-source_emb[:,j].mean(0))**2)),
            frozen_embedding_scale_min=float(a['embedding_scale'][j].min()),frozen_embedding_scale_max=float(a['embedding_scale'][j].max()))
    return dict(mode=meta['mode'],source_cases=sources,source_observed_entries={p:int(saved[p]['mask'].sum()) for p in sources},
        query_observed_entries=N,query_H_rows=36,masked_query_rows=int((~m.any(1)).sum()),
        checks=dict(alpha_max_error=alpha_error,reconstructed_prediction_max_abs_error=output_error,mean_identity_max_error=identity_error,
            bias_partition_error=abs(math.fsum(terms.values())-known_bias),reconstructed_MSE=risk,saved_MSE=saved_risk,
            source_equal_mean_vs_savedM_max_error=baseline_match,baseline_matches_savedM=baseline_match<=1e-10,
            source_ng_over_Np_minus_one_over_256_max=mask_weight_checks,
            equal_source_baseline_condition_current_masks_only=baseline_equal_source_condition),
        bias_partition=terms,bias_path=dict(source_mean_anchor=dot(e*e),after_existing_raw_response=dot((e+d)**2),after_existing_clip=known_bias),
        path_deltas=dict(raw_minus_anchor=dot((e+d)**2)-dot(e*e),clip_minus_raw=known_bias-dot((e+d)**2)),
        clipping=dict(negative_preclip_fraction_observed=float((raw[m]<0).mean()),negative_preclip_fraction_all36=float((raw<0).mean()),
            mean_clip_shift_observed=dot(clipshift),gene_weighted_clip_shift_RMS=math.sqrt(dot(clipshift*clipshift))),
        existing_response_shift=dict(signed_weighted_mean=dot(d),RMS=math.sqrt(dot(d*d)),blocks=blocks),feature_RMS=feature_scale,
        interpretation='Descriptive order-dependent path of one frozen output; cross terms are not causal percentages. C0 coefficients are refitted, so C/C0 difference is not a pure causal interaction ablation.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-sha',required=True)
    parser.add_argument('--admission-sha',required=True)
    args=parser.parse_args()
    require(sha(Path(__file__))==args.source_sha and sha(path(ADMISSION))==args.admission_sha,'root reviewed exact source/admission')
    admission=read(ADMISSION)
    require(admission['dispatch_allowed'] and admission['attempt']['id']=='3422a14826ba0b8cc4a9607d5d0fca60eec128e1acd341f5f000fc8222d03acd','fresh admitted diagnostic')
    graph=read('coordination/research_hub_20261016/scientific_loop/state.json')
    require((graph['owner'],graph['owner_epoch'])==('01a1972a-722c-7810-9c05-1981db8e0797',7),'current owner')
    require(graph['attempts'][admission['attempt']['id']]['status']=='RESERVED','no repeated completed attempt')
    guard=Guard();out=path(OUT);out.mkdir(parents=True,exist_ok=False)
    result=dict(schema='d407.mean_path_diagnosis.v046',status='INCOMPLETE',source_sha256=args.source_sha,admission_sha256=args.admission_sha,
        original_RNA_reads=0,fit_calls=0,new_predictor_calls=0,predict_or_saved_query_calls=0,diagnostic_reconstruction_only=True,pins=[],cases={})
    try:
        guard.check()
        require(sha(path(MODULE),guard)==MODULE_SHA,'frozen T10 module')
        if str(ROOT) not in sys.path:
            sys.path.insert(0,str(ROOT))
        import numpy as np
        from work.research_hub_20261016 import d407_distribution_response_v045 as M
        require('torch' not in sys.modules,'no torch/model import')
        for name in ('fit','_fit','predict','predict_Hfield','fit_transform','prepare_problem','gene_design','evaluate','save_state'):
            setattr(M,name,forbidden)
        M.H.fit=M.H.fit_once=M.H.predict=M.H.Bank=forbidden
        M.E.make_Hfield=M.make_Hfield=forbidden
        card=read(CARD);sp={p['path']:p for p in card['source_pins']}
        for module in (M,M.E,M.H):
            p=Path(module.__file__);rec=record(p,guard)
            require(rec['sha256']==sp[rec['path']]['sha256'],'frozen direct dependency')
            result['pins'].append(rec)
        require(card['cases']==list(CASES) and card['roi']==36 and card['seed']==405 and len(set(card['panel']))==256,'fixed complete cohort')
        bp=path(card['precomputed_H_bank']['path']);bm=read(bp.relative_to(ROOT))
        require(sha(bp,guard)==BANK_SHA and bm['status']=='H_ONLY_BANK_SEALED' and bm['counts_read'] is False,'exact existing bank')
        require(bm['ids']==[s for c in CASES for s in card['ids'][c]] and bm['cases']==[c for c in CASES for s in card['ids'][c]],'bank ID/row order')
        result['pins'].extend([record(path(CARD),guard),record(bp,guard)])
        data={}
        for name,shape,dtype in [('tokens',(108,2,197,768),'float32'),('weights',(108,196),'float64')]:
            p=bp.parent/bm[name]['file'];require(p.parent==bp.parent,'bank member path')
            rec=record(p,guard);require(rec['sha256']==bm[name]['sha256'],'stream once H member hash')
            data[name]=np.load(p,mmap_mode='r',allow_pickle=False)
            require(data[name].shape==shape and data[name].dtype==np.dtype(dtype),'exact mmap shape/dtype')
            result['pins'].append(rec)
        bank=SimpleNamespace(meta=bm,data=data,path=bp)
        score=path(card['output'])/'score';scores=read((score/'result.json').relative_to(ROOT));saved={}
        require(scores['card_sha256']==sha(path(CARD)) and scores['status']=='ADAPTIVE_SMALL_ROI_PATIENT_GROUPED_RESULT','already fully scored')
        for case in CASES:
            guard.check();rec=scores['saved'][case];p=score/rec['file']
            require(rec['file']==case+'_saved.npz' and p.stat().st_size<=4*1024**2 and sha(p,guard)==rec['sha256'],'saved scored archive identity')
            with zipfile.ZipFile(p) as z:
                require(sum(v.file_size for v in z.infolist())<=8*1024**2,'bounded saved copy')
            with np.load(p,allow_pickle=False) as z:
                saved[case]={key:z[key] for key in ('ids','panel','mask','y','pred_C','pred_C0','pred_M')}
            v=saved[case]
            require(v['ids'].tolist()==card['ids'][case] and v['panel'].tolist()==card['panel'] and v['mask'].shape==v['y'].shape==(36,256) and v['mask'].dtype==np.bool_,'saved IDs/panel/native shape')
            require(int(v['mask'].sum())==rec['observed'] and int((v['y'][v['mask']]==0).sum())==rec['measured_zeros'],'saved masks/zeros')
            require(np.isfinite(v['y'][v['mask']]).all() and (v['y'][v['mask']]>=0).all() and (v['y'][v['mask']]==np.floor(v['y'][v['mask']])).all(),'native saved truth')
            result['pins'].append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=rec['sha256']))
        for case in CASES:
            result['cases'][case]={}
            for arm,mode in [('C','paired_fe'),('C0','additive_fe')]:
                guard.check();fitpath=path(card['output'])/case/(arm+'_fit')/'fit_result.json';fit=read(fitpath.relative_to(ROOT))
                require(fit['status']=='QUALIFIED_RETURNED_MODEL','frozen qualified fit')
                result['pins'].append(record(fitpath,guard))
                for r in (fit['qualified_state'],fit['publication_receipt']):
                    p=path(r['path']);rec=record(p,guard);require(rec['sha256']==r['sha256'],'state/qualified publication pin');result['pins'].append(rec)
                state=M.load_state(path(fit['qualified_state']['path']));meta=state['meta']
                require(meta['bank_sha256']==BANK_SHA and Path(meta['bank']).resolve()==bp and meta['mode']==mode and meta['implementation_sha256']==MODULE_SHA,'state/bank/mode identity')
                result['cases'][case][arm]=mean_path(np,M,bank,state,saved,case,guard)
                risk=result['cases'][case][arm]['checks']['saved_MSE']
                require(abs(risk-scores['risks'][case][arm])<=1e-10,'same original scored risk')
                del state
        guard.check();result['status']='COMPLETE_FROZEN_OUTPUT_MEAN_PATH_DIAGNOSTIC'
    except BaseException as error:
        result.update(status='COMPUTATIONAL_INCOMPLETE_NO_SCIENTIFIC_RESULT',error=repr(error))
    result.update(seconds=time.monotonic()-guard.start,peak_private_bytes=guard.peak,minimum_OS_available_bytes=guard.minimum,
        budget=dict(total_seconds=180,private_bytes=int(1.5*GIB),OS_available_floor=2*GIB),
        persisted_arrays=0,root_graph_finish_required=True,full_goals='BOTH_ACTIVE_UNPROVEN',
        limitations=['Saved query truth used only for descriptive identity/decomposition, never calibrating an output.',
         'Gene-specific observed-row means exclude D1 masked row; frozen H transformations retain all36 rows.',
         'No gene/patient subsets, alternate outputs, new scores or coefficient/target/prediction arrays are written.',
         'Mean path order and cross terms are algebraic, not causal percentages or proof of correct biological capture.'])
    payload=json.dumps(finite(result),indent=2,allow_nan=False)
    require(len(payload.encode())<=2*1024**2,'bounded scalar receipt2MiB')
    with (out/'receipt.json').open('x',encoding='utf8') as f:
        f.write(payload+'\n')
    print(json.dumps({k:result[k] for k in ('status','seconds','peak_private_bytes','minimum_OS_available_bytes','source_sha256')},allow_nan=False))
    return 0 if result['status']=='COMPLETE_FROZEN_OUTPUT_MEAN_PATH_DIAGNOSTIC' else 2


if __name__=='__main__':
    raise SystemExit(main())
