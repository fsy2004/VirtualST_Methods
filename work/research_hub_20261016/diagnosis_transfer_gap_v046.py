"""Frozen T10 within/between-source versus held-transfer diagnostic.

Source authoring is not release. The exact-source CLI and root static approval
precede one diagnostic action. Existing state/H/fully-scored saved copies only;
no fit, prediction API, new model or numerical array publication.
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
HELPER=BASE+'diagnosis_mean_path_v046.py'
HELPER_SHA='fd8bcc405274ead804724fb0f7c1793c62b7bd2013b832934aeb192ccf0f8c85'
ADMISSION=BASE+'diagnosis_transfer_gap_admission_v046.json'
ATTEMPT='3cc89de19c0a2a5a67d0acb8aa0499e6200d29e4f1ec2be2b054b73fca61473d'
OUT='work/diagnosis_transfer_gap_v046/run01'


def frozen_helper():
    if hashlib.sha256((ROOT/HELPER).read_bytes()).hexdigest()!=HELPER_SHA:
        raise ValueError('immutable helper source')
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    from work.research_hub_20261016 import diagnosis_mean_path_v046 as D
    return D


def ratio(a,b):
    return float(a/b) if b else None


def patterns(np,response,y,mask):
    """Observed per-gene centering; sums normalized over all observed entries."""
    n=mask.sum(0);N=int(mask.sum())
    if not (n>0).all():
        raise ValueError('all256 genes must be supported')
    py=np.where(mask,response,0.).sum(0)/n
    yy=np.where(mask,y,0.).sum(0)/n
    pc=np.where(mask,response-py,0.)
    yc=np.where(mask,y-yy,0.)
    predvar=float(np.sum(pc*pc)/N)
    truthvar=float(np.sum(yc*yc)/N)
    cov=float(np.sum(pc*yc)/N)
    within=float(np.sum((pc-yc)**2)/N)
    if abs(within-(predvar+truthvar-2*cov))>1e-10:
        raise ValueError('centered variance/covariance identity')
    return dict(within_MSE=within,truth_within_variance=truthvar,response_within_variance=predvar,
        within_covariance=cov,within_correlation=ratio(cov,math.sqrt(predvar*truthvar)),
        within_MSE_over_truth_variance=ratio(within,truthvar),
        interpretation='Relative to descriptive donor-gene constant error, not a deployable competing model')


def diagnose(np,M,D,bank,state,saved,case,fitreport,guard):
    meta,a=M._validate_state(state);sources=[p for p in D.CASES if p!=case]
    D.require(meta['source_cases']==sources and meta['panel']==saved[case]['panel'].tolist(),'source order and whole panel')
    D.require(meta['whole_H_universe']=={p:saved[p]['ids'].tolist() for p in D.CASES},'whole108 IDs')
    D.require((a['supported_patient_counts']==2).all(),'allgenes two source donors')
    for j,p in enumerate(sources):
        D.require(meta['source_ids'][j]==saved[p]['ids'].tolist(),'source ordered IDs')
        D.require(meta['source_mask_sha256'][j]==M.array_sha(saved[p]['mask']) and meta['source_target_sha256'][j]==M.array_sha(saved[p]['y']),'already-scored source arrays match exact fitted identities')
    z={}
    for p in D.CASES:
        rows=[i for i,c in enumerate(bank.meta['cases']) if c==p];values=[]
        for row in rows:
            guard.check()
            values.append(M._embedding(bank,row,a,guard,qualification=True))
        embedding=(np.stack(values)-a['embedding_mean'])/a['embedding_scale']
        z[p]=M.features(embedding,meta['mode'])
        del values,embedding
    B=a['B'];alpha=a['alpha'];source_summary={};intercepts=[];ymeans=[];zmeans=[];gene_weights=[]
    within=0.;anchor=0.;raw_source=0.;clipped_source=0.
    for p in sources:
        guard.check();m=saved[p]['mask'];y=saved[p]['y'];ng=m.sum(0);Np=int(m.sum())
        D.require((ng>0).all(),'both donors support whole panel')
        ym=np.where(m,y,0.).sum(0)/ng
        zm=(z[p].T@m.astype(float)/ng[None,:]).T
        ai=ym-np.einsum('gd,dg->g',zm,B)
        raw=z[p]@B+alpha
        stat=patterns(np,raw,y,m)
        within+=.5*stat['within_MSE']
        contribution=float((ng/(2*Np))@((alpha-ai)**2))
        anchor+=contribution
        unclip=float(np.sum(np.where(m,(raw-y)**2,0.))/(2*Np))
        clip=float(np.sum(np.where(m,(np.maximum(raw,0.)-y)**2,0.))/(2*Np))
        raw_source+=unclip;clipped_source+=clip
        ymeans.append(ym);zmeans.append(zm);intercepts.append(ai);gene_weights.append(ng/Np)
        source_summary[p]=dict(observed_entries=Np,H_rows=36,patterns=stat,source_anchor_penalty_contribution=contribution,
            half_weighted_unclipped_R=unclip,half_weighted_clipped_R=clip,
            intercept_signed_gene_mean=float(ai.mean()),intercept_gene_RMS=float(np.sqrt(np.mean(ai*ai))),
            ng_over_Np_minus_one_over256_max=float(np.max(np.abs(ng/Np-1/256))))
    expected_alpha=np.mean(intercepts,axis=0)
    alpha_error=float(np.abs(expected_alpha-alpha).max())
    D.require(alpha_error<=1e-10,'sharedalpha equal sourceintercepts')
    ridge=float((.01/256)*np.sum(B*B))
    J=within+ridge
    D.require(abs(J-fitreport['J'])<=1e-10,'within+ridge matches original J')
    D.require(abs(raw_source-(within+anchor))<=1e-10,'source sharedanchor risk partition')
    D.require(abs(raw_source-fitreport['native_unclipped_source_risk'])<=1e-10,'original source raw risk')
    D.require(abs(clipped_source-fitreport['R'])<=1e-10,'original source clippedR')
    dy=ymeans[1]-ymeans[0]
    dz=np.einsum('gd,dg->g',zmeans[1]-zmeans[0],B)
    wg=.5*(gene_weights[0]+gene_weights[1])
    D.require(abs(float(wg.sum())-1)<=1e-12,'fullpanel contrastweights')
    contrast_error=float(wg@((dy-dz)**2));zero_error=float(wg@(dy*dy))
    equal_mask=all(v['ng_over_Np_minus_one_over256_max']<=1e-15 for v in source_summary.values())
    D.require(equal_mask,'current equal sourcegene fraction required for quarteridentity')
    quarter=.25*float(np.mean((dy-dz)**2))
    D.require(abs(quarter-anchor)<=1e-10,'anchor=.25 fullgene contrast error')
    mean_y=float(wg@dy);mean_z=float(wg@dz)
    cov=float(wg@((dy-mean_y)*(dz-mean_z)))
    vy=float(wg@((dy-mean_y)**2));vz=float(wg@((dz-mean_z)**2))
    target=saved[case];qm=target['mask'];qy=target['y'];arm='C0' if meta['mode']=='additive_fe' else 'C'
    qraw=z[case]@B+alpha;qclip=np.maximum(qraw,0.);original=target['pred_'+arm]
    error=float(np.max(np.abs(qclip-original)))
    D.require(error<=1e-10,'reconstruct same existing held output')
    heldrisk=math.fsum((float(p)-float(y))**2 for p,y in zip(qclip[qm],qy[qm]))/int(qm.sum())
    oldrisk=math.fsum((float(p)-float(y))**2 for p,y in zip(original[qm],qy[qm]))/int(qm.sum())
    D.require(abs(heldrisk-oldrisk)<=1e-10,'same existing saved held risk')
    rawheld=patterns(np,qraw,qy,qm);clipheld=patterns(np,original,qy,qm)
    # Source pooled stats use the exact equal-patient native objective weights.
    source_patterns={key:sum(source_summary[p]['patterns'][key] for p in sources)/2 for key in ('within_MSE','truth_within_variance','response_within_variance','within_covariance')}
    source_patterns['within_MSE_over_truth_variance']=ratio(source_patterns['within_MSE'],source_patterns['truth_within_variance'])
    source_patterns['within_correlation']=ratio(source_patterns['within_covariance'],math.sqrt(source_patterns['truth_within_variance']*source_patterns['response_within_variance']))
    return dict(mode=meta['mode'],sources=source_summary,sharedalpha_checks=dict(max_alpha_identity_error=alpha_error,
            mean_intercept_gene_RMS=float(np.sqrt(np.mean(expected_alpha**2)))),
        source_objective=dict(within_centered_SSE=within,ridge=ridge,reconstructed_J=J,recorded_J=fitreport['J'],J_error=abs(J-fitreport['J']),
            omitted_sharedanchor_penalty=anchor,raw_R=raw_source,recorded_raw_R=fitreport['native_unclipped_source_risk'],
            within_plus_anchor_error=abs(raw_source-within-anchor),clipped_R=clipped_source,recorded_clipped_R=fitreport['R']),
        source_equal_patient_patterns=source_patterns,
        between_source_contrast=dict(direction=sources[1]+' minus '+sources[0],weighted_contrast_MSE=contrast_error,
            zero_response_contrast_MSE=zero_error,error_over_zero_response_error=ratio(contrast_error,zero_error),
            mean_true_contrast=mean_y,mean_reconstructed_response_contrast=mean_z,covariance=cov,
            correlation=ratio(cov,math.sqrt(vy*vz)),direction_agreement_all256=float(np.mean(np.sign(dy)==np.sign(dz))),
            zero_true_fraction=float(np.mean(dy==0)),zero_response_fraction=float(np.mean(dz==0)),
            quarter_mean_contrast_error=quarter,quarter_anchor_identity_error=abs(quarter-anchor),
            current_mask_equal_ng_over_Np_one_over256=equal_mask),
        held=dict(observed_entries=int(qm.sum()),H_rows=36,masked_rows=int((~qm.any(1)).sum()),
            raw_centered_patterns=rawheld,existing_clipped_centered_patterns=clipheld,
            existing_MSE=oldrisk,reconstructed_MSE=heldrisk,max_output_error=error),
        boundary='Source/held relative within-error ratios compare their own measured variances. Between-source contrasts and donorconstant errors are descriptive, not new fits/models. Algebraic partition does not identify causal capture/biological effects.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-sha',required=True);parser.add_argument('--admission-sha',required=True)
    args=parser.parse_args();D=frozen_helper()
    D.require(D.sha(Path(__file__))==args.source_sha and D.sha(D.path(ADMISSION))==args.admission_sha,'exact reviewedsource/admission')
    admission=D.read(ADMISSION)
    D.require(admission['dispatch_allowed'] and admission['attempt']['id']==ATTEMPT,'new diagnostic admission')
    graph=D.read('coordination/research_hub_20261016/scientific_loop/state.json')
    D.require((graph['owner'],graph['owner_epoch'])==('01a1972a-722c-7810-9c05-1981db8e0797',7) and graph['attempts'][ATTEMPT]['status']=='RESERVED','owner/current unused diagnostic')
    guard=D.Guard();out=D.path(OUT);out.mkdir(parents=True,exist_ok=False)
    result=dict(schema='d407.transfer_gap_diagnosis.v046',status='INCOMPLETE',source_sha256=args.source_sha,helper_sha256=HELPER_SHA,
        admission_sha256=args.admission_sha,original_RNA_reads=0,fit_calls=0,predict_API_calls=0,persisted_numerical_arrays=0,pins=[],cases={})
    try:
        guard.check()
        D.require(D.sha(D.path(D.MODULE),guard)==D.MODULE_SHA,'frozen scientific module')
        import numpy as np
        from work.research_hub_20261016 import d407_distribution_response_v045 as M
        D.require('torch' not in sys.modules,'no torch/encoder imports')
        for name in ('fit','_fit','predict','predict_Hfield','fit_transform','prepare_problem','gene_design','evaluate','save_state'):
            setattr(M,name,D.forbidden)
        M.H.fit=M.H.fit_once=M.H.predict=M.H.Bank=D.forbidden
        M.E.make_Hfield=M.make_Hfield=D.forbidden
        card=D.read(D.CARD);sources={p['path']:p for p in card['source_pins']}
        for module in (M,M.E,M.H):
            p=Path(module.__file__);rec=D.record(p,guard)
            D.require(rec['sha256']==sources[rec['path']]['sha256'],'frozen direct dependency');result['pins'].append(rec)
        D.require(card['cases']==list(D.CASES) and card['roi']==36 and card['seed']==405 and len(set(card['panel']))==256,'fixed scope')
        bp=D.path(card['precomputed_H_bank']['path']);bm=D.read(bp.relative_to(ROOT))
        D.require(D.sha(bp,guard)==D.BANK_SHA and bm['status']=='H_ONLY_BANK_SEALED' and bm['counts_read'] is False,'existing exact bank')
        D.require(bm['ids']==[s for c in D.CASES for s in card['ids'][c]] and bm['cases']==[c for c in D.CASES for s in card['ids'][c]],'bank roworder')
        result['pins'].extend([D.record(D.path(HELPER),guard),D.record(D.path(D.CARD),guard),D.record(bp,guard)])
        data={}
        for name,shape,dtype in [('tokens',(108,2,197,768),'float32'),('weights',(108,196),'float64')]:
            p=bp.parent/bm[name]['file'];D.require(p.parent==bp.parent,'local bank member')
            rec=D.record(p,guard);D.require(rec['sha256']==bm[name]['sha256'],'hash H member once streaming')
            data[name]=np.load(p,mmap_mode='r',allow_pickle=False)
            D.require(data[name].shape==shape and data[name].dtype==np.dtype(dtype),'exact mmap header');result['pins'].append(rec)
        bank=SimpleNamespace(meta=bm,data=data,path=bp)
        score=D.path(card['output'])/'score';scores=D.read((score/'result.json').relative_to(ROOT));saved={}
        D.require(scores['status']=='ADAPTIVE_SMALL_ROI_PATIENT_GROUPED_RESULT' and scores['card_sha256']==D.sha(D.path(D.CARD)),'fully scored prior output')
        for case in D.CASES:
            guard.check();rec=scores['saved'][case];p=score/rec['file']
            D.require(rec['file']==case+'_saved.npz' and p.stat().st_size<=4*1024**2 and D.sha(p,guard)==rec['sha256'],'saved copy bounded hash')
            with zipfile.ZipFile(p) as z:
                D.require(sum(v.file_size for v in z.infolist())<=8*1024**2,'bounded saved expansion')
            with np.load(p,allow_pickle=False) as z:
                saved[case]={k:z[k] for k in ('ids','panel','mask','y','pred_C','pred_C0')}
            v=saved[case];m=v['mask'];y=v['y']
            D.require(v['ids'].tolist()==card['ids'][case] and v['panel'].tolist()==card['panel'] and m.shape==y.shape==(36,256) and m.dtype==np.bool_,'saved IDs/panel/mask')
            D.require(int(m.sum())==rec['observed'] and int((y[m]==0).sum())==rec['measured_zeros'],'mask/zero inventory')
            D.require(np.isfinite(y[m]).all() and (y[m]>=0).all() and np.equal(y[m],np.floor(y[m])).all(),'native saved counts')
            result['pins'].append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=rec['sha256']))
        for case in D.CASES:
            result['cases'][case]={}
            for arm,mode in [('C','paired_fe'),('C0','additive_fe')]:
                guard.check();fp=D.path(card['output'])/case/(arm+'_fit')/'fit_result.json';fit=D.read(fp.relative_to(ROOT))
                D.require(fit['status']=='QUALIFIED_RETURNED_MODEL','existing qualifiedstate only');result['pins'].append(D.record(fp,guard))
                for r in (fit['qualified_state'],fit['publication_receipt']):
                    p=D.path(r['path']);rec=D.record(p,guard);D.require(rec['sha256']==r['sha256'],'frozenstate/publicationpins');result['pins'].append(rec)
                state=M.load_state(D.path(fit['qualified_state']['path']));meta=state['meta']
                D.require(meta['bank_sha256']==D.BANK_SHA and Path(meta['bank']).resolve()==bp and meta['mode']==mode and meta['implementation_sha256']==D.MODULE_SHA,'frozen statebankmode')
                row=diagnose(np,M,D,bank,state,saved,case,fit['report'],guard)
                D.require(abs(row['held']['existing_MSE']-scores['risks'][case][arm])<=1e-10,'same original heldscore')
                result['cases'][case][arm]=row
                del state
        guard.check();result['status']='COMPLETE_FROZEN_TRANSFER_GAP_DIAGNOSTIC'
    except BaseException as error:
        result.update(status='COMPUTATIONAL_INCOMPLETE_NO_SCIENTIFIC_RESULT',error=repr(error))
    result.update(seconds=time.monotonic()-guard.start,peak_private_bytes=guard.peak,minimum_OS_available_bytes=guard.minimum,
        budget=dict(seconds=180,private_bytes=int(1.5*D.GIB),OS_available_floor=2*D.GIB),root_graph_finish_required=True,full_goals='BOTH_ACTIVE_UNPROVEN',
        limitations=['Only frozen three-patient/ROI36/hash256 adaptive outputs; no independent confirmation.',
        'Frozen H transform uses all36 rows; response means/within losses use observed masks, including35 rows for D1.',
        'Within/between objective decomposition is algebraic; source/held variances differ and absolute loss alone does not establish transfer quality.',
        'No output, gene, patient or parameter selected for rescue; no scalar or coefficient calibration, fit or prediction API.',
        'Coefficient refitting prevents a pure causal interaction attribution from comparing C with C0.'])
    payload=json.dumps(D.finite(result),indent=2,allow_nan=False)
    D.require(len(payload.encode())<=2*1024**2,'scalar receipt2MiB')
    with (out/'receipt.json').open('x',encoding='utf8') as f:
        f.write(payload+'\n')
    print(json.dumps({k:result[k] for k in ('status','seconds','peak_private_bytes','minimum_OS_available_bytes','source_sha256')},allow_nan=False))
    return 0 if result['status']=='COMPLETE_FROZEN_TRANSFER_GAP_DIAGNOSTIC' else 2


if __name__=='__main__':
    raise SystemExit(main())
