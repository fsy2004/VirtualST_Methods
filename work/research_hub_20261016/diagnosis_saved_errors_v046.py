"""One saved-score-only descriptive error audit. Never fit, predict or retune.

Only previously fully scored frozen NPZ copies are numerical inputs. Fixed whole
panel/patients; target-visible decompositions cannot be deployed or called noise
ceilings. Original RNA/H/weights/models/truth audit are never opened/imported.
"""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
BASE='work/research_hub_20261016/'
OUTPUT=BASE+'diagnosis_saved_errors_v046.json'
CASES=('A1','B1','D1')
CARDS={
 'distribution':'protocols/d407_distribution_minimum_v045.json',
 'scene':'protocols/d407_scene_transfer_minimum_v044c_r5.json',
 'programme':'protocols/d407_program_remaining_minimum_v045.json',
}
GIB=1024**3
START=time.monotonic()
PEAK_PRIVATE=0
MIN_AVAILABLE=2**64


class ResourceStop(RuntimeError):
    pass


def memory():
    global PEAK_PRIVATE,MIN_AVAILABLE
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    class P(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
    require(os.name=='nt','this audited resource gate is Windows only')
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    ps=ctypes.WinDLL('psapi',use_last_error=True)
    k.GetCurrentProcess.restype=ctypes.c_void_p
    k.GlobalMemoryStatusEx.argtypes=[ctypes.POINTER(M)]
    ps.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(P),ctypes.c_ulong]
    m=M();m.length=ctypes.sizeof(m)
    p=P();p.cb=ctypes.sizeof(p)
    require(k.GlobalMemoryStatusEx(ctypes.byref(m)) and ps.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(p),ctypes.sizeof(p)),'OS counters available')
    PEAK_PRIVATE=max(PEAK_PRIVATE,p.private)
    MIN_AVAILABLE=min(MIN_AVAILABLE,m.available)
    if m.available<2*GIB or p.private>GIB or time.monotonic()-START>180:
        raise ResourceStop('OS2GiB/private1GiB/180second diagnostic gate')
    return dict(available=m.available,private=p.private)


def require(value,message):
    if not value:
        raise ValueError(message)


def path(relative):
    p=(ROOT/relative).resolve()
    require(p.is_relative_to(ROOT),'sole repo')
    return p


def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):
            d.update(b)
    return d.hexdigest()


def metadata(relative):
    p=path(relative)
    require(p.suffix=='.json' and p.stat().st_size<=2*1024**2,'bounded JSON metadata')
    return json.loads(p.read_text(encoding='utf-8-sig'))


def signature(a):
    # Tiny saved score arrays only, no file/source reopening.
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def fsum(a):
    return math.fsum(float(v) for v in (a.flat if hasattr(a,'flat') else a))


def ratio(a,b):
    return a/b if b else None


def concentration(v):
    values=sorted((float(x) for x in v),reverse=True)
    total=math.fsum(values)
    return {str(percent)+'percent':dict(items=max(1,math.ceil(len(values)*percent/100)),share=ratio(math.fsum(values[:max(1,math.ceil(len(values)*percent/100))]),total)) for percent in (1,5,10)}


def stats(np,p,y,m):
    n=int(m.sum())
    counts=m.sum(0)
    require((counts>0).all(),'whole panel supported')
    e=np.where(m,p-y,0.)
    mean_e=e.sum(0)/counts
    mean_y=np.where(m,y,0.).sum(0)/counts
    mean_p=np.where(m,p,0.).sum(0)/counts
    ec=np.where(m,e-mean_e,0.)
    yc=np.where(m,y-mean_y,0.)
    pc=np.where(m,p-mean_p,0.)
    bias_gene=counts*mean_e**2/n
    centered_gene=(ec**2).sum(0)/n
    risk=fsum((float(a)-float(b))**2 for a,b in zip(p[m],y[m]))/n
    bias=fsum(bias_gene)
    center=fsum(centered_gene)
    require(math.isclose(risk,bias+center,rel_tol=1e-12,abs_tol=1e-12),'exact residual bias/centered partition')
    vy=fsum(yc**2)/n
    vp=fsum(pc**2)/n
    cov=fsum(yc*pc)/n
    bins={}
    sq=e**2
    for label,sel in [('0',y==0),('1',y==1),('2to4',(y>=2)&(y<=4)),('5to9',(y>=5)&(y<=9)),('10plus',y>=10)]:
        sel=sel&m
        s=fsum(sq[sel])
        bins[label]=dict(entries=int(sel.sum()),entry_share=float(sel.sum())/n,risk_contribution=s/n,SSE_share=ratio(s,risk*n))
    row_sse=sq.sum(1)
    row_truth=np.where(m,y,0.).sum(1)
    row_order=np.argsort(-row_truth,kind='stable')
    return dict(risk=risk,bias2=bias,centered_residual_variance=center,bias_share=ratio(bias,risk),
        truth_within_gene_variance=vy,prediction_within_gene_variance=vp,prediction_truth_within_variance_ratio=ratio(vp,vy),
        within_gene_covariance=cov,within_gene_correlation=ratio(cov,math.sqrt(vy*vp)),mean_prediction=float(mean_p.mean()),mean_truth=float(mean_y.mean()),
        count_bins=bins,row_error_concentration=concentration(row_sse),gene_error_concentration=concentration((sq.sum(0))),
        highest_truth_count_spots={str(k):dict(SSE_share=ratio(fsum(row_sse[row_order[:k]]),risk*n),truth_count_share=ratio(fsum(row_truth[row_order[:k]]),fsum(row_truth))) for k in (1,4,9)},
        gene_contributions=dict(risk=(bias_gene+centered_gene).tolist(),bias2=bias_gene.tolist(),centered_variance=centered_gene.tolist(),signed_mean_residual=mean_e.tolist()),
        spot_contributions=dict(risk=(row_sse/n).tolist(),truth_total=row_truth.tolist()))


def selected_training_fields(report):
    names=('status','J','R','selected_J','selected_R','accepted_steps','accepted_publications','maximum_relative_normal_residual','maximum_positive_relative_J_drop','maximum_J_probe_decrease','final_projected_gradient_J_infinity','seconds')
    value={k:report[k] for k in names if k in report}
    for name in ('certificate','qualification'):
        if isinstance(report.get(name),dict):
            value[name]={k:v for k,v in report[name].items() if k in names}
    return value


def audit():
    require(not path(OUTPUT).exists(),'exclusive once-only diagnostic output')
    out=dict(schema='d407.saved_error_diagnosis.v046',status='INCOMPLETE',source_sha256=sha(Path(__file__)),
        command='python -B work/research_hub_20261016/diagnosis_saved_errors_v046.py',execution_count=1,
        scope='DESCRIPTIVE_ALREADY_SCORED_SAVED_COPIES_ONLY_NO_RETUNING',original_data_reads=0,model_imports=0,
        fits=0,predictions=0,original_target_reopens=0,graph_admission=BASE+'diagnosis_error_admission_v046.json',datasets={},cross_family={},
        limitations=['One adaptive HER2ST cohort,3 source patients,ROI36/hash256 conditional panel; no independent confirmation.',
         'Bias decomposition is target-visible algebraic error location; neither noise ceiling nor causal capture/biology attribution.',
         'Centered residual combines within-patient pattern mismatch, stochastic measurement and other unexplained variation; cannot separate them.',
         'SSE concentration/top-rank summaries are fixed descriptive summaries across full panel, never selected models or gene subsets.',
         'No held-target scalar corrections, new predictor or model selection is constructed.'])
    try:
        memory()
        import numpy as np
        memory()
        anchors={}
        for family,cardpath in CARDS.items():
            card=metadata(cardpath)
            require(card['cases']==list(CASES) and card['roi']==36 and card['seed']==405 and len(card['panel'])==len(set(card['panel']))==256,'unchanged frozen patient/ROI/panel/seed')
            sd=path(card['output'])/'score'
            recorded=metadata((sd/'result.json').relative_to(ROOT).as_posix())
            require(recorded['status']=='ADAPTIVE_SMALL_ROI_PATIENT_GROUPED_RESULT' and recorded['card_sha256']==sha(path(cardpath)),'fully scored frozen card')
            fs=metadata((sd/'independent_fsum.json').relative_to(ROOT).as_posix())
            require(fs['status']=='SAVED_ONLY_FSUM_PASS','existing complete independent score')
            d=dict(card=cardpath,card_sha256=sha(path(cardpath)),output=card['output'],unit='raw_count_squared',panel_sha256=hashlib.sha256(json.dumps(card['panel'],separators=(',',':')).encode()).hexdigest(),patients={},saved_inventory=[],all_arm_fsum_verified=True)
            out['datasets'][family]=d
            for case in CASES:
                memory()
                saved=recorded['saved'][case]
                require(saved['file']==case+'_saved.npz','exact saved copy file')
                f=sd/saved['file']
                require(f.stat().st_size<=4*1024**2 and sha(f)==saved['sha256'],'saved bounded bytes/hash')
                with zipfile.ZipFile(f) as archive:
                    require(sum(x.file_size for x in archive.infolist())<=8*1024**2,'bounded decompressed score archive')
                with np.load(f,allow_pickle=False) as z:
                    y=z['y'];m=z['mask'];ids=z['ids'];panel=z['panel']
                    require(y.shape==m.shape==(36,256) and m.dtype==np.bool_ and ids.tolist()==card['ids'][case] and panel.tolist()==card['panel'],'saved native IDs/panel/mask shapes')
                    require(int(m.sum())==saved['observed'] and int((y[m]==0).sum())==saved['measured_zeros'],'saved observed zeros')
                    require(np.isfinite(y[m]).all() and (y[m]>=0).all() and np.equal(y[m],np.floor(y[m])).all(),'native nonnegative integer saved truth')
                    truth_signature={k:signature(v) for k,v in dict(y=y,mask=m,ids=ids,panel=panel).items()}
                    selected=('C','S','M','C0') if family!='scene' else ('C','G','M','C0')
                    pcase=dict(observed=int(m.sum()),masked_rows=np.where(~m.any(1))[0].tolist(),truth_signatures=truth_signature,arms={},all_arm_risks={})
                    d['patients'][case]=pcase
                    exactS='G' if family=='scene' else 'S'
                    # All arms checked against both recorded mean and existing saved-fsum.
                    for a in recorded['arms']:
                        aid=a['id'];p=z['pred_'+aid]
                        require(p.shape==y.shape and np.isfinite(p).all() and (p>=0).all(),'finite saved predictions')
                        risk=math.fsum((float(v)-float(t))**2 for v,t in zip(p[m],y[m]))/int(m.sum())
                        require(math.isclose(risk,recorded['risks'][case][aid],rel_tol=1e-12,abs_tol=1e-12) and math.isclose(risk,fs['risks'][case][aid],rel_tol=1e-12,abs_tol=1e-12),'saved scalar fsum matches')
                        pcase['all_arm_risks'][aid]=risk
                        if aid in selected:
                            pcase['arms'][aid]=stats(np,p,y,m)
                            pcase['arms'][aid]['prediction_array_sha256']=signature(p)
                    anchor=dict(truth=truth_signature,strongS=signature(z['pred_'+exactS]),M=signature(z['pred_M']))
                    if case not in anchors:
                        anchors[case]=anchor
                    else:
                        out['cross_family'][family+'_'+case]=dict(same_saved_truth_ids_panel_mask=anchor['truth']==anchors[case]['truth'],same_exactS_prediction_values=anchor['strongS']==anchors[case]['strongS'],same_M_prediction_values=anchor['M']==anchors[case]['M'])
                    for ref in ('M',exactS,'C0'):
                        a=pcase['arms']['C'];b=pcase['arms'][ref]
                        pcase.setdefault('candidate_excess_vs',{})[ref]={k:a[k]-b[k] for k in ('risk','bias2','centered_residual_variance')}
                    pcase['training_reports']={}
                    for aid in ('C','C0',exactS):
                        q=path(card['output'])/case/(aid+'_fit')/'fit_result.json'
                        if q.is_file() and q.stat().st_size<=2*1024**2:
                            fit=metadata(q.relative_to(ROOT).as_posix())
                            pcase['training_reports'][aid]=dict(path=q.relative_to(ROOT).as_posix(),sha256=sha(q),fields=selected_training_fields(fit.get('report',{})),caution='training R/J use source fitting units/normalization; not assumed directly comparable to held raw risk')
                        else:
                            pcase['training_reports'][aid]=dict(status='UNKNOWN_METADATA_UNAVAILABLE_NO_ORIGINAL_READ')
                    d['saved_inventory'].append(dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=saved['sha256'],hash_matches=True,arrays=list(z.files),all_observed_native_checks=True))
                del y,m,ids,panel,p
            armids=[a['id'] for a in recorded['arms']]
            means={aid:math.fsum(d['patients'][c]['all_arm_risks'][aid] for c in CASES)/3 for aid in armids}
            require(all(math.isclose(v,recorded['patient_mean_risks'][k],rel_tol=1e-12,abs_tol=1e-12) for k,v in means.items()),'prescribed equalpatient means')
            d['prescribed_patient_mean_risks']=means
            d['entry_pooled_risks']={aid:sum(d['patients'][c]['all_arm_risks'][aid]*d['patients'][c]['observed'] for c in CASES)/sum(d['patients'][c]['observed'] for c in CASES) for aid in armids}
            d['equal_patient_decomposition']={aid:{k:math.fsum(d['patients'][c]['arms'][aid][k] for c in CASES)/3 for k in ('risk','bias2','centered_residual_variance','truth_within_gene_variance','prediction_within_gene_variance')} for aid in d['patients']['A1']['arms']}
            d['all256gene_panel_order']=card['panel']
            exactS='G' if family=='scene' else 'S'
            d['patient_contributions_to_C_minus_S']={c:{k:(d['patients'][c]['arms']['C'][k]-d['patients'][c]['arms'][exactS][k])/3 for k in ('risk','bias2','centered_residual_variance')} for c in CASES}
            smean=means[exactS]
            d['20percent_goal_budget']=dict(reference=exactS,reference_patient_mean=smean,required_reduction=.2*smean,target_risk=.8*smean,
                reference_patient_risk_mass_share={c:d['patients'][c]['arms'][exactS]['risk']/(3*smean) for c in CASES},
                reference_bias_risk=math.fsum(d['patients'][c]['arms'][exactS]['bias2'] for c in CASES)/3,
                reference_centered_risk=math.fsum(d['patients'][c]['arms'][exactS]['centered_residual_variance'] for c in CASES)/3,
                interpretation='Target-visible error allocation only; removable/learnable fraction unknown')
        require(all(v['same_saved_truth_ids_panel_mask'] and v['same_exactS_prediction_values'] for v in out['cross_family'].values()),'common truth/S anchor comparability')
        memory()
        out['status']='COMPLETE_SAVED_ONLY_DIAGNOSTIC'
    except ResourceStop as error:
        out.update(status='RESOURCE_INCOMPLETE_SAVED_DIAGNOSTIC',error=repr(error))
    except BaseException as error:
        out.update(status='INCOMPLETE_SAVED_DIAGNOSTIC',error=repr(error))
    out.update(seconds=time.monotonic()-START,peak_private_bytes=PEAK_PRIVATE,minimum_OS_available_bytes=MIN_AVAILABLE,
               parameters=dict(fixed_patients=list(CASES),ROI=36,panel=256,seed=405,count_bins=['0','1','2to4','5to9','10plus']),
               root_graph_finish_required=True)
    text=json.dumps(out,indent=2,allow_nan=False)
    with path(OUTPUT).open('x',encoding='utf-8') as f:
        f.write(text+'\n')
    print(json.dumps({k:out[k] for k in ('status','seconds','peak_private_bytes','minimum_OS_available_bytes','source_sha256')},indent=2))
    return 0 if out['status']=='COMPLETE_SAVED_ONLY_DIAGNOSTIC' else 2


if __name__=='__main__':
    raise SystemExit(audit())
