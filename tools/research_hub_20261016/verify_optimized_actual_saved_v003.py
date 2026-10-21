"""Independent saved-only arithmetic for the ONE frozen 20261021 actualv002.

Standard library + NumPy only: no virtualst/model imports, factories, fitting,
or original H/RNA access. Refuses a running/nonterminal output. Preserves and
describes incomplete work without manufacturing scores or retrying any stage.
Authored during the job; execute only after the SAME job is terminal.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

CARD_SHA='46f47a1b1e271acca8f7ede146cc78424af7491d7e0a01c214578e51f3b5d67e'
ARMS=('optimized_inverse','full_F_native_direct','same_B_native_direct','independent_residual_eco')


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def identity(value):return sha256(canonical(value)).hexdigest()
def read(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>64*1024*1024:
        raise ValueError('Bounded regular saved JSON required: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def pin(path):
    path=Path(path);h=sha256();size=0
    if path.is_symlink() or not path.is_file():raise ValueError('Regular frozen artifact required')
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block);size+=len(block)
    return dict(path=str(path.resolve()),bytes=size,sha256=h.hexdigest())


def sealed(value):
    if value.get('complete') is not True or identity({k:v for k,v in value.items() if k!='identity'})!=value.get('identity'):
        raise ValueError('Saved seal incomplete or identity changed')


def array(root,record,shape,dtype,bound):
    name=record['path'];root=Path(root).resolve();path=root/name
    if type(name) is not str or Path(name).name!=name or path.resolve().parent!=root:
        raise ValueError('Saved array member escapes declared directory')
    if type(record['bytes']) is not int or not 0<record['bytes']<=bound+16384:
        raise ValueError('Saved array file exceeds frozen bound')
    actual=pin(path)
    if actual['bytes']!=record['bytes'] or actual['sha256']!=record['sha256']:
        raise ValueError('Saved array bytes/hash mismatch')
    value=np.load(path,mmap_mode='r',allow_pickle=False,max_header_size=16384)
    if value.shape!=tuple(shape) or value.dtype!=np.dtype(dtype) or value.nbytes>bound:
        raise ValueError('Saved array shape/dtype/size mismatch')
    return value


def compare_number(actual,expected,name):
    if actual is None or expected is None:
        if actual is not expected:raise ValueError('Unavailable comparison mismatch '+name)
    elif not math.isclose(float(actual),float(expected),rel_tol=2e-11,abs_tol=2e-10):
        raise ValueError('Independent saved arithmetic mismatch '+name)


def verify(repo,run,supervisor,card_path):
    if not supervisor.is_file():raise ValueError('SAME actual supervisor terminal record not present')
    if pin(card_path)['sha256']!=CARD_SHA:raise ValueError('This checker is bound to exact actualv002 card')
    card=read(card_path);sup=read(supervisor)
    terminal_keys={'pid','exit_code','elapsed_seconds','sampled_process_RSS_peak',
        'sample_interval_seconds','samples','termination_reason','scope'}
    if (set(sup)!=terminal_keys or type(sup.get('pid')) is not int or sup['pid']!=23800
            or type(sup.get('exit_code')) is not int
            or type(sup.get('elapsed_seconds')) not in (int,float)
            or not math.isfinite(sup['elapsed_seconds']) or sup['elapsed_seconds']<0
            or type(sup.get('samples')) is not int or sup['samples']<0
            or type(sup.get('sampled_process_RSS_peak')) is not int or sup['sampled_process_RSS_peak']<0
            or sup.get('sample_interval_seconds')!=.2
            or sup.get('termination_reason') not in (None,'PROCESS_RSS_CAP','WALL_CAP')):
        raise ValueError('Complete SAME supervisor TERMINAL record required; launch/progress is not terminal')
    invocation=read(repo/'manifests/native_response_optimized_local_actual_20261021_invocation_v002.json')
    if (run!=(repo/invocation['output']).resolve() or supervisor!=(repo/invocation['supervisor']).resolve()
            or card_path!=(repo/invocation['card']['path']).resolve()
            or invocation['child_pid']!=23800 or invocation['actual_invocations']!=1
            or invocation['child_create_time']!=1792573513.869058):
        raise ValueError('SAME original actual invocation paths/identity required')
    launch=read(supervisor.with_suffix('.launch.json'))
    if (launch.get('pid')!=23800 or launch.get('script')!=card['execution_scripts'][0]['path']
            or launch.get('plan')!=invocation['card']['path'] or launch.get('output')!=invocation['output']):
        raise ValueError('Original launch/card/output binding mismatch')
    for record in card['source_pins']+card['execution_scripts']:
        live=pin(repo/record['path'])
        if live['bytes']!=record['bytes'] or live['sha256']!=record['sha256']:
            raise ValueError('Frozen actual source/runtime changed: '+record['path'])
    progress=read(run/'progress.json') if (run/'progress.json').is_file() else None
    failures={}
    for relative in ('FAILED.json','study/FAILED.json'):
        if (run/relative).is_file():failures[relative]=read(run/relative)
    complete=(sup.get('exit_code')==0 and sup.get('termination_reason') is None
        and not failures and (run/'actual_result.json').is_file() and (run/'study/study_report.json').is_file())
    result=dict(schema='virtualst.optimized.actual_independent_saved_check.v003',
        recorded_utc=datetime.now(timezone.utc).isoformat(),card=pin(card_path),supervisor=sup,
        complete_study=complete,source_pins_matched=len(card['source_pins']),runtime_pins_matched=len(card['execution_scripts']),
        original_inputs_opened=0,model_imports=0,factories=0,fits=0,retries=0,
        same_original_invocation=True,independent_confirmation=False,final_mainline_selected=False)
    fit_reports={}
    for arm in ARMS:
        directory=run/'study'/'fits'/arm
        for leaf in ('fit_report.json','fit_report.uncommitted.json','FAILED.json'):
            if (directory/leaf).is_file():fit_reports[arm+'/'+leaf]=read(directory/leaf)
    result['fit_reports']=fit_reports
    if not complete:
        result.update(status='VERIFIED_TERMINAL_INCOMPLETE_NO_EFFICACY_SCORE',failures=failures,
            last_mutable_progress=progress,primary=None,
            explanation='Terminal incomplete work is preserved; no patient/arm is dropped, no partial efficacy score or refit.')
        return result
    actual=read(run/'actual_result.json');study=read(run/'study/study_report.json')
    if actual.get('complete') is not True or study.get('complete') is not True:
        raise ValueError('Completed terminal is missing complete study receipts')
    if actual['study_id']!=card['study_id'] or actual['source_commit']!=card['source_commit']:
        raise ValueError('Actual study/source identity mismatch')
    if (actual['source_pins']!=card['source_pins'] or actual['execution_scripts']!=card['execution_scripts']
            or study['source_pins']!=card['source_pins']):
        raise ValueError('Terminal source/runtime receipts differ from prospective pins')
    seal=read(run/'study/prediction_seal.json');truth=read(run/'study/truth_seal.json')
    sealed(seal);sealed(truth)
    if truth['prediction_seal']!=seal['identity']:raise ValueError('Truth/prediction seal ancestry mismatch')
    if (set(seal['cases'])!=set(card['held_case_ids']) or set(truth['truth'])!=set(card['held_case_ids'])
            or set(seal['predictions'])!=set(ARMS) or len(seal['gene_ids'])!=card['model_config']['panel_size']
            or len(set(seal['gene_ids']))!=len(seal['gene_ids'])):
        raise ValueError('Complete prospective patient/arm/panel roster mismatch')
    for key in ('B_case_ids','C_case_ids','held_case_ids'):
        if seal['plan'][key]!=card[key]:raise ValueError('Original study role mismatch '+key)
    for calls in (truth['truth_read_calls'],study['truth_read_calls'],actual['truth_read_calls']):
        if calls!={cid:1 for cid in card['held_case_ids']}:raise ValueError('Held truth callback count mismatch')
    events=study['resources']['events'];phases=[e['phase'] for e in events]
    if phases.count('ALL_ARM_HELD_PREDICTIONS_SEALED')!=1 or phases.count('ORIGINAL_TRUTH_ENTRY')!=4:
        raise ValueError('Complete prediction-seal/truth event ledger missing')
    if any(i<phases.index('ALL_ARM_HELD_PREDICTIONS_SEALED') for i,p in enumerate(phases) if p=='ORIGINAL_TRUTH_ENTRY'):
        raise ValueError('Original truth event precedes complete prediction seal')
    D=defaultdict(int);SSE={a:defaultdict(float) for a in ARMS}
    gene_sum={a:{} for a in ARMS};gene_n={};g=len(seal['gene_ids']);bound=card['limits']['max_array_bytes']
    for cid in card['held_case_ids']:
        case=seal['cases'][cid];entry=truth['truth'][cid];n=card['original_support_counts'][cid];patient=case['patient_id']
        if (len(case['support_ids'])!=n or len(set(case['support_ids']))!=n
                or entry['support_ids']!=case['support_ids'] or entry['gene_ids']!=seal['gene_ids']):
            raise ValueError('Original saved support/gene axes mismatch')
        Y=array(run/'study/truth',entry['Y'],(n,g),'float64',bound)
        M=array(run/'study/truth',entry['M'],(n,g),'bool',bound)
        mask=np.asarray(M);y=np.asarray(Y)
        if not np.array_equal(np.isnan(y),~mask):raise ValueError('Original saved NaN/missing semantics mismatch')
        observed=y[mask]
        if not np.isfinite(observed).all() or (observed<0).any() or not np.equal(observed,np.floor(observed)).all():
            raise ValueError('Original captured-count domain invalid')
        D[patient]+=int(mask.sum());gene_n.setdefault(patient,np.zeros(g,dtype=np.int64))[:] += mask.sum(axis=0)
        for arm in ARMS:
            if set(seal['predictions'][arm])!=set(card['held_case_ids']):raise ValueError('Incomplete prediction arm')
            prediction=seal['predictions'][arm][cid]
            if (prediction['support_ids']!=case['support_ids'] or prediction['gene_ids']!=seal['gene_ids']
                    or prediction['H_identity']!=case['H_identity']):raise ValueError('Prediction H/axes ancestry mismatch')
            P=array(run/'study/predictions',prediction['file'],(n,g),'float64',bound)
            p=np.asarray(P)
            if not np.isfinite(p).all() or (p<0).any():raise ValueError('Saved native means invalid')
            error=np.zeros_like(p);np.subtract(p,y,out=error,where=mask)
            square=error*error
            if not np.isfinite(square).all():raise FloatingPointError('Independent saved SSE overflow')
            SSE[arm][patient]+=float(np.sum(square,dtype=np.float64))
            gene_sum[arm].setdefault(patient,np.zeros(g,dtype=np.float64))[:] += error.sum(axis=0)
    if len(D)!=4 or any(d<=0 for d in D.values()):raise ValueError('All four conservative patient units required')
    risks={a:{p:SSE[a][p]/D[p] for p in sorted(D)} for a in ARMS}
    contrasts={}
    for arm in ARMS[1:]:
        per={p:None if risks[arm][p]==0 else 100*(risks[arm][p]-risks[ARMS[0]][p])/risks[arm][p] for p in sorted(D)}
        contrasts[arm]=dict(patient_relative_percent=per,mean_patient_relative_percent=None if any(v is None for v in per.values()) else math.fsum(per.values())/4)
    primary=contrasts[ARMS[1]]['mean_patient_relative_percent'];saved=read(run/'study/score.json')
    for a in ARMS:
        for p in D:compare_number(risks[a][p],saved['patient_raw_MSE'][a][p],a+'/'+p)
    if dict(D)!=saved['patient_D']:raise ValueError('Independent observed patient denominator mismatch')
    for a in ARMS[1:]:
        for p in D:compare_number(contrasts[a]['patient_relative_percent'][p],saved['contrasts'][a]['patient_relative_percent'][p],a+'/'+p+'/gain')
        compare_number(contrasts[a]['mean_patient_relative_percent'],saved['contrasts'][a]['mean_patient_relative_percent'],a+'/mean_gain')
    compare_number(primary,saved['primary_mean_patient_relative_percent'],'primary')
    for report in (actual['score'],study['score']):compare_number(primary,report['primary_mean_patient_relative_percent'],'receipt_primary')
    decomposition={a:{} for a in ARMS}
    for a in ARMS:
        for p,d in D.items():
            valid=gene_n[p]>0;bias=float(np.sum(gene_sum[a][p][valid]**2/gene_n[p][valid]))/d
            decomposition[a][p]=dict(raw=risks[a][p],gene_mean_error=bias,centered_error=risks[a][p]-bias)
            for key,value in decomposition[a][p].items():compare_number(value,saved['decomposition'][a][p][key],a+'/'+p+'/'+key)
    stage_count=sum(len(report['stages']) for report in study['fit_reports'].values())
    if set(study['fit_reports'])!=set(ARMS) or stage_count!=card['planned']['fit_stage_transactions_if_complete']:
        raise ValueError('All four finite fit schedules not complete')
    if any(report.get('complete') is not True or any(u['status']!='COMMITTED' for u in report['stages']) for report in study['fit_reports'].values()):
        raise ValueError('Incomplete fit stage in completed study')
    cfg=card['model_config']
    for arm,report in study['fit_reports'].items():
        direct=arm in ('full_F_native_direct','same_B_native_direct')
        mode='direct' if direct else 'inverse' if arm=='optimized_inverse' else 'residual_eco'
        B=sorted(card['B_case_ids']+(card['C_case_ids'] if arm=='full_F_native_direct' else []))
        C=[] if direct else card['C_case_ids']
        if report['mode']!=mode or report['B_case_ids']!=B or report['C_case_ids']!=C:
            raise ValueError('Independent learner role/mode mismatch '+arm)
        schedule=([('direct_warm',i) for i in range(cfg['warm_steps']+cfg['initializer_steps']+cfg['joint_steps'])]
            if direct else [('direct_warm',i) for i in range(cfg['warm_steps'])]
                +[('operator_initializer' if mode=='inverse' else 'eco_teacher_initializer',i) for i in range(cfg['initializer_steps'])]
                +[('native_joint',i) for i in range(cfg['joint_steps'])])
        if [(u.get('stage'),u.get('index')) for u in report['stages']]!=schedule:
            raise ValueError('Exact finite per-arm stage/index schedule mismatch '+arm)
    counts=actual['resources']['counts']
    if (counts.get('fit_entries')!=4 or counts.get('fit_predictors_returned')!=4
            or counts.get('optimizer_attempts')!=stage_count or counts.get('optimizer_commits')!=stage_count
            or counts.get('optimizer_rollbacks',0)!=0):
        raise ValueError('Complete independent learner/optimizer work counters mismatch')
    result.update(status='INDEPENDENT_SAVED_ONLY_VERIFIED',primary=primary,
        useful_minimum_pass=None if primary is None else primary>card['primary']['useful_minimum_percent'],
        target_pass=None if primary is None else primary>=card['primary']['target_percent'],patient_D=dict(D),
        patient_raw_MSE=risks,contrasts=contrasts,decomposition=decomposition,
        fit_stage_transactions=stage_count,resources=actual['resources'],actual_peaks=actual['peaks'],
        actual_elapsed_seconds=actual['elapsed_seconds'],actual_receipt=pin(run/'actual_result.json'),
        claim='One repeated adaptive HER2ST development study; no independent confirmation, causal/cell/fine-physical or absolute-molecule claim')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--run',required=True)
    p.add_argument('--supervisor',required=True);p.add_argument('--card',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();output=Path(a.output)
    if output.exists():raise FileExistsError('Exclusive independent verification receipt required')
    try:result=verify(Path(a.repo).resolve(),Path(a.run).resolve(),Path(a.supervisor).resolve(),Path(a.card).resolve())
    except BaseException as error:
        result=dict(schema='virtualst.optimized.actual_independent_saved_check.v003',status='CHECK_FAILED',
            error=dict(type=type(error).__name__,message=str(error)),original_inputs_opened=0,factories=0,fits=0)
        with output.open('xb') as f:f.write(canonical(result)+b'\n')
        raise
    with output.open('xb') as f:f.write(canonical(result)+b'\n')
    print(json.dumps({k:result.get(k) for k in ('status','complete_study','primary','useful_minimum_pass','fit_stage_transactions')},allow_nan=False),flush=True)


if __name__=='__main__':main()
