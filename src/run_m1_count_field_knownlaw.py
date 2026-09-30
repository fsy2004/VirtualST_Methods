"""One prospective artificial common-field comparison; never opens real RNA."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from scipy.special import expit
from src.m1_count_field import CountFieldExample, fit_count_field, predict_count_field
from src.m1_count_controls import fit_control, predict_control, fit_direct, predict_direct

ROOT = Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def operator_bank(geometry, mass):
    m = np.asarray(mass) / np.sum(mass)
    pos = geometry[:, 0] >= 0
    if pos.all() or not pos.any():raise ValueError('Frozen contrast unavailable')
    contrast = m * pos / m[pos].sum() - m * (~pos) / m[~pos].sum()
    centered = geometry[:, 0] - m @ geometry[:, 0]
    gradient = m * centered / (m @ np.abs(centered))
    return np.vstack((contrast, gradient))


def molecular_reports(field, operators, mass):
    m = np.asarray(mass) / np.sum(mass)
    return np.r_[operators @ field, m @ ((field - m @ field) ** 2)]


def generate_patients(rng, regime, number, sites):
    """Fixed teacher formulas independent of candidate's tree/decoder."""
    result = []
    for patient in range(number):
        g = rng.uniform(-1, 1, (sites, 2))
        shift = rng.uniform(-.6, .6, 2)
        x = np.column_stack((np.tanh(2 * g[:, 0] + shift[0]),
                             np.tanh(g[:, 1] + shift[1])))
        mass = rng.uniform(.5, 2, sites)
        global_second = mass @ x[:, 1] / mass.sum()
        if regime == 'piecewise_morphology':
            probability = (.008 + .018 * expit(6 * x[:, 0])
                + .006 * expit(3 * global_second)
                + .014 * ((x[:, 0] > 0) & (x[:, 1] > .15)))
        elif regime == 'null_native_logit':
            probability = expit(-4 + 1.1 * x[:, 0] - .8 * x[:, 1])
        elif regime == 'adverse_high_frequency':
            probability = expit(-3.8 + 1.2 * np.sin(7 * x[:, 0]) + .7 * np.cos(7 * x[:, 1]))
        else:raise ValueError('Unknown frozen regime')
        library = (20 + 80 * (x[:, 0] < 0) + rng.integers(0, 61, sites)).astype(int)
        counts = rng.binomial(library, probability)
        operators = operator_bank(g, mass)
        example = CountFieldExample(x, g, mass, counts, library, operators)
        result.append((example, probability))
    return result


def fit_arm(examples, family, config, card):
    if family in ('conservative', 'conservative_native'):
        fitting = examples
        if family == 'conservative_native':
            fitting = [CountFieldExample(e.features,e.geometry,e.mass,e.counts,e.library,None) for e in examples]
        return fit_count_field(fitting,max_depth=config['max_depth'],
            detail_penalty=config['penalty'],maxiter=card['optimizer_maxiter'])
    if family == 'direct_reports':
        return fit_direct(examples,penalty=config['penalty'],card_id=card['card_id'])
    return fit_control(examples,family=family,max_depth=config.get('max_depth',4),
        penalty=config['penalty'],maxiter=card['optimizer_maxiter'],card_id=card['card_id'])


def predict_arm(model, family, example):
    if family in ('conservative','conservative_native'):
        field = predict_count_field(model,example.features,example.geometry,example.mass)
    elif family == 'direct_reports':
        linear = predict_direct(model,example.features,example.geometry,example.mass,example.operators)
        return np.r_[linear,np.nan], None
    else:
        field = predict_control(model,example.features,example.geometry,example.mass)
    if field.shape != example.counts.shape or not np.isfinite(field).all() or np.any(field<0) or np.any(field>1):
        raise RuntimeError('Invalid bounded native field')
    return molecular_reports(field,example.operators,example.mass), field


def main(card_argument):
    start=time.monotonic();proc=psutil.Process();before_cpu=sum(proc.cpu_times()[:2]);sampled=proc.memory_info().rss
    card_path=ROOT/card_argument;card=json.loads(card_path.read_text(encoding='utf-8-sig'))
    for name,expected in card['source_locks'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Source lock mismatch: '+name)
    directory=card_path.parent/'run01';directory.mkdir(exist_ok=True)
    with (directory/'invocation.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(card_sha256=sha(card_path),started_utc=utc(),attempt=1,new_real_RNA_read=False),stream,indent=2)
    completed_fits=0;rows=[];regimes={};arrays={}
    def guard():
        nonlocal sampled
        sampled=max(sampled,proc.memory_info().rss)
        if (time.monotonic()-start>card['wall_cap_seconds'] or sum(proc.cpu_times()[:2])-before_cpu>card['cpu_cap_seconds'] or sampled>card['memory_cap_bytes']):
            raise RuntimeError('Frozen resource cap exceeded')
    try:
        import torch
        torch.set_num_threads(1)
        rng=np.random.default_rng(card['seed']);nfit,ntune,ntest=card['patient_counts']
        for regime in card['regimes']:
            patients=generate_patients(rng,regime,nfit+ntune+ntest,card['native_sites'])
            for patient_index,(example,truth) in enumerate(patients):
                prefix=f'{regime}__p{patient_index}__'
                for name,value in [('truth',truth),('observed_counts',example.counts),('library',example.library),('features',example.features),('geometry',example.geometry),('mass',example.mass),('operators',example.operators)]:
                    arrays[prefix+name]=value
            fit=[p[0] for p in patients[:nfit]]
            regime_results={}
            for family,menu in card['families'].items():
                tuned=[];models=[]
                for config in menu:
                    guard();model=fit_arm(fit,family,config,card);completed_fits+=1
                    score=float(np.mean([np.mean((predict_arm(model,family,p[0])[0][:2]-p[0].operators@(p[0].counts/p[0].library))**2) for p in patients[nfit:nfit+ntune]]))
                    if not np.isfinite(score):raise RuntimeError('Invalid tuning loss')
                    metadata={k:v for k,v in model.items() if isinstance(v,(str,int,float,bool))}
                    tuned.append(dict(config=config,tuning_linear_mse=score,fit_metadata=metadata));models.append(model);guard()
                    print(json.dumps(dict(regime=regime,family=family,completed_fits=completed_fits)),flush=True)
                selected=min(range(len(tuned)),key=lambda i:(tuned[i]['tuning_linear_mse'],i))
                model=models[selected];family_rows=[]
                for key,value in model.items():
                    if isinstance(value,np.ndarray):arrays[f'{regime}__{family}__model__{key}']=value
                for patient_index in range(nfit+ntune,len(patients)):
                    example,truth=patients[patient_index]
                    pred,field=predict_arm(model,family,example)
                    truth_reports=molecular_reports(truth,example.operators,example.mass)
                    error=(pred-truth_reports)**2
                    native_mse=None
                    if field is not None:
                        m=example.mass/example.mass.sum();native_mse=float(m@((field-truth)**2))
                        arrays[f'{regime}__{family}__p{patient_index}__field']=field
                    row=dict(regime=regime,family=family,patient=patient_index,prediction=[None if not np.isfinite(v) else float(v) for v in pred],truth=truth_reports.tolist(),squared_errors=[None if not np.isfinite(v) else float(v) for v in error],native_mass_mse=native_mse)
                    rows.append(row);family_rows.append(row)
                    arrays[f'{regime}__p{patient_index}__truth']=truth
                    arrays[f'{regime}__p{patient_index}__observed_counts']=example.counts
                    arrays[f'{regime}__p{patient_index}__library']=example.library
                    arrays[f'{regime}__p{patient_index}__features']=example.features
                    arrays[f'{regime}__p{patient_index}__geometry']=example.geometry
                    arrays[f'{regime}__p{patient_index}__mass']=example.mass
                    arrays[f'{regime}__p{patient_index}__operators']=example.operators
                mse=[float(np.mean([r['squared_errors'][j] for r in family_rows])) if family_rows[0]['squared_errors'][j] is not None else None for j in range(3)]
                regime_results[family]=dict(selected_index=selected,selected_config=tuned[selected]['config'],tuning=tuned,patient_count=len(family_rows),report_mse=mse,primary_linear_mse=float(np.mean(mse[:2])),model_metadata={k:v for k,v in model.items() if isinstance(v,(str,int,float,bool))})
            regimes[regime]=regime_results
        supportive=regimes['piecewise_morphology'];candidate=supportive['conservative']['primary_linear_mse']
        competitors={name:r['primary_linear_mse'] for name,r in supportive.items() if name not in ('conservative','conservative_native')}
        signal=all(candidate<value for value in competitors.values())
        decision='S4_ARTIFICIAL_SIGNAL_ONLY_REAL_ENTRY_UNEVALUATED' if signal else 'STOP_ARTIFICIAL_STRONG_CONTROL_ABSORPTION'
        np.savez_compressed(directory/'native_arrays.npz',**arrays)
        with (directory/'report_rows.json').open('x',encoding='utf-8') as stream:json.dump(rows,stream,indent=2)
        if (directory/'native_arrays.npz').stat().st_size>card['ignored_array_cap_bytes']:
            raise RuntimeError('Frozen ignored-array cap exceeded')
        if (directory/'report_rows.json').stat().st_size>card['tracked_output_cap_bytes']:
            raise RuntimeError('Frozen tracked-row cap exceeded')
        guard()
        summary=dict(schema='virtualst.count_field_knownlaw.v1',decision=decision,card_sha256=sha(card_path),completed_fits=completed_fits,regimes=regimes,test_patient_rows=len(rows),test_report_values=len(rows)*3,unavailable_direct_variance_values=ntest*len(card['regimes']),array_file_sha256=sha(directory/'native_arrays.npz'),report_rows_sha256=sha(directory/'report_rows.json'),real_RNA_opened=False,no_tune_refit=True,seed=card['seed'],gate_controls=list(competitors),ablation_not_primary_gate='conservative_native; compare descriptively, no isolated report-loss attribution from different selected settings',evidence_scope='Artificial sparse conditional-count S4 only; generated noiseless fraction/heterogeneity truth is not biological measurement or new-patient calibration')
    except Exception as exc:
        summary=dict(schema='virtualst.count_field_knownlaw.v1',decision='COMPUTATIONAL_STOP_NOT_EVALUATED',card_sha256=sha(card_path),completed_fits=completed_fits,error=type(exc).__name__+': '+str(exc),real_RNA_opened=False)
        with (directory/'partial_report_rows.json').open('x',encoding='utf-8') as stream:json.dump(rows,stream,indent=2)
        if arrays:np.savez_compressed(directory/'partial_native_arrays.npz',**arrays)
    summary.update(finished_utc=utc(),internal_wall_seconds=time.monotonic()-start,cpu_seconds=sum(proc.cpu_times()[:2])-before_cpu,sampled_rss_max_bytes=sampled,continuous_peak_verified=False)
    with (directory/'summary.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,indent=2);stream.write('\n')
    print(json.dumps({k:summary[k] for k in ['decision','completed_fits','internal_wall_seconds','cpu_seconds','sampled_rss_max_bytes']}),flush=True)
    if summary['decision']=='COMPUTATIONAL_STOP_NOT_EVALUATED':raise SystemExit(1)


if __name__=='__main__':main(sys.argv[1])
