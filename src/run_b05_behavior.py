"""Run registered constructed fixtures; never accepts real data or claims science."""
from pathlib import Path
from dataclasses import asdict
import argparse, datetime, hashlib, json, platform, subprocess, time
import numpy as np
from method_contract import audit_contract, fit_row_groups, validate_inference_payload
from n1_relations import RelationSpec, fit_patient_ridge, conditional_relation_moments
from n3_reporting import Region, Comparison, ReportPolicy, generate_report, evaluate_report, calibrate_ltt

ROOT = Path(__file__).resolve().parents[1]


def run(config):
    expected = {'run_id': 'B05_behavior_v1', 'data_kind': 'constructed_behavior_fixture',
                'seed': 0, 'n1_gammas': [0, 1, 100], 'n1_fit_call_cap': 5,
                'ltt_alpha': 0.1, 'ltt_delta': 0.05, 'wall_seconds_cap': 30}
    if config != expected:
        raise ValueError('This runner accepts only the registered finite fixture config; no real inputs')
    # No RNG is used. A seed is recorded to make that absence explicit.
    records = [dict(record_id='t'+str(i), source_accession='invented', source_patient='p'+str(i),
                    source_group='p'+str(i), section_id='s'+str(i), role='train',
                    identity_evidence='constructed identities only') for i in (1, 2)]
    contract = dict(records=records, artifacts=[dict(artifact_id='predictor', kind='train_fit',
                    fit_record_ids=['t1','t2'], dependencies=[], inference_inputs=['image_features'])],
                    prediction_artifact='predictor')
    patients = fit_row_groups(contract, 'predictor', ['t1','t1','t2','t2'])
    X = np.array([[-1.], [1.], [-1.], [1.]])
    y = np.array([-1., 1., 1., -1.])
    validate_inference_payload({'image_features': X})
    spec = RelationSpec(np.array([[0,1],[2,3]]), ['s1','s1','s2','s2'],
                        ['shared','shared'], np.ones((2,1)), np.array([True,True]))
    models = [fit_patient_ridge(X,y,patients,alpha=0,gamma=g) for g in config['n1_gammas']]
    expanded = np.column_stack((X, X[:,0]*np.array([1,1,-1,-1])))
    context = fit_patient_ridge(expanded,y,patients,alpha=0,gamma=1)
    moment = fit_patient_ridge(X,y,patients,alpha=.1,gamma=1,relation=spec,moment_strength=1)
    assert len(models)+2 == config['n1_fit_call_cap']
    anchor_predictions = [m.predict(X).tolist() for m in models]
    assert np.allclose(anchor_predictions, 0)
    assert np.allclose(context.predict(expanded), y)
    diag = conditional_relation_moments(y-models[1].predict(X),patients,spec)
    assert np.allclose(diag.moments[:,0,0], [-2,2])
    residual = np.array([1.,2.,4.])
    centered = np.mean((residual-residual.mean())**2)
    complete_pair = np.mean((residual[:,None]-residual[None,:])**2)
    assert np.isclose(complete_pair, 2*centered)

    regions = [Region('A',('a',)), Region('B',('b',)), Region('R',('r',))]
    comparisons = [Comparison('AR','A','R'),Comparison('BR','B','R')]
    areas = {'a':1.,'b':1.,'r':1.}
    assessments = []
    for threshold in (0.,.8):
        report = generate_report({'a':.9,'b':.7,'r':0},areas,regions,comparisons,
                 ReportPolicy('threshold:'+str(threshold),('AR','BR'),threshold),tau=.1,area_unit='fixture_area')
        assessments.append(evaluate_report(report,{'a':-.5,'b':.5,'r':0}))
    assert [a['fdp'] for a in assessments] == [.5,1.]
    assert assessments[0]['reported_support_area'] == 3 # shared reference counted once
    # Coarse truth is recomputed from the same atoms, not inherited from a child.
    hierarchy = [Region('A',('a',),'P'),Region('B',('b',),'P'),Region('P',('a','b')),Region('R',('r',))]
    coarse_comparisons = comparisons+[Comparison('PR','P','R')]
    coarse=[]
    for order in (('AR','BR'),('PR',)):
        report=generate_report({'a':2.,'b':2.,'r':0.},areas,hierarchy,coarse_comparisons,
                  ReportPolicy('order:'+','.join(order),order),tau=.5,area_unit='fixture_area')
        coarse.append(evaluate_report(report,{'a':-1.,'b':3.,'r':0.}))
    assert [a['fdp'] for a in coarse] == [.5,0.]
    assert coarse[0]['target_union_area']==coarse[1]['target_union_area']==2
    calibration=[]
    for k,m in ((8,1),(150,1),(150,2)):
        ids=tuple('policy'+str(j) for j in range(m))
        result=calibrate_ltt(np.zeros((k,m)),patient_ids=['invented'+str(i) for i in range(k)],
                strategy_ids=ids,preregistered_strategy_ids=ids,strategy_rank=ids,
                alpha=config['ltt_alpha'],delta=config['ltt_delta'],patients_iid=True,
                policies_fixed_before_calibration=True,calibration_disjoint_from_training=True)
        calibration.append(asdict(result))
    assert [x['selected_strategy_id'] for x in calibration]==[None,'policy0',None]
    return dict(scope='constructed computational checks only; no real patients, performance or novelty evidence',
        contract=audit_contract(contract), n1=dict(fit_calls=5,anchor_predictions=anchor_predictions,
        conditional_residual_moments=diag.moments.tolist(),context_predictions=context.predict(expanded).tolist(),
        moment_predictions=moment.predict(X).tolist(),mechanism_status=moment.mechanism_status,
        complete_pair_loss=complete_pair,twice_centered_loss=2*centered),
        n3=dict(nonmonotone_threshold_reports=assessments,coarsening_changes_estimand=coarse,
                direct_hoeffding_ltt=calibration))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing run; use a new work output path')
    started=time.monotonic()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    result=run(config)
    elapsed=time.monotonic()-started
    if elapsed>config['wall_seconds_cap']:
        raise RuntimeError('Fixture wall-time cap exceeded; no successful receipt emitted')
    sources=['method_contract.py','n1_relations.py','n3_reporting.py','run_b05_behavior.py']
    result.update(run_id=config['run_id'],status='behavior_checks_passed',
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        elapsed_seconds=elapsed,python=platform.python_version(),numpy=np.__version__,
        git_base_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={f'src/{p}':hashlib.sha256((ROOT/'src'/p).read_bytes()).hexdigest() for p in sources},
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),seed=config['seed'],random_draws=0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps({'status':result['status'],'output':str(args.output.resolve()),'elapsed_seconds':elapsed}))


if __name__=='__main__':
    main()
