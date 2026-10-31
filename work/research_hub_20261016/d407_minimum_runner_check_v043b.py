"""Invented integrated runner boundary check; never loads real model/assay arrays."""
import json
import os
from pathlib import Path
import sys
import uuid
from work.research_hub_20261016 import d407_minimum_runner_v043b as R


def check():
    import numpy as np
    base = R.path(R.CONSTRUCTED) / ('check_' + uuid.uuid4().hex[:12])
    base.mkdir(parents=True)
    def rel(p): return p.relative_to(R.ROOT).as_posix()
    def rec(p): return dict(path=rel(p), sha256=R.Q.sha(p))
    def write(p, v): R.Q.atomic_json(p, v)
    module_path = base / 'invented_model.py'
    module_path.write_text('''import os
import numpy as np

def fit(train_fields, config):
    global FIT_WAS_CALLED
    FIT_WAS_CALLED = True
    assert len(train_fields) == 2
    assert all(set(f) == {'case','source','ids','x','raw_x','positions','y','mask'} for f in train_fields)
    assert all(f['mask'].dtype == np.bool_ for f in train_fields)
    return {'arrays': {'constant': np.array([config['value']], dtype=float)},
            'meta': {'fit_pid': os.getpid()}}, {'status': config.get('status','EXACT_CONSTRUCTED'), 'gradient': 0.0}

def predict(state, query_h, config):
    assert 'FIT_WAS_CALLED' not in globals(), 'fit memory leaked across fresh query'
    assert state['meta']['fit_pid'] != os.getpid()
    assert set(query_h) == {'case','ids','x','raw_x','positions'}
    try:
        fit(None, None)
    except RuntimeError:
        pass
    else:
        raise AssertionError('query fit poison missing')
    value = config.get('by_case',{}).get(query_h['case'], float(state['arrays']['constant'][0]))
    return np.full((len(query_h['ids']),2), value, dtype=float)
''', encoding='utf-8')
    module = rel(module_path).removesuffix('.py').replace('/', '.')
    source_paths = [Path(R.__file__), Path(R.Q.__file__), R.HERE / 'd406_worker_contract_v042.py', module_path]
    panel = ['invented_G1','invented_G2']
    folds = {}
    truth_cases = []
    for case in R.CASES:
        z = dict(mean=np.array([0.]), scale=np.array([1.]), panel=np.array(panel))
        for c in R.CASES:
            z.update({c+'_ids':np.array([c+'_one',c+'_two']), c+'_x':np.array([[0.,-1.,0.],[1.,1.,0.]]), c+'_positions':np.array([[0.,0.],[1.,0.]])})
            if c != case:
                z.update({c+'_y':np.array([[0.,2.],[4.,np.nan]]), c+'_mask':np.array([[True,True],[True,False]])})
        pp = base / (case + '_packet.npz')
        R.save_npz(pp, **z)
        train = [c for c in R.CASES if c != case]
        folds[case] = dict(train=train, normalization_fitting_cases=train, packet=rec(pp),
                           array_sha256={k:R.array_sha(z[k]) for k in ['panel','mean','scale',*[c+'_ids' for c in R.CASES]]})
        counts = base / (case+'_counts.npy'); observed = base / (case+'_observed.npy')
        np.save(counts, np.array([[0.,2.],[4.,987654321.]]))
        np.save(observed, np.array([[True,True],[True,False]]))
        meta = base / (case+'_truth_meta.json')
        write(meta, dict(support_ids=z[case+'_ids'].tolist(), gene_ids=panel))
        truth_cases.append(dict(case_id=case, converted_assay=dict(metadata=rec(meta), files=dict(counts=rec(counts),observed=rec(observed)))))
    audit = base / 'invented_truth_audit.json'
    write(audit, dict(cases=truth_cases))
    def arm(a, role, value, by_case=None):
        config = dict(value=value)
        if by_case: config['by_case'] = by_case
        return dict(id=a,module=module,role=role,config=config,accepted_statuses=['EXACT_CONSTRUCTED'],diagnostic_bounds=[dict(path='gradient',max=1e-12)])
    card = dict(status='CONSTRUCTED_ONLY',root_execution_approved=True,owner=R.OWNER,epoch=4,cases=list(R.CASES),
                seed=405,roi=2,panel=panel,sources={c:'invented_'+c for c in R.CASES},folds=folds,
                output=rel(base/'output'),truth_audit=rec(audit),source_pins=[rec(p) for p in source_paths],
                hard_seconds=90,fit_seconds=10,query_seconds=10,
                arms=[arm('C','candidate',1),arm('R','reference',2,dict(A1=0,B1=10,D1=4)),arm('S','reference',2,dict(A1=6,B1=2,D1=10))])
    cp = base / 'card.json'; write(cp,card)
    c = R.read_card(rel(cp),R.Q.sha(cp),True)
    # Exact held-target inventory rejection is checked at the production loader.
    poisoned = dict(card); poisoned['folds'] = dict(folds)
    pz = R.load_npz(R.path(folds['A1']['packet']['path'])); pz['A1_y'] = np.zeros((2,2))
    badp = base/'poison_packet.npz'; R.save_npz(badp,**pz)
    poisoned['folds']['A1'] = dict(folds['A1'],packet=rec(badp))
    try: R.packet(poisoned,'A1')
    except ValueError: pass
    else: raise AssertionError('held target poison accepted')
    for report in [dict(status='OPTIMIZATION_INCOMPLETE',gradient=0),dict(status='EXACT_CONSTRUCTED',gradient=float('nan')),dict(status='EXACT_CONSTRUCTED',gradient=1)]:
        try: R.qualified(report,card['arms'][0])
        except ValueError: pass
        else: raise AssertionError('unqualified fit accepted')
    reconstructed = R.packet(c, 'A1')
    assert np.array_equal(reconstructed['A1_raw_x'], np.array([[0.],[1.]]))
    failed = dict(c, output=rel(base/'incomplete_output'), arms=[dict(a, config=dict(a['config'], status='OPTIMIZATION_INCOMPLETE')) for a in c['arms']])
    failed_result = R.run(failed, True)
    assert failed_result['status'] == 'TERMINAL_NO_SCORE' and len(failed_result['phases']) == 1
    assert not (base/'incomplete_output'/'all_predictions_sealed.json').exists()
    assert not (base/'incomplete_output'/'score').exists()
    result = R.run(c,True)
    assert result['status'] == 'ALL_PREDICTIONS_SEALED_NO_TRUTH_READ', result
    assert not (base/'output'/'score').exists()
    pids = [p['owned_pid'] for p in result['phases']]
    assert len(pids) == len(set(pids)) == 18
    # Barrier fails before truth audit open: missing seal plus deliberately absent audit.
    barrier = base/'output'/'all_predictions_sealed.json'
    barrier_bytes = barrier.read_bytes()
    barrier.write_text('{}',encoding='utf-8')
    bad = dict(c,truth_audit=dict(path=rel(base/'DOES_NOT_EXIST.json'),sha256='0'*64))
    try: R.score(bad,True)
    except ValueError: pass
    else: raise AssertionError('incomplete seal entered truth phase')
    assert not (base/'output'/'score').exists()
    barrier.write_bytes(barrier_bytes)
    scored = R.score(c,True)
    for case in R.CASES:
        assert scored['saved'][case]['observed'] == 3 and scored['saved'][case]['measured_zeros'] == 1
    refs = ['R','S']
    stitched = sum(min(scored['risks'][case][a] for a in refs) for case in R.CASES)/3
    assert scored['patient_mean_risks'][scored['strongest_reference']] > stitched
    # Recheck must survive complete removal of all input/model entry points.
    R.importlib.import_module = lambda *a,**kw: (_ for _ in ()).throw(AssertionError('recheck imported model'))
    checked = R.recheck(card['output'])
    assert checked['status'] == 'SAVED_ONLY_FSUM_PASS'
    report = dict(status='CONSTRUCTED_INTEGRATED_BOUNDARY_PASS',scientific_evidence=False,real_arrays_read=False,
                  source_sha256=R.Q.sha(Path(R.__file__)),cases=3,arms=3,fresh_children=18,
                  checks=['held-target packet poison rejected','raw H reconstructed from scaler for nested re-fitting','incomplete fit stops before query/seal/score','fit/query independent processes',
                          'query fit poison and no train/target payload','finite qualification failure rejected',
                          'all3 all-arm seal barrier before truth','observed zeros retained/unobserved huge value excluded',
                          'strongest mean reference differs from case stitching','independent saved-only fsum no model imports'],
                  score=scored['patient_mean_risks'],gain=scored['gain'],output=card['output'])
    write(base/'check_result.json',report)
    print(json.dumps(report,allow_nan=False))
    return report


def identity_check():
    """Actual metadata only; verify V043 certificate without any array/fit call."""
    import copy
    certificate = R.ROOT / 'manifests/d407_worker_execution_identity_v043b.json'
    graph = R.ROOT / 'coordination/research_hub_20261016/scientific_loop'
    original = R.ROOT / 'manifests/d406_graph_owner_transfer_v042_v043.json'
    protected = [original, R.ROOT / 'work/research_hub_20261016/d406_worker_contract_v042.py',
                 Path(R.Q.__file__), graph/'events.jsonl', graph/'state.json']
    before = {str(p.relative_to(R.ROOT)):R.Q.sha(p) for p in protected}
    directory = R.path(R.CONSTRUCTED) / ('identity_' + uuid.uuid4().hex[:12])
    directory.mkdir(parents=True)
    engine = R.ROOT / 'tools/research_hub_20261016/scientific_loop_graph.py'
    card = dict(owner=R.OWNER,epoch=4,execution_identity=dict(path=certificate.relative_to(R.ROOT).as_posix(),sha256=R.Q.sha(certificate)),
                source_pins=[dict(path=engine.relative_to(R.ROOT).as_posix(),sha256=R.Q.sha(engine))])
    validated = R.identity(card)
    rejected=[]
    variants=[]
    bad=copy.deepcopy(card);bad['epoch']=3;variants.append(('stale_card_epoch',bad))
    bad=copy.deepcopy(card);bad['source_pins'][0]['sha256']='0'*64;variants.append(('engine_source_drift',bad))
    cert=json.loads(certificate.read_text(encoding='utf-8-sig'))
    for label,mutate in [('event_digest_corruption',lambda c:c['owner_transfer_event'].update(hash='0'*64)),
                         ('certificate_owner_mismatch',lambda c:c.update(owner='wrong_owner')),
                         ('receipt_pin_drift',lambda c:c['transfer_receipt'].update(sha256='0'*64))]:
        edited=copy.deepcopy(cert);mutate(edited)
        cp=directory/(label+'.json');R.Q.atomic_json(cp,edited)
        bad=copy.deepcopy(card);bad['execution_identity']=dict(path=cp.relative_to(R.ROOT).as_posix(),sha256=R.Q.sha(cp))
        variants.append((label,bad))
    for label,bad in variants:
        try:R.identity(bad)
        except ValueError:rejected.append(label)
        else:raise AssertionError('identity accepted '+label)
    after = {str(p.relative_to(R.ROOT)):R.Q.sha(p) for p in protected}
    assert before == after,'protected receipt/frozen source/journal changed during read-only identity check'
    result=dict(status='ACTUAL_V043_METADATA_IDENTITY_PASS',source_sha256=R.Q.sha(Path(R.__file__)),
                certificate=card['execution_identity'],validated=validated,rejected=rejected,protected_sha256=after,
                real_arrays_read=False,fit_calls=0,graph_writes=0,scientific_evidence=False)
    R.Q.atomic_json(directory/'identity_check_result.json',result)
    print(json.dumps(dict(result,output=directory.relative_to(R.ROOT).as_posix()),allow_nan=False))
    return result


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--identity-only',action='store_true');args=parser.parse_args()
    identity_check() if args.identity_only else check()
