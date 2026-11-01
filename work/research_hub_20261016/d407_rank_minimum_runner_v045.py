"""Prospective nine-arm rank response minimum; import is not execution release.

Twelve fresh source learners; three G0 views derived from C's sealed final bundle.
C/G0 share one charged query; all27 seals precede once-only saved-truth scoring.
"""
import argparse
import json
import math
import os
import re
import uuid
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_program_minimum_runner_v044d as OLD
from work.research_hub_20261016.d407_execution_identity_v046 import identity
R,Q,D,CASES=OLD.R,OLD.Q,OLD.D,OLD.CASES
R.identity=identity
MODULE='work.research_hub_20261016.d407_rank_minimum_runner_v045'
METHOD='work.research_hub_20261016.d407_rank_response_v045'
METHOD_SHA256='4898cddc5e9bcdafc8f3370f25f042dabca536fc2d6a14d7e1f7ceff677baa63'
KERNEL_SHA256='8a9d5271851339b2073b52abf75b2f1936c09e1da8df4a69fa621e81f531a028'
CONTRACT_SHA256='bd943b4673f88e93ce0e6d3b610e580d2f10a4c8b540381c0bd4fd14d5fee700'
MODES=dict(C='C',G='G',P='P',C0='C0',G0='G0',S='reference_scene_local',R='reference_count',F='reference_linear',M='mean')
ROLES={a:('candidate' if a == 'C' else 'reference') for a in MODES}
NEW_IDS=('C','G','P','C0');REMOVALS=('G','P','G0')
REQUIRED_SOURCES={
    'd407_rank_minimum_runner_v045.py','d407_rank_response_v045.py','d407_rank_kernel_v045.py','d407_kernel_response_v045.py',
    'd407_encoded_Hfield_v045.py','d407_execution_identity_v046.py','d407_program_minimum_runner_v044d.py',
    'd407_scene_minimum_runner_v044c.py','d407_scene_transfer_v044c_r5.py','d407_scene_transfer_v044c_r4.py',
    'd407_scene_transfer_v044c_r3.py','d407_scene_transfer_v044c.py','d407_motif_minimum_runner_v044b.py',
    'd407_execution_identity_v044a.py','d407_count_native_v044a.py','d407_count_native_v043g.py',
    'd407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_whole_histology_v043d.py',
    'd407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py'}


def small_json(path,value):
    R.finite_json(value)
    R.require(len(json.dumps(value,allow_nan=False).encode()) <= 2*1024**2,'bounded certificate metadata2MiB')
    Q.atomic_json(path,value)


def _pin(path):
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=Q.sha(path))


def _query_path(path):
    """Canonical private path; never follow an unknown symlink."""
    path=Path(path)
    return R.path(path.relative_to(ROOT).as_posix())


def _query_models(spec):
    aid=spec['arm']['id']
    return ('C','G0') if aid == 'C' else (aid,)


def _read_ownership(ticket_path,spec):
    ticket_path=_query_path(ticket_path);fold=ticket_path.parent.parent
    R.require(spec['arm']['id'] in MODES and ticket_path.name == 'worker_spec.json'
        and ticket_path.parent.name == spec['arm']['id']+'_query','exact owned query ticket path')
    origin=fold/('C_query' if spec['arm']['id'] == 'G0' else ticket_path.parent.name)
    marker=_query_path(origin/'query_ownership.json');owner=R.read_json(marker)
    source_ticket=_query_path(origin/'worker_spec.json');original=R.read_json(source_ticket)
    models=_query_models(original)
    expected=dict(schema='d407.query_ownership.v046',transaction=original['query_transaction'],
        card_sha256=original['card_sha256'],case=original['case'],joint_worker_arm=original['arm']['id'],
        ticket=_pin(source_ticket),directories={m:(fold/(m+'_query')).relative_to(ROOT).as_posix() for m in models})
    R.require(owner == expected and re.fullmatch('[0-9a-f]{32}',owner['transaction']) is not None,'exact query ownership/ticket')
    R.require(original['phase'] == spec['phase'] == 'query' and owner['case'] == spec['case']
        and owner['card_sha256'] == spec['card_sha256'],'query ownership case/card/phase')
    if spec['arm']['id'] == 'G0':
        R.require(owner['joint_worker_arm'] == 'C' and set(models) == {'C','G0'},'G0 retains joint C ownership')
    else:
        R.require(source_ticket == ticket_path and original == spec,'own query ticket only')
    for directory in owner['directories'].values():
        R.require(R.path(directory).is_dir(),'owned query directory present')
    return owner


def ownership_prepare(ticket_path,spec):
    """Parent-only preparation, AFTER ticket write, BEFORE a supervised child.

    Controller must create query directories exclusively. C owns C/G0 together;
    G0 readchecks retain C's original ownership. No fitting/model/data operations.
    """
    if spec['phase'] != 'query':
        return None
    ticket_path=_query_path(ticket_path)
    R.require(R.read_json(ticket_path) == spec,'written exact parent ticket')
    if spec['arm']['id'] == 'G0':
        return _read_ownership(ticket_path,spec)
    R.require(re.fullmatch('[0-9a-f]{32}',spec['query_transaction']) is not None,'fresh query transaction UUID')
    directories={m:(ticket_path.parent.parent/(m+'_query')).relative_to(ROOT).as_posix() for m in _query_models(spec)}
    for relative in directories.values():
        directory=R.path(relative)
        R.require(directory.is_dir(),'controller created exclusive query directory')
        R.require(all(p == ticket_path for p in directory.iterdir()),'unclaimed query directory must be empty except own ticket')
    owner=dict(schema='d407.query_ownership.v046',transaction=spec['query_transaction'],card_sha256=spec['card_sha256'],
        case=spec['case'],joint_worker_arm=spec['arm']['id'],ticket=_pin(ticket_path),directories=directories)
    marker=_query_path(ticket_path.parent/'query_ownership.json')
    with marker.open('x',encoding='utf-8') as stream:
        json.dump(owner,stream,sort_keys=True,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    return _read_ownership(ticket_path,spec)


def rollback_query(owner,error,models=None):
    """Revoke exact owned UUID receipts/seals only; retain arrays and unknowns.

    Builtin UUID is assigned inside the frozen kernel. Ownership comes from the
    parent's exclusive directory lease and exact filename/record path tuple,
    even when the child dies before returning M.predict's publication mapping.
    """
    if owner is None:
        return []
    revoked=[]
    for model,relative in owner['directories'].items():
        if models is not None and model not in models:
            continue
        try:
            directory=R.path(relative)
            if not directory.is_dir():
                continue
        except (ValueError,OSError):
            continue
        archive=directory/'model_prediction.npy'
        for marker in directory.iterdir():
            match=re.fullmatch(r'model_prediction\.npy\.([0-9a-f]{32})\.publication\.json',marker.name)
            if match is None or marker.is_symlink() or not marker.is_file():
                continue
            try:
                _query_path(marker)
                if marker.stat().st_size > 2*1024**2:
                    continue
                record=R.read_json(marker);tx=match.group(1)
                if not isinstance(record,dict):
                    continue
                if any(record.get(k) != v for k,v in dict(transaction=tx,archive=str(archive),
                    partial=str(directory/('model_prediction.npy.'+tx+'.partial')),receipt=str(marker)).items()):
                    continue
                record.update(status='INCOMPLETE',reason=repr(error),controller_query_ownership=owner)
                small_json(marker,record);revoked.append(marker.relative_to(ROOT).as_posix())
            except (ValueError,KeyError,TypeError,OSError):
                continue  # Malformed/unknown markers are preserved, never claimed.
        seal=directory/'prediction_seal.json'
        if seal.is_symlink() or not seal.is_file() or seal.stat().st_size > 2*1024**2:
            continue
        try:
            _query_path(seal)
            record=R.read_json(seal)
            if not isinstance(record,dict):
                continue
            if record.get('query_ownership') != owner or record.get('case') != owner['case'] or record.get('arm') != model:
                continue
            record.update(status='INCOMPLETE',reason=repr(error));small_json(seal,record)
            revoked.append(seal.relative_to(ROOT).as_posix())
        except (ValueError,KeyError,TypeError,OSError):
            continue
    return revoked


def supervise_phase(ticket_path,spec,deadline):
    """Parent authority shared by full runner and source-only resource driver."""
    R.require(deadline == spec['deadline'],'supervisor uses exact caller deadline')
    owner=ownership_prepare(ticket_path,spec)
    try:
        status=Q.supervise([sys.executable,'-B','-m',MODULE,'--worker',ticket_path.relative_to(ROOT).as_posix(),
            '--sha',Q.sha(ticket_path)],ticket_path.parent,deadline,3*Q.GIB,2*Q.GIB)
        R.require(status['status'] == 'CHILD_EXITED' and status['returncode'] == 0,'terminal phase failure stops opportunity; no retry')
        R.require(time.monotonic() < deadline,'parent terminal deadline including successful child exit')
        return status
    except BaseException as error:
        rollback_query(owner,error,('G0',) if spec['arm']['id'] == 'G0' else None)
        raise


def checked(card):
    R.require(card['execution_identity']['path'] == 'manifests/d407_worker_execution_identity_v046.json','fresh V046 execution certificate')
    identity(card);R.check_sources(card['source_pins'])
    R.require(len({p['path'] for p in card['source_pins']}) == len(card['source_pins']),'unique source pins')
    R.require(R.path(card['output']).is_relative_to(ROOT/'work'),'private work output only')
    R.require(card['status'] == 'ROOT_FROZEN_RANK_RESPONSE_V045' and card['root_execution_approved'] is True
        and card['variant'] == 'CLOSED_MASK_GROUP_RRR_SOURCE_LODO_V045','fresh explicit rank response release')
    R.require(card['cases'] == list(CASES) and card['roi'] == 36 and len(card['panel']) == len(set(card['panel'])) == 256 and card['seed'] == 405,'same all3/ROI36/hash256/seed405')
    R.require([a['id'] for a in card['arms']] == list(MODES) and {a['id']:a['config']['mode'] for a in card['arms']} == MODES,'nine fixed arm order/modes')
    R.require({a['id']:a['role'] for a in card['arms']} == ROLES and card['removal_arms'] == list(REMOVALS),'all eight primary references; separate removals')
    R.require(not card.get('completed_model_reuse'),'no prior completed candidate replay')
    required={'work/research_hub_20261016/'+n for n in REQUIRED_SOURCES}
    required|={'tools/research_hub_20261016/scientific_loop_graph.py','work/research_hub_20261016/d407_kernel_sharing_calibration_v045.md'}
    pins={p['path']:p['sha256'] for p in card['source_pins']}
    R.require(required <= set(pins),'complete strict reference/new CPU source closure')
    for file,sha in [('d407_rank_response_v045.py',METHOD_SHA256),('d407_rank_kernel_v045.py',KERNEL_SHA256),('d407_kernel_sharing_calibration_v045.md',CONTRACT_SHA256)]:
        R.require(pins['work/research_hub_20261016/'+file] == sha,'frozen rank source/math identity '+file)
    R.require(card['truth_audit']['path'] == 'work/research_hub_20261016/d405_fitting_payload_v039.json','original native truth audit')
    for case in CASES:
        R.require(card['folds'][case]['train'] == [c for c in CASES if c != case] and len(card['ids'][case]) == len(set(card['ids'][case])) == 36,'complete heldpatient folds')
        R.pin(card['folds'][case]['packet'])
        for key in ('scene_parents','count_parents','parents'):
            R.require(case in card[key],'all3 strict immutable references '+key)
    R.require(0 < card['hard_seconds'] <= 3600 and card['fit_seconds'] == 300 and card['query_seconds'] == 30,'whole3600/worker300/jointquery30')
    for arm in card['arms']:
        if arm['id'] not in NEW_IDS+('G0',):
            continue
        c=arm['config'];R.require(arm['accepted_statuses'] == ['QUALIFIED'],'only qualified rank models')
        R.require('state_path' not in c and 'parent' not in c,'runner owns fresh saved state paths')
        R.require(c.get('seed',405) == 405 and c.get('solver_seconds',240.) == 240. and c.get('probe_reserve_seconds',30.) == 30.
            and c.get('max_steps',100) == 100,'fixed source transaction resource contract')
        # No total-numerical-trials bound: closed operations have no iterative
        # trials and the inherited12 ceiling applies per commit, not per fit.
        bounds={b['path']:b for b in arm['diagnostic_bounds']}
        R.require('numerical_trials' not in bounds,'no inherited total12 trials mistake')
        for field,maxval in dict(seconds=240.,peak_private_bytes=3*1024**3,accepted_publications=100,maximum_trials_between_commits=12).items():
            R.require(field in bounds and bounds[field].get('max',math.inf) <= maxval,'mandatory bound '+field)
        R.require(bounds.get('minimum_OS_available_bytes',{}).get('min',-1) >= 2*1024**3,'OS2GiB diagnostic bound')


def qualified_certificate(cert,full_required=False):
    R.finite_json(cert)
    R.require(cert['status'] == 'QUALIFIED' and 0 <= cert['relative_gradient_norm'] <= 1e-4,'joint feasible gradient certificate')
    R.require(cert['gradient_coordinate'] in ('B','JOINT_CANONICAL_ALL_GROUP_F_Q'),'mode-aware qualification coordinates')
    if full_required or cert['gradient_coordinate'] == 'B':
        R.require(cert['gradient_coordinate'] == 'B' and cert['normal_residuals'] and max(cert['normal_residuals']) <= 1e-10,'full-rank own SPD certificate')
    probes=cert['probes'];R.require(len(probes) == 12 and [p['k'] for p in probes] == list(range(12)),'all12 qualification probes')
    for p in probes:
        R.require(p['step'] == 256*2.**(-p['k']) and math.isclose(p['relative_drop'],(cert['J']-p['J'])/max(1.,abs(cert['J'])),rel_tol=1e-12,abs_tol=1e-15),'joint unnormalized full-J probe arithmetic')
    R.require(max(0.,max(p['relative_drop'] for p in probes)) <= 1e-4 and cert['maximum_positive_relative_J_drop'] <= 1e-4,'all12 complete objective qualification')
    groups=cert['group_certificates'];R.require(groups and cert['global_absolute_discrepancy']/max(1.,abs(cert['J']),abs(cert['global_certificate'])) <= 1e-10,'summed closed global optimality')
    for g in groups:
        R.require(g['relative_discrepancy'] <= 1e-10 and g['absolute_discrepancy']/max(1.,abs(g['Jdirect']),abs(g['Jcertificate'])) <= 1e-10,'group closed optimum certificate')
        R.require(math.isclose(g['Jcertificate'],g['J0']-g['retained_energy'],rel_tol=1e-10,abs_tol=1e-10)
            and math.isclose(g['absolute_discrepancy'],abs(g['Jdirect']-g['Jcertificate']),rel_tol=1e-10,abs_tol=1e-10),'closed optimum direct/certificate terms')
        d=g['decomposition']
        R.require(all(d[k] <= 1e-10 for k in ('cholesky_relative','triangular_relative','singular_reconstruction_relative','left_orthogonality','right_orthogonality','reverse_triangular_relative','factor_triangular_relative')),'group factorization/triangular certificates')


def qualified_new(report,arm,meta=None):
    R.require(arm['id'] in NEW_IDS and report['status'] == 'QUALIFIED','fresh qualified rank fit')
    R.require(report['accepted_publications'] <= (20 if arm['id'] == 'C' else 19) and report['accepted_publications'] <= 100,'closed operator publication ledger')
    R.require(report['maximum_trials_between_commits'] <= 12 and report['numerical_trials'] == 0,'closed operation no optimizer trials')
    R.require(len(report['folds']) == 2 and all(len(f['risks']) == 9 for f in report['folds']),'all18 nominal donor risks')
    for fold in report['folds']:
        R.require(len(fold['train_cases']) == 1 and fold['held_case'] not in fold['train_cases'] and all(N > 0 for N in fold['denominators']),'fully source-local onepatient folds')
        for r in fold['risks']:
            R.require(math.isfinite(r['risk']) and r['risk'] >= 0 and r['denominator'] > 0,'native held SSE/Npanel risk')
            qualified_certificate(r['qualification'],arm['id'] in ('G','C0'))
    expected={arm['id'],'G0'} if arm['id'] == 'C' else {arm['id']}
    R.require(set(report['final_certificates']) == expected,'complete final model certificates')
    for model,cert in report['final_certificates'].items():
        qualified_certificate(cert,model in ('G','G0','C0'))
    if meta is not None:
        R.require(meta['mode'] == arm['id'] and meta['contract_sha256'] == CONTRACT_SHA256 and set(meta['models']) == expected,'actual final metadata mode/models')
        for model in expected:
            R.require(meta['models'][model]['qualification'] == report['final_certificates'][model],'saved actual own certificate')
    R.qualified(report,arm)


def _derived_g0(spec,directory,M):
    """Read C's existing own G0 receipt/certificate; no learner or H cache load."""
    started=time.monotonic();budget=M.Budget(240.,0.)
    cfit=R.read_json(R.pin(spec['C_fit_result']))
    R.require(cfit['status'] == 'QUALIFIED_RETURNED_MODEL','C fit complete before G0 derived wrapper')
    qualified_new(cfit['report'],spec['C_arm'])
    archive=R.pin(cfit['qualified_state']);pointer=R.pin(cfit['model_pointers']['G0']);own=R.read_json(pointer)
    record=cfit['model_records']['G0'];qualified_certificate(record['qualification'],True)
    R.require(own['status'] == 'QUALIFIED' and own['published'] is True and own['model_id'] == 'G0'
        and own['archive_sha256'] == Q.sha(archive) and own['operator_sha256'] == record['B_sha256']
        and own['anchor_sha256'] == record['alpha_sha256'] and own['qualification_sha256'] == record['qualification_sha256'],'independent existing G0 model seal')
    budget.check(True)
    report=dict(status='QUALIFIED',reuse='EXACT_C_FINAL_G0_VIEW_NO_FIT_NO_H_CACHE_JOB',source_learning_calls=0,
        accepted_publications=1,maximum_trials_between_commits=0,numerical_trials=0,certificate=record['qualification'],
        seconds=time.monotonic()-started,peak_private_bytes=budget.peak_private,minimum_OS_available_bytes=budget.minimum_available,
        charged_source_transaction=cfit['report']['publication'],source_transaction_seconds=cfit['report']['seconds'])
    R.qualified(report,spec['arm'])
    small_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,
        qualified_state=cfit['qualified_state'],model_pointer=cfit['model_pointers']['G0'],source_C_fit=spec['C_fit_result'],query_numeric_target_read=False))


def worker(spec_path,spec_sha):
    R.require(Q.sha(spec_path) == spec_sha,'worker ticket SHA');spec=R.read_json(spec_path)
    R.require(spec['execution_identity']['path'] == 'manifests/d407_worker_execution_identity_v046.json','fresh V046 worker certificate')
    R.require(spec['parent_pid'] == os.getppid(),'owned supervised child');identity(spec);R.check_sources(spec['source_pins'])
    R.require(any(p['path'] == 'work/research_hub_20261016/d407_execution_identity_v046.py'
        and p['sha256'] == Q.sha(Path(__file__).with_name('d407_execution_identity_v046.py')) for p in spec['source_pins']),'pinned fresh V046 identity source')
    R.require(any(p['path'] == MODULE.replace('.','/')+'.py' and p['sha256'] == Q.sha(Path(__file__)) for p in spec['source_pins']),'pinned exact worker')
    R.require(time.monotonic() < spec['deadline'] and Q.host_available_bytes() >= 2*Q.GIB,'live resource admission')
    import numpy as np
    from work.research_hub_20261016 import d407_rank_response_v045 as M
    R.require(Q.sha(Path(M.__file__)) == METHOD_SHA256 and Q.sha(Path(M.TK.__file__)) == KERNEL_SHA256
        and M.CONTRACT_SHA256 == CONTRACT_SHA256,'frozen independently checked CPU rank source')
    directory=spec_path.parent;case=spec['case'];arm=spec['arm'];aid=arm['id'];mode=arm['config']['mode']
    R.require(aid in MODES and mode == MODES[aid],'exact worker arm identity')
    config=dict(arm['config'],panel=spec['panel']);new=aid in NEW_IDS
    owner=_read_ownership(spec_path,spec) if spec['phase'] == 'query' else None
    if new and spec['phase'] == 'query':
        class CallerBudget(M.Budget):
            def __init__(self,seconds=240.,reserve=30.):
                super().__init__(seconds,reserve)
                self.deadline=min(self.deadline,spec['deadline'])
                self.learning_deadline=min(self.learning_deadline,self.deadline-reserve)
        M.Budget=CallerBudget
    if aid == 'G0' and spec['phase'] == 'fit':
        R.require(not ({'train','packet'} & set(spec)),'derived G0 no training packet')
        _derived_g0(spec,directory,M)
        R.require(time.monotonic() < spec['deadline'],'derived wrapper deadline');return 0
    if aid == 'G0' and spec['phase'] == 'query':
        try:
            R.require(not ({'train','packet','truth_audit','y','mask'} & set(spec)),'G0 saved-output validation only')
            seal=R.read_json(directory/'prediction_seal.json');artifact=directory/'prediction.npz'
            R.require(seal['status'] == 'H_ONLY_SEALED' and seal['case'] == case and seal['arm'] == 'G0'
                and seal['card_sha256'] == spec['card_sha256'] and seal['query_ownership'] == owner and Q.sha(artifact) == seal['artifact']['sha256'],'existing jointly charged G0 prediction seal')
            z=R.load_npz(artifact)
            R.require(z['ids'].tolist() == spec['ids'][case] and z['panel'].tolist() == spec['panel']
                and z['prediction'].shape == (36,256) and np.isfinite(z['prediction']).all() and (z['prediction'] >= 0).all(),'own G0 saved query identity')
            small_json(directory/'derived_query_check.json',dict(status='VERIFIED_EXISTING_JOINT_QUERY_NO_RECOMPUTATION',joint_case=case,
                joint_arm='C',prediction_sha256=Q.sha(artifact),query_kernel_calls=0))
            R.require(time.monotonic() < spec['deadline'],'G0 saved check deadline');return 0
        except BaseException as error:
            rollback_query(owner,error,('G0',));raise
    if not new:
        from work.research_hub_20261016 import d407_count_native_v044a as G
        from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as S5
        F=G.F
    bank=R.read_json(Path(spec['bank']))
    def h(patient):
        return dict(case=patient,ids=tuple(spec['ids'][patient]),rows=[i for i,c in enumerate(bank['cases']) if c == patient],bank=spec['bank'])
    if spec['phase'] == 'fit':
        R.require(spec['train'] == [c for c in CASES if c != case],'closed heldpatient boundary')
        packet=R.load_npz(R.pin(spec['packet']));RNA={k for k in packet if k.endswith('_y') or k.endswith('_mask')}
        R.require(RNA == {c+s for c in spec['train'] for s in ('_y','_mask')} and packet['panel'].tolist() == spec['panel'],'ONLY source native counts/masks')
        fields=[]
        for patient in spec['train']:
            field=h(patient);R.require(packet[patient+'_ids'].tolist() == list(field['ids']),'source RNA/H order')
            field.update(y=packet[patient+'_y'].copy(),mask=packet[patient+'_mask'].copy());fields.append(field)
        del packet
        if new:
            R.require(spec['deadline']-time.monotonic() > 245.,'full240 nested learning/publication allowance')
            config.update(state_path=directory/'qualified_bundle.npz',solver_seconds=240.,probe_reserve_seconds=30.,max_steps=100)
            state,report=M.fit(fields,config)
        elif mode == 'reference_scene_local':
            state,report=OLD.reference_scene(fields,dict(config,parent=spec['parent']))
        elif mode == 'reference_count':
            state,report=OLD.C.B.reference_count(fields,dict(config,parent=spec['parent']))
        elif mode == 'reference_linear':
            state,report=G.reference_state(fields,dict(config,parent=spec['parent']))
        else:
            state,report=F.fit_mean(fields,config)
        if state is None or report['status'] != 'QUALIFIED':
            small_json(directory/'fit_result.json',dict(status=report['status'],report=report,query_numeric_target_read=False));return 2
        if new:
            qualified_new(report,arm,state['meta']);publication=report['publication'];archive=directory/'qualified_bundle.npz'
            R.require(publication['status'] == 'QUALIFIED' and Path(publication['archive']) == archive
                and Q.sha(archive) == publication['archive_sha256'],'in-budget shared cache model publication')
            pointers={model:_pin(Path(path)) for model,path in publication['models'].items()}
            small_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,qualified_state=_pin(archive),
                model_pointers=pointers,model_records=state['meta']['models'],panel=spec['panel'],arm=aid,card_sha256=spec['card_sha256'],query_numeric_target_read=False))
        else:
            R.qualified(report,arm);arrays=R.save_npz(directory/'state_arrays.npz',**state['arrays']);small_json(directory/'state_meta.json',state['meta'])
            small_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,arrays=arrays,meta_sha256=Q.sha(directory/'state_meta.json'),query_numeric_target_read=False))
    elif spec['phase'] == 'query':
        R.require(not ({'packet','train','truth_audit','y','mask'} & set(spec)),'query no RNA/truth packet')
        def nofit(*args,**kwargs):
            raise RuntimeError('saved query forbids fitting/calibration/objectives/source RNA')
        for name in ('fit','prepare_fold','build_group_system','decompose_group','operator_from_decompositions','closed_rank_path','closed_ridge_path',
                     'qualify_operator','validate_path','select_label','final_fit','pack_state','_evaluate'):
            setattr(M,name,nofit)
        M.TK.preprocess=nofit;M.K.H.fit=M.K.H.fit_once=nofit
        publications={}
        try:
            if new:
                archive=R.pin(spec['qualified_state']);expected=directory.parent/(aid+'_fit')
                R.require(archive.parent == expected and archive.name == 'qualified_bundle.npz','fresh own saved state')
                for pin in spec['model_pointers'].values():
                    R.require(R.pin(pin).parent == expected,'own independent model pointers')
                ids=('C','G0') if aid == 'C' else (aid,)
                output_paths={model:directory.parent/(model+'_query')/'model_prediction.npy' for model in ids}
                result=M.predict(archive,h(case),dict(config,output_paths=output_paths))
                R.require(set(result['predictions']) == set(ids),'exact joint prediction inventory')
                publications=result['publication'];predictions=result['predictions']
            else:
                S5.fit=S5.optimize=S5.S.fit=S5.S.optimize=S5.S.prepare_training=S5.S.count_field=nofit
                G.fit=G.optimize=G.count_head=G.compile_bank=F.fit=F.fit_mean=nofit
                state=dict(arrays=R.load_npz(R.pin(spec['state_arrays'])),meta=R.read_json(R.pin(spec['state_meta'])))
                module=S5 if mode == 'reference_scene_local' else G if mode == 'reference_count' else F
                predictions={aid:module.predict(state,h(case),config)}
            for model,prediction in predictions.items():
                R.require(time.monotonic() < spec['deadline'],'joint query deadline BEFORE controller publication')
                R.require(prediction.shape == (36,256) and np.isfinite(prediction).all() and (prediction >= 0).all(),'finite native H-only prediction')
                dest=directory.parent/(model+'_query')
                artifact=R.save_npz(dest/'prediction.npz',prediction=prediction,ids=np.asarray(spec['ids'][case]),panel=np.asarray(spec['panel']))
                sealpath=dest/'prediction_seal.json'
                small_json(sealpath,dict(status='H_ONLY_SEALED',case=case,arm=model,card_sha256=spec['card_sha256'],artifact=artifact,
                    joint_worker_arm=aid,builtin_publication=publications.get(model),query_ownership=owner))
            R.require(time.monotonic() < spec['deadline'],'joint query30 INCLUDING all controller seals/hashes')
            R.require(time.monotonic() < spec['deadline'],'worker terminal query deadline');return 0
        except BaseException as error:
            rollback_query(owner,error)
            raise
    else:
        raise ValueError('fit/query phase only')
    R.require(time.monotonic() < spec['deadline'],'worker terminal deadline')
    return 0


def audit_inner_equivalence(fold):
    """Read source-only calibration receipts; no refit or extra H computation."""
    audits=[]
    for first,second in (('C','P'),('G','C0')):
        a=R.read_json(fold/(first+'_fit')/'fit_result.json')['report']
        b=R.read_json(fold/(second+'_fit')/'fit_result.json')['report']
        R.require(a['selection']['selected_label'] == b['selection']['selected_label'],'onepatient equivalent families select identical label')
        for x,y in zip(a['folds'],b['folds']):
            R.require(x['train_ids'] == y['train_ids'] and x['denominators'] == y['denominators']
                and x['preprocessing_sha256'] == y['preprocessing_sha256'],'same source-local representations and native weights')
            for u,v in zip(x['risks'],y['risks']):
                R.require(u['label'] == v['label'] and u['prediction_sha256'] == v['prediction_sha256']
                    and u['risk'] == v['risk'],'identical onepatient FE/pooled prediction arrays and curves')
        audits.append(dict(arms=[first,second],status='EXACT_INNER_CURVES_PREDICTION_HASHES_AND_LABELS_IDENTICAL',
            interpretation='onepatient CV does not identify FE superiority'))
    return audits


def collect_seals(card):
    seals=R.collect_seals(card)
    R.require(len(seals) == 27 and {(s['case'],s['arm']) for s in seals} == {(c,a) for c in CASES for a in MODES},'all27 distinct donor-arm seals')
    return seals


def execute(card):
    checked(card);out=R.path(card['output']);R.require(not out.exists(),'exclusive fresh all3/all9 output');out.mkdir(parents=True)
    deadline=time.monotonic()+card['hard_seconds'];phases=[];audits={}
    try:
        reuse=D.verify_bank_reuse(dict(card,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'))
        small_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fold=out/case;fold.mkdir()
            # C's single charged query owns BOTH predeclared output directories.
            for arm in card['arms']:
                for phase in ('fit','query'):
                    (fold/(arm['id']+'_'+phase)).mkdir()
            for arm in card['arms']:
                for phase in ('fit','query'):
                    identity(card);R.check_sources(card['source_pins'])
                    directory=fold/(arm['id']+'_'+phase)
                    end=min(deadline,time.monotonic()+card['fit_seconds' if phase == 'fit' else 'query_seconds'])
                    R.require(end > time.monotonic() and Q.host_available_bytes() >= 2*Q.GIB,'live bounded phase admission')
                    spec={k:card[k] for k in ('owner','epoch','execution_identity','source_pins','ids','panel')}
                    spec.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=card['_sha'])
                    aid=arm['id'];parent_key={'reference_scene_local':'scene_parents','reference_count':'count_parents','reference_linear':'parents'}.get(arm['config']['mode'])
                    if aid == 'G0':
                        cfit=fold/'C_fit'/'fit_result.json'
                        spec.update(C_fit_result=_pin(cfit),C_arm=card['arms'][0])
                    elif phase == 'fit':
                        spec.update(train=card['folds'][case]['train'],packet=card['folds'][case]['packet'])
                        if parent_key:
                            spec['parent']=card[parent_key][case]
                    else:
                        fitdir=fold/(aid+'_fit');result=R.read_json(fitdir/'fit_result.json')
                        R.require(result['status'] == 'QUALIFIED_RETURNED_MODEL','own qualified fit before saved query')
                        if aid in NEW_IDS:
                            qualified_new(result['report'],arm)
                            R.require(result['panel'] == card['panel'] and result['arm'] == aid and result['card_sha256'] == card['_sha'],'saved own fit arm/panel/card identity')
                            spec.update(qualified_state=result['qualified_state'],model_pointers=result['model_pointers'])
                        else:
                            R.qualified(result['report'],arm)
                            spec.update(state_arrays=dict(path=(fitdir/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=result['arrays']['sha256']),
                                state_meta=dict(path=(fitdir/'state_meta.json').relative_to(ROOT).as_posix(),sha256=result['meta_sha256']))
                    if phase == 'query' and aid != 'G0':
                        spec['query_transaction']=uuid.uuid4().hex
                    ticket=directory/'worker_spec.json';small_json(ticket,spec)
                    status=supervise_phase(ticket,spec,end)
                    phases.append(dict(case=case,arm=aid,phase=phase,**status))
                    R.require(status['status'] == 'CHILD_EXITED' and status['returncode'] == 0,'terminal phase failure stops opportunity; no retry')
            audits[case]=audit_inner_equivalence(fold)
        seals=collect_seals(card)
        R.require(len(phases) == 54 and time.monotonic() < deadline,'complete27 wrappers/54 phases insidewhole3600')
        small_json(out/'inner_equivalence_audit.json',dict(status='ALL3_EXACT_ONEPATIENT_EQUIVALENCE',cases=audits))
        small_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=card['_sha'],seals=seals))
        R.require(time.monotonic() < deadline,'global barrier within wholedeadline')
        result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,fresh_rank_source_learners=12,
            derived_G0_wrappers=3,fit_wrappers=27,joint_C_G0_query_calls=3,independent_query_calls=21,
            G0_saved_output_readchecks=3,sealed_predictions=27,completed_candidate_reuse=False,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as error:
        result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(error),full_goals='BOTH_ACTIVE_UNPROVEN')
    small_json(out/'supervisor_terminal.json',result)
    return result


def _mechanistic(result):
    risks=result['patient_mean_risks'];references=[a for a in MODES if a != 'C']
    R.require(result['strongest_reference'] in references,'strongest of all8 references')
    removals={a:risks['C'] < risks[a] for a in REMOVALS}
    return dict(primary_references=references,removal_arms=list(REMOVALS),candidate_below_removals=removals,
        primary_gain=result['gain'],at_least20percent=result['gain'] >= .2,
        minimum_goal_met=result['gain'] >= .2 and all(removals.values()),
        interpretation='mask-group rank response procedure; no nuclear-specific or identified biological rank claim',
        full_goals='BOTH_ACTIVE_UNPROVEN')


def score(card):
    checked(card)
    terminal=R.read_json(R.path(card['output'])/'supervisor_terminal.json')
    R.require(terminal['status'] == 'ALL_PREDICTIONS_SEALED_NO_TRUTH_READ' and terminal['sealed_predictions'] == 27,'complete successful controller before once-only truth access')
    collect_seals(card)
    result=R.score(card)  # exclusive score/ mkdir; original native mask endpoint
    summary=_mechanistic(result);small_json(R.path(card['output'])/'score'/'rank_mechanistic_readout.json',summary)
    return dict(result,rank_mechanistic_readout=summary)


def recheck(output):
    result=R.recheck(output)  # saved-only scalar fsum; no model refit/input reopen
    saved=R.read_json(R.path(output)/'score'/'result.json')
    summary=_mechanistic(saved)
    R.require(R.read_json(R.path(output)/'score'/'rank_mechanistic_readout.json') == summary,'saved-only rank/removal arithmetic')
    return dict(result,rank_mechanistic_readout=summary)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--sha',required=True)
    parser.add_argument('--card');parser.add_argument('--mode',choices=('run','score','recheck'),default='run');parser.add_argument('--output')
    args=parser.parse_args()
    if args.worker:
        return worker(R.path(args.worker),args.sha)
    if args.mode == 'recheck':
        print(json.dumps(recheck(args.output),allow_nan=False));return 0
    cardpath=R.path(args.card);R.require(Q.sha(cardpath) == args.sha,'prospective card SHA')
    card=R.read_json(cardpath);card['_sha']=args.sha
    result=execute(card) if args.mode == 'run' else score(card);print(json.dumps(result,allow_nan=False))
    return 2 if result['status'] == 'TERMINAL_NO_SCORE' else 0


if __name__ == '__main__':
    raise SystemExit(main())
