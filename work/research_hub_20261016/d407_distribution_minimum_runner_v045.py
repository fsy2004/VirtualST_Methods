"""Prospective V045 paired-distribution all3/all8 runner; import grants no run.

Twelve fresh distribution learners; fixed S/R/F ancestors and fresh mean wrappers.
All24 H-only seals precede once-only truth scoring. No completed candidate reuse.
"""
import argparse
import json
import math
import os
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
from work.research_hub_20261016.d407_execution_identity_v045 import identity
R=OLD.R
Q=OLD.Q
D=OLD.D
CASES=OLD.CASES
# Runtime binding only; immutable predecessor files are never rewritten.
R.identity=identity
MODULE='work.research_hub_20261016.d407_distribution_minimum_runner_v045'
METHOD='work.research_hub_20261016.d407_distribution_response_v045'
METHOD_SHA256='da7265dfca15bcc1047d7b900f96d7a34342dd64288473f7a6c0bee0f8ecd24b'
CONTRACT_SHA256='efc3a95a8649f0dbd1e089af4f05a00e551adb38999bbb015aa48f317e7cbac1'
MODES=dict(C='paired_fe',G='paired_pooled',P='gpoly_fe',C0='additive_fe',S='reference_scene_local',R='reference_count',F='reference_linear',M='mean')
NEW_IDS=('C','G','P','C0')
ROLES=dict(C='candidate',G='reference',P='reference',C0='removal',S='reference',R='reference',F='reference',M='reference')
REQUIRED_SOURCES={
    'd407_distribution_minimum_runner_v045.py','d407_distribution_response_v045.py','d407_encoded_Hfield_v045.py','d407_execution_identity_v045.py',
    'd407_program_minimum_runner_v044d.py','d407_native_program_v044d.py','d407_program_bounded_solver_v044d.py',
    'd407_scene_minimum_runner_v044c.py','d407_scene_transfer_v044c_r5.py','d407_scene_transfer_v044c_r4.py',
    'd407_scene_transfer_v044c_r3.py','d407_scene_transfer_v044c.py','d407_motif_minimum_runner_v044b.py',
    'd407_execution_identity_v044a.py','d407_count_native_v044a.py','d407_count_native_v043g.py',
    'd407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_whole_histology_v043d.py',
    'd407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py',
    'd406_worker_contract_v042.py'}
NEW_BOUND_MAX=dict(maximum_positive_relative_J_drop=1e-4,maximum_relative_normal_residual=1e-10,
                   accepted_steps=100,numerical_trials=12,seconds=240.,peak_private_bytes=3*1024**3)


def small_json(path,value):
    R.finite_json(value)
    R.require(len(json.dumps(value,allow_nan=False).encode('utf-8')) <= 2*1024**2,'original metadata2MiB guard')
    Q.atomic_json(path,value)


def checked(card):
    identity(card);R.check_sources(card['source_pins'])
    R.require(len({p['path'] for p in card['source_pins']})==len(card['source_pins']),'unique source pins')
    R.require(R.path(card['output']).is_relative_to(ROOT/'work'),'private work output only')
    R.require(card['status']=='ROOT_FROZEN_DISTRIBUTION_RESPONSE_V045' and card['root_execution_approved'] is True and card['variant']=='PAIRED_DISTRIBUTION_FIXED_EFFECTS_V045','fresh explicit distribution release')
    R.require(card['cases']==list(CASES) and card['roi']==36 and len(card['panel'])==256 and len(set(card['panel']))==256 and card['seed']==405,'same all3/ROI36/hash256/seed405')
    R.require([a['id'] for a in card['arms']]==list(MODES),'original eight-arm order')
    R.require({a['id']:a['config']['mode'] for a in card['arms']}==MODES and {a['id']:a['role'] for a in card['arms']}==ROLES,'complete candidate/generic/removal/reference identities')
    R.require(not card.get('completed_model_reuse'),'all12 distribution learners fresh')
    required={'work/research_hub_20261016/'+name for name in REQUIRED_SOURCES}
    required|={'tools/research_hub_20261016/scientific_loop_graph.py','work/research_hub_20261016/d407_whole_alternative_v045.md'}
    R.require(required <= {p['path'] for p in card['source_pins']},'complete pinned imported/model/identity closure')
    source=METHOD.replace('.','/')+'.py'
    R.require(any(p['path']==source and p['sha256']==METHOD_SHA256 for p in card['source_pins']),'independently checked exact model source')
    R.require(any(p['path']=='work/research_hub_20261016/d407_whole_alternative_v045.md' and p['sha256']==CONTRACT_SHA256 for p in card['source_pins']),'exact mathematical freeze')
    R.require(card['truth_audit']['path']=='work/research_hub_20261016/d405_fitting_payload_v039.json','same original native truth source')
    for case in CASES:
        R.require(card['folds'][case]['train']==[c for c in CASES if c!=case] and len(card['ids'][case])==36 and len(set(card['ids'][case]))==36,'complete heldpatient folds')
        R.pin(card['folds'][case]['packet'])
        for kind in ('scene_parents','count_parents','parents'):
            R.require(case in card[kind], 'all3 immutable reference ancestry: '+kind)
    R.require(0 < card['hard_seconds'] <= 3600 and card['fit_seconds']==300 and card['query_seconds']==30,'original worker300/query30 and total3600 maximum')
    for arm in card['arms']:
        if arm['id'] not in NEW_IDS:
            continue
        config=arm['config']
        R.require(arm['accepted_statuses']==['QUALIFIED'],'only qualified distribution models accepted')
        R.require(config.get('seed',405)==405 and config.get('solver_seconds',240.)==240. and config.get('probe_reserve_seconds',30.)==30. and config.get('max_steps',100)==100,'unchanged finite solver contract')
        R.require('state_path' not in config and 'parent' not in config,'runner owns fresh model publication path')
        bounds={b['path']:b for b in arm['diagnostic_bounds']}
        for field,maximum in NEW_BOUND_MAX.items():
            R.require(field in bounds and bounds[field].get('max',math.inf)<=maximum,'mandatory qualification bound '+field)
        R.require(bounds.get('minimum_OS_available_bytes',{}).get('min',-1)>=2*1024**3,'OS2GiB qualification bound')


def qualified_new(report,arm):
    R.require(arm['id'] in NEW_IDS and report['status']=='QUALIFIED','new response qualified status')
    residual=report['relative_normal_residuals']
    R.require(len(residual)==256 and all(math.isfinite(r) and 0 <= r <= 1e-10 for r in residual),'all256 exact normal residuals')
    report['maximum_relative_normal_residual']=max(residual)
    R.require(report['completed_gene_solves']==256 and report['accepted_steps'] in (0,1) and report['numerical_trials']==1,'one complete dual transaction')
    probes=report['probes']
    R.require(len(probes)==12 and [p['k'] for p in probes]==list(range(12)),'all12 original probes')
    for probe in probes:
        R.require(probe['step']==256*2.**(-probe['k']) and math.isfinite(probe['J']) and math.isfinite(probe['R']),'unnormalized panel*gJ probes retained')
        R.require(math.isclose(probe['relative_drop'],(report['J']-probe['J'])/max(1.,abs(report['J'])),rel_tol=1e-12,abs_tol=1e-15),'relative same-J probe arithmetic')
    R.require(report['maximum_positive_relative_J_drop']<=1e-4 and max(0.,max(p['relative_drop'] for p in probes))<=1e-4,'original relative-J threshold')
    R.qualified(report,arm)


def _pin(path):
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=Q.sha(path))


def worker(spec_path,spec_sha):
    R.require(Q.sha(spec_path)==spec_sha,'worker ticket SHA')
    spec=R.read_json(spec_path)
    R.require(spec['parent_pid']==os.getppid(),'supervised owned child')
    identity(spec);R.check_sources(spec['source_pins'])
    R.require(any(p['path']==MODULE.replace('.','/')+'.py' and p['sha256']==Q.sha(Path(__file__)) for p in spec['source_pins']),'pinned exact current worker')
    R.require(time.monotonic()<spec['deadline'] and Q.host_available_bytes()>=2*Q.GIB,'worker live admission')
    import numpy as np
    from work.research_hub_20261016 import d407_distribution_response_v045 as M
    R.require(Q.sha(Path(M.__file__))==METHOD_SHA256 and M.CONTRACT_SHA256==CONTRACT_SHA256,'exact qualified model source')
    H=M.H;directory=spec_path.parent;case=spec['case'];arm=spec['arm']
    R.require(arm['id'] in MODES and arm['config']['mode']==MODES[arm['id']],'worker exact arm identity')
    config=dict(arm['config'],panel=spec['panel']);mode=config['mode'];new=arm['id'] in NEW_IDS
    if not new:
        from work.research_hub_20261016 import d407_count_native_v044a as G
        from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as S5
        F=G.F
    bank=R.read_json(Path(spec['bank']))
    def h(patient):
        return dict(case=patient,ids=tuple(spec['ids'][patient]),rows=[i for i,c in enumerate(bank['cases']) if c==patient],bank=spec['bank'])
    if spec['phase']=='fit':
        R.require(spec['train']==[c for c in CASES if c!=case],'closed heldpatient split')
        packet=R.load_npz(R.pin(spec['packet']))
        RNA={key for key in packet if key.endswith('_y') or key.endswith('_mask')}
        R.require(RNA=={c+suffix for c in spec['train'] for suffix in ('_y','_mask')} and packet['panel'].tolist()==spec['panel'],'ONLY fitting native counts/masks in packet')
        fields=[]
        for patient in spec['train']:
            field=h(patient)
            R.require(packet[patient+'_ids'].tolist()==list(field['ids']),'source RNA/H ID order')
            field.update(y=packet[patient+'_y'].copy(),mask=packet[patient+'_mask'].copy());fields.append(field)
        del packet
        if new:
            R.require(spec['deadline']-time.monotonic()>245.,'full240s learning/publication allowance and worker margin')
            config.update(solver_seconds=240.,probe_reserve_seconds=30.,max_steps=100,state_path=directory/'qualified_state.npz')
            state,report=M.fit(fields,config)
        elif mode=='reference_scene_local':
            state,report=OLD.reference_scene(fields,dict(config,parent=spec['parent']))
        elif mode=='reference_count':
            state,report=OLD.C.B.reference_count(fields,dict(config,parent=spec['parent']))
        elif mode=='reference_linear':
            state,report=G.reference_state(fields,dict(config,parent=spec['parent']))
        else:
            state,report=F.fit_mean(fields,config)
        R.finite_json(report)
        if state is None or report['status']!='QUALIFIED':
            small_json(directory/'fit_result.json',dict(status=report['status'],report=report,query_numeric_target_read=False));return 2
        if new:
            qualified_new(report,arm)
            publication=report['publication_evidence']
            archive=directory/'qualified_state.npz';receipt=Path(publication['receipt'])
            R.require(publication['status']=='QUALIFIED' and publication['published'] is True and Path(publication['archive'])==archive and receipt.parent==directory,'in-budget model publication receipt')
            R.require(Q.sha(archive)==publication['archive_sha256'],'published model SHA')
            small_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,qualified_state=_pin(archive),publication_receipt=_pin(receipt),query_numeric_target_read=False))
        else:
            R.qualified(report,arm)
            arrays=R.save_npz(directory/'state_arrays.npz',**state['arrays'])
            small_json(directory/'state_meta.json',state['meta'])
            small_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,arrays=arrays,meta_sha256=Q.sha(directory/'state_meta.json'),query_numeric_target_read=False))
    elif spec['phase']=='query':
        R.require(not ({'packet','train','truth_audit','y','mask'} & set(spec)),'query has no source RNA/truth packet')
        def nofit(*args,**kwargs):
            raise RuntimeError('saved query forbids fit/preparation/objective/source RNA access')
        for name in ('fit','_fit','fit_transform','prepare_problem','gene_design','evaluate'):
            setattr(M,name,nofit)
        H.fit=H.fit_once=nofit
        if not new:
            S5.fit=S5.optimize=S5.S.fit=S5.S.optimize=S5.S.prepare_training=S5.S.count_field=nofit
            G.fit=G.optimize=G.count_head=G.compile_bank=F.fit=F.fit_mean=nofit
        if new:
            archive=R.pin(spec['qualified_state']);receipt=R.pin(spec['publication_receipt'])
            R.require(archive.name=='qualified_state.npz' and archive.parent==receipt.parent and archive.parent==directory.parent/(arm['id']+'_fit'),'exact fresh saved state directory')
            state=M.load_state(archive)
            R.require(state['meta']['mode']==mode and state['meta']['panel']==spec['panel'],'saved arm and panel identity')
            prediction=M.predict(state,h(case),config)
        else:
            state=dict(arrays=R.load_npz(R.pin(spec['state_arrays'])),meta=R.read_json(R.pin(spec['state_meta'])))
            module=S5 if mode=='reference_scene_local' else G if mode=='reference_count' else F
            prediction=module.predict(state,h(case),config)
        R.require(prediction.shape==(36,256) and np.isfinite(prediction).all() and (prediction>=0).all(),'finite native H-only query')
        artifact=R.save_npz(directory/'prediction.npz',prediction=prediction,ids=np.asarray(spec['ids'][case]),panel=np.asarray(spec['panel']))
        small_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=arm['id'],card_sha256=spec['card_sha256'],artifact=artifact))
    else:
        raise ValueError('fit/query worker phase only')
    R.require(time.monotonic()<spec['deadline'],'worker300/query30 deadline')
    return 0


def execute(card):
    checked(card)
    out=R.path(card['output']);R.require(not out.exists(),'exclusive fresh all3/all8 output');out.mkdir(parents=True)
    deadline=time.monotonic()+card['hard_seconds'];phases=[]
    try:
        reuse=D.verify_bank_reuse(dict(card,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'))
        small_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fold=out/case;fold.mkdir()
            for arm in card['arms']:
                for phase in ('fit','query'):
                    identity(card);R.check_sources(card['source_pins'])
                    directory=fold/(arm['id']+'_'+phase);directory.mkdir()
                    end=min(deadline,time.monotonic()+card['fit_seconds' if phase=='fit' else 'query_seconds'])
                    R.require(end>time.monotonic() and Q.host_available_bytes()>=2*Q.GIB,'live phase admission')
                    spec={key:card[key] for key in ('owner','epoch','execution_identity','source_pins','ids','panel')}
                    spec.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=card['_sha'])
                    parent_key={'reference_scene_local':'scene_parents','reference_count':'count_parents','reference_linear':'parents'}.get(arm['config']['mode'])
                    if phase=='fit':
                        spec.update(train=card['folds'][case]['train'],packet=card['folds'][case]['packet'])
                        if parent_key:
                            spec['parent']=card[parent_key][case]
                    else:
                        fit=fold/(arm['id']+'_fit');result=R.read_json(fit/'fit_result.json')
                        R.require(result['status']=='QUALIFIED_RETURNED_MODEL','saved qualified fit before query')
                        if arm['id'] in NEW_IDS:
                            qualified_new(result['report'],arm)
                            spec.update(qualified_state=result['qualified_state'],publication_receipt=result['publication_receipt'])
                        else:
                            R.qualified(result['report'],arm)
                            spec.update(state_arrays=dict(path=(fit/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=result['arrays']['sha256']),state_meta=dict(path=(fit/'state_meta.json').relative_to(ROOT).as_posix(),sha256=result['meta_sha256']))
                    ticket=directory/'worker_spec.json';small_json(ticket,spec)
                    status=Q.supervise([sys.executable,'-B','-m',MODULE,'--worker',ticket.relative_to(ROOT).as_posix(),'--sha',Q.sha(ticket)],directory,end,3*Q.GIB,2*Q.GIB)
                    phases.append(dict(case=case,arm=arm['id'],phase=phase,**status))
                    R.require(status['status']=='CHILD_EXITED' and status['returncode']==0,'terminal phase failure stops opportunity; no retry')
        seals=R.collect_seals(card)
        R.require(len(seals)==24 and len(phases)==48,'all3/all8 complete before truth')
        small_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=card['_sha'],seals=seals))
        result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,fresh_distribution_learners=12,completed_model_reuse=False,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as error:
        result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(error),full_goals='BOTH_ACTIVE_UNPROVEN')
    small_json(out/'supervisor_terminal.json',result)
    return result


def score(card):
    checked(card)
    return R.score(card)


def recheck(output):
    return R.recheck(output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker');parser.add_argument('--sha',required=True);parser.add_argument('--card')
    parser.add_argument('--mode',choices=('run','score','recheck'),default='run');parser.add_argument('--output')
    args=parser.parse_args()
    if args.worker:
        return worker(R.path(args.worker),args.sha)
    if args.mode=='recheck':
        print(json.dumps(recheck(args.output),allow_nan=False));return 0
    path=R.path(args.card);R.require(Q.sha(path)==args.sha,'prospective card SHA')
    card=R.read_json(path);card['_sha']=args.sha
    result=execute(card) if args.mode=='run' else score(card)
    print(json.dumps(result,allow_nan=False))
    return 2 if result['status']=='TERMINAL_NO_SCORE' else 0


if __name__=='__main__':
    raise SystemExit(main())
