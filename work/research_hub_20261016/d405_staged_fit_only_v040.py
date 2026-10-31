"""DRAFT three-arm fitting-only qualification. No implicit/model/data execution.

ROOT freezes source closure, numeric adequacy rules and exact card/data pins
before --execute is permitted. This module is safe for --help and DRAFT reject.
No query prediction, held input/score, scientific ranking or automatic next run.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d405_fit_only_qualification_v039 as Q

DEFAULT_CARD='work/research_hub_20261016/d405_staged_fit_only_v040_DRAFT.json'
ARMS=('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES','FULL2314_ORIGINAL_RIDGE')
TRIO=('A1','B1','D1');FORBIDDEN=('C1','E1','F1','G2','H1');GIB=1024**3
PIN_SECTIONS=('source_pins','metadata_pins','solver_check_receipts','resource_evidence_pins')


def checked_sha(path,deadline):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while True:
            if time.monotonic()>=deadline:raise TimeoutError('original deadline during pin verification')
            chunk=f.read(1024**2)
            if not chunk:break
            h.update(chunk)
    return h.hexdigest()


def host_requirement(card,arm):
    """Proposal, NOT a measured two-front training upper bound."""
    p=card['budget']['postbinding_host_gate'];n=card['expected_native_nodes'];g=card['panel_gene_count']
    if p['old_single_front_increment_bytes']!=1921064960 or p['two_front_multiplier']<2:
        raise ValueError('do not borrow the old one-front host gate')
    image=p['old_single_front_increment_bytes']*p['two_front_multiplier']
    states=p['additional_state_slots']*p['state_slot_bytes']
    arrays=p['additional_native_float64_arrays']*n*g*8
    descriptor=2314*g*8+p['original14_upper_bytes'] if arm==ARMS[2] else 0
    required=image+states+arrays+p['solver_workspace_bytes']+p['unmeasured_reserve_bytes']+descriptor
    if p['additional_state_slots']<8 or p['state_slot_bytes']<128*1024**2 or p['additional_native_float64_arrays']<4 or p['unmeasured_reserve_bytes']<GIB:
        raise ValueError('explicit conservative extras/reserve omitted')
    return dict(required_free_bytes=required,two_front_image_increment_estimate=image,
        additional_state_bytes=states,additional_native_array_bytes=arrays,
        descriptor_artifact_extra_bytes=descriptor,solver_workspace_bytes=p['solver_workspace_bytes'],
        reserve_bytes=p['unmeasured_reserve_bytes'],resident_counts_masks_added_again_bytes=0,
        measured_bound=False,interpretation='conservative proposal; may fail actual admission; no reusable-RSS credit')


def validate_card(card,path,expected,deadline):
    # DRAFT rejection MUST precede all data/model imports and numeric pin reads.
    if card.get('status')!='ROOT_FROZEN_STAGED_FITTING_ONLY' or card.get('root_execution_approved') is not True:
        raise ValueError('DRAFT_NOT_RUN: ROOT has not frozen current sources/card/data/numeric rules')
    if Path.cwd().resolve()!=ROOT or Path(card['repository_root']).resolve()!=ROOT:raise ValueError('sole repository CWD')
    if not expected or checked_sha(path,deadline)!=expected:raise ValueError('exact expected card SHA required')
    review=card['root_review']
    if any(review.get(k) is not True for k in ('complete_source_closure_confirmed','numeric_adequacy_rules_complete',
            'work_opportunity_and_three_arm_scope_reviewed','actual_FP32_gate_checks_confirmed',
            'accepted_transaction_checkpoint_callback_confirmed','hardwall_budget_confirmed')):
        raise ValueError('ROOT pre-freeze scientific/numerical review incomplete')
    if card['source_checkpoint_dependency']['status']!='ROOT_INTEGRATED_CHECKED':
        raise ValueError('NOT_FREEZABLE: source accepted-GEM/native-outer callback and driver wiring missing')
    if not isinstance(review.get('source_commit'),str) or len(review['source_commit'])!=40:
        raise ValueError('ROOT source version required')
    if tuple(card['fitting_cases'])!=TRIO or tuple(card['forbidden_numeric_cases'])!=FORBIDDEN:
        raise ValueError('exact A1/B1/D1 only')
    if (card['expected_native_nodes'],card['expected_count_rows'],card['panel_gene_count'],card['expected_observed_native_entries'])!=(952,947,13538,12820486):
        raise ValueError('full native universe cannot shrink')
    b=card['budget']
    if any(type(b[k]) is not int or b[k]<=0 for k in ('global_hardwall_seconds','per_arm_hardwall_seconds')) or b['per_arm_hardwall_seconds']>b['global_hardwall_seconds'] or b['free_RAM_min_bytes']<5*GIB or b['free_GPU_min_bytes']<4*GIB:
        raise ValueError('ROOT-reviewed finite hardwalls and initial5/4GiB gates')
    if b['unit_batch']!=4 or b['checkpoint_tail'] is not True or b['device']!='cuda:0' or b['cuda_allocator_fraction']!=.6:
        raise ValueError('full197 FP32 cuda0 unit4 checkpoint policy')
    if tuple(a['id'] for a in card['arms'])!=ARMS or card['route_seeds']!=[405,406] or card['representation']!=8:
        raise ValueError('fixed shared route seeds and R8')
    if card['staged_spec']['teacher_route_seed']!=405 or card['staged_spec']['native_route_seed']!=406:
        raise ValueError('candidate and direct SAME initialized pair')
    if not card.get('no_automatic_retry') or not card.get('no_automatic_next_stage') or card['held_predictions']!=0 or card['query_predictions']!=0 or card['held_scores']!=0:
        raise ValueError('qualification scope violation')
    if not card.get('solver_check_receipts'):raise ValueError('ROOT must complete source-check receipts')
    for arm in ARMS:
        rules=card['numeric_rules'][arm]
        if not rules or any(not r.get('metric_path') or r.get('operator') not in ('<=','>=') or
            type(r.get('threshold')) not in (float,int) or not math.isfinite(r['threshold']) or not r.get('units') for r in rules):
            raise ValueError('ROOT must complete typed numeric adequacy rules for '+arm)
    roles=card['raw_role_reference']
    if tuple(roles['case_subset'])!=TRIO or tuple(roles['roles'])!=('local','context','weights','geometry','rgb'):
        raise ValueError('exact fitting raw-role reference scope')
    metadata={p['id']:p for p in card['metadata_pins']}
    for label in ('recovery','F_audit','panel'):
        if roles[label]!=dict(path=metadata[label]['path'],sha256=metadata[label]['sha256']):
            raise ValueError('raw-role reference differs from immutable metadata pin')
    names={p['path'] for p in card['source_pins']}
    required={str(Path(__file__).relative_to(ROOT)).replace('\\','/'),
        'work/research_hub_20261016/d405_fit_only_qualification_v039.py',
        'work/research_hub_20261016/d405_staged_native_v040.py',
        'work/research_hub_20261016/d405_full_descriptor_ridge_v040.py',
        'work/research_hub_20261016/d405_conditional_gate_solver_v040.py'}
    if not required<=names:raise ValueError('missing current driver/operator source pins')
    # Hash metadata/source first, then the explicitly frozen numeric byte closure;
    # no np/torch value decoder has been imported at this point.
    for section in PIN_SECTIONS:
        for pin in card[section]:
            source=Q.owned(pin['path'])
            if not source.is_file() or source.stat().st_size!=pin['bytes'] or checked_sha(source,deadline)!=pin['sha256']:
                raise ValueError('changed pin: '+pin['path'])
    # Reuse the existing immutable data pinset ONCE by reference, not a new
    # 1195-record raw-role copy in every qualification card. Recovery/provider
    # verifies each raw-role SHA at first read; count/original14 loaders keep
    # their own exact audit/admission validation before decoded value use.
    reference=card['data_pinset_reference'];source=Q.owned(reference['path'])
    if checked_sha(source,deadline)!=reference['sha256']:raise ValueError('changed canonical data pinset')
    data=Q.read_json(source)
    if tuple(reference['case_subset'])!=TRIO or reference['sections']!=['fitting_input_pins','original14_material_pins']:
        raise ValueError('data-pinset reference scope')
    if any(p.get('case_id') not in TRIO for p in data['fitting_input_pins']):raise ValueError('forbidden data pin')
    for section in reference['sections']:
        for pin in data[section]:
            path=Q.owned(pin['path'])
            if path.stat().st_size!=pin['bytes'] or checked_sha(path,deadline)!=pin['sha256']:
                raise ValueError('changed referenced data pin: '+pin['path'])
    ignore=(ROOT/'.gitignore').read_text(encoding='utf-8-sig')
    if '/work/' not in ignore or '*.pt' not in ignore:raise ValueError('private runtime arrays/weights must remain Git ignored')
    for arm in ARMS:host_requirement(card,arm)
    return expected


def specific_diagnostics(outcome,arm):
    """Typed per-operation accounting; never recursively mix residual units."""
    if arm==ARMS[2]:return dict(direct_ridge=outcome['receipt'],adequacy='ROOT_NUMERIC_RULES_PENDING_EVALUATION')
    p=outcome['profile_report'];t=outcome['teacher_report'];r=outcome['report']
    return dict(profile={k:p[k] for k in ('status','head_refit_attempts','head_refit_returned','head_refit_committed',
        'gradient_attempts','gradient_returned','final_partial_gradient_norm','final_projected_mapping_max','final_certificate')},
        conditional_teacher={k:t[k] for k in ('status','head_attempted','head_completed','head_committed',
            'upstream_attempted','upstream_completed','upstream_committed','conditional_head_committed',
            'final_front_projected_mapping_max') if k in t},
        native_retained_head=dict(blocks=len(r['blocks']),outputs=sum(b['stop']-b['begin'] for b in r['blocks']),
            observed_entries=sum(b['certificate']['observed_entries_sum'] for b in r['blocks']),
            guarded_gap_sum=sum(b['certificate']['numerator_sum'] for b in r['blocks']),
            reference_energy_sum=sum(b['certificate']['reference_energy_sum'] for b in r['blocks']),
            maximum_output_normalized=max(b['certificate']['maximum_output_normalized'] for b in r['blocks'])),
        adequacy='NOT_INFERRED_FROM_STEP_COUNTS_OR_COMPLETION')


def evaluate_numeric_rules(diagnostics,rules):
    results=[]
    for rule in rules:
        observed=diagnostics
        for key in rule['metric_path'].split('.'):
            observed=observed.get(key) if isinstance(observed,dict) else None
        finite=type(observed) in (float,int) and math.isfinite(observed)
        passed=finite and (observed<=rule['threshold'] if rule['operator']=='<=' else observed>=rule['threshold'])
        results.append(dict(rule,observed=observed,passed=passed))
    return dict(status='ROOT_FITTING_RULES_MET' if all(r['passed'] for r in results) else 'ROOT_FITTING_RULES_NOT_MET',
        rules=results,scientific_success=False)


def worker(args,card,card_sha,directory):
    # All source/metadata/data bytes were pinned before these heavy imports.
    import torch
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016 import d405_full_h_fit_v039 as F
    from work.research_hub_20261016 import d405_staged_native_v040 as S
    from work.research_hub_20261016 import d405_full_descriptor_ridge_v040 as R
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_full_panel_data_v039 import load_fitting_counts
    started=time.monotonic();phase='runtime';artifacts=[];last_pulse=[0.];arm=args._arm
    hard=args._deadline;soft=hard-card['budget']['failure_save_reserve_seconds']
    def memory():
        free,total=torch.cuda.mem_get_info(0)
        return dict(host=Q.host_memory(),GPU_free_bytes=free,GPU_total_bytes=total,
            GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    def pulse(status='RUNNING'):
        last_pulse[0]=time.monotonic()
        Q.atomic_json(directory/'progress.json',dict(status=status,phase=phase,arm=arm,owned_pid=os.getpid(),
            card_sha256=card_sha,elapsed_worker_seconds=time.monotonic()-started,memory=memory(),artifacts=artifacts),hard)
    def guard():
        if time.monotonic()>=soft:raise TimeoutError('original per-arm/global work deadline; no extension')
        if time.monotonic()-last_pulse[0]>=15:pulse()
    def stage(name):
        nonlocal phase
        phase=name;guard();pulse()
    def save(name,payload,limit):
        if time.monotonic()>=hard:raise TimeoutError('original hard deadline before artifact save')
        # torch tensor payload size checked BEFORE serialization; modest overhead
        # reserve does not authorize a new scientific run or postdeadline compute.
        def size(v):
            if isinstance(v,torch.Tensor):return v.numel()*v.element_size()
            if isinstance(v,dict):return sum(size(x) for x in v.values())
            if isinstance(v,(tuple,list)):return sum(size(x) for x in v)
            return 0
        if size(payload)+1024**2>limit:raise MemoryError('declared size-aware state cap')
        record=Q.tensor_save(directory/name,payload,torch)
        artifacts.append(record)
        if record['bytes']>limit:raise MemoryError('serialized artifact exceeds declared cap; preserved as failure evidence')
        pulse();return record
    try:
        if not sys.version.startswith(card['runtime']['python']) or str(torch.__version__)!=card['runtime']['torch_version']:raise ValueError('frozen runtime differs')
        if not torch.cuda.is_available():raise RuntimeError('cuda0 required; no fallback')
        torch.cuda.init();torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.6,0)
        torch.cuda.reset_peak_memory_stats(0);torch.set_num_threads(card['runtime']['torch_threads'])
        stage('initial_5GiB_RAM_4GiB_GPU_gate');m=memory()
        if m['host']['free_bytes']<card['budget']['free_RAM_min_bytes'] or m['GPU_free_bytes']<card['budget']['free_GPU_min_bytes']:raise MemoryError('initial resource admission failed')
        stage('original14_only');original,origin,original_receipt=load_original14()
        Q.atomic_json(directory/'original14_receipt.json',original_receipt,hard)
        metadata={p['id']:p for p in card['metadata_pins']};fields=[]
        stage('bind_exact_ADB_13538_no_held')
        for case in TRIO:
            guard()
            h=H.full_field_from_recovery(repository_root=ROOT,recovery_path=metadata['recovery']['path'],
                expected_recovery_sha256=metadata['recovery']['sha256'],F_audit_path=metadata['F_audit']['path'],
                expected_F_audit_sha256=metadata['F_audit']['sha256'],case_id=case,target_manifest=card['target_bank_manifest'])
            read=h.provider.read_rows
            def checked_read(start,stop,original_read=read):guard();return original_read(start,stop)
            h.provider.read_rows=checked_read
            fields.append(load_fitting_counts(h,case,allowed_training_cases=TRIO,panel_path=metadata['panel']['path'],
                expected_panel_sha256=metadata['panel']['sha256'],audit_path=metadata['F_audit']['path'],
                expected_audit_sha256=metadata['F_audit']['sha256'],repository_root=ROOT,authorization_id=card['qualification_id']))
        fields=tuple(fields);panel=fields[0].panel
        shape=(sum(len(t.h.support_ids) for t in fields),sum(int(t.observed.any(1).sum()) for t in fields),len(panel),sum(int(t.observed.sum()) for t in fields))
        if shape!=(952,947,13538,12820486):raise ValueError('full native input universe changed')
        contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),
            tuple(sorted(t.source_id for t in fields)),tuple(card['excluded_source_keys']),card['grouping_provenance']);contract.validate(fields)
        auxiliary,selection=Q.selection_A8(fields,panel,torch,gene_block=256)
        binding=dict(cases=list(TRIO),nodes=shape[0],count_rows=shape[1],genes=shape[2],entries=shape[3],
            signatures=[F.training_signature(t) for t in fields],auxiliary=list(auxiliary))
        Q.atomic_json(directory/'binding.json',binding,hard);Q.atomic_json(directory/'A8.json',selection,hard)
        stage('postbinding_conservative_TWO_front_resource_gate');need=host_requirement(card,arm);m=memory()
        need.update(actual_free_bytes=m['host']['free_bytes'],actual_GPU_free_bytes=m['GPU_free_bytes'],
            admitted=m['host']['free_bytes']>=need['required_free_bytes'] and m['GPU_free_bytes']>=card['budget']['free_GPU_min_bytes'])
        Q.atomic_json(directory/'resource_gate.json',need,hard)
        if not need['admitted']:raise MemoryError('two-front estimate+extras gate failed; no input reduction or retry')
        stage('shared_original_normalization_seed405')
        config=H.FullHConfig(representation=8,unit_batch=4,checkpoint_tail=True,tail_trainable=True,
            allow_constructed=False,context_policy='shared_tail',device='cuda:0',attention_backend='sdpa')
        shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405)
        shared_identity=dict(front_signature=shared['initial_front_signature'],route_seeds=[405,406],
            initial_work=shared['initial_work'],normalization_mean=H.tensor_hash(shared['front'].derived_mean),
            normalization_scale=H.tensor_hash(shared['front'].derived_scale))
        Q.atomic_json(directory/'shared_initial_identity.json',shared_identity,hard)
        stage(arm+'.fit')
        if arm==ARMS[2]:
            model=R.fit_full_descriptor_ridge(fields,contract,shared['front'],ridge=card['direct_ridge']['ridge'],
                position_mode='whole_field_relative_xy',gene_chunk=card['direct_ridge']['gene_chunk'])
            outcome=dict(receipt=model.receipt);state=model.state();reports=dict(direct_ridge=model.receipt,ancestry=model.ancestry)
            cap=card['artifact_caps']['full2314_state_bytes']
        else:
            spec=S.StagedSpec(**card['staged_spec'])
            outcome=S.fit_profiled_native(fields,contract,shared,auxiliary,mode=arm,spec=spec,guard=guard)
            state=outcome['state'];reports={k:outcome[k] for k in ('report','profile_report','teacher_report')}
            cap=card['artifact_caps']['staged_state_bytes']
        # Persist accepted RETURNED state; never manufacture a prediction array.
        phase='persist_returned_accepted_state_and_reports'
        record=save('accepted_prediction_state.pt',state,cap)
        report_record=save('fitting_reports.pt',reports,card['artifact_caps']['reports_bytes'])
        diagnostics=specific_diagnostics(outcome,arm)
        diagnostics['numeric_rule_evaluation']=evaluate_numeric_rules(diagnostics,card['numeric_rules'][arm])
        Q.atomic_json(directory/'diagnostics.json',diagnostics,hard)
        result=dict(status='FITTING_SOURCE_WORK_QUALIFICATION_RETURNED',arm=arm,owned_pid=os.getpid(),
            card_sha256=card_sha,binding=binding,A8=selection,shared_initial_identity=shared_identity,
            state=record,reports=report_record,diagnostics=diagnostics,resource_gate=need,memory=memory(),
            elapsed_worker_seconds=time.monotonic()-started,held_numeric_reads=0,query_predictions=0,held_predictions=0,held_scores=0,
            scientific_ranking='NONE',twenty_percent_adjudication='NOT_PERFORMED',
            adequacy='ROOT_RULES_AND_ACTUAL_CERTIFICATES_REQUIRED; finite completion is not adequate fitting',next_stage='NONE_AUTOMATIC')
        Q.atomic_json(directory/'result.json',result,hard);phase='TERMINAL';pulse('COMPLETED')
        return 0 if diagnostics['numeric_rule_evaluation']['status']=='ROOT_FITTING_RULES_MET' else 3
    except BaseException as exc:
        failure=dict(status='FAILED_NO_NEXT_ARM',arm=arm,phase=phase,owned_pid=os.getpid(),
            error=repr(exc),traceback=traceback.format_exc(),artifacts=artifacts,
            in_memory_unreturned_states='NOT_CERTIFIED_ACCEPTED',held_numeric_reads=0,next_stage='NONE_AUTOMATIC')
        try:failure['partial_unverified']=Q.capture_partial(exc,directory,arm,card_sha,torch)
        except BaseException as saving:failure['partial_save_failure']=repr(saving)
        Q.atomic_json(directory/'failure.json',failure)
        Q.atomic_json(directory/'progress.json',dict(failure,phase='TERMINAL'));return 1


def terminate_owned_tree(child):
    if child.poll() is not None:return
    if os.name=='nt':
        # Popen handle is still live, hence exact owned PID cannot be reused.
        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    else:os.killpg(child.pid,signal.SIGKILL)
    try:child.wait(timeout=5)
    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)


def supervisor(args,card,card_sha,started):
    deadline=started+card['budget']['global_hardwall_seconds'];output=Q.owned(card['output_directory'])
    allowed=Q.owned('work/research_hub_20261016/staged_fit_only_v040')
    if not output.is_relative_to(allowed) or output.name!='run01':raise ValueError('fresh staged run01 namespace only; oldrun02 never restart')
    output.mkdir(parents=True,exist_ok=False)
    Q.atomic_json(output/'frozen_invocation.json',dict(card_sha256=card_sha,card=card,supervisor_pid=os.getpid(),deadline=deadline))
    receipts=[];results={};first=None
    def finish(status,code):
        Q.atomic_json(output/'supervisor.json',dict(status=status,card_sha256=card_sha,supervisor_pid=os.getpid(),
            workers=receipts,elapsed_global_seconds=time.monotonic()-started,original_global_deadline=deadline,
            completed_artifacts_preserved=True,next_stage='NONE_AUTOMATIC'))
        return code
    for arm in ARMS:
        if time.monotonic()>=deadline:return finish('GLOBAL_HARDWALL_NO_NEXT_ARM',124)
        directory=output/arm;directory.mkdir(exist_ok=False)
        arm_deadline=min(deadline,time.monotonic()+card['budget']['per_arm_hardwall_seconds'])
        auth=dict(supervisor_pid=os.getpid(),arm=arm,deadline=arm_deadline,global_deadline=deadline,card_sha256=card_sha)
        Q.atomic_json(directory/'owned_worker.json',auth)
        cmd=[sys.executable,str(Path(__file__)), '--card',str(Q.owned(args.card)),'--execute',
            '--expected-card-sha',card_sha,'--_worker','--_arm',arm,'--_deadline',str(arm_deadline)]
        options=dict(cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        else:options['start_new_session']=True
        child=subprocess.Popen(cmd,**options)
        def drain(stream=child.stdout,d=directory):
            with (d/'owned_stdout.log').open('x',encoding='utf-8') as log:
                for line in stream:log.write(line);log.flush()
        reader=threading.Thread(target=drain,daemon=True);reader.start()
        while child.poll() is None and time.monotonic()<arm_deadline:time.sleep(.2)
        timed_out=child.poll() is None
        if timed_out:terminate_owned_tree(child)
        reader.join(timeout=2)
        rec=dict(arm=arm,owned_pid=child.pid,returncode=child.returncode,timed_out=timed_out,
            original_arm_deadline=arm_deadline,elapsed_global_seconds=time.monotonic()-started)
        receipts.append(rec);Q.atomic_json(directory/'supervisor.json',rec)
        if timed_out or child.returncode:return finish('WORKER_STOPPED_NO_NEXT_ARM',124 if timed_out else child.returncode)
        result=Q.read_json(directory/'result.json')
        identity={k:result[k] for k in ('binding','A8','shared_initial_identity')}
        if first is None:first=identity
        elif identity!=first:return finish('INPUT_A8_INITIAL_IDENTITY_MISMATCH_NO_NEXT_STAGE',1)
        results[arm]=dict(diagnostics=result['diagnostics'],memory=result['memory'],elapsed_worker_seconds=result['elapsed_worker_seconds'],state=result['state'],reports=result['reports'])
    Q.atomic_json(output/'result.json',dict(status='THREE_ARM_FITTING_ONLY_RETURNED_NOT_SCIENTIFIC_OUTCOME',
        card_sha256=card_sha,arms=results,identity=first,workers=receipts,elapsed_global_seconds=time.monotonic()-started,
        held_numeric_reads=0,held_predictions=0,query_predictions=0,held_scores=0,scientific_ranking='NONE',
        twenty_percent_adjudication='NOT_PERFORMED',next_stage='NONE_AUTOMATIC'))
    return finish('THREE_FRESH_WORKERS_TERMINAL_NO_NEXT_STAGE',0)


def main():
    started=time.monotonic();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--card',default=DEFAULT_CARD);p.add_argument('--expected-card-sha')
    p.add_argument('--execute',action='store_true');p.add_argument('--validate-only',action='store_true')
    p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--_arm',choices=ARMS,help=argparse.SUPPRESS);p.add_argument('--_deadline',type=float,help=argparse.SUPPRESS)
    args=p.parse_args();path=Q.owned(args.card);card=Q.read_json(path)
    if not args.execute and not args.validate_only:
        print(json.dumps(dict(status='DRAFT_NOT_RUN',card_status=card.get('status'),numeric_arrays_read=0,model_imports=0)));return 0
    deadline=args._deadline if args._worker else started+card['budget']['global_hardwall_seconds']
    try:card_sha=validate_card(card,path,args.expected_card_sha,deadline)
    except ValueError as exc:
        print(json.dumps(dict(status='REJECTED_BEFORE_MODEL_DATA_LOAD',reason=str(exc))));return 2
    if args.validate_only:return 0
    if args._worker:
        if args._arm not in ARMS or args._deadline is None:raise ValueError('owned worker arm/deadline')
        directory=Q.owned(card['output_directory'])/args._arm;auth=Q.read_json(directory/'owned_worker.json')
        if auth['supervisor_pid']!=os.getppid() or auth['deadline']!=args._deadline or auth['card_sha256']!=card_sha:
            raise ValueError('fresh owned supervisor/worker identity')
        return worker(args,card,card_sha,directory)
    return supervisor(args,card,card_sha,started)


if __name__=='__main__':raise SystemExit(main())
