"""DRAFT three-arm fitting-only qualification. No implicit/model/data execution.

ROOT freezes source closure, numeric adequacy rules and exact card/data pins
before --execute is permitted. This module is safe for --help and DRAFT reject.
No query prediction, held input/score, scientific ranking or automatic next run.
"""
import argparse
import ast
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
import uuid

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
    """Matched paired/full-G graph + explicit training extras, common envelope."""
    p=card['budget']['postbinding_host_gate']
    measured=p['paired_peak_RSS_bytes']-min(p['binding_RSS_bytes'],p['original14_RSS_bytes'])
    required=measured+p['additional_state_slots']*p['state_slot_bytes']+p['solver_workspace_bytes']+p['OS_reserve_bytes']
    if (measured!=2131652608 or p['additional_state_slots']!=8 or p['state_slot_bytes']!=128*1024**2
            or p['solver_workspace_bytes']!=64*1024**2 or p['OS_reserve_bytes']!=int(1.5*GIB)
            or required!=4883116032 or p['required_postbinding_free_bytes']!=required
            or p['additional_native_float64_arrays']!=0):raise ValueError('matched paired training gate arithmetic differs')
    return dict(required_free_bytes=required,matched_paired_fullG_increment_bytes=measured,
        additional_state_bytes=8*128*1024**2,solver_workspace_bytes=64*1024**2,reserve_bytes=int(1.5*GIB),
        additional_native_array_bytes=0,resident_counts_masks_added_again_bytes=0,reusable_RSS_credit_bytes=0,
        common_envelope_arm=arm,descriptor_extra_added_bytes=0,measured_training_bound=False,
        interpretation='actual synthetic fullG masked SSE graph already measured; 8state slots also envelope serial ridge beta copies, not simultaneous arm graphs; no adequacy/admission guarantee')


def validate_paired_resource_scope(card):
    e=card['resource_evidence'];result=Q.read_json(Q.owned(e['paired_result']['path']));supervisor=Q.read_json(Q.owned(e['paired_supervisor']['path']))
    if (result['status']!='PASS_ONE_CACHED_PAIRED_H_RESOURCE_ONLY' or supervisor['returncode']!=0
            or supervisor['timed_out'] or result['card_sha256']!=e['frozen_probe_card_sha256']
            or supervisor['card_sha256']!=result['card_sha256'] or result['RNA_values_read'] is not False
            or result['optimizer_steps']!=0 or not result['all_actual_gradients_finite']
            or not result['parameters_and_buffers_unchanged'] or result['synthetic_count_rows']!=952):
        raise ValueError('actual paired probe scope differs')
    proof=e['gradient_path_ast_proof'];tree=ast.parse(Q.owned(proof['path']).read_text(encoding='utf-8-sig'))
    functions={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    for name,record in proof['functions'].items():
        digest=hashlib.sha256(ast.dump(functions[name],include_attributes=False).encode()).hexdigest()
        if not record['equal'] or digest!=record['baseline_ast_sha256'] or digest!=record['current_ast_sha256']:
            raise ValueError('measured paired graph AST differs: '+name)
    if not proof['all_equal']:raise ValueError('unmatched paired graph')


class AtomicAcceptedPublisher:
    """ONE owned accepted-state file + SHA metadata, no tensor-to-JSON dump.

    UUID candidate/rollback files are transient and bounded. Metadata is the
    commit record; a hard-kill window can leave one prior rollback file that the
    supervisor recovers by metadata SHA without decoding model values.
    """
    def __init__(self,directory,*,arm,card_sha,partition,source_hashes,deadline,limit,serializer,tensor_size,inject=None):
        self.directory=Path(directory).resolve()
        if not self.directory.is_relative_to(ROOT/'work'):raise ValueError('owned work directory required')
        self.arm,self.card_sha,self.partition=arm,card_sha,partition
        self.sources,self.deadline,self.limit=source_hashes,deadline,limit
        self.serializer,self.tensor_size,self.inject=serializer,tensor_size,inject
        self.target=self.directory/'lastaccepted_state.pt';self.meta=self.directory/'lastaccepted_state.json'
        self.last=None;self.fatal=None;self.receipts=[]
    def check(self):
        if time.monotonic()>=self.deadline:raise TimeoutError('original hard deadline in accepted-state publication')
    def validate(self,kind,payload):
        if (payload.get('schema')!='d405.accepted_state_callback.v040' or payload.get('kind')!=kind
                or payload.get('scientific_acceptance') is not True or payload.get('partition')!=self.partition
                or not payload.get('ancestry') or payload.get('accepted_index') is None):raise ValueError('typed accepted snapshot/card partition mismatch')
        expected='teacher_private_fit' if kind=='teacher_gem' else 'native_h_only_prediction'
        if kind not in ('teacher_gem','native_initial','native_outer') or payload.get('state_kind')!=expected:
            raise ValueError('accepted kind/state kind mismatch')
        if payload.get('card_sha256',self.card_sha)!=self.card_sha or type(payload['accepted_index']) is not int:
            raise ValueError('accepted card/index mismatch')
        if self.arm==ARMS[2] and kind!='native_initial' or self.arm==ARMS[1] and kind=='teacher_gem':
            raise ValueError('accepted kind not admitted for this arm')
        if kind=='native_initial' and payload['accepted_index']!=-1:raise ValueError('native initial index must be -1')
        schemas={'teacher_gem':'d405.accepted_teacher_private.v040'}
        schema=schemas.get(kind,'d405.full_descriptor_ridge.v040' if self.arm==ARMS[2] else 'd405.staged_native.v040')
        if payload['state'].get('schema')!=schema:raise ValueError('accepted state schema mismatch')
        identities=payload.get('source_identity',{}).get('producer_and_direct_dependencies',{})
        if not identities or any(self.sources.get(n)!=sha for n,sha in identities.items()):raise ValueError('accepted source/card source pins mismatch')
        producer='d405_full_descriptor_ridge_v040.py' if self.arm==ARMS[2] else 'd405_staged_native_v040.py'
        if identities.get(producer)!=self.sources.get(producer):raise ValueError('accepted producer identity missing')
    def __call__(self,kind,payload):
        transaction=uuid.uuid4().hex
        temporary=self.directory/(self.target.name+'.'+transaction+'.candidate.tmp')
        meta_temporary=self.directory/(self.meta.name+'.'+transaction+'.tmp')
        rollback=self.directory/(self.target.name+'.'+transaction+'.previous.tmp')
        old=None;replaced=False;committed=False;restored=False
        try:
            self.check();self.validate(kind,payload)
            if self.tensor_size(payload)+1024**2>self.limit:raise MemoryError('accepted state pre-serialization cap')
            if self.target.exists() or self.meta.exists():
                if not self.target.is_file() or not self.meta.is_file():raise ValueError('unknown partial prior state; recovery required')
                old=Q.read_json(self.meta)
                if old['arm']!=self.arm or old['card_sha256']!=self.card_sha or checked_sha(self.target,self.deadline)!=old['sha256']:
                    raise ValueError('refuse overwrite of unknown/nonvalid prior checkpoint')
            envelope=dict(schema='d405.fit_only.accepted_publication.v040',card_sha256=self.card_sha,arm=self.arm,payload=payload)
            with temporary.open('xb') as f:
                publisher=self
                class BoundedWriter:
                    def write(self,data):
                        view=memoryview(data);written=0
                        for begin in range(0,len(view),1024**2):
                            publisher.check();written+=f.write(view[begin:begin+1024**2]);publisher.check()
                        return written
                    def flush(self):f.flush()
                    def tell(self):return f.tell()
                self.serializer(envelope,BoundedWriter());self.check();f.flush();os.fsync(f.fileno())
            self.check()
            if temporary.stat().st_size>self.limit:raise MemoryError('accepted serialized state cap')
            digest=checked_sha(temporary,self.deadline)
            metadata=dict(schema='d405.fit_only.accepted_metadata.v040',arm=self.arm,card_sha256=self.card_sha,
                path=self.target.name,sha256=digest,bytes=temporary.stat().st_size,kind=kind,
                accepted_index=payload['accepted_index'],state_kind=payload['state_kind'],
                partition_sha256=hashlib.sha256(json.dumps(self.partition,sort_keys=True).encode()).hexdigest(),
                transaction=transaction,trainer_resume=False)
            with meta_temporary.open('xb') as f:
                f.write((json.dumps(metadata,indent=2)+'\n').encode());f.flush();os.fsync(f.fileno())
            if old is not None:
                # Cheap same-filesystem rollback link; failure happens BEFORE
                # replacement, so unsupported links cannot destroy prior state.
                os.link(self.target,rollback)
            self.check()
            if self.inject:self.inject('before_replace')
            os.replace(temporary,self.target);replaced=True
            if self.inject:self.inject('after_state_replace')
            os.replace(meta_temporary,self.meta);committed=True
            self.last=metadata;self.receipts.append({k:metadata[k] for k in ('kind','accepted_index','state_kind','sha256','bytes')})
            return dict(status='PUBLISHED',**metadata)
        except BaseException as exc:
            self.fatal=dict(type=type(exc).__name__,error=str(exc)[:500],scientific_acceptance_retained=True)
            if replaced and not committed:
                if old is not None and rollback.exists():os.replace(rollback,self.target);restored=True
                elif old is None and self.target.exists():os.replace(self.target,temporary);restored=True
            raise
        finally:
            # Only this transaction's checked paths are cleanup targets. On a
            # hard kill they remain evidence/recovery material for supervisor.
            for path in (temporary,meta_temporary,rollback):
                if path.parent==self.directory and path.exists() and (committed or not replaced or restored):
                    path.unlink()


def recover_accepted_publication(directory,deadline):
    directory=Path(directory);target=directory/'lastaccepted_state.pt';meta=directory/'lastaccepted_state.json'
    if not meta.exists():return dict(status='NO_DURABLE_ACCEPTED_METADATA')
    record=Q.read_json(meta)
    if target.exists() and checked_sha(target,deadline)==record['sha256']:return dict(status='VALID',metadata=record)
    for previous in directory.glob('lastaccepted_state.pt.*.previous.tmp'):
        if previous.is_file() and checked_sha(previous,deadline)==record['sha256']:
            os.replace(previous,target);return dict(status='RECOVERED_PRIOR_VALID',metadata=record)
    return dict(status='NO_MATCHING_VALID_ACCEPTED_FILE',metadata=record)


def publisher_self_check():
    """Small synthetic tensor serialization only; no model/data/weight loads."""
    import tempfile
    import torch
    checks=[];started=time.monotonic();partition=dict(panel=['invented'],sources=['unit'])
    def ck(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def tensor_size(value):
        if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
        if isinstance(value,dict):return sum(tensor_size(v) for v in value.values())
        if isinstance(value,(tuple,list)):return sum(tensor_size(v) for v in value)
        return 0
    def payload(value,index):
        kind='native_initial' if index==-1 else 'native_outer'
        return dict(schema='d405.accepted_state_callback.v040',kind=kind,accepted_index=index,
            state_kind='native_h_only_prediction',scientific_acceptance=True,partition=partition,
            ancestry=dict(scope='synthetic unit'),source_identity=dict(producer_and_direct_dependencies={'d405_staged_native_v040.py':'1'*64}),
            state=dict(schema='d405.staged_native.v040',beta=torch.tensor([value],dtype=torch.float64)),report=dict(unit_only=True))
    base=Q.owned('work/research_hub_20261016')
    with tempfile.TemporaryDirectory(prefix='staged_publisher_unit_',dir=base) as temporary:
        directory=Path(temporary).resolve()
        if not directory.is_relative_to(base):raise ValueError('unit directory escaped owned work')
        p=AtomicAcceptedPublisher(directory,arm=ARMS[0],card_sha='0'*64,partition=partition,
            source_hashes={'d405_staged_native_v040.py':'1'*64},deadline=time.monotonic()+30,limit=2*1024**2,
            serializer=torch.save,tensor_size=tensor_size)
        first=p('native_initial',payload(1.,-1))
        ck('initial publication has exact serialized SHA/metadata',first['sha256']==Q.sha(p.target) and Q.read_json(p.meta)['sha256']==first['sha256'] and first['kind']=='native_initial')
        second=p('native_outer',payload(2.,0));old_bytes=p.target.read_bytes();old_meta=p.meta.read_bytes()
        ck('one fixed state file replaced and acknowledgement follows metadata',len(list(directory.glob('*.pt')))==1 and Q.read_json(p.meta)['sha256']==second['sha256'] and p.last['accepted_index']==0)
        def failed(phase):
            if phase=='after_state_replace':raise OSError('injected metadata publication failure')
        p.inject=failed
        try:p('native_outer',payload(3.,1))
        except OSError:pass
        else:raise AssertionError('injected publication failure')
        ck('failed publication restores exact prior state and metadata',p.target.read_bytes()==old_bytes and p.meta.read_bytes()==old_meta)
        ck('publication fatal flag does not revoke prior accepted record',p.fatal['scientific_acceptance_retained'] and p.last['accepted_index']==0)
        def expired(phase):
            if phase=='before_replace':raise TimeoutError('injected original publication deadline')
        p.inject=expired
        try:p('native_outer',payload(4.,2))
        except TimeoutError:pass
        else:raise AssertionError('injected publication expiry')
        ck('incomplete publication preserves prior valid bytes',p.target.read_bytes()==old_bytes and p.meta.read_bytes()==old_meta)
        p.inject=None;bad=payload(5.,3);bad['source_identity']['producer_and_direct_dependencies']['d405_staged_native_v040.py']='2'*64
        try:p('native_outer',bad)
        except ValueError:pass
        else:raise AssertionError('source identity rejection')
        ck('source mismatch rejected before any checkpoint overwrite',p.target.read_bytes()==old_bytes)
        rollback=directory/('lastaccepted_state.pt.'+uuid.uuid4().hex+'.previous.tmp');os.link(p.target,rollback)
        candidate=directory/('unit.'+uuid.uuid4().hex+'.tmp')
        with candidate.open('xb') as f:f.write(b'injected post-replace hard-kill window');f.flush();os.fsync(f.fileno())
        os.replace(candidate,p.target)
        recovered=recover_accepted_publication(directory,time.monotonic()+5)
        ck('metadata commit record recovers prior valid file after interrupted pair',recovered['status']=='RECOVERED_PRIOR_VALID' and p.target.read_bytes()==old_bytes)
        # Reading ONLY our synthetic unit artifact, never a model or raw input.
        saved=torch.load(p.target,map_location='cpu',weights_only=True)
        ck('synthetic tensor payload remains weights-only readable',saved['payload']['state']['beta'].item()==2.)
        ck('no accumulating transaction snapshots',not list(directory.glob('*.tmp')) and len(list(directory.glob('*.pt')))==1)
    return dict(status='PASS_SYNTHETIC_PUBLISHER_ONLY',checks=checks,elapsed_seconds=time.monotonic()-started,
        model_imports=0,real_numeric_inputs_read=0,source_sha256=Q.sha(Path(__file__)))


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
    if (b['global_hardwall_seconds']!=5400 or b['free_RAM_min_bytes']!=int(4.75*GIB)
            or b['free_GPU_min_bytes']<4*GIB or b['live_OS_reserve_bytes']!=int(1.5*GIB)
            or [a['wallshare_seconds'] for a in card['arms']]!=[2400,2400,600]
            or b['failure_save_reserve_seconds']!=15):raise ValueError('proposed5400/2400/2400/600 and4.75/4GiB plus1.5GiB live reserve contract')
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
    validate_paired_resource_scope(card)
    return expected


def specific_diagnostics(outcome,arm):
    """Typed per-operation accounting; never recursively mix residual units."""
    if arm==ARMS[2]:return dict(direct_ridge=outcome['receipt'],adequacy='ROOT_NUMERIC_RULES_PENDING_EVALUATION')
    p=outcome['profile_report'];t=outcome['teacher_report'];r=outcome['report']
    gap=sum(b['certificate']['numerator_sum'] for b in r['blocks']);energy=sum(b['certificate']['reference_energy_sum'] for b in r['blocks'])
    return dict(profile={k:p[k] for k in ('status','head_refit_attempts','head_refit_returned','head_refit_committed',
        'gradient_attempts','gradient_returned','final_partial_gradient_norm','final_projected_mapping_max','final_certificate')},
        profile_local_partial_gradient_scope='raw mapping is local/inexact-envelope diagnostic, NOT automatic convergence',
        acceptance_publication=p.get('acceptance_callbacks'),paired_input_sharing=p.get('paired_input_sharing'),
        conditional_teacher={k:t[k] for k in ('status','head_attempted','head_completed','head_committed',
            'upstream_attempted','upstream_completed','upstream_committed','conditional_head_committed',
            'final_front_projected_mapping_max') if k in t},
        native_retained_head=dict(blocks=len(r['blocks']),outputs=sum(b['stop']-b['begin'] for b in r['blocks']),
            observed_entries=sum(b['certificate']['observed_entries_sum'] for b in r['blocks']),
            guarded_gap_sum=gap,reference_energy_sum=energy,
            normalized_gap_sum=gap/energy if energy>0 else 0. if gap==0 else None,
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
    hard=args._deadline;soft=hard-card['budget']['failure_save_reserve_seconds'];publisher=None
    def memory():
        free,total=torch.cuda.mem_get_info(0)
        return dict(host=Q.host_memory(),GPU_free_bytes=free,GPU_total_bytes=total,
            GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    def pulse(status='RUNNING'):
        last_pulse[0]=time.monotonic()
        Q.atomic_json(directory/'progress.json',dict(status=status,phase=phase,arm=arm,owned_pid=os.getpid(),
            card_sha256=card_sha,elapsed_worker_seconds=time.monotonic()-started,memory=memory(),artifacts=artifacts,
            lastaccepted=publisher.last if publisher else None),hard)
    def guard():
        if publisher is not None and publisher.fatal:raise TimeoutError('postaccept publication fatal flag; stop NEXT scientific work, retain acceptance')
        if time.monotonic()>=soft:raise TimeoutError('original per-arm/global work deadline; no extension')
        if Q.host_memory()['free_bytes']<card['budget']['live_OS_reserve_bytes']:raise MemoryError('continuous1.5GiB system reserve breached')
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
        stage('initial_4p75GiB_RAM_4GiB_GPU_gate');m=memory()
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
            def checked_read(start,stop,original_read=read):
                guard();value=original_read(start,stop);guard();return value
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
        from dataclasses import asdict
        sources={Path(p['path']).name:p['sha256'] for p in card['source_pins']}
        cap=card['artifact_caps']['full2314_state_bytes'] if arm==ARMS[2] else card['artifact_caps']['staged_state_bytes']
        def tensor_size(value):
            if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
            if isinstance(value,dict):return sum(tensor_size(v) for v in value.values())
            if isinstance(value,(tuple,list)):return sum(tensor_size(v) for v in value)
            return 0
        publisher=AtomicAcceptedPublisher(directory,arm=arm,card_sha=card_sha,partition=asdict(contract),
            source_hashes=sources,deadline=hard,limit=cap,serializer=torch.save,tensor_size=tensor_size)
        stage(arm+'.fit')
        if arm==ARMS[2]:
            model=R.fit_full_descriptor_ridge(fields,contract,shared['front'],ridge=card['direct_ridge']['ridge'],
                position_mode='whole_field_relative_xy',gene_chunk=card['direct_ridge']['gene_chunk'])
            outcome=dict(receipt=model.receipt);state=model.state();reports=dict(direct_ridge=model.receipt,ancestry=model.ancestry)
            guard()  # one returned RIDGE acceptance, before administrative publication
            publisher('native_initial',dict(schema='d405.accepted_state_callback.v040',kind='native_initial',accepted_index=-1,
                scientific_acceptance=True,state_kind='native_h_only_prediction',partition=asdict(contract),ancestry=model.ancestry,
                source_identity=dict(producer_and_direct_dependencies={'d405_full_descriptor_ridge_v040.py':sources['d405_full_descriptor_ridge_v040.py']}),
                state=state,report=reports,checkpoint_contract='accepted returned RIDGE state, NOT trainer resume'))
        else:
            arm_card=next(a for a in card['arms'] if a['id']==arm)
            spec=S.StagedSpec(**dict(card['staged_spec'],**arm_card['spec_overrides']))
            outcome=S.fit_profiled_native(fields,contract,shared,auxiliary,mode=arm,spec=spec,guard=guard,on_accept=publisher)
            state=outcome['state'];reports={k:outcome[k] for k in ('report','profile_report','teacher_report')}
        # Persist accepted RETURNED state; never manufacture a prediction array.
        phase='persist_returned_accepted_state_and_reports'
        if publisher.fatal:raise RuntimeError('postaccept publication failed/incomplete; accepted model retained but prior durable file is authoritative')
        if publisher.last is None or publisher.last['state_kind']!='native_h_only_prediction':raise RuntimeError('no durable accepted native state returned')
        record=publisher.last;artifacts.append(record)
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
            in_memory_unreturned_states='NO_UNCOMMITTED_MODEL_SAVED',lastaccepted=publisher.last if publisher else None,
            publication_failure=publisher.fatal if publisher else None,held_numeric_reads=0,next_stage='NONE_AUTOMATIC')
        if time.monotonic()<hard:
            Q.atomic_json(directory/'failure.json',failure,hard)
            Q.atomic_json(directory/'progress.json',dict(failure,phase='TERMINAL'),hard)
        return 1


def terminate_owned_tree(child):
    if child.poll() is not None:return True
    stop=time.monotonic()+5.
    if os.name=='nt':
        # Popen handle is still live, hence exact owned PID cannot be reused.
        try:
            subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,timeout=4,creationflags=subprocess.CREATE_NO_WINDOW)
        except subprocess.TimeoutExpired:pass
    else:os.killpg(child.pid,signal.SIGKILL)
    if child.poll() is None:child.kill()
    try:child.wait(timeout=max(.001,stop-time.monotonic()))
    except subprocess.TimeoutExpired:return False
    return child.poll() is not None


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
        arm_card=next(a for a in card['arms'] if a['id']==arm)
        arm_deadline=min(deadline,time.monotonic()+arm_card['wallshare_seconds'])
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
        resource_stop=None
        while child.poll() is None and time.monotonic()<arm_deadline:
            available=Q.host_memory()['free_bytes']
            if available<card['budget']['live_OS_reserve_bytes']:
                resource_stop=dict(available_bytes=available,reserve_bytes=card['budget']['live_OS_reserve_bytes']);break
            time.sleep(.2)
        needs_termination=child.poll() is None
        timed_out=needs_termination and resource_stop is None
        termination_confirmed=terminate_owned_tree(child) if needs_termination else True
        reader.join(timeout=2)
        rec=dict(arm=arm,owned_pid=child.pid,returncode=child.returncode,timed_out=timed_out,
            resource_stop=resource_stop,termination_confirmed=termination_confirmed,
            original_arm_deadline=arm_deadline,elapsed_global_seconds=time.monotonic()-started)
        if time.monotonic()<arm_deadline:
            try:rec['accepted_checkpoint']=recover_accepted_publication(directory,min(arm_deadline,time.monotonic()+5))
            except (OSError,TimeoutError,ValueError) as exc:rec['accepted_checkpoint']=dict(status='RECOVERY_DEFERRED',error=repr(exc))
        else:rec['accepted_checkpoint']=dict(status='RECOVERY_DEFERRED_NO_ORIGINAL_TIME_RESERVE')
        receipts.append(rec);Q.atomic_json(directory/'supervisor.json',rec)
        if not termination_confirmed:return finish('OWNED_TERMINATION_UNCONFIRMED_NO_NEXT_ARM',1)
        if resource_stop:return finish('RESOURCE_RESERVE_STOPPED_NO_NEXT_ARM',1)
        if needs_termination or child.returncode:return finish('WORKER_STOPPED_NO_NEXT_ARM',124 if timed_out else child.returncode)
        if rec['accepted_checkpoint']['status'] not in ('VALID','RECOVERED_PRIOR_VALID'):
            return finish('ACCEPTED_CHECKPOINT_NOT_VERIFIED_NO_NEXT_ARM',1)
        result=Q.read_json(directory/'result.json')
        if result['state']['sha256']!=rec['accepted_checkpoint']['metadata']['sha256']:
            return finish('RETURNED_DURABLE_STATE_IDENTITY_MISMATCH_NO_NEXT_ARM',1)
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
    p.add_argument('--publisher-self-check',action='store_true',help='small synthetic tensor publisher check only; no model/data inputs')
    p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--_arm',choices=ARMS,help=argparse.SUPPRESS);p.add_argument('--_deadline',type=float,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.publisher_self_check:
        print(json.dumps(publisher_self_check(),indent=2));return 0
    path=Q.owned(args.card);card=Q.read_json(path)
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
