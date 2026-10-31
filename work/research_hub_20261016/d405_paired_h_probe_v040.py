"""DRAFT ONE cached-pair full-H backward resource probe; no implicit execution.

No RNA/count loader, optimizer, teacher fit, native solve or query prediction.
--help and DRAFT validation reject precede heavyweight imports/numeric reads.
"""
import argparse
import hashlib
import json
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
DEFAULT_CARD='work/research_hub_20261016/d405_paired_h_probe_v040_DRAFT.json'
TRIO=('A1','B1','D1');GIB=1024**3


def digest(path,deadline):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while True:
            if time.monotonic()>=deadline:raise TimeoutError('original240s deadline during byte verification')
            raw=f.read(1024**2)
            if not raw:break
            h.update(raw)
    return h.hexdigest()


def validate_card(card,path,expected,deadline):
    if card.get('status')!='ROOT_FROZEN_ONE_PAIRED_H_RESOURCE_PROBE' or card.get('root_execution_approved') is not True:
        raise ValueError('DRAFT_NOT_RUN: ROOT must freeze cache/source/check/card identity first')
    if Path.cwd().resolve()!=ROOT or Path(card['repository_root']).resolve()!=ROOT:raise ValueError('sole repository CWD')
    if not expected or digest(path,deadline)!=expected:raise ValueError('exact expected card SHA required')
    review=card['root_review']
    if any(review.get(k) is not True for k in ('paired_cache_source_stopped','source_closure_complete',
            'cached_uncached_constructed_equality_confirmed','work_counter_contract_complete')):
        raise ValueError('ROOT paired-cache source/check contract unresolved')
    if not review.get('source_commit') or not card.get('solver_check_receipts'):raise ValueError('ROOT source version and equality-check pins required')
    if tuple(card['H_cases'])!=TRIO or card['native_nodes']!=952 or card['synthetic_count_rows']!=952 or card['panel_gene_count']!=13538:
        raise ValueError('exact full H952/nativeG13538 synthetic952 rows')
    if (card['budget']['hardwall_seconds']!=240 or card['budget']['free_RAM_min_bytes']<4*GIB
            or card['budget'].get('live_OS_reserve_bytes',0)<1.5*GIB
            or card['budget']['free_GPU_min_bytes']<4*GIB or card['budget']['cuda_allocator_fraction']!=.6):
        raise ValueError('240s H-only4GiB startup plus continuous1.5GiB OS reserve and4GiB GPU policy')
    if card['route_seeds']!=[405,406] or card['representation']!=8 or card['unit_batch']!=4 or card['checkpoint_tail'] is not True:
        raise ValueError('paired original405406 R8 unit4 checkpoint')
    if card['RNA_values_read'] or card['optimizer_steps']!=0 or card['query_predictions']!=0 or card['held_numeric_reads']!=0 or card['automatic_retry']:
        raise ValueError('resource-only scope violated')
    ref=card['input_reference'];metadata={p['id']:p for p in card['metadata_pins']}
    if tuple(ref['case_subset'])!=TRIO:raise ValueError('H subset')
    for name in ('recovery','F_audit','panel'):
        if ref[name]!=dict(path=metadata[name]['path'],sha256=metadata[name]['sha256']):raise ValueError('canonical metadata reference differs')
    required={'work/research_hub_20261016/d405_paired_h_probe_v040.py',
        'work/research_hub_20261016/d405_fit_only_qualification_v039.py',
        'work/research_hub_20261016/d405_staged_native_v040.py'}
    if not required<={p['path'] for p in card['source_pins']}:raise ValueError('driver/source closure missing')
    if not card['paired_cache_counter_rules']:raise ValueError('cache evidence counter rules must be frozen')
    for p in card['paired_cache_counter_rules']:
        if p.get('metric') not in ('underlying_rows','logical_front_raw_batches','underlying_read_calls','reused_row_equivalents') or type(p.get('expected')) is not int:
            raise ValueError('typed paired cache work-counter rule required')
    for section in ('source_pins','metadata_pins','solver_check_receipts'):
        for pin in card[section]:
            source=Q.owned(pin['path'])
            if source.stat().st_size!=pin['bytes'] or digest(source,deadline)!=pin['sha256']:raise ValueError('changed pin: '+pin['path'])
    return expected


def worker(args,card,card_sha,directory):
    import torch
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016 import d405_full_h_fit_v039 as F
    from work.research_hub_20261016 import d405_staged_native_v040 as S
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    start=time.monotonic();deadline=args._deadline;phases=[];phase='runtime';counters={}
    result=dict(schema='d405.one_paired_H_resource.v040',status='RUNNING',owned_pid=os.getpid(),
        card_sha256=card_sha,scope='ONE cached-pair actual H952 backward with synthetic fullG zero counts ONLY',
        RNA_values_read=False,synthetic_count_rows=952,actual947_count_rows_loaded=False,
        optimizer_steps=0,teacher_fits=0,native_solves=0,held_numeric_reads=0,query_predictions=0,phases=phases)
    def guard():
        if time.monotonic()>=deadline:raise TimeoutError('original240s setup+forward+backward deadline')
        if Q.host_memory()['free_bytes']<card['budget']['live_OS_reserve_bytes']:
            raise MemoryError('live H-only OS reserve breached; stop without admission')
    def memory():
        free,total=torch.cuda.mem_get_info(0)
        return dict(host=Q.host_memory(),GPU_free_bytes=free,GPU_total_bytes=total,
            GPU_allocated_bytes=torch.cuda.memory_allocated(0),GPU_reserved_bytes=torch.cuda.memory_reserved(0),
            GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    def mark(name):
        nonlocal phase
        guard();torch.cuda.synchronize(0);phase=name
        entry=dict(name=name,elapsed_worker_seconds=time.monotonic()-start,
            elapsed_global_seconds=card['budget']['hardwall_seconds']-(deadline-time.monotonic()),memory=memory())
        phases.append(entry);Q.atomic_json(directory/'progress.json',dict(result,phase=phase),deadline)
    def state_digest(front):
        return H.plain_hash({k:H.tensor_hash(v) for k,v in front.state_dict().items()})
    try:
        if not sys.version.startswith(card['runtime']['python']) or str(torch.__version__)!=card['runtime']['torch_version']:raise ValueError('frozen runtime mismatch')
        if not torch.cuda.is_available():raise RuntimeError('cuda0 required; no CPU fallback')
        torch.cuda.init();torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.6,0)
        torch.cuda.reset_peak_memory_stats(0);torch.set_num_threads(card['runtime']['torch_threads'])
        mark('initial_resource_gate');m=memory()
        if m['host']['free_bytes']<card['budget']['free_RAM_min_bytes'] or m['GPU_free_bytes']<card['budget']['free_GPU_min_bytes']:raise MemoryError('initial H-only4GiBhost/4GiBGPU gate failed')
        metadata={p['id']:p for p in card['metadata_pins']}
        panel_data=Q.read_json(Q.owned(metadata['panel']['path']));panel=tuple(panel_data['genes'])
        if len(panel)!=13538 or len(set(panel))!=13538:raise ValueError('complete header-symbol panel required')
        # Only canonical header names and H supports/positions are loaded here.
        # The count arrays below are EXPLICITLY constructed zeros, never loader RNA.
        fields=[]
        for case in TRIO:
            guard()
            h=H.full_field_from_recovery(repository_root=ROOT,recovery_path=metadata['recovery']['path'],
                expected_recovery_sha256=metadata['recovery']['sha256'],F_audit_path=metadata['F_audit']['path'],
                expected_F_audit_sha256=metadata['F_audit']['sha256'],case_id=case,target_manifest=card['target_bank_manifest'])
            counter=dict(read_calls=0,rows=0,bytes=0);counters[case]=counter;reader=h.provider.read_rows
            def counted_read(begin,end,read=reader,c=counter):
                guard();values=read(begin,end);c['read_calls']+=1;c['rows']+=end-begin
                c['bytes']+=sum(v.numel()*v.element_size() for v in values.values());return values
            h.provider.read_rows=counted_read
            n=len(h.support_ids)
            fields.append(F.FullTrainingField(h,'HER2ST_2021_'+case[0],panel,
                torch.zeros(n,13538,dtype=torch.float64),torch.ones(n,13538,dtype=torch.bool),
                dict(scope='SYNTHETIC_ALL_ZERO_COUNTS_FULL_TRUE_MASKS_NO_RNA',synthetic_count_rows=n)))
        fields=tuple(fields)
        if sum(len(t.h.support_ids) for t in fields)!=952:raise ValueError('all H nodes retained')
        contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),
            tuple(t.source_id for t in fields),tuple(card['excluded_source_keys']),'actual H-source identities; synthetic count computational-shape only')
        contract.validate(fields);mark('binding_full_H952_synthetic_count_rows952')
        original,origin,receipt=load_original14();result['original14_receipt']=receipt;mark('original14_verified_before_constructor')
        config=H.FullHConfig(representation=8,unit_batch=4,checkpoint_tail=True,tail_trainable=True,
            allow_constructed=False,context_policy='shared_tail',device='cuda:0',attention_backend='sdpa')
        shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405)
        spec=S.StagedSpec(**card['staged_spec'])
        pair=S.initialize_route_pair(fields,contract,shared,spec=spec);ft=pair[0]['front'];fx=pair[1]['front']
        mark('paired_constructor_and_original_normalization_complete')
        ctor=phases[-1]
        # Checksums include parameters AND buffers. No optimizer or parameter write
        # is permitted between this identity and the final after-backward identity.
        before=(state_digest(ft),state_digest(fx));versions=tuple((name,p._version) for f in (ft,fx) for name,p in f.named_parameters())
        for front in (ft,fx):front.work={key:0 for key in front.work}
        setup_counters={k:dict(v) for k,v in counters.items()}
        width=8+7;index=torch.arange(13538*width,dtype=torch.float64).reshape(13538,width)
        coefficients=.05*torch.sin(index*.013+.2)
        coefficients[:,0]=.2+.01*torch.cos(torch.arange(13538,dtype=torch.float64)*.003)
        parameters=tuple(p for front in (ft,fx) for p in front.parameters() if p.requires_grad)
        n_t=sum(1 for p in ft.parameters() if p.requires_grad)
        mark('before_forward_actual_cached_pair')
        input_sharing=S.new_input_sharing_ledger()
        loss=S._profile_partial(ft,fx,fields,coefficients,spec,train_teacher=True,
            input_ledger=input_sharing,guard=guard)
        if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite synthetic native loss')
        mark('after_forward_actual_cached_pair')
        gradients=torch.autograd.grad(loss,parameters,allow_unused=True)
        if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('nonfinite actual paired gradients')
        if not any(g is not None for g in gradients[:n_t]) or not any(g is not None for g in gradients[n_t:]):raise RuntimeError('both actual routes must participate in backward')
        mark('after_backward_actual_cached_pair')
        after=(state_digest(ft),state_digest(fx))
        if before!=after or versions!=tuple((name,p._version) for f in (ft,fx) for name,p in f.named_parameters()):raise RuntimeError('parameters/buffers changed without optimizer')
        underlying={k:{m:v[m]-setup_counters[k][m] for m in v} for k,v in counters.items()}
        work=dict(teacher=dict(ft.work),native=dict(fx.work))
        metrics=dict(underlying_rows=sum(v['rows'] for v in underlying.values()),
            underlying_read_calls=sum(v['read_calls'] for v in underlying.values()),
            logical_front_raw_batches=ft.work['raw_batches']+fx.work['raw_batches'])
        metrics['reused_row_equivalents']=2*952-metrics['underlying_rows']
        if input_sharing['enabled_field_pairs']!=3 or input_sharing['active_entries_after_context']!=0:
            raise RuntimeError('actual three-field paired cache did not close cleanly')
        for rule in card['paired_cache_counter_rules']:
            if metrics[rule['metric']]!=rule['expected']:raise RuntimeError('cached path counter contract failed: '+rule['metric'])
        # Data pinset remains the immutable recovery reference, not a copied list.
        recovery=Q.read_json(Q.owned(metadata['recovery']['path']));checked=0
        for binding in recovery['bindings']:
            if binding['case_id'] in TRIO and binding['target_manifest']==card['target_bank_manifest'] and binding['role'] in ('local','context','weights','geometry','rgb'):
                if digest(Q.owned(binding['physical_path']),deadline)!=binding['sha256']:raise ValueError('raw H pin changed after use')
                checked+=1
        for section in ('source_pins','metadata_pins'):
            for pin in card[section]:
                if digest(Q.owned(pin['path']),deadline)!=pin['sha256']:raise ValueError('source/metadata changed during probe')
        guard();last=phases[-1]['memory']['host'];baseline=ctor['memory']['host']
        result.update(status='PASS_ONE_CACHED_PAIRED_H_RESOURCE_ONLY',all_actual_gradients_finite=True,
            unused_gradient_parameters=sum(g is None for g in gradients),parameters_and_buffers_unchanged=True,
            gradient_norms=dict(teacher=sum(float(g.double().square().sum()) for g in gradients[:n_t] if g is not None)**.5,
                native=sum(float(g.double().square().sum()) for g in gradients[n_t:] if g is not None)**.5),
            work=work,input_sharing_ledger=input_sharing,setup_underlying_reads=setup_counters,paired_underlying_reads=underlying,cached_path_metrics=metrics,
            source_and_metadata_pins_unchanged=True,raw_H_members_reverified=checked,
            measured_increment=dict(baseline_phase=ctor['name'],baseline_current_RSS_bytes=baseline['RSS_bytes'],
                after_backward_process_peak_RSS_bytes=last['peak_RSS_bytes'],
                increment_bytes=max(0,last['peak_RSS_bytes']-baseline['RSS_bytes']) if baseline['RSS_bytes'] is not None else None,
                meaning='process peak minus identified paired-constructor currentRSS; includes prior setup highwater; no allocator reuse credit'),
            full_two_route_parameter_count=sum(p.numel() for p in parameters),
            scientific_status='Both full goals ACTIVE_UNPROVEN; no native/teacher fit or efficacy evidence',
            future_admission='requires actual new measurement PLUS RNA/solver/state/reserve additions; old1.921GB alone cannot admit paired shape',
            elapsed_worker_seconds=time.monotonic()-start)
        Q.atomic_json(directory/'result.json',result,deadline);Q.atomic_json(directory/'progress.json',dict(result,phase='TERMINAL'),deadline);return 0
    except BaseException as exc:
        result.update(status='FAILED_OR_UNADMITTED_NO_RETRY',phase=phase,error=repr(exc),traceback=traceback.format_exc(),next_stage='NONE_AUTOMATIC')
        Q.atomic_json(directory/'failure.json',result);Q.atomic_json(directory/'progress.json',dict(result,phase='TERMINAL'));return 1


def stop_owned(child):
    if child.poll() is not None:return
    if os.name=='nt':child.terminate()  # exact owned Popen handle; worker creates no children
    else:os.killpg(child.pid,signal.SIGKILL)
    try:child.wait(timeout=3)
    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=2)


def supervisor(args,card,card_sha,started):
    deadline=started+240;output=Q.owned(card['output_directory'])
    if output!=Q.owned('work/research_hub_20261016/paired_h_probe_v040/run02'):raise ValueError('one separately frozen new run02; run01 remains immutable')
    output.mkdir(parents=True,exist_ok=False)
    Q.atomic_json(output/'frozen_invocation.json',dict(card=card,card_sha256=card_sha,supervisor_pid=os.getpid(),deadline=deadline))
    cmd=[sys.executable,str(Path(__file__)),'--card',str(Q.owned(args.card)),'--expected-card-sha',card_sha,'--execute','--_worker','--_deadline',str(deadline)]
    options=dict(cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
    else:options['start_new_session']=True
    child=subprocess.Popen(cmd,**options)
    def drain():
        with (output/'owned_stdout.log').open('x',encoding='utf-8') as log:
            for line in child.stdout:log.write(line);log.flush()
    reader=threading.Thread(target=drain,daemon=True);reader.start();last=None;resource_stop=None
    while child.poll() is None and time.monotonic()<deadline:
        available=Q.host_memory()['free_bytes']
        if available<card['budget']['live_OS_reserve_bytes']:
            resource_stop=dict(available_host_bytes=available,reserve_bytes=card['budget']['live_OS_reserve_bytes'])
            stop_owned(child);break
        try:last=Q.read_json(output/'progress.json',live=True).get('phase')
        except (OSError,ValueError):pass
        time.sleep(.2)
    timed_out=child.poll() is None
    if timed_out:stop_owned(child)
    reader.join(timeout=2)
    terminal=dict(status='OWNED_PAIRED_PROBE_TERMINAL',supervisor_pid=os.getpid(),owned_child_pid=child.pid,
        returncode=child.returncode,timed_out=timed_out,last_phase=last,hard_seconds=240,
        elapsed_global_seconds=time.monotonic()-started,card_sha256=card_sha,next_stage='NONE_AUTOMATIC',live_resource_stop=resource_stop)
    Q.atomic_json(output/'supervisor.json',terminal)
    if timed_out:Q.atomic_json(output/'progress.json',dict(terminal,status='HARDWALL_TERMINAL'))
    if resource_stop:
        Q.atomic_json(output/'progress.json',dict(terminal,status='LIVE_OS_RESERVE_TERMINAL'))
        return 125
    return 124 if timed_out else child.returncode


def main():
    started=time.monotonic();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--card',default=DEFAULT_CARD);parser.add_argument('--expected-card-sha')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS);parser.add_argument('--_deadline',type=float,help=argparse.SUPPRESS)
    args=parser.parse_args();path=Q.owned(args.card);card=Q.read_json(path)
    if not args.execute and not args.validate_only:
        print(json.dumps(dict(status='DRAFT_NOT_RUN',numeric_reads=0,model_imports=0)));return 0
    deadline=args._deadline if args._worker else started+240
    try:card_sha=validate_card(card,path,args.expected_card_sha,deadline)
    except ValueError as exc:
        print(json.dumps(dict(status='REJECTED_BEFORE_HEAVY_IMPORTS_OR_NUMERIC_READS',reason=str(exc))));return 2
    if args.validate_only:return 0
    if args._worker:
        directory=Q.owned(card['output_directory']);auth=Q.read_json(directory/'frozen_invocation.json')
        if auth['supervisor_pid']!=os.getppid() or auth['deadline']!=args._deadline or auth['card_sha256']!=card_sha:raise ValueError('owned original supervisor identity')
        return worker(args,card,card_sha,directory)
    return supervisor(args,card,card_sha,started)


if __name__=='__main__':raise SystemExit(main())
