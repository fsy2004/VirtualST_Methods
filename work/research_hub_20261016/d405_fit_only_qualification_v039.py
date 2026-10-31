"""DRAFT fitting-only qualification, never runs implicitly.

Only ROOT-frozen exact card + --execute + expected SHA can start one owned
worker. No scientific ranking, held scores, card release or automatic next run.
Authoring/AST does not import model/data/torch modules or open numeric arrays.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
DEFAULT_CARD='work/research_hub_20261016/d405_fit_only_qualification_retry_v039.json'
TRIO=('A1','B1','D1')
FORBIDDEN=('C1','E1','F1','G2','H1')
GIB=1024**3


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def owned(relative):
    path=(ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):raise ValueError('path outside sole repository')
    return path


def read_json(path,live=False):
    # Windows live progress readers explicitly allow deletion sharing.
    if live and os.name=='nt':
        import msvcrt
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.restype=ctypes.c_void_p
        kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
        handle=kernel.CreateFileW(str(path),0x80000000,0x1|0x2|0x4,None,3,0x80,None)
        if handle==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_last_error(),'live read failed')
        fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
        with os.fdopen(fd,'r',encoding='utf-8-sig') as f:return json.load(f)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if isinstance(value,float):return value if math.isfinite(value) else None
    if value is None or isinstance(value,(str,int,bool)):return value
    return str(type(value).__name__)  # never dump tensor values into public JSON


def atomic_json(path,value,deadline=None):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    raw=(json.dumps(plain(value),indent=2)+'\n').encode()
    with temporary.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    for attempt in range(8):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==7 or deadline is not None and time.monotonic()>=deadline:raise
            time.sleep(min(.01*2**attempt,.1))


def host_memory():
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in
                ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        m=Memory();m.length=ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('GlobalMemoryStatusEx')
        class Process(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in
                ('peak_rss','rss','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
        p=Process();p.cb=ctypes.sizeof(p)
        kernel=ctypes.WinDLL('kernel32');kernel.GetCurrentProcess.restype=ctypes.c_void_p
        api=ctypes.WinDLL('psapi');api.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(Process),ctypes.c_ulong]
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb):raise OSError('GetProcessMemoryInfo')
        return dict(total_bytes=m.total,free_bytes=m.available,RSS_bytes=p.rss,peak_RSS_bytes=p.peak_rss)
    with open('/proc/meminfo') as f:info={x.split(':')[0]:int(x.split()[1])*1024 for x in f}
    import resource
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return dict(total_bytes=info['MemTotal'],free_bytes=info['MemAvailable'],RSS_bytes=None,peak_RSS_bytes=peak)


def postbinding_headroom(card):
    """Matched successful image increment + explicit NOT-yet-resident extras.

    Counts/masks already loaded at the measured postbinding baseline are NOT
    added again. No reusable-RSS credit: every arm gets a fresh OS process.
    This is a conservative qualification gate, not a training-memory theorem.
    """
    policy=card['budget']['postbinding_host_gate']
    if policy['recipe']!='matched_fullG_increment_plus_training_extras_v1':
        raise ValueError('explicit evidence-based host gate recipe required')
    increment=policy['probe_peak_RSS_bytes']-policy['probe_matched_ctor_RSS_bytes']
    if increment!=1921064960:raise ValueError('matched completed fullG image increment changed')
    nodes,genes=card['expected_native_nodes'],card['panel_gene_count']
    state=policy['live_state_copy_budget']*policy['state_unit_upper_bytes']
    RNA=policy['additional_native_loss_arrays']*nodes*genes*8
    solver=policy['R32_solver_teacher_workspace_bytes']
    reserve=policy['OS_allocator_unmeasured_reserve_bytes']
    required=increment+state+RNA+solver+reserve
    if (policy['state_unit_upper_bytes']<72*1024**2 or policy['live_state_copy_budget']<8
            or policy['additional_native_loss_arrays']<4 or solver<64*1024**2 or reserve<GIB
            or policy['required_postbinding_free_bytes']!=required):
        raise ValueError('qualification extras/reserve were omitted or arithmetic differs')
    return dict(required_free_bytes=required,image_increment_bytes=increment,
        additional_state_constructor_save_bytes=state,additional_RNA_native_loss_bytes=RNA,
        additional_R32_solver_teacher_bytes=solver,unmeasured_safety_reserve_bytes=reserve,
        already_resident_counts_masks_bytes=nodes*genes*9,
        resident_data_added_to_requirement_bytes=0,reusable_RSS_credit_bytes=0,
        interpretation='actual free RAM after binding compared with NEW incremental work; no counts double-count or allocator reuse assumption')


def validate_completed_probe(card):
    evidence=card['resource_evidence']
    result=read_json(owned(evidence['completed_fullG_probe']['path']))
    supervisor=read_json(owned(evidence['completed_fullG_supervisor']['path']))
    if (result.get('status')!='PASS_FULL_H_RESOURCE_SCOPE_ONLY_NO_SCIENTIFIC_FIT'
            or result.get('output_gene_count')!=13538 or sum(result['nodes'].values())!=952
            or result.get('all_gradients_finite') is not True or result.get('parameters_unchanged') is not True
            or result.get('RNA_read') is not False or result.get('optimizer_steps')!=0
            or supervisor.get('status')!='OWNED_CHILD_TERMINAL' or supervisor.get('returncode')!=0
            or supervisor.get('owned_child_pid')!=result.get('pid') or supervisor.get('hard_seconds')!=240):
        raise ValueError('only COMPLETED externally bounded fullG backward can ground this retry gate')
    baseline=next(p['rss_bytes'] for p in result['phases'] if p['name']=='original14_verified')
    peak=result['host_process_memory']['peak_wset']
    policy=card['budget']['postbinding_host_gate']
    if (baseline!=policy['probe_matched_ctor_RSS_bytes'] or peak!=policy['probe_peak_RSS_bytes']
            or result['source_pins']['d405_overlap_model_v039.py']!=evidence['required_linear_body_sha256']):
        raise ValueError('successful probe baseline/peak/source binding differs')
    postbinding_headroom(card)


def validate_card(card,path,expected):
    if Path.cwd().resolve()!=ROOT:raise ValueError('invoke from original sole repository CWD')
    if Path(card['repository_root']).resolve()!=ROOT:raise ValueError('qualification names a different repository')
    actual=sha(path)
    if not expected or actual!=expected:raise ValueError('exact --expected-card-sha required')
    if (card.get('status')!='ROOT_FROZEN_FITTING_ONLY' or card.get('root_execution_approved') is not True
            or card.get('required_solver_checks')!='ROOT_CONFIRMED'):
        raise ValueError('DRAFT_NOT_RUN: only ROOT may freeze/approve this qualification after required checks')
    if tuple(card['fitting_cases'])!=TRIO or tuple(card['forbidden_numeric_cases'])!=FORBIDDEN:
        raise ValueError('this qualification is EXACTLY A1/B1/D1 fitting-only')
    if card['panel_gene_count']!=13538 or card['expected_native_nodes']!=952:
        raise ValueError('no reduced panel/support universe')
    if (card['budget']['wall_seconds']!=900 or card['budget']['cuda_allocator_fraction']!=.60
            or card['budget']['free_RAM_min_bytes']<5*GIB or card['budget']['free_GPU_min_bytes']<4*GIB):
        raise ValueError('fixed bounded qualification resource contract')
    if [x['id'] for x in card['arms']]!=['C','R']:raise ValueError('two serial declared arms only')
    if card.get('worker_lifecycle')!='FRESH_OWNED_PROCESS_PER_ARM_SERIAL_ONE_GLOBAL_DEADLINE':
        raise ValueError('fresh per-arm lifetime required; no unproven reusable RSS credit')
    if not card.get('solver_check_receipts'):raise ValueError('ROOT must pin the required source-check receipts')
    if any(pin.get('case_id') not in TRIO for pin in card['fitting_input_pins']):
        raise ValueError('a forbidden numeric case appears in the runtime input-pin scope')
    for section in ('source_pins','metadata_pins','fitting_input_pins','original14_material_pins','solver_check_receipts','resource_evidence_pins'):
        for pin in card[section]:
            source=owned(pin['path'])
            if not source.is_file() or sha(source)!=pin['sha256']:raise ValueError('changed pin: '+pin['path'])
    if not any(p['path']==str(Path(__file__).relative_to(ROOT)).replace('\\','/') for p in card['source_pins']):
        raise ValueError('runner itself must be source-pinned')
    ignore=(ROOT/'.gitignore').read_text(encoding='utf-8-sig')
    if '/work/' not in ignore or '*.pt' not in ignore:raise ValueError('private runtime states must stay ignored, never Git-staged')
    validate_completed_probe(card)
    return actual


def emit(phase,**extra):
    print(json.dumps(plain(dict(owned_pid=os.getpid(),phase=phase,utc=datetime.now(timezone.utc).isoformat(),**extra))),flush=True)


def tensor_save(path,payload,torch):
    if path.exists():raise FileExistsError('immutable phase artifact already exists')
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.rename(temporary,path)
    return dict(path=path.name,bytes=path.stat().st_size,sha256=sha(path))


def selection_A8(fields,panel,torch,gene_block=256):
    """Fitting trio only: source-equal detection, within-source population var.

    Raw counts are not normalized or selected out of the native endpoint.
    Tie is exact case-sensitive symbol order. No H/count geometry oracle.
    """
    detection=torch.zeros(len(panel),dtype=torch.float64);variance=detection.clone()
    sources=sorted({t.source_id for t in fields})
    for begin in range(0,len(panel),gene_block):
        stop=min(begin+gene_block,len(panel))
        for source in sources:
            n=torch.zeros(stop-begin,dtype=torch.float64);positive=n.clone();first=n.clone();second=n.clone()
            for t in fields:
                if t.source_id!=source:continue
                mask=t.observed[:,begin:stop];y=torch.where(mask,t.counts[:,begin:stop],torch.zeros_like(t.counts[:,begin:stop]))
                n+=mask.sum(0);positive+=(y>0).sum(0);first+=y.sum(0);second+=y.square().sum(0)
            if not bool((n>0).all()):raise ValueError('A8 selection has an unsupported fitting gene')
            detection[begin:stop]+=positive/n/len(sources)
            variance[begin:stop]+=(second/n-(first/n).square()).clamp_min(0)/len(sources)
    order=sorted(range(len(panel)),key=lambda g:(-float(detection[g]),-float(variance[g]),panel[g]))
    chosen=order[:8]
    return tuple(panel[g] for g in chosen),dict(rule='source-equal observed detection DESC, source-equal within-source population count variance DESC, exact symbol ASC',
        sources=sources,all_native_genes_retained=len(panel),gene_block=gene_block,
        selected=[dict(symbol=panel[g],panel_index=g,detection=float(detection[g]),within_source_population_variance=float(variance[g])) for g in chosen],
        ranking_diagnostic_SHA256=hashlib.sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest(),
        scope='FITTING_TRIO_ONLY; SAME ordered A8 for both arms; not a biological or scientific method ranking')


def norm_diagnostics(state,torch):
    groups={};delta=0.
    for name,x in state['predictor_tensors'].items():
        if not x.is_floating_point():continue
        if name in ('configurations','spins','walsh_basis','edge_statistics'):continue
        group='tail' if name.startswith('encoder.tail.') else 'projection' if name.startswith('encoder.projection.') else 'whole_H_context' if name.startswith('encoder.context.') else 'scaler' if name.startswith('encoder.derived_') else 'body_native_teacher_parameters'
        g=groups.setdefault(group,dict(elements=0,squared_L2=0.,max_abs=0.))
        g['elements']+=x.numel();g['squared_L2']+=float(x.double().square().sum());g['max_abs']=max(g['max_abs'],float(x.abs().max()) if x.numel() else 0.)
        if name.startswith('encoder.tail.'):
            original=state['original_tail_tensors'][name[len('encoder.tail.'):]]
            delta+=float((x.double()-original.double()).square().sum())
    for value in groups.values():value['L2']=math.sqrt(value.pop('squared_L2'))
    return dict(state_tensor_groups=groups,tail_delta_L2=math.sqrt(delta),
                interpretation='fitting-state scale/bounds diagnostics, not latent identification or scientific efficacy')


def solver_diagnostics(value):
    summary=dict(accepted_flags=0,rejected_flags=0,max_finite_projected_KKT=None,bound_hits=0,native_solver_receipts=0)
    def walk(x,key=''):
        if isinstance(x,dict):
            if str(x.get('kind','')).startswith('batched_'):summary['native_solver_receipts']+=1
            for k,v in x.items():walk(v,k)
        elif isinstance(x,(list,tuple)):
            for v in x:walk(v,key)
        elif key in ('accepted','accepted_global') and isinstance(x,bool):
            summary['accepted_flags' if x else 'rejected_flags']+=1
        elif ('KKT' in key or 'projected_gradient' in key) and isinstance(x,(float,int)) and math.isfinite(x):
            summary['max_finite_projected_KKT']=max(summary['max_finite_projected_KKT'] or 0.,float(x))
        elif key in ('bound_hits','retained_bound_hits') and isinstance(x,int):summary['bound_hits']+=x
    walk(value)
    return summary


def capture_partial(exc,run_dir,arm,card_sha,torch):
    """Failure evidence only; interrupted proposals are NEVER declared accepted."""
    payload=dict(card_sha256=card_sha,arm=arm,status='INTERRUPTED_UNVERIFIED_STATE_NOT_A_SCIENTIFIC_RESULT',frames=[])
    seen=set();tb=exc.__traceback__
    while tb:
        frame=tb.tb_frame;name=frame.f_globals.get('__name__','')
        if name.startswith('work.research_hub_20261016.d405_'):
            item=dict(module=name,function=frame.f_code.co_name,line=tb.tb_lineno)
            for key in ('events','trace','blocks','report'):
                if key in frame.f_locals and isinstance(frame.f_locals[key],(list,dict)):
                    item[key]=frame.f_locals[key]
            model=frame.f_locals.get('model') or frame.f_locals.get('predictor')
            if model is not None and hasattr(model,'state_dict') and id(model) not in seen:
                seen.add(id(model));item['unverified_model_tensors']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            teacher=frame.f_locals.get('teacher')
            if teacher is not None and hasattr(teacher,'state_dict') and id(teacher) not in seen:
                seen.add(id(teacher));item['private_teacher_tensors']={k:v.detach().cpu().clone() for k,v in teacher.state_dict().items()}
            payload['frames'].append(item)
        tb=tb.tb_next
    return tensor_save(run_dir/(arm+'_interrupted_unverified.pt'),payload,torch)


def worker(args,card,card_sha,run_dir):
    # Heavy imports/real fitting ONLY behind ROOT-frozen + explicit execute gate.
    import torch
    from dataclasses import replace
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016 import d405_full_h_fit_v039 as F
    from work.research_hub_20261016 import d405_full_native_solver_v039 as S
    from work.research_hub_20261016 import d405_conditional_moment_v039 as R
    from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig
    from work.research_hub_20261016.d405_overlap_initialization_v039 import SpectralSpec
    from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
    from work.research_hub_20261016.d405_pgf_gmm_v039 import WeightingSpec
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_full_panel_data_v039 import load_fitting_counts
    deadline=args._deadline;started=time.monotonic();phase='runtime';arm=args._arm;artifacts=[]
    if arm not in ('C','R'):raise ValueError('one explicit owned worker arm only')
    last_pulse=[0.]
    stop_watchdog=threading.Event();budget_interrupt=[False]
    def interruption_watchdog():
        # Reserve only the final five seconds for partial-state publication;
        # hard supervisor work deadline remains the original900s, no extension.
        import _thread
        if not stop_watchdog.wait(max(0.,deadline-time.monotonic()-5.)):
            budget_interrupt[0]=True;_thread.interrupt_main()
    threading.Thread(target=interruption_watchdog,daemon=True).start()
    def memory():
        host=host_memory()
        free,total=torch.cuda.mem_get_info(0)
        return dict(host=host,GPU_free_bytes=free,GPU_total_bytes=total,
                    own_GPU_allocated_bytes=torch.cuda.memory_allocated(0),own_GPU_reserved_bytes=torch.cuda.memory_reserved(0),
                    own_GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),own_GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    def guard():
        if time.monotonic()>=deadline:raise TimeoutError('original900s fitting-only deadline, no automatic extension')
        if torch.cuda.memory_allocated(0)>card['budget']['cuda_allocator_fraction']*torch.cuda.get_device_properties(0).total_memory:
            raise MemoryError('own CUDA allocator cap exceeded')
        if time.monotonic()-last_pulse[0]>15:
            pulse()
    def pulse(status='RUNNING',**extra):
        last_pulse[0]=time.monotonic()
        value=dict(status=status,phase=phase,arm=arm,owned_pid=os.getpid(),card_sha256=card_sha,
                   elapsed_worker_seconds=time.monotonic()-started,deadline_remaining_seconds=max(0.,deadline-time.monotonic()),
                   memory=memory(),completed_artifacts=artifacts,**extra)
        atomic_json(run_dir/'progress.json',value,deadline);emit(phase,arm=arm,status=status,remaining=value['deadline_remaining_seconds'])
    def set_phase(name):
        nonlocal phase
        phase=name;pulse();guard()
    def checkpoint(name,payload):
        guard();record=tensor_save(run_dir/name,dict(card_sha256=card_sha,payload=payload),torch)
        artifacts.append(record);pulse();guard()
    try:
        if not sys.version.startswith('3.12') or str(torch.__version__)!=card['runtime']['torch_version']:
            raise ValueError('explicit qualified Python/Torch runtime differs')
        if not torch.cuda.is_available():raise RuntimeError('explicit cuda:0 required, no silent CPU fallback')
        torch.cuda.init();torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(card['budget']['cuda_allocator_fraction'],0)
        torch.cuda.reset_peak_memory_stats(0)  # AFTER initialization, unlike old checker failure.
        torch.set_num_threads(card['runtime']['torch_threads'])
        set_phase(arm+'.initial_5GiB_resource_gate')
        if host_memory()['free_bytes']<card['budget']['free_RAM_min_bytes'] or torch.cuda.mem_get_info(0)[0]<card['budget']['free_GPU_min_bytes']:
            raise MemoryError('initial free RAM>=5GiB and GPU>=4GiB gate failed')
        preflight_memory=memory()
        set_phase('load_original14')
        original,origin,receipt=load_original14(run_dir/'original14_receipt.json')
        set_phase('bind_TRIO_FULL13538')
        metadata={x['id']:x for x in card['metadata_pins']}
        fields=[]
        for case in TRIO:
            guard()
            h=H.full_field_from_recovery(repository_root=ROOT,recovery_path=metadata['recovery']['path'],
                expected_recovery_sha256=metadata['recovery']['sha256'],F_audit_path=metadata['F_audit']['path'],
                expected_F_audit_sha256=metadata['F_audit']['sha256'],case_id=case,target_manifest=card['target_bank_manifest'])
            # Exact same public provider/type; wrapper adds deadline checks only,
            # does not replace inputs/recipes/rows or bypass SHA verification.
            original_read=h.provider.read_rows
            def checked_read(start,stop,read=original_read):guard();return read(start,stop)
            h.provider.read_rows=checked_read
            fields.append(load_fitting_counts(h,case,allowed_training_cases=TRIO,
                panel_path=metadata['panel']['path'],expected_panel_sha256=metadata['panel']['sha256'],
                audit_path=metadata['F_audit']['path'],expected_audit_sha256=metadata['F_audit']['sha256'],
                repository_root=ROOT,authorization_id=card['qualification_id']))
        fields=tuple(fields);panel=fields[0].panel
        nodes=sum(len(t.h.support_ids) for t in fields);entries=sum(int(t.observed.sum()) for t in fields)
        if nodes!=952 or len(panel)!=13538 or entries!=card['expected_observed_native_entries']:
            raise ValueError('original complete panel/nodes/masks changed; no shrink/exclusion allowed')
        contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),
            tuple(sorted(t.source_id for t in fields)),tuple(card['excluded_source_keys']),card['grouping_provenance'])
        contract.validate(fields)
        set_phase('FITTING_ONLY_A8_selection')
        auxiliary,selection=selection_A8(fields,panel,torch)
        atomic_json(run_dir/'auxiliary_selection.json',dict(card_sha256=card_sha,**selection),deadline)
        binding=dict(cases=list(TRIO),source_ids=[t.source_id for t in fields],nodes=nodes,genes=len(panel),observed_native_entries=entries,
                     unobserved_entries=nodes*len(panel)-entries,auxiliary=list(auxiliary),
                     training_signatures=[F.training_signature(t) for t in fields],held_numeric_reads=0)
        atomic_json(run_dir/'input_binding.json',binding,deadline)
        set_phase(arm+'.postbinding_incremental_resource_gate')
        gate=postbinding_headroom(card);postbinding_memory=memory()
        gate.update(postbinding_baseline_RSS_bytes=postbinding_memory['host']['RSS_bytes'],
                    postbinding_peak_RSS_bytes=postbinding_memory['host']['peak_RSS_bytes'],
                    actual_free_bytes=postbinding_memory['host']['free_bytes'],
                    actual_GPU_free_bytes=postbinding_memory['GPU_free_bytes'],
                    accepted=postbinding_memory['host']['free_bytes']>=gate['required_free_bytes']
                             and postbinding_memory['GPU_free_bytes']>=card['budget']['free_GPU_min_bytes'])
        atomic_json(run_dir/'postbinding_resource_gate.json',dict(card_sha256=card_sha,**gate),deadline)
        if not gate['accepted']:
            raise MemoryError('postbinding matched-increment + quantified training extras/reserve gate failed; inputs/budget unchanged')
        summaries={}
        for arm_card in [next(a for a in card['arms'] if a['id']==arm)]:
            set_phase(arm+'.initial_original_full_frontend')
            full_config=H.FullHConfig(representation=arm_card['R'],unit_batch=4,checkpoint_tail=True,
                tail_trainable=True,allow_constructed=False,context_policy='shared_tail',device='cuda:0',attention_backend='sdpa')
            shared=F.make_shared_front(fields,contract,original,origin,config=full_config,seed=card['seed'])
            front=shared['front']
            checkpoint(arm+'_initial_full_front.pt',dict(config=asdict_safe(full_config),origin=origin,
                state={k:v.detach().clone() for k,v in front.state_dict().items()},initial_front_signature=shared['initial_front_signature'],
                scaler_fields=front.scaler_fitting_fields,raw_recipe_hash=front.raw_recipe_hash,initial_work=shared['initial_work']))
            set_phase(arm+'.complete_warm')
            if arm=='C':
                spec=S.FullWalshFitSpec(**arm_card['fit_spec'])
                spectral=SpectralSpec(**arm_card['spectral_spec'])
                warm=F.make_full_walsh_warm(fields,contract,shared,auxiliary,
                    config=OverlapConfig(programmes=3,representation=8),spec=spec,spectral_spec=spectral)
            else:
                spec=S.FullFitSpec(**arm_card['fit_spec'])
                directions=R.DirectionSpec(**arm_card['direction_spec'])
                warm=R.make_warm_start(fields,contract,shared,auxiliary,config=ModelConfig(K=32),spec=spec,direction_spec=directions)
            checkpoint(arm+'_completed_warm.pt',warm)
            set_phase(arm+'.continue_fixed_diagnostic_fit')
            if arm=='C':outcome=F.fit_full_walsh_from_warm(warm,fields,contract,spec=spec)
            else:outcome=R.fit_conditional_moment(fields,contract,warm=warm,spec=spec,
                weighting_spec=WeightingSpec(mode='full',shrinkage=.25,jitter=.001))
            checkpoint(arm+'_completed_fit.pt',outcome)
            H.save_prediction(run_dir/(arm+'_prediction_state.pt'),outcome['prediction_state'])
            artifacts.append(dict(path=arm+'_prediction_state.pt',bytes=(run_dir/(arm+'_prediction_state.pt')).stat().st_size,
                                  sha256=sha(run_dir/(arm+'_prediction_state.pt'))))
            summaries[arm]=dict(status='FINITE_FITTING_ONLY_COMPLETED',R=arm_card['R'],
                initial_train_composite=outcome['report']['initial_objective'],final_train_composite=outcome['report']['final_objective'],
                native_TRAIN_components=outcome['report']['components'],method_norms=norm_diagnostics(outcome['prediction_state'],torch),
                solver_diagnostics=solver_diagnostics(outcome['report']),memory=memory(),
                scope='training diagnostics only; no held predictions/scores, method ranking, tuning or20percent adjudication')
            atomic_json(run_dir/(arm+'_diagnostics.json'),summaries[arm],deadline)
            pulse()
            del outcome,warm,shared,front,spec
            gc.collect();torch.cuda.empty_cache();guard()
        guard();phase='COMPLETE'
        result=dict(status='FITTING_ONLY_QUALIFICATION_COMPLETED',card_sha256=card_sha,owned_pid=os.getpid(),binding=binding,
            auxiliary_selection=selection,arms=summaries,artifacts=artifacts,memory=memory(),
            preflight_memory=preflight_memory,postbinding_memory=postbinding_memory,postbinding_gate=gate,
            worker_lifecycle='fresh process for this arm only; repeated binding/selection/imports charged globally',
            elapsed_worker_seconds=time.monotonic()-started,scientific_fit_interpretation='first real RNA optimization, fitting-only technical qualification; not independent scientific validation',
            held_numeric_reads=0,held_predictions=0,held_scores=0,scientific_ranking='NONE',twenty_percent_adjudication='NOT_PERFORMED',next_stage='NONE_AUTOMATIC')
        atomic_json(run_dir/'result.json',result,deadline);pulse('COMPLETE');stop_watchdog.set();return 0
    except BaseException as exc:
        stop_watchdog.set()
        failure=dict(status='FAILED_STOPPED_NO_NEXT_ARM_OR_STAGE',card_sha256=card_sha,owned_pid=os.getpid(),phase=phase,arm=arm,
            error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),completed_artifacts=artifacts,
            elapsed_worker_seconds=time.monotonic()-started,held_numeric_reads=0,next_stage='NONE_AUTOMATIC',
            original_budget_interruption_requested=budget_interrupt[0])
        try:failure['partial_unverified']=capture_partial(exc,run_dir,arm,card_sha,torch)
        except BaseException as saving:failure['partial_save_failure']=repr(saving)
        try:failure['memory']=memory()
        except BaseException:pass
        atomic_json(run_dir/'failure.json',failure)
        # Terminal receipt replaces stale RUNNING even when the failure occurs
        # at a gate, and does not need a working CUDA context or spare deadline.
        atomic_json(run_dir/'progress.json',dict(status='FAILED_TERMINAL',phase=phase,arm=arm,
            owned_pid=os.getpid(),card_sha256=card_sha,error_type=type(exc).__name__,error=str(exc),
            completed_artifacts=artifacts,authoritative_failure='failure.json',next_stage='NONE_AUTOMATIC'))
        emit('FAILED',arm=arm,error_type=type(exc).__name__,error=str(exc));return 1


def asdict_safe(value):
    from dataclasses import asdict
    return asdict(value)


def supervisor(args,card,card_sha,started):
    deadline=started+900
    output=owned(card['output_directory'])
    allowed=owned('work/research_hub_20261016/fit_only_qualification_v039')
    if not output.is_relative_to(allowed) or output.name!='run02':raise ValueError('ROOT-defined fresh run02 only; run01 immutable')
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'frozen_invocation.json',dict(card_sha256=card_sha,card=card,supervisor_pid=os.getpid(),
        status='FRESH_SERIAL_ARM_WORKERS_START',original_global_deadline_monotonic=deadline))
    receipts=[];results={};first_binding=None;first_selection=None
    def finish(status,returncode,last=None):
        value=dict(status=status,supervisor_pid=os.getpid(),owned_arm_workers=receipts,
            elapsed_serial_seconds=time.monotonic()-started,original_global_seconds=900,
            last_progress=last,completed_phase_artifacts_preserved=True,
            active_interrupted_phase_unverified=True,next_stage='NONE_AUTOMATIC',card_sha256=card_sha)
        atomic_json(output/'supervisor.json',value)
        atomic_json(output/'progress.json',dict(value,phase='TERMINAL',terminal=True))
        emit(status,elapsed=value['elapsed_serial_seconds'])
        return returncode
    for arm in ('C','R'):
        if time.monotonic()>=deadline:return finish('WALL_BUDGET_STOPPED_BEFORE_NEXT_ARM',124)
        arm_dir=output/arm;arm_dir.mkdir(exist_ok=False)
        cmd=[sys.executable,str(Path(__file__)), '--card',str(owned(args.card)),'--execute','--expected-card-sha',card_sha,
             '--_worker','--_arm',arm,'--_deadline',str(deadline)]
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',bufsize=1)
        emit('SUPERVISOR_FRESH_OWNED_ARM',arm=arm,child_pid=child.pid,supervisor_pid=os.getpid(),global_remaining=deadline-time.monotonic())
        def drain(stream=child.stdout,directory=arm_dir):
            with (directory/'owned_worker_stdout.log').open('x',encoding='utf-8') as log:
                for line in stream:log.write(line);log.flush();print(line,end='',flush=True)
        reader=threading.Thread(target=drain,daemon=True);reader.start();last=None
        while child.poll() is None and time.monotonic()<deadline:
            try:
                progress=read_json(arm_dir/'progress.json',live=True)
                last=dict(phase=progress.get('phase'),arm=progress.get('arm'),status=progress.get('status'),owned_pid=child.pid)
                atomic_json(output/'progress.json',dict(status='ARM_RUNNING',supervisor_pid=os.getpid(),
                    active=last,original_global_remaining_seconds=max(0.,deadline-time.monotonic())),deadline)
            except (OSError,ValueError):pass
            time.sleep(.2)
        timed_out=child.poll() is None
        if timed_out:
            # Exact owned handle only. This hard deadline also covers a C++
            # backward which cannot reach an ordinary Python read/end check.
            child.terminate()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        reader.join(timeout=2)
        receipt=dict(arm=arm,owned_worker_pid=child.pid,returncode=child.returncode,
            elapsed_global_seconds=time.monotonic()-started,timed_out=timed_out,last_progress=last,
            lifecycle='process terminated before another arm may start; no allocator reuse credit')
        receipts.append(receipt);atomic_json(arm_dir/'supervisor.json',receipt)
        if timed_out:
            atomic_json(arm_dir/'progress.json',dict(status='WALL_BUDGET_TERMINAL',phase='TERMINAL',arm=arm,
                owned_pid=child.pid,returncode=child.returncode,completed_artifacts_preserved=True,next_stage='NONE_AUTOMATIC'))
            return finish('WALL_BUDGET_STOPPED_NO_NEXT_ARM_OR_STAGE',124,last)
        if child.returncode!=0:
            # failure.json, exit code and this terminal record supersede any
            # stale RUNNING snapshot. Never continue the other arm on failure.
            atomic_json(arm_dir/'progress.json',dict(status='WORKER_FAILED_TERMINAL',phase='TERMINAL',arm=arm,
                owned_pid=child.pid,returncode=child.returncode,authoritative_failure='failure.json',next_stage='NONE_AUTOMATIC'))
            return finish('WORKER_FAILED_STOPPED_NO_NEXT_ARM_OR_STAGE',child.returncode or 1,last)
        try:
            result=read_json(arm_dir/'result.json')
            if result['status']!='FITTING_ONLY_QUALIFICATION_COMPLETED' or set(result['arms'])!={arm}:
                raise ValueError('fresh arm worker did not complete its exact declared arm')
            binding=result['binding'];selection=result['auxiliary_selection']
            if first_binding is None:first_binding=binding;first_selection=selection
            elif binding!=first_binding or selection!=first_selection:
                raise ValueError('independent arm inputs/A8/signatures differ; do not aggregate or rank')
            results[arm]=result
        except BaseException as exc:
            atomic_json(output/'aggregate_failure.json',dict(status='FAILED_INPUT_OR_SELECTION_IDENTITY',arm=arm,error=repr(exc)))
            return finish('AGGREGATE_IDENTITY_FAILED_NO_NEXT_STAGE',1,last)
    aggregate=dict(status='FITTING_ONLY_QUALIFICATION_COMPLETED',card_sha256=card_sha,
        worker_lifecycle=card['worker_lifecycle'],owned_workers=receipts,input_binding_identical=True,
        A8_selection_identical=True,binding=first_binding,auxiliary_selection=first_selection,
        arms={arm:results[arm]['arms'][arm] for arm in ('C','R')},
        elapsed_serial_seconds=time.monotonic()-started,held_numeric_reads=0,held_predictions=0,held_scores=0,
        scientific_ranking='NONE',twenty_percent_adjudication='NOT_PERFORMED',next_stage='NONE_AUTOMATIC')
    atomic_json(output/'result.json',aggregate)
    return finish('BOTH_FRESH_ARM_WORKERS_COMPLETED_NO_NEXT_STAGE',0)


def main():
    invocation_started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--card',default=DEFAULT_CARD);p.add_argument('--execute',action='store_true')
    p.add_argument('--expected-card-sha');p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--_arm',choices=('C','R'),help=argparse.SUPPRESS)
    p.add_argument('--_deadline',type=float,help=argparse.SUPPRESS);args=p.parse_args()
    path=owned(args.card);card=read_json(path)
    if not args.execute:
        emit('DRAFT_NOT_RUN',status=card.get('status'),instruction='ROOT must inspect/freeze; no models/data imported');return 0
    card_sha=validate_card(card,path,args.expected_card_sha)
    if args._worker:
        if args._deadline is None or args._arm is None or not 0<args._deadline-time.monotonic()<=900:
            raise ValueError('owned original supervisor deadline required')
        arm_dir=owned(card['output_directory'])/args._arm
        if not arm_dir.is_dir():raise ValueError('owned fresh arm directory must be created by supervisor')
        return worker(args,card,card_sha,arm_dir)
    return supervisor(args,card,card_sha,invocation_started)


if __name__=='__main__':raise SystemExit(main())
