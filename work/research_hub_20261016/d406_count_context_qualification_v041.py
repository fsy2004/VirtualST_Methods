"""Current Count/context/ridge fitting-only consumer. Import is inert.

Real execution requires a separately ROOT_FROZEN card and its external SHA.
Prepared H and fitting bodies use different resources and fresh processes.
Accepted core checkpoints are salvage, never trainer resume or deployment state.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

if os.name=='nt':
    import ctypes
    from ctypes import wintypes as W
    class _WinProcessCounters(ctypes.Structure):
        _fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(k,ctypes.c_size_t) for k in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
    class _WinMemoryStatus(ctypes.Structure):
        _fields_=[('length',W.DWORD),('load',W.DWORD)]+[(k,ctypes.c_ulonglong) for k in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    # Independent DLL wrappers prevent another canonical module's typed pointer
    # signature from replacing ours on a shared ctypes.windll function object.
    _WIN_KERNEL32=ctypes.WinDLL('kernel32',use_last_error=True)
    _WIN_PSAPI=ctypes.WinDLL('psapi',use_last_error=True)
    _WIN_OPEN_PROCESS=_WIN_KERNEL32.OpenProcess
    _WIN_OPEN_PROCESS.argtypes=[W.DWORD,W.BOOL,W.DWORD];_WIN_OPEN_PROCESS.restype=W.HANDLE
    _WIN_CLOSE_HANDLE=_WIN_KERNEL32.CloseHandle
    _WIN_CLOSE_HANDLE.argtypes=[W.HANDLE];_WIN_CLOSE_HANDLE.restype=W.BOOL
    _WIN_GET_PROCESS_MEMORY_INFO=_WIN_PSAPI.GetProcessMemoryInfo
    _WIN_GET_PROCESS_MEMORY_INFO.argtypes=[W.HANDLE,ctypes.POINTER(_WinProcessCounters),W.DWORD];_WIN_GET_PROCESS_MEMORY_INFO.restype=W.BOOL
    _WIN_GLOBAL_MEMORY_STATUS_EX=_WIN_KERNEL32.GlobalMemoryStatusEx
    _WIN_GLOBAL_MEMORY_STATUS_EX.argtypes=[ctypes.POINTER(_WinMemoryStatus)];_WIN_GLOBAL_MEMORY_STATUS_EX.restype=W.BOOL

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from work.research_hub_20261016.d406_worker_contract_v042 import (
    validate_identity, linux_memory, linux_available, budget_usage, update_peaks)
CASES = ('A1', 'B1', 'D1')
PINNED = {
    'd406_worker_contract_v042.py': '8ebed132019a0b36d1df8489b7e1263e7ceb325f4b87543a1908b2dc4faa0bb8',
    'd405_countfield_whole_v040.py': '864b25f6933cf6f85a4ba4b6bef2fdfe0f9ecbcd5b98e0e16e461a7eae5728c2',
    'd405_countfield_context_v040.py': 'ab978f5df9cdf265f618c08080b89ea7707d89a8c68fcfbd0dbe06023ac1ed69',
    'd406_fit_control_v041.py': 'b4e016971029dc807e756962547ede36b6b75171837cf3686da73ec6d88ae0bb',
    'd406_teacher_H_solver_v041.py': 'ab290b5d240094f59b8aba2e12985b916cd5303bbba87f8d8d3cf7d1db855c5d',
    'd406_adaptive_native_head_v041.py': 'd9e6bdd9273ec4dfdace7bf94365273a141c37d1e1ef55b4158580ef515a3770'}
PHASES = {'bind': 300, 'teacher': 1200, 'count': 900, 'context': 1800, 'ridge': 600}
GIB = 1024**3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''): h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def source_hashes():
    return {name: sha(HERE/name) for name in [Path(__file__).name, *PINNED]}


def checked_sources(expected):
    actual = source_hashes()
    if any(actual[k] != v for k, v in PINNED.items()): raise ValueError('current scientific source drift')
    if actual != expected: raise ValueError('runner/current source seal differs')
    return actual


def owned(path):
    p = (ROOT/path).resolve()
    if not p.is_relative_to(ROOT): raise ValueError('path escapes sole repository')
    return p


def atomic_json(path, value, deadline=None):
    data = json.dumps(value, indent=2, allow_nan=False).encode()
    if len(data) > 2*1024**2: raise ValueError('bounded metadata exceeds2MiB')
    tmp = Path(str(path)+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    end = min(time.monotonic()+2, deadline) if deadline else time.monotonic()+2
    while True:
        try: os.replace(tmp, path); return
        except PermissionError:
            if time.monotonic() >= end: raise
            time.sleep(.02)


def save_new(path, value):
    import torch
    # Exclusive names preserve all previous accepted states and failed evidence.
    with Path(path).open('xb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    return {'file': Path(path).name, 'sha256': sha(path), 'bytes': Path(path).stat().st_size}


def load_private(directory, record):
    import torch
    p = Path(directory)/record['file']
    if p.resolve().parent != Path(directory).resolve() or p.stat().st_size != record['bytes'] or sha(p) != record['sha256']:
        raise ValueError('private artifact identity differs')
    if p.stat().st_size > 512*1024**2: raise ValueError('private artifact512MiB cap')
    return torch.load(p, map_location='cpu', weights_only=True)


def read_card(path, expected_sha, mode):
    p = owned(path)
    if sha(p) != expected_sha: raise ValueError('external card seal differs')
    card = json.loads(p.read_text(encoding='utf-8-sig'))
    if card.get('status') != 'ROOT_FROZEN' or card.get('root_execution_approved') is not True:
        raise ValueError('DRAFT/no execution authorization')
    validate_identity(ROOT,card)
    if card.get('mode') != mode: raise ValueError('execution mode differs')
    if tuple(card.get('fitting_cases', [])) != CASES or card.get('held_numeric_reads') != 0:
        raise ValueError('F3-only fitting boundary')
    checked_sources(card['source_hashes'])
    # Actual transitive source/metadata pins are frozen by ROOT; never hash inputs
    # before execution admission. They are not part of authoring checks.
    required = {'d405_full_h_v039.py', 'd405_full_h_original14_v039.py',
                'd405_full_descriptor_ridge_v040.py', 'd405_full_panel_data_v039.py',
                'd405_native_certificates_v040.py'}
    pins = card.get('source_pins', [])
    if not required <= {Path(r['path']).name for r in pins}: raise ValueError('incomplete source closure')
    for rec in pins:
        if sha(owned(rec['path'])) != rec['sha256']: raise ValueError('dependency source drift')
    budget = card['budget']
    if mode == 'fit':
        if (not 0<budget['hard_seconds']<=5400 or not 0<budget['private_bytes']<=8*GIB or budget['live_available_bytes']<2*GIB or
            budget['reserve_seconds']<15 or set(budget['phases'])!=set(PHASES) or
            any(not 0<budget['phases'][k]<=v for k,v in PHASES.items()) or not 3*GIB<=budget['startup_available_bytes']<=5*GIB):
            raise ValueError('fit resource contract exceeds fixed ceilings')
        if budget['startup_available_bytes']<5*GIB:
            rationale=card.get('startup_gate_rationale') or {}
            if rationale.get('before_outcome_authorization') is not True or rationale.get('approved_startup_available_bytes')!=budget['startup_available_bytes']:
                raise ValueError('ROOT before-outcome startup revision required')
            rec=rationale.get('receipt',{});rp=owned(rec['path'])
            if sha(rp)!=rec['sha256']: raise ValueError('current-body resource receipt seal differs')
            price=json.loads(rp.read_text(encoding='utf-8-sig'))
            if (price.get('status')!='RESOURCE_PRIMITIVES_ONLY' or price.get('source_hashes')!=card['source_hashes'] or
                price.get('prepared_manifest_sha256')!=card['prepared_manifest_sha256'] or price.get('H_supports')!=952 or
                price.get('synthetic_count_shape')!=[952,13538] or price.get('real_RNA_reads')!=0 or price.get('optimizer_updates')!=0 or
                price.get('fit_admission') is not False or len(price.get('events',[]))<7):
                raise ValueError('actual CURRENT-body resource receipt required; old staged probe invalid')
        if card['count_spec']['states'] != 8 or card['count_spec']['seed'] != 405 or card['count_spec']['native_ridge'] != .01 or card['count_spec']['native_kl_delta'] != .05:
            raise ValueError('fixed Count contract')
        if card['context_spec']['seed'] != 405 or card['context_spec']['native_ridge'] != .01 or card['ridge'] != .01:
            raise ValueError('same native lambda and seed')
        c,g=card['count_spec'],card['context_spec']
        if c.get('teacher_h_solver','legacy')=='compact_pqn':
            if not 1<=c['teacher_steps']<=40:raise ValueError('PQN outer cap40')
            for key,limit in [('teacher_h_inner_steps',64),('teacher_h_memory',8),('teacher_h_quadratic_steps',30),('teacher_h_armijo_trials',20),('teacher_h_max_calls',2000000)]:
                if type(c.get(key)) is not int or not 1<=c[key]<=limit:raise ValueError('explicit PQN total/inner work cap '+key)
        elif c.get('teacher_h_solver','legacy')!='legacy' or c['teacher_steps']>200 or c['teacher_steps']*c['teacher_h_steps']*c['backtracks']>2000:
            raise ValueError('finite legacy teacher work caps')
        if c['native_steps']*c['backtracks']>2000 or (g['native_steps']+g['distill_steps'])*g['backtracks']>2000 or max(c['native_qp_steps'],g['native_qp_steps'])>4096:
            raise ValueError('finite objective/gradient/head work caps')
    else:
        if budget != dict(hard_seconds=300, startup_available_bytes=3*GIB, private_bytes=3*GIB, live_available_bytes=2*GIB,
                          gpu_free_bytes=4*GIB, gpu_fraction=.6, reserve_seconds=15): raise ValueError('prep resource contract differs')
        if card['front_config']['unit_batch'] != 4 or card['front_config']['device'] != 'cuda:0' or card['front_config']['tail_trainable']:
            raise ValueError('frozen original14 prep contract')
    admission=card.get('execution_admission_ref')
    if not isinstance(admission,dict) or set(admission)!={'path','sha256'} or sha(owned(admission['path']))!=admission['sha256']:
        raise ValueError('separate byte-pinned root admission required')
    for key,relative in [('original_ancestry_bundle','work/research_hub_20261016/image_study_grouped_local_v003/run01/study/fixed_wideK/model/bundle.json'),
                         ('original_prefix_bank','work/research_hub_20261016/image_study_grouped_local_v003/run01/shared_bank/bank.json')]:
        pin=card['metadata'][key]
        if owned(pin['path'])!=owned(relative) or sha(owned(pin['path']))!=pin['sha256']:
            raise ValueError('original14 namespace metadata seal differs')
    return card


def h_fields(card, control):
    from work.research_hub_20261016 import d405_full_h_v039 as H
    meta = card['metadata']
    fields = []
    for case in CASES:
        control.check('H.binding.before')
        h = H.full_field_from_recovery(repository_root=ROOT, recovery_path=meta['recovery']['path'],
            expected_recovery_sha256=meta['recovery']['sha256'], F_audit_path=meta['F_audit']['path'],
            expected_F_audit_sha256=meta['F_audit']['sha256'], case_id=case, target_manifest=card['target_bank_manifest'])
        raw_read = h.provider.read_rows
        def bounded_read(start, stop, read=raw_read):
            control.check('H.unit.before'); result = read(start, stop); control.check('H.unit.after'); return result
        h.provider.read_rows = bounded_read
        fields.append(h)
    if sum(len(h.support_ids) for h in fields) != 952: raise ValueError('complete952H supports required')
    return fields


def normalize_once(front, records, mark=None):
    """Exact public source-equal normalization, caching its genuine derived2312.

    Instance override is restored even on failure. No altered pooled descriptor,
    RNA facade, or partial197 tensor enters this calculation.
    """
    import torch
    from work.research_hub_20261016.d405_full_h_v039 import relative_positions
    cache = {}; original = front.derived
    had_override = 'derived' in front.__dict__; old_override = front.__dict__.get('derived')
    def cached(h):
        if h.field_id not in cache:
            if mark: mark('DERIVE_FIELD_BEFORE',field_id=h.field_id)
            cache[h.field_id] = original(h)
            if mark: mark('DERIVE_FIELD_AFTER',field_id=h.field_id)
        return cache[h.field_id]
    front.derived = cached
    try:
        with torch.no_grad():
            front.fit_normalization(records)
            features = [torch.cat(((cache[t.h.field_id]-front.derived_mean)/front.derived_scale,
                                   relative_positions(t.h).to(torch.float64)), 1) for t in records]
    finally:
        if had_override: front.derived = old_override
        else: del front.derived
    if any(x.shape != (len(t.h.support_ids), 2314) for x,t in zip(features,records)):
        raise ValueError('actual full2314 required')
    return features


def prepare_h_only(card, directory, control):
    """Explicit admitted invocation only; no count loader import or RNA reads."""
    mark=lambda stage,**extra:stage_marker(directory/'prepare',stage,control.deadline,extra)
    mark('H_IMPORTS_BEFORE')
    import torch
    from types import SimpleNamespace
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _check_original
    from work.research_hub_20261016.d405_countfield_whole_v040 import _adapter_state
    mark('H_IMPORTS_AFTER'); control.check('H.imports.after')
    mark('CUDA_INIT_BEFORE')
    torch.cuda.init(); torch.cuda.set_device(0); torch.cuda.set_per_process_memory_fraction(.6,0)
    mark('CUDA_INIT_AFTER');control.check('H.CUDA.after')
    free, _ = torch.cuda.mem_get_info()
    if free < card['budget']['gpu_free_bytes']: raise MemoryError('prep GPU startup gate')
    torch.cuda.reset_peak_memory_stats()
    mark('H_BIND_BEFORE');fields = h_fields(card, control);mark('H_BIND_AFTER')
    records = [SimpleNamespace(h=h, source_id='HER2ST_2021_'+case[0]) for h,case in zip(fields,CASES)]
    mark('ORIGINAL14_BEFORE');control.check('original14.before'); original, origin, receipt = load_original14();mark('ORIGINAL14_AFTER');control.check('original14.after')
    mark('FRONT_CONSTRUCT_BEFORE')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(405); front = H.FullHEncoder(H.FullHConfig(**card['front_config']), original, origin)
    mark('FRONT_CONSTRUCT_AFTER');control.check('front.construct.after')
    mark('NORMALIZE_DERIVE_BEFORE');features = normalize_once(front, records,mark); _check_original(front);mark('NORMALIZE_DERIVE_AFTER'); control.check('prep.features.complete')
    payload = dict(schema='d406.H_only_full2314.v041', source_hashes=card['source_hashes'],
        metadata=card['metadata'], cases=list(CASES), target_bank_manifest=card['target_bank_manifest'],
        fields=[dict(case=case, field_id=h.field_id, ids=h.support_ids, positions=h.positions, x=x,
                     raw_signature=h.signature(), source=t.source_id) for case,h,x,t in zip(CASES,fields,features,records)],
        normalization_fields=list(front.scaler_fitting_fields), normalization_signatures=list(front.scaler_fitting_raw_signatures),
        raw_recipe_hash=front.raw_recipe_hash, raw_recipe=front.raw_recipe,
        original_identity=front.origin.to_dict(), RNA_reads=0, original_receipt=receipt)
    mark('FEATURE_SAVE_BEFORE');feature_record = save_new(directory/'features.pt', payload);mark('FEATURE_SAVE_AFTER')
    control.check('prep.front.save.before');mark('FRONT_SAVE_BEFORE');front_record = save_new(directory/'front.pt', _adapter_state(front));mark('FRONT_SAVE_AFTER')
    result = dict(status='PREPARED_H_ONLY', source_hashes=card['source_hashes'], features=feature_record, front=front_record,
        raw_work=front.work, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(), RNA_reads=0, descriptor_derivations=len(fields),
        fit_admission=False, trainer_resume=False)
    atomic_json(directory/'prepared.json', result, control.deadline)
    return result


def bind_fitting(card, prepared_directory, directory, control):
    import torch
    from work.research_hub_20261016.d405_full_panel_data_v039 import load_fitting_counts
    manifest = json.loads((prepared_directory/'prepared.json').read_text(encoding='utf-8-sig'))
    if sha(prepared_directory/'prepared.json') != card['prepared_manifest_sha256']: raise ValueError('prepared manifest seal differs')
    prep = load_private(prepared_directory, manifest['features'])
    if prep['source_hashes'] != card['source_hashes'] or prep['metadata'] != card['metadata'] or tuple(prep['cases']) != CASES or prep['target_bank_manifest'] != card['target_bank_manifest']:
        raise ValueError('prepared descriptor ancestry differs')
    hs = h_fields(card, control); meta=card['metadata']; data=[]; panel=None
    for h,case,stored in zip(hs,CASES,prep['fields']):
        if stored['case'] != case or stored['field_id'] != h.field_id or stored['raw_signature'] != h.signature() or tuple(stored['ids']) != h.support_ids or not torch.equal(stored['positions'],h.positions):
            raise ValueError('native H/assay/signature changed')
        control.check('counts.before')
        f=load_fitting_counts(h,case,allowed_training_cases=CASES,panel_path=meta['panel']['path'],
            expected_panel_sha256=meta['panel']['sha256'],audit_path=meta['F_audit']['path'],
            expected_audit_sha256=meta['F_audit']['sha256'],repository_root=ROOT,authorization_id=card['qualification_id'])
        control.check('counts.after')
        if panel is not None and tuple(f.panel)!=panel: raise ValueError('ordered gene keys differ')
        panel=tuple(f.panel)
        if f.source_id != stored['source']: raise ValueError('patient source changed')
        data.append(dict(h=stored, y=f.counts, mask=f.observed, source=f.source_id, assay_id=h.field_id, count_ancestry=f.count_ancestry if hasattr(f,'count_ancestry') else f.ancestry))
    shape=(sum(len(f['h']['ids']) for f in data),sum(int(f['mask'].any(1).sum()) for f in data),len(panel),sum(int(f['mask'].sum()) for f in data))
    if shape!=(952,947,13538,12820486): raise ValueError('full native count universe differs')
    artifact=save_new(directory/'fitting.pt',dict(fields=data,panel=panel,source_hashes=card['source_hashes'],prepared_features=manifest['features']))
    return dict(status='BOUND_F3_ONLY',fitting=artifact,shape=list(shape),source_hashes=card['source_hashes'])


def core_fields(payload):
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    return tuple(C.CoreCounts(C.CoreH(tuple(r['h']['ids']),r['h']['positions'],r['h']['x']),r['source'],r['y'],r['mask'],r['assay_id']) for r in payload['fields'])


def fit_phase(phase, fields, panel, count_spec, context_spec, control, bundle=None):
    """Stable pure CPU64 entry, also used by the constructed vertical check."""
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016 import d405_countfield_context_v040 as G
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import solve_masked_ridge
    import torch
    if phase=='teacher': return C.prepare_teacher_bundle(fields,panel,spec=count_spec,control=control)
    if phase=='count': return C.fit_core(fields,panel,spec=count_spec,teacher_bundle=bundle,control=control)
    if phase=='context': return G.fit_core(fields,panel,teacher_spec=count_spec,spec=context_spec,mode='unconstrained',bundle=bundle,control=control)
    if phase=='ridge':
        control.check('ridge.before')
        out=solve_masked_ridge(torch.cat([f.h.x for f in fields]),torch.cat([f.y for f in fields]),torch.cat([f.mask for f in fields]),
            [f.source for f in fields for _ in f.h.ids],ridge=.01,gene_chunk=128)
        control.check('ridge.complete'); control.accept(out,'ridge.accepted'); return out
    raise ValueError('unknown scientific phase')


def run_resource_only(prepared_directory, prepared_manifest_sha256, admission, control):
    """ROOT-admitted primitive pricing, SYNTHETIC all-true targets, no optimizer.

    Callable intentionally separate from real fitting CLI. Not trajectory,
    optimization adequacy or startup admission evidence. Never reads real RNA.
    Caller supplies separately sealed240s/process3GiB/live2GiB admission.
    """
    validate_identity(ROOT,admission)
    import torch
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016 import d405_countfield_context_v040 as G
    if admission.get('status')!='ROOT_FROZEN' or admission.get('mode')!='RESOURCE_ONLY_SYNTHETIC_COUNTS' or admission.get('real_RNA_reads')!=0:
        raise ValueError('separate root resource-only admission required')
    checked_sources(admission['source_hashes'])
    if control.deadline is None or control.deadline>time.monotonic()+240 or control.memory_limit_bytes!=3*GIB or control.min_available_bytes!=2*GIB:
        raise ValueError('resource-only240s/3GiB/live2GiB guard required')
    directory=Path(prepared_directory)
    if sha(directory/'prepared.json')!=prepared_manifest_sha256: raise ValueError('prepared resource input seal')
    manifest=json.loads((directory/'prepared.json').read_text(encoding='utf-8-sig')); prep=load_private(directory,manifest['features'])
    if prep['source_hashes']!=admission['source_hashes'] or tuple(prep['cases'])!=CASES: raise ValueError('prepared resource source/cases')
    fields=[]
    for i,r in enumerate(prep['fields']):
        if r['x'].shape!=(len(r['ids']),2314): raise ValueError('real full2314 resource descriptors required')
        y=torch.ones((len(r['ids']),13538),dtype=torch.float64)
        fields.append(C.CoreCounts(C.CoreH(tuple(r['ids']),r['positions'],r['x']),r['source'],y,torch.ones_like(y,dtype=torch.bool),r['field_id']))
    if sum(len(f.h.ids) for f in fields)!=952: raise ValueError('full resource support')
    spec=C.CountFieldSpec(states=8); gs=G.ContextSpec(); support,weights=C.source_weights(fields); events=[]
    def priced(name,fn):
        control.check(name+'.before'); start=time.monotonic(); value=fn();control.check(name+'.after')
        events.append(dict(primitive=name,seconds=time.monotonic()-start,memory=control.memory_sample()));return value
    trees=priced('current_Count_geometry',lambda:[C.geometry_trees(f.h,spec) for f in fields])
    prior=priced('current_Count_gamma_prior_synthetic',lambda:C.prepare_gamma_prior(fields,support,spec,control=control))
    theta,c=priced('current_Count_initial_parameters',lambda:C.initial_parameters(fields,spec,prior,support))
    posts=priced('current_Count_E_fullG_synthetic',lambda:[C.count_posterior(f,theta,c,spec,t) for f,t in zip(fields,trees)])
    q=[C.teacher_targets(post=p) for p in posts]; posts=C.detached(posts)
    from work.research_hub_20261016 import d406_teacher_H_solver_v041 as current_H_solver
    stats=current_H_solver.compress_posterior(posts,trees)
    def surrogate_backward():
        return current_H_solver.compressed_value_gradient(C,fields,stats,theta,spec,trees,support,
            budget=current_H_solver.Budget(spec,control))
    priced('current_Count_streamed_frozen_q_H_value_gradient',surrogate_backward)
    def native_backward():
        active={k:v.detach().requires_grad_() for k,v in theta.items()}
        loss=C.native_objective(fields,active,c,spec,trees,weights,control=control);torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
    priced('current_Count_native_fullG_backward_synthetic',native_backward)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(405);net=G.ContextNet(2314,8,len(spec.metrics),gs)
    def context_distill():
        value,_=G.composite_kl(net,fields,trees,q,support,control=control);torch.autograd.grad(value,tuple(net.parameters()),allow_unused=True)
    priced('current_G_composite_KL_backward_synthetic',context_distill)
    def context_native():
        value=G.native_objective(net,c,fields,trees,weights,gs,control=control);torch.autograd.grad(value,tuple(net.parameters()),allow_unused=True)
    priced('current_G_native_fullG_backward_synthetic',context_native)
    checked_sources(admission['source_hashes'])
    return dict(status='RESOURCE_PRIMITIVES_ONLY',events=events,source_hashes=admission['source_hashes'],prepared_manifest_sha256=prepared_manifest_sha256,
                H_supports=952,synthetic_count_shape=[952,13538],synthetic_all_true_masks=True,real_RNA_reads=0,
                optimizer_updates=0,head_solves=0,stored_models=0,scientific_scores=0,fit_admission=False,trajectory_bound=False)


class AcceptedJournal:
    def __init__(self, directory, control_identity, deadline):
        self.directory=directory; self.identity=control_identity; self.deadline=deadline; self.count=0; self.fatal=False
    def __call__(self,event):
        try:
            if event.get('accepted') and event['phase'].endswith('accepted'):
                import torch
                current=torch.load(self.directory/'current.pt',map_location='cpu',weights_only=True)
                record=save_new(self.directory/('accepted_%04d.pt'%self.count),current); self.count+=1
                atomic_json(self.directory/'last_accepted.json',dict(record,identity=current['identity'],phase=current['phase'],trainer_resume=False),self.deadline)
            atomic_json(self.directory/'progress.json',dict(status='RUNNING',event=event,accepted=self.count),self.deadline)
        except BaseException:
            self.fatal=True; raise


def worker(card, directory, phase, deadline, prepared_directory=None):
    # This receipt must precede Torch, native modules and every model/data import.
    phase_dir=directory/phase; phase_dir.mkdir()
    stage_marker(phase_dir,'IMPORTING_RUNTIME',deadline)
    started=time.monotonic();peak=0;peaks={};journal=None;FitStopped=None
    identity=dict(source_hashes=card['source_hashes'],card_sha256=card['_card_sha256'],phase=phase,
                  input_sha=card.get('prepared_manifest_sha256'),spec_sha=canonical({k:card.get(k) for k in ('count_spec','context_spec','front_config')}))
    def sample():
        nonlocal peak
        value=stdlib_memory(); peak=max(peak,budget_usage(value));update_peaks(peaks,value);return value
    try:
        import torch
        stage_marker(phase_dir,'TORCH_IMPORTED',deadline)
        from work.research_hub_20261016.d406_fit_control_v041 import FitControl, FitStopped
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        torch.set_num_threads(card['torch_threads'])
        stage_marker(phase_dir,'RUNTIME_IMPORTED',deadline)
        journal=AcceptedJournal(phase_dir,identity,deadline)
        control=FitControl(deadline=deadline,memory_limit_bytes=card['budget']['private_bytes'],min_available_bytes=card['budget']['live_available_bytes'],
            checkpoint_path=phase_dir/'current.pt',identity=identity,event_sink=journal,max_events=128,cancel=lambda:(directory/'CANCEL').exists(),memory_sample=sample)
        checked_sources(card['source_hashes']); control.check('worker.start')
        if phase=='prepare': out=prepare_h_only(card,directory,control)
        elif phase=='bind': out=bind_fitting(card,prepared_directory,directory,control)
        else:
            binding=json.loads((directory/'bind'/'result.json').read_text(encoding='utf-8-sig'))
            payload=load_private(directory,binding['fitting']); fields=core_fields(payload); panel=tuple(payload['panel'])
            if payload['source_hashes']!=card['source_hashes'] or any(f.h.x.shape[1]!=2314 for f in fields): raise ValueError('fitting artifact/source/full2314 seal')
            count_spec=C.CountFieldSpec(**card['count_spec']); context_spec=G.ContextSpec(**card['context_spec']); bundle=None
            if phase in ('count','context'):
                teacher_result=json.loads((directory/'teacher'/'result.json').read_text(encoding='utf-8-sig')); bundle=load_private(directory,teacher_result['artifact'])
                C.validate_teacher_bundle(bundle,fields,panel,count_spec)
                if bundle['bundle_identity']!=teacher_result['teacher_bundle_identity']: raise ValueError('teacher seal differs')
            outcome=fit_phase(phase,fields,panel,count_spec,context_spec,control,bundle)
            if phase=='teacher':
                payload=outcome; out=dict(teacher_bundle_identity=outcome['bundle_identity'],teacher_fit_calls=1,teacher_work=outcome['teacher_work'])
            elif phase=='ridge': payload=outcome; out=dict(receipt=outcome['receipt'],teacher_fit_calls=0)
            else:
                payload=dict(state=outcome['state'],report=outcome['report'])
                out=dict(teacher_bundle_identity=bundle['bundle_identity'],teacher_fit_calls=0,
                         diagnostics_artifact='same complete report in returned artifact; no step-count adequacy pass')
            control.check('returned.before_save'); out['artifact']=save_new(directory/(phase+'.pt'),payload)
        control.check('worker.return'); checked_sources(card['source_hashes'])
        out.update(status=out.get('status','RETURNED_FITTING_ONLY'),phase=phase,source_hashes=card['source_hashes'],elapsed_seconds=time.monotonic()-started,
                   sampled_private_peak_bytes=peak if os.name=='nt' else None,sampled_budget_peak_bytes=peak,observed_peaks=peaks,memory=sample(),held_numeric_reads=0,query_predictions=0,scores=0,adequacy='NOT_ADJUDICATED',next_stage='NONE_AUTOMATIC')
        atomic_json(phase_dir/'result.json',out,deadline); return 0
    except BaseException as exc:
        terminal=exc.terminal if FitStopped is not None and isinstance(exc,FitStopped) else 'IO_FAILURE' if (journal and journal.fatal) or isinstance(exc,OSError) else 'FAILED'
        # Terminal receipt has a bounded administrative reserve; no scientific work.
        atomic_json(phase_dir/'result.json',dict(status=terminal,phase=phase,error=repr(exc),elapsed_seconds=time.monotonic()-started,
            sampled_private_peak_bytes=peak if os.name=='nt' else None,sampled_budget_peak_bytes=peak,observed_peaks=peaks,memory=sample(),accepted=journal.count if journal else 0,source_hashes=card['source_hashes'],
            last_stage=json.loads((phase_dir/'progress.json').read_text(encoding='utf-8-sig')).get('stage'),next_stage='NONE_AUTOMATIC'))
        return 1


def host_available_bytes():
    """Physical host availability via stdlib OS API; never imports Torch."""
    if os.name=='nt':
        s=_WinMemoryStatus();s.length=ctypes.sizeof(s)
        if not _WIN_GLOBAL_MEMORY_STATUS_EX(ctypes.byref(s)):raise OSError('GlobalMemoryStatusEx')
        return int(s.available)
    return linux_available()


def stdlib_memory():
    return dict(sample_child(os.getpid(),detail=True),available_bytes=host_available_bytes())


def stage_marker(phase_dir,stage,deadline,extra=None):
    path=phase_dir/'stage_history.json'
    rows=json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else []
    row=dict(stage=stage,monotonic_seconds=time.monotonic(),memory=stdlib_memory(),**(extra or {}))
    rows.append(row);atomic_json(path,rows[-128:],deadline)
    atomic_json(phase_dir/'progress.json',dict(status='RUNNING',**row),deadline)


def sample_child(pid,detail=False):
    if os.name=='nt':
        handle=_WIN_OPEN_PROCESS(0x410,False,pid)
        if not handle: raise OSError('owned child handle unavailable')
        try:
            c=_WinProcessCounters();c.cb=ctypes.sizeof(c)
            if not _WIN_GET_PROCESS_MEMORY_INFO(handle,ctypes.byref(c),c.cb): raise OSError('owned child private memory unavailable')
            return dict(private_bytes=int(c.private),RSS_bytes=int(c.ws),peak_RSS_bytes=int(c.peak_ws),OS_peak_commit_bytes=int(c.peak_pagefile)) if detail else int(c.private)
        finally:
            _WIN_CLOSE_HANDLE(handle)
    result=linux_memory(pid)
    return result if detail else budget_usage(result)


def terminate_owned(child):
    if child.poll() is not None: return
    if os.name=='nt':
        result=subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=5)
        if result.returncode and child.poll() is None: child.kill()
    else: os.killpg(child.pid,signal.SIGKILL)
    child.wait(timeout=5)


def supervise(command, phase_dir, deadline, private_limit, available_floor, *, sample=None):
    """One owned child, immutable terminal authority, no restart or resume."""
    sample=sample or sample_child
    terminal_path=phase_dir/'supervisor.json'
    if terminal_path.exists(): raise ValueError('terminal supervisor already exists')
    with (phase_dir/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=(os.name!='nt'),
                               creationflags=(subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0))
        status='CHILD_EXITED'; peak=0; detail=None
        try:
            while child.poll() is None:
                if time.monotonic()>=deadline: status='HARD_DEADLINE';break
                try:
                    private=sample(child.pid); peak=max(peak,private)
                    if private>private_limit or host_available_bytes()<available_floor: status='HARD_RESOURCE_STOP';break
                except BaseException as exc:
                    if child.poll() is not None: break
                    status='SUPERVISOR_IO_FAILURE';detail=repr(exc);break
                time.sleep(.1)
        finally:
            if child.poll() is None: terminate_owned(child)
            child.wait(timeout=5)
            # This final record overrides any stale worker RUNNING/RETURNED data.
            result=dict(status=status,returncode=child.returncode,owned_pid=child.pid,sampled_private_peak_bytes=peak if os.name=='nt' else None,
                        sampled_budget_peak_bytes=peak,budget_basis='WINDOWS_PRIVATE_COMMIT' if os.name=='nt' else 'LINUX_VMSIZE_CONSERVATIVE_ENVELOPE',error=detail,restart=False,terminal=True)
            atomic_json(terminal_path,result)
    return result


def execute(card_path, expected_sha, mode, output, prepared=None):
    started=time.monotonic(); card=read_card(card_path,expected_sha,mode); card['_card_sha256']=expected_sha
    deadline=started+card['budget']['hard_seconds']; directory=owned(output)
    if directory.exists(): raise ValueError('fresh immutable output required; no rerun/resume')
    if host_available_bytes()<card['budget']['startup_available_bytes']: raise MemoryError('startup available RAM gate')
    directory.mkdir(parents=True)
    atomic_json(directory/'identity.json',dict(card_sha256=expected_sha,source_hashes=card['source_hashes'],mode=mode))
    phases=['prepare'] if mode=='prepare-h-only' else list(PHASES)
    results=[]
    for phase in phases:
        checked_sources(card['source_hashes'])
        seconds=card['budget']['hard_seconds'] if phase=='prepare' else card['budget']['phases'][phase]
        phase_deadline=min(deadline-card['budget']['reserve_seconds'],time.monotonic()+seconds)
        monitor_dir=directory/('monitor_'+phase); monitor_dir.mkdir()
        ticket=dict(parent_pid=os.getpid(),phase=phase,deadline=phase_deadline,output=str(directory),
                    card_sha256=expected_sha,source_hashes=card['source_hashes'])
        ticket_path=monitor_dir/'worker_ticket.json';atomic_json(ticket_path,ticket)
        command=[sys.executable,str(Path(__file__)), '--worker', phase,'--card',str(owned(card_path)),'--card-sha',expected_sha,
                 '--mode',mode,'--output',str(directory),'--deadline',str(phase_deadline),'--ticket',str(ticket_path),'--ticket-sha',sha(ticket_path)]
        if prepared: command+=['--prepared',str(owned(prepared))]
        result=supervise(command,monitor_dir,phase_deadline,card['budget']['private_bytes'],card['budget']['live_available_bytes']);results.append(result)
        if result['status']!='CHILD_EXITED' or result['returncode']!=0: break
    success=len(results)==len(phases) and all(r['status']=='CHILD_EXITED' and r['returncode']==0 for r in results)
    final=dict(status='RETURNED_FITTING_ONLY' if success else 'TERMINAL_NO_NEXT_PHASE',phases=results,
               source_hashes=source_hashes(),elapsed_seconds=time.monotonic()-started,held_numeric_reads=0,query_predictions=0,
               scores=0,adequacy='ROOT_REVIEW_OF_ACTUAL_FITTING_DIAGNOSTICS_REQUIRED',ranking='NONE',goal_status='BOTH_ACTIVE_UNPROVEN',restart=False)
    atomic_json(directory/'supervisor_terminal.json',final);return final


def main():
    p=argparse.ArgumentParser();p.add_argument('--card',required=True);p.add_argument('--card-sha',required=True)
    p.add_argument('--mode',choices=['prepare-h-only','fit'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--prepared');p.add_argument('--worker',choices=['prepare',*PHASES]);p.add_argument('--deadline',type=float)
    p.add_argument('--ticket');p.add_argument('--ticket-sha')
    args=p.parse_args()
    if args.worker:
        card=read_card(args.card,args.card_sha,args.mode);card['_card_sha256']=args.card_sha
        if args.deadline is None or not math.isfinite(args.deadline): raise ValueError('finite owned-worker deadline')
        if not args.ticket or not args.ticket_sha: raise ValueError('owned supervisor ticket required')
        ticket_path=owned(args.ticket)
        if sha(ticket_path)!=args.ticket_sha: raise ValueError('worker ticket seal differs')
        ticket=json.loads(ticket_path.read_text(encoding='utf-8-sig'))
        expected=dict(parent_pid=os.getppid(),phase=args.worker,deadline=args.deadline,output=str(owned(args.output)),
                      card_sha256=args.card_sha,source_hashes=card['source_hashes'])
        if ticket!=expected or ticket_path.parent!=owned(args.output)/('monitor_'+args.worker): raise ValueError('owned worker parent/output/deadline differs')
        if args.worker=='prepare' and args.mode!='prepare-h-only' or args.worker!='prepare' and args.mode!='fit': raise ValueError('worker mode mismatch')
        return worker(card,owned(args.output),args.worker,args.deadline,owned(args.prepared) if args.prepared else None)
    if args.mode=='fit' and not args.prepared: raise ValueError('separately sealed H-only artifact required')
    result=execute(args.card,args.card_sha,args.mode,args.output,args.prepared)
    return 0 if result['status']=='RETURNED_FITTING_ONLY' else 1


if __name__=='__main__': sys.exit(main())
