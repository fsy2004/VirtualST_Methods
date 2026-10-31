"""Stdlib-only worker admission and honest platform memory semantics."""
import hashlib
import json
import os
from pathlib import Path


def owned(root, relative):
    # Staged workers preserve repo-relative POSIX names; no Windows drive aliases.
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative or relative.startswith("/") or ".." in Path(relative).parts:
        raise ValueError("explicit safe relative execution path required")
    root=Path(root).resolve();p=root/relative
    if not p.resolve().is_relative_to(root):raise ValueError("worker path escape")
    for x in [p,*p.parents]:
        if x==root.parent:break
        if x.is_symlink():raise ValueError("worker symlink forbidden")
    return p


def verify_pin(root, rec):
    p=owned(root,rec['path']);before=p.stat();h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise ValueError('input changed while hashing')
    if h.hexdigest()!=rec['sha256'] or ('bytes' in rec and after.st_size!=rec['bytes']):raise ValueError('worker pin differs: '+rec['path'])
    return p


def validate_identity(root,card):
    # Root's external card SHA pins this certificate. This is provenance validation,
    # not authentication against an attacker who can replace the external SHA.
    cert=json.loads(verify_pin(root,card['execution_identity']).read_text(encoding='utf-8'))
    receipt=json.loads(verify_pin(root,cert['transfer_receipt']).read_text(encoding='utf-8'))
    event=cert['owner_transfer_event']
    body={k:v for k,v in event.items() if k!='hash'}
    enc=json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    if hashlib.sha256(enc).hexdigest()!=event['hash'] or event['event']['op']!='OWNER_TRANSFER':raise ValueError('invalid actual transfer event')
    payload=event['event']['payload']
    if event['prev_hash']!=receipt['prior_journal_head'] or event['owner']!=receipt['old_actual_owner'] or event['owner_epoch']!=receipt['old_epoch']:raise ValueError('transfer ancestry differs')
    expected=(receipt['new_actual_owner'],receipt['new_epoch'])
    if (payload['new_owner'],payload['new_epoch'])!=expected or (cert['owner'],cert['epoch'])!=expected or (card['owner'],card['epoch'])!=expected or expected[1]!=receipt['old_epoch']+1:raise ValueError('worker owner/epoch differs from actual acknowledged transfer')
    if not receipt['final_ack_dispatched'] or not receipt['actual_ack_dispatch']['accepted'] or receipt['actual_ack_dispatch']['actual_destination_thread_id']!=expected[0]:raise ValueError('actual ACK missing')
    if payload['receipt_pin']['sha256']!=cert['transfer_receipt']['sha256']:raise ValueError('transfer receipt binding differs')
    # When the canonical journal is present, reject a stale certificate after a
    # later transfer. External worker namespaces hold the certificate, no graph.
    journal=Path(root)/'coordination/research_hub_20261016/scientific_loop/events.jsonl'
    if journal.exists():
        from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph
        state=ScientificGraph(journal.parent).read()
        if (state['owner'],state['owner_epoch'])!=expected:raise ValueError('stale execution lease')
    return dict(owner=expected[0],epoch=expected[1],authority_event_sha256=event['hash'])


def linux_memory(pid,proc_root=Path('/proc')):
    # VmSize is a conservative mapped-address-space envelope, NOT private commit
    # or RSS. Enforcing the same numeric cap on this larger envelope cannot
    # silently relax the old process limit. It may refuse large virtual mappings.
    values={}
    for line in (Path(proc_root)/str(pid)/'status').read_text(encoding='ascii').splitlines():
        key,sep,v=line.partition(':')
        if key in ('VmSize','VmPeak','VmRSS','VmHWM'):
            parts=v.split()
            if len(parts)!=2 or parts[1]!='kB' or not parts[0].isdigit():raise OSError('invalid Linux memory units')
            values[key]=int(parts[0])*1024
    if set(values)!={'VmSize','VmPeak','VmRSS','VmHWM'}:raise OSError('required Linux memory metric unavailable')
    if values['VmRSS']>values['VmSize'] or values['VmHWM']<values['VmRSS'] or values['VmPeak']<values['VmSize']:raise OSError('inconsistent Linux memory status')
    return dict(private_bytes=None,RSS_bytes=values['VmRSS'],peak_RSS_bytes=values['VmHWM'],OS_peak_commit_bytes=None,
                virtual_bytes=values['VmSize'],peak_virtual_bytes=values['VmPeak'],budget_used_bytes=values['VmSize'],
                budget_basis='LINUX_VMSIZE_CONSERVATIVE_ENVELOPE',measurement='Linux_proc_status; private_commit_unavailable')


def budget_usage(sample):
    value=sample.get('budget_used_bytes',sample.get('private_bytes'))
    if type(value) is not int or value<0:raise OSError('required process budget metric unavailable')
    return value


def update_peaks(peaks,sample):
    for key in ('private_bytes','RSS_bytes','peak_RSS_bytes','OS_peak_commit_bytes','virtual_bytes','peak_virtual_bytes','budget_used_bytes'):
        value=sample.get(key)
        if value is not None:peaks[key]=max(peaks.get(key) or 0,value)
        else:peaks.setdefault(key,None)
    peaks['budget_basis']=sample.get('budget_basis','WINDOWS_PRIVATE_COMMIT')
    return peaks


def linux_available(proc_root=Path('/proc')):
    """Host availability constrained by every visible cgroup-v2 ancestor limit.

    Unsupported/missing controller accounting fails closed, never host-RAM-only
    admission inside an unknown container. No private-commit estimate is made.
    """
    proc_root=Path(proc_root)
    host=next(int(x.split()[1])*1024 for x in (proc_root/'meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    groups=[x.split(':',2)[2] for x in (proc_root/'self/cgroup').read_text().splitlines() if x.startswith('0::')]
    mounts=[x.split(' - ',1)[0].split() for x in (proc_root/'self/mountinfo').read_text().splitlines() if ' - cgroup2 ' in x]
    if len(groups)!=1 or len(mounts)!=1:raise OSError('verified cgroup-v2 accounting required on Linux')
    group=Path(groups[0]);mount=mounts[0];mounted_root=Path(mount[3]);location=Path(mount[4])
    try:relative=group.relative_to(mounted_root)
    except ValueError as exc:raise OSError('unresolved cgroup namespace') from exc
    if '..' in relative.parts or '\\' in mount[4]:raise OSError('unsafe cgroup mapping')
    target=location/relative;limits=[host]
    while True:
        maximum=(target/'memory.max').read_text().strip();used=(target/'memory.current').read_text().strip()
        if not used.isdigit() or (maximum!='max' and not maximum.isdigit()):raise OSError('invalid cgroup memory accounting')
        if maximum!='max':limits.append(max(0,int(maximum)-int(used)))
        if target==location:break
        target=target.parent
    return min(limits)
