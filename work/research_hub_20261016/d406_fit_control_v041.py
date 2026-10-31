"""Cooperative finite-fit salvage, not trainer resume or scientific adequacy.

Deadlines/memory are checked between calls; a single heavy call may overshoot.
Only accept() publishes cloned complete state. Checkpoint failures are sticky.
"""
import copy
import functools
import os
from pathlib import Path
import tempfile
import time
import torch

if os.name=='nt':
    import ctypes
    from ctypes import wintypes
    class _WinProcessCounters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
    class _WinMemoryStatus(ctypes.Structure):
        _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(n,ctypes.c_ulonglong) for n in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    _WIN_KERNEL32=ctypes.WinDLL('kernel32',use_last_error=True)
    _WIN_PSAPI=ctypes.WinDLL('psapi',use_last_error=True)
    _WIN_GET_CURRENT_PROCESS=_WIN_KERNEL32.GetCurrentProcess
    _WIN_GET_CURRENT_PROCESS.argtypes=[];_WIN_GET_CURRENT_PROCESS.restype=wintypes.HANDLE
    _WIN_GET_PROCESS_MEMORY_INFO=_WIN_PSAPI.GetProcessMemoryInfo
    _WIN_GET_PROCESS_MEMORY_INFO.argtypes=[wintypes.HANDLE,ctypes.POINTER(_WinProcessCounters),wintypes.DWORD];_WIN_GET_PROCESS_MEMORY_INFO.restype=wintypes.BOOL
    _WIN_GLOBAL_MEMORY_STATUS_EX=_WIN_KERNEL32.GlobalMemoryStatusEx
    _WIN_GLOBAL_MEMORY_STATUS_EX.argtypes=[ctypes.POINTER(_WinMemoryStatus)];_WIN_GLOBAL_MEMORY_STATUS_EX.restype=wintypes.BOOL


def snapshot(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:snapshot(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return type(value)(snapshot(v) for v in value)
    return copy.deepcopy(value)


class FitStopped(RuntimeError):
    def __init__(self, terminal, accepted_state, phase, detail=None):
        self.terminal=terminal; self.accepted_state=snapshot(accepted_state)
        self.phase=phase; self.detail=detail
        super().__init__(terminal+': '+phase+(' '+str(detail) if detail else ''))


def process_memory_bytes():
    # No optional dependency, and private commit (not RSS) on Windows.
    if os.name=='nt':
        counters=_WinProcessCounters(); counters.cb=ctypes.sizeof(counters)
        if not _WIN_GET_PROCESS_MEMORY_INFO(_WIN_GET_CURRENT_PROCESS(),ctypes.byref(counters),counters.cb): raise OSError('GetProcessMemoryInfo')
        status=_WinMemoryStatus();status.length=ctypes.sizeof(status)
        if not _WIN_GLOBAL_MEMORY_STATUS_EX(ctypes.byref(status)):raise OSError('GlobalMemoryStatusEx')
        return dict(private_bytes=int(counters.private),available_bytes=int(status.available))
    # Linux resident pages; callers can provide an exact platform sampler.
    resident=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    return dict(private_bytes=resident,available_bytes=available)


class FitControl:
    def __init__(self, *, deadline=None, memory_limit_bytes=None, min_available_bytes=None, memory_sample=None,
                 cancel=None, checkpoint_path=None, identity=None, max_events=256, event_sink=None):
        if deadline is not None and not __import__('math').isfinite(deadline): raise ValueError('finite monotonic deadline')
        if memory_limit_bytes is not None and memory_limit_bytes<=0: raise ValueError('positive memory cap')
        if not isinstance(max_events,int) or not 1<=max_events<=4096: raise ValueError('bounded event count')
        if min_available_bytes is not None and min_available_bytes<0:raise ValueError('nonnegative available floor')
        self.min_available_bytes=min_available_bytes
        self.deadline=deadline; self.memory_limit_bytes=memory_limit_bytes
        self.memory_sample=memory_sample or process_memory_bytes; self.cancel=cancel
        self.checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None
        self.identity=snapshot(identity or {}); self.max_events=max_events; self.event_sink=event_sink
        self.event_bytes=0; self.events=[]; self.dropped_events=0; self.accepted_state=None; self.terminal=None
        self.last_phase=None; self.checks=0

    def stop(self, terminal, phase, detail=None):
        if self.terminal is None or terminal=='IO_FAILURE': self.terminal=terminal
        raise FitStopped(self.terminal,self.accepted_state,phase,detail)

    def check(self, phase, work=None):
        self.last_phase=phase; self.checks+=1
        if self.terminal is not None: self.stop(self.terminal,phase)
        try: cancelled=self.cancel is not None and self.cancel()
        except Exception as exc:self.stop('IO_FAILURE',phase,repr(exc))
        if cancelled:self.stop('CANCELLED',phase)
        if self.deadline is not None and time.monotonic()>=self.deadline: self.stop('BUDGET_EXHAUSTED',phase)
        if self.memory_limit_bytes is not None or self.min_available_bytes is not None:
            try:
                sample=self.memory_sample()
                used=sample['private_bytes'] if isinstance(sample,dict) else sample
                available=sample.get('available_bytes') if isinstance(sample,dict) else None
                if not isinstance(used,(int,float)) or used<0 or not __import__('math').isfinite(used):raise ValueError('invalid private memory sample')
                if self.min_available_bytes is not None and (not isinstance(available,(int,float)) or available<0 or not __import__('math').isfinite(available)):raise ValueError('unavailable host memory sample')
            except Exception as exc:self.stop('RESOURCE_STOP',phase,repr(exc))
            if (self.memory_limit_bytes is not None and used>self.memory_limit_bytes) or (self.min_available_bytes is not None and available<self.min_available_bytes):self.stop('RESOURCE_STOP',phase,dict(private_bytes=used,available_bytes=available))

    def emit(self, event):
        # Numeric/short identity metadata only, capped per event and in total.
        import json
        data=json.dumps(event,allow_nan=False,sort_keys=True)
        if len(data.encode())>16384: raise ValueError('fit event exceeds16KiB')
        item=json.loads(data)
        size=len(data.encode())
        while self.events and (len(self.events)>=self.max_events or self.event_bytes+size>8*1024*1024):
            removed=self.events.pop(0);self.event_bytes-=len(json.dumps(removed,allow_nan=False,sort_keys=True).encode());self.dropped_events+=1
        self.events.append(item);self.event_bytes+=size
        if self.event_sink is not None:
            try: self.event_sink(item)
            except Exception as exc: self.stop('IO_FAILURE','event',repr(exc))

    def accept(self, state, phase='accepted', work=None):
        self.check(phase+'.before_accept',work)
        owned=snapshot(state)
        self.check(phase+'.after_snapshot',work)
        if self.checkpoint_path is not None:
            path=self.checkpoint_path; tmp=None
            try:
                if not path.parent.is_dir(): raise ValueError('checkpoint parent must exist')
                fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
                with os.fdopen(fd,'wb') as stream:
                    torch.save(dict(schema='d406.accepted_fit_state.v041',identity=snapshot(self.identity),phase=phase,work=snapshot(work),state=owned,trainer_resume=False),stream)
                    stream.flush(); os.fsync(stream.fileno())
                self.check(phase+'.before_publish',work)
                os.replace(tmp,path); tmp=None
            except FitStopped: raise
            except Exception as exc: self.stop('IO_FAILURE',phase,repr(exc))
            finally:
                if tmp is not None:
                    try: os.unlink(tmp)
                    except OSError: pass
        self.accepted_state=owned
        self.emit(dict(phase=phase,accepted=True,checks=self.checks))


def controlled_fit(fn):
    """Translate unexpected fitting exceptions without losing accepted state."""
    @functools.wraps(fn)
    def call(*args,**kwargs):
        control=kwargs.get('control')
        try:
            if control is not None: control.check(fn.__name__+'.entry')
            result=fn(*args,**kwargs)
            if control is not None: control.check(fn.__name__+'.return')
            return result
        except FitStopped: raise
        except Exception as exc:
            if control is None: raise
            terminal='NONFINITE' if isinstance(exc,FloatingPointError) else 'IO_FAILURE' if isinstance(exc,OSError) else 'FIT_EXCEPTION'
            control.stop(terminal,fn.__name__,repr(exc))
    return call
