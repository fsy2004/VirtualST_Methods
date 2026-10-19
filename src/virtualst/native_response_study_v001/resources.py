"""Own-process sampled resources and append-only finite study events."""
from __future__ import annotations
from pathlib import Path
import math
import os
import time
from .contracts import ARM_IDS,checked_arm,canonical,identity,plain,deadline_check

class StudyLedger:
    def __init__(self,directory,*,seconds,run_id):
        if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0:
            raise ValueError('Positive finite declared study wall budget required')
        if type(run_id) is not str or not run_id:raise ValueError('Explicit study run ID required')
        self.started=time.monotonic();self.deadline=self.started+seconds
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=False)
        self.run_id=run_id;self._events=[];self._fits={};self._terminal=False
        self._peak_rss=None;self._rss_status='NOT_MEASURED';self._last_phase='entry'
        self.event('START','entry',pid=os.getpid(),enforcement='COOPERATIVE_NOT_PREEMPTIVE')

    def _resources(self):
        try:import psutil
        except ImportError:
            self._rss_status='UNAVAILABLE';return
        try:
            rss=int(psutil.Process(os.getpid()).memory_info().rss)
            self._peak_rss=rss if self._peak_rss is None else max(self._peak_rss,rss)
            self._rss_status='SAMPLED_OWN_PROCESS_NOT_CONTINUOUS_OR_PROCESS_TREE_PEAK'
        except (psutil.Error,OSError,RuntimeError):self._rss_status='UNAVAILABLE'

    def check(self):
        deadline_check(self.deadline);self._resources()

    def event(self,kind,phase,**fields):
        if self._terminal:raise ValueError('Terminal study resource record cannot be amended')
        if type(kind) is not str or not kind or type(phase) is not str or not phase:
            raise ValueError('Explicit event kind and phase required')
        if 'arm_id' in fields:checked_arm(fields['arm_id'])
        row=dict(schema='virtualst.native_response_study.work_event.v001',run_id=self.run_id,
            seq=len(self._events),event=kind,phase=phase,elapsed_seconds=time.monotonic()-self.started,
            observed=plain(fields))
        self._events.append(row);self._last_phase=phase
        with (self.directory/'events.jsonl').open('ab') as stream:stream.write(canonical(row)+b'\n')
        return row['seq']

    def record_fit(self,arm_id,report):
        checked_arm(arm_id)
        if arm_id in self._fits:raise ValueError('One actual fit report per declared arm')
        report=plain(report);self._fits[arm_id]=report
        with (self.directory/(arm_id+'.fit.json')).open('xb') as stream:stream.write(canonical(report))
        self.event('FIT_REPORT','fit',arm_id=arm_id,report_identity=identity(report),
            complete_predictor=report.get('complete_predictor',False),status=report.get('status'))

    def metadata(self):
        return dict(schema='virtualst.native_response_study.work_summary.v001',run_id=self.run_id,
            elapsed_seconds=time.monotonic()-self.started,event_count=len(self._events),last_phase=self._last_phase,
            fit_reports=plain(self._fits),fit_report_identities={a:identity(r) for a,r in self._fits.items()},
            completed_fit_reports=sum(r.get('complete_predictor') is True for r in self._fits.values()),
            enforcement='COOPERATIVE_NOT_PREEMPTIVE',rss_bytes=self._peak_rss,rss_status=self._rss_status,
            numeric_work='Source-labelled fit/forward/backward records; no aggregate/child or cumulative snapshot alias sums',
            opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT',gpu_peak='NOT_MEASURED_LOCAL_CPU_ONLY',
            scientific_work='Declared by assessment protocol; constructed fits are not scientific efficacy')

    def finish(self,status,**fields):
        if type(status) is not str or not status:raise ValueError('Explicit terminal study status required')
        self._resources();self.event('END','terminal',status=status,**fields)
        result=dict(self.metadata(),status=status,terminal=plain(fields))
        with (self.directory/'summary.json').open('xb') as stream:stream.write(canonical(result))
        self._terminal=True
        return result
