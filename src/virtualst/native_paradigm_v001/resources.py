"""Cooperative finite work ledger; entries, updates and unavailable work stay distinct."""
from __future__ import annotations
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time

from .contracts import canonical, identity, checked_arm, deadline_check


def _plain(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))
    if len(raw.encode()) > 16 * 1024**2: raise ValueError('Work-report metadata byte bound exceeded')
    return json.loads(raw)


def canonical_numeric_work(report):
    """A source-labelled view, never a sum of aliases or aggregate and child rows."""
    result = []
    def visit(value, path):
        if type(value) is not dict: return
        for key, item in value.items():
            if type(item) is dict:
                visit(item, path + [key])
            elif type(item) in (int, float) and math.isfinite(item):
                if key + '_returned' in value: continue
                if not ('costs' in path or key.endswith(('_attempted', '_returned', '_bytes', '_seconds'))):
                    continue
                result.append(dict(source_path='.'.join(path + [key]), value=item,
                    unit='bytes' if key.endswith('_bytes') else 'seconds' if key.endswith('seconds') else 'reported_units'))
    visit(report.get('costs', {}), ['costs'])
    return result


class WorkLedger:
    def __init__(self, *, run_id, seconds, directory=None, device='cpu', max_rss_bytes=None):
        if (type(run_id) is not str or not run_id or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('Explicit run identity and positive finite wall budget required')
        if max_rss_bytes is not None and (type(max_rss_bytes) is not int or max_rss_bytes < 1):
            raise ValueError('Positive optional process-RSS cap required')
        if type(device) is not str or not (device == 'cpu' or device.startswith('cuda')):
            raise ValueError('Explicit CPU/CUDA execution device required')
        self.run_id, self.device = run_id, device
        self.started = time.monotonic(); self.deadline = self.started + seconds
        self.max_rss_bytes = max_rss_bytes
        self._events, self._reports, self._active = [], {}, {}
        self._peak_rss = None; self._rss_status = 'NOT_MEASURED'
        self.directory = None if directory is None else Path(directory)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=False)
        self.event('RUN_START', 'entry', observed=dict(pid=os.getpid(), enforcement='COOPERATIVE_NOT_PREEMPTIVE'))

    def event(self, event, stage, *, arm_id=None, observed=None, parent_span_id=None):
        if arm_id is not None: checked_arm(arm_id)
        row = dict(schema='virtualst.native_paradigm.work_event.v001', run_id=self.run_id,
            seq=len(self._events), arm_id=arm_id, event=event, stage=stage,
            elapsed_seconds=time.monotonic() - self.started, parent_span_id=parent_span_id,
            observed=_plain({} if observed is None else observed))
        self._events.append(row)
        if self.directory is not None:
            with (self.directory / 'events.jsonl').open('ab') as stream: stream.write(canonical(row) + b'\n')
        return row['seq']

    def check(self):
        deadline_check(self.deadline)
        self.sample_resources()
        if self.max_rss_bytes is not None:
            if self._peak_rss is None: raise RuntimeError('Requested RSS cap unavailable in this runtime')
            if self._peak_rss > self.max_rss_bytes: raise MemoryError('Process RSS cap exceeded')

    def sample_resources(self):
        try:
            import psutil
            value = int(psutil.Process(os.getpid()).memory_info().rss)
            self._peak_rss = value if self._peak_rss is None else max(value, self._peak_rss)
            self._rss_status = 'SAMPLED_OWN_PROCESS_ONLY_NOT_CONTINUOUS_PEAK_OR_PROCESS_TREE'
        except (ImportError, OSError, RuntimeError):
            self._rss_status = 'UNAVAILABLE'
        return dict(rss_bytes=self._peak_rss, rss_status=self._rss_status)

    @contextmanager
    def span(self, stage, *, arm_id=None):
        self.check(); token = self.event('ENTRY', stage, arm_id=arm_id)
        self._active[token] = dict(stage=stage, arm_id=arm_id)
        try:
            yield token
        except BaseException as error:
            self.event('ERROR', stage, arm_id=arm_id, parent_span_id=token,
                observed=dict(error_type=type(error).__name__, unexposed_work='UNKNOWN'))
            raise
        else:
            self.event('RETURN', stage, arm_id=arm_id, parent_span_id=token)
        finally:
            self._active.pop(token, None); self.sample_resources()

    def add_arm_report(self, arm_id, report):
        checked_arm(arm_id)
        if arm_id in self._reports: raise ValueError('One report per independent arm, no replacement')
        value = _plain(report); self._reports[arm_id] = value
        if self.directory is not None:
            with (self.directory / (arm_id + '.report.json')).open('xb') as stream: stream.write(canonical(value))
        self.event('REPORT_SAVED', 'fit', arm_id=arm_id,
            observed=dict(report_identity=identity(value), complete_predictor=bool(value.get('complete_predictor', False))))

    def summary(self):
        arms = {}
        for arm_id, report in self._reports.items():
            base = report.get('base_fit', report)
            costs = base.get('costs', {})
            committed = costs.get('committed_steps')
            arms[arm_id] = dict(status=report.get('status'), complete_predictor=report.get('complete_predictor', False),
                raw_report_identity=identity(report), base_report_present='base_fit' in report,
                neural_attempted_steps=costs.get('attempted_steps'), neural_committed_steps=committed,
                model_with_committed_update=None if committed is None else committed > 0,
                base_numeric_work=canonical_numeric_work(base),
                calibration_numeric_work=canonical_numeric_work(report.get('calibration_fit', {})))
        return dict(schema='virtualst.native_paradigm.work_summary.v001', run_id=self.run_id,
            elapsed_seconds=time.monotonic() - self.started, enforcement='COOPERATIVE_NOT_PREEMPTIVE',
            event_count=len(self._events), unfinished_spans=_plain(self._active), arm_reports=arms,
            total_models_with_committed_updates=sum(row['model_with_committed_update'] is True for row in arms.values()),
            source_guard_bytes_and_ast_work='UNKNOWN_NOT_EXPOSED_BY_ALL_FROZEN_LEAVES',
            rss_bytes=self._peak_rss, rss_status=self._rss_status,
            gpu_peak_bytes='NOT_REQUESTED' if self.device == 'cpu' else 'EXTERNAL_OWN_PROCESS_SUPERVISOR_REQUIRED',
            scientific_work_unit='Declared by study assessment kind; never inferred from leaf scientific_fits zeros')

    def finish(self, status):
        self.event('RUN_END', 'terminal', observed=dict(status=status))
        result = self.summary()
        if self.directory is not None:
            with (self.directory / 'summary.json').open('xb') as stream: stream.write(canonical(result))
        return result
