"""Bound one explicitly launched micro worker; keep its one exclusive lease."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from virtualst.he_st_native_execution_v001.contracts import ExecutionError, json_write
from virtualst.he_st_native_execution_v001.supervisor import cap_reason, output_bytes, kill_owned_child
from . import RESULT_SCHEMA


def launch(permit, *, card_path, release_path, started=None):
    from .card import acquire_lease
    permit.require('cuda_interface'); permit.require('fit_predict_score')
    began = time.monotonic() if started is None else started
    lease = acquire_lease(permit)
    output = Path(lease['output'])
    limits = permit.card['limits']
    import psutil
    parent = psutil.Process(os.getpid())
    child = None
    peak = os_peak = 0
    process_peaks = {}
    report = dict(schema='virtualst.native_micro_supervisor.v002', status='STARTING',
        card_id=permit.card_id, mode=permit.mode, child_launches=0, lease_nonce=lease['nonce'])
    def sample():
        nonlocal peak, os_peak
        processes = [parent]
        if child is not None:
            try:
                owned = psutil.Process(child.pid)
                processes += [owned] + owned.children(recursive=True)
            except psutil.NoSuchProcess:
                pass
        rss = peaks = 0
        for process in processes:
            try:
                memory = process.memory_info()
            except psutil.NoSuchProcess:
                continue
            current = getattr(memory, 'peak_wset', memory.rss)
            row = process_peaks.setdefault(str(process.pid), dict(rss_peak=0, OS_peak=0))
            row['rss_peak'] = max(row['rss_peak'], memory.rss)
            row['OS_peak'] = max(row['OS_peak'], current)
            rss += memory.rss; peaks += current
        peak, os_peak = max(peak, rss), max(os_peak, peaks)
        return cap_reason(time.monotonic()-began, max(rss, peaks), output_bytes(output), limits)
    try:
        if sample():
            raise ExecutionError('PRELAUNCH_RESOURCE_CAP')
        environment = dict(os.environ, PYTHONPATH=str(permit.root/'src'), PYTHONDONTWRITEBYTECODE='1',
            CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
            PYTHONHASHSEED=str(permit.card['proposal']['model_proposal']['seed']))
        command = [permit.card['host']['python_executable'], '-B', '-m',
            'virtualst.he_st_native_micro_v002.cli', '_worker', '--root', str(permit.root),
            '--card', str(card_path), '--release', str(release_path), '--mode', permit.mode,
            '--lease-nonce', lease['nonce']]
        report['command'] = command
        with (output/'controller_stdout.txt').open('xb') as stdout, (output/'controller_stderr.txt').open('xb') as stderr:
            child = subprocess.Popen(command, cwd=permit.root, env=environment, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            report.update(child_launches=1, child_pid=child.pid)
            json_write(output/'supervisor_launch.json', report)
            reason = None
            while child.poll() is None:
                reason = sample()
                if reason:
                    kill_owned_child(child, psutil); break
                time.sleep(.05)
            report['exit_code'] = child.wait(timeout=5)
        reason = reason or sample()
        runtime = output/'runtime_cost_latest.json'
        if runtime.is_file() and runtime.stat().st_size <= limits['max_json_bytes']:
            cost = json.loads(runtime.read_text())
            parent_os = process_peaks.get(str(parent.pid), {}).get('OS_peak', 0)
            report['child_plus_parent_OS_peak_bound_bytes'] = parent_os + cost.get('process_OS_peak_bytes', 0)
            if report['child_plus_parent_OS_peak_bound_bytes'] > limits['process_RSS_bytes']:
                reason = 'PROCESS_TREE_RSS_CAP'
        if reason or report['exit_code'] != 0:
            raise ExecutionError(reason or 'CHILD_FAILED')
        result = output/'finalresult.json'
        if not result.is_file() or result.stat().st_size > limits['max_json_bytes']:
            raise ExecutionError('CHILD_RESULT_INVALID')
        value = json.loads(result.read_text())
        if value.get('status') != 'PASS' or value.get('schema') != RESULT_SCHEMA or value.get('card_id') != permit.card_id:
            raise ExecutionError('CHILD_RESULT_INVALID')
        report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', failure_status=getattr(exc, 'status', 'SUPERVISOR_FAILED'),
            error_type=type(exc).__name__, detail=str(exc))
        if child is not None and child.poll() is None:
            kill_owned_child(child, psutil); child.wait(timeout=5)
    finally:
        report.update(elapsed_seconds=time.monotonic()-began, sampled_tree_RSS_peak_bytes=peak,
            sampled_OS_peak_sum_bytes=os_peak, process_peaks=process_peaks, persisted_bytes=output_bytes(output))
        reason = cap_reason(report['elapsed_seconds'], max(peak, os_peak), report['persisted_bytes'], limits)
        if reason:
            report.update(status='FAIL', failure_status=reason)
        json_write(output/'supervisor_result.json', report)
        if output_bytes(output) > limits['max_output_bytes']:
            report.update(status='FAIL', failure_status='OUTPUT_CAP')
            json_write(output/'supervisor_result.json', report, exclusive=False)
    return report
