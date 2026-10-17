"""Bound only this launched child tree; never terminate unrelated processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .contracts import ExecutionError, json_write


def cap_reason(elapsed, rss, output_bytes, limits):
    if elapsed > limits['total_wall_seconds']:
        return 'OUTER_WALL_CAP'
    if rss > limits['process_RSS_bytes']:
        return 'PROCESS_TREE_RSS_CAP'
    if output_bytes > limits['max_output_bytes']:
        return 'OUTPUT_CAP'
    return None


def output_bytes(output):
    total = 0
    for path in Path(output).rglob('*'):
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ExecutionError('UNSAFE_OUTPUT')
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


def kill_owned_child(child, psutil):
    """The caller passes its Popen handle, never an arbitrary PID from metadata."""
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for process in reversed(descendants):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    if child.poll() is None:
        child.kill()


def launch(permit, *, card_path, release_path, mode, stage='all', started=None):
    from .card import ExecutionPermit, acquire_lease
    if not isinstance(permit, ExecutionPermit) or mode != permit.mode:
        raise ExecutionError('INVALID_PERMIT')
    permit.require('cuda_interface')
    if stage == 'all':
        permit.require('fit_predict_score')
    started = time.monotonic() if started is None else started
    lease = acquire_lease(permit)
    output = Path(lease['output'])
    limits = permit.card['limits']
    report = {'schema':'virtualst.native_execution_supervisor.v001','status':'STARTING',
        'card_id':permit.card_id,'mode':mode,'child_launches':0,'sample_interval_seconds':.05,
        'scope':'Own controller plus its launched recursive child tree only', 'lease_nonce':lease['nonce']}
    child = None
    import psutil
    parent = psutil.Process(os.getpid())
    peak_rss = peak_os = parent_peak = 0
    per_process, kill_reason = {}, None

    def sample():
        nonlocal peak_rss, peak_os, parent_peak
        # Other controller children may predate this job. The Popen handle is
        # the sole authority for this job's subtree, including RSS accounting.
        processes = [parent]
        if child is not None:
            try:
                launched = psutil.Process(child.pid)
                processes.append(launched)
                processes.extend(launched.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        rss = peaks = 0
        for process in processes:
            try:
                memory = process.memory_info()
            except psutil.NoSuchProcess:
                continue
            row = per_process.setdefault(str(process.pid), {'rss_peak':0, 'OS_peak':0})
            os_peak = getattr(memory, 'peak_wset', memory.rss)
            row['rss_peak'] = max(row['rss_peak'], memory.rss)
            row['OS_peak'] = max(row['OS_peak'], os_peak)
            rss += memory.rss; peaks += os_peak
            if process.pid == parent.pid:
                parent_peak = max(parent_peak, os_peak)
        peak_rss, peak_os = max(peak_rss, rss), max(peak_os, peaks)
        return cap_reason(time.monotonic()-started, max(rss,peaks), output_bytes(output), limits)

    try:
        env = dict(os.environ)
        env.update(PYTHONPATH=str(permit.root/'src'), PYTHONDONTWRITEBYTECODE='1',
            CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
            PYTHONHASHSEED=str(permit.card['proposal']['model_proposal']['seed']))
        command = [permit.card['host']['python_executable'], '-m',
            'virtualst.he_st_native_execution_v001.cli','_worker','--root',str(permit.root),
            '--card',str(card_path),'--release',str(release_path),'--mode',mode,
            '--stage',stage,'--lease-nonce',lease['nonce']]
        report['command'] = command
        if sample():
            raise ExecutionError('PRELAUNCH_RESOURCE_CAP')
        with (output/'controller_stdout.txt').open('xb') as stdout, (output/'controller_stderr.txt').open('xb') as stderr:
            child = subprocess.Popen(command, cwd=permit.root, env=env, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            # Register immediately before any potentially failing log write.
            report.update(child_pid=child.pid, child_launches=1)
            json_write(output/'supervisor_launch.json', report)
            while child.poll() is None:
                kill_reason = sample()
                if kill_reason:
                    kill_owned_child(child, psutil)
                    break
                time.sleep(.05)
            report['exit_code'] = child.wait(timeout=5)
        kill_reason = kill_reason or sample()
        runtime = output/'runtime_cost_latest.json'
        if runtime.is_file() and runtime.stat().st_size <= limits['max_json_bytes']:
            child_cost = json.loads(runtime.read_text())
            bound = parent_peak + child_cost.get('process_OS_peak_bytes', 0)
            report['child_plus_parent_OS_peak_bound_bytes'] = bound
            if bound > limits['process_RSS_bytes']:
                kill_reason = 'PROCESS_TREE_RSS_CAP'
        result = output/'finalresult.json'
        if report['exit_code'] != 0 or kill_reason or not result.is_file():
            raise ExecutionError(kill_reason or 'CHILD_FAILED')
        if result.stat().st_size > limits['max_json_bytes']:
            raise ExecutionError('RESULT_JSON_CAP')
        terminal = json.loads(result.read_text())
        if terminal.get('status') not in ('PASS','PASS_STAGE') or terminal.get('card_id') != permit.card_id:
            raise ExecutionError('CHILD_RESULT_INVALID')
        report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', failure_type=type(exc).__name__, failure_status=getattr(exc,'status','SUPERVISOR_FAILED'), detail=str(exc))
        if child is not None and child.poll() is None:
            kill_owned_child(child,psutil)
            child.wait(timeout=5)
    finally:
        report.update(elapsed_seconds=time.monotonic()-started, sampled_tree_RSS_peak_bytes=peak_rss,
            sampled_OS_peak_sum_bytes=peak_os, process_peaks=per_process,
            persisted_bytes=output_bytes(output), kill_reason=kill_reason)
        if cap_reason(report['elapsed_seconds'], max(peak_rss,peak_os), report['persisted_bytes'], limits):
            report['status'] = 'FAIL'
        json_write(output/'supervisor_result.json', report)
        if output_bytes(output) > limits['max_output_bytes']:
            report.update(status='FAIL', failure_status='OUTPUT_CAP')
            json_write(output/'supervisor_result.json', report, exclusive=False)
    return report
