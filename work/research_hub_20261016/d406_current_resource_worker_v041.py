"""One separately admitted current-body resource price; no RNA or updates."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument('--card', required=True)
    p.add_argument('--sha', required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--deadline', type=float)
    args = p.parse_args()
    card_path = Q.owned(args.card)
    if Q.sha(card_path) != args.sha:
        raise ValueError('root resource admission seal differs')
    card = json.loads(card_path.read_text(encoding='utf-8'))
    if card['wrapper_sha256'] != Q.sha(__file__):
        raise ValueError('resource wrapper source drift')
    Q.checked_sources(card['source_hashes'])
    directory = Q.owned(card['output_directory'])
    if not args.worker:
        if directory.exists():
            raise ValueError('fresh resource output required; no restart')
        directory.mkdir(parents=True)
        monitor = directory/'monitor'
        monitor.mkdir()
        deadline = start + 240
        command = [sys.executable, str(Path(__file__)), '--card', str(card_path),
                   '--sha', args.sha, '--worker', '--deadline', str(deadline)]
        result = Q.supervise(command, monitor, deadline, 3*Q.GIB, 2*Q.GIB)
        Q.atomic_json(directory/'supervisor_terminal.json', result)
        return 0 if result['status'] == 'CHILD_EXITED' and result['returncode'] == 0 else 1
    if args.deadline is None or not start < args.deadline <= start+240:
        raise ValueError('original owned resource deadline required')
    Q.atomic_json(directory/'progress.json', {'stage': 'IMPORTING_RUNTIME'})
    import torch
    from work.research_hub_20261016.d406_fit_control_v041 import FitControl
    torch.set_num_threads(1)
    peaks = {'private_bytes': 0, 'RSS_bytes': 0, 'OS_peak_commit_bytes': 0}

    def sample():
        value = Q.stdlib_memory()
        for k in peaks:
            peaks[k] = max(peaks[k], value[k])
        return value

    ctl = FitControl(deadline=args.deadline, memory_limit_bytes=3*Q.GIB,
                     min_available_bytes=2*Q.GIB, memory_sample=sample,
                     identity={'card_sha256': args.sha, 'prepared': card['prepared_manifest_sha256']})
    try:
        result = Q.run_resource_only(Q.owned(card['prepared_directory']),
                                     card['prepared_manifest_sha256'], card, ctl)
        result.update(elapsed_seconds=time.monotonic()-start,
                      observed_peaks=peaks, final_memory=sample(),
                      wrapper_sha256=card['wrapper_sha256'], card_sha256=args.sha)
        Q.atomic_json(directory/'result.json', result, args.deadline)
        return 0
    except BaseException as exc:
        Q.atomic_json(directory/'failure.json', {
            'status': getattr(exc, 'terminal', 'FAILED_RESOURCE_EXECUTION'),
            'error': repr(exc), 'phase': ctl.last_phase,
            'elapsed_seconds': time.monotonic()-start, 'observed_peaks': peaks,
            'real_RNA_reads': 0, 'optimizer_updates': 0, 'restart': False})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
