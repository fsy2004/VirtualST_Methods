"""One prospectively frozen F-only discriminator; parent enforces process limits."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pinned(entry):
    path = (ROOT / entry['path']).resolve()
    if not path.is_relative_to(ROOT) or sha(path) != entry['sha256']:
        raise ValueError('Frozen input/source mismatch: ' + entry['path'])
    return path


def worker(args, card):
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    from virtualst.cached_native_io import load_cached_case, read_native_panel, combine_cached_features
    from virtualst.stagewise_native_risk import BaseReference, NativeBatch
    from virtualst.stagewise_native_risk.core import line_candidate
    from virtualst.molecular_spatial_field import SpatialConfig, fit_rank_one_spatial_field, fit_spatial_field, _subset
    from virtualst.scene_budget import BudgetConfig, fit_scene_budget
    out = args.output
    progress = dict(phase='input', completed_fits=0, completed_adam_updates=0,
                    completed_loading_updates=0, completed_dual_solves=0, attempted_fits=0)
    def checkpoint(**updates):
        progress.update(updates)
        write(out / 'progress.json', progress)
    checkpoint()
    base = BaseReference(**card['base_reference'])
    cases, panels, groups, scenes = [], [], [], []
    genes, symbols = tuple(card['gene_ids']), tuple(card['symbols'])
    if [r['case_id'] for r in card['cases']] != ['A1', 'B1', 'C1', 'D1'] or len(genes) != 15:
        raise ValueError('Exact four F cases and fixed fifteen genes required')
    for row in card['cases']:
        paths = {kind: pinned(entry) for kind, entry in row['pins'].items()}
        case = load_cached_case(paths['features'], paths['selection'], row['case_id'], row['group_id'], base)
        panel = read_native_panel(paths['counts'], case, symbols, genes, role='fit')
        cases.append(case); panels.append(panel)
        groups.extend([case.group_id] * len(case.spot_ids))
        scenes.extend([case.case_id] * len(case.spot_ids))
    features = combine_cached_features(cases)
    y = np.concatenate([p.targets for p in panels]); mask = np.concatenate([p.mask for p in panels])
    groups, scenes = tuple(groups), tuple(scenes)
    batch = NativeBatch(features, y, mask, groups, genes, features.row_ids)
    unique = tuple(dict.fromkeys(groups))
    if len(unique) != 4:
        raise ValueError('Four distinct reported fitting groups required')
    with np.load(pinned(card['molecular_profiles']), allow_pickle=False) as saved:
        columns = [tuple(saved['gene_ids'].tolist()).index(g) for g in genes]
        molecular = saved['raw_profiles'][:, :, columns].copy()
    if molecular.shape != (2, 8, 15) or not np.isfinite(molecular).all() or (molecular < 0).any():
        raise ValueError('Expected two-condition eight-donor finite raw profiles')
    control = molecular[0].mean(0); delta = (molecular[1] - molecular[0]).mean(0)
    ratio = np.divide(delta, control, out=np.zeros(len(genes)), where=control > 0)
    np.savez_compressed(out / 'native_inputs.npz', targets=y, mask=mask, row_ids=np.array(batch.row_ids),
                        groups=np.array(groups), scenes=np.array(scenes), gene_ids=np.array(genes),
                        symbols=np.array(symbols), program_ratio=ratio, source_control=control, source_delta=delta)
    write(out / 'input_audits.json', dict(audits=[p.audit for p in panels],
          unsupported_source_genes=[g for g, c in zip(genes, control) if c == 0],
          ratio_rule='mean donor stimulated-minus-control / mean donor control; zero when unsupported'))
    cfg = SpatialConfig(**card['spatial_config'])
    def score(target, predicted, observed, labels):
        values = {}
        labels = np.asarray(labels)
        for group in dict.fromkeys(labels.tolist()):
            keep = labels == group
            residual = (predicted[keep][observed[keep]] - target[keep][observed[keep]])
            if not np.isfinite(residual).all() or not len(residual):
                raise ValueError('Invalid scored residual')
            values[group] = float(np.mean(residual ** 2))
        return dict(group_mse=values, equal_group_mse=float(np.mean(list(values.values()))))
    summaries = {}
    for arm in card['arms']:
        name = arm['name']; folder = out / name; folder.mkdir()
        candidates = np.empty_like(y); baselines = np.empty_like(y); folds = []
        def fit(current, ids):
            if arm['family'] == 'free_gene':
                return fit_spatial_field(current, ids, cfg)
            return fit_rank_one_spatial_field(current, ids, cfg,
                initialization=arm['initialization'], program_ratio=ratio,
                learn_loading=arm['learn_loading'], prior_strength=card['beta'])
        for index, held_group in enumerate(unique):
            keep = np.array([g != held_group for g in groups]); held = ~keep
            train = _subset(batch, keep)
            checkpoint(phase='allocation_fit', arm=name, held_group=held_group, in_progress_max_updates=100, attempted_fits=progress['attempted_fits'] + 1)
            fitted = fit(train, tuple(s for s, k in zip(scenes, keep) if k))
            fitted.model.save(folder / f'fold_{index}_model.npz')
            baselines[held] = fitted.model.mean_counts
            for scene in dict.fromkeys(s for s, k in zip(scenes, held) if k):
                rows = held & np.array([s == scene for s in scenes]); current = _subset(batch, rows)
                candidates[rows] = fitted.model.predict_scene(current.features, scene_id=scene,
                                                             complete_row_ids=current.row_ids).values
            fold = dict(held_group=held_group, fit_groups=list(dict.fromkeys(train.groups)),
                        status=fitted.status, alpha=fitted.model.alpha, history=fitted.history,
                        loading_provenance=fitted.model.loading_provenance)
            folds.append(fold); write(folder / f'fold_{index}_history.json', fold)
            # Partial arrays explicitly identify which rows have valid predictions.
            done = np.isin(np.array(groups), np.array(unique[:index + 1]))
            np.savez_compressed(folder / 'crossfit_partial.npz', valid_rows=done,
                                predictions=np.where(done[:, None], candidates, np.nan),
                                baselines=np.where(done[:, None], baselines, np.nan))
            checkpoint(completed_fits=progress['completed_fits'] + 1,
                completed_adam_updates=progress['completed_adam_updates'] + cfg.steps,
                completed_loading_updates=progress['completed_loading_updates'] +
                    (cfg.steps if arm.get('learn_loading', False) else 0), in_progress_max_updates=0)
        trial = line_candidate(y, baselines, candidates, mask, groups, cfg.alpha_ridge)
        alpha = trial['alpha'] if trial['admissible'] else 0.
        selected = baselines + alpha * (candidates - baselines)
        np.savez_compressed(folder / 'crossfit.npz', candidates=candidates, baselines=baselines,
                            selected=selected, mask=mask, targets=y, row_ids=np.array(batch.row_ids),
                            groups=np.array(groups), scenes=np.array(scenes), gene_ids=np.array(genes), alpha=alpha)
        checkpoint(phase='allocation_refit', arm=name, held_group=None, in_progress_max_updates=100, attempted_fits=progress['attempted_fits'] + 1)
        refit = fit(batch, scenes)
        refit.model.save(folder / 'all_F_unshrunk_model.npz')
        final = replace(refit.model, alpha=refit.model.alpha * alpha)
        final.save(folder / 'all_F_transfer_selected_model.npz')
        predictions = np.empty_like(y)
        for case in cases:
            rows = np.array([s == case.case_id for s in scenes])
            predictions[rows] = final.predict_scene(case.features, scene_id=case.case_id,
                                                   complete_row_ids=case.features.row_ids).values
        constant = np.broadcast_to(final.mean_counts, y.shape)
        np.savez_compressed(folder / 'all_F_predictions.npz', predictions=predictions, baselines=constant)
        summary = dict(folds=folds, transfer_trial=trial, transfer_alpha=alpha,
                       refit_history=refit.history, refit_status=refit.status, refit_alpha=refit.model.alpha,
                       final_alpha=final.alpha, loading_provenance=refit.model.loading_provenance,
                       crossfit_before_transfer_selection=score(y, candidates, mask, groups),
                       crossfit_baseline=score(y, baselines, mask, groups),
                       crossfit_after_transfer_selection=score(y, selected, mask, groups),
                       all_F_refit=score(y, predictions, mask, groups),
                       all_F_constant=score(y, constant, mask, groups))
        write(folder / 'result.json', summary); summaries[name] = summary
        checkpoint(completed_fits=progress['completed_fits'] + 1,
            completed_adam_updates=progress['completed_adam_updates'] + cfg.steps,
            completed_loading_updates=progress['completed_loading_updates'] +
                (cfg.steps if arm.get('learn_loading', False) else 0), in_progress_max_updates=0)
    checkpoint(phase='separate_scene_budget', in_progress_max_dual_solves=5)
    budget = fit_scene_budget(batch, scenes, BudgetConfig(**card['budget_config']))
    budget.model.save(out / 'scene_budget_model.npz')
    budget_selected = budget.cv_baselines + budget.model.eta * (budget.cv_predictions - budget.cv_baselines)
    np.savez_compressed(out / 'scene_budget_crossfit.npz', targets=budget.group_targets,
                        baselines=budget.cv_baselines, candidates=budget.cv_predictions, selected=budget_selected,
                        group_ids=np.array(budget.group_ids), gene_ids=np.array(genes), eta=budget.model.eta)
    observed = np.ones_like(budget.group_targets, bool)
    budget_report = dict(history=budget.history, eta=budget.model.eta, status=budget.status,
        baseline=score(budget.group_targets, budget.cv_baselines, observed, budget.group_ids),
        candidate=score(budget.group_targets, budget.cv_predictions, observed, budget.group_ids),
        selected=score(budget.group_targets, budget_selected, observed, budget.group_ids),
        operation='Separate group-mean prediction; never coupled to allocation or compared as allocation superiority')
    write(out / 'scene_budget_result.json', budget_report)
    checkpoint(phase='complete', completed_dual_solves=5, in_progress_max_dual_solves=0)
    write(out / 'result.json', dict(status='COMPLETE', arms=summaries, scene_budget=budget_report,
        work=progress, interpretation=card['interpretation'], H_access=False))


def supervise(args, card):
    if os.name != 'nt':
        raise RuntimeError('Frozen bounded supervisor requires Windows')
    if args.output.resolve() != (ROOT / card['output']).resolve():
        raise ValueError('Output must equal the prospectively fixed fresh path')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); peak = None; proc = None
    status = args.output / 'status.json'
    write(status, dict(status='STARTED', source_commit=args.source_commit))
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        if head != args.source_commit:
            raise ValueError('Source commit must be the current frozen HEAD')
        for entry in card['source_pins'] + [card['driver']]:
            pinned(entry)
        # Freeze includes the driver and card; reject uncommitted scientific bytes.
        for path in [e['path'] for e in card['source_pins']] + [card['driver']['path'], str(args.card.resolve().relative_to(ROOT)).replace('\\', '/')]:
            blob = subprocess.check_output(['git', 'show', args.source_commit + ':' + path], cwd=ROOT)
            if blob != (ROOT / path).read_bytes():
                raise ValueError('Working bytes differ from frozen commit: ' + path)
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]; api.restype = wintypes.BOOL
        with (args.output / 'stdout.txt').open('w', encoding='utf8') as stdout, (args.output / 'stderr.txt').open('w', encoding='utf8') as stderr:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--card', str(args.card.resolve()),
                '--output', str(args.output.resolve()), '--source-commit', args.source_commit, '--worker'],
                cwd=ROOT, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                counters = Counters(); counters.cb = ctypes.sizeof(counters)
                if not api(wintypes.HANDLE(int(proc._handle)), ctypes.byref(counters), counters.cb):
                    if proc.poll() is not None: break
                    raise ctypes.WinError(ctypes.get_last_error())
                peak = max(peak or 0, counters.PeakWorkingSetSize)
                if peak > card['limits']['rss_bytes']: raise MemoryError('Frozen RSS cap reached')
                if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
                time.sleep(.1)
            if proc.wait() != 0: raise RuntimeError('Worker failed; retained stderr/partial progress')
        if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
        write(status, dict(status='COMPLETE', source_commit=args.source_commit, card_sha256=sha(args.card),
            elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak, sample_seconds=.1,
            limits=card['limits'], H_access=False))
    except BaseException as error:
        # Persist failure before terminating an in-flight fit; previous fold states survive.
        write(status, dict(status='FAILED_PARTIAL', error_type=type(error).__name__, message=str(error),
            elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak,
            source_commit=args.source_commit, partial_progress='progress.json', no_rescue=True))
        if proc is not None and proc.poll() is None:
            proc.kill(); proc.wait()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--card', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(); card = json.loads(args.card.read_text(encoding='utf8'))
    if args.worker:
        try: worker(args, card)
        except BaseException:
            (args.output / 'worker_error.txt').write_text(traceback.format_exc(), encoding='utf8')
            raise
    else: supervise(args, card)


if __name__ == '__main__':
    main()


