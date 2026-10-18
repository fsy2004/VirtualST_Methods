"""One NEW patient-predictive comparison; exact source lease and held-read gate."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time

import numpy as np

from fusion_native_io_v001 import RealInputs, HeldGate, canonical, digest, pin_file, write_json, scoped, select_panel
from run_fusion_native_v001 import Events, save_npz, manifest, make_atomic, raw_mse, comparison, output_pin
from run_native_psd_v001 import cached_feature

ARMS = ('softplus_direct', 'span_ridge', 'hierarchical_erm', 'patient_meta')
FIT = ('A1', 'B1', 'C1', 'D1')
HELD = ('E1', 'F1', 'G2', 'H1')
TRANSFER_MODES = dict(span_ridge='ridge', hierarchical_erm='erm', patient_meta='meta')
CONTEXT_RULE = 'sha256(native-transfer-context-v001|seed|case_id|support_id)_ascending_lexical_ties'


def check_card(card, *, mode='actual'):
    if card.get('schema') != 'virtualst.native_transfer.card.v001':
        raise ValueError('NEW transfer card required')
    if card.get('card_id') != digest({k: v for k, v in card.items() if k != 'card_id'}):
        raise ValueError('Transfer card identity mismatch')
    if tuple(card['arm_ids']) != ARMS or tuple(card['fit_case_ids']) != FIT or tuple(card['held_case_ids']) != HELD:
        raise ValueError('Four-arm case contract')
    if [c['case_id'] for c in card['cases']] != list(FIT+HELD) or len({c['patient_id'] for c in card['cases']}) != 8:
        raise ValueError('Eight declared distinct patient groups required')
    if card['source_digest'] != digest(sorted(card['source_pins'], key=lambda p: p['path'])):
        raise ValueError('Exact source closure')
    if set(card['configurations']) != set(ARMS) or card['configuration_count_per_arm'] != 1:
        raise ValueError('One prospective configuration per arm')
    if card['model_seed'] != 20261018:
        raise ValueError('Declared NEW estimator seed')
    if card['support_selection_seed'] != card['seed']:
        raise ValueError('Explicit support-selection seed differs from IO seed')
    if mode == 'actual' and (card['seed'] != 20261017 or card['support_policy'] != dict(fit=16, held=32)
                             or card['context_size'] != 16 or card['panel']['size'] != 128):
        raise ValueError('Frozen cache selection seed/native support/context/panel')
    if mode not in ('actual', 'constructed'):
        raise ValueError('Explicit actual/constructed mode')
    if card['context_size'] != card['support_policy']['fit'] or card['context_size'] > card['support_policy']['held']:
        raise ValueError('Fitting/context equality and sufficient held H inventory')
    selection = card['context_selection']
    if (selection['rule'] != CONTEXT_RULE or selection['seed'] != card['model_seed']
            or selection['context_size'] != card['context_size'] or set(selection['cases']) != set(FIT+HELD)):
        raise ValueError('Prospective H-only context selection protocol')
    for case in FIT+HELD:
        inventory = card['support_plans'][case]['support_ids']
        chosen = sorted(inventory, key=lambda support: (hashlib.sha256(
            f"native-transfer-context-v001|{card['model_seed']}|{case}|{support}".encode()).hexdigest(), support))[:card['context_size']]
        if selection['cases'][case] != dict(support_ids=inventory, chosen_ids=chosen):
            raise ValueError('Prospective context IDs differ from fixed metadata hash')


def admit(root, card_path, release_path, *, mode='actual'):
    card = json.loads(scoped(root, card_path).read_text(encoding='utf-8'))
    check_card(card, mode=mode)
    release = json.loads(scoped(root, release_path).read_text(encoding='utf-8'))
    expected = dict(schema='virtualst.native_transfer.owner_release.v001', card_id=card['card_id'],
                    source_digest=card['source_digest'], authority='D234',
                    allowed_stage='one_finite_actual_micro', invocations=1)
    if release != expected:
        raise ValueError('One NEW finite transfer release required')
    for entry in card['source_pins']:
        if pin_file(scoped(root, entry['path']), entry['path']) != entry:
            raise ValueError('Frozen NEW source changed: '+entry['path'])
    return card, release


def residual_decomposition(mean, counts, observed):
    residual = np.where(observed, mean-counts, 0.)
    n = int(observed.sum())
    n_gene = observed.sum(0)
    center = np.divide(residual.sum(0), n_gene, out=np.zeros(mean.shape[1]), where=n_gene > 0)
    bias = float((n_gene*center**2).sum()/n)
    centered = float(np.where(observed, residual-center, 0.).__pow__(2).sum()/n)
    mse = float((residual**2).sum()/n)
    if not np.isclose(mse, bias+centered, rtol=1e-10, atol=1e-10):
        raise ValueError('Exact descriptive residual identity')
    return dict(raw_mse=mse, squared_gene_mean_residual_component=bias,
                centered_residual_component=centered,
                scope='Descriptive saved observed entries; no fitted held calibration or identified cause.')


def execute(root, card, release, *, mode='actual'):
    import psutil
    import torch
    from virtualst.fused_native_v001.training import Control, fit_model as soft_fit
    from virtualst.fused_native_v001.persistence import save_h_only as soft_save, load_h_only as soft_load
    from virtualst.native_transfer_v001.context import make_context
    from virtualst.native_transfer_v001.training import fit_model as transfer_fit
    from virtualst.native_transfer_v001.persistence import save_h_only as transfer_save, load_h_only as transfer_load

    check_card(card, mode=mode)
    torch.set_num_threads(1)
    root = Path(root).resolve()
    output = scoped(root, card['output_relative'])
    output.mkdir(parents=True, exist_ok=False)
    for leaf in ('features', 'fit_runs', 'models', 'predictions', 'truth', 'scores'):
        (output/leaf).mkdir()
    began = time.monotonic()
    rss_peak = 0
    write_json(output/'card.json', card)
    write_json(output/'owner_release.json', release)
    write_json(output/'lease.json', dict(card_id=card['card_id'], pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), reservation='EXCLUSIVE_ONE_INVOCATION'))
    events = Events(output/'events.jsonl', began)

    def budget():
        nonlocal rss_peak
        rss_peak = max(rss_peak, psutil.Process().memory_info().rss)
        if time.monotonic()-began > card['limits']['wall_seconds']-5:
            raise RuntimeError('TOTAL_TIME_LIMIT')
        if rss_peak > card['limits']['RSS_bytes']:
            raise RuntimeError('PROCESS_RSS_LIMIT')

    try:
        if mode == 'actual' and (platform.python_version() != '3.12.5' or str(torch.__version__) != '2.6.0+cu124'):
            raise ValueError('Exact prospective actual runtime')
        inputs = RealInputs(root, card, ledger=events)
        plans = {c: inputs.selection(c) for c in FIT+HELD}
        if plans != card['support_plans']:
            raise ValueError('Frozen cached-support metadata differs')
        write_json(output/'support_plan.json', dict(cases=[plans[c] for c in FIT+HELD]))
        features = {}
        contexts = {}
        context_metadata = {}
        for case in FIT+HELD:
            f = cached_feature(inputs, case, plans[case], output, events, card)
            features[case] = dict(f, tensor=torch.tensor(f['h'], dtype=torch.float64),
                row=torch.tensor(f['row'], dtype=torch.int64), col=torch.tensor(f['col'], dtype=torch.int64),
                weight=torch.tensor(f['weight'], dtype=torch.float64))
            query = make_atomic(features[case], None, ('H_ONLY_CONTEXT_PLACEHOLDER',))
            contexts[case] = make_context(query, context_size=card['context_size'], seed=card['model_seed'])
            context_metadata[case] = contexts[case].metadata()
            metadata = context_metadata[case]
            planned = card['context_selection']['cases'][case]
            if (metadata['support_ids'] != planned['support_ids'] or metadata['chosen_ids'] != planned['chosen_ids']
                    or metadata['rule'] != CONTEXT_RULE or metadata['seed'] != card['model_seed']
                    or metadata['context_size'] != card['context_size']):
                raise ValueError('Source H-only context differs before any fitting RNA read')
            events.append(dict(event='H_ONLY_CONTEXT_READY', case_id=case,
                               context_identity=digest(context_metadata[case])))
            budget()
        write_json(output/'context_plan.json', dict(context_size=card['context_size'],
            context_seed=card['model_seed'], cases=context_metadata))
        # All eight context packs were made with no RNA; held original streams remain closed.
        raw = {c: inputs.counts(c, plans[c]) for c in FIT}
        reports = []
        folds = {arm: [] for arm in ARMS}
        panels = {}
        models = {}

        def panel_for(train):
            key = tuple(train)
            if key not in panels:
                panels[key] = select_panel([raw[c] for c in key], training_ids=key, size=card['panel']['size'])
            return panels[key]

        def one(arm, held, train):
            budget()
            fit_id = arm+'__'+(held or 'final')
            panel_genes, panel = panel_for(train)
            # This union depends on T only, excluding the outer diagnostic held patient.
            union = tuple(sorted({gene for c in train for gene in raw[c].gene_ids}))
            engine = 'softplus_adam' if arm == 'softplus_direct' else 'native_transfer'
            events.append(dict(event='FIT_STARTED', fit_id=fit_id, arm_id=arm, engine=engine,
                held_case_id=held, train_case_ids=list(train), panel_identity=panel['identity'],
                all_fitting_gene_union_identity=digest(union)))
            start = time.monotonic()
            if arm == 'softplus_direct':
                cases = [make_atomic(features[c], raw[c], panel_genes) for c in train]
                settings = card['configurations'][arm]
                kwargs = dict(settings['model'])
                kwargs['dtype'] = torch.float64
                fit = soft_fit(cases, panel_genes, Control(**settings['control']), model_kwargs=kwargs,
                    seconds=card['fit']['seconds']-2., max_steps=settings['max_steps'],
                    lr=settings['lr'], seed=card['model_seed'])
                model, report = fit.model, fit.report
                bank = fit.bank
            else:
                cases = [make_atomic(features[c], raw[c], union) for c in train]
                fit = transfer_fit(cases, union, mode=TRANSFER_MODES[arm],
                    panel_size=card['panel']['size'], context_size=card['context_size'],
                    max_steps=card['configurations'][arm]['max_steps'],
                    seconds=card['fit']['seconds']-2., seed=card['model_seed'],
                    geometry=card['configurations'][arm]['geometry'],
                    final_reserve_seconds=card['configurations'][arm]['final_reserve_seconds'])
                model, report = fit.model, fit.report
                bank = None
            wrapper = dict(fit_id=fit_id, card_id=card['card_id'], arm_id=arm, engine=engine,
                held_case_id=held, train_case_ids=list(train), final_panel_identity=panel['identity'],
                all_fitting_gene_union_identity=digest(union),
                configuration=card['configurations'][arm], report=report)
            relative = 'fit_runs/'+fit_id+'.json'
            write_json(output/relative, wrapper)
            reports.append(wrapper)
            events.append(dict(event='FIT_RETURNED', fit_id=fit_id, arm_id=arm, report_path=relative,
                status=report.get('status'), wrapper_seconds=time.monotonic()-start))
            if model is None or report.get('status') == 'NO_COMPLETE_PREDICTOR':
                raise ValueError('No complete final predictor: '+fit_id)
            if any(word in str(report.get('status', '')).lower() for word in ('failed', 'nonfinite', 'exception')):
                raise ValueError('Invalid source fit: '+fit_id)
            if tuple(model.gene_ids) != tuple(panel_genes):
                raise ValueError('Source final T-only gene panel disagrees with root ranking: '+fit_id)
            budget()
            return model, bank, relative, panel_genes, panel

        def predict(model, bank, arm, case, genes):
            query = make_atomic(features[case], None, genes)
            with torch.no_grad():
                if arm == 'softplus_direct':
                    value = model.predict_mean(query, bank, reference_enabled=False)
                else:
                    value = model.predict_mean(query, context=contexts[case])
            return value.detach().cpu().numpy().astype(np.float64, copy=False)

        for arm in ARMS:
            for held in FIT:
                train = tuple(c for c in FIT if c != held)
                model, bank, relative, genes, panel = one(arm, held, train)
                score = raw_mse(predict(model, bank, arm, held, genes), raw[held], genes)
                folds[arm].append(dict(held_case_id=held, train_case_ids=list(train),
                    panel=panel, fit_report_path=relative, **score))
                events.append(dict(event='DIAGNOSTIC_FOLD_SCORED', arm_id=arm, held_case_id=held,
                    panel_identity=panel['identity'], mse=score['mse']))
                del model, bank
                gc.collect()
                budget()
        write_json(output/'diagnostic_folds.json', dict(purpose='Diagnostics only; no arm/config selection', by_arm=folds))
        genes, final_panel = panel_for(FIT)
        write_json(output/'panel.json', final_panel)
        for arm in ARMS:
            model, bank, relative, got_genes, panel = one(arm, None, FIT)
            ancestry = dict(card_id=card['card_id'], arm_id=arm, source_digest=card['source_digest'],
                panel_identity=panel['identity'], feature_contract=card['feature_contract'], backbone_adapted=False)
            if arm == 'softplus_direct':
                soft_save(model, bank, output/'models'/arm, ancestry=ancestry)
            else:
                transfer_save(model, output/'models'/arm, ancestry=ancestry)
            models[arm] = dict(manifest(output, output/'models'/arm), final_fit_report=relative)
            del model, bank
            gc.collect()
            budget()
        prediction_paths = {}
        for arm in ARMS:
            if arm == 'softplus_direct':
                model, bank, _ = soft_load(output/'models'/arm, device='cpu')
            else:
                model, _ = transfer_load(output/'models'/arm, device='cpu')
                bank = None
            events.append(dict(event='DEPLOYMENT_MODEL_RELOADED', arm_id=arm, model_identity=models[arm]['identity']))
            for case in HELD:
                mean = predict(model, bank, arm, case, genes)
                if not np.isfinite(mean).all() or np.any(mean < 0):
                    raise ValueError('Finite nonnegative aligned deployment mean required')
                meta = dict(schema='virtualst.native_transfer.prediction.v001', card_id=card['card_id'],
                    arm_id=arm, case_id=case, model_identity=models[arm]['identity'],
                    panel_identity=final_panel['identity'], feature_identity=features[case]['identity'],
                    feature_basis_identity=card['feature_basis_identity'],
                    context_identity=digest(context_metadata[case]),
                    units='expected_observed_native_count', backbone_adapted=False)
                path = output/'predictions'/(arm+'__'+case+'.npz')
                save_npz(path, mean=mean, support_ids=np.asarray(features[case]['support_ids'], dtype=np.str_),
                    gene_ids=np.asarray(genes, dtype=np.str_), metadata_json=np.asarray(canonical(meta).decode(), dtype=np.str_))
                prediction_paths[(arm, case)] = path
                events.append(dict(event='PREDICTION_SAVED', arm_id=arm, case_id=case, pin=output_pin(output, path)))
                budget()
            del model, bank
            gc.collect()
        gate = HeldGate(card_id=card['card_id'], expected_keys={(a, c) for a in ARMS for c in HELD},
                        predictions=prediction_paths, output=output)
        events.append(dict(event='PREDICTION_SEALED', seal_identity=gate.seal['identity']))
        mse = {case: {} for case in HELD}
        decompositions = {case: {} for case in HELD}
        for case in HELD:
            truth = inputs.counts(case, plans[case], genes=genes, gate=gate)
            meta = dict(schema='virtualst.native_transfer.truth.v001', card_id=card['card_id'],
                case_id=case, source_key=inputs.cases[case]['source_key'],
                input_counts_sha256=inputs.cases[case]['counts']['sha256'], seal_identity=gate.seal['identity'])
            path = output/'truth'/(case+'.npz')
            save_npz(path, counts=truth.counts, observed=truth.observed,
                support_ids=np.asarray(truth.support_ids, dtype=np.str_),
                gene_ids=np.asarray(genes, dtype=np.str_), metadata_json=np.asarray(canonical(meta).decode(), dtype=np.str_))
            events.append(dict(event='HELD_TRUTH_SAVED', case_id=case, pin=output_pin(output, path)))
            for arm in ARMS:
                with np.load(prediction_paths[(arm, case)], allow_pickle=False) as value:
                    score = raw_mse(value['mean'], truth, genes)
                    dec = residual_decomposition(value['mean'], truth.counts, truth.observed)
                mse[case][arm] = score['mse']
                decompositions[case][arm] = dec
                write_json(output/'scores'/(arm+'__'+case+'.json'),
                    dict(card_id=card['card_id'], arm_id=arm, case_id=case, decomposition=dec, **score))
            budget()
        summary = dict(fit_started=len(reports), fit_returned=len(reports), selected_states=4,
            deployment_model_reloads=4, root_panel_constructions=len(panels),
            fitting_original_count_reads=4, held_original_count_reads=4,
            wrapper_fits_by_arm={arm: sum(w['arm_id'] == arm for w in reports) for arm in ARMS},
            scientific_fit_calls=len(reports) if mode == 'actual' else 0,
            nested_cost_policy='Unmodified engine/source report per wrapper; nested head/factorization/outer counts remain separate from20wrappers.')
        write_json(output/'fitting_summary.json', summary)
        aggregate = dict(card_id=card['card_id'], per_case=[dict(case_id=c, mse=mse[c]) for c in HELD],
            primary=comparison(HELD, mse, 'patient_meta', 'softplus_direct', primary=True),
            comparisons=dict(meta_vs_erm=comparison(HELD, mse, 'patient_meta', 'hierarchical_erm'),
                             meta_vs_ridge=comparison(HELD, mse, 'patient_meta', 'span_ridge')),
            residual_decomposition=decompositions, scope=card['scientific_scope'])
        write_json(output/'aggregate.json', aggregate)
        runtime = dict(card_id=card['card_id'], elapsed_seconds=time.monotonic()-began,
            own_RSS_peak_bytes=rss_peak, cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if mode == 'actual' else 0,
            new_base_model_constructions=0, new_image_decodes=0, pure_H_cache_parent=card.get('cache_parent'),
            python=platform.python_version(), torch=str(torch.__version__))
        write_json(output/'runtime.json', runtime)
        result = dict(schema='virtualst.native_transfer.result.v001', status='COMPLETE', mode=mode,
            card_id=card['card_id'], source_digest=card['source_digest'],
            panel_identity=final_panel['identity'], models=models,
            features={c: dict(pin=features[c]['file'], feature_identity=features[c]['identity']) for c in features},
            contexts=context_metadata, aggregate=aggregate, fitting_summary=summary, runtime=runtime)
        write_json(output/'finalresult.json', result)
        events.append(dict(event='RESULT_SAVED', status='COMPLETE'))
        return output, result
    except BaseException as error:
        write_json(output/'failure.json', dict(card_id=card['card_id'], status='FAILED_OR_CAPPED',
            error_type=type(error).__name__, message=str(error), elapsed_seconds=time.monotonic()-began))
        raise
    finally:
        events.close()


def supervise(root, card_path, release_path):
    import psutil
    began = time.monotonic()
    root = Path(root).resolve()
    card, release = admit(root, card_path, release_path)
    output = scoped(root, card['output_relative'])
    job = output.parent
    if output.exists():
        raise ValueError('Exclusive NEW output already exists')
    job.mkdir(parents=True, exist_ok=True)
    write_json(job/'invocation.json', dict(card_id=card['card_id'], authority='D234', reservation='ONE_ACTUAL_INVOCATION'))
    env = dict(os.environ, PYTHONPATH=str(root/'src'), PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONHASHSEED=str(card['model_seed']))
    command = [sys.executable, '-B', str(Path(__file__).resolve()), 'run',
               '--root', str(root), '--card', card_path, '--release', release_path]
    own = psutil.Process()
    peak = own.memory_info().rss
    wall = rss = False
    with (job/'controller_stdout.txt').open('xb') as stdout, (job/'controller_stderr.txt').open('xb') as stderr:
        child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=True)
        write_json(job/'launch.json', dict(card_id=card['card_id'], supervisor_pid=os.getpid(), child_pid=child.pid, command=command))
        while child.poll() is None:
            try:
                process = psutil.Process(child.pid)
                tree = [process]+process.children(recursive=True)
                peak = max(peak, own.memory_info().rss+sum(p.memory_info().rss for p in tree if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            wall = time.monotonic()-began > card['limits']['wall_seconds']
            rss = peak > card['limits']['RSS_bytes']
            if wall or rss:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(.5)
        code = child.wait()
    gpu = False
    if (output/'runtime.json').is_file():
        gpu = json.loads((output/'runtime.json').read_text(encoding='utf-8'))['cuda_peak_allocated_bytes'] > card['limits']['GPU_bytes']
    receipt = dict(schema='virtualst.native_transfer.supervisor.v001', card_id=card['card_id'],
        status='PASS' if code == 0 and not (wall or rss or gpu) else 'FAIL', exit_code=code,
        wall_cap_exceeded=wall, RSS_cap_exceeded=rss, GPU_cap_exceeded=gpu,
        process_tree_RSS_peak_bytes=peak, elapsed_seconds=time.monotonic()-began)
    write_json(output/'supervisor_result.json' if output.is_dir() else job/'supervisor_failure.json', receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if receipt['status'] == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'supervise'))
    parser.add_argument('--root', required=True)
    parser.add_argument('--card', required=True)
    parser.add_argument('--release', required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.action == 'supervise':
        return supervise(root, args.card, args.release)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    card, release = admit(root, args.card, args.release)
    execute(root, card, release, mode='actual')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
