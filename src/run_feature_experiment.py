"""Explicit bounded feature fits. No acquisition/encoder/automatic tuning.

Use --preflight on a draft. Array execution requires a frozen manifest/config.
N3 saves frozen predictions before opening evaluation labels. Output directories
must be new; failures preserve config and a status receipt. Checkpoints are local.
"""
import argparse
from dataclasses import fields, is_dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch

from .feature_io import FeatureStore, load_n1_training, load_n3_role, preflight


def serial(value):
    if isinstance(value, Fraction): return {'fraction': [value.numerator, value.denominator]}
    if isinstance(value, float) and value == math.inf: return {'positive_infinity': True}
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    if is_dataclass(value): return {f.name: serial(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict): return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(v) for v in value]
    return value


def save_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(serial(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def source_hashes():
    base = Path(__file__).parent
    names = ('feature_io.py', 'run_feature_experiment.py', 'method_contract.py',
        'method_training.py', 'n1_conditional_field.py', 'n1_product_moment.py',
        'n1_benchmark.py', 'n3_semantic_budget.py', 'n3_pipeline.py')
    return {n: sha256((base/n).read_bytes()).hexdigest() for n in names}


def checkpoint(path, state):
    torch.save({k: v.detach().cpu() for k, v in state.items()}, path)
    return {'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path.read_bytes()).hexdigest(),
            'format': 'torch_state_dict_load_weights_only_true'}


def load_state(path, receipt):
    path = Path(path)
    if path.name != receipt['path'] or path.stat().st_size != receipt['bytes']:
        raise ValueError('checkpoint identity/size differs')
    if sha256(path.read_bytes()).hexdigest() != receipt['sha256']:
        raise ValueError('checkpoint SHA256 differs')
    return torch.load(path, map_location='cpu', weights_only=True)


def restore_n1(run_directory, mode):
    from .n1_benchmark import MatchedField
    root = Path(run_directory)
    receipt = json.loads((root/'result.json').read_text(encoding='utf-8'))
    if receipt['task'] != 'N1' or receipt['source_sha256'] != source_hashes():
        raise ValueError('task/runtime sources differ from frozen run')
    if sha256((root/'manifest_snapshot.json').read_bytes()).hexdigest() != receipt['manifest_snapshot_sha256']:
        raise ValueError('manifest snapshot changed')
    fit = receipt['result']['fits'][mode]
    if fit['status'] != 'completed':
        raise ValueError('only completed fits can be restored for release')
    metadata = fit['model_metadata']
    if metadata['mode'] != mode or fit['configuration']['mode'] != mode:
        raise ValueError('checkpoint objective mode differs')
    model = MatchedField(**metadata).double()
    model.load_state_dict(load_state(root/fit['checkpoint']['path'], fit['checkpoint']), strict=True)
    model.eval(); model.requires_grad_(False)
    return model


def restore_n3(run_directory):
    from .n3_pipeline import N3Plan, restore_pipeline
    root = Path(run_directory)
    receipt = json.loads((root/'result.json').read_text(encoding='utf-8'))
    if receipt['task'] != 'N3' or receipt['source_sha256'] != source_hashes():
        raise ValueError('task/runtime sources differ from frozen run')
    if sha256((root/'manifest_snapshot.json').read_bytes()).hexdigest() != receipt['manifest_snapshot_sha256']:
        raise ValueError('manifest snapshot changed')
    result = receipt['result']
    if result['status'] != 'completed': raise ValueError('completed pipeline required')
    manifest = json.loads((root/'manifest_snapshot.json').read_text(encoding='utf-8'))
    plan = N3Plan(**manifest['plan'])
    metadata_path = root/'pipeline_before_labels.json'
    if sha256(metadata_path.read_bytes()).hexdigest() != result['pipeline_metadata_sha256']:
        raise ValueError('pipeline metadata file changed')
    fit, calibration = restore_pipeline(json.loads(metadata_path.read_text(encoding='utf-8')),
        load_state(root/result['checkpoint']['path'], result['checkpoint']), plan)
    return fit, calibration, plan


def run(config_path, output):
    start = time.monotonic()
    cp = Path(config_path).resolve(strict=True)
    raw = cp.read_bytes(); config = json.loads(raw)
    if config.get('schema') != 'virtualst.feature_run.v1' or config.get('status') != 'frozen':
        raise ValueError('frozen virtualst.feature_run.v1 config required')
    limit = config.get('max_run_wall_seconds')
    if isinstance(limit, bool) or not isinstance(limit, (float,int)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError('positive max_run_wall_seconds required')
    def deadline():
        if time.monotonic()-start >= limit:
            raise TimeoutError('cooperative run wall budget exhausted; no automatic extension')
    manifest_path = (cp.parent/Path(config['manifest'])).resolve(strict=True)
    if sha256(manifest_path.read_bytes()).hexdigest() != config['manifest_sha256']:
        raise ValueError('manifest differs from frozen config')
    store = FeatureStore(manifest_path)
    task = store.manifest['task']
    if config['evidence_kind'] != store.manifest['evidence_kind']:
        raise ValueError('config and manifest evidence kind differ')
    if store.manifest.get('unresolved'):
        raise ValueError('unresolved manifest cannot run')
    if store.manifest['evidence_kind'] == 'real_development':
        # No implicit permission or scientific design supplied by this CLI.
        if config.get('scientific_protocol_status') != 'frozen':
            raise ValueError('real development scientific protocol is not frozen')
        for key in ('protocol_sha256', 'resource_authorization_evidence', 'predefined_endpoints'):
            if not config.get(key): raise ValueError('real run missing '+key)
        protocol_path = (cp.parent/Path(config['protocol_file'])).resolve(strict=True)
        if protocol_path.stat().st_size > 4*1024**2 or sha256(protocol_path.read_bytes()).hexdigest() != config['protocol_sha256']:
            raise ValueError('scientific protocol file differs from frozen hash')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'config_snapshot.json', config)
    save_json(out/'manifest_snapshot.json', store.manifest)
    base = dict(task=task, evidence_kind=store.manifest['evidence_kind'],
        config_sha256=sha256(raw).hexdigest(), manifest_sha256=store.manifest_sha256,
        manifest_snapshot_sha256=sha256((out/'manifest_snapshot.json').read_bytes()).hexdigest(),
        source_sha256=source_hashes(), scientific_validity_established=False,
        raw_data_copied=False, installed_or_downloaded=False)
    try:
        deadline()
        if task == 'N1':
            from .n1_benchmark import run_n1_comparison
            sections, contract = load_n1_training(store, config['artifact_id'])
            deadline()
            kwargs = dict(config['fit'])
            declared_total = kwargs.get('max_total_wall_seconds',
                kwargs['max_wall_seconds'] * len(kwargs.get('modes', ('conditional','poisson','nb','product_moment','protected','joint'))))
            kwargs['max_total_wall_seconds'] = min(declared_total, limit-(time.monotonic()-start))
            result = run_n1_comparison(sections, contract, config['artifact_id'], **kwargs)
            for mode, fit in result['fits'].items():
                model = fit.pop('model')
                fit['checkpoint'] = checkpoint(out/f'{mode}.pt', model.state_dict())
                first = sections[0]
                fit['model_metadata'] = dict(feature_dim=first.features.shape[1], context_dim=first.context.numel(),
                    gene_ids=first.gene_ids, mode=mode, rank=fit['configuration']['rank'],
                    hidden_dim=fit['configuration']['hidden_dim'])
        elif task == 'N3':
            from .n3_pipeline import fit_geometry, calibrate_pipeline, predict_episode, evaluate_prediction, export_pipeline
            episodes, labels, plan = load_n3_role(store, 'geometry_fit', include_labels=True)
            deadline()
            kwargs = dict(config['fit'])
            kwargs['max_wall_seconds'] = min(kwargs['max_wall_seconds'], limit-(time.monotonic()-start))
            fit = fit_geometry(episodes, labels, plan, **kwargs)
            if fit.status != 'completed':
                result = {'status': fit.status, 'trace': fit.trace, 'steps_completed': fit.steps_completed,
                          'calibration_executed': False, 'evaluation_executed': False}
            else:
                ce, cy, _ = load_n3_role(store, 'calibration', include_labels=True)
                deadline()
                cal = calibrate_pipeline(fit, ce, cy, plan, patients_exchangeable=config['patients_exchangeable'])
                deadline()
                evaluation, _ = load_n3_role(store, 'evaluation')
                predictions = []
                for episode in evaluation:
                    deadline(); predictions.append(predict_episode(fit, cal, episode, plan))
                save_json(out/'predictions_before_labels.json', predictions)
                save_json(out/'pipeline_before_labels.json', export_pipeline(fit,cal,plan))
                cp_receipt = checkpoint(out/'geometry.pt', fit.model.state_dict())
                save_json(out/'access_before_evaluation_labels.json', store.access_log)
                deadline()
                _, ey, _ = load_n3_role(store, 'evaluation', include_labels=True)
                measured = [evaluate_prediction(p, y, plan) for p, y in zip(predictions, ey)]
                result = dict(status='completed', trace=fit.trace, steps_completed=fit.steps_completed,
                    fit_config=fit.config, calibration=cal, patient_results=measured,
                    checkpoint=cp_receipt,
                    pipeline_metadata_sha256=sha256((out/'pipeline_before_labels.json').read_bytes()).hexdigest(),
                    comparison_scope='same fixed mean/geometry; per-family marginal guarantee only',
                    calibration_executed=True, evaluation_executed=True)
        else:
            raise ValueError('unsupported task')
        deadline()
        payload = dict(base, result=result, elapsed_seconds=time.monotonic()-start, access_log=store.access_log)
        save_json(out/'result.json', payload)
        save_json(out/'status.json', dict(status=result['status'], elapsed_seconds=time.monotonic()-start))
        return payload
    except Exception as error:
        save_json(out/'status.json', dict(base, status='failed', error_type=type(error).__name__,
            error=str(error), elapsed_seconds=time.monotonic()-start, access_log=store.access_log))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        cp = Path(args.config).resolve(strict=True)
        config = json.loads(cp.read_text(encoding='utf-8'))
        report = preflight(cp.parent/config['manifest'])
        if config.get('status') != 'frozen':
            report['unresolved'].append('config_not_frozen'); report['ready_for_adapter'] = False
        if config.get('status') == 'frozen':
            if sha256((cp.parent/config['manifest']).read_bytes()).hexdigest() != config.get('manifest_sha256'):
                report['unresolved'].append('manifest_hash_mismatch'); report['ready_for_adapter'] = False
        print(json.dumps(report, ensure_ascii=False, indent=2)); return
    if not args.output: parser.error('--output is required for execution')
    report = run(args.config, args.output)
    print(json.dumps({'status': report['result']['status'], 'evidence_kind': report['evidence_kind'],
        'output': str(Path(args.output).resolve())}, ensure_ascii=False))


if __name__ == '__main__': main()
