"""Exclusive actual-weight connectivity probe; constructed inputs, zero fitting.

The parent controller owns the single-use lease and outer resource watchdog.
This child records partial stages before every expensive operation.
"""
import time
CHILD_STARTED = time.perf_counter()
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback


class CallBudget:
    def __init__(self):
        self.calls = {'full_backbone_forwards': 0, 'native_backwards': 0,
                      'optimizer_constructor_attempts': 0, 'optimizer_updates': 0}

    def charge(self, name, limit):
        if self.calls.get(name, 0) >= limit:
            raise RuntimeError('Prospective call ceiling reached: ' + name)
        self.calls[name] = self.calls.get(name, 0) + 1


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


class TensorCosts:
    """Observe actual explicit transfers and scalar host conversions, preserving graphs."""
    def __init__(self, torch, ledger):
        self.torch, self.ledger, self.stage = torch, ledger, 'setup'
        self.originals = {}

    def add(self, key, amount=1):
        row = self.ledger.setdefault('tensor_operations_by_stage', {}).setdefault(self.stage, {})
        row[key] = row.get(key, 0) + amount

    def __enter__(self):
        torch = self.torch
        for name in ('to', 'cpu', '__bool__', '__float__'):
            original = getattr(torch.Tensor, name)
            self.originals[name] = original

            def wrapper(tensor, *args, _name=name, _original=original, **kwargs):
                start = time.perf_counter()
                result = _original(tensor, *args, **kwargs)
                self.add(_name + '_calls')
                self.add(_name + '_host_seconds', time.perf_counter() - start)
                if _name in ('__bool__', '__float__'):
                    if tensor.device.type == 'cuda':
                        self.add('cuda_scalar_host_conversion_calls')
                elif isinstance(result, torch.Tensor):
                    if tensor.device != result.device:
                        key = tensor.device.type + '_to_' + result.device.type
                        self.add(key + '_calls')
                        self.add(key + '_source_bytes', tensor.numel() * tensor.element_size())
                        self.add(key + '_destination_bytes', result.numel() * result.element_size())
                    if tensor.dtype != result.dtype:
                        self.add('dtype_conversion_calls')
                return result
            setattr(torch.Tensor, name, wrapper)
        self.original_sync = torch.cuda.synchronize

        def synchronized(*args, **kwargs):
            start = time.perf_counter()
            result = self.original_sync(*args, **kwargs)
            self.add('explicit_cuda_synchronize_calls')
            self.add('explicit_cuda_synchronize_host_seconds', time.perf_counter() - start)
            return result
        torch.cuda.synchronize = synchronized
        return self

    def __exit__(self, *unused):
        for name, method in self.originals.items():
            setattr(self.torch.Tensor, name, method)
        self.torch.cuda.synchronize = self.original_sync


def run(root, card_path, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    report = {'schema': 'virtualst.he_st_tokens.actual_probe.v001',
              'status': 'STARTING', 'actual_biological_payload': False,
              'evidence_kind': 'constructed_input_actual_weight_connectivity_only',
              'stages': [], 'loader': {}, 'call_counts': {}, 'child_pid': os.getpid()}
    budget = CallBudget()
    torch = None
    psutil_module = None
    costs = None
    CUDA_ready = False
    current_stage = 'cold_import_and_card_validation'
    progress = output / 'progress.json'

    def checkpoint():
        report['call_counts'] = dict(budget.calls)
        report['child_elapsed_seconds_including_imports'] = time.perf_counter() - CHILD_STARTED
        write_json(progress, report)

    @contextmanager
    def stage(name):
        nonlocal current_stage
        current_stage = name
        if costs is not None:
            costs.stage = name
        row = {'stage': name, 'status': 'STARTED', 'started_child_seconds': time.perf_counter() - CHILD_STARTED}
        report['stages'].append(row)
        checkpoint()
        started = time.perf_counter()
        try:
            yield
            if CUDA_ready:
                torch.cuda.synchronize('cuda:0')
            row['status'] = 'COMPLETE'
        except BaseException:
            row['status'] = 'FAILED'
            raise
        finally:
            row['host_seconds_including_stage_end_sync'] = time.perf_counter() - started
            checkpoint()

    try:
        if output != root / 'work/method_construction_20261016/he_st_tokens_v001/probe01':
            raise ValueError('Probe output must be the exclusive probe01 directory')
        if not output.is_dir() or not (output / 'lease.json').is_file():
            raise ValueError('Parent lease must exist before child start')
        checkpoint()
        from .card import load_card
        card = load_card(root, card_path, verify_pins=True)
        report['card_validation_initial'] = card.pop('_validation_costs')
        report['card_sha256'] = hashlib.sha256(Path(card_path).read_bytes()).hexdigest()
        report['seed'] = 20261017
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('Deterministic CUBLAS environment was not frozen')
        import torch as torch_module
        torch = torch_module
        import numpy as np
        import psutil
        psutil_module = psutil
        from . import loader
        from .inputs import make_objects
        from .model import NativeTokenAdapter
        from .checks import validate_native_connectivity
        from .persistence import TokenSnapshot
        from virtualst.he_st_measure_v001.score import masked_score
        if platform.python_version() != '3.12.5' or torch.__version__ != '2.6.0+cu124':
            raise ValueError('Actual interpreter/torch differs from the frozen metadata preflight')
        if not torch.cuda.is_available():
            raise RuntimeError('Frozen CUDA device unavailable; no fallback')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(20261017)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.cuda.set_device(0)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
        CUDA_ready = True
        report['runtime'] = {'python': platform.python_version(), 'python_executable': sys.executable,
            'torch': torch.__version__, 'numpy': np.__version__, 'psutil': psutil.__version__,
            'cuda_runtime': torch.version.cuda, 'device': 'cuda:0',
            'device_name': torch.cuda.get_device_name(0),
            'cpu_threads': torch.get_num_threads(), 'cpu_interop_threads': torch.get_num_interop_threads()}
        report['deterministic_policy'] = {'algorithms': True, 'eval_mode': True,
            'tf32': False, 'flash_sdp': False, 'memory_efficient_sdp': False,
            'math_sdp': True, 'cudnn_sdp': False,
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'CPU_threads': 1}
        report['cold_import_card_and_cuda_init_seconds'] = time.perf_counter() - CHILD_STARTED
        checkpoint()
        original_optimizer_init = torch.optim.Optimizer.__init__

        def forbidden_optimizer(*args, **kwargs):
            budget.calls['optimizer_constructor_attempts'] += 1
            raise RuntimeError('Optimizer construction forbidden in this probe')

        torch.optim.Optimizer.__init__ = forbidden_optimizer
        original_loader = loader.load_base
        original_loader_event = loader._event
        original_loader_increment = loader._increment

        def persistent_loader_event(*args, **kwargs):
            value = original_loader_event(*args, **kwargs)
            checkpoint()
            return value

        def persistent_loader_increment(*args, **kwargs):
            value = original_loader_increment(*args, **kwargs)
            checkpoint()
            return value

        loader._event = persistent_loader_event
        loader._increment = persistent_loader_increment

        def guarded_base(*args, **kwargs):
            if report['loader'].get('base_loads', 0) >= 2 or report['loader'].get('model_initializations', 0) >= 2:
                raise RuntimeError('At most two actual base constructions/loads')
            return original_loader(*args, **kwargs)

        loader.load_base = guarded_base

        def instrument(backbone, label):
            original = backbone.forward_features

            def features(*args, **kwargs):
                budget.charge('full_backbone_forwards', 4)
                report.setdefault('forward_labels', []).append(label)
                checkpoint()
                return original(*args, **kwargs)
            backbone.forward_features = features

        try:
            with TensorCosts(torch, report) as costs:
                with stage('fixed_synthetic_input_load_and_binding'):
                    image, record, arrays, meta = make_objects(root / 'work/method_construction_20261016/he_st_tokens_v001/inputs_v001')
                    report['input_identity'] = image.identity
                    report['native_record_identity'] = record.identity
                    report['geometry'] = image.geometry.metadata()
                    report['native_operator_identity'] = image.operator.identity
                    report['score_config'] = {'kappa': 2., 'beta': 0., 'lambda_R': 0.}
                with stage('first_hash_init_strict_base_load_device_transfer'):
                    backbone = loader.load_base(root, device='cuda:0', ledger=report['loader'], seed=20261017)
                    instrument(backbone, 'original_backbone')
                with stage('seeded_adapter_construction_no_forward'):
                    adapter = NativeTokenAdapter(backbone, device='cuda:0', seed=20261017,
                        geometry=image.geometry, B_init=arrays['B_init'])
                    report['architecture'] = adapter.architecture()
                    report['parameters'] = adapter.parameter_report()
                    report['completed_adapter_initializations'] = 1
                    report['new_head_profile_parameters_per_adapter'] = sum(
                        p.numel() for name, p in adapter.named_parameters() if not name.startswith('backbone.'))
                    report['seeded_linear_layers_per_adapter'] = 3
                    report['CPU64_profile_parameter_tensors_per_adapter'] = 1
                with stage('adapter_graph_forward_1'):
                    comp = adapter(image)
                    report['adapter_forward_cost'] = dict(adapter.last_cost)
                    if tuple(comp['sequence'].shape) != (2, 197, 768):
                        raise ValueError('Actual token dimensions differ from the prospective contract')
                    report['token_sequence_shape'] = list(comp['sequence'].shape)
                    baseline = comp['mu'].detach().numpy().copy()
                    cls = comp['sequence'][:, 0, :].detach().clone()
                with stage('native_CPU64_masked_score_and_unique_backward'):
                    loss = masked_score(comp['mu'], record, kappa=2., beta=0., B=comp['B_cpu'], neural_penalty=0.)
                    report['native_score'] = float(loss.detach())
                    budget.charge('native_backwards', 1)
                    checkpoint()
                    loss.backward()
                    report['native_bridge_backward_cost'] = {
                        'included_in_stage_seconds_and_CUDA_peaks': True,
                        'V_gradient_elements': comp['V_cpu'].numel(),
                        'CPU64_gradient_bytes': comp['V_cpu'].numel() * 8,
                        'CUDA32_gradient_bytes': comp['V_device'].numel() * 4,
                        'note': 'Autograd C++ internal transfer is charged by the synchronized backward stage; Python transfer hooks do not intercept engine internals.'}
                with stage('same_backward_branch_group_prefix_diagnostics'):
                    report['gradient_summary'] = validate_native_connectivity(comp, adapter)
                    for name in ('fusion', 'amplitude', 'gate'):
                        parameters = list(getattr(adapter, name).parameters())
                        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
                            raise ValueError('Missing/nonfinite new head gradient: ' + name)
                        norm = sum(float(p.grad.detach().abs().sum().cpu()) for p in parameters)
                        if not norm > 0:
                            raise ValueError('Zero aggregate new head gradient: ' + name)
                        report.setdefault('new_head_gradient_l1', {})[name] = norm
                    grad = adapter.profile_logits.grad
                    if grad is None or not bool(torch.isfinite(grad).all()) or not float(grad.abs().sum()) > 0:
                        raise ValueError('Missing/nonfinite/zero CPU64 profile gradient')
                    report['profile_gradient_l1'] = float(grad.abs().sum())
                with stage('legacy_CLS_forward_2'):
                    with torch.no_grad():
                        legacy_views = image.geometry.views(image.canvas).to(device='cuda:0', dtype=torch.float32)
                        legacy = backbone(legacy_views)
                        if legacy.shape != cls.shape:
                            raise ValueError('Legacy feature dimensions differ from CLS')
                        delta = float((legacy - cls).abs().max().cpu())
                        if delta > 1e-6:
                            raise ValueError('Legacy forward does not equal the same fixed-view CLS')
                        report['legacy_CLS_max_absolute_difference'] = delta
                        report['legacy_CLS_tolerance'] = 1e-6
                with stage('selected_state_export_and_NPZ_JSON_serialization'):
                    before_forward = budget.calls['full_backbone_forwards']
                    snapshot = TokenSnapshot.from_adapter(adapter, image, loader.base_reference(), {
                        'status': 'NATIVE_CONNECTIVITY_PASSED_RELOAD_PENDING',
                        'evidence_kind': 'constructed_connectivity_only', 'probe_id': 'probe01',
                        'seed': 20261017, 'lambda_R': 0., 'optimizer_updates': 0,
                        'actual_biological_payload': False, 'device': 'cuda:0',
                        'legacy_cls_tolerance': 1e-6, 'reload_tolerance': 1e-6})
                    snapshot.save(output / 'h_only_snapshot')
                    report['saved_selected_parameters'] = sum(a.size for _, a in snapshot._state)
                    report['saved_selected_tensor_bytes'] = sum(a.nbytes for _, a in snapshot._state)
                    report['saved_selected_tensor_count'] = len(snapshot._state)
                    if budget.calls['full_backbone_forwards'] != before_forward:
                        raise ValueError('Export/save performed an implicit forward')
                with stage('release_first_graph_and_backbone'):
                    del comp, cls, legacy, legacy_views, loss, adapter, backbone, snapshot, parameters, grad
                    gc.collect()
                    torch.cuda.empty_cache()
                with stage('H_only_reload_second_hash_init_base_load_and_selected_apply'):
                    before_forward = budget.calls['full_backbone_forwards']
                    reloaded = TokenSnapshot.load(output / 'h_only_snapshot', root, device='cuda:0', ledger=report['loader'])
                    report['completed_adapter_initializations'] += 1
                    if budget.calls['full_backbone_forwards'] != before_forward:
                        raise ValueError('H-only reload performed an implicit forward')
                    instrument(reloaded.backbone, 'fresh_reloaded_backbone')
                with stage('fresh_H_only_prediction_forward_3'):
                    prediction = reloaded.predict(image)
                    report['reloaded_forward_cost'] = dict(reloaded.adapter.last_cost)
                    delta = float(np.max(np.abs(prediction - baseline)))
                    if not np.isfinite(prediction).all() or delta > 1e-6:
                        raise ValueError('H-only reload prediction mismatch')
                    report['reload_max_absolute_difference'] = delta
                    report['reload_tolerance'] = 1e-6
                    report['reload_prediction_readonly'] = not prediction.flags.writeable
                    with (output / 'native_predictions.npz').open('xb') as stream:
                        np.savez(stream, original_native_mu=baseline, fresh_H_only_native_mu=prediction)
                with stage('terminal_calls_resources_and_source_check'):
                    terminal_card = load_card(root, card_path, verify_pins=True)
                    report['card_validation_terminal'] = terminal_card.pop('_validation_costs')
                    if (budget.calls['full_backbone_forwards'] != 3 or budget.calls['native_backwards'] != 1
                            or budget.calls['optimizer_constructor_attempts'] or budget.calls['optimizer_updates']
                            or report['loader'].get('base_loads') != 2
                            or report['loader'].get('model_initializations') != 2):
                        raise ValueError('Actual call ledger differs from the prospective three-forward procedure')
                    report['runtime']['timm'] = sys.modules['timm'].__version__
                    report['runtime']['timm_file'] = str(Path(sys.modules['timm'].__file__).resolve())
                    report['status'] = 'PASS'
        finally:
            loader.load_base = original_loader
            loader._event = original_loader_event
            loader._increment = original_loader_increment
            torch.optim.Optimizer.__init__ = original_optimizer_init
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['failure'] = {'stage': current_stage, 'type': type(exc).__name__,
                             'message': str(exc), 'traceback': traceback.format_exc()}
    finally:
        report['call_counts'] = dict(budget.calls)
        report['child_elapsed_seconds_including_imports'] = time.perf_counter() - CHILD_STARTED
        if torch is not None and CUDA_ready:
            report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
            report['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
            if report['cuda_peak_allocated_bytes'] > 3 * 1024**3:
                report['status'] = 'FAIL'
                report['resource_failure'] = 'CUDA peak allocated exceeded 3GiB'
        if psutil_module is not None:
            memory = psutil_module.Process(os.getpid()).memory_info()
            report['child_terminal_rss_bytes'] = memory.rss
            report['child_windows_peak_wset_bytes'] = getattr(memory, 'peak_wset', None)
            if max(memory.rss, getattr(memory, 'peak_wset', memory.rss)) > 3 * 1024**3:
                report['status'] = 'FAIL'
                report['CPU_resource_failure'] = 'Child terminal OS peak/RSS exceeded 3GiB'
        report['persisted_bytes_before_terminal_report'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        report['limitations'] = 'Connectivity/resource/H-only serialization only; no optimization, biological fitting, efficacy, efficiency or physical-support claim.'
        write_json(output / 'result.json', report)
        write_json(progress, report)
    return 0 if report['status'] == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--card', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    return run(args.root, args.card, args.output)


if __name__ == '__main__':
    raise SystemExit(main())
