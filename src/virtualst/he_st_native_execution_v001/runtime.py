"""Deterministic cold-runtime policy and charged operations, after real admission."""
import gc
import os
from pathlib import Path
import platform
import socket
import sys
import time
from .contracts import ExecutionError, json_write


def deterministic_environment():
    value = ':4096:8'
    if 'torch' in sys.modules and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != value:
        raise ExecutionError('LATE_DETERMINISM', 'Set CUBLAS policy before cold Torch import')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = value
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
    return {'CUBLAS_WORKSPACE_CONFIG': value, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'PYTHONDONTWRITEBYTECODE': '1'}


def require_real(permit, stage):
    from .card import ExecutionPermit
    if not isinstance(permit, ExecutionPermit) or permit.mode != 'actual':
        raise ExecutionError('REAL_BACKEND_REFUSED', 'A validated actual owner release is required')
    permit.require(stage)


def verify_host_profile(expected, observed):
    """Pure metadata seam: nominal marketing capacities are not exact byte pins."""
    for key in ('hostname', 'os', 'python_executable'):
        if str(expected[key]) != str(observed[key]):
            raise ExecutionError('HOST_IDENTITY_MISMATCH', key)
    for key in ('measured_RAM_bytes', 'measured_GPU_bytes', 'GPU_name'):
        if key in expected and expected[key] is not None and expected[key] != observed[key]:
            raise ExecutionError('HOST_IDENTITY_MISMATCH', key)
    minimum_RAM = expected.get('minimum_RAM_bytes', 0)
    minimum_GPU = expected.get('minimum_GPU_bytes', 0)
    if any(type(value) is not int or value < 0 for value in (minimum_RAM, minimum_GPU)):
        raise ExecutionError('HOST_PROFILE_INVALID', 'Minimum capacities require nonnegative byte integers')
    if observed['measured_RAM_bytes'] < minimum_RAM or observed['measured_GPU_bytes'] < minimum_GPU:
        raise ExecutionError('HOST_CAPACITY_UNAVAILABLE')
    return {'nominal_RAM_bytes': expected.get('RAM_nominal_bytes'),
            'nominal_GPU_bytes': expected.get('GPU_nominal_bytes'), 'measured': dict(observed),
            'minimum_RAM_bytes': minimum_RAM, 'minimum_GPU_bytes': minimum_GPU,
            'required_GPU_name': expected.get('GPU_name'),
            'capacity_policy': 'Exact optional measured identities; separate minimum capacities, no marketing-byte equality'}


class TorchCostHooks:
    """Observe explicit transfers/scalar conversions; autograd internals are timed by stages."""
    def __init__(self, torch, ledger):
        self.torch, self.ledger, self.stage = torch, ledger, 'setup'
        self.originals = {}

    def add(self, name, value=1):
        row = self.ledger.setdefault(self.stage, {})
        row[name] = row.get(name, 0) + value

    def __enter__(self):
        for name in ('to', 'cpu', '__bool__', '__float__'):
            original = getattr(self.torch.Tensor, name)
            self.originals[name] = original

            def call(tensor, *args, _name=name, _original=original, **kwargs):
                start = time.monotonic()
                result = _original(tensor, *args, **kwargs)
                self.add(_name + '_calls'); self.add(_name + '_host_seconds', time.monotonic()-start)
                if _name in ('__bool__', '__float__') and tensor.device.type == 'cuda':
                    self.add('CUDA_scalar_host_conversions')
                if _name in ('to', 'cpu') and isinstance(result, self.torch.Tensor) and tensor.device != result.device:
                    prefix = tensor.device.type + '_to_' + result.device.type
                    self.add(prefix + '_calls'); self.add(prefix + '_source_bytes', tensor.numel()*tensor.element_size())
                    self.add(prefix + '_destination_bytes', result.numel()*result.element_size())
                return result
            setattr(self.torch.Tensor, name, call)
        self.synchronize = self.torch.cuda.synchronize

        def sync(*args, **kwargs):
            start = time.monotonic()
            result = self.synchronize(*args, **kwargs)
            self.add('CUDA_explicit_synchronizations'); self.add('CUDA_sync_host_seconds', time.monotonic()-start)
            return result
        self.torch.cuda.synchronize = sync
        return self

    def __exit__(self, *args):
        for name, original in self.originals.items():
            setattr(self.torch.Tensor, name, original)
        self.torch.cuda.synchronize = self.synchronize


class ActualRuntime:
    def __init__(self, permit, output, ledger, *, started=None):
        require_real(permit, 'cuda_interface')
        self.permit, self.output, self.ledger = permit, Path(output), ledger
        self.started, self.base_attempts = time.monotonic() if started is None else started, 0
        self.loader_cost, self.tensor_cost = {}, {}
        self.peak_allocated = self.peak_reserved = 0
        self.process_RSS_peak_bytes = self.process_OS_peak_bytes = 0
        self.policy = deterministic_environment()
        cold = time.monotonic()
        torch_preimported = 'torch' in sys.modules
        import torch
        import psutil
        from virtualst.he_st_tokens_v001 import loader
        expected = permit.card.get('runtime_expected', {})
        if platform.python_version() != expected.get('python', '3.12.5') or str(torch.__version__) != expected.get('torch', '2.6.0+cu124'):
            raise ExecutionError('RUNTIME_MISMATCH', 'Pinned interpreter/Torch required')
        host = permit.card['host']
        if Path(sys.executable).resolve() != Path(host['python_executable']).resolve():
            raise ExecutionError('RUNTIME_MISMATCH', 'Explicit executable differs from card')
        if not torch.cuda.is_available():
            raise ExecutionError('CUDA_UNAVAILABLE_NO_FALLBACK')
        observed = {'hostname': socket.gethostname(), 'os': platform.platform(),
            'python_executable': str(Path(sys.executable).resolve()),
            'measured_RAM_bytes': psutil.virtual_memory().total,
            'measured_GPU_bytes': torch.cuda.get_device_properties(0).total_memory,
            'GPU_name': torch.cuda.get_device_name(0)}
        expected_host = dict(host)
        expected_host['python_executable'] = str(Path(host['python_executable']).resolve())
        resource = permit.card['proposal']['finite_budget_proposal']
        expected_host.setdefault('minimum_RAM_bytes', int(resource['minimum_host_RAM_nominal_GB']*10**9))
        expected_host.setdefault('minimum_GPU_bytes', int(resource['minimum_GPU_nominal_GB']*10**9))
        if host['device'] != 'cuda:0':
            raise ExecutionError('HOST_IDENTITY_MISMATCH', 'Frozen CUDA0 device required')
        self.host_profile = verify_host_profile(expected_host, observed)
        self.torch, self.psutil, self.loader = torch, psutil, loader
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(permit.card['proposal']['model_proposal']['seed'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        self.hooks = TorchCostHooks(torch, self.tensor_cost).__enter__()
        self.closed = False
        self.ledger.event('RUNTIME_INITIALIZED', runtime_import_and_CUDA_init_seconds=time.monotonic()-cold,
            Torch_already_imported_by_guarded_child=torch_preimported,
            complete_cold_import_cost='Included in outer child/watchdog wall ledger',
            python=platform.python_version(), torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
            deterministic=self.policy, no_automatic_fallback=True)
        self._original_event, self._original_increment = loader._event, loader._increment

        def event(*args, **kwargs):
            value = self._original_event(*args, **kwargs)
            self.flush(); return value

        def increment(*args, **kwargs):
            value = self._original_increment(*args, **kwargs)
            self.flush(); return value
        loader._event, loader._increment = event, increment
        self.flush()

    def stage(self, name):
        self.hooks.stage = name
        self.ledger.event('RUNTIME_STAGE', name=name)
        self.check()

    def check(self):
        self.peak_allocated = max(self.peak_allocated, self.torch.cuda.max_memory_allocated(0))
        self.peak_reserved = max(self.peak_reserved, self.torch.cuda.max_memory_reserved(0))
        limits = self.permit.card['limits']
        if self.peak_allocated > limits['CUDA_peak_allocated_bytes']:
            raise ExecutionError('CUDA_ALLOCATED_CAP')
        mem = self.psutil.Process().memory_info()
        self.process_RSS_peak_bytes = max(self.process_RSS_peak_bytes, mem.rss)
        self.process_OS_peak_bytes = max(self.process_OS_peak_bytes, getattr(mem, 'peak_wset', mem.rss))
        if max(mem.rss, getattr(mem, 'peak_wset', mem.rss)) > limits['process_RSS_bytes']:
            raise ExecutionError('PROCESS_RSS_CAP')
        self.flush()

    def load_base(self):
        if self.base_attempts >= self.permit.card['limits']['max_base_loads']:
            raise ExecutionError('BASE_LOAD_CAP')
        self.base_attempts += 1
        self.ledger.add('actual_base_load_attempts')
        self.flush()
        model = self.loader.load_base(self.permit.root, device='cuda:0', ledger=self.loader_cost,
            seed=self.permit.card['proposal']['model_proposal']['seed'])
        self.check()
        return model

    def report(self):
        return {'base_load_attempts': self.base_attempts, 'loader': self.loader_cost,
            'host_profile': self.host_profile,
            'tensor_operations_by_stage': self.tensor_cost, 'CUDA_peak_allocated_bytes': self.peak_allocated,
            'CUDA_peak_reserved_bytes': self.peak_reserved,
            'process_RSS_peak_bytes': self.process_RSS_peak_bytes,
            'process_OS_peak_bytes': self.process_OS_peak_bytes,
            'elapsed_seconds': time.monotonic()-self.started,
            'internal_autograd_transfers': 'Charged inside synchronized backward stages; Python hooks do not intercept C++ engine internals',
            'CUDA_cap': 'Cooperative child checks; parent wall/RSS/output watchdog is separate'}

    def flush(self):
        json_write(self.output/'runtime_cost_latest.json', self.report(), exclusive=False)

    def release(self):
        gc.collect(); self.torch.cuda.synchronize(0); self.torch.cuda.empty_cache()
        self.check()

    def close(self):
        if self.closed:
            return
        try:
            self.check()
        finally:
            self.loader._event, self.loader._increment = self._original_event, self._original_increment
            self.hooks.__exit__(None, None, None)
            self.closed = True
