"""Package/device and local-file identity checks; no backbone construction/load."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

EXPECTED_WEIGHT = 'a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78'
EXPECTED_TIMM_SOURCE = '88891e4af894a7797b2d625db1be93c85c9843110d8491fd6aba927320b06df7'
EXPECTED_LICENSE = '58d29a8cbffdf401be211864482425bcb5023eeeecf20e0218d883fdd9bd83d2'


def hash_file(path):
    started = perf_counter()
    value = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest(), perf_counter() - started


def collect_preflight(root, output_path):
    root = Path(root).resolve()
    import torch
    runtime = root / 'data/runtime/b13_pkgs'
    sys.path.insert(0, str(runtime))
    try:
        import timm
        if timm.__version__ != '1.0.30' or not Path(timm.__file__).resolve().is_relative_to(runtime):
            raise ValueError('Runtime did not use the pinned local timm package')
    finally:
        sys.path.remove(str(runtime))
    record = {'schema': 'he_st_tokens.prefreeze_preflight.v001',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'python_executable': sys.executable,
        'torch': torch.__version__, 'timm': timm.__version__,
        'timm_file': str(Path(timm.__file__).resolve()), 'cuda_runtime': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(), 'cuda_device_count': torch.cuda.device_count(),
        'model_constructions': 0, 'base_tensor_loads': 0, 'full_backbone_forwards': 0,
        'native_backwards': 0, 'optimizer_updates': 0,
        'weight_hash_refresh_is_not_tensor_loading': True,
        'earlier_inline_metadata_preflight_invocations': 1,
        'earlier_inline_model_constructions_and_loads': 0,
        'no_automatic_fallback': True}
    if not record['cuda_available'] or record['cuda_device_count'] < 1:
        record['status'] = 'CUDA_UNAVAILABLE_NO_PROBE_OR_CPU_FALLBACK'
    else:
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        record.update(selected_device='cuda:0', device_name=props.name,
                      total_device_bytes=total, free_device_bytes_at_query=free,
                      status='CUDA_RUNTIME_AVAILABLE_NO_MODEL_CONNECTIVITY_CLAIM')
    files = [('weight', root / 'data/encoders/kaiko-vitb16/0.0.1/vitb16.pth', EXPECTED_WEIGHT),
             ('license', root / 'data/encoders/kaiko-vitb16/0.0.1/LICENSE.original.txt', EXPECTED_LICENSE),
             ('timm_vision_transformer', runtime / 'timm/models/vision_transformer.py', EXPECTED_TIMM_SOURCE)]
    record['local_asset_hashes'] = []
    for kind, path, expected in files:
        actual, seconds = hash_file(path)
        if actual != expected or (kind == 'weight' and path.stat().st_size != 343240902):
            raise ValueError('Recorded local asset identity changed: ' + kind)
        record['local_asset_hashes'].append({'kind': kind, 'path': path.relative_to(root).as_posix(),
            'bytes': path.stat().st_size, 'sha256': actual, 'hash_seconds': seconds})
    record['prefreeze_hash_calls'] = len(files)
    with Path(output_path).open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
    return record
