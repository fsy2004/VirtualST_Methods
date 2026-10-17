"""Fixed synthetic token-probe pixels and native count evidence, without weights."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def create_inputs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    y, x = np.indices((448, 448), dtype=np.float64)
    canvas = np.stack([
        127.5 + 65 * np.sin(2 * np.pi * x / 448) + 20 * np.cos(2 * np.pi * y / 448),
        127.5 + 60 * np.cos(2 * np.pi * y / 448) + 25 * np.sin(2 * np.pi * (x + y) / 448),
        127.5 + 55 * np.sin(2 * np.pi * (x - y) / 448) + 30 * np.cos(2 * np.pi * x / 448)], axis=-1)
    canvas = np.rint(canvas).astype(np.uint8)
    targets = np.array([[3., 0., 1.], [1., np.nan, 2.], [0., 2., 1.], [2., 1., 0.]])
    arrays = {'canvas': canvas, 'targets': targets, 'observed': np.isfinite(targets),
              'weights': np.array([.1, .2, .3, .4]),
              'B_init': np.array([[.70, .20, .10], [.10, .25, .65]])}
    path = directory / 'synthetic_inputs.npz'
    with path.open('xb') as stream:
        np.savez(stream, **arrays)
    metadata = {'schema': 'he_st_tokens.synthetic_probe_inputs.v001', 'seed': 20261017,
        'input_id': 'fixed_synthetic448_rgb_no_biological_image', 'truth_input_id': 'handwritten_probe_integer_targets',
        'gene_ids': ['g1', 'g2', 'g3'], 'source_group': 'synthetic_token_probe',
        'section_id': 'synthetic448_section', 'evidence_kind': 'constructed_integer',
        'generated_random_draws': 0, 'actual_biological_payload': False,
        'canvas_rule': 'Fixed bounded smooth trigonometric RGB, rounded to uint8; no clipping or learned transform',
        'native_mapping': 'central224 local14x14 atoms; four disjoint7x7 image bags with A1/49; context supplies features once',
        'kappa': 2., 'beta': 0., 'lambda_R': 0.,
        'archive_sha256': sha256(path.read_bytes()).hexdigest(),
        'arrays': {k: {'shape': list(v.shape), 'dtype': v.dtype.str,
                       'sha256': sha256(np.ascontiguousarray(v).tobytes()).hexdigest()}
                   for k, v in arrays.items()}}
    (directory / 'synthetic_inputs.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return metadata


def load_inputs(directory):
    directory = Path(directory)
    path = directory / 'synthetic_inputs.npz'
    if path.stat().st_size > 2 * 1024 ** 2:
        raise ValueError('Synthetic input archive allocation cap exceeded')
    meta = json.loads((directory / 'synthetic_inputs.json').read_text(encoding='utf-8'))
    if sha256(path.read_bytes()).hexdigest() != meta['archive_sha256']:
        raise ValueError('Synthetic token input archive hash changed')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(meta['arrays']):
            raise ValueError('Synthetic input schema changed')
        arrays = {key: archive[key].copy() for key in archive.files}
    for key, value in arrays.items():
        spec = meta['arrays'][key]
        if (list(value.shape) != spec['shape'] or value.dtype.str != spec['dtype']
                or sha256(np.ascontiguousarray(value).tobytes()).hexdigest() != spec['sha256']):
            raise ValueError('Synthetic input array identity mismatch')
    return arrays, meta


def make_objects(directory):
    from .geometry import TokenGeometry
    from .contract import TokenHOnlyInputs, NativeScoreRecord
    arrays, meta = load_inputs(directory)
    geometry = TokenGeometry.standard448()
    image = TokenHOnlyInputs(canvas=arrays['canvas'], geometry=geometry,
        gene_ids=tuple(meta['gene_ids']), input_id=meta['input_id'],
        source_group=meta['source_group'], section_id=meta['section_id'])
    record = NativeScoreRecord(image=image, targets=arrays['targets'], observed=arrays['observed'],
        weights=arrays['weights'], evidence_kind=meta['evidence_kind'], truth_input_id=meta['truth_input_id'])
    return image, record, arrays, meta
