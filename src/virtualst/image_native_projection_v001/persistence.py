"""Closed, bounded NPY predictor bundles; caller supplies trusted module factory."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from math import prod
import json
import os
import uuid
import numpy as np
import torch
from .contracts import ProjectionConfig
from .features import ProjectionFeatures


def source_pins():
    here = Path(__file__).parent; root = here.parent
    files = list(here.glob('*.py'))
    for package in ('image_context_measure_v002','native_context_measure_v001','native_response_optimized_v001','he_st_tokens_v001','native_response_v002'):
        files.extend((root/package).glob('*.py'))
    files.append(root/'__init__.py')
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def _plain(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _safe(path):
    stat = path.lstat()
    if path.is_symlink() or getattr(stat, 'st_file_attributes', 0) & 1024:
        raise ValueError('Links and reparse points forbidden')
    return stat


def save(predictor, directory, *, provenance=None, ancestry=None, image_spec=None, architecture='retained_kaiko', limits=None):
    features = predictor.features
    if any(m.training for m in features.modules()):
        raise ValueError('All-eval features required')
    predictor.config.validate()
    if set(features.state_dict()) - {'C','d'} != set(dict(features.named_parameters())): raise ValueError('Parameter-only branches required')
    d = 4 * predictor.config.embedding_dim
    k = 1 + predictor.config.frozen_width + predictor.config.learned_width
    for tensor, shape in ((predictor.scaler[0], (d,)), (predictor.scaler[1], (d,)), (predictor.B, (k,len(predictor.config.genes)))):
        if tensor.shape != shape or tensor.dtype != torch.float64 or not bool(torch.isfinite(tensor).all()): raise ValueError('Final tensor contract')
    if bool((predictor.B < 0).any()) or bool((predictor.scaler[1] < predictor.config.scale_floor).any()): raise ValueError('Invalid head/scaler')
    target = Path(directory)
    if target.exists():
        raise FileExistsError(target)
    stage = target.with_name(target.name + '.partial-' + uuid.uuid4().hex)
    stage.mkdir(parents=True, exist_ok=False)
    groups = {'features': features.state_dict(), 'final': {'mean': predictor.scaler[0], 'std': predictor.scaler[1], 'B': predictor.B}, 'ancestry': ancestry or {}}
    inventory = {}
    for group, state in groups.items():
        inventory[group] = {}
        for i, (name, tensor) in enumerate(sorted(state.items())):
            array = tensor.detach().cpu().numpy()
            if array.dtype.kind not in 'fiub' or not np.isfinite(array).all():
                raise ValueError('Unsupported or nonfinite tensor')
            filename = group + '_' + str(i) + '.npy'
            path = stage / filename
            np.save(path, array, allow_pickle=False)
            inventory[group][name] = dict(file=filename, shape=list(array.shape), dtype=str(array.dtype), bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
    meta = dict(schema='projection.v001', source_pins=source_pins(), config=asdict(predictor.config), inventory=inventory, flags={n:p.requires_grad for n,p in features.named_parameters()}, architecture=architecture, image_spec=image_spec if image_spec is not None else features.image_spec, receipt=predictor.receipt, provenance=provenance, graph_recipe='scene.graph.indices_weights_full_scene', missing_policy='NaN_false_excluded_zero_observed', module_policy='all_eval')
    _validate(meta, limits)
    if bool((predictor.B < 0).any()) or bool((predictor.scaler[1] < predictor.config.scale_floor).any()): raise ValueError('Invalid head/scaler')
    if sum(p.stat().st_size for p in stage.iterdir()) > getattr(limits,'max_artifact_bytes',2<<30): raise ValueError('Bundle cap')
    (stage / 'bundle.json').write_text(json.dumps(_plain(meta), sort_keys=True, allow_nan=False), encoding='utf8')
    if (stage/'bundle.json').stat().st_size > 16 << 20 or sum(p.stat().st_size for p in stage.iterdir()) > getattr(limits,'max_artifact_bytes',2<<30): raise ValueError('Final bundle cap')
    os.rename(stage, target)
    return target


def load(directory, *, block_norm_factory, ledger=None, limits=None):
    from .training import ProjectionPredictor
    root = Path(directory)
    _safe(root)
    meta_path = root / 'bundle.json'
    cap = lambda key, default: getattr(limits, key, default)
    if _safe(meta_path).st_size > min(16 << 20, cap('max_artifact_bytes', 2 << 30)):
        raise ValueError('Metadata cap')
    meta = json.loads(meta_path.read_text(encoding='utf8'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    _validate(meta, limits)
    trusted = getattr(block_norm_factory, 'expected_feature_layout', None)
    actual = {n:{'shape':r['shape'],'dtype':r['dtype']} for n,r in meta['inventory']['features'].items()}
    if trusted is None or actual != trusted: raise ValueError('Trusted feature layout required')
    if meta['schema'] != 'projection.v001' or meta['source_pins'] != source_pins() or meta['module_policy'] != 'all_eval':
        raise ValueError('Schema/source/policy mismatch')
    if getattr(block_norm_factory, 'architecture', None) != meta['architecture']:
        raise ValueError('Factory architecture identity required')
    if set(meta['inventory']) != {'features','final','ancestry'}: raise ValueError('Inventory groups')
    if set(meta['flags']) != set(meta['inventory']['features']) - {'C','d'}: raise ValueError('Complete parameter-only flags required')
    cfg = dict(meta['config']); cfg['genes'] = tuple(cfg['genes'])
    config = ProjectionConfig(**cfg).validate()
    inventory = meta['inventory']
    if set(inventory) != {'features', 'final', 'ancestry'} or set(inventory['final']) != {'mean', 'std', 'B'}:
        raise ValueError('Inventory groups')
    names = {'bundle.json'}; total = meta_path.stat().st_size
    for state in inventory.values():
        for rec in state.values():
            filename = rec['file']
            if Path(filename).name != filename or '/' in filename or '\\' in filename or ':' in filename or filename in names:
                raise ValueError('Flat unique filenames required')
            names.add(filename)
            if len(names) > cap('max_members', 10000):
                raise ValueError('Member cap')
            path = root / filename
            size = _safe(path).st_size
            total += size
            if size != rec['bytes'] or size > cap('max_array_bytes', 512 << 20) or total > cap('max_artifact_bytes', 2 << 30):
                raise ValueError('Artifact cap')
            with path.open('rb') as stream:
                version = np.lib.format.read_magic(stream)
                if version not in ((1,0), (2,0)): raise ValueError('NPY version')
                reader = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                shape, order, dtype = reader(stream, max_header_size=16384)
                if dtype.hasobject or dtype.kind not in 'fiub' or order or list(shape) != rec['shape'] or str(dtype) != rec['dtype'] or stream.tell() + prod(shape)*dtype.itemsize != size:
                    raise ValueError('NPY header')
            if sha256(path.read_bytes()).hexdigest() != rec['sha256']: raise ValueError('Digest')
    if {p.name for p in root.iterdir()} != names: raise ValueError('Orphan member')
    d = 4 * config.embedding_dim; k = 1 + config.frozen_width + config.learned_width
    for name, shape in {'mean':[d], 'std':[d], 'B':[k,len(config.genes)]}.items():
        if inventory['final'][name]['shape'] != shape: raise ValueError('Final axes')
    states = {g:{n:torch.from_numpy(np.load(root/r['file'], allow_pickle=False).copy()) for n,r in state.items()} for g,state in inventory.items()}
    if any(not bool(torch.isfinite(t).all()) for state in states.values() for t in state.values()): raise ValueError('Nonfinite tensor')
    final = states['final']
    if bool((final['B'] < 0).any()) or bool((final['std'] < config.scale_floor).any()): raise ValueError('Invalid head/scaler')
    block, norm = block_norm_factory()
    features = ProjectionFeatures(block, norm, config, ledger=ledger, image_spec=meta['image_spec'])
    expected = features.state_dict()
    if set(expected) != set(states['features']) or any(expected[n].shape != t.shape for n,t in states['features'].items()): raise ValueError('Feature layout')
    features.load_state_dict(states['features'], strict=True, assign=True)
    parameters = dict(features.named_parameters())
    if set(parameters) != set(meta['flags']) or any(type(v) is not bool for v in meta['flags'].values()): raise ValueError('Parameter flags')
    for n,p in parameters.items(): p.requires_grad_(meta['flags'][n])
    features.eval()
    result = ProjectionPredictor(features, config, (final['mean'], final['std']), final['B'], meta['receipt'])
    result._architecture = meta['architecture']; result._ancestry = states['ancestry']; result._image_spec = meta['image_spec']; result._provenance = meta['provenance']
    return result


# Metadata-only allocation and ownership checks, performed before any factory call.
def _validate(meta, limits=None):
    required = {'schema','source_pins','config','inventory','flags','architecture','image_spec','receipt','provenance','graph_recipe','missing_policy','module_policy'}
    if set(meta) != required or meta['missing_policy'] != 'NaN_false_excluded_zero_observed' or meta['graph_recipe'] != 'scene.graph.indices_weights_full_scene':
        raise ValueError('Closed metadata policy')
    if set(meta['inventory']) != {'features','final','ancestry'}: raise ValueError('Inventory groups')
    if set(meta['flags']) != set(meta['inventory']['features']) - {'C','d'}: raise ValueError('Complete parameter-only flags required')
    cfg = dict(meta['config']); cfg['genes'] = tuple(cfg['genes'])
    cfg = ProjectionConfig(**cfg).validate()
    d = 4 * cfg.embedding_dim; v = 1 + 6*d
    wanted = {'C':[cfg.frozen_width,v], 'd':[cfg.frozen_width], 'E':[cfg.learned_width,v], 'b':[cfg.learned_width]}
    total = 0
    for group,state in meta['inventory'].items():
        for name,rec in state.items():
            if set(rec) != {'file','shape','dtype','bytes','sha256'}: raise ValueError('Closed record')
            shape = rec['shape']
            if not isinstance(shape,list) or any(type(x) is not int or x < 0 for x in shape): raise ValueError('Shape')
            dtype = np.dtype(rec['dtype'])
            size = prod(shape)*dtype.itemsize
            if dtype.hasobject or dtype.kind not in 'fiub' or size > getattr(limits,'max_array_bytes',512<<20): raise ValueError('Allocation cap')
            total += size
    if total > getattr(limits,'max_artifact_bytes',2<<30): raise ValueError('Total allocation cap')
    for name,shape in wanted.items():
        rec = meta['inventory']['features'].get(name,{})
        if rec.get('shape') != shape or rec.get('dtype') != 'float64': raise ValueError('Projection layout')
    for name,shape in {'mean':[d],'std':[d],'B':[1+cfg.frozen_width+cfg.learned_width,len(cfg.genes)]}.items():
        rec = meta['inventory']['final'].get(name,{})
        if rec.get('shape') != shape or rec.get('dtype') != 'float64': raise ValueError('Head layout')
    for name,flag in meta['flags'].items():
        if name in ('E','b') or name.startswith(('tail_block.','tail_norm.')): expected = True
        elif name.startswith(('frozen_block.','frozen_norm.')): expected = False
        else: raise ValueError('Unknown parameter')
        if type(flag) is not bool or flag != expected: raise ValueError('Canonical parameter policy')
    if not {'E','b'}.issubset(meta['flags']): raise ValueError('Missing parameters')


