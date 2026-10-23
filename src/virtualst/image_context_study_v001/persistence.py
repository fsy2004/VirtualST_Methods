"""Own provenance outer state around genuine v002 public persistence."""
from pathlib import Path
from hashlib import sha256
import json
import os
import uuid


def file_hash(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_pins():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


def save(system, directory, *, provenance):
    target = Path(directory)
    if target.exists():
        raise FileExistsError(target)
    stage = target.with_name(target.name+'.partial-'+uuid.uuid4().hex)
    stage.mkdir(parents=True)
    system.save(stage/'model')
    records = {'model/'+p.name: file_hash(p) for p in (stage/'model').iterdir()}
    meta = {'schema': 'virtualst.image_context_study.v001', 'source_pins': source_pins(),
            'provenance': provenance, 'files': records}
    (stage/'study.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf8')
    os.rename(stage, target)
    return target


def preflight(directory, limits=None):
    root = Path(directory)
    total_cap = getattr(limits, 'max_artifact_bytes', 2*1024**3)
    member_cap = getattr(limits, 'max_array_bytes', 512*1024**2)
    metadata_cap = min(total_cap, 16*1024**2)
    if root.is_symlink() or (root/'study.json').is_symlink():
        raise ValueError('Outer link')
    if (root/'study.json').stat().st_size > metadata_cap:
        raise ValueError('Outer metadata byte limit')
    meta = json.loads((root/'study.json').read_text(encoding='utf8'))
    if set(meta) != {'schema', 'source_pins', 'provenance', 'files'} or meta['schema'] != 'virtualst.image_context_study.v001' or meta['source_pins'] != source_pins():
        raise ValueError('Own provenance')
    if set(p.name for p in root.iterdir()) != {'model', 'study.json'} or (root/'model').is_symlink():
        raise ValueError('Outer inventory')
    if type(meta['files']) is not dict or len(meta['files']) > 10000:
        raise ValueError('Outer member count limit')
    actual = set()
    for p in (root/'model').iterdir():
        actual.add('model/'+p.name)
        if len(actual) > 10000:
            raise ValueError('Outer member count limit')
    if set(meta['files']) != actual:
        raise ValueError('Inner inventory')
    total = (root/'study.json').stat().st_size
    for name, digest in meta['files'].items():
        p = root/name
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('Inner path')
        size = p.stat().st_size
        total += size
        if size > member_cap or total > total_cap:
            raise ValueError('Outer member byte limit')
    for name, digest in meta['files'].items():
        if file_hash(root/name) != digest:
            raise ValueError('Inner pin')
    return meta


def load(directory, **kwargs):
    preflight(directory, limits=kwargs.get('limits'))
    from ..image_context_measure_v002.persistence import load as public_load
    return public_load(Path(directory)/'model', **kwargs)
