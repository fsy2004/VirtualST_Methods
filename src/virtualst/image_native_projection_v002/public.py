"""Owned v002 envelope over the frozen v001 ancestry codec; source only."""
import hashlib
import json
import os
import uuid
import time
from pathlib import Path
from ..image_native_projection_v001.adapters import System as BaseSystem, load_system as BaseLoadSystem
from ..image_native_projection_v001 import persistence
from .fit import fit_native, ProjectionPredictor

FILES = ('stats.py','head.py','replay.py','dictionary.py','training.py','fit.py','public.py','__init__.py')
ROUTE = 'D358.v002/current-theta0/new-fixed-H-scalers/rowblocked-dictionary'
ATTRS = ('ancestry','engine','config','architecture','image_spec','limits','ledger','base_reference','features','predictor','graph_k')

def _deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline: raise TimeoutError('Projection persistence deadline')

def _hash(path, deadline=None):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            _deadline(deadline)
            h.update(block)
    return h.hexdigest()

def source_pins():
    return {name:_hash(Path(__file__).parent/name) for name in FILES}

def _safe(path):
    for part in (path, *path.parents): persistence._safe(part)
    return persistence._safe(path)

def preflight(directory, limits, *, deadline=None):
    _deadline(deadline)
    root = Path(directory).absolute(); _safe(root)
    if {p.name for p in root.iterdir()} != {'projection.json','model'}: raise ValueError('Outer inventory')
    meta_path = root/'projection.json'; stat = _safe(meta_path)
    if not meta_path.is_file() or stat.st_size > min(16 << 20, limits.max_artifact_bytes): raise ValueError('Metadata cap')
    def pairs(items):
        out = {}
        for key,value in items:
            if key in out: raise ValueError('Duplicate key')
            out[key] = value
        return out
    meta = json.loads(meta_path.read_text(encoding='utf8'), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if type(meta) is not dict or set(meta) != {'schema','route','source_pins','base_codec_pins','inventory'}: raise ValueError('Outer schema')
    if meta['schema'] != 'projection.v002' or meta['route'] != ROUTE: raise ValueError('Route identity')
    if meta['source_pins'] != source_pins() or meta['base_codec_pins'] != persistence.source_pins(): raise ValueError('Source identity')
    model = root/'model'; _safe(model)
    inventory = meta['inventory']
    if type(inventory) is not dict or not 1 <= len(inventory) <= 4096: raise ValueError('Member cap')
    if not model.is_dir() or {p.name for p in model.iterdir()} != set(inventory): raise ValueError('Inner inventory')
    total = stat.st_size
    for name,rec in inventory.items():
        if not name or name in ('.','..') or '/' in name or '\\' in name or ':' in name: raise ValueError('Member path')
        if type(rec) is not dict or set(rec) != {'bytes','sha256'} or type(rec['bytes']) is not int or rec['bytes'] < 0: raise ValueError('Member record')
        p = model/name; st = _safe(p)
        if not p.is_file() or st.st_nlink != 1: raise ValueError('Nonregular member')
        total += st.st_size
        if st.st_size != rec['bytes'] or st.st_size > limits.max_array_bytes or total > limits.max_artifact_bytes: raise ValueError('Byte cap')
        if _hash(p,deadline) != rec['sha256']: raise ValueError('Member digest')
    if stat.st_nlink != 1: raise ValueError('Linked metadata')
    bundle_path = model/'bundle.json'
    if _safe(bundle_path).st_size > min(16 << 20, limits.max_artifact_bytes): raise ValueError('Inner metadata cap')
    bundle = json.loads(bundle_path.read_text(encoding='utf8'), object_pairs_hook=pairs,
                        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    persistence._validate(bundle,limits)
    if bundle['config']['row_block'] > limits.row_block: raise ValueError('Row block exceeds engine limit')
    _deadline(deadline)
    return meta

class System(BaseSystem):
    def __init__(self, engine, config, architecture='retained_kaiko'):
        if config.row_block > engine.limits.row_block: raise ValueError('Row block exceeds engine limit')
        super().__init__(engine,config,architecture)
        self.projection_route = ROUTE

    def fit(self, cases, deadline=None, frozen_representation=False):
        self.predictor = None
        if self.config.row_block > self.limits.row_block: raise ValueError('Row block exceeds engine limit')
        cases = tuple(cases)
        for case in cases: self._check_graph(case.scene)
        self.predictor = fit_native(self.features,cases,deadline=deadline,frozen_representation=frozen_representation)
        return self.predictor

    def save(self, directory, provenance=None, *, deadline=None):
        _deadline(deadline)
        target = Path(directory).absolute(); _safe(target.parent)
        if target.exists() or target.is_symlink(): raise FileExistsError(target)
        stage = target.parent/(target.name+'.'+uuid.uuid4().hex+'.partial')
        _deadline(deadline)
        stage.mkdir()
        BaseSystem.save(self,stage/'model',provenance=provenance)
        _deadline(deadline)
        inventory = {p.name:{'bytes':p.stat().st_size,'sha256':_hash(p,deadline)} for p in (stage/'model').iterdir()}
        meta = {'schema':'projection.v002','route':ROUTE,'source_pins':source_pins(),
                'base_codec_pins':persistence.source_pins(),'inventory':inventory}
        with (stage/'projection.json').open('x',encoding='utf8') as stream:
            json.dump(meta,stream,allow_nan=False,sort_keys=True)
        _deadline(deadline)
        preflight(stage,self.limits,deadline=deadline)
        if target.exists(): raise FileExistsError(target)
        _deadline(deadline)
        os.rename(stage,target)
        return target

def load_system(directory, *, backbone_factory, expected_image_spec, limits, ledger,
                device='cpu', architecture='retained_kaiko'):
    preflight(directory,limits)
    base = BaseLoadSystem(Path(directory)/'model',backbone_factory=backbone_factory,
        expected_image_spec=expected_image_spec,limits=limits,ledger=ledger,device=device,architecture=architecture)
    if base.config.row_block > limits.row_block: raise ValueError('Row block exceeds engine limit')
    system = object.__new__(System)
    for name in ATTRS: setattr(system,name,getattr(base,name))
    p = base.predictor
    system.predictor = ProjectionPredictor(p.features,p.config,p.scaler,p.B,p.receipt)
    system.features = system.predictor.features
    system.projection_route = ROUTE
    return system


