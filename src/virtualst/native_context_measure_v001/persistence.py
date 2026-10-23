"""Prediction-only JSON/NPY persistence; no pickle or training targets."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import numpy as np
import torch
from .contracts import MeasureSpec
from .model import MolecularMeasure


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(model,path):
    path=Path(path)
    if path.exists(): raise FileExistsError('Predictor destination must be new')
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.measure-',dir=path.parent))
    try:
        records=[]
        for index,(name,value) in enumerate(model.state_dict().items()):
            array=value.detach().cpu().numpy()
            if array.dtype!=np.float64 or not np.isfinite(array).all(): raise ValueError('Invalid predictor state')
            filename=f'{index:04d}.npy';np.save(temporary/filename,array,allow_pickle=False)
            records.append({'key':name,'file':filename,'shape':list(array.shape),'sha256':digest(temporary/filename)})
        sources={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
        manifest={'schema':'native_context_measure_v001','spec':asdict(model.spec),'state':records,'source_sha256':sources,'backend':'dense CPU float64 H-feature reference; patch/WSI integration pending'}
        (temporary/'predictor.json').write_text(json.dumps(manifest,sort_keys=True,allow_nan=False),encoding='utf-8')
        os.rename(temporary,path)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return path


def load(path,max_bytes=256*1024*1024):
    path=Path(path)
    files=list(path.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in files) or sum(p.stat().st_size for p in files)>max_bytes:
        raise ValueError('Unsafe or oversized predictor directory')
    manifest=json.loads((path/'predictor.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!='native_context_measure_v001': raise ValueError('Unknown predictor schema')
    raw=dict(manifest['spec']);raw['genes']=tuple(raw['genes']);spec=MeasureSpec(**raw)
    # Admission is for the complete initialized state, including inactive controls.
    # It is not a process-RSS bound: loaded copies and framework workspace add memory.
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError('Positive integer byte admission required')
    e,w,k,r,g=spec.feature_dim,spec.width,spec.programs,spec.rank,len(spec.genes)
    scalars=(w*e+w)+(k*3*w+k)+(r*3*w+r)+(k*g)+(k*r)+(r*g)+(w*3*w+w)+(g*w+g)
    if 8*scalars > max_bytes:
        raise ValueError('Declared model state exceeds byte admission')
    source_names=('__init__.py','contracts.py','model.py','objective.py','learning.py','persistence.py')
    current_sources={name:digest(Path(__file__).parent/name) for name in source_names}
    if manifest.get('source_sha256') != current_sources:
        raise ValueError('Predictor source provenance mismatch')
    model=MolecularMeasure(spec);expected=model.state_dict();state={}
    records=manifest['state']
    if len(records)!=len(expected): raise ValueError('State count mismatch')
    filenames=[]
    for record in records:
        name=record['key'];filename=record['file'];filenames.append(filename)
        if filename!=f'{len(filenames)-1:04d}.npy' or name not in expected or name in state: raise ValueError('Invalid state mapping')
        file=path/filename
        if digest(file)!=record['sha256']: raise ValueError('State hash mismatch')
        array=np.load(file,allow_pickle=False,mmap_mode='r')
        if array.dtype!=np.float64 or tuple(array.shape)!=tuple(expected[name].shape) or list(array.shape)!=record['shape'] or not np.isfinite(array).all(): raise ValueError('Invalid stored tensor')
        state[name]=torch.from_numpy(np.array(array,copy=True))
    if set(p.name for p in files)!=set(filenames+['predictor.json']): raise ValueError('Unexpected predictor files')
    if not isinstance(manifest.get('source_sha256'),dict) or not manifest['source_sha256']: raise ValueError('Missing source provenance')
    model.load_state_dict(state,strict=True);model.eval()
    return model

