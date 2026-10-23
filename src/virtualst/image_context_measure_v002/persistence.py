"""Closed NPY tensor inventory, complete publication and pre-factory inspection."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import json
import os
import uuid
import numpy as np
import torch
from .contracts import MeasureSpec

from .layout import source_pins,kaiko_layout,validate_layout

SCHEMA='virtualst.image_context_measure.bundle.v002'

def save(system,directory):
    if any(m.training for m in system.model.modules()): raise ValueError('Deterministic eval policy required')
    target=Path(directory)
    if target.exists(): raise FileExistsError(target)
    staging=target.with_name(target.name+'.partial-'+uuid.uuid4().hex); staging.mkdir(parents=True)
    groups={'ancestry':system.ancestry,'model':system.model.state_dict()}; inventory={}
    for group,state in groups.items():
        inventory[group]={}
        for idx,(name,value) in enumerate(sorted(state.items())):
            filename=group+'_'+str(idx)+'.npy'; path=staging/filename
            a=value.detach().cpu().numpy(); np.save(path,a,allow_pickle=False)
            inventory[group][name]={'file':filename,'shape':list(a.shape),'dtype':str(a.dtype),'bytes':path.stat().st_size,'sha256':sha256(path.read_bytes()).hexdigest()}
    meta={'schema':SCHEMA,'source_pins':source_pins(),'module_policy':'all_eval_selected_parameters_trainable','spec':asdict(system.model.spec),'image_spec':system.image_spec,'architecture':system.architecture,'inventory':inventory,'flags':{k:bool(p.requires_grad) for k,p in system.model.named_parameters()}}
    (staging/'bundle.json').write_text(json.dumps(meta,sort_keys=True),encoding='utf8')
    os.rename(staging,target); return target

def preflight(directory,limits):
    root=Path(directory)
    if root.is_symlink(): raise ValueError('Bundle link')
    root=root.resolve(strict=True); path=root/'bundle.json'
    if path.is_symlink() or path.stat().st_size>limits.max_artifact_bytes: raise ValueError('Metadata size')
    meta=json.loads(path.read_text(encoding='utf8'))
    if set(meta)!={'schema','source_pins','module_policy','spec','image_spec','architecture','inventory','flags'} or meta['schema']!=SCHEMA or set(meta['inventory'])!={'ancestry','model'}: raise ValueError('Bundle schema')
    names={'bundle.json'}; total=0
    for group,state in meta['inventory'].items():
        if not state: raise ValueError('Empty state')
        for name,record in state.items():
            if set(record)!={'file','shape','dtype','bytes','sha256'}: raise ValueError('Tensor schema')
            filename=record['file']
            if Path(filename).name!=filename or filename in names: raise ValueError('Tensor path')
            names.add(filename); member=root/filename
            if member.is_symlink() or not member.resolve().is_relative_to(root) or member.stat().st_size!=record['bytes'] or record['bytes']>limits.max_array_bytes: raise ValueError('Tensor file')
            total+=record['bytes']
            if total>limits.max_artifact_bytes: raise ValueError('Bundle budget')
            if sha256(member.read_bytes()).hexdigest()!=record['sha256']: raise ValueError('Tensor hash')
            with member.open('rb') as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0): reader=np.lib.format.read_array_header_1_0
                elif version==(2,0): reader=np.lib.format.read_array_header_2_0
                else: raise ValueError('Only NPY versions 1.0 and 2.0 supported')
                shape,fortran,dtype=reader(stream)
                if list(shape)!=record['shape'] or str(dtype)!=record['dtype'] or dtype.hasobject or dtype.kind not in 'fiub' or fortran or stream.tell()+int(np.prod(shape))*dtype.itemsize!=record['bytes']: raise ValueError('Tensor header')
    if set(x.name for x in root.iterdir())!=names: raise ValueError('Extra bundle member')
    spec=dict(meta['spec']); spec['genes']=tuple(spec['genes']); MeasureSpec(**spec)
    return root,meta

def load(directory,*,root,device,limits,ledger,constructed_factory=None,trusted_layout=None):
    from ..native_response_optimized_v001.imaging import ImageEngine
    from .adapters import System,architecture_factory
    folder,meta=preflight(directory,limits)
    if meta['source_pins']!=source_pins(): raise ValueError('Source provenance changed')
    spec=dict(meta['spec']); spec['genes']=tuple(spec['genes']); parsed=MeasureSpec(**spec)
    if meta['architecture']=='retained_kaiko': ancestry=kaiko_layout()
    elif meta['architecture']=='constructed_fake' and type(trusted_layout) is dict: ancestry=trusted_layout
    else: raise ValueError('Independent trusted architecture layout required')
    validate_layout(meta,parsed,ancestry,limits)
    if meta['architecture']=='retained_kaiko': factory=architecture_factory(root,meta['image_spec']['base_reference'])
    elif meta['architecture']=='constructed_fake' and callable(constructed_factory): factory=constructed_factory
    else: raise ValueError('Architecture unavailable')
    states={group:{name:torch.from_numpy(np.load(folder/rec['file'],allow_pickle=False).copy()) for name,rec in state.items()} for group,state in meta['inventory'].items()}
    def restored():
        backbone=factory(); backbone.load_state_dict(states['ancestry'],strict=True); return backbone
    engine=ImageEngine(restored,device=device,base_reference=meta['image_spec']['base_reference'],limits=limits,ledger=ledger)
    if engine.image_spec!=meta['image_spec']: raise ValueError('Image specification changed')
    spec=dict(meta['spec']);spec['genes']=tuple(spec['genes']); system=System(engine,MeasureSpec(**spec),meta['architecture'])
    system.model.load_state_dict(states['model'],strict=True)
    if set(meta['flags'])!=set(dict(system.model.named_parameters())) or any(type(v)!=bool for v in meta['flags'].values()): raise ValueError('Flags')
    for name,p in system.model.named_parameters(): p.requires_grad_(meta['flags'][name])
    system.model.eval(); return system




