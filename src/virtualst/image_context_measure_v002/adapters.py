"""Genuine retained encoder and self-contained ancestry adapters."""
from pathlib import Path
from hashlib import sha256
import torch
from ..native_response_optimized_v001.imaging import ImageEngine
from ..native_response_optimized_v001.adapters import retained_kaiko_factory
from ..he_st_tokens_v001 import loader
from .model import ImageNativeMeasure
from .contracts import Scene
from .geometry import build_graph

class System:
    def __init__(self,engine,spec,architecture='retained_kaiko'):
        engine._check_foundation(full=True)
        self.ancestry={k:v.detach().cpu().clone() for k,v in engine._backbone.state_dict().items()}
        self.image_spec=engine.image_spec; self.base_reference=self.image_spec['base_reference']
        self.limits=engine.limits; self.ledger=engine.ledger; self.engine=engine; self.architecture=architecture
        if spec.feature_dim!=2*engine.embedding_dim: raise ValueError('Feature dimension')
        self.model=ImageNativeMeasure(spec,engine.new_tail(trainable=True)); self.model.eval()
        self.ledger.add('owned_ancestry_bytes',sum(v.numel()*v.element_size() for v in self.ancestry.values()))
    def prepare(self,session_H,case_ids,directory,deadline,k=8):
        geometries={}
        with session_H.lease(case_ids):
            for cid in case_ids:
                case=session_H.require_lease(cid)
                geometries[cid]=(case.centers_xy,case.component_ids,case.support_ids)
        bank=self.engine.prepare(session_H,case_ids,directory,deadline)
        return [Scene(bank,cid,build_graph(*geometries[cid],k=k),tuple(geometries[cid][2])) for cid in case_ids]
    def predict(self,scene,**kwargs): return self.model.predict(scene,self.limits.row_block,**kwargs)
    def save(self,directory):
        from .persistence import save
        return save(self,directory)

def retained_system(root,spec,*,device,limits,ledger,seed=20261017):
    engine=ImageEngine(retained_kaiko_factory(root,device=device,ledger=ledger,seed=seed),device=device,base_reference=loader.base_reference(),limits=limits,ledger=ledger)
    return System(engine,spec)

def architecture_factory(root,reference):
    root=Path(root).resolve()
    if reference!=loader.base_reference(): raise ValueError('Pinned base reference')
    source=root/loader.VISION_PATH
    if source.is_symlink() or not source.resolve().is_relative_to(root) or sha256(source.read_bytes()).hexdigest()!=loader.EXPECTED_TIMM_SOURCE_SHA256: raise ValueError('Architecture source preflight')
    def factory():
        timm=loader._import_pinned_timm(root)
        return timm.create_model(**loader.CONSTRUCTOR)
    return factory

