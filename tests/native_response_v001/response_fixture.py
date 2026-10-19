"""Invented RGB and counts; no biological data or pretrained image weights."""
import numpy as np
import torch
from fixture import BASE_REFERENCE, backbone_factory
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe, make_h_only_views
from virtualst.native_response_v001.contracts import (
    NativeResponseSlide,ResponseTrainingCase,ResponseConfig,NativeImageEncoder,identity)

VIEW_RECIPE=NativeViewRecipe(32)

def config(mode='inverse',**changes):
    values=dict(rank=2,morphotypes=2,fixed_channels=3,learned_channels=2,width=8,
        seed=41,axis_steps=2,inventory_steps=2,mode=mode,solver_iterations=48,
        solver_rtol=1e-8,solver_atol=1e-9)
    values.update(changes);return ResponseConfig(**values)

def make_slide(case_id='new_slide',patient_id='new_group',*,offset=0.,n=3,components=None):
    yy,xx=np.indices((80,112));shift=int(offset*100)
    rgb=np.stack(((3*xx+yy+shift)%256,(2*xx+5*yy+shift)%256,(xx+yy+17+shift)%256),axis=-1).astype(np.uint8)
    centers=np.array([[16+24*i,16+18*i] for i in range(n)],dtype=np.float64)
    result=make_h_only_views(rgb,case_id=case_id,patient_id=patient_id,
        support_ids=tuple('s'+str(i) for i in range(n)),centers_xy=centers,recipe=VIEW_RECIPE,
        source_identity=identity(dict(kind='invented_RGB',case=case_id,offset=offset)),
        coordinate_transform_id='origin0_image_xy',max_work_bytes=32*1024**2)
    return NativeResponseSlide(result.image,torch.tensor(centers/32,dtype=torch.float64),
        tuple('component0' for _ in range(n)) if components is None else components,
        source_id='invented_source',reported_patient_id=patient_id)

def make_cases():
    values=[[[0.,1.,3.,2.],[2.,0.,float('nan'),4.],[1.,3.,2.,1.]],
        [[3.,2.,1.,5.],[1.,float('nan'),4.,0.],[0.,1.,2.,3.]],
        [[2.,2.,1.,4.],[0.,4.,2.,1.],[3.,1.,0.,2.]]]
    result=[]
    for i,y in enumerate(values):
        counts=torch.tensor(y,dtype=torch.float64)
        result.append(ResponseTrainingCase(make_slide('c'+str(i+1),'p'+str(i+1),offset=.2*i),
            ('g0','g1','g2','g3'),counts,~torch.isnan(counts)))
    return tuple(result)

def make_preparation(cases=None,cfg=None):
    from virtualst.native_response_v001.preprocessing import fit_preparation
    cases=make_cases()[:2] if cases is None else tuple(cases);cfg=config() if cfg is None else cfg
    reference=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=False)
    preparation=fit_preparation(cases,reference,config=cfg,panel_size=4)
    return reference,preparation

def make_model(mode='inverse',cases=None):
    from virtualst.native_response_v001.model import NativeResponseModel
    cfg=config(mode);reference,preparation=make_preparation(cases,cfg)
    encoder=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=True)
    return NativeResponseModel(encoder,reference,preparation,config=cfg)
