"""Invented RGB and counts; no biological data or pretrained image weights."""
import numpy as np
import torch
from fixture import BASE_REFERENCE, backbone_factory
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe, make_h_only_views
from virtualst.native_response_v002.contracts import (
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
    from virtualst.native_response_v002.preprocessing import fit_preparation
    cases=make_cases()[:2] if cases is None else tuple(cases);cfg=config() if cfg is None else cfg
    reference=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=False)
    preparation=fit_preparation(cases,reference,config=cfg,panel_size=4)
    return reference,preparation

def make_model(mode='inverse',cases=None):
    from virtualst.native_response_v002.model import NativeResponseModel
    cfg=config(mode);reference,preparation=make_preparation(cases,cfg)
    encoder=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=True)
    return NativeResponseModel(encoder,reference,preparation,config=cfg)


from virtualst.native_response_study_v001.contracts import StudyPlan,StudyConfig,ARM_IDS,ResponseFitConfig
from virtualst.native_paradigm_v001.data import NativeTruth

def make_plan(*,held_count=2,protocol_changes=None):
    training=make_cases();held=tuple(make_slide('H'+str(i+1),'h'+str(i+1),offset=.8+.1*i) for i in range(held_count))
    slides=tuple(c.slide for c in training)+held
    roles={c.case_id:('B' if i<2 else 'C') for i,c in enumerate(training)}
    roles.update({s.case_id:'HELD' for s in held})
    protocol=dict(assessment_kind='CONSTRUCTED',aggregation='PATIENT',primary_arm='response_inverse',
        comparator_arm='full_F_direct',primary_contrast='RELATIVE_OF_AGGREGATE',allow_unknown_independence=True)
    protocol.update({} if protocol_changes is None else protocol_changes)
    return StudyPlan(slides,roles=roles,study_id='invented_local_native_response_study',protocol=protocol)

def study_config(**changes):
    inverse=ResponseFitConfig(warmup_steps=1,initializer_steps=1,joint_steps=1,seconds=120.)
    direct=ResponseFitConfig(warmup_steps=1,initializer_steps=0,joint_steps=2,seconds=120.)
    options=dict(model_config=config(),arm_fit_configs={arm:inverse if arm=='response_inverse' else direct for arm in ARM_IDS},
        total_seconds=900.,export_reserve_seconds=40.,prediction_reserve_seconds=120.,panel_size=4)
    options.update(changes);return StudyConfig(**options)

def fitting_loader(plan):
    return {c.case_id:c for c in make_cases()}

def held_loader(case_id):
    index=int(case_id[1:])-1
    return make_slide(case_id,'h'+str(index+1),offset=.8+.1*index)

def truth_for(case):
    # Accept a planned row or original caseID; ORIGINAL genes/supports deliberately reordered.
    if isinstance(case,str):
        slide=held_loader(case)
        case=dict(case_id=slide.case_id,support_ids=slide.support_ids,source_id=slide.source_id)
    supports=tuple(reversed(case['support_ids']));genes=('extra','g3','g2','g1','g0')
    values=np.array([[11.,float(i%3),float((i+1)%4),2.,1.] for i in range(len(supports))],dtype=np.float64)
    observed=np.ones(values.shape,dtype=np.bool_)
    return NativeTruth(values,observed,case_id=case['case_id'],support_ids=supports,gene_ids=genes,source_id=case['source_id'])
