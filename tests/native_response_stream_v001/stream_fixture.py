"""Complete invented RGB cases; real v002 model/preparation, no actual base/data."""
from pathlib import Path
import numpy as np
import torch
from study_fixture import config,make_slide,make_model,BASE_REFERENCE,backbone_factory,VIEW_RECIPE
from virtualst.native_response_v002.contracts import ResponseTrainingCase,identity
from virtualst.native_response_v002.preprocessing import align_case
from virtualst.native_response_stream_v001.contracts import PreparedSlide,StreamTrainingCase,StreamLimits
from virtualst.native_response_stream_v001.regions import ResidentViewSource,RGBViewSource
from virtualst.native_response_stream_v001.prefix import PrefixStore

def cases_three():
    rows=[]
    for name,patient,n,offset in (('c1','p1',2,.0),('c2','p2',3,.2),('c3','p1',4,.4)):
        Y=torch.arange(n*4,dtype=torch.float64).reshape(n,4).remainder(6)
        if name=='c1':Y[:,0]=float('nan')
        if name=='c3':Y[1,2]=float('nan')
        rows.append(ResponseTrainingCase(make_slide(name,patient,n=n,offset=offset),('g0','g1','g2','g3'),Y,~torch.isnan(Y)))
    return tuple(rows)

def setup_at(directory,*,mode='inverse',rgb=False,limits=None,cases=None):
    cases=cases_three() if cases is None else tuple(cases)
    limits=StreamLimits() if limits is None else limits;model=make_model(mode,cases=cases)
    prepared=[];stores={}
    for index,c in enumerate(cases):
        source=None
        if rgb:
            offset=.2*index;yy,xx=np.indices((80,112));shift=int(offset*100)
            image=np.stack(((3*xx+yy+shift)%256,(2*xx+5*yy+shift)%256,(xx+yy+17+shift)%256),axis=-1).astype(np.uint8)
            centers=np.array([[16+24*i,16+18*i] for i in range(len(c.slide.support_ids))],dtype=np.float64)
            source=RGBViewSource(image,case_id=c.case_id,patient_id=c.patient_id,support_ids=c.slide.support_ids,
                centers_xy=centers,recipe=VIEW_RECIPE,source_identity=identity(dict(kind='invented_RGB',case=c.case_id,offset=offset)),
                coordinate_transform_id='origin0_image_xy',max_work_bytes=32*1024**2)
        p=PreparedSlide.from_slide(c.slide,model,source=source)
        prepared.append(StreamTrainingCase(p,c.gene_ids,c.counts,c.observed))
        stores[c.case_id]=PrefixStore.build(p.source,model.encoder,role='adaptive',directory=Path(directory)/c.case_id,limits=limits)
    model.clear_caches()
    return model,cases,tuple(prepared),stores,limits

def dense_loss(model,cases,*,beta=0.,alpha=1.,objective='inverse'):
    aligned=[align_case(c,model.preparation) for c in cases];D={}
    for c,(Y,M) in zip(cases,aligned):D[c.patient_id]=D.get(c.patient_id,0)+int(M.sum())
    total=None
    for c,(Y,M) in zip(cases,aligned):
        detail=model(c.slide,branch=model.config.mode,return_details=True)
        d=detail['direct'];p=detail['mean']
        if model.config.mode=='inverse' and objective=='deployed':p=d+alpha*(p-d)
        value=(p[M]-Y[M]).square().sum()
        if beta:value=value+beta*(d[M]-Y[M]).square().sum()
        value=value/(len(D)*D[c.patient_id]*float(model.preparation.c_B)**2)
        total=value if total is None else total+value
    return total

def gradients(model):return {n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()}
