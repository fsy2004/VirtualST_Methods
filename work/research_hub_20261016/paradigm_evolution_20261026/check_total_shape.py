"""Authored targeted invented S contract. NOT executed by its author.

Root coordinates execution only after all source owners freeze. No science claim.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from virtualst.native_image_learning.evidence import SceneGeometry,SceneEvidence,EvidenceIdentity
from virtualst.native_image_learning.observation import ObservationContract
from virtualst.native_image_learning.total_shape import initialize_total_shape,ShapeOutput
from virtualst.native_image_learning.profile_fit import (STrainingScene,ProfileSchedule,
    scene_statistics,coordinate_solve,fit_profiled,SProfilePredictor,score_native_prediction)

OBSERVATION=ObservationContract("invented-assay","invented-native-counts","invented-rectangle-C0")


def fixture(sid,offset):
    d=torch.float64
    coords=torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=d)
    geom=SceneGeometry("microdomain",("a","b","c"),("i","j"),coords,
        torch.tensor([[.3,0.],[1.6,0.]],dtype=d),torch.tensor([[0,1],[1,2]]),
        torch.tensor([.8,1.1],dtype=d),sid+":full",sid+":C0","image-pixel-v1",
        areas=torch.tensor([1.,.5,1.5],dtype=d),capture=torch.tensor([[.7,.3,0.],[0.,.2,.6]],dtype=d).to_sparse().coalesce(),reference_area_px2=16.)
    identity=EvidenceIdentity(sid,"source:"+sid,"invented-ordered-v1","invented","none",
        "fit-channel-v1","fixed-valid","pixel-v1",("invented-source-only",),supervision_ancestry="image_only")
    values=(torch.arange(36,dtype=d).reshape(3,4,3)/30+offset)
    pos=torch.tensor([[-1.,-1.],[1.,-1.],[-1.,1.],[1.,1.]],dtype=d)
    return SceneEvidence("ordered_tokens",values,torch.ones(3,4,dtype=d),geom,identity,positions=pos)


def algebra():
    torch.manual_seed(12)
    logits=torch.randn(2,3,2,dtype=torch.float64,requires_grad=True)
    pi=torch.tensor([.4,.6],dtype=torch.float64)
    v=torch.tensor([1.2,.7],dtype=torch.float64)
    y=torch.tensor([[2.,1.],[3.,0.],[1.,4.]],dtype=torch.float64)
    mask=torch.tensor([[True,True],[True,False],[True,True]])
    def objective(x,mode):
        q=x.softmax(1)
        shape=ShapeOutput(q,pi,v,q.sum(1),None)
        h,b,yy=scene_statistics(shape,y,mask,.2,mode)
        if mode=="shared":
            design=((pi[:,None,None]*q).sum(0)[:,:,None]*v).permute(1,0,2)
        else:
            design=torch.einsum("lig,m->iglm",pi[:,None,None]*q,v).reshape(3,2,4).permute(1,0,2)
        w=mask.T.to(dtype=x.dtype)*.2
        direct_h=torch.einsum("gip,gi,giq->gpq",design,w,design)
        direct_b=torch.einsum("gip,gi,gi->gp",design,w,y.T)
        torch.testing.assert_close(h,direct_h)
        torch.testing.assert_close(b,direct_b)
        p=b.shape[1];h=h+.3/p*torch.eye(p,dtype=x.dtype)[None]
        c=coordinate_solve(h,b,torch.ones_like(b),3)
        risk=.5*((c*(h@c[...,None]).squeeze(-1)).sum()-2*(b*c).sum()+yy.sum())
        direct=.5*(w*(torch.einsum("gip,gp->gi",design,c)-y.T).square()).sum()+.3/(2*p)*c.square().sum()
        torch.testing.assert_close(risk,direct)
        return risk
    for mode in ("shared","component"):
        loss=objective(logits,mode)
        grad=torch.autograd.grad(loss,logits)[0]
        step=1e-5
        plus=logits.detach().clone();minus=logits.detach().clone()
        plus[0,0,0]+=step;minus[0,0,0]-=step
        fd=(objective(plus,mode)-objective(minus,mode))/(2*step)
        torch.testing.assert_close(grad[0,0,0],fd,rtol=2e-4,atol=1e-7)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--reload");parser.add_argument("--output")
    args=parser.parse_args()
    query=fixture("new-query",.17)
    if args.reload:
        predictor=SProfilePredictor.load(args.reload)
        print(json.dumps(predictor.predict(query).mean.tolist()));return
    if not args.output: raise ValueError("explicit new output directory required")
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    algebra()
    config=dict(encoder=dict(mode="ordered_tokens",input_width=3,hidden=4,heads=1,
        local_layers=1,context_layers=1,pooled_grid=2),n_genes=2,components=2,basis_count=2,
        n_states=2,n_channels=2,shape_width=6,component_width=3,total_mode="component")
    model=initialize_total_shape(seed=394,config=config)
    old={k:v.clone() for k,v in model.state_dict().items()}
    scenes=[STrainingScene(fixture("fit-a",0.),torch.tensor([[4.,2.],[1.,3.]]),
                torch.ones(2,2,dtype=torch.bool),"group-a",("g1","g2"),OBSERVATION),
            STrainingScene(fixture("fit-b",.3),torch.tensor([[2.,0.],[3.,4.]]),
                torch.tensor([[True,False],[True,True]]),"group-b",("g1","g2"),OBSERVATION)]
    result=fit_profiled(model,scenes,schedule=ProfileSchedule(outer_steps=1,coordinate_sweeps=3,
        backtracks=2,profile_gene_chunk=1),identity=dict(source_identity="authored-invented-check",git="UNCOMMITTED_EXPLICIT_SOURCE_PINS",observation_contract=OBSERVATION.to_dict()))
    assert result.predictor is not None,result.receipt
    assert result.receipt["status"] in ("COMPLETE_FINITE","STALLED_FINITE_BACKTRACK"),result.receipt
    for key,value in model.state_dict().items(): torch.testing.assert_close(value,old[key])
    predicted=result.predictor.predict(query).mean
    selected=result.predictor.predict(query,native_ids=("j",),gene_ids=("g2",)).mean
    torch.testing.assert_close(selected,predicted[1:2,1:2])
    state=output/"predictor.pt";result.predictor.save(state)
    restored=SProfilePredictor.load(state)
    torch.testing.assert_close(restored.predict(query).mean,predicted)
    scored_scene=STrainingScene(query,torch.tensor([[1.,2.],[3.,4.]]),
        torch.ones(2,2,dtype=torch.bool),"new-group",("g1","g2"),OBSERVATION)
    score=score_native_prediction(restored.predict(query),scored_scene)
    assert score["observation_contract"]==OBSERVATION.to_dict()
    try:
        restored.predict(query,requested_contract=ObservationContract("other-assay","invented-native-counts","invented-rectangle-C0"))
    except ValueError:
        pass
    else:
        raise AssertionError("changed assay contract was admitted")
    child=subprocess.run([sys.executable,__file__,"--reload",str(state)],check=True,capture_output=True,text=True)
    torch.testing.assert_close(torch.tensor(json.loads(child.stdout),dtype=predicted.dtype),predicted)
    print(json.dumps(dict(status="PASS",scope="invented S statistics/finite derivative/full joint fit/private-copy/subset/persistence",scientific_efficacy="UNMEASURED",receipt=result.receipt)))


if __name__=="__main__": main()
