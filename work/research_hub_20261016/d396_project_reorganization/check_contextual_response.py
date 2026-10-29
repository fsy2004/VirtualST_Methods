"""AUTHORED UNEXECUTED invented computational contracts, never efficacy.

Run only after root-owned profile_fit factory/pin/penalty seams are integrated
and an explicit source-freeze permits invented execution. No external inputs.
From repo root: python work/research_hub_20261016/d396_project_reorganization/check_contextual_response.py
"""
from __future__ import annotations

import copy
from collections import defaultdict
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))

import torch

from virtualst.native_image_learning.contextual_response import (
    ContextualResponseModel, initialize_contextual_response, model_from_config,
)
from virtualst.native_image_learning.evidence import (
    EvidenceIdentity, EvidenceScaler, SceneEvidence, SceneGeometry,
)
from virtualst.native_image_learning.observation import ObservationContract
from virtualst.native_image_learning.profile_fit import (
    ProfileSchedule, SProfilePredictor, STrainingScene, fit_profiled,
    _objective, _gradient, _group_weights, native_density_initialization,
)


def scene(name):
    """Invented partition/tokens, not an admitted E1 producer or real image."""
    dtype=torch.float64
    coordinates=torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=dtype)
    capture=torch.sparse_coo_tensor(torch.tensor([[0,0,1,1],[0,1,1,2]]),
        torch.tensor([1.,.25,.75,1.],dtype=dtype),(2,3)).coalesce()
    geometry=SceneGeometry(source_kind="microdomain",unit_ids=("a","b","c"),
        native_ids=("left","right"),unit_coordinates=coordinates,
        native_coordinates=coordinates[[0,2]],edge_index=torch.tensor([[0,1],[1,2]]),
        edge_weight=torch.ones(2,dtype=dtype),full_domain_id=name+":domain",
        canonical_C0_id=name+":C0",coordinate_id="invented_rectangles_v1",
        areas=torch.tensor([1.,.8,1.2],dtype=dtype),capture=capture,
        reference_area_px2=1.,capture_kind="probability")
    identity=EvidenceIdentity(scene_id=name,source_id=name+":invented",
        feature_recipe_id="invented_tokens",extractor_id="none_invented",
        pretraining_id="none",normalization_recipe_id="invented",
        mask_recipe_id="all",coordinate_transform_id="invented_identity",
        provenance=("invented computational check only",),token_layout="row_major",
        supervision_ancestry="image_only")
    values=torch.tensor([[[.2,.4],[.3,.1]],[[.8,.2],[.6,.7]],[[.1,.9],[.2,.8]]],dtype=dtype)
    return SceneEvidence("ordered_tokens",values,torch.ones((3,2),dtype=dtype),
        geometry,identity,positions=torch.tensor([[-1.,0.],[1.,0.]],dtype=dtype))


def configuration(rank=2):
    return dict(encoder=dict(mode="ordered_tokens",input_width=2,hidden=4,heads=1,
        local_layers=1,context_layers=1,pooled_grid=1,unit_batch_size=2),
        n_genes=3,components=2,basis_count=2,n_states=2,n_channels=2,
        component_width=2,shape_width=5,occupancy="pairwise",response_rank=rank,
        gene_chunk=2,atom_chunk=1,checkpoint_response=True,
        solver=dict(rtol=1e-12,atol=1e-14,max_iter=100))


def main():
    evidence=scene("invented_fit")
    scaler=EvidenceScaler.identity([evidence],fit_scene_ids=("invented_fit",),
        fit_group_ids=("invented_group",),scaler_id="invented_scaler")
    model=initialize_contextual_response(seed=17,config=configuration())
    other=model_from_config(model.config).double()
    other.load_state_dict(model.state_dict(),strict=True)
    other.formation.atom_chunk=3
    other.formation.gene_chunk=3
    other.formation.checkpoint_response=False
    full=model.shapes(evidence,scaler)
    dense=other.shapes(evidence,scaler)
    torch.testing.assert_close(full.q,dense.q,rtol=1e-10,atol=1e-12)
    torch.testing.assert_close(full.q.sum(1),torch.ones_like(full.normalization),rtol=1e-12,atol=1e-12)
    pieces=[model.shapes(evidence,scaler,gene_start=k,gene_stop=k+1).q for k in range(3)]
    torch.testing.assert_close(full.q,torch.cat(pieces,-1),rtol=1e-10,atol=1e-12)
    # Probe the COMPLETE mean, including mixture and conditional-total inputs.
    # q alone intentionally excludes mixture_net/basis_net parameters.
    coefficients=torch.arange(1,7,dtype=full.q.dtype).reshape(3,2)
    probe=torch.arange(6,dtype=full.q.dtype).reshape(2,3).sin()
    def probe_loss(shapes):
        total=coefficients@shapes.basis
        mean=(shapes.mixture[:,None,None]*shapes.q).sum(0)*total[None,:]
        return (mean*probe).sum()
    parameters=list(model.parameters())
    gradient=torch.autograd.grad(probe_loss(full)+model.regularization_loss(),parameters)
    assert all(torch.isfinite(g).all() for g in gradient)
    # Full model finite difference at a response parameter; field tolerance here
    # does not turn the implicit adjoint into a trajectory derivative theorem.
    parameter=model.formation.raw_beta
    original=float(parameter[0,0,0].detach())
    epsilon=1e-6
    values=[]
    for sign in (-1,1):
        with torch.no_grad(): parameter[0,0,0]=original+sign*epsilon
        values.append(float(probe_loss(model.shapes(evidence,scaler)).detach()))
    with torch.no_grad(): parameter[0,0,0]=original
    beta_index=next(i for i,p in enumerate(parameters) if p is parameter)
    torch.testing.assert_close(gradient[beta_index][0,0,0],parameter.new_tensor((values[1]-values[0])/(2*epsilon)),rtol=2e-4,atol=2e-7)
    # R0: exp(beta) and state/configuration softmax(beta) differ by a gene-only
    # multiplier; full canonical normalization cancels it.
    static=initialize_contextual_response(seed=18,config=configuration(0))
    context=static.encoder(evidence,scaler)
    result=static.shape_from_context(context)
    assert static.formation.context_net is None
    assert static.formation.raw_modulation is None
    assert result.q.shape==(2,2,3)
    beta,_,_=static.formation.response_parameters()
    exp_beta=beta.exp()
    normalized=beta.flatten(0,1).softmax(0).reshape_as(beta)
    torch.testing.assert_close(exp_beta/exp_beta.sum((0,1),keepdim=True),normalized)
    # Existing learner is reused; persistence must reconstruct the new class and
    # retain novel scene/domain/C0 identities and query-subset semantics.
    observation=ObservationContract("invented_assay","invented_raw_count","invented_capture")
    training=STrainingScene(evidence,torch.tensor([[2.,3.,1.],[4.,2.,3.]],dtype=torch.float64),
        torch.ones((2,3),dtype=torch.bool),"invented_group",("g1","g2","g3"),observation)
    weights=_group_weights((training,))
    density,_=native_density_initialization((training,),weights,floor=1e-6)
    initial=density[:,None].expand(-1,model.coefficient_count).clone()
    schedules=[ProfileSchedule(outer_steps=1,coordinate_sweeps=2,profile_gene_chunk=k) for k in (1,3)]
    evaluations=[]
    derivatives=[]
    for schedule in schedules:
        work=defaultdict(int)
        evaluations.append(_objective(model,(training,),scaler,weights,initial,schedule,work,None))
        derivatives.append(_gradient(model,(training,),scaler,weights,initial,schedule,work,None))
        assert work["model_regularization_backward_calls"]==1
    torch.testing.assert_close(torch.tensor(evaluations[0][0]),torch.tensor(evaluations[1][0]))
    torch.testing.assert_close(evaluations[0][1],evaluations[1][1],rtol=1e-10,atol=1e-12)
    for first,second in zip(derivatives[0][3],derivatives[1][3]):
        torch.testing.assert_close(first,second,rtol=1e-8,atol=1e-10)
    # The regularizer is included once rather than once per profile gene block.
    without_regularizer=copy.deepcopy(model)
    without_regularizer.modulation_penalty_weight=0.
    plain=_objective(without_regularizer,(training,),scaler,weights,initial,schedules[0],defaultdict(int),None)[0]
    torch.testing.assert_close(model.regularization_loss().detach(),initial.new_tensor(evaluations[0][0]-plain),rtol=1e-7,atol=1e-12)
    fit=fit_profiled(model,[training],schedule=ProfileSchedule(outer_steps=1,coordinate_sweeps=2,
        backtracks=2,profile_gene_chunk=1,max_seconds=None),
        identity=dict(source_identity="invented_contextual_check",git="invented_not_scientific",observation_contract=observation.to_dict()))
    assert fit.predictor is not None,fit.receipt
    novel=scene("invented_new")
    prediction=fit.predictor.predict(novel,requested_contract=observation)
    subset=fit.predictor.predict(novel,native_ids=("right",),gene_ids=("g3","g1"))
    torch.testing.assert_close(subset.mean,prediction.mean[[1]][:,[2,0]],rtol=1e-10,atol=1e-12)
    with tempfile.TemporaryDirectory(prefix="virtualst_contextual_invented_") as folder:
        path=Path(folder)/"predictor.pt"
        fit.predictor.save(path)
        loaded=SProfilePredictor.load(path)
        assert isinstance(loaded.model,ContextualResponseModel)
        replay=loaded.predict(novel)
        torch.testing.assert_close(replay.mean,prediction.mean,rtol=1e-10,atol=1e-12)
        assert replay.full_domain_id==novel.geometry.full_domain_id
        assert replay.canonical_C0_id==novel.geometry.canonical_C0_id
    assert model.work_snapshot()["field_derivative"]["complete_gradient_certificate"] is False
    print("invented computational contracts passed; scientific efficacy UNMEASURED")


if __name__=="__main__":
    main()
