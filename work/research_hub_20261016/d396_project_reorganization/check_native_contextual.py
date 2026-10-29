"""AUTHORED UNEXECUTED. Invented finite algebra/fit/persistence, not efficacy.

After collective freeze only: python work/research_hub_20261016/d396_project_reorganization/check_native_contextual.py
Programmatic entry: run_check(). No real files/weights/pixels or external data.
"""
from pathlib import Path
import copy
from collections import defaultdict
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))
import torch
from virtualst.native_image_learning.evidence import SceneEvidence, SceneGeometry, EvidenceIdentity, EvidenceScaler
from virtualst.native_image_learning.observation import ObservationContract
from virtualst.native_image_learning.native_contextual import (
    MODEL_FAMILY, GENERIC_FAMILY, NativeContextModel, NativeGenericContextModel,
    NativeContextTrainingScene, NativeContextPredictor, NativeGenericContextPredictor,
    initialize_native_contextual, fit_native_contextual,
)
from virtualst.native_image_learning.profile_fit import ProfileSchedule, _objective, _gradient, _group_weights


def invented_scene(name):
    x=torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=torch.float64)
    geometry=SceneGeometry("native_index",("a","b","c"),("a","b","c"),x,x,
        torch.tensor([[0],[1]]),torch.ones(1,dtype=torch.float64),
        name+":domain",name+":native-list","invented_fixed_native_graph")
    identity=EvidenceIdentity(scene_id=name,source_id=name+":invented",
        feature_recipe_id="invented_descriptor",extractor_id="invented_no_encoder",
        pretraining_id="none",normalization_recipe_id="identity",mask_recipe_id="all",
        coordinate_transform_id="invented_identity",provenance=("invented only",),
        supervision_ancestry="image_only")
    return SceneEvidence("native_descriptor",torch.tensor([[.2,.4],[.8,.2],[.1,.9]],dtype=torch.float64),
        torch.ones(3,dtype=torch.float64),geometry,identity)


def run_check():
    evidence=invented_scene("fit")
    scaler=EvidenceScaler.identity([evidence],fit_scene_ids=("fit",),fit_group_ids=("invented_group",),scaler_id="invented")
    observation=ObservationContract("invented_assay","invented_count","invented_native_capture")
    scene=NativeContextTrainingScene(evidence,torch.tensor([[2.,3.,1.],[4.,2.,3.],[1.,0.,2.]],dtype=torch.float64),
        torch.ones((3,3),dtype=torch.bool),"invented_group",("g1","g2","g3"),("a","b","c"),observation)
    base=dict(encoder=dict(mode="native_descriptor",input_width=2,hidden=4,heads=1,local_layers=1,context_layers=1),
        n_genes=3,components=2,basis_count=2,n_states=2,n_channels=2,component_width=2,
        hidden=5,response_rank=2,recurrence_steps=2,gene_chunk=1,native_chunk=1,
        graph_recipe_id="invented_supplied_graph_isolated_self_v1")
    results=[]
    for family,model_type,predictor_type in ((MODEL_FAMILY,NativeContextModel,NativeContextPredictor),
            (GENERIC_FAMILY,NativeGenericContextModel,NativeGenericContextPredictor)):
        model=initialize_native_contextual(seed=22,config=dict(base,model_family=family))
        assert isinstance(model,model_type)
        shape=model.shapes(evidence,scaler)
        torch.testing.assert_close(shape.q.sum(1),torch.ones_like(shape.normalization),rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(shape.basis.sum(),shape.basis.new_tensor(3.))
        other=copy.deepcopy(model)
        other.gene_chunk=3
        other.native_chunk=3
        other.checkpoint_response=False
        torch.testing.assert_close(shape.q,other.shapes(evidence,scaler).q,rtol=1e-10,atol=1e-12)
        weights=_group_weights((scene,))
        reference,initialization=model.calibration_initialization((scene,),weights,floor=1e-6)
        torch.testing.assert_close(reference,scene.counts.mean(0))
        initial=reference[:,None].expand(-1,model.coefficient_count).clone()
        schedules=[ProfileSchedule(outer_steps=1,coordinate_sweeps=2,backtracks=2,profile_gene_chunk=k) for k in (1,3)]
        evaluations=[]
        gradients=[]
        for schedule in schedules:
            work=defaultdict(int)
            evaluations.append(_objective(model,(scene,),scaler,weights,initial,schedule,work,None))
            gradients.append(_gradient(model,(scene,),scaler,weights,initial,schedule,work,None))
            assert work["model_regularization_backward_calls"]==1
        torch.testing.assert_close(torch.tensor(evaluations[0][0]),torch.tensor(evaluations[1][0]))
        torch.testing.assert_close(evaluations[0][1],evaluations[1][1],rtol=1e-10,atol=1e-12)
        for a,b in zip(gradients[0][3],gradients[1][3]):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
        # A full finite-objective derivative includes every executed CD update.
        parameter=model.raw_restart
        parameters=list(model.parameters())
        index=next(i for i,p in enumerate(parameters) if p is parameter)
        original=float(parameter[0].detach())
        epsilon=1e-5
        values=[]
        for sign in (-1,1):
            with torch.no_grad(): parameter[0]=original+sign*epsilon
            values.append(_objective(model,(scene,),scaler,weights,initial,schedules[1],defaultdict(int),None)[0])
        with torch.no_grad(): parameter[0]=original
        torch.testing.assert_close(gradients[1][3][index][0],parameter.new_tensor((values[1]-values[0])/(2*epsilon)),rtol=1e-3,atol=1e-7)
        fit=fit_native_contextual(model,(scene,),schedule=schedules[0],
            identity=dict(source_identity="invented_native_context",git="invented_not_scientific",observation_contract=observation.to_dict()))
        assert fit.predictor is not None,fit.receipt
        assert isinstance(fit.predictor,predictor_type)
        novel=invented_scene("new")
        full=fit.predictor.predict(novel)
        subset=fit.predictor.predict(novel,native_ids=("c","a"),gene_ids=("g3","g1"))
        torch.testing.assert_close(subset.mean,full.mean[[2,0]][:,[2,0]],rtol=1e-10,atol=1e-12)
        with tempfile.TemporaryDirectory(prefix="virtualst_native_context_invented_") as folder:
            path=Path(folder)/"predictor.pt"
            fit.predictor.save(path)
            loaded=predictor_type.load(path)
            replay=loaded.predict(novel)
            torch.testing.assert_close(replay.mean,full.mean,rtol=1e-10,atol=1e-12)
            assert replay.full_domain_id=="new:domain"
            wrong=NativeGenericContextPredictor if predictor_type is NativeContextPredictor else NativeContextPredictor
            try:
                wrong.load(path)
            except ValueError:
                pass
            else:
                raise AssertionError("different native family schema accepted")
        decomposition=fit.receipt["terminal_objective_breakdown"]
        assert abs(sum(decomposition[k] for k in ("half_raw_risk","coefficient_penalty","theta_penalty","model_penalty"))-fit.receipt["accepted_objective"])<1e-10
        if family==GENERIC_FAMILY:
            assert not hasattr(model,"raw_sender") and not hasattr(model,"configurations")
        results.append(dict(family=family,computational_contract="passed",scientific_efficacy="UNMEASURED"))
    return results


def main():
    print(run_check())


if __name__=="__main__":
    main()
