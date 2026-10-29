"""Finite full Family-S fitting, native query and separate new-state persistence.

No work executes on import. J coordinate sweeps are the actual differentiated
algorithm, not an exact/envelope NNLS claim. Raw native mean risk only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from typing import Sequence
import torch
from torch import Tensor

from .evidence import SceneEvidence, EvidenceScaler
from .total_shape import TotalShapeModel, ShapeOutput
from .observation import ObservationContract, normalize_observation_contract


@dataclass(frozen=True)
class STrainingScene:
    evidence: SceneEvidence
    counts: Tensor
    observed: Tensor
    group_id: str
    gene_ids: tuple[str,...]
    observation_contract: ObservationContract

    def __post_init__(self):
        object.__setattr__(self,"observation_contract",ObservationContract.from_dict(self.observation_contract))
        for key in ("counts","observed"):
            x=getattr(self,key)
            if not isinstance(x,Tensor) or x.requires_grad:
                raise ValueError("fixed native supervision required")
            object.__setattr__(self,key,x.detach().clone())
        self.validate()

    def validate(self):
        ObservationContract.from_dict(self.observation_contract)
        self.evidence.validate()
        if self.evidence.geometry.source_kind != "microdomain":
            raise ValueError("S fitting requires genuine E1 source measure")
        if not self.group_id or not isinstance(self.group_id,str) or not isinstance(self.gene_ids,tuple) or not self.gene_ids or len(set(self.gene_ids))!=len(self.gene_ids) or not all(isinstance(g,str) and g for g in self.gene_ids):
            raise ValueError("explicit group and ordered panel required")
        shape=(len(self.evidence.geometry.native_ids),len(self.gene_ids))
        x=self.evidence.values
        if self.counts.shape!=shape or self.observed.shape!=shape or self.observed.dtype!=torch.bool or self.counts.device!=x.device or self.observed.device!=x.device or not bool(self.observed.any()):
            raise ValueError("native counts/mask dimensions/device mismatch")
        y=self.counts[self.observed]
        if self.counts.requires_grad or not bool(torch.isfinite(y).all()) or bool((y<0).any()) or not bool((y==y.round()).all()) or not bool((self.counts[~self.observed]==0).all()):
            raise ValueError("observed nonnegative integer counts; missing zero storage required")


@dataclass(frozen=True)
class ProfileSchedule:
    outer_steps: int = 20
    coordinate_sweeps: int = 20
    learning_rate: float = .01
    coefficient_penalty: float = .01
    theta_penalty: float = 0.
    backtracks: int = 12
    shrink: float = .5
    min_decrease: float = 0.
    initialization_floor: float = 1e-6
    scaler_mode: str = "fitted"
    max_seconds: float | None = None
    max_statistic_values: int = 20_000_000
    profile_gene_chunk: int = 64
    max_profile_tape_values: int = 80_000_000
    tail_direction_multiplier: float = .01

    def __post_init__(self):
        for k in ("outer_steps","coordinate_sweeps","backtracks","max_statistic_values","profile_gene_chunk","max_profile_tape_values"):
            v=getattr(self,k)
            if isinstance(v,bool) or not isinstance(v,int) or v<1:
                raise ValueError("positive finite iteration/work caps required")
        for k in ("learning_rate","coefficient_penalty","initialization_floor"):
            if not math.isfinite(getattr(self,k)) or getattr(self,k)<=0:
                raise ValueError("positive finite learning/ridge/initialization scale required")
        if not 0<self.shrink<1 or not math.isfinite(self.shrink) or self.theta_penalty<0 or not math.isfinite(self.theta_penalty) or self.min_decrease<0 or not math.isfinite(self.min_decrease):
            raise ValueError("invalid deterministic outer objective settings")
        if self.scaler_mode not in ("fitted","identity") or self.max_seconds is not None and (not math.isfinite(self.max_seconds) or self.max_seconds<=0):
            raise ValueError("invalid normalization/deadline")
        if not math.isfinite(self.tail_direction_multiplier) or self.tail_direction_multiplier<=0:
            raise ValueError("positive tail direction multiplier required")


@torch.no_grad()
def apply_profile_direction(parameters,before,gradients,roles,rate):
    """Scale COMPLETE gradients once; apply rounded updates in each role dtype."""
    if not (len(parameters)==len(before)==len(gradients)==len(roles)):
        raise ValueError("exhaustive aligned role direction required")
    changed=False
    for p,p0,g,role in zip(parameters,before,gradients,roles):
        multiplier=role["multiplier"]
        if not math.isfinite(multiplier) or multiplier<=0:
            raise ValueError("strictly positive finite direction role required")
        p.copy_(p0-rate*multiplier*g)
        changed=changed or not torch.equal(p,p0)
    return changed


def _finite(x):
    if isinstance(x,Tensor): return bool(torch.isfinite(x).all())
    if isinstance(x,dict): return all(_finite(v) for v in x.values())
    if isinstance(x,(tuple,list)): return all(_finite(v) for v in x)
    return not isinstance(x,float) or math.isfinite(x)


def _clock(deadline):
    if deadline is not None and time.perf_counter()>=deadline:
        raise TimeoutError("S whole-call finite deadline")


def _group_weights(scenes):
    sizes={}
    for s in scenes: sizes[s.group_id]=sizes.get(s.group_id,0)+int(s.observed.sum())
    return {g:1/(len(sizes)*n) for g,n in sizes.items()}


def native_density_initialization(scenes:Sequence[STrainingScene], weights:dict,
                                  *, floor:float) -> tuple[Tensor,dict]:
    """Fitting-only WLS density, without missing-as-zero or target libraries."""
    # Small fitting sufficient statistics, independent of encoder compute device.
    base=torch.empty((),dtype=torch.float64,device="cpu")
    ng=len(scenes[0].gene_ids)
    numerator,denominator=base.new_zeros(ng),base.new_zeros(ng)
    for scene in scenes:
        g=scene.evidence.geometry
        capture=g.capture.to(device="cpu",dtype=base.dtype)
        areas=g.areas.to(device="cpu",dtype=base.dtype)
        k=torch.sparse.mm(capture,areas[:,None]).squeeze(1)
        y=scene.counts.to(device="cpu",dtype=base.dtype)
        mask=scene.observed.to(device="cpu",dtype=base.dtype)
        numerator=numerator+weights[scene.group_id]*(mask*k[:,None]*y).sum(0)
        denominator=denominator+weights[scene.group_id]*(mask*k[:,None].square()).sum(0)
    if not bool((denominator>0).all()) or not _finite((numerator,denominator)):
        raise ValueError("each prespecified gene needs fitting observations and finite captured area")
    raw=(numerator/denominator).clamp_min(0)
    fitted=raw.clamp_min(floor).detach()
    return fitted,dict(raw_density=raw.detach().cpu().tolist(),initialized_density=fitted.cpu().tolist(),
                       floored_gene_indices=(raw<floor).nonzero().flatten().cpu().tolist(),floor=floor,
                       definition="masked_group_weighted_homogeneous_native_density")


def scene_statistics(shapes:ShapeOutput, counts:Tensor, observed:Tensor,
                     weight:float, total_mode:str) -> tuple[Tensor,Tensor,Tensor]:
    """Exact scene Kronecker statistics; flatten j=l*M+m, gene-first.

    Returns H_data[G,P,P], b[G,P], sum(WY^2)[G]. No native-by-P design.
    """
    q,pi,v=shapes.q,shapes.mixture,shapes.basis
    y=counts.to(device=q.device,dtype=q.dtype)
    w=observed.to(device=q.device,dtype=q.dtype)*weight
    if total_mode=="shared":
        avg=(pi[:,None,None]*q).sum(0)
        hscalar=(w*avg.square()).sum(0)
        bscalar=(w*avg*y).sum(0)
        gram=hscalar[:,None,None]*v[None,:,None]*v[None,None,:]
        rhs=bscalar[:,None]*v[None,:]
    elif total_mode=="component":
        z=pi[:,None,None]*q
        # S[g,l,k] and t[g,l]; m/n are the basis prototype indices.
        s=torch.einsum("ig,lig,kig->glk",w,z,z)
        t=torch.einsum("ig,lig,ig->gl",w,z,y)
        gram=torch.einsum("glk,m,n->glmkn",s,v,v).reshape(q.shape[2],q.shape[0]*v.numel(),q.shape[0]*v.numel())
        rhs=torch.einsum("gl,m->glm",t,v).reshape(q.shape[2],-1)
    else: raise ValueError("unknown total mode")
    return gram,rhs,(w*y.square()).sum(0)


def coordinate_solve(gram:Tensor, rhs:Tensor, initial:Tensor, sweeps:int,
                     *, work:dict|None=None, deadline:float|None=None) -> Tensor:
    """Functional actual finite CD. Projection derivative at an exact zero is0.

    torch.where(pre>0,pre,0) states that subgradient convention explicitly.
    No in-place mutation of a tensor needed by an earlier update's backward.
    """
    if isinstance(sweeps,bool) or not isinstance(sweeps,int) or sweeps<1:
        raise ValueError("positive fixed coordinate sweep count required")
    if gram.ndim!=3 or gram.shape[1]!=gram.shape[2] or rhs.shape!=gram.shape[:2] or initial.shape!=rhs.shape:
        raise ValueError("gene-first SPD block/initial shape mismatch")
    if not _finite((gram,rhs,initial)) or bool((initial<0).any()) or not bool((gram.diagonal(dim1=-2,dim2=-1)>0).all()):
        raise ValueError("finite positive curvature and nonnegative initialization required")
    c=initial
    p=rhs.shape[1]
    for _ in range(sweeps):
        _clock(deadline)
        if work is not None: work["coordinate_sweeps"]+=1
        for j in range(p):
            if work is not None: work["gene_coordinate_updates"]+=rhs.shape[0]
            pre=c[:,j]+(rhs[:,j]-(gram[:,j,:]*c).sum(-1))/gram[:,j,j]
            new=torch.where(pre>0,pre,torch.zeros_like(pre))
            c=torch.cat((c[:,:j],new[:,None],c[:,j+1:]),-1)
    if not _finite(c): raise FloatingPointError("nonfinite finite coordinate state")
    return c


def _block_objective(model, scenes, scaler, weights, initial, schedule, work, deadline,
                     gene_start,gene_stop):
    _clock(deadline)
    work["objective_attempts"]+=1
    g,p=initial.shape
    if g*p*p>schedule.max_statistic_values:
        raise ValueError("explicit coefficient-statistic storage cap exceeded")
    if g*p*p*(len(scenes)+schedule.coordinate_sweeps+3)>schedule.max_profile_tape_values:
        raise ValueError("declared profile-tape value estimate exceeded; reduce gene block without changing objective")
    gram=initial.new_zeros((g,p,p)); rhs=initial.new_zeros((g,p)); yy=initial.new_zeros(g)
    for scene in scenes:
        _clock(deadline)
        work["scene_objective_visits"]+=1
        shape=model.shapes(scene.evidence,scaler,gene_start=gene_start,gene_stop=gene_stop)
        y=scene.counts[:,gene_start:gene_stop]
        mask=scene.observed[:,gene_start:gene_stop]
        work["statistic_native_entries"]+=int(mask.sum())
        work["statistic_dense_entries"]+=y.numel()
        work["statistic_component_pair_entries"]+=y.numel()*(model.components**2 if model.total_mode=="component" else 1)
        h,b,y2=scene_statistics(shape,y,mask,weights[scene.group_id],model.total_mode)
        gram,rhs,yy=gram+h,rhs+b,yy+y2
        work["statistic_gram_values"]+=h.numel()
    ridge=schedule.coefficient_penalty/p
    if not bool(initial.new_tensor(ridge)>0):
        raise ValueError("positive coefficient curvature is not representable in this precision")
    gram=gram+ridge*torch.eye(p,dtype=gram.dtype,device=gram.device)[None]
    c=coordinate_solve(gram,rhs,initial,schedule.coordinate_sweeps,work=work,deadline=deadline)
    objective=.5*((c*torch.einsum("gpq,gq->gp",gram,c)).sum()-2*(rhs*c).sum()+yy.sum())
    if not _finite((objective,c)):
        raise FloatingPointError("nonfinite full profiled native objective")
    # A negative value beyond cancellation tolerance cannot be this objective.
    tolerance=64*torch.finfo(gram.dtype).eps*max(1.,float(yy.detach().sum()))
    if float(objective.detach()) < -tolerance:
        raise FloatingPointError("quadratic objective cancellation exceeds declared floating tolerance")
    _clock(deadline)
    work["objective_returns"]+=1
    residual=gram@c.unsqueeze(-1)-rhs.unsqueeze(-1)
    kkt=torch.where(c>0,residual.squeeze(-1),torch.minimum(residual.squeeze(-1),torch.zeros_like(c)))
    return objective,c,float(kkt.detach().abs().max())


@torch.no_grad()
def _objective(model,scenes,scaler,weights,initial,schedule,work,deadline):
    """Deterministic exact sum of gene blocks; no cross-gene target contraction."""
    work["full_objective_calls"]+=1
    values=[]
    coefficients=[]
    kkt=0.
    for start in range(0,model.n_genes,schedule.profile_gene_chunk):
        stop=min(start+schedule.profile_gene_chunk,model.n_genes)
        # Match the differentiable forward dispatch (e.g. attention fast paths)
        # used for the gradient, even though this trial performs no backward.
        with torch.enable_grad():
            loss,c,residual=_block_objective(model,scenes,scaler,weights,initial[start:stop],
                schedule,work,deadline,start,stop)
        values.append(float(loss.detach()))
        coefficients.append(c.detach())
        kkt=max(kkt,residual)
        del loss,c
    if schedule.theta_penalty:
        values.append(.5*schedule.theta_penalty*math.fsum(float(p.double().square().sum()) for p in model.parameters()))
    if callable(getattr(model,"regularization_loss",None)):
        regularizer=model.regularization_loss()
        if regularizer.ndim!=0 or not bool(torch.isfinite(regularizer)):
            raise FloatingPointError("nonfinite scalar model regularizer")
        values.append(float(regularizer))
    total=math.fsum(values)
    if not math.isfinite(total): raise FloatingPointError("nonfinite total native objective")
    _clock(deadline)
    return total,torch.cat(coefficients,0),kkt


@torch.enable_grad()
def _gradient(model,scenes,scaler,weights,initial,schedule,work,deadline):
    """Replay full H/fields per gene block and sum finite-profile gradients.

    Parameters never change during this sum. Every repeated encoder/field/adjoint
    is counted. This trades extra computation for bounded profile backward memory.
    Field implicit adjoints retain their residual-qualified equation-gradient
    meaning; this does not differentiate finite PCG iteration trajectories.
    """
    work["profile_gradient_calls"]+=1
    parameters=list(model.parameters())
    gradients=[torch.zeros_like(p) for p in parameters]
    values=[];kkt=0.;coefficients=[]
    for start in range(0,model.n_genes,schedule.profile_gene_chunk):
        stop=min(start+schedule.profile_gene_chunk,model.n_genes)
        loss,c,residual=_block_objective(model,scenes,scaler,weights,initial[start:stop],
            schedule,work,deadline,start,stop)
        work["backward_calls"]+=1
        partial=torch.autograd.grad(loss,parameters,allow_unused=False)
        if not _finite(partial): raise FloatingPointError("nonfinite full finite-profile derivative")
        gradients=[a+b.detach() for a,b in zip(gradients,partial)]
        values.append(float(loss.detach()));kkt=max(kkt,residual)
        coefficients.append(c.detach())
        del loss,c,partial
        _clock(deadline)
    if schedule.theta_penalty:
        values.append(.5*schedule.theta_penalty*math.fsum(float(p.detach().double().square().sum()) for p in parameters))
        gradients=[g+schedule.theta_penalty*p.detach() for g,p in zip(gradients,parameters)]
    if callable(getattr(model,"regularization_loss",None)):
        regularizer=model.regularization_loss()
        if regularizer.ndim!=0 or not bool(torch.isfinite(regularizer)):
            raise FloatingPointError("nonfinite scalar model regularizer")
        values.append(float(regularizer.detach()))
        if regularizer.requires_grad:
            partial=torch.autograd.grad(regularizer,parameters,allow_unused=True)
            if not all(g is None or bool(torch.isfinite(g).all()) for g in partial):
                raise FloatingPointError("nonfinite model regularizer gradient")
            gradients=[g if p is None else g+p.detach() for g,p in zip(gradients,partial)]
            work["model_regularization_backward_calls"]=work.get("model_regularization_backward_calls",0)+1
    total=math.fsum(values)
    if not math.isfinite(total) or not _finite(gradients):
        raise FloatingPointError("nonfinite summed profile objective/gradient")
    return total,torch.cat(coefficients,0),kkt,gradients


def _source_pins():
    paths=[Path(__file__),Path(__file__).with_name("total_shape.py"),
           Path(__file__).with_name("encoder.py"),Path(__file__).with_name("evidence.py"),
           Path(__file__).with_name("observation.py"),
           Path(__file__).with_name("pretrained_tail.py"),
           Path(__file__).with_name("contextual_response.py"),
           Path(__file__).with_name("native_contextual.py"),
           Path(__file__).with_name("native_fit.py"),
           Path(__file__).parent.parent/"formation_capture"/"core.py",
           Path(__file__).parent.parent/"formation_capture"/"cooperative.py"]
    return {p.relative_to(Path(__file__).parent.parent).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths}


def _contract(scene):
    g=scene.geometry
    # IDs label individual complete queries; recipes must remain comparable.
    return dict(evidence=scene.recipe_contract(),source_kind=g.source_kind,
                capture_kind=g.capture_kind,reference_area_px2=g.reference_area_px2,
                contact_recipe=("native_index_statistical_graph_no_atom_area" if g.source_kind=="native_index"
                                else "row_normalized_supplied_undirected_graph"))


def _json(value):
    return json.loads(json.dumps(value,allow_nan=False))


def _cpu(value):
    if isinstance(value,Tensor): return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return type(value)(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _snapshot(model,work):
    state=model.state_dict()
    work["snapshot_calls"]+=1
    work["snapshot_tensor_bytes"]+=sum(v.numel()*v.element_size() for v in state.values())
    return copy.deepcopy(state)


def _restore(model,state,work):
    work["restore_calls"]+=1
    work["restore_tensor_bytes"]+=sum(v.numel()*v.element_size() for v in state.values())
    model.load_state_dict(state)


@dataclass(frozen=True)
class SNativePrediction:
    mean:Tensor
    native_ids:tuple[str,...]
    gene_ids:tuple[str,...]
    scene_id:str
    full_domain_id:str
    canonical_C0_id:str
    observation_contract:ObservationContract
    receipt:dict

    def __post_init__(self):
        object.__setattr__(self,"observation_contract",ObservationContract.from_dict(self.observation_contract))
        if not isinstance(self.mean,Tensor) or self.mean.shape!=(len(self.native_ids),len(self.gene_ids)):
            raise ValueError("native prediction axes must match its identified supports/panel")


def score_native_prediction(prediction:SNativePrediction,scene:STrainingScene) -> dict:
    """Score only matching native IDs/panel/assay units; no silent relabeling."""
    scene.validate()
    prediction.observation_contract.validate_request(scene.observation_contract)
    g=scene.evidence.geometry
    if (prediction.scene_id!=scene.evidence.identity.scene_id or prediction.full_domain_id!=g.full_domain_id
            or prediction.canonical_C0_id!=g.canonical_C0_id or prediction.native_ids!=g.native_ids
            or prediction.gene_ids!=scene.gene_ids or prediction.mean.shape!=scene.counts.shape):
        raise ValueError("scoring requires the same complete native scene/panel/domain")
    mean=prediction.mean.detach().to(device="cpu",dtype=torch.float64)
    if not _finite(mean) or bool((mean<0).any()):
        raise ValueError("finite nonnegative native predictions required")
    observed=scene.observed.to(mean.device)
    truth=scene.counts.to(device=mean.device,dtype=mean.dtype)
    error=(mean[observed]-truth[observed]).square()
    total=math.fsum(error.tolist())
    return dict(sum_squared_error=total,observed_entries=error.numel(),
                mean_squared_error=total/error.numel(),group_id=scene.group_id,
                arithmetic="CPU_float64_squared_residual_then_math_fsum",
                observation_contract=prediction.observation_contract.to_dict())


class SProfilePredictor:
    schema="virtualst.native_image_learning.total_shape.predictor.v2"

    def __init__(self, model:TotalShapeModel, *, scaler:EvidenceScaler,
                 gene_ids:tuple[str,...], contract:dict, identity:dict,
                 initialization:dict, schedule:ProfileSchedule, receipt:dict, source_pins:dict):
        if not bool(model.coefficients_ready) or len(gene_ids)!=model.n_genes or len(set(gene_ids))!=len(gene_ids):
            raise ValueError("fitted global coefficients and ordered saved panel required")
        self.model=model.eval()
        self.scaler,self.gene_ids=scaler,tuple(gene_ids)
        self.contract,self.identity=_json(contract),_json(identity)
        self.observation_contract=ObservationContract.from_dict(self.identity.get("observation_contract"))
        self.initialization,self.receipt=_json(initialization),_json(receipt)
        self.schedule,self.source_pins=schedule,copy.deepcopy(source_pins)

    @torch.no_grad()
    def predict(self, scene:SceneEvidence, *, native_ids:tuple[str,...]|None=None,
                gene_ids:tuple[str,...]|None=None,
                requested_contract:ObservationContract|dict|None=None) -> SNativePrediction:
        started=time.perf_counter()
        before=self.model.work_snapshot()
        status="FAILED"
        result=None
        try:
            self.observation_contract.validate_request(requested_contract)
            scene.validate()
            scene.identity.require_fitting_ancestry(self.scaler.fit_group_ids)
            if _json(_contract(scene))!=self.contract:
                raise ValueError("saved evidence/assay-area convention changed")
            indices=None
            if gene_ids is not None:
                if not gene_ids or len(set(gene_ids))!=len(gene_ids) or any(g not in self.gene_ids for g in gene_ids):
                    raise ValueError("query genes must be an ordered subset of the calibrated full panel")
                indices=torch.tensor([self.gene_ids.index(g) for g in gene_ids],dtype=torch.long,device=self.model.density_coefficients.device)
            # Whole scene/full panel always computed first; subsets never re-normalize.
            # Keep the trained deterministic forward dispatch; this builds and
            # discards a tape but performs no backward or query optimization.
            with torch.enable_grad():
                predict_mean=getattr(self.model,"predict_mean",self.model)
                result=predict_mean(scene,self.scaler,native_ids=native_ids,gene_indices=indices).detach()
            status="RETURNED"
        finally:
            self.last_prediction_receipt=dict(status=status,elapsed_seconds=time.perf_counter()-started,
                full_domain_id=scene.geometry.full_domain_id,canonical_C0_id=scene.geometry.canonical_C0_id,
                native_ids=native_ids,gene_ids=gene_ids,work_before=before,work_after=self.model.work_snapshot(),
                observation_contract=self.observation_contract.to_dict())
        return SNativePrediction(result,scene.geometry.native_ids if native_ids is None else native_ids,
            self.gene_ids if gene_ids is None else gene_ids,scene.identity.scene_id,
            scene.geometry.full_domain_id,scene.geometry.canonical_C0_id,self.observation_contract,
            copy.deepcopy(self.last_prediction_receipt))

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if self.source_pins!=_source_pins():
            raise ValueError("source changed since this predictor was fitted/loaded")
        if callable(getattr(self.model,"production_state",None)) and self.model.production_state()!=self.receipt.get("production_state"):
            raise ValueError("terminal production model mutated after fitting/loading")
        payload=dict(schema=self.schema,config=copy.deepcopy(self.model.config),state=_cpu(self.model.state_dict()),
                     scaler=self.scaler.to_dict(),gene_ids=self.gene_ids,contract=self.contract,
                     identity=self.identity,initialization=self.initialization,schedule=asdict(self.schedule),
                     receipt=self.receipt,source_pins=self.source_pins,dtype=str(next(self.model.parameters()).dtype),
                     observation_contract=self.observation_contract.to_dict())
        temporary=path.with_name(path.name+"."+uuid.uuid4().hex+".partial")
        try:
            with temporary.open("xb") as stream:
                torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
            os.link(temporary,path)  # Atomic new file; an existing checkpoint is never overwritten.
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls,path,*,device="cpu",max_bytes:int=1_000_000_000):
        path=Path(path)
        if not path.is_file() or path.stat().st_size>max_bytes:
            raise ValueError("saved predictor absent or above explicit file cap")
        saved=torch.load(path,map_location="cpu",weights_only=True)
        required={"schema","config","state","scaler","gene_ids","contract","identity","initialization","schedule","receipt","source_pins","dtype","observation_contract"}
        if not isinstance(saved,dict) or set(saved)!=required or saved["schema"]!=cls.schema or saved["source_pins"]!=_source_pins():
            raise ValueError("new S schema/source identity required; old/training states cannot load")
        dtype={"torch.float64":torch.float64,"torch.float32":torch.float32}.get(saved["dtype"])
        if dtype is None: raise ValueError("unsupported saved precision")
        if normalize_observation_contract(saved["observation_contract"])!=normalize_observation_contract(saved["identity"].get("observation_contract")):
            raise ValueError("saved observation target and source identity disagree")
        with torch.random.fork_rng(devices=[]):
            native_schemas={
                "native_contextual_calibrated_v1":"virtualst.native_image_learning.native_contextual.predictor.v2",
                "native_contextual_generic_calibrated_v1":"virtualst.native_image_learning.native_contextual_generic.predictor.v2"}
            native_family=saved["config"].get("model_family")
            if native_family in native_schemas:
                if cls.schema!=native_schemas[native_family]:
                    raise ValueError("native contextual state requires its distinct predictor schema")
                from .native_contextual import model_from_config as native_model_from_config
                model=native_model_from_config(saved["config"])
            else:
                if cls.schema!=SProfilePredictor.schema:
                    raise ValueError("source-measure state requires its own predictor schema")
                from .contextual_response import model_from_config
                model=model_from_config(saved["config"])
            if callable(getattr(model,"apply_precision_policy",None)):
                model.apply_precision_policy(device)
                expected=model.precision_state()["state_dtypes"]
                if {name:str(t.dtype) for name,t in saved["state"].items()}!=expected:
                    raise ValueError("saved production state dtypes differ from explicit role policy")
            else:
                model=model.to(dtype=dtype,device=device)
        model.load_state_dict(saved["state"],strict=True)
        if not _finite(model.state_dict()): raise ValueError("nonfinite saved model state")
        return cls(model,scaler=EvidenceScaler.from_dict(saved["scaler"]),gene_ids=tuple(saved["gene_ids"]),
                   contract=saved["contract"],identity=saved["identity"],initialization=saved["initialization"],
                   schedule=ProfileSchedule(**saved["schedule"]),receipt=saved["receipt"],source_pins=saved["source_pins"])


@dataclass
class SProfileFitResult:
    predictor:SProfilePredictor|None
    receipt:dict


def fit_profiled(model:TotalShapeModel, scenes:Sequence[STrainingScene], *,
                 schedule:ProfileSchedule=ProfileSchedule(), identity:dict) -> SProfileFitResult:
    """Fit a PRIVATE copy. Return last finite accepted theta/c after any failure.

    Deterministic steepest-descent proposal with bounded backtracking; no Adam
    state or random training streams. Initialization RNG belongs to the caller.
    A failed initial objective returns predictor=None, never a fake fitted model.
    """
    started=time.perf_counter()
    deadline=None if schedule.max_seconds is None else started+schedule.max_seconds
    if not scenes: raise ValueError("nonempty complete fitting scenes required")
    if not isinstance(identity,dict) or not isinstance(identity.get("source_identity"),str) or not identity["source_identity"] or not isinstance(identity.get("git"),str) or not identity["git"]:
        raise ValueError("explicit source_identity and Git provenance required")
    identity=dict(identity)
    identity["observation_contract"]=normalize_observation_contract(identity.get("observation_contract"))
    observation=ObservationContract.from_dict(identity["observation_contract"])
    identity=_json(identity)
    scenes=tuple(scenes)
    ids=tuple(s.evidence.identity.scene_id for s in scenes)
    groups=tuple(dict.fromkeys(s.group_id for s in scenes))
    if len(set(ids))!=len(ids): raise ValueError("unique fitting scenes required")
    panel=scenes[0].gene_ids
    contract=_json(_contract(scenes[0].evidence))
    for scene in scenes:
        scene.validate();scene.evidence.identity.require_fitting_ancestry(groups)
        observation.validate_request(scene.observation_contract)
        if scene.gene_ids!=panel or _json(_contract(scene.evidence))!=contract:
            raise ValueError("same full panel and explicit evidence/area recipe required")
    if len(panel)!=model.n_genes: raise ValueError("model/panel mismatch")
    production_initialization=None
    if callable(getattr(model,"validate_fit_initialization",None)):
        production_initialization=model.validate_fit_initialization(groups)
    _clock(deadline)
    current=copy.deepcopy(model)
    current.reset_work();current.eval()  # shared encoder contains no dropout
    params=list(current.parameters())
    if not all(p.requires_grad for p in params):
        raise ValueError("full joint S fit requires all model paths trainable; frozen controls must be named separately")
    if callable(getattr(current,"parameter_multipliers",None)):
        roles=current.parameter_multipliers(schedule.tail_direction_multiplier)
    else:
        roles=[dict(name=name,role="unscaled_theta",multiplier=1.,dtype=str(p.dtype),values=p.numel()) for name,p in current.named_parameters()]
    if [r["name"] for r in roles]!=[name for name,_ in current.named_parameters()]:
        raise ValueError("parameter roles must exhaustively preserve actual parameter order")
    weights=_group_weights(scenes)
    scaler_factory=EvidenceScaler.fit if schedule.scaler_mode=="fitted" else EvidenceScaler.identity
    scaler=scaler_factory([s.evidence for s in scenes],fit_scene_ids=ids,
                         fit_group_ids=groups,scaler_id=identity["source_identity"]+":S_fit_scaler")
    calibration_initialization=getattr(current,"calibration_initialization",native_density_initialization)
    density,initialization=calibration_initialization(scenes,weights,floor=schedule.initialization_floor)
    if production_initialization is not None:
        initialization["production_initialization"]=production_initialization
    density=density.to(device=current.density_coefficients.device,dtype=current.density_coefficients.dtype)
    initial=density[:,None].expand(-1,current.coefficient_count).clone().detach()
    pins=_source_pins()
    work=dict(objective_attempts=0,objective_returns=0,scene_objective_visits=0,
              statistic_native_entries=0,statistic_dense_entries=0,statistic_component_pair_entries=0,
              statistic_gram_values=0,coordinate_sweeps=0,
              gene_coordinate_updates=0,backward_calls=0,outer_attempts=0,
              trial_attempts=0,accepted_updates=0,rejected_trials=0,
              full_objective_calls=0,profile_gradient_calls=0,snapshot_calls=0,
              snapshot_tensor_bytes=0,restore_calls=0,restore_tensor_bytes=0,
              parameter_clone_bytes=0,parameter_trial_values=0,
              private_model_copy_tensor_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values()),
              source_bytes_read=sum(v["bytes"] for v in pins.values()))
    receipt=dict(status="INITIALIZING",work=work,history=[],fit_scene_ids=ids,fit_group_ids=groups,
                 initialization_seed=getattr(model,"initialization_seed",None),
                 observation_contract=observation.to_dict(),
                 runtime=dict(torch_version=str(torch.__version__),model_dtype=str(params[0].dtype),
                              model_device=str(params[0].device)),
                 fitting_domains=[dict(scene=s.evidence.identity.scene_id,full_domain_id=s.evidence.geometry.full_domain_id,
                    canonical_C0_id=s.evidence.geometry.canonical_C0_id) for s in scenes],
                 group_weights=weights,objective="masked group-normalized raw mean half-risk + prototype-average ridge + theta penalty",
                 projection_zero_derivative=0,coefficient_order="component_major_l_times_M_plus_m",
                 finite_inner_envelope=False,source_pins=pins)
    receipt["parameter_roles"]=roles
    receipt["acceptance_rule"]="strict_full_finite_objective_decrease_at_fixed_c0_J; no_Armijo_claim"
    accepted=None
    value=None
    try:
        loss,c,kkt=_objective(current,scenes,scaler,weights,initial,schedule,work,deadline)
        current.set_coefficients(c.detach())
        value=float(loss)
        proposed_snapshot=_snapshot(current,work)
        _clock(deadline)
        accepted=proposed_snapshot
        receipt["history"].append(dict(event="initial",objective=value,kkt_residual=kkt))
        del loss,c
        for step in range(schedule.outer_steps):
            _clock(deadline)
            work["outer_attempts"]+=1
            baseline,c,kkt,grads=_gradient(current,scenes,scaler,weights,initial,schedule,work,deadline)
            _clock(deadline)
            grad_norm=math.sqrt(math.fsum(float(g.detach().double().square().sum()) for g in grads))
            direction_product=math.fsum(r["multiplier"]*float(g.detach().double().square().sum()) for g,r in zip(grads,roles))
            del c
            before=accepted
            parameter_before=[p.detach().clone() for p in params]
            work["parameter_clone_bytes"]+=sum(p.numel()*p.element_size() for p in params)
            committed=False
            for trial in range(schedule.backtracks):
                _clock(deadline)
                work["trial_attempts"]+=1
                rate=schedule.learning_rate*schedule.shrink**trial
                with torch.no_grad():
                    work["parameter_trial_values"]+=sum(p.numel() for p in params)
                    changed=apply_profile_direction(params,parameter_before,grads,roles,rate)
                    if not changed:
                        work["rejected_trials"]+=1
                        receipt["history"].append(dict(event="rounded_unchanged_trial_rejected",step=step,trial=trial))
                        _restore(current,before,work)
                        continue
                    try:
                        test,candidate,kkt_trial=_objective(current,scenes,scaler,weights,initial,schedule,work,deadline)
                        test_value=float(test)
                    except TimeoutError:
                        raise
                    except (FloatingPointError,RuntimeError) as error:
                        work["rejected_trials"]+=1
                        receipt["history"].append(dict(event="numerical_trial_rejected",step=step,trial=trial,error=type(error).__name__,message=str(error)))
                        _restore(current,before,work)
                        continue
                _clock(deadline)
                if test_value < baseline-schedule.min_decrease:
                    current.set_coefficients(candidate)
                    proposed_snapshot=_snapshot(current,work)
                    _clock(deadline)
                    accepted=proposed_snapshot
                    value=test_value;committed=True
                    work["accepted_updates"]+=1
                    receipt["history"].append(dict(event="accepted",step=step,trial=trial,learning_rate=rate,
                        objective=value,previous_objective=baseline,gradient_norm=grad_norm,kkt_residual=kkt_trial))
                    receipt["history"][-1]["gradient_dot_positive_scaled_gradient"]=direction_product
                    break
                work["rejected_trials"]+=1
                receipt["history"].append(dict(event="objective_trial_rejected",step=step,trial=trial,objective=test_value))
                _restore(current,before,work)
            if not committed:
                _restore(current,before,work)
                receipt["status"]="STALLED_FINITE_BACKTRACK"
                break
        else: receipt["status"]="COMPLETE_FINITE"
    except Exception as error:
        receipt["status"]="PARTIAL_DEADLINE" if isinstance(error,TimeoutError) else "PARTIAL_FAILURE"
        receipt["failure"]=dict(type=type(error).__name__,message=str(error))
    if accepted is not None:
        _restore(current,accepted,work)
    receipt["elapsed_seconds"]=time.perf_counter()-started
    receipt["accepted_objective"]=value
    receipt["model_work"]=current.work_snapshot()
    receipt["scientific_efficacy"]="UNMEASURED"
    if accepted is not None and callable(getattr(current,"production_state",None)):
        receipt["production_state"]=current.production_state()
    predictor_type=getattr(current,"predictor_class",SProfilePredictor)
    predictor=None if accepted is None else predictor_type(current,scaler=scaler,gene_ids=panel,
        contract=contract,identity=identity,initialization=initialization,schedule=schedule,
        receipt=receipt,source_pins=pins)
    return SProfileFitResult(predictor,_json(receipt))
