"""Owned current-state full contrast moments and their streamed image VJP.

Only values are detached. ``reference_vjp`` regenerates every probe graph and
restores the complete Gram/cross derivative before the caller's single update.
Storage is resident [P,G,D,D], not a gene-streamed implementation.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import time
import weakref

import torch

from virtualst.native_relation_v002.preprocessing import align_case
from virtualst.native_query_v001.encoder import _digest as _immutable_input_digest
from .contracts import (FittedPreprocessing, NativeTrainingCase, canonical,
    checked_ids, checked_sha, deadline_check, identity, tensor_identity)


_NAMES = ("operator_gram", "cross", "mean_z", "mean_y", "n", "available",
          "z_anchor", "z_offset_mean", "y_anchor", "y_offset_mean")
_IMAGE_FIELDS = ("local_views", "context_views", "native_weights", "token_positions", "geometry")
MAX_ELEMENTS = 64 * 1024**2


def _versions(model):
    return (model._versions(), tuple((name, value.requires_grad)
                                    for name, value in model.named_parameters()))


def _owned(value, shape, dtype=torch.float64):
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            or value.dtype != dtype or tuple(value.shape) != tuple(shape)
            or value.numel() > MAX_ELEMENTS
            or not bool(torch.isfinite(value).all())):
        raise ValueError("Bounded finite CPU tensor with exact contrast axes/dtype required")
    return value.detach().contiguous().clone()


class ContrastMoments:
    """Fitting-only immutable values; public tensor/metadata accessors own copies.

    ``stable_state`` contains z/y anchors and mean offsets. The optional model
    binding is process-local and rejects use after a parameter or flag change.
    Array-only operator fixtures may omit it; they establish no fitting ancestry.
    """
    def __init__(self, operator_gram, cross, mean_z, mean_y, n, patient_ids,
                 gene_ids, model_identity, metadata, *, stable_state=None,
                 bound_model=None, model_versions=None):
        self._patient_ids = checked_ids(patient_ids, "contrast patients")
        self._gene_ids = checked_ids(gene_ids, "contrast genes")
        self._model_identity = checked_sha(model_identity)
        p, g = len(self._patient_ids), len(self._gene_ids)
        if not isinstance(cross, torch.Tensor) or cross.ndim != 3:
            raise ValueError("Contrast cross must have [P,G,D] axes")
        d = cross.shape[-1]
        if not 1 <= d <= 192:
            raise ValueError("Bounded positive contrast dimension required")
        values = dict(operator_gram=_owned(operator_gram, (p,g,d,d)),
            cross=_owned(cross, (p,g,d)), mean_z=_owned(mean_z, (p,g,d)),
            mean_y=_owned(mean_y, (p,g)), n=_owned(n, (p,g), torch.int64))
        if bool((values["n"] < 0).any()):
            raise ValueError("Nonnegative observed support counts required")
        values["available"] = values["n"] >= 2
        if (not torch.equal(values["operator_gram"], values["operator_gram"].transpose(-1,-2))
                or bool((values["operator_gram"][~values["available"]] != 0).any())
                or bool((values["cross"][~values["available"]] != 0).any())):
            raise ValueError("Symmetric full Gram and exact unavailable G/c zero required")
        defaults = dict(z_anchor=torch.zeros_like(values["mean_z"]),
            z_offset_mean=values["mean_z"], y_anchor=torch.zeros_like(values["mean_y"]),
            y_offset_mean=values["mean_y"])
        stable = defaults if stable_state is None else stable_state
        if not isinstance(stable, Mapping) or set(stable) != set(defaults):
            raise ValueError("Exact stable anchor/offset state required")
        values.update({name:_owned(stable[name], defaults[name].shape) for name in defaults})
        self._values = values
        raw = canonical(dict(metadata))
        if len(raw) > 8*1024**2:
            raise ValueError("Bounded fitting moment metadata required")
        self._metadata_json = raw.decode("utf-8")
        self._bound_model = None if bound_model is None else weakref.ref(bound_model)
        self._model_versions = model_versions
        if bound_model is not None and model_versions != _versions(bound_model):
            raise ValueError("Moment model binding is stale at construction")
        self._factor_cache = {}
        self._identity = self._compute_identity()

    @property
    def patient_ids(self): return self._patient_ids
    @property
    def gene_ids(self): return self._gene_ids
    @property
    def model_identity(self): return self._model_identity
    @property
    def dimension(self): return self._values["cross"].shape[-1]
    @property
    def metadata(self): return json.loads(self._metadata_json)
    @property
    def costs(self): return self.metadata.get("costs", {})
    @property
    def operator_gram(self): return self._values["operator_gram"].clone()
    @property
    def cross(self): return self._values["cross"].clone()
    @property
    def mean_z(self): return self._values["mean_z"].clone()
    @property
    def mean_y(self): return self._values["mean_y"].clone()
    @property
    def n(self): return self._values["n"].clone()
    @property
    def available(self): return self._values["available"].clone()
    @property
    def identity(self):
        self.validate()
        return self._identity

    def _compute_identity(self):
        # Runtime cost/elapsed observations do not change the mathematical input
        # binding when the exact canonical dictionary is compiled a second time.
        metadata={key:value for key,value in self.metadata.items() if key!="costs"}
        return identity(dict(patient_ids=self.patient_ids, gene_ids=self.gene_ids,
            model_identity=self.model_identity, metadata=metadata,
            tensors={name:tensor_identity(value) for name,value in self._values.items()}))

    def validate(self):
        if self._compute_identity() != self._identity:
            raise ValueError("Owned contrast moments were mutated")
        if self._bound_model is not None:
            model = self._bound_model()
            if (model is None or _versions(model) != self._model_versions
                    or model.prediction_identity() != self.model_identity):
                raise ValueError("Current-state contrast moments are stale")
        return self


def _boundary(model, cases, preprocessing, caches):
    if (not isinstance(preprocessing, FittedPreprocessing)
            or model.preprocessing.identity != preprocessing.identity
            or tuple(model.gene_ids) != preprocessing.gene_ids):
        raise ValueError("Model and contrast preprocessing ancestry/genes differ")
    cases = tuple(cases)
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty original NativeTrainingCase objects required")
    checked_ids(tuple(case.case_id for case in cases), "unique contrast case IDs")
    if caches is not None and not isinstance(caches, Mapping):
        raise TypeError("Prefix caches must be a case-ID mapping")
    records = {row["case_id"]:row for row in preprocessing.metadata["training_cases"]}
    if len(cases) != len(records) or {case.case_id for case in cases} != set(records):
        raise ValueError("Contrast compiler requires the exact original B case inventory")
    for case in cases:
        case.validate()
        row = records[case.case_id]
        if (case.patient_id != row["patient_id"] or list(case.gene_ids) != row["gene_ids"]
                or list(case.image.support_ids) != row["support_ids"]
                or case.image.input_recipe_id != preprocessing.metadata["input_recipe_id"]
                or list(case.image.geometry_feature_names) != preprocessing.metadata["geometry_feature_names"]):
            raise ValueError("Original B patient/gene/support/recipe ancestry changed")
        for name in ("counts", "observed"):
            if tensor_identity(getattr(case,name))["sha256"] != row[name+"_sha256"]:
                raise ValueError("Original B count/mask ancestry changed")
        cache = None if caches is None else caches.get(case.case_id)
        if cache is None:
            image_hashes = {name:_immutable_input_digest(getattr(case.image,name))
                            for name in _IMAGE_FIELDS}
        else:
            model.encoder._validate_cache(case.image,cache)
            image_hashes = cache.metadata["input_sha256"]
        if image_hashes != row["image_sha256"]:
            raise ValueError("Original B image ancestry changed")
    return tuple(sorted(cases,key=lambda case:(case.patient_id,case.case_id)))


def _exclusions(cases, excluded_supports):
    if excluded_supports is None: excluded_supports = {}
    if not isinstance(excluded_supports, Mapping) or not set(excluded_supports) <= {c.case_id for c in cases}:
        raise ValueError("Declared exclusions must address original B cases only")
    result = {}
    for case in cases:
        ids = excluded_supports.get(case.case_id, ())
        if type(ids) not in (tuple,list):
            raise ValueError("Excluded supports must be ordered original support IDs")
        ids = checked_ids(ids,"excluded support IDs") if ids else ()
        if not set(ids) <= set(case.image.support_ids):
            raise ValueError("Excluded support is absent from its original B case")
        # Canonical original-support order removes caller ordering ambiguity.
        result[case.case_id] = [x for x in case.image.support_ids if x in set(ids)]
    return result


def _aligned(case, preprocessing, exclusions):
    y, observed = align_case(case,preprocessing)
    keep = torch.tensor([s not in set(exclusions[case.case_id]) for s in case.image.support_ids],dtype=torch.bool)
    return y, observed & keep[:,None]


def _probe(model, case, caches, dimension):
    z = model.probe(case.image,prefix_cache=None if caches is None else caches.get(case.case_id))
    if (not isinstance(z,torch.Tensor) or z.dtype != torch.float64
            or tuple(z.shape) != (case.image.n_supports,dimension)
            or not bool(torch.isfinite(z).all())):
        raise ValueError("Probe must expose finite device64[N,D] joint contrasts")
    return z


def compile_contrast_moments(model,cases,preprocessing,caches=None,*,deadline=math.inf,
                             excluded_supports=None):
    """Two no-grad passes, exact original ancestry, optional declared deletion.

    Exclusions change only effective observed sets AFTER checking original B
    inputs; all B patient IDs, including now-unavailable patients, are retained.
    """
    started=time.monotonic(); deadline_check(deadline)
    cases=_boundary(model,cases,preprocessing,caches)
    exclusions=_exclusions(cases,excluded_supports)
    versions=_versions(model); model_id=model.prediction_identity()
    patients=tuple(sorted({case.patient_id for case in cases})); lookup={x:i for i,x in enumerate(patients)}
    p,g,d=len(patients),len(preprocessing.gene_ids),model.config.dimension
    n=torch.zeros((p,g),dtype=torch.int64)
    za=torch.zeros((p,g,d),dtype=torch.float64); zs=torch.zeros_like(za)
    ya=torch.zeros((p,g),dtype=torch.float64); ys=torch.zeros_like(ya)
    zmin=torch.full_like(za,math.inf); zmax=torch.full_like(za,-math.inf)
    ymin=torch.full_like(ya,math.inf); ymax=torch.full_like(ya,-math.inf)
    costs=dict(passes_started=0,passes_completed=0,probe_case_forwards=0,
        probe_support_forwards=0,probe_cpu_bridge_bytes=0,observed_center_coordinates=0,
        gram_outer_product_coordinates=0,cross_product_coordinates=0,
        original_ancestry_cases=len(cases),
        original_count_mask_hash_bytes=sum(c.counts.numel()*8+c.observed.numel() for c in cases),
        original_image_hash_bytes=sum(sum(getattr(c.image,x).numel()*getattr(c.image,x).element_size()
            for x in _IMAGE_FIELDS) for c in cases if caches is None or caches.get(c.case_id) is None))
    costs.update(original_case_validations=len(cases),target_alignment_calls=0)
    ancestry=[]; first={}
    try:
        costs["passes_started"]+=1
        for case in cases:
            deadline_check(deadline)
            if _versions(model)!=versions: raise ValueError("Model changed during contrast compilation")
            y,mask=_aligned(case,preprocessing,exclusions)
            costs["target_alignment_calls"]+=1
            with torch.no_grad(): z=_probe(model,case,caches,d).detach().to("cpu",copy=True)
            costs["probe_case_forwards"]+=1; costs["probe_support_forwards"]+=len(z)
            costs["probe_cpu_bridge_bytes"]+=z.numel()*8
            row=lookup[case.patient_id]
            record=dict(case_id=case.case_id,patient_id=case.patient_id,
                support_ids=list(case.image.support_ids),
                counts_sha256=tensor_identity(y)["sha256"],
                effective_observed_sha256=tensor_identity(mask)["sha256"],
                probe_sha256=tensor_identity(z)["sha256"])
            first[case.case_id]=record; ancestry.append(record)
            for gene in range(g):
                take=mask[:,gene]; number=int(take.sum())
                if not number: continue
                x,values=z[take],y[take,gene]  # gather missing entries BEFORE arithmetic
                if n[row,gene]==0: za[row,gene]=x[0]; ya[row,gene]=values[0]
                zs[row,gene]+=(x-za[row,gene]).sum(0)
                ys[row,gene]+=(values-ya[row,gene]).sum()
                zmin[row,gene]=torch.minimum(zmin[row,gene],x.amin(0))
                zmax[row,gene]=torch.maximum(zmax[row,gene],x.amax(0))
                ymin[row,gene]=torch.minimum(ymin[row,gene],values.amin())
                ymax[row,gene]=torch.maximum(ymax[row,gene],values.amax())
                n[row,gene]+=number
            del z,y,mask
        costs["passes_completed"]+=1
        den=n.clamp_min(1).to(torch.float64); zm=zs/den[:,:,None]; ym=ys/den
        gram=torch.zeros((p,g,d,d),dtype=torch.float64); cross=torch.zeros((p,g,d),dtype=torch.float64)
        costs["passes_started"]+=1
        for case in cases:
            deadline_check(deadline)
            if _versions(model)!=versions: raise ValueError("Model changed between contrast passes")
            y,mask=_aligned(case,preprocessing,exclusions)
            costs["target_alignment_calls"]+=1
            with torch.no_grad(): z=_probe(model,case,caches,d).detach().to("cpu",copy=True)
            costs["probe_case_forwards"]+=1; costs["probe_support_forwards"]+=len(z)
            costs["probe_cpu_bridge_bytes"]+=z.numel()*8
            old=first[case.case_id]
            if (tensor_identity(y)["sha256"]!=old["counts_sha256"]
                    or tensor_identity(mask)["sha256"]!=old["effective_observed_sha256"]
                    or tensor_identity(z)["sha256"]!=old["probe_sha256"]):
                raise ValueError("Contrast probe/target/membership changed between passes")
            row=lookup[case.patient_id]
            for gene in range(g):
                take=mask[:,gene]; number=int(take.sum())
                if n[row,gene]<2 or not number: continue
                x=(z[take]-za[row,gene])-zm[row,gene]
                values=(y[take,gene]-ya[row,gene])-ym[row,gene]
                x[:,zmin[row,gene]==zmax[row,gene]]=0.
                if ymin[row,gene]==ymax[row,gene]: values.zero_()
                gram[row,gene]+=x.transpose(0,1)@x
                cross[row,gene]+=(x*values[:,None]).sum(0)
                costs["observed_center_coordinates"]+=number*(d+1)
                costs["gram_outer_product_coordinates"]+=number*d*d
                costs["cross_product_coordinates"]+=number*d
            del z,y,mask
        costs["passes_completed"]+=1
        gram/=den[:,:,None,None]; cross/=den[:,:,None]
        # Fixed roundoff-only policy; no diagonal approximation or jitter.
        gram=.5*gram+.5*gram.transpose(-1,-2)
        deadline_check(deadline)
        if _versions(model)!=versions or model.prediction_identity()!=model_id:
            raise ValueError("Model changed during complete contrast compilation")
        values=(gram,cross,za+zm,ya+ym)
        if not all(bool(torch.isfinite(value).all()) for value in values):
            raise FloatingPointError("Unsupported centered native contrast magnitude")
        costs["resident_moment_tensor_bytes"]=sum(x.numel()*x.element_size() for x in
            (gram,cross,za+zm,ya+ym,n,n>=2,za,zm,ya,ym))
        costs["seconds"]=time.monotonic()-started
        metadata=dict(schema="virtualst.native_joint_operator.contrast_moments.v001",
            preprocessing_identity=preprocessing.identity,case_ancestry=ancestry,
            excluded_supports=exclusions,centering="first_observed_anchor_then_mean_offset",
            availability="n>=2; unavailable G/c exact zero; fixed original patient axis",
            constant_counts=((n>=2)&(ymin==ymax)).tolist(),
            constant_coordinates=((n>=2)[:,:,None]&(zmin==zmax)).tolist(),
            storage="RESIDENT_P_G_D_D_NOT_GENE_STREAMED",costs=costs)
        return ContrastMoments(*values,n,patients,preprocessing.gene_ids,model_id,metadata,
            stable_state=dict(z_anchor=za,z_offset_mean=zm,y_anchor=ya,y_offset_mean=ym),
            bound_model=model,model_versions=versions)
    except Exception as error:
        error.costs=dict(costs)
        raise


def contrast_vjp(moments,patient_id,z,counts,observed,gram_adjoint,cross_adjoint):
    """Pure Eq10 CPU64 value VJP; zero cross VALUE never masks its derivative."""
    if type(moments) is not ContrastMoments: raise TypeError("Exact ContrastMoments required")
    moments.validate()
    try: row=moments.patient_ids.index(patient_id)
    except ValueError as error: raise ValueError("Unknown contrast patient") from error
    g,d=len(moments.gene_ids),moments.dimension
    if not isinstance(z,torch.Tensor) or z.ndim!=2: raise ValueError("Probe [N,D] required")
    z=_owned(z,(len(z),d)); counts=_owned_observed(counts,observed,(len(z),g))
    observed=_owned(observed,(len(z),g),torch.bool)
    dg=_owned(gram_adjoint,(len(moments.patient_ids),g,d,d))
    dc=_owned(cross_adjoint,(len(moments.patient_ids),g,d))
    if bool((observed.sum(0)>moments._values["n"][row]).any()):
        raise ValueError("Case membership exceeds compiled patient observed sets")
    output=torch.zeros_like(z)
    with torch.no_grad():
        for gene in range(g):
            if not bool(moments._values["available"][row,gene]): continue
            take=observed[:,gene]
            if not bool(take.any()): continue
            x=(z[take]-moments._values["z_anchor"][row,gene])-moments._values["z_offset_mean"][row,gene]
            y=(counts[take,gene]-moments._values["y_anchor"][row,gene])-moments._values["y_offset_mean"][row,gene]
            symmetric=.5*dg[row,gene]+.5*dg[row,gene].transpose(0,1)
            output[take]+=(2*(x@symmetric)+y[:,None]*dc[row,gene])/moments._values["n"][row,gene]
    if not bool(torch.isfinite(output).all()): raise FloatingPointError("Nonfinite full contrast VJP")
    return output


def _owned_observed(counts,observed,shape):
    if (not isinstance(counts,torch.Tensor) or counts.device.type!="cpu" or counts.dtype!=torch.float64
            or tuple(counts.shape)!=shape or not isinstance(observed,torch.Tensor)
            or observed.device.type!="cpu" or observed.dtype!=torch.bool or tuple(observed.shape)!=shape
            or not bool(torch.isfinite(counts[observed]).all()) or bool((counts[observed]<0).any())):
        raise ValueError("Finite nonnegative observed CPU64 counts and bool mask required")
    return counts.detach().clone()


def reference_vjp(model,cases,preprocessing,moments,gram_adjoint,cross_adjoint,
                  caches=None,*,deadline=math.inf):
    """Replay and backward one current-state graph per original B case.

    A failure may leave partial gradients; the owning trainer must discard the
    incomplete accumulation, as it does for query-pass/transaction failure.
    """
    started=time.monotonic(); deadline_check(deadline)
    if not torch.is_grad_enabled(): raise RuntimeError("Reference VJP requires live autograd")
    if type(moments) is not ContrastMoments: raise TypeError("Exact ContrastMoments required")
    moments.validate()
    cases=_boundary(model,cases,preprocessing,caches)
    if (model.prediction_identity()!=moments.model_identity
            or _versions(model)!=moments._model_versions
            or moments.metadata["preprocessing_identity"]!=preprocessing.identity):
        raise ValueError("Reference VJP requires the exact compiled model/preprocessing state")
    before=_versions(model); records={x["case_id"]:x for x in moments.metadata["case_ancestry"]}
    exclusions=moments.metadata["excluded_supports"]
    costs=dict(probe_case_forwards=0,probe_case_backwards=0,probe_support_forwards=0,
        probe_cpu_bridge_bytes=0,gradient_bridge_bytes=0,observed_gram_vjp_coordinates=0,
        observed_cross_vjp_coordinates=0)
    try:
        for case in cases:
            deadline_check(deadline)
            if _versions(model)!=before: raise ValueError("Model changed during reference VJP")
            y,mask=_aligned(case,preprocessing,exclusions)
            z=_probe(model,case,caches,moments.dimension)
            costs["probe_case_forwards"]+=1; costs["probe_support_forwards"]+=len(z)
            if not z.requires_grad: raise RuntimeError("Reference probe graph was detached")
            cpu=z.detach().to("cpu",copy=True); costs["probe_cpu_bridge_bytes"]+=cpu.numel()*8
            row=records[case.case_id]
            if (tensor_identity(cpu)["sha256"]!=row["probe_sha256"]
                    or tensor_identity(y)["sha256"]!=row["counts_sha256"]
                    or tensor_identity(mask)["sha256"]!=row["effective_observed_sha256"]):
                raise ValueError("Reference replay differs from compiled probe/target/membership")
            gradient=contrast_vjp(moments,case.patient_id,cpu,y,mask,gram_adjoint,cross_adjoint)
            deadline_check(deadline)
            z.backward(gradient.to(device=z.device,dtype=z.dtype))
            costs["probe_case_backwards"]+=1; costs["gradient_bridge_bytes"]+=gradient.numel()*8
            valid=moments._values["available"][moments.patient_ids.index(case.patient_id)]
            entries=int(mask[:,valid].sum())
            costs["observed_gram_vjp_coordinates"]+=entries*moments.dimension**2
            costs["observed_cross_vjp_coordinates"]+=entries*moments.dimension
            del z,cpu,gradient,y,mask
        deadline_check(deadline)
        if _versions(model)!=before: raise ValueError("Model changed during reference backward")
        costs["seconds"]=time.monotonic()-started
        return dict(status="COMPLETE_CURRENT_STATE_REFERENCE_VJP",moments_identity=moments.identity,costs=costs)
    except Exception as error:
        error.costs=dict(costs)
        raise
