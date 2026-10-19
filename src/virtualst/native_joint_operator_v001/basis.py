"""Frozen full-3r B-image partition of unity and exact constant specialization."""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from .contracts import array_identity, clean_metadata, deadline_check, identity, owned_array
from .dictionary import _check_B_images
from .model import _model_check


BASIS_SCHEMA = "virtualst.native_joint_operator.basis.v001"
STD_FLOOR = 1e-8
_METADATA_KEYS = {"schema","dictionary_identity","model_identity","requested_anchors",
                  "actual_anchors","probe_width","std_floor","B_images",
                  "selected_anchor_ids","costs"}


class BasisState:
    def __init__(self,mean,scale,anchors,metadata):
        self._mean = owned_array(mean,ndim=1)
        self._scale = owned_array(scale,shape=self._mean.shape)
        self._anchors = owned_array(anchors,ndim=2)
        if (not 3<=self.dimension<=192 or self.dimension%3 or not 1<=self.K<=65536
                or self._anchors.shape[1]!=self.dimension or (self._scale<STD_FLOOR).any()):
            raise ValueError("Finite positive-scale [D]/[K,D] H-basis required")
        metadata = clean_metadata(metadata)
        if (set(metadata)!=_METADATA_KEYS or metadata["schema"]!=BASIS_SCHEMA
                or type(metadata["requested_anchors"]) is not int
                or not self.K<=metadata["requested_anchors"]<=65536
                or metadata["actual_anchors"]!=self.K or metadata["probe_width"]!=self.dimension
                or metadata["std_floor"]!=STD_FLOOR):
            raise ValueError("Exact declared B-only basis recipe and axes required")
        for key in ("dictionary_identity","model_identity"):
            value=metadata[key]
            if type(value) is not str or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Exact basis dictionary/model SHA256 required")
        if (type(metadata["B_images"]) is not list or not metadata["B_images"]
                or type(metadata["selected_anchor_ids"]) is not list
                or len(metadata["selected_anchor_ids"])!=(0 if metadata["requested_anchors"]==1 else self.K)
                or type(metadata["costs"]) is not dict):
            raise ValueError("B-image and selected-anchor provenance required")
        # Explicit scalar fields/hashes only; images and supervision cannot hide here.
        case_ids=[]
        for row in metadata["B_images"]:
            if (type(row) is not dict or set(row)!={"case_id","patient_id","support_ids","image_sha256"}
                    or type(row["case_id"]) is not str or not row["case_id"]
                    or type(row["patient_id"]) is not str or not row["patient_id"]
                    or type(row["support_ids"]) is not list or not row["support_ids"]
                    or any(type(x) is not str or not x for x in row["support_ids"])
                    or type(row["image_sha256"]) is not dict
                    or set(row["image_sha256"])!={"local_views","context_views","native_weights","token_positions","geometry"}):
                raise ValueError("Lawful explicit B image ID/hash provenance required")
            if any(type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x)
                   for x in row["image_sha256"].values()):
                raise ValueError("B images retain hashes only")
            case_ids.append(row["case_id"])
        if len(set(case_ids))!=len(case_ids): raise ValueError("Unique B image cases required")
        valid_supports={(row["patient_id"],row["case_id"],support)
                        for row in metadata["B_images"] for support in row["support_ids"]}
        chosen=[]
        for row in metadata["selected_anchor_ids"]:
            if (type(row) is not dict or set(row)!={"patient_id","case_id","support_id"}
                    or (row["patient_id"],row["case_id"],row["support_id"]) not in valid_supports):
                raise ValueError("Basis anchors must come from declared B supports")
            chosen.append(tuple(row[key] for key in ("patient_id","case_id","support_id")))
        if len(set(chosen))!=len(chosen): raise ValueError("Distinct selected anchor IDs required")
        if any(type(value) not in (int,float) or not math.isfinite(value) or value<0
               for value in metadata["costs"].values()):
            raise ValueError("Basis costs must be finite nonnegative work counters")
        if self.K==1 and (np.any(self._mean) or np.any(self._scale!=1) or np.any(self._anchors)):
            # A reduced one-anchor fit may retain its actual standardization.
            if metadata["requested_anchors"]==1:
                raise ValueError("Constant K1 recipe uses canonical zero/one state")
        self._metadata_json=json.dumps(metadata,sort_keys=True)
        self._identity=self._compute_identity()

    @property
    def mean(self): return self._mean.copy()
    @property
    def scale(self): return self._scale.copy()
    @property
    def anchors(self): return self._anchors.copy()
    @property
    def metadata(self): return json.loads(self._metadata_json)
    @property
    def K(self): return self._anchors.shape[0]
    @property
    def dimension(self): return self._mean.shape[0]
    @property
    def identity(self):
        self.validate()
        return self._identity

    def _compute_identity(self):
        return identity(dict(mean=array_identity(self._mean),scale=array_identity(self._scale),
            anchors=array_identity(self._anchors),metadata=self.metadata))

    def validate(self):
        if self._identity!=self._compute_identity(): raise ValueError("Frozen basis was mutated")
        return self

    def copy(self): return BasisState(self._mean,self._scale,self._anchors,self.metadata)


def basis_values(state,u):
    if type(state) is not BasisState: raise TypeError("Exact frozen BasisState required")
    state.validate()
    u=np.asarray(u,dtype=np.float64)
    if u.ndim!=2 or u.shape[1]!=state.dimension or not np.isfinite(u).all():
        raise ValueError("Finite H-only [N,3r] basis input required")
    if state.K==1: return np.ones((len(u),1),dtype=np.float64)
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        standardized=(u-state._mean)/state._scale
        distances=np.sum((standardized[:,None,:]-state._anchors[None,:,:])**2,axis=2)/state.dimension
        logits=-distances
        logits-=logits.max(axis=1,keepdims=True)
        values=np.exp(logits)
        values/=values.sum(axis=1,keepdims=True)
    if not np.isfinite(values).all(): raise FloatingPointError("Nonfinite morphology basis")
    return np.ascontiguousarray(values)


def fit_h_basis(model,B_images,*,anchors,deadline=math.inf,caches=None):
    started=time.monotonic(); deadline_check(deadline)
    if type(anchors) is not int or not 1<=anchors<=65536:
        raise ValueError("Prospective bounded positive anchor count required")
    compiled=_model_check(model); versions=model._versions()
    images=_check_B_images(model,B_images,caches)
    D=model.config.dimension
    records={row["case_id"]:row for row in model.preprocessing.metadata["training_cases"]}
    provenance=[{key:records[batch.case_id][key] for key in
                 ("case_id","patient_id","support_ids","image_sha256")} for batch in images]
    costs=dict(probe_case_forwards=0,probe_support_forwards=0,probe_cpu_bridge_bytes=0,
               standardization_coordinates=0,anchor_distance_coordinates=0,
               original_ancestry_cases=len(images),
               ancestry_image_hash_bytes=sum(sum(getattr(batch,name).numel()*getattr(batch,name).element_size()
                  for name in ("local_views","context_views","native_weights","token_positions","geometry"))
                  for batch in images if caches is None or caches.get(batch.case_id) is None))
    mean=np.zeros(D); scale=np.ones(D); selected=[]; anchor_values=np.zeros((1,D))
    if anchors>1:
        rows=[]
        with torch.no_grad():
            for batch in images:
                deadline_check(deadline)
                zeta=model.probe(batch,prefix_cache=None if caches is None else caches.get(batch.case_id))
                u=zeta.detach().cpu().numpy().copy()
                if u.shape!=(batch.n_supports,D) or not np.isfinite(u).all():
                    raise ValueError("Final B probe must expose finite full bounded 3r coordinates")
                rows.extend(((batch.patient_id,batch.case_id,support),u[index])
                            for index,support in enumerate(batch.support_ids))
                costs["probe_case_forwards"]+=1
                costs["probe_support_forwards"]+=batch.n_supports
                costs["probe_cpu_bridge_bytes"]+=u.nbytes
        rows.sort(key=lambda item:item[0])
        X=np.stack([row[1] for row in rows]); offset=X-X[0]
        offset_mean=offset.mean(axis=0); mean=X[0]+offset_mean
        centered=offset-offset_mean
        centered[:,np.all(X==X[0],axis=0)]=0.
        scale=np.maximum(np.sqrt(np.mean(centered**2,axis=0)),STD_FLOOR)
        Z=(X-mean)/scale
        if not np.isfinite(Z).all(): raise FloatingPointError("Unsupported B basis scale")
        costs["standardization_coordinates"]=int(X.size)
        chosen=[0]; minimum=np.sum((Z-Z[0])**2,axis=1)
        costs["anchor_distance_coordinates"]+=int(Z.size)
        for _ in range(1,min(anchors,len(Z))):
            deadline_check(deadline)
            # Rows are already stable-ID ordered; argmax resolves ties that way.
            candidate=int(np.argmax(minimum))
            if minimum[candidate]==0: break
            chosen.append(candidate)
            minimum=np.minimum(minimum,np.sum((Z-Z[candidate])**2,axis=1))
            costs["anchor_distance_coordinates"]+=int(Z.size)
        anchor_values=Z[chosen].copy()
        selected=[dict(patient_id=rows[i][0][0],case_id=rows[i][0][1],support_id=rows[i][0][2]) for i in chosen]
    deadline_check(deadline)
    if versions!=model._versions() or compiled.identity!=model.compiled_state.identity:
        raise ValueError("Dictionary changed during B-only basis fitting")
    costs["seconds"]=time.monotonic()-started
    for key,value in costs.items(): model._charge("joint_basis_"+key,value)
    return BasisState(mean,scale,anchor_values,
        dict(schema=BASIS_SCHEMA,dictionary_identity=compiled.identity,
             model_identity=compiled.model_identity,requested_anchors=anchors,
             actual_anchors=len(anchor_values),probe_width=D,std_floor=STD_FLOOR,
             B_images=provenance,selected_anchor_ids=selected,costs=costs))
