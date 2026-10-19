"""B-only fixed dictionary scenarios; deletion is a sensitivity computation."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import math
import time

import numpy as np
import torch

from virtualst.native_query_v001.encoder import _digest as _input_digest
from virtualst.native_relation_v002.model import NativeRelationModel
from virtualst.native_relation_v002.preprocessing import align_case
from .contracts import (NativeTrainingCase, array_identity, checked_ids,
                        clean_metadata, deadline_check, identity, owned_array)


class ScenarioBank:
    """Owned temporary calibration bank. No raw B values are retained."""
    def __init__(self, codes, available, scenario_ids, reference_ids, gene_ids,
                 model_identity, canonical_identity, metadata):
        self.scenario_ids = checked_ids(scenario_ids, "scenario IDs")
        self.reference_ids = checked_ids(reference_ids, "reference IDs") if reference_ids else ()
        self.gene_ids = checked_ids(gene_ids, "scenario genes")
        s, p, g = len(self.scenario_ids), len(self.reference_ids), len(self.gene_ids)
        self._codes = owned_array(codes, ndim=4)
        if (self.scenario_ids[0] != "canonical" or self._codes.shape[:3] != (s,p,g)
                or not 1 <= self._codes.shape[3] <= 4096):
            raise ValueError("Declared canonical [S,P,G,R] bank required")
        self._available = owned_array(available, dtype=np.bool_, shape=(s,p,g))
        if np.any(self._codes[~self._available] != 0):
            raise ValueError("Unavailable reference/gene codes must be exact zero")
        for digest in (model_identity,canonical_identity):
            if type(digest) is not str or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Exact model/canonical SHA256 identities required")
        self.model_identity, self.canonical_identity = model_identity, canonical_identity
        self._metadata_json = json.dumps(clean_metadata(metadata), sort_keys=True)
        self._identity = self._compute_identity()

    @property
    def codes(self): return self._codes.copy()
    @property
    def available(self): return self._available.copy()
    @property
    def metadata(self): return json.loads(self._metadata_json)
    @property
    def identity(self):
        self.validate()
        return self._identity

    def _compute_identity(self):
        return identity(dict(scenarios=self.scenario_ids,references=self.reference_ids,
            genes=self.gene_ids,model_identity=self.model_identity,
            canonical_identity=self.canonical_identity,metadata=self.metadata,
            codes=array_identity(self._codes),available=array_identity(self._available)))

    def validate(self):
        if self._identity != self._compute_identity():
            raise ValueError("Scenario state was mutated")
        return self


def _model_check(model):
    if type(model) is not NativeRelationModel:
        raise TypeError("Exact immutable native_relation_v002 model required")
    # The immutable base loader reconstructs these flags from adapt_late. They
    # are absent from its tensor-version and prediction hashes, yet changing
    # them can change binary64 compiled codes without changing any weight.
    selected={id(parameter) for parameter in model.image_parameters()}
    for name,parameter in model.named_parameters():
        expected=(model.encoder.adapt_late and id(parameter) in selected
                  if name.startswith("encoder.") else True)
        if parameter.requires_grad!=expected:
            raise ValueError("Dictionary execution flags differ from the reconstructible base recipe")
    model._check_compiled()
    state = model.compiled_state
    if state.model_identity != model.prediction_identity():
        raise ValueError("Installed dictionary and current prediction state disagree")
    return state


def _array_sha(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _check_B_images(model, images, caches=None):
    """Check original five-input ancestry without accepting changed compilers."""
    images = tuple(images)
    metadata = model.preprocessing.metadata
    records = {row["case_id"]: row for row in metadata["training_cases"]}
    if len(images)!=len(records) or {x.case_id for x in images}!=set(records):
        raise ValueError("Exact B image case inventory required")
    if caches is not None and not isinstance(caches,Mapping):
        raise TypeError("B prefix caches must be a case_id mapping")
    for batch in images:
        from .contracts import NativeHOnlyBatch
        if not isinstance(batch,NativeHOnlyBatch):
            raise TypeError("B image input must be H-only")
        record = records[batch.case_id]
        if (batch.patient_id!=record["patient_id"] or list(batch.support_ids)!=record["support_ids"]
                or batch.input_recipe_id!=model.input_recipe_id
                or batch.geometry_feature_names!=model.geometry_feature_names):
            raise ValueError("Original B patient/support/recipe ancestry changed")
        cache = None if caches is None else caches.get(batch.case_id)
        if cache is not None:
            model.encoder._validate_cache(batch,cache)
            hashes = cache.metadata["input_sha256"]
        else:
            batch.validate()
            hashes = {name:_input_digest(getattr(batch,name)) for name in
                ("local_views","context_views","native_weights","token_positions","geometry")}
        if hashes!=record["image_sha256"]:
            raise ValueError("Original B image/geometry ancestry changed")
    return tuple(sorted(images,key=lambda batch:(batch.patient_id,batch.case_id)))


def _check_B_cases(model,cases,caches=None):
    cases = tuple(cases)
    if not cases or any(not isinstance(case,NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty original B training cases required")
    _check_B_images(model,[case.image for case in cases],caches)
    records = {row["case_id"]:row for row in model.preprocessing.metadata["training_cases"]}
    for case in cases:
        case.validate()
        record = records[case.case_id]
        if (list(case.gene_ids)!=record["gene_ids"]
                or _array_sha(case.counts)!=record["counts_sha256"]
                or _array_sha(case.observed)!=record["observed_sha256"]):
            raise ValueError("Original full-assay B count/mask ancestry changed")
    return tuple(sorted(cases,key=lambda case:(case.patient_id,case.case_id)))


def _stable_moments(x,y,mask):
    """Fresh observed-set anchoring, never subtract total and block moments."""
    g,l = y.shape[1],x.shape[1]
    a,v,C = (np.zeros((1,g,l),dtype=np.float64) for _ in range(3))
    n = mask.sum(axis=0)
    for gene in range(g):
        take = mask[:,gene]
        if not n[gene]: continue
        xx,yy = x[take],y[take,gene]
        dx,dy = xx-xx[0],yy-yy[0]
        mx,my = dx.mean(axis=0),dy.mean()
        a[0,gene] = xx[0]+mx
        if n[gene]<2: continue
        cx,cy = dx-mx,dy-my
        cx[:,np.all(xx==xx[0],axis=0)] = 0.
        if np.all(yy==yy[0]): cy.fill(0.)
        v[0,gene] = np.mean(cx*cx,axis=0)
        C[0,gene] = np.mean(cx*cy[:,None],axis=0)
    if not all(np.isfinite(value).all() for value in (a,v,C)):
        raise FloatingPointError("Unsupported deletion moment magnitude")
    return a,v,C,(n>=2)[None,:]


def compile_scenarios(model,B_cases,block_manifest,*,deadline=math.inf,caches=None):
    """Canonical installed codes plus each predeclared single-patient deletion."""
    started = time.monotonic(); deadline_check(deadline)
    state = _model_check(model); versions = model._versions()
    cases = _check_B_cases(model,B_cases,caches)
    if type(block_manifest) is not dict or set(block_manifest)!={case.case_id for case in cases}:
        raise ValueError("Block manifest must map exactly all B case IDs")
    manifest = {}
    for case in cases:
        labels = block_manifest[case.case_id]
        if (type(labels) not in (list,tuple) or len(labels)!=case.image.n_supports
                or any(type(label) is not str or not label or len(label)>512 for label in labels)):
            raise ValueError("Ordered nonempty block IDs must match native supports")
        manifest[case.case_id] = list(labels)
    costs = dict(probe_case_forwards=0,probe_support_forwards=0,probe_cpu_bridge_bytes=0,
                 deletion_compilations=0,stable_moment_observed_entries=0,
                 stable_moment_probe_coordinates=0,original_ancestry_cases=len(cases),
                 ancestry_count_mask_bytes=sum(case.counts.numel()*case.counts.element_size()
                    +case.observed.numel()*case.observed.element_size() for case in cases),
                 ancestry_image_hash_bytes=sum(sum(getattr(case.image,name).numel()*getattr(case.image,name).element_size()
                    for name in ("local_views","context_views","native_weights","token_positions","geometry"))
                    for case in cases if caches is None or caches.get(case.case_id) is None))
    canonical = state.codes.numpy(); available = state.available.numpy()
    codes,availability,scenario_ids = [canonical],[available],["canonical"]
    preprocessing = model.preprocessing
    probes = {}
    with torch.no_grad():
        # One B probe per case at fixed theta; its actual storage/work is charged.
        if state.patient_ids:
            for case in cases:
                deadline_check(deadline)
                zeta = model.probe(case.image,prefix_cache=None if caches is None else caches.get(case.case_id))
                probes[case.case_id] = zeta.detach().cpu().numpy().copy()
                costs["probe_case_forwards"] += 1
                costs["probe_support_forwards"] += case.image.n_supports
                costs["probe_cpu_bridge_bytes"] += probes[case.case_id].nbytes
            for p,patient in enumerate(state.patient_ids):
                own = [case for case in cases if case.patient_id==patient]
                blocks = sorted({block for case in own for block in manifest[case.case_id]})
                x = np.concatenate([probes[case.case_id] for case in own])
                aligned = [align_case(case,preprocessing) for case in own]
                y = np.concatenate([item[0].numpy() for item in aligned])
                mask = np.concatenate([item[1].numpy() for item in aligned])
                labels = np.concatenate([np.asarray(manifest[case.case_id],dtype=object) for case in own])
                for block in blocks:
                    deadline_check(deadline)
                    keep = labels!=block
                    a,v,C,ok = _stable_moments(x[keep],y[keep],mask[keep])
                    tensor = [torch.from_numpy(value.copy()).to(model.encoder.compute_device) for value in (a,v,C,ok)]
                    deleted = model.codes_from_moments(*tensor).detach().cpu().numpy()[0]
                    value,valid = canonical.copy(),available.copy()
                    value[p],valid[p] = deleted,ok[0]
                    codes.append(value); availability.append(valid)
                    scenario_ids.append("delete:"+identity(dict(patient_id=patient,block_id=block)))
                    costs["deletion_compilations"] += 1
                    costs["stable_moment_observed_entries"] += int(mask[keep].sum())
                    costs["stable_moment_probe_coordinates"] += int(mask[keep].sum())*x.shape[1]
    deadline_check(deadline)
    if versions!=model._versions() or model.compiled_state.identity!=state.identity:
        raise ValueError("Dictionary state changed during scenario compilation")
    costs["seconds"] = time.monotonic()-started
    for key,value in costs.items(): model._charge("envelope_scenarios_"+key,value)
    return ScenarioBank(np.stack(codes),np.stack(availability),scenario_ids,state.patient_ids,
        state.gene_ids,state.model_identity,state.identity,
        dict(schema="virtualst.native_envelope.scenarios.v001",dictionary_identity=state.identity,
             B_case_ids=[case.case_id for case in cases],block_manifest=manifest,
             interpretation="fixed-theta single-reference sensitivity; original B training ancestry remains",
             centering="new_observed_set_first_anchor_then_offset_mean",costs=costs))
