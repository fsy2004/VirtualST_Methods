"""Exact-class H-only native envelope over the frozen PMRI v002 dictionary."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from virtualst.native_relation_v002.model import MODEL_SCHEMA, LEARNING_RECIPE
from virtualst.native_relation_v002.persistence import _source_pins as _base_source_pins
from .basis import BasisState, basis_values
from .contracts import (MIXTURE_RECIPE, NativeHOnlyBatch, array_identity, checked_ids,
                        clean_metadata, coefficient_array, deadline_check, identity,
                        mix_native)
from .dictionary import ScenarioBank, _model_check


SCHEMA="virtualst.native_envelope.h_only.v001"
_NEW_SOURCES={"__init__.py","contracts.py","training.py","risk.py","certificate.py",
              "basis.py","dictionary.py","model.py","persistence.py"}
_PROVENANCE_KEYS={"mode","B_patient_ids","C_patient_ids","B_case_ids","C_case_ids",
                  "calibration_receipt_id"}
_ARCHITECTURE_KEYS={"schema","mixture_recipe","base_schema","base_learning_recipe",
                    "base_prediction_identity","canonical_identity","gene_ids","reference_ids",
                    "input_recipe_id","basis","coefficients","provenance","source_pins"}


def _sha(value):
    if type(value) is not str or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Explicit lowercase SHA256 required")
    return value


def _expected_source_paths():
    relation={"__init__.py","contracts.py","model.py","preprocessing.py","relations.py","training.py","persistence.py"}
    query=(relation-{"relations.py"})|{"encoder.py","losses.py"}
    return ({"src/virtualst/__init__.py"}
            | {"src/virtualst/native_query_v001/"+name for name in query}
            | {"src/virtualst/native_relation_v001/"+name for name in relation}
            | {"src/virtualst/native_relation_v002/"+name for name in relation}
            | {"src/virtualst/native_envelope_v001/"+name for name in _NEW_SOURCES})


def _source_pins():
    """One source authority: exact frozen23 plus NEW9, no factory invocation."""
    from hashlib import sha256
    package=Path(__file__).absolute().parent
    names={path.relative_to(package).as_posix() for path in package.rglob("*.py")}
    if names!=_NEW_SOURCES: raise ValueError("Settled exact nine-file envelope source closure required")
    pins=_base_source_pins()
    for name in sorted(names):
        path=package/name
        if path.is_symlink(): raise ValueError("Plain envelope source files required")
        payload=path.read_bytes()
        if len(payload)>16*1024**2: raise ValueError("Bounded envelope source required")
        pins["src/virtualst/native_envelope_v001/"+name]=dict(bytes=len(payload),sha256=sha256(payload).hexdigest())
    if set(pins)!=_expected_source_paths(): raise ValueError("Exact32 source closure required")
    return pins


def _provenance(value):
    value=clean_metadata(value)
    if set(value)!=_PROVENANCE_KEYS:
        raise ValueError("Exact envelope ID/receipt provenance whitelist required")
    if value["mode"] not in ("REFERENCE_ENVELOPE","DIRECT_LOW_PATIENT_MODE","DIRECT_NO_CALIBRATION_MODE"):
        raise ValueError("Declared complete envelope/direct mode required")
    for name in ("B_patient_ids","C_patient_ids","B_case_ids","C_case_ids"):
        if type(value[name]) is not list: raise ValueError("Ordered plain provenance ID lists required")
        if value[name]: checked_ids(value[name],name)
    if (not value["B_patient_ids"] or not value["B_case_ids"]
            or set(value["B_patient_ids"])&set(value["C_patient_ids"])
            or set(value["B_case_ids"])&set(value["C_case_ids"])
            or type(value["calibration_receipt_id"]) is not str
            or not value["calibration_receipt_id"] or len(value["calibration_receipt_id"])>512):
        raise ValueError("Disjoint B/C ID ancestry and nonempty audit receipt ID required")
    return value


def _checked_architecture(architecture):
    """Pure bounded architecture preflight; no model, factory or source reads."""
    value=clean_metadata(architecture)
    if (set(value)!=_ARCHITECTURE_KEYS or value["schema"]!=SCHEMA
            or value["mixture_recipe"]!=MIXTURE_RECIPE
            or value["base_schema"]!=MODEL_SCHEMA or value["base_learning_recipe"]!=LEARNING_RECIPE):
        raise ValueError("Exact envelope schema/base/mixture recipe required")
    for key in ("base_prediction_identity","canonical_identity"): _sha(value[key])
    for key in ("gene_ids","reference_ids"):
        if type(value[key]) is not list: raise ValueError("Plain ordered saved axes required")
        if value[key]: checked_ids(value[key],key)
    if not value["gene_ids"] or type(value["input_recipe_id"]) is not str or not value["input_recipe_id"]:
        raise ValueError("Nonempty native gene and input recipe axes required")
    basis=value["basis"]
    if (type(basis) is not dict or set(basis)!={"K","dimension","metadata","identity"}
            or type(basis["K"]) is not int or not 1<=basis["K"]<=65536
            or type(basis["dimension"]) is not int or not 1<=basis["dimension"]<=2048):
        raise ValueError("Exact finite basis architecture required")
    _sha(basis["identity"])
    if (type(basis["metadata"]) is not dict
            or basis["metadata"].get("dictionary_identity")!=value["canonical_identity"]
            or basis["metadata"].get("model_identity")!=value["base_prediction_identity"]
            or basis["metadata"].get("actual_anchors")!=basis["K"]
            or basis["metadata"].get("probe_width")!=basis["dimension"]):
        raise ValueError("Basis must bind this exact canonical dictionary/model")
    coef=value["coefficients"]
    if (type(coef) is not dict or set(coef)!={"shape","dtype","sha256"}
            or coef["shape"]!=[basis["K"],len(value["reference_ids"]),len(value["gene_ids"])]
            or coef["dtype"]!="float64"):
        raise ValueError("Exact coefficient [K,P,G] architecture required")
    _sha(coef["sha256"])
    value["provenance"]=_provenance(value["provenance"])
    prov=value["provenance"]
    if value["reference_ids"] and value["reference_ids"]!=prov["B_patient_ids"]:
        raise ValueError("Compiled reference axis must equal B provenance")
    if prov["mode"]=="REFERENCE_ENVELOPE" and (len(value["reference_ids"])<2 or not prov["C_patient_ids"]):
        raise ValueError("Complete reference envelope requires B>=2 and excluded C")
    if prov["mode"]=="DIRECT_LOW_PATIENT_MODE" and (value["reference_ids"] or len(prov["B_patient_ids"])>=3 or prov["C_patient_ids"]):
        raise ValueError("Low-patient direct mode must have empty references/C and fewer than3 F patients")
    pins=value["source_pins"]
    if type(pins) is not dict or set(pins)!=_expected_source_paths():
        raise ValueError("Exact32 bound source files required")
    for record in pins.values():
        if (type(record) is not dict or set(record)!={"bytes","sha256"}
                or type(record["bytes"]) is not int or not 0<=record["bytes"]<=16*1024**2):
            raise ValueError("Bounded source byte/hash records required")
        _sha(record["sha256"])
    return value


def architecture_state_spec(architecture):
    architecture=_checked_architecture(architecture)
    b=architecture["basis"]
    return {"coefficients":dict(shape=architecture["coefficients"]["shape"],dtype="float64"),
            "basis.mean":dict(shape=[b["dimension"]],dtype="float64"),
            "basis.scale":dict(shape=[b["dimension"]],dtype="float64"),
            "basis.anchors":dict(shape=[b["K"],b["dimension"]],dtype="float64")}


def prediction_identity_from_state(architecture,coefficients,basis):
    architecture=_checked_architecture(architecture)
    if type(basis) is not BasisState: raise TypeError("Exact BasisState required")
    k,p,g=architecture["coefficients"]["shape"]
    coef=coefficient_array(coefficients,k,p,g)
    if (array_identity(coef)!=architecture["coefficients"]
            or basis.identity!=architecture["basis"]["identity"]
            or basis.metadata!=architecture["basis"]["metadata"]
            or basis.K!=k or basis.dimension!=architecture["basis"]["dimension"]):
        raise ValueError("Coefficient/basis payload does not match saved joint architecture")
    return identity(dict(architecture=architecture,coefficients=array_identity(coef),basis_identity=basis.identity))


def _cost_delta(before,after):
    return {key:value-before.get(key,0) for key,value in after.items()
            if type(value) in (int,float) and value!=before.get(key,0)}


def _prediction_state_bytes(model):
    head_bytes=sum(value.numel()*value.element_size() for name,value in model.state_dict().items()
                   if not name.startswith("encoder."))
    image_bytes=sum(value.numel()*value.element_size() for value in model.encoder.selected_state_dict().values())
    state=model._compiled_state
    return head_bytes+image_bytes+state._codes.numel()*state._codes.element_size()+state._available.numel()*state._available.element_size()


def _read_branches(model,encoded,codes,*,active=None,deadline=math.inf):
    """Complete means, sharing null state; zero codes are exact direct branches."""
    direct=model.direct_mean(encoded)
    s,p,g,r=codes.shape
    n=len(direct)
    values=direct.detach().cpu().numpy()
    branches=np.broadcast_to(values,(s,p,n,g)).copy()
    if active is None: active=np.ones((p,g),dtype=np.bool_)
    nonzero=np.any(codes!=0,axis=3)
    needed=np.any(nonzero&active[None,:,:],axis=2)
    costs=dict(conditional_reads=0,null_reads=0,readout_conditional_calls=0,
               readout_null_calls=0,conditional_gene_supports=0,null_gene_supports=0,
               dense_key_projection_rows=0,dense_value_projection_rows=0,
               cpu_bridge_bytes=int(values.nbytes),code_bridge_bytes=0,
               reused_branches=0,exact_null_branches=int((~needed).sum()))
    if model.config.mode=="direct" or not np.any(needed): return values,branches,costs
    # Preserve the full-G linear/attention batch shapes used by the frozen base
    # and calibration. Pruning a gene subset can change its rounded GEMM value;
    # strict saved-float certification must see the same branch at deployment.
    # A reference with zero effective weight for every gene is still skipped.
    union=np.arange(g)
    device=encoded.ellD.device
    union_t=torch.as_tensor(union,dtype=torch.int64,device=device)
    if model.config.mode=="query":
        null=model.relation_read(encoded.h0.index_select(1,union_t),*model._read_args(encoded))
        costs["null_reads"]+=1
        costs["dense_key_projection_rows"]+=n*encoded.tokens.shape[1]
        costs["dense_value_projection_rows"]+=n*encoded.tokens.shape[1]
    else:
        features=torch.cat((encoded.hD,encoded.zeta[:,None,:].expand(-1,g,-1)),dim=-1)
        selected=features.index_select(1,union_t)
        zeros=selected.new_zeros((n,len(union),r))
        null=model.readout_adapter(torch.cat((selected,zeros),dim=-1))
        costs["readout_null_calls"]+=1
    costs["null_gene_supports"]=n*len(union)
    lookup={gene:index for index,gene in enumerate(union)}
    reused={}
    for scenario in range(s):
        for patient in range(p):
            deadline_check(deadline)
            if not needed[scenario,patient]: continue
            genes=union
            key=(patient,codes[scenario,patient].tobytes())
            if key in reused:
                branches[scenario,patient]=reused[key]
                costs["reused_branches"]+=1
                continue
            index=torch.as_tensor(genes,dtype=torch.int64,device=device)
            local_null=null.index_select(1,torch.as_tensor([lookup[x] for x in genes],dtype=torch.int64,device=device))
            code=torch.from_numpy(codes[scenario,patient,genes].copy()).to(device=device)
            costs["code_bridge_bytes"]+=code.numel()*code.element_size()
            if model.config.mode=="query":
                query=encoded.h0.index_select(1,index)+model.relation_projection(code)[None,:,:]
                conditioned=model.relation_read(query,*model._read_args(encoded))
                costs["conditional_reads"]+=1
                costs["dense_key_projection_rows"]+=n*encoded.tokens.shape[1]
                costs["dense_value_projection_rows"]+=n*encoded.tokens.shape[1]
            else:
                selected=features.index_select(1,index)
                conditioned=model.readout_adapter(torch.cat((selected,code[None,:,:].expand(n,-1,-1)),dim=-1))
                costs["readout_conditional_calls"]+=1
            delta=model.relation_readout(conditioned-local_null).squeeze(-1)
            branch=F.softplus(encoded.ellD.index_select(1,index)+delta).detach().cpu().numpy()
            branches[scenario,patient][:,genes]=branch
            costs["conditional_gene_supports"]+=n*len(genes)
            costs["cpu_bridge_bytes"]+=branch.nbytes
            reused[key]=branches[scenario,patient].copy()
    return values,branches,costs


def _forward_parts(model,H_batch,codes,basis,*,active=None,prefix_cache=None,deadline=math.inf):
    started=time.monotonic(); deadline_check(deadline)
    if not isinstance(H_batch,NativeHOnlyBatch): raise TypeError("Prediction input must be NativeHOnlyBatch")
    before=dict(model.costs); encoder_before=dict(model.encoder.costs)
    modes=[(module,module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            encoded=model.encode(H_batch,prefix_cache=prefix_cache)
            direct,branches,costs=_read_branches(model,encoded,codes,active=active,deadline=deadline)
            n=len(direct)
            if basis.K==1:
                pi=np.ones((n,1),dtype=np.float64)
                costs.update(basis_probe_calls=0,basis_distance_coordinates=0,basis_softmax_entries=0)
            else:
                zeta=encoded.zeta
                extra_probe=zeta is None
                if extra_probe: zeta=model._probe_from_state(encoded)
                u=zeta[:,:basis.dimension].detach().cpu().numpy().copy()
                pi=basis_values(basis,u)
                costs["cpu_bridge_bytes"]+=u.nbytes
                costs.update(basis_probe_calls=int(extra_probe),basis_distance_coordinates=n*basis.K*basis.dimension,
                             basis_softmax_entries=n*basis.K)
            # Every _ImageRead recomputes dense key/value projections, including
            # context self/summary reads. No prepared-KV speedup is asserted.
            read_count=2+int(basis.K>1 and encoded.zeta is None)+int(encoded.zeta is not None)
            costs["dense_key_projection_rows"]+=n*(2*197+read_count*196)
            costs["dense_value_projection_rows"]+=n*(2*197+read_count*196)
            costs["local_projection_rows"]=n*196
            costs["owned_branch_array_bytes"]=branches.nbytes
            costs["owned_basis_array_bytes"]=pi.nbytes
            costs["base_model_counters"]=_cost_delta(before,model.costs)
            costs["encoder_counters"]=_cost_delta(encoder_before,model.encoder.costs)
            costs.update({"base_"+key:value for key,value in costs["base_model_counters"].items()})
            costs.update({"encoder_"+key:value for key,value in costs["encoder_counters"].items()})
            costs["seconds"]=time.monotonic()-started
            deadline_check(deadline)
            return direct,branches,pi,costs
    finally:
        for module,mode in modes: module.training=mode
        model.encoder.eval()


def decompose_batch(model,H_batch,bank,basis,*,prefix_cache=None,deadline=math.inf):
    compiled=_model_check(model)
    if type(bank) is not ScenarioBank or type(basis) is not BasisState:
        raise TypeError("Exact ScenarioBank and BasisState required")
    bank.validate(); basis.validate()
    if (bank.canonical_identity!=compiled.identity or bank.model_identity!=compiled.model_identity
            or bank.reference_ids!=compiled.patient_ids or bank.gene_ids!=compiled.gene_ids
            or not np.array_equal(bank._codes[0],compiled.codes.numpy())
            or not np.array_equal(bank._available[0],compiled.available.numpy())
            or basis.metadata["dictionary_identity"]!=compiled.identity
            or basis.metadata["model_identity"]!=compiled.model_identity
            or basis.dimension!=model.config.probe_width):
        raise ValueError("Calibration decomposition requires identical frozen dictionary/basis axes")
    versions=model._versions()
    result=_forward_parts(model,H_batch,bank._codes,basis,prefix_cache=prefix_cache,deadline=deadline)
    if versions!=model._versions() or model.compiled_state.identity!=compiled.identity:
        raise ValueError("Dictionary changed during H-only decomposition")
    result[3]["identity_tensor_bytes"]=_prediction_state_bytes(model)
    result[3]["owned_bank_validation_bytes"]=bank._codes.nbytes+bank._available.nbytes
    return result


class NativeEnvelopePredictor:
    def __init__(self,base_model,basis,coefficients,*,provenance):
        compiled=_model_check(base_model)
        if type(basis) is not BasisState: raise TypeError("Exact frozen BasisState required")
        self._base=base_model; self._basis=basis.copy()
        self._coefficients=coefficient_array(coefficients,basis.K,len(compiled.patient_ids),len(compiled.gene_ids))
        metadata=basis.metadata
        prov=_provenance(provenance)
        B_images=metadata["B_images"]
        expected_images=[{key:row[key] for key in ("case_id","patient_id","support_ids","image_sha256")}
            for row in sorted(base_model.preprocessing.metadata["training_cases"],
                              key=lambda row:(row["patient_id"],row["case_id"]))]
        if (metadata["dictionary_identity"]!=compiled.identity
                or metadata["model_identity"]!=compiled.model_identity
                or basis.dimension!=base_model.config.probe_width
                or set(prov["B_case_ids"])!={row["case_id"] for row in B_images}
                or set(prov["B_patient_ids"])!={row["patient_id"] for row in B_images}
                or B_images!=expected_images
                or prov["B_patient_ids"]!=base_model.preprocessing.metadata["training_patient_ids"]):
            raise ValueError("B-only basis/provenance must bind exact current base dictionary")
        if prov["mode"]!="REFERENCE_ENVELOPE" and np.any(self._coefficients):
            raise ValueError("Declared direct modes require structural zero coefficients")
        architecture=dict(schema=SCHEMA,mixture_recipe=MIXTURE_RECIPE,
            base_schema=MODEL_SCHEMA,base_learning_recipe=LEARNING_RECIPE,
            base_prediction_identity=compiled.model_identity,canonical_identity=compiled.identity,
            gene_ids=list(compiled.gene_ids),reference_ids=list(compiled.patient_ids),
            input_recipe_id=base_model.input_recipe_id,
            basis=dict(K=basis.K,dimension=basis.dimension,metadata=metadata,identity=basis.identity),
            coefficients=array_identity(self._coefficients),provenance=prov,source_pins=_source_pins())
        architecture=_checked_architecture(architecture)
        self._architecture_json=json.dumps(architecture,sort_keys=True)
        self._identity=prediction_identity_from_state(architecture,self._coefficients,self._basis)
        self._base_versions=base_model._versions()
        self._costs={}

    @property
    def base_model(self): return self._base
    @property
    def coefficients(self): return self._coefficients.copy()
    @property
    def basis(self): return self._basis.copy()
    @property
    def gene_ids(self): return tuple(self.architecture()["gene_ids"])
    @property
    def reference_ids(self): return tuple(self.architecture()["reference_ids"])
    @property
    def provenance(self): return self.architecture()["provenance"]
    @property
    def costs(self): return json.loads(json.dumps(self._costs))

    def _check(self):
        compiled=_model_check(self._base)
        architecture=json.loads(self._architecture_json)
        if (self._base_versions!=self._base._versions()
                or compiled.identity!=architecture["canonical_identity"]
                or compiled.model_identity!=architecture["base_prediction_identity"]
                or _source_pins()!=architecture["source_pins"]
                or prediction_identity_from_state(architecture,self._coefficients,self._basis)!=self._identity):
            raise ValueError("Stale/mutated envelope base, canonical, basis, coefficients or source")
        return compiled,architecture

    def architecture(self):
        self._check()
        return json.loads(self._architecture_json)

    def prediction_identity(self):
        self._check()
        return self._identity

    def predict_mean(self,H_batch,*,gene_ids=None):
        compiled,architecture=self._check()
        requested=compiled.gene_ids if gene_ids is None else checked_ids(gene_ids,"requested genes")
        order={gene:index for index,gene in enumerate(compiled.gene_ids)}
        if any(gene not in order for gene in requested): raise ValueError("Unknown native gene query")
        active=np.any(self._coefficients!=0,axis=0)
        direct,branches,pi,costs=_forward_parts(self._base,H_batch,
            compiled.codes.numpy()[None,:,:,:],self._basis,active=active)
        result=mix_native(direct,branches[0],pi,self._coefficients)
        self._check()
        costs["mixture_coefficient_entries"]=int(self._coefficients.size)
        costs["mixture_weight_products"]=int(len(result)*self._coefficients.size) if np.any(active) else 0
        costs["joint_identity_state_checks"]=2
        costs["identity_tensor_bytes"]=2*_prediction_state_bytes(self._base)
        costs["source_bytes_read"]=2*sum(row["bytes"] for row in architecture["source_pins"].values())
        costs["prediction_calls"]=1
        for key,value in costs.items():
            if type(value) in (int,float): self._costs[key]=self._costs.get(key,0)+value
        self._costs["last_prediction"]=costs
        return torch.from_numpy(result[:,[order[gene] for gene in requested]].copy()).to(dtype=torch.float64,device="cpu")
