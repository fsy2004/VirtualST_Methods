"""Learn a deployable gate from native counts predicted with whole patient groups held out."""
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import nn

from tools.research_hub_20261016.virtual_he_profile import (
    fit_profiled_pair, profiled_payload, predictor_from_profiled_payload)
from tools.research_hub_20261016.virtual_he_spatial_gate import (
    spatial_columns, spatial_section, fit_spatial_gate, fit_balanced_gate, fit_arrival_gate,
    diagnose_arrival_alias)

ARRIVAL_GATE="arrival_kinetic_spatial"
POOL_GATES={"pool_strict_spatial","mobile_contact_spatial",ARRIVAL_GATE}
CONTACT_GATES={"contact_balanced_spatial","mobile_contact_spatial",ARRIVAL_GATE}
REGIONAL_GATES=CONTACT_GATES|POOL_GATES|{"compartment_balanced_spatial"}
BALANCED_GATES=REGIONAL_GATES|{"mass_balanced_spatial"}
SPATIAL_GATES=BALANCED_GATES|{"spatial_program_diversity"}

@dataclass
class FoldCore:
    model: nn.Module
    fitting_groups: tuple
    gene_ids: tuple
    source_id: str


def section_moments(group, context, mean, burst, counts, observed):
    """Sufficient statistics from observed entries in one held-out section."""
    if not (mean.shape == burst.shape == counts.shape == observed.shape):
        raise ValueError("Held section counts, predictions and observed entries must align")
    mask = observed.bool().to(mean.device)
    m, b = mean[mask].double(), burst[mask].double()
    residual = counts.to(mean.device)[mask].double() - m
    difference = b - m
    return dict(group=group, context=float(context), entries=mask.sum().item(),
                mean_prediction_sum=m.sum().item(),burst_prediction_sum=b.sum().item(),
                residual_ss=residual.square().sum().item(),
                alignment=(residual*difference).sum().item(),
                contrast_ss=difference.square().sum().item())


def fit_gate_moments(sections, kind="uniform", shrinkage=0.):
    """Exact bounded endpoint weights, equal outer weight for each contributing group."""
    if kind=="spatial_program_diversity":
        return fit_spatial_gate(sections,shrinkage)
    if kind==ARRIVAL_GATE:
        return fit_arrival_gate(sections,shrinkage)
    if kind in BALANCED_GATES:
        return fit_balanced_gate(sections,shrinkage,kind)
    if kind not in {"uniform","program_diversity"} or shrinkage<0:
        raise ValueError("Gate needs a declared basis and nonnegative shrinkage")
    counts=Counter()
    for s in sections:
        if s["entries"]:
            counts[s["group"]]+=s["entries"]
    if not counts:
        raise ValueError("The gate needs observed held-group entries")
    design,targets=[],[]
    for s in sections:
        if not s["entries"] or s["contrast_ss"]==0:
            continue
        weight=1/(len(counts)*counts[s["group"]])
        norm=(s["contrast_ss"]*weight)**.5
        design.append([norm*(1-s["context"]), norm*s["context"]])
        targets.append(weight*s["alignment"]/norm)
    x=np.array(design,dtype=float).reshape(-1,2)
    y=np.asarray(targets,dtype=float)
    scalar_column=x.sum(1)
    energy=scalar_column@scalar_column
    scalar=np.clip(scalar_column@y/energy,0.,1.) if energy else 0.
    coeff=np.full(2,scalar)
    # Begin with the constant solution. It also defines a unique extrapolation
    # when every informative fitting section has exactly the same diversity.
    if kind=="program_diversity" and np.linalg.matrix_rank(x if x.size else np.zeros((1,2)))==2:
        a=np.vstack((x,np.array([1.,-1.])*(shrinkage*energy)**.5))
        rhs=np.r_[y,0.]
        best=np.linalg.norm(rhs-a@coeff)
        for face in product((None,0.,1.),repeat=2):
            free=np.asarray([value is None for value in face])
            candidate=np.array([0. if value is None else value for value in face])
            if np.any(free):
                candidate[free]=np.linalg.lstsq(a[:,free],rhs-a@candidate,rcond=None)[0]
            if np.any(candidate<0) or np.any(candidate>1):
                continue
            error=np.linalg.norm(rhs-a@candidate)
            if error<best:
                coeff,best=candidate,error
    risks={group:np.zeros(3) for group in counts}
    for s in sections:
        if not s["entries"]:
            continue
        gate=coeff[0]+s["context"]*(coeff[1]-coeff[0])
        base,ab,bb=s["residual_ss"],s["alignment"],s["contrast_ss"]
        risks[s["group"]]+=np.array([base,base-2*ab+bb,base-2*gate*ab+gate**2*bb])/counts[s["group"]]
    def label(row):
        return dict(zip(("mean","burst","stack"),map(float,row)))
    return dict(kind=kind, coefficients=coeff.tolist(), shrinkage=shrinkage,
                group_risks={group:label(r) for group,r in risks.items()},
                gate_fitting_risk=label(np.mean(list(risks.values()),axis=0)),
                contrast_energy=float(energy),observed_entries=dict(counts))


def gate_influence(sections, gate):
    """Exact change of the gated OOF count function on the fixed common rows."""
    counts=gate["observed_entries"]
    if len(counts)<2:
        return []
    full=np.asarray(gate.get("influence_coefficients",gate["coefficients"]))
    if "design_gram" in gate:
        gram=np.asarray(gate["design_gram"])
    else:
        gram=np.zeros((2,2))
        for s in sections:
            if s["entries"]:
                basis=np.array([1-s["context"],s["context"]])
                gram+=np.outer(basis,basis)*s["contrast_ss"]/(len(counts)*counts[s["group"]])
    impact=[]
    for omitted in counts:
        reduced=fit_gate_moments([s for s in sections if s["group"]!=omitted],
                                 gate["kind"],gate["shrinkage"])
        change=np.asarray(reduced.get("influence_coefficients",reduced["coefficients"]))-full
        distance=float(np.sqrt(max(0.,change@gram@change)))
        rmse=np.sqrt(max(0.,gate["gate_fitting_risk"]["stack"]))
        impact.append(dict(omitted_group=omitted,coefficients=reduced["coefficients"],
                           fixed_column_rms_prediction_change=distance,
                           fixed_column_mse_change_bound=float(2*rmse*distance+distance**2)))
        if "selected_age" in reduced:
            impact[-1]["selected_age"]=reduced["selected_age"]
    return impact


class CrossfitNativePredictor(nn.Module):
    def __init__(self,mean,burst,coefficients,fit_ancestry=None):
        super().__init__()
        self.mean=mean
        self.burst=burst
        self.fit_ancestry=fit_ancestry
        self.register_buffer("endpoints",torch.as_tensor(coefficients,device=mean.weights.device,
                                                        dtype=mean.weights.dtype).detach().clone())

    def forward(self,image,spot_masks,pixel_size_um,tissue=None,capture_efficiency=1.,
                territories=None,gene_indices=None,budget_regions=None):
        args=(image,spot_masks,pixel_size_um,tissue,capture_efficiency,territories,gene_indices)
        kind=(self.fit_ancestry or {}).get("kind","uniform")
        if kind==ARRIVAL_GATE:
            return self.predict_availability(*args,budget_regions=budget_regions).sum(0)
        if kind in BALANCED_GATES:
            if self.endpoints[0].item()==1.:
                return self.mean(*args)
            if self.endpoints[-1].item()==1.:
                return self.burst(*args)
            regional=kind in REGIONAL_GATES
            parts=spatial_columns(self.mean,self.burst,*args,include_total=True,
                                  compartment_balance=regional,budget_regions=budget_regions,
                                  budget_region_source=self.fit_ancestry.get("budget_region_source","auto"),
                                  contact_length_um=self.fit_ancestry.get("contact_length_um"),
                                  arrival_availability=self.fit_ancestry.get("arrival_availability"))
            atoms=(parts.molecular_atoms(strict=kind=="pool_strict_spatial") if kind in POOL_GATES else
                   parts.contact_fields if kind=="contact_balanced_spatial" else
                   parts.compartment_fields if regional else parts.balanced_fields())
            return torch.einsum("k,ksg->sg",self.endpoints,atoms)
        if bool((self.endpoints==0).all()):
            return self.mean(*args)
        if bool((self.endpoints==1).all()):
            return self.burst(*args)
        if kind=="spatial_program_diversity":
            return spatial_columns(self.mean,self.burst,*args).mix(self.endpoints)
        m,h=self.mean.predict_with_context(*args)
        b=self.burst(*args)
        return torch.lerp(m,b,torch.lerp(self.endpoints[0],self.endpoints[1],h))

    predict=forward

    def fitted_arrival_control(self, law):
        """Deploy a comparator already calibrated on this predictor's held-group rows."""
        ancestry=dict(self.fit_ancestry or {})
        controls=ancestry.pop("arrival_controls",{})
        if law not in controls:
            raise ValueError("Requested arrival law was not calibrated with this predictor")
        choice=controls[law]
        if law=="constant":
            ancestry.update(kind="mobile_contact_spatial",arrival_availability=choice["value"])
        else:
            ancestry.update(kind=ARRIVAL_GATE,arrival_stages=1,selected_age=choice["value"])
        ancestry["selected_control"]=law
        return CrossfitNativePredictor(self.mean,self.burst,choice["coefficients"],ancestry).eval()

    def predict_availability(self,image,spot_masks,pixel_size_um,tissue=None,capture_efficiency=1.,
                             territories=None,gene_indices=None,budget_regions=None):
        """Return the two nonnegative terms of the selected molecular gate [2,spots,genes]."""
        ancestry=self.fit_ancestry or {}
        if ancestry.get("kind") not in POOL_GATES:
            raise ValueError("Availability readout needs a pool-resolved predictor")
        ages=(ancestry["selected_age"],) if ancestry["kind"]==ARRIVAL_GATE else ()
        stages=ancestry.get("arrival_stages",1)
        if self.endpoints[0].item()==1. or self.endpoints[-1].item()==1.:
            arm=self.mean if self.endpoints[0].item()==1. else self.burst
            pools,arrivals=arm.predict_arrival_pools(image,spot_masks,pixel_size_um,tissue,capture_efficiency,
                                                   territories,gene_indices,ages=ages,stages=stages)
            resident,free,arrived=pools
            if ages:
                return torch.stack((resident+arrivals[0,1],free+arrivals[0,0]))
            fraction=ancestry["arrival_availability"]
            return torch.stack((resident+(1-fraction)*arrived,free+fraction*arrived))
        parts=spatial_columns(self.mean,self.burst,image,spot_masks,pixel_size_um,tissue,capture_efficiency,
            territories,gene_indices,compartment_balance=True,budget_regions=budget_regions,
            budget_region_source=ancestry["budget_region_source"],contact_length_um=ancestry.get("contact_length_um"),
            arrival_availability=ancestry["arrival_availability"],arrival_ages=ages,arrival_stages=stages)
        if ages:
            return torch.stack([torch.einsum("k,ksg->sg",self.endpoints,atoms)
                                for atoms in parts.arrival_profiles[("age",ages[0])]])
        return torch.stack([torch.einsum("k,ksg->sg",self.endpoints,atoms) for atoms in
                            (parts.protected_atoms,parts.eligible_atoms)])


def fit_crossfit_gate(specimens, core_factory, *, gene_ids, folds=None,
                      kind="uniform", shrinkage=0., profile_options=None,contact_length_um=1.,
                      arrival_availability=1., arrival_age_grid=(0.,.5,2.), arrival_stages=1,
                      constant_grid=(0.,.5,1.)):
    """Refit upstream state and both candidate models using only each fold's fitting rows.

    Factory receives fitting specimens and declares the ancestry of all target-
    informed initialization. Supplied gene_ids are in fixed prospective order.
    The OOF rows used to fit the gate cannot evaluate its generalization.
    """
    groups=sorted({s["group_id"] for s in specimens})
    panel=tuple(gene_ids)
    if kind not in {"uniform","program_diversity"}|SPATIAL_GATES or shrinkage<0:
        raise ValueError("Gate needs a declared basis and nonnegative shrinkage")
    budget_source=None
    if kind in CONTACT_GATES and not (np.isfinite(contact_length_um) and contact_length_um>=0):
        raise ValueError("Contact reach must be finite and nonnegative")
    if kind in POOL_GATES and not 0<=arrival_availability<=1:
        raise ValueError("Post-deposition availability must be a fraction in [0,1]")
    ages=tuple(float(t) for t in arrival_age_grid) if kind==ARRIVAL_GATE else ()
    constants=tuple(float(z) for z in constant_grid) if kind==ARRIVAL_GATE else ()
    if kind==ARRIVAL_GATE and (not ages or not constants or len(set(ages))!=len(ages)
            or len(set(constants))!=len(constants) or any(not 0<=z<=1 for z in constants)
            or any(not 0<=t<float("inf") for t in ages) or type(arrival_stages) is not int or arrival_stages<1):
        raise ValueError("Specify distinct finite residence ages, constant fractions and positive Erlang stages")
    if kind in REGIONAL_GATES:
        rules={"explicit" if s.get("budget_regions") is not None else
               "territory" if s.get("territories") is not None else "tissue" for s in specimens}
        if len(rules)!=1:
            raise ValueError("All fitting sections must follow one H budget-region rule")
        budget_source=rules.pop()
    if len(groups)<2:
        raise ValueError("At least two distinct groups are needed for out-of-group predictions")
    folds=[[g] for g in groups] if folds is None else [list(chunk) for chunk in folds]
    if (len(folds)<2 or any(not f for f in folds) or
            Counter(g for f in folds for g in f)!=Counter(groups)):
        raise ValueError("Folds must partition all groups exactly once with nonempty complements")
    for s in specimens:
        if tuple(s.get("gene_ids",panel))!=panel:
            raise ValueError("Section panel differs from the declared ordered panel")
    options={} if profile_options is None else dict(profile_options)

    def train(train_rows):
        train_groups={s["group_id"] for s in train_rows}
        initial=core_factory(tuple(train_rows))
        if kind==ARRIVAL_GATE and initial.model.config.kinetics_model!="lifecycle":
            raise ValueError("Destination binding requires lifecycle kinetics in each fold")
        if not set(initial.fitting_groups)<=train_groups:
            raise ValueError("Upstream fitting ancestry crosses the current training boundary")
        if tuple(initial.gene_ids)!=panel or initial.model.config.genes!=len(panel) or not initial.source_id:
            raise ValueError("Fold cores require the same ordered panel and an explicit source ID")
        mean,burst,fit=fit_profiled_pair(initial.model,train_rows,**options)
        receipt=dict(training_groups=sorted(train_groups),upstream_groups=list(initial.fitting_groups),
                     upstream_source=initial.source_id,mean_fit=fit["mean"],burst_fit=fit["burst"],
                     unique_shapes=fit["unique_shapes"])
        return mean,burst,receipt

    moments,records=[],[]
    for held in folds:
        mean,burst,receipt=train([s for s in specimens if s["group_id"] not in held])
        receipt["held_groups"]=held
        records.append(receipt)
        with torch.no_grad():
            for s in specimens:
                if s["group_id"] not in held:
                    continue
                args=(s["image"],s["spot_masks"],s["pixel_size_um"],s["tissue"],
                      s.get("capture_efficiency",1.),s.get("territories"))
                if kind in SPATIAL_GATES:
                    parts=spatial_columns(mean,burst,*args,include_total=kind!="spatial_program_diversity",
                                          compartment_balance=kind in REGIONAL_GATES,
                                          budget_regions=s.get("budget_regions"),budget_region_source=budget_source,
                                          contact_length_um=contact_length_um if kind in CONTACT_GATES else None,
                                          arrival_availability=arrival_availability if kind in POOL_GATES else None,
                                          arrival_ages=ages,arrival_stages=arrival_stages,comparison_fractions=constants,
                                          compare_exponential=kind==ARRIVAL_GATE)
                    moments.append(spatial_section(s["group_id"],parts,s["counts"],s["observed_mask"]))
                else:
                    m,h=mean.predict_with_context(*args)
                    b=burst(*args)
                    moments.append(section_moments(s["group_id"],h,m,b,s["counts"],s["observed_mask"]))
    gate=fit_gate_moments(moments,kind,shrinkage)
    gate["fixed_column_delete_group_influence"]=gate_influence(moments,gate)
    if kind==ARRIVAL_GATE:
        gate["selected_function_alias"]=diagnose_arrival_alias(moments,gate)
    if kind in SPATIAL_GATES:
        controls=["uniform","program_diversity"]
        if kind in BALANCED_GATES:
            controls.append("spatial_program_diversity")
        if kind in REGIONAL_GATES:
            controls.append("mass_balanced_spatial")
        if kind in CONTACT_GATES or kind in POOL_GATES:
            controls.append("compartment_balanced_spatial")
        if kind in {"mobile_contact_spatial",ARRIVAL_GATE}:
            controls.extend(("contact_balanced_spatial","pool_strict_spatial"))
        if kind==ARRIVAL_GATE:
            controls.append("mobile_contact_spatial")
        gate["same_held_rows_controls"]={basis:fit_gate_moments(moments,basis,shrinkage)
                                          for basis in controls}
    mean,burst,final=train(specimens)
    ancestry=dict(gene_ids=list(panel),training_groups=groups,folds=folds,
                  fold_initializer_sources=[r["upstream_source"] for r in records],
                  fold_initializer_groups=[r["upstream_groups"] for r in records],
                  final_initializer_source=final["upstream_source"],
                  final_initializer_groups=final["upstream_groups"],kind=kind,shrinkage=shrinkage)
    if budget_source is not None:
        ancestry["budget_region_source"]=budget_source
    if kind in CONTACT_GATES:
        ancestry["contact_length_um"]=float(contact_length_um)
    if kind in POOL_GATES:
        ancestry["arrival_availability"]=float(arrival_availability)
    if kind==ARRIVAL_GATE:
        ancestry.update(selected_age=gate["selected_age"],arrival_stages=arrival_stages,
                        arrival_age_grid=list(ages),constant_grid=list(constants))
        ancestry["arrival_controls"]={law:{k:gate[name][k] for k in ("value","coefficients")}
            for law,name in (("constant","matched_constant"),("exponential","matched_exponential")) if name in gate}
    model=CrossfitNativePredictor(mean,burst,gate["coefficients"],ancestry).eval()
    return model,dict(folds=records,final_fit=final,gate=gate,sections=moments)


def save_crossfit_predictor(model,path,metadata):
    required={"gene_ids","pixel_size_um","stain_convention","fitting_group_ids"}
    if not required<=metadata.keys() or len(metadata["gene_ids"])!=model.mean.core.config.genes:
        raise ValueError("Saved predictor requires panel, scale, stain and fitting ancestry")
    if model.fit_ancestry is not None and (list(metadata["gene_ids"])!=model.fit_ancestry["gene_ids"]
            or sorted(metadata["fitting_group_ids"])!=model.fit_ancestry["training_groups"]):
        raise ValueError("Saved panel and fitting groups must agree with the actual crossfit")
    torch.save(dict(schema="virtualst.crossfit_native.v1",mean=profiled_payload(model.mean),
                    burst=profiled_payload(model.burst),endpoints=model.endpoints,metadata=metadata,
                    fit_ancestry=model.fit_ancestry),path)


def load_crossfit_predictor(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["schema"]!="virtualst.crossfit_native.v1":
        raise ValueError("Unknown crossfit predictor schema")
    model=CrossfitNativePredictor(predictor_from_profiled_payload(data["mean"]),
                                  predictor_from_profiled_payload(data["burst"]),
                                  data["endpoints"].tolist(),data.get("fit_ancestry")).eval()
    return model,data["metadata"]
