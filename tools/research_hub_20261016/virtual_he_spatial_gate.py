"""Locally mix two predicted molecular fields before a linear capture measurement."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import Tensor

from tools.research_hub_20261016.virtual_he_capture import CaptureProjector, PhysicalGrid
from tools.research_hub_20261016.virtual_he_interfaces import RegionInterfaces
from tools.research_hub_20261016.virtual_he_profile import program_diversity_field


def partition_capture(capture, context: Tensor, include_total=False):
    """Stack capture*(1-h) and capture*h, preserving all original spot IDs in each block."""
    if isinstance(capture, Tensor):
        if capture.ndim != 3 or capture.shape[1:] != context.shape:
            raise ValueError("Capture and spatial gate must use the same registered grid")
        capture = capture.to(context)
        if include_total:
            capture=torch.cat((capture,torch.ones_like(context)[None]))
        return torch.cat((capture*(1-context),capture*context)),len(capture)
    if capture.grid.shape != context.shape:
        raise ValueError("Capture and spatial gate must use the same registered grid")
    pixel=capture.pixel_index.to(context.device)
    spot=capture.spot_index.to(context.device)
    fraction=capture.fractions.to(context)
    count=capture.num_spots
    if include_total:
        all_pixels=torch.arange(context.numel(),device=context.device)
        spot=torch.cat((spot,torch.full_like(all_pixels,count)))
        pixel=torch.cat((pixel,all_pixels))
        fraction=torch.cat((fraction,torch.ones_like(context).flatten()))
        count+=1
    local=context.flatten()[pixel]
    weighted=CaptureProjector.from_memberships(capture.grid,torch.cat((spot,spot+count)),
                torch.cat((pixel,pixel)),torch.cat((fraction*(1-local),fraction*local)),2*count)
    return weighted,count


def _balanced_atoms(mean,burst,mean_totals,burst_totals,share,region=None,interfaces=None,reach_um=0.):
    """Totals and reference shares address complete regions; rows address capture pieces."""
    m,b=mean.sum(0),burst.sum(0)
    mt,bt=mean_totals.sum(0),burst_totals.sum(0)
    def hybrid(raw,raw_total,weight):
        reference_total=torch.lerp(mt,bt,weight)
        total=(reference_total if interfaces is None else
               interfaces.exchange(reference_total,raw_total,reach_um)[0])
        keep=torch.where(raw_total>total,total/torch.where(raw_total>0,raw_total,1.),1.)
        fill=(total-raw_total).clamp_min(0)/torch.where(reference_total>0,reference_total,1.)
        if region is not None:
            keep,fill,weight=keep[region],fill[region],weight[region]
        return keep*raw+fill*torch.lerp(m,b,weight)
    high_burst=hybrid(mean[0]+burst[1],mean_totals[0]+burst_totals[1],share)
    low_burst=hybrid(burst[0]+mean[1],burst_totals[0]+mean_totals[1],1-share)
    return torch.stack((m,high_burst,low_burst,b))


def tissue_components(tissue,labels=None):
    """Four-connected components of equal H labels inside positive tissue support."""
    support=tissue.detach().cpu().numpy()>0
    if labels is not None:
        regions=labels.detach().cpu().numpy()
        if regions.shape!=support.shape or not np.issubdtype(regions.dtype,np.integer):
            raise ValueError("Budget regions must be an integer map on the registered grid")
    else:
        regions=np.zeros_like(support,dtype=np.int8)
    active=np.flatnonzero(support)
    index=np.full(support.size,-1,dtype=np.int64)
    index[active]=np.arange(len(active))
    index=index.reshape(support.shape)
    across=support[:,:-1]&support[:,1:]&(regions[:,:-1]==regions[:,1:])
    down=support[:-1]&support[1:]&(regions[:-1]==regions[1:])
    start=np.r_[index[:,:-1][across],index[:-1][down]]
    end=np.r_[index[:,1:][across],index[1:][down]]
    adjacency=coo_matrix((np.ones(len(start),dtype=np.uint8),(start,end)),shape=(len(active),len(active)))
    count,component=connected_components(adjacency,directed=False)
    result=np.full(support.size,-1,dtype=np.int64)
    result[active]=component
    return torch.as_tensor(result.reshape(support.shape),device=tissue.device),count


@dataclass
class RegionalCapture:
    capture: CaptureProjector
    spot: Tensor
    region: Tensor
    regions: int
    spots: int
    context: Tensor
    interfaces: RegionInterfaces | None = None

    def collapse(self,values):
        # values [atom or partition, observed spot-region pair, gene].
        out=values.new_zeros(values.shape[0],self.spots,values.shape[-1])
        return out.index_add(1,self.spot,values)


def regional_capture(capture,context,density,support,spacing,labels,permeability=None):
    component,count=tissue_components(support,labels)
    if isinstance(capture,Tensor):
        if capture.shape[1:]!=support.shape:
            raise ValueError("Capture and budget regions must share a registered grid")
        capture=CaptureProjector.from_dense_masks(PhysicalGrid(*support.shape,spacing),capture)
    if capture.grid.shape!=support.shape or capture.grid.pixel_size_um!=spacing:
        raise ValueError("Capture and budget regions must share physical registration")
    pixels=capture.pixel_index.to(context.device)
    spots=capture.spot_index.to(context.device)
    fractions=capture.fractions.to(context)
    ids=component.flatten()
    valid=(ids[pixels]>=0)&(fractions!=0)
    pixels,spots,fractions=pixels[valid],spots[valid],fractions[valid]
    pairs,inverse=(spots*count+ids[pixels]).unique(sorted=True,return_inverse=True)
    pair_spots=pairs//count if count else pairs
    pair_regions=pairs%count if count else pairs
    tissue_pixels=(ids>=0).nonzero().flatten()
    region_ids=ids[tissue_pixels]
    # Append complete-region footprints. Normalization thus uses the same
    # full context even for a single requested spot or a sparse gene subset.
    assigned=CaptureProjector.from_memberships(capture.grid,
        torch.cat((inverse,len(pairs)+region_ids)),torch.cat((pixels,tissue_pixels)),
        torch.cat((fractions,context.new_ones(len(tissue_pixels)))),len(pairs)+count)
    packed,_=partition_capture(assigned,context)
    mass=density.flatten()[tissue_pixels]
    total=mass.new_zeros(count).index_add(0,region_ids,mass)
    weighted=mass.new_zeros(count).index_add(0,region_ids,mass*context.flatten()[tissue_pixels])
    average=weighted/torch.where(total>0,total,1.)
    interfaces=(None if permeability is None else
                RegionInterfaces.from_grid(component,count,support,permeability,spacing))
    return RegionalCapture(packed,pair_spots,pair_regions,count,capture.num_spots,average[:,None],interfaces)


@dataclass
class PartitionedCounts:
    mean: Tensor
    burst: Tensor
    image_context: Tensor
    mean_totals: Tensor | None = None
    burst_totals: Tensor | None = None
    compartment_fields: Tensor | None = None
    contact_fields: Tensor | None = None
    protected_atoms: Tensor | None = None
    eligible_atoms: Tensor | None = None
    arrival_profiles: dict | None = None

    def mix(self,endpoints):
        return torch.lerp(self.mean,self.burst,endpoints.to(self.mean).reshape(2,1,1)).sum(0)

    def balanced_fields(self):
        return _balanced_atoms(self.mean,self.burst,self.mean_totals,self.burst_totals,self.image_context)

    def molecular_atoms(self,strict=False):
        atoms=self.protected_atoms+self.eligible_atoms
        return torch.cat((atoms[:3],atoms[-1:])) if strict and len(atoms)==6 else atoms


def pool_balancing(regions, mean_pools, burst_pools, arrival_availability, contact_length_um):
    """Project protected and eligible pools independently at the same physical interface."""
    def classify(pools):
        resident,free,arrived=pools.unbind(0)
        return resident+(1-arrival_availability)*arrived,free+arrival_availability*arrived
    protected_mean,eligible_mean=classify(mean_pools)
    protected_burst,eligible_burst=classify(burst_pools)
    return _classified_atoms(regions,protected_mean,eligible_mean,protected_burst,eligible_burst,contact_length_um)


def _classified_atoms(regions,protected_mean,eligible_mean,protected_burst,eligible_burst,contact_length_um):
    n=len(regions.spot)
    def atoms(m,b,interfaces):
        values=_balanced_atoms(m[:,:n],b[:,:n],m[:,n:],b[:,n:],
                              regions.context,regions.region,interfaces,contact_length_um)
        return regions.collapse(values)
    protected=atoms(protected_mean,protected_burst,None)
    eligible=atoms(eligible_mean,eligible_burst,None)
    if regions.interfaces is not None:
        transferred=atoms(eligible_mean,eligible_burst,regions.interfaces)
        protected=torch.cat((protected[:3],protected[1:3],protected[-1:]))
        eligible=torch.cat((eligible[:3],transferred[1:3],eligible[-1:]))
    return protected,eligible


def spatial_columns(mean,burst,image,capture,spacing,tissue=None,efficiency=1.,
                    territories=None,gene_indices=None,include_total=False,
                    compartment_balance=False,budget_regions=None,budget_region_source="auto",
                    contact_length_um=None,arrival_availability=None,arrival_ages=(),arrival_stages=1,
                    comparison_fractions=(),compare_exponential=False):
    # The fitted reference defines one coordinate for both arms. This extra
    # histology-only pass avoids re-running the molecular dynamics per partition.
    base=mean.core
    rgb=image.to(base.gene_logits)
    support=torch.ones_like(rgb[...,0]) if tissue is None else tissue.to(rgb)
    fields=base.histology(rgb,support,spacing)
    state=base.program_map(fields["features"][None]).softmax(1)[0]
    local=program_diversity_field(state)
    density=fields["source_density"]
    total=density.sum()
    image_context=(local*density).sum()/torch.where(total>0,total,torch.ones_like(total))
    if compartment_balance:
        if budget_region_source=="explicit" and budget_regions is None:
            raise ValueError("This field mixture requires its registered H-derived budget regions")
        if budget_region_source=="territory" and territories is None:
            raise ValueError("This field mixture requires its registered H territories")
        if budget_region_source=="tissue":
            labels=None
        elif budget_region_source=="territory":
            labels=territories
        else:
            labels=territories if budget_regions is None else budget_regions
        regions=regional_capture(capture,local,density,support,spacing,labels,
                                 fields["permeability"] if contact_length_um is not None else None)
        packed=regions.capture
        spots=packed.num_spots//2
    else:
        packed,spots=partition_capture(capture,local,include_total)
    args=(image,packed,spacing,tissue,efficiency,territories,gene_indices)
    protected=eligible=None
    profiles=None
    if arrival_availability is None:
        low_high_mean=mean(*args).unflatten(0,(2,spots))
        low_high_burst=burst(*args).unflatten(0,(2,spots))
    else:
        cases=[("age",float(age),arrival_stages) for age in arrival_ages]
        if compare_exponential and arrival_stages!=1:
            cases.extend(("exponential",float(age),1) for age in arrival_ages)
        ages=tuple(age for _,age,_ in cases)
        stages=tuple(n for _,_,n in cases)
        mean_pools,mean_arrivals=mean.predict_arrival_pools(*args,ages=ages,stages=stages)
        burst_pools,burst_arrivals=burst.predict_arrival_pools(*args,ages=ages,stages=stages)
        mean_pools=mean_pools.unflatten(1,(2,spots))
        burst_pools=burst_pools.unflatten(1,(2,spots))
        low_high_mean=mean_pools.sum(0)
        low_high_burst=burst_pools.sum(0)
        protected,eligible=pool_balancing(regions,mean_pools,burst_pools,
                                          arrival_availability,contact_length_um)
        if arrival_ages:
            profiles={}
            for (law,age,_),ma,ba in zip(cases,mean_arrivals,burst_arrivals):
                ma_free,ma_bound=ma.unflatten(1,(2,spots))
                ba_free,ba_bound=ba.unflatten(1,(2,spots))
                profiles[(law,age)]=_classified_atoms(regions,
                    mean_pools[0]+ma_bound,mean_pools[1]+ma_free,
                    burst_pools[0]+ba_bound,burst_pools[1]+ba_free,contact_length_um)
            for fraction in comparison_fractions:
                profiles[("constant",float(fraction))]=pool_balancing(regions,mean_pools,burst_pools,
                                                                      fraction,contact_length_um)
    if compartment_balance:
        end=len(regions.spot)
        mr,br=low_high_mean[:,:end],low_high_burst[:,:end]
        mt,bt=low_high_mean[:,end:],low_high_burst[:,end:]
        atoms=_balanced_atoms(mr,br,mt,bt,regions.context,regions.region)
        strict=regions.collapse(atoms)
        contact=None
        if regions.interfaces is not None:
            relaxed=regions.collapse(_balanced_atoms(mr,br,mt,bt,regions.context,regions.region,
                                                     regions.interfaces,contact_length_um))
            contact=torch.cat((strict[:3],relaxed[1:3],strict[3:]))
        return PartitionedCounts(regions.collapse(mr),regions.collapse(br),image_context,
                                 mt.sum(1),bt.sum(1),strict,contact,protected,eligible,profiles)
    if include_total:
        return PartitionedCounts(low_high_mean[:,:-1],low_high_burst[:,:-1],image_context,
                                 low_high_mean[:,-1],low_high_burst[:,-1])
    return PartitionedCounts(low_high_mean,low_high_burst,image_context)


def spatial_section(group, columns, observed_counts, observed_mask):
    """Exact small square-root summary of a section's gate-loss quadratic."""
    mean=columns.mean.sum(0)
    if mean.shape!=observed_counts.shape or mean.shape!=observed_mask.shape:
        raise ValueError("Observed rows and partitioned native predictions must align")
    mask=observed_mask.to(device=mean.device,dtype=torch.bool)
    design=(columns.burst.double()-columns.mean.double())[:,mask].T
    residual=(observed_counts.to(mean.device)[mask].double()-columns.mean.double().sum(0)[mask])
    block=torch.cat((design,residual[:,None]),1).detach().cpu().numpy()
    factor=np.linalg.qr(block,mode="r")
    common=design.sum(1)
    stats=dict(group=group,entries=len(block),spatial_qr=factor.tolist(),
                context=columns.image_context.item(),alignment=(common@residual).item(),
                contrast_ss=(common@common).item(),residual_ss=(residual@residual).item(),
                mean_prediction_sum=mean[mask].double().sum().item(),
                burst_prediction_sum=columns.burst.sum(0)[mask].double().sum().item())
    if columns.mean_totals is not None:
        fields=columns.balanced_fields().double()
        directions=(fields[1:]-fields[:1])[:,mask].T
        block=torch.cat((directions,residual[:,None]),1).detach().cpu().numpy()
        stats["balanced_qr"]=np.linalg.qr(block,mode="r").tolist()
    if columns.compartment_fields is not None:
        fields=columns.compartment_fields.double()
        directions=(fields[1:]-fields[:1])[:,mask].T
        block=torch.cat((directions,residual[:,None]),1).detach().cpu().numpy()
        stats["compartment_qr"]=np.linalg.qr(block,mode="r").tolist()
    if columns.contact_fields is not None:
        fields=columns.contact_fields.double()
        directions=(fields[1:]-fields[:1])[:,mask].T
        block=torch.cat((directions,residual[:,None]),1).detach().cpu().numpy()
        stats["contact_qr"]=np.linalg.qr(block,mode="r").tolist()
    if columns.protected_atoms is not None:
        for name,atoms in (("pool_strict_qr",columns.molecular_atoms(strict=True)),
                           ("mobile_contact_qr",columns.molecular_atoms())):
            directions=(atoms[1:].double()-atoms[:1].double())[:,mask].T
            block=torch.cat((directions,residual[:,None]),1).detach().cpu().numpy()
            stats[name]=np.linalg.qr(block,mode="r").tolist()
    if columns.arrival_profiles is not None:
        # A single joint QR retains cross-age inner products, including when
        # a leave-group-out perturbation changes the selected age.
        contrasts=[(columns.burst.double().sum(0)-columns.mean.double().sum(0))[mask][:,None]]
        for protected,eligible in columns.arrival_profiles.values():
            fields=(protected+eligible).double()
            contrasts.append((fields[1:-1]-mean.double())[:,mask].T)
        # Retain the mean column as well so a competing law may re-fit its
        # overall production amplitude when diagnosing residence-time aliases.
        base=columns.mean.double().sum(0)[mask]
        block=torch.cat((*contrasts,base[:,None],residual[:,None]),1).detach().cpu().numpy()
        stats["arrival_qr"]=np.linalg.qr(block,mode="r").tolist()
        stats["arrival_keys"]=list(columns.arrival_profiles)
    return stats


def fit_spatial_gate(sections, shrinkage=0.):
    if shrinkage<0:
        raise ValueError("Shrinkage must be nonnegative")
    counts={}
    for s in sections:
        if s["entries"]:
            counts[s["group"]]=counts.get(s["group"],0)+s["entries"]
    if not counts:
        raise ValueError("Spatial gate needs observed held-group entries")
    rows=[(s["group"],np.asarray(s["spatial_qr"],dtype=float)) for s in sections if s["entries"]]
    system=np.vstack([r/np.sqrt(len(counts)*counts[g]) for g,r in rows])
    x,y=system[:,:2],system[:,2]
    common=x.sum(1)
    energy=float(common@common)
    alpha=float(np.clip(common@y/energy,0,1)) if energy else 0.
    coeff=np.full(2,alpha)
    column_energy=float(np.sum(x*x))
    ridge=np.sqrt(shrinkage*column_energy)*np.array([1.,-1.])
    design=np.vstack((x,ridge))
    target=np.r_[y,0.]
    # Only the component of the target in the design span affects the optimum.
    # A rank-one signed contrast can distinguish the endpoints even when its
    # two columns cancel exactly in the whole-window prediction.
    left,singular,right=np.linalg.svd(design,full_matrices=False)
    tol=np.finfo(float).eps*max(design.shape)*singular[0]
    rank=int(np.sum(singular>tol))
    if rank:
        a=singular[:rank,None]*right[:rank]
        rhs=left[:,:rank].T@target
        best=np.linalg.norm(rhs-a@coeff)
        for face in product((None,0.,1.),repeat=2):
            free=np.array([w is None for w in face])
            trial=np.array([0. if w is None else w for w in face])
            if np.any(free):
                trial[free]=np.linalg.lstsq(a[:,free],rhs-a@trial,rcond=None)[0]
            if np.all((trial>=0)&(trial<=1)):
                score=np.linalg.norm(rhs-a@trial)
                if score < best-np.finfo(float).eps*8*(np.linalg.norm(rhs)+singular[0]):
                    coeff,best=trial,score
    # The single localizing direction is A[(h-hbar)(B-M)]. Measure its
    # component outside both whole-image gate columns on exactly these rows.
    old_columns=[]
    for s,(group,r) in zip((s for s in sections if s["entries"]),rows):
        total=r[:,:2].sum(1)/np.sqrt(len(counts)*counts[group])
        h=s["context"]
        old_columns.append(np.column_stack(((1-h)*total,h*total)))
    old=np.vstack(old_columns)
    spatial_shift=x[:,1]-old[:,1]
    # QR introduces roundoff even if a pooled window has identical arm sums.
    # Use the original partition scale to distinguish resolvable directions.
    q,svals,_=np.linalg.svd(old,full_matrices=False)
    old_rank=int(np.sum(svals>np.finfo(float).eps*max(old.shape)*np.linalg.norm(x)))
    outside=spatial_shift-q[:,:old_rank]@(q[:,:old_rank].T@spatial_shift)
    group_risks={k:np.zeros(3) for k in counts}
    candidates=np.column_stack((np.zeros(2),np.ones(2),coeff))
    for group,r in rows:
        errors=r[:,:2]@candidates-r[:,2,None]
        group_risks[group]+=(errors**2).sum(0)/counts[group]
    def label(values):
        return dict(zip(("mean","burst","stack"),map(float,values)))
    return dict(kind="spatial_program_diversity",coefficients=coeff.tolist(),shrinkage=shrinkage,
                group_risks={g:label(v) for g,v in group_risks.items()},
                gate_fitting_risk=label(np.mean(list(group_risks.values()),axis=0)),
                contrast_energy=energy,partition_energy=column_energy,design_gram=(x.T@x).tolist(),
                whole_image_rank=old_rank,placement_energy=float(spatial_shift@spatial_shift),
                placement_energy_after_image_gate=float(outside@outside),
                observed_entries=counts)


def fit_balanced_gate(sections, shrinkage=0., kind="mass_balanced_spatial",penalty_scale=None):
    """A simplex fit to the two complete arms and the two budgeted hybrids."""
    counts={}
    for section in sections:
        if section["entries"]:
            group=section["group"]
            counts[group]=counts.get(group,0)+section["entries"]
    if not counts or shrinkage<0:
        raise ValueError("A balanced gate needs observed held-group entries and nonnegative shrinkage")
    factor={"mass_balanced_spatial":"balanced_qr","compartment_balanced_spatial":"compartment_qr",
            "contact_balanced_spatial":"contact_qr","pool_strict_spatial":"pool_strict_qr",
            "mobile_contact_spatial":"mobile_contact_qr"}[kind]
    rows=[(s["group"],np.asarray(s[factor],dtype=float)) for s in sections if s["entries"]]
    system=np.vstack([r/np.sqrt(len(counts)*counts[g]) for g,r in rows])
    # m is the affine origin. The final corner is always the unmodified burst arm.
    x=np.column_stack((np.zeros(len(system)),system[:,:-1]))
    corners=x.shape[1]
    target=system[:,-1]
    uniform=x[:,-1]
    energy=float(uniform@uniform)
    choice=float(np.clip(uniform@target/energy,0,1)) if energy else 0.
    coeff=np.zeros(corners)
    coeff[0],coeff[-1]=1-choice,choice
    reg=np.zeros((corners-2,corners))
    hybrid_energy=float((x[:,1:-1]**2).sum())
    if penalty_scale is not None:
        hybrid_energy=penalty_scale
    reg[:,1:-1]=np.eye(corners-2)*np.sqrt(shrinkage*hybrid_energy)
    design=np.vstack((x,reg))
    rhs=np.r_[target,np.zeros(corners-2)]
    left,singular,right=np.linalg.svd(design,full_matrices=False)
    rank=int(np.sum(singular>np.finfo(float).eps*max(design.shape)*singular[0]))
    design=singular[:rank,None]*right[:rank]
    rhs=left[:,:rank].T@rhs
    best=np.linalg.norm(rhs-design@coeff)
    for size in range(1,corners+1):
        for face in combinations(range(corners),size):
            base=design[:,face[0]]
            other=list(face[1:])
            trial=np.zeros(corners)
            if other:
                trial[other]=np.linalg.lstsq(design[:,other]-base[:,None],rhs-base,rcond=None)[0]
            trial[face[0]]=1-trial.sum()
            score=np.linalg.norm(rhs-design@trial)
            if np.all(trial>=0) and score<best-np.finfo(float).eps*8*(np.linalg.norm(rhs)+singular[0]):
                coeff,best=trial,score
    risks={g:np.zeros(3) for g in counts}
    variants=np.column_stack((np.zeros(corners-1),np.eye(corners-1)[-1],coeff[1:]))
    for group,r in rows:
        err=r[:,:-1]@variants-r[:,-1,None]
        risks[group]+=(err**2).sum(0)/counts[group]
    def label(v):
        return dict(zip(("mean","burst","stack"),map(float,v)))
    return dict(kind=kind,coefficients=coeff.tolist(),shrinkage=shrinkage,
                group_risks={g:label(v) for g,v in risks.items()},
                gate_fitting_risk=label(np.mean(list(risks.values()),axis=0)),
                contrast_energy=energy,design_gram=(x.T@x).tolist(),observed_entries=counts,
                penalty=float(shrinkage*hybrid_energy*np.square(coeff[1:-1]).sum()))


def fit_arrival_gate(sections, shrinkage=0.):
    """Profile the simplex at every declared age and scalar availability on common rows."""
    active=[s for s in sections if s["entries"]]
    if not active:
        raise ValueError("Arrival calibration needs observed held-group entries")
    keys=[tuple(key) for key in active[0]["arrival_keys"]]
    counts={}
    for s in active:
        if [tuple(key) for key in s["arrival_keys"]]!=keys:
            raise ValueError("Arrival grids must agree across held sections")
        counts[s["group"]]=counts.get(s["group"],0)+s["entries"]
    rows=[np.asarray(s["arrival_qr"]) for s in active]
    joint=np.vstack([r/np.sqrt(len(counts)*counts[s["group"]]) for r,s in zip(rows,active)])
    penalty_scale=float((joint[:,1:-2]**2).sum()/len(keys))
    fits=[]
    for i,(law,value) in enumerate(keys):
        idx=[*range(1+4*i,5+4*i),0,-1]
        local=[{"group":s["group"],"entries":s["entries"],"mobile_contact_qr":r[:,idx]}
               for s,r in zip(active,rows)]
        fit=fit_balanced_gate(local,shrinkage,"mobile_contact_spatial",penalty_scale)
        fit.update(law=law,value=value,score=fit["gate_fitting_risk"]["stack"]+fit["penalty"])
        fits.append(fit)
    score_resolution=64*np.finfo(float).eps*float((joint**2).sum())
    def minima(law):
        ids=[i for i,key in enumerate(keys) if key[0]==law]
        best_score=min(fits[i]["score"] for i in ids)
        return [i for i in ids if fits[i]["score"]-best_score<=score_resolution]
    age_minima=minima("age")
    selected=age_minima[0]
    best=dict(fits[selected])
    w=np.asarray(best["coefficients"])
    vector=np.zeros(1+4*len(keys))
    vector[0]=w[-1]
    vector[1+4*selected:5+4*selected]=w[1:-1]
    constant=fits[minima("constant")[0]]
    best.update(kind="arrival_kinetic_spatial",selected_age=best["value"],
        age_ties_at_roundoff=[keys[i][1] for i in age_minima],score_resolution=score_resolution,
        profiled_scores=[{k:f[k] for k in ("law","value","score","gate_fitting_risk","coefficients")} for f in fits],
        matched_constant={k:constant[k] for k in ("value","score","coefficients","gate_fitting_risk")},
        influence_coefficients=vector.tolist(),design_gram=(joint[:,:-2].T@joint[:,:-2]).tolist())
    if any(key[0]=="exponential" for key in keys):
        control=fits[minima("exponential")[0]]
        best["matched_exponential"]={k:control[k] for k in ("value","score","coefficients","gate_fitting_risk")}
    return best


def diagnose_arrival_alias(sections, gate):
    """Can a refitted competitor reproduce the selected count function on these H rows?

    A free nonnegative amplitude times a simplex spans the cone of its six
    count columns. Repeat the fit separately inside each group to test which
    differences remain after allowing group-specific release/calibration.
    """
    active=[s for s in sections if s["entries"]]
    keys=[tuple(key) for key in active[0]["arrival_keys"]]
    counts=gate["observed_entries"]
    selected=np.asarray(gate["influence_coefficients"])
    blocks=[np.asarray(s["arrival_qr"],dtype=float)/np.sqrt(counts[s["group"]]) for s in active]

    def conic_error(block, index):
        base=block[:,-2]
        target=base+block[:,:-2]@selected
        contrast=block[:,[0,*range(1+4*index,5+4*index)]]
        matrix=np.column_stack((base,base[:,None]+contrast))
        left,singular,right=np.linalg.svd(matrix,full_matrices=False)
        rank=int(np.sum(singular>np.finfo(float).eps*max(matrix.shape)*singular[0]))
        rhs=left[:,:rank].T@target
        floor=float(np.square(target-left[:,:rank]@rhs).sum())
        design=singular[:rank,None]*right[:rank]
        best=float(rhs@rhs)
        for size in range(1,min(rank,6)+1):
            for face in combinations(range(6),size):
                subset=design[:,face]
                w,_,dim,_=np.linalg.lstsq(subset,rhs,rcond=None)
                if dim==size and np.all(w>=0):
                    best=min(best,float(np.square(rhs-subset@w).sum()))
        return floor+best,floor

    def best_law(block,law):
        candidates=[(conic_error(block,i),value) for i,(name,value) in enumerate(keys) if name==law]
        (risk,_),value=min(candidates,key=lambda item:item[0][0])
        return dict(profiled_value=value,cone_mse=risk,
                    unrestricted_span_floor=min(errors[1] for errors,_ in candidates))
    result={}
    for law in ("constant","exponential"):
        if not any(k[0]==law for k in keys):
            continue
        pooled=best_law(np.vstack(blocks)/np.sqrt(len(counts)),law)
        groupwise={g:best_law(np.vstack([b for b,s in zip(blocks,active) if s["group"]==g]),law)
                   for g in counts}
        result[law]=dict(pooled=pooled,per_group=groupwise,
                         group_specific_cone_mse=float(np.mean([x["cone_mse"] for x in groupwise.values()])))
    return result
