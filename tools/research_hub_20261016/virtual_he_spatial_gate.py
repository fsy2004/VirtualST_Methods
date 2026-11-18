"""Locally mix two predicted molecular fields before a linear capture measurement."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import torch
from torch import Tensor

from tools.research_hub_20261016.virtual_he_capture import CaptureProjector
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


@dataclass
class PartitionedCounts:
    mean: Tensor    # [2,spots,genes], ordered from low to high context
    burst: Tensor
    image_context: Tensor
    mean_totals: Tensor | None = None
    burst_totals: Tensor | None = None

    def mix(self, endpoints):
        weights=endpoints.to(self.mean).reshape(2,1,1)
        return torch.lerp(self.mean,self.burst,weights).sum(0)

    def balanced_fields(self):
        """Measured projections of four nonnegative fields with specified whole-grid gene totals."""
        m,b=self.mean.sum(0),self.burst.sum(0)
        mt,bt=self.mean_totals.sum(0),self.burst_totals.sum(0)
        def hybrid(low_arm,high_arm,low_total,high_total,share):
            raw=low_arm+high_arm
            raw_total=low_total+high_total
            reference=torch.lerp(m,b,share)
            total=torch.lerp(mt,bt,share)
            # Keep all assigned mass up to the gene budget. Distribute a
            # shortfall according to the reference gene's spatial profile.
            keep=torch.where(raw_total>total,total/torch.where(raw_total>0,raw_total,1.),1.)
            fill=(total-raw_total).clamp_min(0)/torch.where(total>0,total,1.)
            return keep*raw+fill*reference
        high_burst=hybrid(self.mean[0],self.burst[1],self.mean_totals[0],self.burst_totals[1],
                          self.image_context)
        low_burst=hybrid(self.burst[0],self.mean[1],self.burst_totals[0],self.mean_totals[1],
                         1-self.image_context)
        return torch.stack((m,high_burst,low_burst,b))


def spatial_columns(mean,burst,image,capture,spacing,tissue=None,efficiency=1.,
                    territories=None,gene_indices=None,include_total=False):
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
    packed,spots=partition_capture(capture,local,include_total)
    args=(image,packed,spacing,tissue,efficiency,territories,gene_indices)
    low_high_mean=mean(*args).unflatten(0,(2,spots))
    low_high_burst=burst(*args).unflatten(0,(2,spots))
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


def fit_balanced_gate(sections, shrinkage=0.):
    """A simplex fit to the two complete arms and the two budgeted hybrids."""
    counts={}
    for section in sections:
        if section["entries"]:
            group=section["group"]
            counts[group]=counts.get(group,0)+section["entries"]
    if not counts or shrinkage<0:
        raise ValueError("A balanced gate needs observed held-group entries and nonnegative shrinkage")
    rows=[(s["group"],np.asarray(s["balanced_qr"],dtype=float)) for s in sections if s["entries"]]
    system=np.vstack([r/np.sqrt(len(counts)*counts[g]) for g,r in rows])
    # m is the affine origin. Columns encode the three remaining corners.
    x=np.column_stack((np.zeros(len(system)),system[:,:3]))
    target=system[:,3]
    uniform=x[:,3]
    energy=float(uniform@uniform)
    choice=float(np.clip(uniform@target/energy,0,1)) if energy else 0.
    coeff=np.array([1-choice,0.,0.,choice])
    reg=np.zeros((2,4))
    hybrid_energy=float((x[:,1:3]**2).sum())
    reg[0,1]=reg[1,2]=np.sqrt(shrinkage*hybrid_energy)
    design=np.vstack((x,reg))
    rhs=np.r_[target,0.,0.]
    left,singular,right=np.linalg.svd(design,full_matrices=False)
    rank=int(np.sum(singular>np.finfo(float).eps*max(design.shape)*singular[0]))
    design=singular[:rank,None]*right[:rank]
    rhs=left[:,:rank].T@rhs
    best=np.linalg.norm(rhs-design@coeff)
    for size in range(1,5):
        for face in combinations(range(4),size):
            base=design[:,face[0]]
            other=list(face[1:])
            trial=np.zeros(4)
            if other:
                trial[other]=np.linalg.lstsq(design[:,other]-base[:,None],rhs-base,rcond=None)[0]
            trial[face[0]]=1-trial.sum()
            score=np.linalg.norm(rhs-design@trial)
            if np.all(trial>=0) and score<best-np.finfo(float).eps*8*(np.linalg.norm(rhs)+singular[0]):
                coeff,best=trial,score
    risks={g:np.zeros(3) for g in counts}
    variants=np.column_stack((np.zeros(3),np.array([0.,0.,1.]),coeff[1:]))
    for group,r in rows:
        err=r[:,:3]@variants-r[:,3,None]
        risks[group]+=(err**2).sum(0)/counts[group]
    def label(v):
        return dict(zip(("mean","burst","stack"),map(float,v)))
    return dict(kind="mass_balanced_spatial",coefficients=coeff.tolist(),shrinkage=shrinkage,
                group_risks={g:label(v) for g,v in risks.items()},
                gate_fitting_risk=label(np.mean(list(risks.values()),axis=0)),
                contrast_energy=energy,design_gram=(x.T@x).tolist(),observed_entries=counts)
