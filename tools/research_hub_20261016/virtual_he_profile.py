"""Patient-weighted variable projection for H-derived source and capacity responses.

The fixed base predictor supplies two columns at each physical shape. Both arms
score exactly the same explored shapes. Only global H-query parameters enter a
saved predictor. The nonlinear search has a finite budget and box.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import lsq_linear
import torch
from torch import nn

from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig)


@dataclass
class LinearFit:
    weights: np.ndarray
    risk: float


def _score(matrix, weights, target):
    residual = matrix @ weights - target
    return LinearFit(weights, float(residual @ residual))


def profile_amplitudes(mean, burst, target):
    """Exact two-ray nonnegative least squares, including faces and zero rank."""
    matrix = np.column_stack((mean, burst))
    def ray(column):
        norm = column @ column
        return max(0., float(column @ target / norm)) if norm > 0 else 0.
    baseline = _score(matrix, np.array([ray(mean), 0.]), target)
    fits = [baseline, _score(matrix, np.array([0., ray(burst)]), target)]
    weights, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    if rank == 2 and np.all(weights >= 0):
        fits.append(_score(matrix, weights, target))
    return baseline, min(fits, key=lambda fit: fit.risk)


def tangent_contrast(target, mean, burst, mean_fit, shape_derivatives):
    """Weighted, local contrast after projecting off the unrestricted mean tangent."""
    scale = mean_fit.weights[0]
    nuisance = np.column_stack((mean, scale * shape_derivatives))
    basis, singular, _ = np.linalg.svd(nuisance, full_matrices=False)
    threshold = np.finfo(float).eps * max(nuisance.shape) * singular[0]
    rank = int((singular > threshold).sum())
    basis = basis[:, :rank]
    contrast = scale * (burst - mean)
    outside = contrast - basis @ (basis.T @ contrast)
    residual = target - scale * mean
    norm = float(outside @ outside)
    slope = float(outside @ residual)
    raw_norm = float(contrast @ contrast)
    fraction = np.clip(slope / norm, 0., 1.) if norm > threshold**2 else 0.
    return dict(nuisance_rank=rank, contrast_squared_norm=raw_norm,
                residual_contrast_squared_norm=norm,
                residual_energy_fraction=norm/raw_norm if raw_norm else 0.,
                local_mixture_fraction=float(fraction),
                local_tangent_risk_reduction=float(2*fraction*slope-fraction**2*norm))


def fit_physical_columns(columns, weighted_target, lower, upper, *, rounds=6,
                         trust_radius=.5, derivative_step=.03):
    """Profile a shared two-column response family at box-constrained physical shapes.

    columns(shape) returns patient-weighted native mean-drive and burst counts.
    Search uses profiled residual secants, a joint bounded least-squares proposal
    and coordinate moves. Every proposed shape is scored for both arms, including
    proposals from the other arm. The objective uses the actual re-evaluated mean.
    """
    target = np.asarray(weighted_target, dtype=float)
    lower, upper = (np.asarray(bound, dtype=float) for bound in (lower,upper))
    if (target.ndim != 1 or not len(target) or lower.ndim != 1 or lower.shape != upper.shape
            or np.any(lower>0) or np.any(upper<0) or rounds<0 or min(trust_radius,derivative_step)<=0):
        raise ValueError("A nonempty weighted target and a physical search box containing zero are required")
    active = np.flatnonzero(lower < upper)
    visited = {}
    evaluations = 0

    @lru_cache(maxsize=6)
    def evaluate(key):
        nonlocal evaluations
        mean, burst = (np.asarray(col, dtype=float) for col in columns(np.asarray(key)))
        if mean.shape != target.shape or burst.shape != target.shape:
            raise ValueError("Native response columns must align with observed entries")
        fits = profile_amplitudes(mean, burst, target)
        evaluations += 1
        return np.column_stack((mean,burst)), fits

    def visit(shape):
        key = tuple(np.clip(shape,lower,upper))
        if key not in visited:
            _, visited[key] = evaluate(key)
        return key

    def best(arm):
        return min(visited, key=lambda key: visited[key][arm].risk)

    def residual(key, arm):
        matrix, fits = evaluate(key)
        return matrix @ fits[arm].weights - target

    def ends(center, dim, step):
        left, right = center.copy(), center.copy()
        left[dim] = max(lower[dim],center[dim]-step)
        right[dim] = min(upper[dim],center[dim]+step)
        return left, right

    initial = visit(np.zeros_like(lower))
    radii = [trust_radius, trust_radius]
    history = []
    for _ in range(rounds if len(active) else 0):
        centers = [best(arm) for arm in (0,1)]
        for arm,key in enumerate(centers):
            center, radius = np.asarray(key), radii[arm]
            slopes = []
            for dim in active:
                left,right = ends(center,dim,min(derivative_step,radius))
                slopes.append((residual(visit(right),arm)-residual(visit(left),arm))
                              /(right[dim]-left[dim]))
                for endpoint in ends(center,dim,radius):
                    visit(endpoint)
            jac = np.column_stack(slopes)
            lo = np.maximum(lower[active]-center[active],-radius)
            hi = np.minimum(upper[active]-center[active],radius)
            move = lsq_linear(jac,-residual(key,arm),bounds=(lo,hi),method="bvls")
            trial = center.copy()
            trial[active] += move.x
            visit(trial)
        scores = []
        for arm,key in enumerate(centers):
            current = best(arm)
            if visited[current][arm].risk >= visited[key][arm].risk:
                radii[arm] *= .5
            scores.append(visited[current][arm].risk)
        history.append(scores)

    selected = [best(arm) for arm in (0,1)]
    fit_evaluations = evaluations
    mean_key = selected[0]
    matrix, fits = evaluate(mean_key)
    slopes = []
    for dim in active:
        left,right = ends(np.asarray(mean_key),dim,derivative_step)
        slopes.append((evaluate(tuple(right))[0][:,0]-evaluate(tuple(left))[0][:,0])
                      /(right[dim]-left[dim]))
    derivatives = np.column_stack(slopes) if slopes else np.empty((len(target),0))
    diagnostic = tangent_contrast(target,matrix[:,0],matrix[:,1],fits[0],derivatives)
    diagnostic["at_box_boundary"] = bool(len(active) and np.any(
        (np.asarray(mean_key)[active]==lower[active])|(np.asarray(mean_key)[active]==upper[active])))
    result = {}
    for arm,name in enumerate(("mean","burst")):
        key = selected[arm]
        fit = visited[key][arm]
        result[name] = dict(shape=list(key),weights=fit.weights.tolist(),risk=fit.risk,
                            initial_profiled_risk=visited[initial][arm].risk)
    result.update(unique_shapes=len(visited),pair_evaluations=fit_evaluations,
                  diagnostic_pair_evaluations=evaluations-fit_evaluations,
                  rounds=history,lower=lower.tolist(),upper=upper.tolist(),
                  derivative_step=derivative_step,initial_radius=trust_radius,tangent=diagnostic)
    return result


def program_diversity_field(state):
    """Normalized program diversity on the full registered H grid."""
    programs = state.shape[0]
    if programs == 1:
        return torch.zeros_like(state[0])
    return ((1-state.square().sum(0))/(1-1/programs)).clamp(0,1)


def _native_pair(core, shape, image, masks, spacing, tissue, efficiency, territories,
                 mode, gene_indices=None, with_context=False):
    out = core.predict(image,masks,spacing,tissue=tissue,capture_efficiency=efficiency,
                       territories=territories,mode=mode,gene_indices=gene_indices,
                       physical_shape=shape,burst_reference="matched_mean")
    counts = out["burst_reference_counts"], out["counts"]
    if with_context:
        state,density = out["program_state"],out["source_density"]
        total=density.sum()
        local=program_diversity_field(state)
        diversity=((local*density).sum()/torch.where(total>0,total,torch.ones_like(total))).clamp(0,1)
        return counts[0],counts[1],diversity
    return counts


class NativeTrainingRows:
    """Concatenate only acquired entries, preserving equal total weight per patient."""
    def __init__(self, specimens):
        self.groups = Counter()
        self.rows = []
        for specimen in specimens:
            capture = specimen["spot_masks"]
            coverage = capture.sum(0) if isinstance(capture,torch.Tensor) else capture.coverage()
            if bool((coverage>1+1e-6).any()):
                raise ValueError("Disjoint acquired capture masks are required during fitting")
            counts,mask = specimen["counts"],specimen["observed_mask"].bool()
            if counts.shape != mask.shape:
                raise ValueError("Count and observation mask shapes differ")
            size = int(mask.sum())
            if size:
                self.groups[specimen["group_id"]] += size
                self.rows.append((specimen,mask.detach()))
        if not self.rows:
            raise ValueError("At least one observed native count is required")
        self.weights = [1/math.sqrt(len(self.groups)*self.groups[s["group_id"]]) for s,_ in self.rows]
        self.target = np.concatenate([self.observed(s["counts"],mask,w)
                                      for (s,mask),w in zip(self.rows,self.weights)])

    @staticmethod
    def observed(value, mask, weight):
        if value.shape != mask.shape:
            raise ValueError("Prediction shape differs from fitting counts")
        return value[mask.to(value.device)].detach().to(dtype=torch.float64,device="cpu").numpy()*weight

    @staticmethod
    def pair(core,shape,s,mode):
        return _native_pair(core,shape,s["image"],s["spot_masks"],s["pixel_size_um"],
                            s["tissue"],s.get("capture_efficiency",1.),s.get("territories"),mode)

    @torch.no_grad()
    def columns(self,core,shape,mode):
        means,bursts=[],[]
        for (s,mask),w in zip(self.rows,self.weights):
            mean,burst=self.pair(core,shape,s,mode)
            means.append(self.observed(mean,mask,w))
            bursts.append(self.observed(burst,mask,w))
        return np.concatenate(means),np.concatenate(bursts)


class ProfiledNativePredictor(nn.Module):
    """Frozen base H-only predictor and the accepted population calibration."""
    def __init__(self, core, shape, weights, mode):
        super().__init__()
        self.core = core
        self.register_buffer("physical_shape",core.gene_logits.new_tensor(shape))
        self.register_buffer("weights",core.gene_logits.new_tensor(weights))
        self.mode = mode

    def forward(self, image, spot_masks, pixel_size_um, tissue=None, capture_efficiency=1.,
                territories=None, gene_indices=None):
        mean,burst = _native_pair(self.core,self.physical_shape,image,spot_masks,pixel_size_um,
                                  tissue,capture_efficiency,territories,self.mode,gene_indices)
        return self.weights[0]*mean + self.weights[1]*burst

    predict = forward

    def predict_pools(self,image,spot_masks,pixel_size_um,tissue=None,capture_efficiency=1.,
                      territories=None,gene_indices=None):
        """[3,spots,genes]: visible resident, surviving origin-mobile, deposited."""
        return self.predict_arrival_pools(image,spot_masks,pixel_size_um,tissue,capture_efficiency,
                                          territories,gene_indices)[0]

    def predict_arrival_pools(self,image,spot_masks,pixel_size_um,tissue=None,capture_efficiency=1.,
                              territories=None,gene_indices=None,*,ages=(),stages=1):
        """Return native pools plus [age, free/bound, spot, gene] deposited counts."""
        out=self.core.predict(image,spot_masks,pixel_size_um,tissue=tissue,
            capture_efficiency=capture_efficiency,territories=territories,mode=self.mode,
            gene_indices=gene_indices,physical_shape=self.physical_shape,pool_readout=True,
            arrival_ages=ages,arrival_stages=stages)
        resident,mean_free,mean_deposit,burst_free,burst_deposit=out["pool_counts"].unbind(0)
        pools=torch.stack((self.weights.sum()*resident,
                            self.weights[0]*mean_free+self.weights[1]*burst_free,
                            self.weights[0]*mean_deposit+self.weights[1]*burst_deposit))
        arrivals=out.get("arrival_counts")
        if arrivals is not None:
            arrivals=self.weights[0]*arrivals[:,0]+self.weights[1]*arrivals[:,1]
        return pools,arrivals

    def predict_with_context(self, image, spot_masks, pixel_size_um, tissue=None,
                             capture_efficiency=1., territories=None, gene_indices=None):
        mean,burst,context=_native_pair(self.core,self.physical_shape,image,spot_masks,pixel_size_um,
            tissue,capture_efficiency,territories,self.mode,gene_indices,with_context=True)
        return self.weights[0]*mean+self.weights[1]*burst,context


@torch.no_grad()
def fit_profiled_pair(core, specimens, *, log_bound=math.log(4.), mode=None,
                      rounds=6, trust_radius=.5, derivative_step=.03,
                      core_rounds=0, core_radius=.1):
    """Fit both restricted physical families. Counts are read only at fitting."""
    if core.config.burst_mode not in {"independent","shared","mixture"}:
        raise ValueError("A fitted or specified stochastic core is required")
    rows = NativeTrainingRows(specimens)
    bound=np.broadcast_to(np.asarray(log_bound,dtype=float), (2*core.config.programs-1,)).copy()
    report=fit_physical_columns(lambda shape: rows.columns(core,shape,mode),rows.target,-bound,bound,rounds=rounds,
                                trust_radius=trust_radius,derivative_step=derivative_step)
    report["observed_entries_per_group"]=dict(rows.groups)
    if core_rounds < 0 or core_radius <= 0:
        raise ValueError("Core refinement requires a nonnegative budget and positive radius")
    if core_rounds:
        return _refine_core_pair(core,rows,mode,report,core_rounds,core_radius,bound)
    predictors=[ProfiledNativePredictor(deepcopy(core).eval().requires_grad_(False),
                                        report[name]["shape"],report[name]["weights"],mode)
                for name in ("mean","burst")]
    return predictors[0],predictors[1],report


def _profile_gradients(core, shape, rows, mode, coefficients, arm, allowed_shape):
    """Replay specimens individually. Coefficients stay at their conditional optimum."""
    named = [(n,p) for n,p in core.named_parameters() if p.requires_grad]
    named.append(("physical_shape",shape))
    names,parameters = zip(*named)
    total = [torch.zeros_like(p) for p in parameters]
    auxiliary = [torch.zeros_like(p) for p in parameters]
    promoter_ids = [i for i,name in enumerate(names) if name.startswith("promoters.")]
    with torch.enable_grad():
        for (sample,mask),weight in zip(rows.rows,rows.weights):
            mean,burst=rows.pair(core,shape,sample,mode)
            valid=mask.to(mean.device)
            y=sample["counts"].to(mean.device)[valid].double()
            m,b=mean[valid].double(),burst[valid].double()
            residual=coefficients[0]*m+coefficients[1]*b-y
            loss=weight**2 * residual.square().sum()
            probe=arm==1 and bool(promoter_ids)
            gradients=torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=probe)
            for accumulator,gradient in zip(total,gradients):
                if gradient is not None:
                    accumulator.add_(gradient)
            if probe:
                # At zero burst weight its own parameters have zero envelope
                # gradient. Seek a column aligned with the fitting residual,
                # then solve NNLS again before accepting any update.
                alignment=2*weight**2*coefficients.sum()*(residual.detach()*(b-m)).sum()
                responses=torch.autograd.grad(alignment,[parameters[i] for i in promoter_ids],
                                              allow_unused=True)
                for i,gradient in zip(promoter_ids,responses):
                    if gradient is not None:
                        auxiliary[i].add_(gradient)
    total[-1].mul_(allowed_shape)
    if arm==0:
        prefixes=("program_map.","capacity_map.","activity_map.","histology.source_map.")
        auxiliary=[g if name.startswith(prefixes) or name=="physical_shape" else torch.zeros_like(g)
                   for name,g in zip(names,total)]
    return names,(total,auxiliary)


@torch.no_grad()
def _refine_core_pair(core, rows, mode, report, rounds, radius, bound):
    """Both families receive every evaluated backbone, shape and source-scale proposal."""
    work=deepcopy(core).eval()
    bounds=core.gene_logits.new_tensor(bound)
    arms=("mean","burst")
    best=[None,None]
    evaluations=0
    def score(shape,tag):
        nonlocal evaluations
        mean,burst=rows.columns(work,shape,mode)
        fits=profile_amplitudes(mean,burst,rows.target)
        evaluations+=1
        for i,fit in enumerate(fits):
            if best[i] is None or fit.risk<best[i][0].risk:
                best[i]=(fit,np.asarray(shape,dtype=float).copy(),
                         deepcopy(work.state_dict()),tag)
    for name in arms:
        score(report[name]["shape"],"physical_profile_"+name)
    radii=[radius,radius]
    history=[]
    for index in range(rounds):
        centers=list(best)
        for arm,(fit,center,state,_) in enumerate(centers):
            work.load_state_dict(state)
            shape=core.gene_logits.new_tensor(center).requires_grad_()
            names,directions=_profile_gradients(work,shape,rows,mode,fit.weights,arm,bounds>0)
            params=dict(work.named_parameters())
            for kind,gradients in zip(("joint","source_capacity" if arm==0 else "burst_alignment"),directions):
                norm=torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt().item()
                if not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite profiled update gradient")
                if norm==0.:
                    continue
                for fraction in (1.,.25):
                    step=-radii[arm]*fraction/norm
                    work.load_state_dict(state)
                    for name,gradient in zip(names[:-1],gradients[:-1]):
                        params[name].add_(gradient,alpha=step)
                    proposal=(shape+step*gradients[-1]).clamp(-bounds,bounds)
                    score(proposal.detach().cpu().double().numpy(),
                          f"{index}:{arms[arm]}:{kind}:{fraction}")
        history.append([item[0].risk for item in best])
        for arm in range(2):
            if best[arm][0].risk>=centers[arm][0].risk:
                radii[arm]*=.5
    predictors=[]
    report["fixed_core_arms"]={name:report[name] for name in arms}
    for name,(fit,shape,state,tag) in zip(arms,best):
        accepted=deepcopy(core).eval().requires_grad_(False)
        accepted.load_state_dict(state)
        predictors.append(ProfiledNativePredictor(accepted,shape,fit.weights,mode))
        report[name]=dict(shape=shape.tolist(),weights=fit.weights.tolist(),risk=fit.risk,
                          selected_proposal=tag)
    report["core_refinement"]=dict(rounds=history,pair_evaluations=evaluations,
                                   initial_radius=radius,
                                   scope="Eligible named parameters and box-constrained physical shape")
    return predictors[0],predictors[1],report


def profiled_payload(predictor):
    return dict(schema="virtualst.profiled_native.v1",config=asdict(predictor.core.config),
                core=predictor.core.state_dict(),shape=predictor.physical_shape,
                weights=predictor.weights,mode=predictor.mode)


def save_profiled_predictor(predictor, destination, metadata):
    required={"gene_ids","pixel_size_um","stain_convention","fitting_group_ids"}
    if not required<=metadata.keys() or len(metadata["gene_ids"])!=predictor.core.config.genes:
        raise ValueError("Ordered saved panel, scale, stain and fitting groups are required")
    torch.save(dict(**profiled_payload(predictor),metadata=metadata),destination)


def predictor_from_profiled_payload(payload):
    if payload["schema"]!="virtualst.profiled_native.v1":
        raise ValueError("Unsupported profiled predictor format")
    core=VirtualHETranscriptome(VirtualTranscriptomeConfig(**payload["config"]))
    core.to(dtype=payload["core"]["gene_logits"].dtype).load_state_dict(payload["core"])
    return ProfiledNativePredictor(core.requires_grad_(False),payload["shape"].tolist(),payload["weights"].tolist(),
                                   payload["mode"]).eval()


def load_profiled_predictor(source):
    payload=torch.load(source,map_location="cpu",weights_only=True)
    return predictor_from_profiled_payload(payload),payload["metadata"]
