"""B06 candidate: semantic error budgets with a shared-reference factor.

Finite, equal-area, fixed-program H&E-defined episodes of at most 24 atoms.
This is a proposed task mechanism, not established novelty or biological validity.
The neural head learns a score geometry. It is not a proven biological noise law.
Exact rational inference treats supplied finite floats as their exact binary
values. No tolerance is used to call an unsafe boundary safe. Calibration covers
error-mask cost, NOT RNA residuals or confidence intervals for true expression.

Research/conditions: literature/mechanism_n3_b06.md. No third-party source copied.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
import re
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as torch_f

try:  # Support both project script imports and namespace-package imports.
    from .method_contract import UNKNOWN as UNKNOWN_IDS
except ImportError:
    from method_contract import UNKNOWN as UNKNOWN_IDS

MAX_ATOMS = 24
SCORE_FAMILIES = {'shared_reference','residual_shared_reference','marginal_max','marginal_sum'}


def _fraction(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not Boolean")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Real) and math.isfinite(float(value)):
        return Fraction.from_float(float(value))
    raise ValueError(f"{name} must be a finite real number or Fraction")


def _ids(values, name):
    if not isinstance(values,(list,tuple)):
        raise ValueError(f"{name} must be an explicit list/tuple, not a scalar or unordered container")
    result = tuple(values)
    placeholders = UNKNOWN_IDS | {'missing','unassigned','unavailable'}
    for value in result:
        if not isinstance(value, str) or value != value.strip() or not value:
            raise ValueError(f"Known {name} required")
        tokens = set(re.split(r'[^a-z0-9]+', value.lower()))
        if value.lower() in placeholders or tokens & placeholders or value.lower().startswith('unknown'):
            raise ValueError(f"Known {name} required")
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate {name}")
    return result


def _geometry(margins, directions, scales, reference_scale, *, allow_empty=False):
    m = tuple(_fraction(v,'margin') for v in margins)
    d = tuple(directions)
    s = tuple(_fraction(v,'atom scale') for v in scales)
    sr = _fraction(reference_scale,'reference scale')
    if (not allow_empty and not m) or len(m) > MAX_ATOMS:
        raise ValueError(f"A predeclared episode must contain 1 to {MAX_ATOMS} candidate atoms")
    if len(d) != len(m) or len(s) != len(m):
        raise ValueError("Geometry lengths must agree")
    if any(not isinstance(v,Integral) or isinstance(v,bool) or v not in (-1,1) for v in d):
        raise ValueError("Directions must be integer +1 or -1")
    if any(v <= 0 for v in m+s) or sr <= 0:
        raise ValueError("Margins and scales must be strictly positive")
    return m,tuple(int(v) for v in d),s,sr


def _uniform_areas(areas, n):
    values = tuple(_fraction(v,'atom area') for v in areas)
    if len(values) != n or any(v <= 0 for v in values):
        raise ValueError("Positive area required for every atomic support")
    if values and any(v != values[0] for v in values):
        raise ValueError("Exact oracle supports equal-area atoms only")
    return values


@dataclass(frozen=True)
class FlipCertificate:
    energy: Fraction
    reference_witness: Fraction | None
    witness_indices: tuple[int,...]
    k: int
    n_atoms: int
    intervals_checked: int
    arithmetic: str = 'exact_rational'


def _solve_exact(m,d,s,sr,k):
    """Exact 1D lower envelope; a global minimum, not a heuristic witness."""
    n=len(m)
    if k == 0:
        return FlipCertificate(Fraction(0),Fraction(0),(),0,n,1)
    knots={m[i]/d[i] for i in range(n)}
    if k < n:
        for i in range(n):
            for j in range(i):
                denominator=d[i]*s[j]-d[j]*s[i]
                if denominator:
                    knots.add((m[i]*s[j]-m[j]*s[i])/denominator)
    edges=[None]+sorted(knots)+[None]
    best=None
    checked=0
    for lo,hi in zip(edges,edges[1:]):
        sample = hi-1 if lo is None else lo+1 if hi is None else (lo+hi)/2
        h=[max(m[i]-d[i]*sample,Fraction(0))/s[i] for i in range(n)]
        chosen=tuple(sorted(range(n),key=lambda i:(h[i],i))[:k])
        active=[i for i in chosen if m[i]-d[i]*sample>0]
        a=1/sr**2 + sum((1/s[i]**2 for i in active),Fraction(0))
        b=sum((m[i]*d[i]/s[i]**2 for i in active),Fraction(0))
        t=b/a
        if lo is not None:t=max(t,lo)
        if hi is not None:t=min(t,hi)
        # Evaluate original hinges at the candidate, including closed boundaries.
        value=t*t/sr**2+sum((max(m[i]-d[i]*t,Fraction(0))**2/s[i]**2 for i in chosen),Fraction(0))
        checked+=1
        if best is None or (value,t,chosen)<best:
            best=(value,t,chosen)
    return FlipCertificate(best[0],best[1],best[2],k,n,checked)


def semantic_error_score(margins,directions,atom_scales,reference_scale,error_mask):
    """Minimum energy that can cause every OBSERVED error; other atoms unrestricted.

    Error mask is measured d_i*Delta_i <= tau. It must never select the episode.
    This label-using function belongs only to independent calibration/evaluation.
    """
    m,d,s,sr=_geometry(margins,directions,atom_scales,reference_scale,allow_empty=True)
    mask=tuple(error_mask)
    if len(mask)!=len(m) or any(not isinstance(v,(bool,np.bool_)) for v in mask):
        raise ValueError("One explicit Boolean measured error per candidate atom is required")
    idx=[i for i,v in enumerate(mask) if v]
    if not idx:return Fraction(0)
    return _solve_exact(tuple(m[i] for i in idx),tuple(d[i] for i in idx),
                        tuple(s[i] for i in idx),sr,len(idx)).energy


def minimum_flip_energy(margins,directions,atom_scales,reference_scale,*,k,atom_areas):
    """Least exact energy to make at least k of these equal-area atoms wrong.

    O(n^2) breakpoints and O(n^3 log n) naive rational operations. Strict n<=24.
    Real full-slide scaling is not claimed; no RNA, error masks or calibration
    labels are accepted by this inference oracle.
    """
    m,d,s,sr=_geometry(margins,directions,atom_scales,reference_scale)
    _uniform_areas(atom_areas,len(m))
    if not isinstance(k,Integral) or isinstance(k,bool) or not 1<=k<=len(m):
        raise ValueError("k must be an integer from 1 to the candidate atom count")
    return _solve_exact(m,d,s,sr,int(k))


def semantic_marginal_score(margins,directions,atom_scales,reference_scale,error_mask,*,mode):
    """Direct max/sum costs; each single-atom cost m_i^2/(sigma_i^2+sigma_R^2).

    Both are monotone semantic scores without a true-error independence claim.
    Their calibration budget must be matched to their own order-statistic oracle.
    """
    m,d,s,sr=_geometry(margins,directions,atom_scales,reference_scale,allow_empty=True)
    mask=tuple(error_mask)
    if mode not in {'max','sum'} or len(mask)!=len(m) or any(not isinstance(v,(bool,np.bool_)) for v in mask):
        raise ValueError("Specify max/sum mode and complete Boolean error mask")
    values=[m[i]**2/(s[i]**2+sr**2) for i in range(len(m)) if mask[i]]
    return max(values,default=Fraction(0)) if mode=='max' else sum(values,Fraction(0))


def marginal_flip_energy(margins,directions,atom_scales,reference_scale,*,k,atom_areas,mode):
    """Minimum max/sum score of a k-error subset; exact direct baseline."""
    m,d,s,sr=_geometry(margins,directions,atom_scales,reference_scale)
    _uniform_areas(atom_areas,len(m))
    if mode not in {'max','sum'} or not isinstance(k,Integral) or isinstance(k,bool) or not 1<=k<=len(m):
        raise ValueError("Valid mode and integer 1<=k<=n required")
    values=sorted(m[i]**2/(s[i]**2+sr**2) for i in range(len(m)))
    return values[k-1] if mode=='max' else sum(values[:k],Fraction(0))


def full_residual_score(contrast_residuals,atom_scales,reference_scale):
    """Direct full-contrast Mahalanobis score, a stronger object than an error mask.

    Closed form min_t t^2/sigma_R^2+sum_i(r_i+t)^2/sigma_i^2. This does not
    independently establish an expression confidence interval or Gaussian truth.
    """
    r=tuple(_fraction(v,'contrast residual') for v in contrast_residuals)
    s=tuple(_fraction(v,'atom scale') for v in atom_scales)
    sr=_fraction(reference_scale,'reference scale')
    if len(r)!=len(s) or len(r)>MAX_ATOMS or any(v<=0 for v in s) or sr<=0:
        raise ValueError("Matching finite residuals/positive scales and episode cap required")
    a=1/sr**2+sum((1/v**2 for v in s),Fraction(0))
    b=sum((rr/ss**2 for rr,ss in zip(r,s)),Fraction(0))
    c=sum((rr**2/ss**2 for rr,ss in zip(r,s)),Fraction(0))
    return c-b*b/a


@dataclass(frozen=True)
class SemanticBudget:
    q: Fraction | float
    n_patients: int
    alpha: Fraction
    assumptions: tuple[str,...]
    score_family: str = 'shared_reference'


def calibrate_semantic_budget(patient_scores,patient_ids,alpha,*,fixed_before_calibration,
                              patients_exchangeable,calibration_disjoint,score_family='shared_reference'):
    """One scalar error-set score per independent complete patient episode.

    Marginal P{I_new(E_true)<=q}>=1-alpha under the explicit assumptions; no
    per-calibration PAC guarantee and no arbitrary-shift guarantee. q is ENERGY,
    not a radius. An unavailable corrected order statistic returns +infinity.
    Declarations express assumptions; identity and actual data uses need auditing.
    """
    if any(v is not True for v in (fixed_before_calibration,patients_exchangeable,calibration_disjoint)):
        raise ValueError("Fixed policy/model, exchangeable patients and disjoint calibration must be declared")
    if score_family not in SCORE_FAMILIES:raise ValueError("Known fixed score family required")
    ids=_ids(patient_ids,'source patient ID')
    scores=tuple(_fraction(v,'patient score') for v in patient_scores)
    a=_fraction(alpha,'alpha')
    if not ids or len(ids)!=len(scores) or any(v<0 for v in scores) or not 0<a<1:
        raise ValueError("Complete nonnegative patient scores and 0<alpha<1 required")
    rank=math.ceil((len(ids)+1)*(1-a))
    q=sorted(scores)[rank-1] if rank<=len(ids) else math.inf
    return SemanticBudget(q,len(ids),a,(
        'One predeclared H&E-only episode of at most 24 atoms per source patient',
        'Calibration and new patients exchangeable; model/score/candidate rule fixed independently',
        'Calibration patients disjoint from all model fitting and episode-rule construction',
        'Marginal decision budget coverage; no RNA interval or arbitrary-shift guarantee'),score_family)


@dataclass(frozen=True)
class SemanticGeometry:
    atom_ids: tuple[str,...]
    margins: tuple[float,...]
    directions: tuple[int,...]
    atom_scales: tuple[float,...]
    reference_scale: float
    atom_areas: tuple[float,...]


@dataclass(frozen=True)
class SemanticCandidate:
    candidate_id: str
    atom_ids: tuple[str,...]


@dataclass(frozen=True)
class SemanticSelection:
    selected_candidate_ids: tuple[str,...]
    atom_ids: tuple[str,...]
    atom_directions: tuple[int,...]
    rejections: dict[str,str]
    certificates: dict[str,FlipCertificate]
    eta: Fraction
    score_family: str
    guarantee_scope: str = 'Marginal new-patient episode tail risk under calibration assumptions'


def select_semantic_reports(geometry,candidates,ordered_ids,budget,eta):
    """Visit a fixed complete candidate order; retain disjoint pure-direction sets.

    A region is only a compression of its original atomic claims. Selection uses
    exact J(S,floor(eta*|S|)+1)>q, with equality rejected. All selected regions
    share the same patient energy event. Overlaps are skipped, not double counted.
    """
    m,d,s,sr=_geometry(geometry.margins,geometry.directions,geometry.atom_scales,
                       geometry.reference_scale,allow_empty=True)
    atoms=_ids(geometry.atom_ids,'atom ID')
    if len(atoms)!=len(m):raise ValueError("Atom IDs must match geometry")
    areas=_uniform_areas(geometry.atom_areas,len(atoms))
    eta=_fraction(eta,'eta')
    if not 0<=eta<1:raise ValueError("eta must be in [0,1)")
    if not isinstance(budget,SemanticBudget):raise ValueError("SemanticBudget required")
    if budget.n_patients<1 or not 0<_fraction(budget.alpha,'budget alpha')<1 or not budget.assumptions:
        raise ValueError("A budget must retain calibration units and assumptions")
    if budget.score_family not in SCORE_FAMILIES:raise ValueError("Unknown budget score family")
    infinite=isinstance(budget.q,float) and budget.q==math.inf
    q=math.inf if infinite else _fraction(budget.q,'budget energy')
    if q<0:raise ValueError("Budget energy must be nonnegative")
    cids=_ids([c.candidate_id for c in candidates],'candidate ID')
    order=_ids(ordered_ids,'ordered candidate ID')
    if set(cids)!=set(order):raise ValueError("Supply the full predeclared candidate family and order")
    by_id=dict(zip(cids,candidates));index={a:i for i,a in enumerate(atoms)}
    seen_supports=set()
    for c in candidates:
        support=_ids(c.atom_ids,'candidate atom ID')
        if not support or not set(support)<=set(atoms):raise ValueError("Candidate support must be known and nonempty")
        key=frozenset(support)
        if key in seen_supports:raise ValueError("Renamed duplicate candidate support")
        seen_supports.add(key)
        if len({d[index[a]] for a in support})!=1:raise ValueError("A compressed region must have one fixed atomic direction")
    selected=[];used=set();reject={};certs={}
    for cid in order:
        c=by_id[cid]
        if used & set(c.atom_ids):reject[cid]='overlap_with_selected_atoms';continue
        if infinite:reject[cid]='infinite_calibration_budget';continue
        idx=[index[a] for a in c.atom_ids]
        k=math.floor(eta*len(idx))+1
        if budget.score_family in {'shared_reference','residual_shared_reference'}:
            cert=minimum_flip_energy([m[i] for i in idx],[d[i] for i in idx],[s[i] for i in idx],sr,
                                     k=k,atom_areas=[areas[i] for i in idx])
        else:
            mode=budget.score_family.removeprefix('marginal_')
            energy=marginal_flip_energy([m[i] for i in idx],[d[i] for i in idx],[s[i] for i in idx],sr,
                                        k=k,atom_areas=[areas[i] for i in idx],mode=mode)
            values=[m[i]**2/(s[i]**2+sr**2) for i in idx]
            witness=tuple(sorted(range(len(idx)),key=lambda j:(values[j],j))[:k])
            cert=FlipCertificate(energy,None,witness,k,len(idx),0,'exact_rational_'+mode)
        certs[cid]=cert
        if cert.energy>q:selected.append(cid);used.update(c.atom_ids)
        else:reject[cid]='tail_error_energy_not_strictly_above_budget'
    kept=tuple(a for a in atoms if a in used)
    return SemanticSelection(tuple(selected),kept,tuple(d[index[a]] for a in kept),reject,certs,eta,budget.score_family)


class SharedReferenceGeometryHead(nn.Module):
    """Feature-only positive scale heads; frozen mean/direction supplies margins.

    No claim that output scales equal biological error standard deviations.
    The reference representation pools only explicitly allowed reference images.
    """
    def __init__(self,in_features,hidden_dim=32,scale_floor=1e-3):
        super().__init__()
        if in_features<1 or hidden_dim<1 or not math.isfinite(scale_floor) or scale_floor<=0:
            raise ValueError("Positive dimensions and finite scale floor required")
        self.in_features=in_features;self.scale_floor=scale_floor
        self.atom_head=nn.Sequential(nn.Linear(in_features,hidden_dim),nn.SiLU(),nn.Linear(hidden_dim,1))
        self.reference_head=nn.Sequential(nn.Linear(in_features,hidden_dim),nn.SiLU(),nn.Linear(hidden_dim,1))

    def forward(self,atom_features,reference_features,reference_weights=None):
        for x in (atom_features,reference_features):
            if x.ndim!=2 or x.shape[1]!=self.in_features or x.shape[0]<1 or not torch.isfinite(x).all():
                raise ValueError("Finite nonempty feature matrices with matching feature dimension required")
        if reference_weights is None:
            w=reference_features.new_full((reference_features.shape[0],),1/reference_features.shape[0])
        else:
            w=reference_weights
            if w.ndim!=1 or w.shape[0]!=reference_features.shape[0] or not torch.isfinite(w).all() or torch.any(w<0) or w.sum()<=0:
                raise ValueError("Valid fixed reference weights required")
            if not torch.isfinite(w.sum()):raise ValueError("Reference weight total must be finite")
            w=w/w.sum()
        pooled=(reference_features*w[:,None]).sum(0)
        result={'atom_scales':torch_f.softplus(self.atom_head(atom_features).squeeze(-1))+self.scale_floor,
                'reference_scale':torch_f.softplus(self.reference_head(pooled).squeeze(-1))+self.scale_floor}
        if any(not torch.isfinite(v).all() for v in result.values()):raise ValueError("Nonfinite geometry head output")
        return result


def shared_reference_probit_nll(margins,directions,atom_scales,reference_scale,error_mask,
                                quadrature_points=20):
    """Train a score shape via approximate shared-factor Bernoulli-mask likelihood.

    Frozen mean/directions/margins should come from independently fitted prediction
    data. Gauss-Hermite quadrature is differentiable but approximate: it provides
    neither calibration nor a claim that the assumed Gaussian factor is correct.
    Returns one whole-episode negative log likelihood (patients averaged outside).
    """
    if not isinstance(quadrature_points,int) or quadrature_points<3:
        raise ValueError("At least three predeclared quadrature points required")
    if margins.requires_grad or directions.requires_grad:
        raise ValueError("Selection margins and directions must be frozen/detached during geometry training")
    if margins.ndim!=1 or not margins.numel() or margins.shape!=directions.shape or margins.shape!=atom_scales.shape or error_mask.shape!=margins.shape:
        raise ValueError("One margin, direction, scale and error label per atom required")
    if any(not torch.isfinite(x).all() for x in (margins,directions,atom_scales,reference_scale)):
        raise ValueError("All geometry values must be finite")
    if torch.any(margins<=0) or torch.any(atom_scales<=0) or reference_scale.numel()!=1 or reference_scale<=0:
        raise ValueError("Positive candidate margins and scales required")
    if torch.any((directions!=1)&(directions!=-1)) or error_mask.dtype!=torch.bool:
        raise ValueError("Directions +/-1 and Boolean measured error mask required")
    nodes,weights=np.polynomial.hermite.hermgauss(quadrature_points)
    z=margins.new_tensor(nodes*math.sqrt(2.))
    logw=margins.new_tensor(np.log(weights)-.5*math.log(math.pi))
    t=reference_scale*z
    argument=(directions[:,None]*t[None,:]-margins[:,None])/atom_scales[:,None]
    logp=torch.where(error_mask[:,None],torch.special.log_ndtr(argument),torch.special.log_ndtr(-argument))
    loss=-torch.logsumexp(logw+logp.sum(0),dim=0)
    if not torch.isfinite(loss):raise ValueError("Nonfinite likelihood; rescale/review frozen geometry")
    return loss
