"""Bounded morphology-conditioned principal-polar frames and chart proposals.

The custom adjoint is FIRST ORDER ONLY. It differentiates the SPD square root
through a Sylvester solve, never through an eigenvector derivative. Inventory
is fixed H-only input. This module performs no fitting, source I/O or decoding.
"""
import math

import torch

from .contracts import FieldSpec,bounded,cpu64


def _spec(spec):
    if type(spec) is not FieldSpec:raise TypeError('Owned FieldSpec required')


def _finite(value,name):
    if not bool(torch.isfinite(value.detach()).all()):
        raise FloatingPointError('Nonfinite local field '+name)
    return value


def _chart_norms(value):
    """Per-chart Frobenius norms without squaring unscaled large entries."""
    maximum=value.abs().amax(dim=(-2,-1),keepdim=True)
    divisor=torch.where(maximum==0,torch.ones_like(maximum),maximum)
    return torch.linalg.vector_norm(value/divisor,dim=(-2,-1),keepdim=True)*maximum


def _charts(value,spec,name,*,enforce_ball):
    shape=(spec.morphotypes,spec.global_dim-spec.local_dim,spec.local_dim)
    bounded(shape,spec,name)
    cpu64(value,shape,name)
    if enforce_ball and bool((_chart_norms(value.detach())>spec.beta).any()):
        raise ValueError('Every chart Frobenius norm must be <= beta')
    return value


def _workspaces(n,spec):
    # FieldSpec is an individual-array bound, not a process-RSS claim. Forward
    # and saved first-order adjoint use only these shapes and smaller arrays.
    for shape,name in (((n,spec.morphotypes),'inventory'),
            ((spec.morphotypes,spec.global_dim-spec.local_dim,spec.local_dim),'chart parameters'),
            ((n,spec.global_dim-spec.local_dim,spec.local_dim),'mixed charts'),
            ((n,spec.local_dim,spec.local_dim),'root and Sylvester workspace'),
            ((n,spec.global_dim,spec.local_dim),'local frames and frame adjoints')):
        bounded(shape,spec,name)


class _PrincipalFrames(torch.autograd.Function):
    @staticmethod
    def forward(ctx,inventory,charts,spec):
        n=inventory.shape[0];k=spec.local_dim
        mixed=torch.einsum('nc,crk->nrk',inventory,charts)
        identity=torch.eye(k,dtype=torch.float64)
        E=torch.cat((identity.expand(n,-1,-1),mixed),dim=1)
        gram=_finite(identity+mixed.transpose(-2,-1)@mixed,'root Gram')
        eigenvalues,basis=torch.linalg.eigh(gram)
        if not bool(torch.isfinite(eigenvalues).all()) or bool((eigenvalues<=0).any()):
            raise FloatingPointError('Principal chart root must remain numerically SPD')
        roots=eigenvalues.sqrt()
        inverse=(basis/roots.unsqueeze(-2))@basis.transpose(-2,-1)
        frames=_finite(E@inverse,'principal frames')
        ctx.spec=spec
        # Saving the actual input tensors also enforces their version checks
        # if a caller changes inventory/charts between forward and reversal.
        ctx.save_for_backward(inventory,charts,E,frames,basis,roots,inverse)
        return frames

    @staticmethod
    def backward(ctx,frame_adjoint):
        if torch.is_grad_enabled():
            raise RuntimeError('local_frames supports first-order VJP only; higher-order gradients are unsupported')
        inventory,charts,E,frames,basis,roots,inverse=ctx.saved_tensors
        spec=ctx.spec;n=inventory.shape[0];_workspaces(n,spec)
        cpu64(frame_adjoint,(n,spec.global_dim,spec.local_dim),'frame adjoint')
        # R X + X R = sym(F^T H R^-1). R's eigenvalue sums are
        # mathematically >=2, including S=0 and other repeated spectra.
        rhs=frames.transpose(-2,-1)@frame_adjoint@inverse
        rhs=(rhs+rhs.transpose(-2,-1))*.5
        rotated=basis.transpose(-2,-1)@rhs@basis
        denominator=roots.unsqueeze(-1)+roots.unsqueeze(-2)
        X=basis@(rotated/denominator)@basis.transpose(-2,-1)
        grad_E=frame_adjoint@inverse-2.*(E@X)
        mixed_adjoint=grad_E[:,spec.local_dim:,:]
        chart_adjoint=torch.einsum('nc,nrk->crk',inventory,mixed_adjoint)
        return None,_finite(chart_adjoint,'chart adjoint'),None


def local_frames(inventory,S,*,spec):
    """Return F[N,D,K]=[I;sum(c*S)](I+S_i^T S_i)^(-1/2).

    inventory is a detached CPU64 simplex[N,C], checked to absolute 1e-12 row
    sum tolerance. S is a finite CPU64 Tensor/Parameter[C,D-K,K] with each
    Frobenius norm <= beta. Only S receives first-order gradients. Higher-order
    autograd is explicitly unsupported; no chart fitting or normalization occurs.
    """
    _spec(spec)
    if type(inventory) is not torch.Tensor or inventory.ndim!=2 or inventory.shape[0]<1:
        raise ValueError('Nonempty detached inventory[N,C] required')
    n=inventory.shape[0];_workspaces(n,spec)
    cpu64(inventory,(n,spec.morphotypes),'fixed inventory')
    if inventory.requires_grad or inventory.grad_fn is not None:
        raise ValueError('Morphotype inventory must be detached and fixed')
    if bool((inventory<0).any()) or not torch.allclose(inventory.sum(1),torch.ones(n,dtype=torch.float64),atol=1e-12,rtol=0.):
        raise ValueError('Nonnegative simplex inventory rows required')
    _charts(S,spec,'chart parameters',enforce_ball=True)
    return _PrincipalFrames.apply(inventory,S,spec)


def project_charts(S,gradient,learning_rate,*,spec):
    """Detached Euclidean SGD proposal, then one Frobenius ball per chart.

    This is the simultaneous-update proposal only, with no Adam state, fitting,
    acceptance check or input mutation. The exactly zero proposal stays zero.
    """
    _spec(spec)
    _charts(S,spec,'chart parameters',enforce_ball=True)
    _charts(gradient,spec,'chart gradient',enforce_ball=False)
    if type(learning_rate) not in (int,float) or not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError('Finite positive chart learning rate required')
    with torch.no_grad():
        proposal=_finite(S.detach()-float(learning_rate)*gradient.detach(),'Euclidean chart proposal')
        maximum=proposal.abs().amax(dim=(-2,-1),keepdim=True)
        scaled=proposal/torch.where(maximum==0,torch.ones_like(maximum),maximum)
        lengths=torch.linalg.vector_norm(scaled,dim=(-2,-1),keepdim=True)
        divisor=torch.where(lengths==0,torch.ones_like(lengths),lengths)
        radius=float(spec.beta)/divisor
        # Compare maximum*length to beta without forming an overflowing norm.
        # An enormous finite proposal still projects onto its original ray.
        projected=_finite(torch.where(maximum>radius,scaled*radius,proposal),'projected chart proposal')
        # A radial product can round just outside the ball. Correct only those
        # numerical boundary violations; interior/zero proposals stay exact.
        norms=_chart_norms(projected)
        divisor=torch.where(norms==0,torch.ones_like(norms),norms)
        factors=torch.where(norms>spec.beta,(float(spec.beta)/divisor)*(1.-8.*torch.finfo(torch.float64).eps),torch.ones_like(norms))
        projected=_finite(projected*factors,'bounded chart proposal')
        if bool((_chart_norms(projected)>spec.beta).any()):
            raise FloatingPointError('Projected chart exceeds beta after finite rounding correction')
        return projected
