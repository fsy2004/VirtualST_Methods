"""Analytic CPU64 native-count head. Full native means are resident, not streamed.

No image/model construction, optimization, autograd or biological input lives here.
The immutable sparse SupportOperator is the only earlier source dependency.
"""
from dataclasses import dataclass, field
import hashlib
import math
import numpy as np

from virtualst.he_st_measure_v001.operator import SupportOperator, frozen_array


class NumericalFailure(ValueError):
    """A finite positive CPU64 model/derivative cannot be represented."""


def _finite(x, label):
    if not np.isfinite(x).all():
        raise NumericalFailure(f"nonfinite {label}")
    return x


def _sum(x, axis=None):
    """Pairwise NumPy sums; contiguous final axes receive pairwise accumulation."""
    return np.sum(np.ascontiguousarray(x), axis=axis, dtype=np.float64)


def _softmax(x):
    # Subtracting a row shift changes neither logits nor the declared ridge state.
    with np.errstate(over="raise", invalid="raise", under="ignore", divide="raise"):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        out = e / _sum(e, axis=1)[:, None]
    if not np.isfinite(out).all() or np.any(out <= 0):
        raise NumericalFailure("softmax entry underflow/nonpositive; no clipping")
    return out


@dataclass(frozen=True, eq=False)
class HeadState:
    alpha: np.ndarray
    W: np.ndarray
    eta: np.ndarray
    identity: str = field(init=False)

    def __post_init__(self):
        alpha, W, eta = (np.asarray(x, dtype=np.float64) for x in (self.alpha, self.W, self.eta))
        if alpha.ndim != 1 or W.ndim != 2 or eta.ndim != 2 or min(alpha.shape + W.shape + eta.shape) < 1:
            raise ValueError("head shapes must be alpha[d], W[d,K], eta[K,G]")
        if W.shape[0] != len(alpha) or W.shape[1] != eta.shape[0]:
            raise ValueError("head dimensions disagree")
        digest = hashlib.sha256()
        for name, x in zip(("alpha", "W", "eta"), (alpha, W, eta)):
            _finite(x, name)
            value = frozen_array(x)
            object.__setattr__(self, name, value)
            digest.update(str(value.shape).encode()); digest.update(value.tobytes())
        object.__setattr__(self, "identity", digest.hexdigest())

    def pack(self):
        return np.concatenate((self.alpha.ravel(), self.W.ravel(), self.eta.ravel()))

    def with_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.ndim != 1 or vector.size != self.pack().size:
            raise ValueError("wrong flattened head vector shape")
        d, k = self.W.shape
        return HeadState(vector[:d], vector[d:d+d*k].reshape(self.W.shape),
                         vector[d+d*k:].reshape(self.eta.shape))

    def add(self, direction, step=1.0):
        return self.with_vector(self.pack() + float(step) * direction.pack())


@dataclass(frozen=True, eq=False)
class Evaluation:
    state_identity: str
    problem_identity: int
    a: np.ndarray
    w: np.ndarray
    V: np.ndarray
    B: np.ndarray
    S: np.ndarray
    mu: np.ndarray
    t: np.ndarray
    n: np.ndarray
    g_mu: np.ndarray
    objective: float
    data_loss: float
    profile_penalty: float
    ridge_penalty: float


@dataclass(frozen=True, eq=False, init=False)
class HeadProblem:
    """Fixed h/A/counts/masks/weights/priors; last h coordinate is exactly one.

    ridge_alpha and ridge_W are actual nonnegative coefficients (scalar or
    broadcastable array). Their reference defaults to zero. eta has only the
    beta simplex barrier. Priors enter once even when data rows are missing.
    max_array_bytes is a conservative array-workspace estimate, NOT a RSS cap.
    """
    h: np.ndarray
    A: SupportOperator
    Y: np.ndarray
    M: np.ndarray
    weights: np.ndarray
    kappa: float
    beta: float
    ridge_alpha: np.ndarray
    ridge_W: np.ndarray
    reference: object
    max_array_bytes: int

    def __init__(self, h, A, Y, M, weights, kappa, beta, *, ridge_alpha=0.,
                 ridge_W=0., reference=None, max_array_bytes=268435456):
        if not isinstance(A, SupportOperator):
            raise TypeError("A must be the canonical immutable SupportOperator")
        h, Y, M, weights = np.asarray(h, dtype=np.float64), np.asarray(Y, dtype=np.float64), np.asarray(M), np.asarray(weights, dtype=np.float64)
        if h.ndim != 2 or h.shape[0] != A.n_atoms or h.shape[1] < 1:
            raise ValueError("h must be atoms by features including a final intercept")
        if not np.all(h[:, -1] == 1.):
            raise ValueError("last h coordinate must be exactly constant one")
        if Y.ndim != 2 or Y.shape[0] != A.n_supports or Y.shape[1] < 1 or M.shape != Y.shape or M.dtype != np.bool_:
            raise ValueError("Y and bool M must have aligned native support/gene shape")
        if weights.shape != (A.n_supports,) or np.any(weights < 0):
            raise ValueError("weights must be aligned nonnegative fixed row weights")
        _finite(h, "h"); _finite(weights, "weights")
        clean_y = np.where(M, Y, 0.)  # before ALL arithmetic, including validation
        if not np.isfinite(clean_y).all() or np.any(clean_y < 0):
            raise ValueError("observed Y must be finite and nonnegative")
        kappa, beta = float(kappa), float(beta)
        if not np.isfinite(kappa) or kappa <= 0 or not np.isfinite(beta) or beta <= 0:
            raise ValueError("kappa and profile beta must be finite and strictly positive")
        if reference is not None and not isinstance(reference, HeadState):
            raise TypeError("reference must be a HeadState or None for zero reference")
        if isinstance(max_array_bytes, bool) or not isinstance(max_array_bytes, (int, np.integer)) or max_array_bytes <= 0:
            raise ValueError("max_array_bytes must be a positive integer")
        for name, value in (("h",h),("Y",clean_y),("M",M),("weights",weights)):
            object.__setattr__(self, name, frozen_array(value, np.bool_ if name == "M" else np.float64))
        for name, value in (("ridge_alpha",ridge_alpha),("ridge_W",ridge_W)):
            value = np.asarray(value, dtype=np.float64)
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("ridge coefficients must be finite and nonnegative")
            object.__setattr__(self, name, frozen_array(value))
        for name, value in (("A",A),("kappa",kappa),("beta",beta),("reference",reference),
                            ("max_array_bytes",int(max_array_bytes))):
            object.__setattr__(self, name, value)

    def parameter_count(self, state):
        return state.alpha.size + state.W.size + state.eta.size

    def _check(self, state):
        if not isinstance(state, HeadState) or len(state.alpha) != self.h.shape[1] or state.eta.shape[1] != self.Y.shape[1]:
            raise ValueError("head does not match fixed features and panel")
        if self.reference is not None and any(a.shape != b.shape for a,b in zip(
                (state.alpha,state.W,state.eta),(self.reference.alpha,self.reference.W,self.reference.eta))):
            raise ValueError("ridge reference shape mismatch")
        try:
            ra = np.broadcast_to(self.ridge_alpha, state.alpha.shape)
            rw = np.broadcast_to(self.ridge_W, state.W.shape)
        except ValueError as exc:
            raise ValueError("ridge coefficient shape mismatch") from exc
        estimate=self.workspace_estimate(state)
        if estimate > self.max_array_bytes:
            raise ValueError(f"full-mean workspace estimate {estimate} exceeds {self.max_array_bytes}")
        return ra, rw

    def workspace_estimate(self,state):
        # Includes accepted cache, a trial cache, derivative/operator temporaries,
        # twelve flat CG vectors and immutable fixed inputs. Conservative, not RSS.
        j,d = self.h.shape; n,g = self.Y.shape; k=state.W.shape[1]; p=self.parameter_count(state)
        estimate = 8*(j*d+24*j*k+16*n*k+24*n*g+8*k*g+12*p) + self.M.nbytes + self.Y.nbytes + self.A.values.nbytes*3
        return int(estimate)

    def _cache(self, state, evaluation):
        self._check(state)
        if evaluation is None:
            return self.evaluate(state)
        if evaluation.problem_identity != id(self) or evaluation.state_identity != state.identity:
            raise ValueError("stale or foreign evaluation")
        return evaluation

    def evaluate(self, state):
        ra,rw = self._check(state)
        try:
            with np.errstate(over="raise",invalid="raise",divide="raise",under="ignore"):
                a = np.exp(self.h @ state.alpha)
                if np.any(a <= 0): raise NumericalFailure("amplitude underflow; no clipping")
                w,B = _softmax(self.h @ state.W), _softmax(state.eta)
                V = a[:,None]*w
                if np.any(V <= 0): raise NumericalFailure("V underflow; no clipping")
                S = self.A.forward(V); mu = S@B
                if np.any(mu <= 0): raise NumericalFailure("mean underflow; no clipping")
                _finite(mu,"mu")
                t = _sum(np.where(self.M,mu,0.),axis=1); n = _sum(self.Y,axis=1)
                active = self.M & (self.weights[:,None] > 0)
                active_rows = np.any(active,axis=1)
                # mask rows and entries before products, logs or divisions
                safe_mu=np.where(self.M[active_rows],mu[active_rows],1.)
                row_score = (self.kappa+n[active_rows])*np.log(self.kappa+t[active_rows]) - _sum(self.Y[active_rows]*np.log(safe_mu),axis=1)
                data = float(_sum(self.weights[active_rows]*row_score))
                profile = float(-self.beta*_sum(np.log(B)))
                aa = state.alpha if self.reference is None else state.alpha-self.reference.alpha
                ww = state.W if self.reference is None else state.W-self.reference.W
                ridge = float(_sum(ra*aa**2)+_sum(rw*ww**2))
                g = np.zeros_like(mu)
                for i in np.flatnonzero(active_rows):
                    m = active[i]; resid = mu[i,m]-self.Y[i,m]
                    mean_resid = math.fsum(resid.tolist())/t[i]
                    eps = self.kappa/(self.kappa+t[i])
                    g[i,m] = self.weights[i]*((resid/mu[i,m]-mean_resid)+eps*mean_resid)
                arrays = (a,w,V,B,S,mu,t,n,g)
                for x in arrays: _finite(x,"forward/score")
                objective = data+profile+ridge
                if not math.isfinite(objective): raise NumericalFailure("nonfinite objective")
        except FloatingPointError as exc:
            raise NumericalFailure(str(exc)) from exc
        return Evaluation(state.identity,id(self),*(frozen_array(x) for x in arrays),objective,data,profile,ridge)

    def jvp(self,state,direction,evaluation=None):
        e=self._cache(state,evaluation)
        if any(a.shape != b.shape for a,b in zip((state.alpha,state.W,state.eta),(direction.alpha,direction.W,direction.eta))):
            raise ValueError("head direction shape mismatch")
        du,dr=self.h@direction.alpha,self.h@direction.W
        dV=e.V*(du[:,None]+dr-_sum(e.w*dr,axis=1)[:,None])
        dB=e.B*(direction.eta-_sum(e.B*direction.eta,axis=1)[:,None])
        return _finite(self.A.forward(dV)@e.B+e.S@dB,"J action")

    def _upstreams(self,e,Z):
        Z=np.asarray(Z,dtype=np.float64)
        if Z.shape != self.Y.shape: raise ValueError("cotangent shape mismatch")
        Z=np.where(self.M,Z,0.)
        _finite(Z,"observed cotangent")
        ZV=self.A.adjoint(Z@e.B.T); ZB=e.S.T@Z
        Zu=_sum(e.V*ZV,axis=1)
        Zr=e.V*(ZV-_sum(e.w*ZV,axis=1)[:,None])
        Ze=e.B*(ZB-_sum(e.B*ZB,axis=1)[:,None])
        return Zu,Zr,Ze

    def adjoint(self,state,Z,evaluation=None):
        e=self._cache(state,evaluation); Zu,Zr,Ze=self._upstreams(e,Z)
        return HeadState(self.h.T@Zu,self.h.T@Zr,Ze)

    def gradient(self,state,evaluation=None):
        e=self._cache(state,evaluation); g=self.adjoint(state,e.g_mu,e)
        ra,rw=self._check(state)
        aa=state.alpha if self.reference is None else state.alpha-self.reference.alpha
        ww=state.W if self.reference is None else state.W-self.reference.W
        return HeadState(g.alpha+2*ra*aa,g.W+2*rw*ww,
                         g.eta+self.beta*(e.B.shape[1]*e.B-1.))

    def image_cotangent(self,state,evaluation=None):
        e=self._cache(state,evaluation); Zu,Zr,_=self._upstreams(e,e.g_mu)
        out=Zu[:,None]*state.alpha[None,:]+Zr@state.W.T
        out[:,-1]=0.  # appended constant is not an image feature/parameter
        return _finite(out,"image cotangent")

    def curvature_action(self,evaluation,v):
        e=evaluation
        if e.problem_identity != id(self): raise ValueError("foreign evaluation")
        v=np.asarray(v,dtype=np.float64)
        if v.shape != self.Y.shape: raise ValueError("curvature direction shape mismatch")
        v=np.where(self.M,v,0.); _finite(v,"observed curvature input")
        out=np.zeros_like(v)
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            try:
                for i in np.flatnonzero(np.any(self.M,axis=1)&(self.weights>0)):
                    m=self.M[i]; x=v[i,m]/e.mu[i,m]
                    mean=math.fsum(v[i,m].tolist())/e.t[i]
                    eps=self.kappa/(self.kappa+e.t[i]); r=(self.kappa+e.n[i])/(self.kappa+e.t[i])
                    out[i,m]=r*self.weights[i]*((x-mean)+eps*mean)
            except FloatingPointError as exc: raise NumericalFailure(str(exc)) from exc
        return _finite(out,"C action")

    def prior_hvp(self,state,direction,evaluation=None):
        e=self._cache(state,evaluation); ra,rw=self._check(state)
        return HeadState(2*ra*direction.alpha,2*rw*direction.W,
                         self.beta*e.B.shape[1]*e.B*(direction.eta-_sum(e.B*direction.eta,axis=1)[:,None]))

    def normal_action(self,state,direction,*,tau,scale,evaluation=None):
        e=self._cache(state,evaluation); scale=np.asarray(scale,dtype=np.float64)
        if scale.shape != (self.parameter_count(state),) or not np.isfinite(scale).all() or np.any(scale<=0) or not np.isfinite(tau) or tau<=0:
            raise ValueError("positive finite damping and diagonal scale required")
        pull=self.adjoint(state,self.curvature_action(e,self.jvp(state,direction,e)),e)
        prior=self.prior_hvp(state,direction,e)
        return state.with_vector(pull.pack()+prior.pack()+float(tau)*scale*direction.pack())

    def diagnostics(self,state,evaluation=None):
        e=self._cache(state,evaluation); grad=self.gradient(state,e)
        gb=e.S.T@e.g_mu-self.beta/e.B
        ck=_sum(e.B*gb,axis=1)
        return dict(objective=e.objective,data_loss=e.data_loss,profile_penalty=e.profile_penalty,
                    ridge_penalty=e.ridge_penalty,head_gradient_norm=float(np.linalg.norm(grad.pack())),
                    bias_derivative=float(grad.alpha[-1]),profile_kkt_max=float(np.max(np.abs(gb-ck[:,None]))),
                    simplex_max=float(np.max(np.abs(_sum(e.B,axis=1)-1.))),minimum_profile=float(e.B.min()))
