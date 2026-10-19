"""Owned fitting inputs and the explicit finite native-mixture recipe."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
import time

import numpy as np

from virtualst.native_relation_v002.contracts import (
    NativeHOnlyBatch, NativeTrainingCase, NativeImageEncoder, canonical, checked_ids,
)

MIXTURE_RECIPE = "native_mixture_cpu64_v001"
MAX_ELEMENTS = 32 * 1024**2


def deadline_check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Declared envelope computation deadline")


def owned_array(value, *, dtype=np.float64, ndim=None, shape=None, finite=True):
    array = np.array(value, dtype=dtype, order="C", copy=True)
    if ((ndim is not None and array.ndim != ndim)
            or (shape is not None and array.shape != tuple(shape))
            or array.size > MAX_ELEMENTS or (finite and not np.isfinite(array).all())):
        raise ValueError("Bounded array with declared axes and finite values required")
    array.flags.writeable = False
    return array


def array_identity(value):
    array = np.ascontiguousarray(value)
    return dict(shape=list(array.shape), dtype=array.dtype.name,
                sha256=sha256(array.tobytes()).hexdigest())


def clean_metadata(value):
    if type(value) is not dict:
        raise TypeError("Plain JSON metadata required")
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(",", ":")).encode()
    if len(encoded) > 1024**2:
        raise ValueError("Envelope metadata exceeds byte bound")
    pending = [(value, 0)]
    items = 0
    while pending:
        item, depth = pending.pop(); items += 1
        if depth > 12 or items > 65536:
            raise ValueError("Envelope JSON structural bound exceeded")
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("String JSON keys required")
            pending.extend((child, depth+1) for child in item.values())
        elif type(item) is list:
            pending.extend((child, depth+1) for child in item)
        elif item is not None and type(item) not in (str, bool, int, float):
            raise ValueError("Plain JSON values required")
    return json.loads(encoded)


def identity(value):
    return sha256(canonical(value)).hexdigest()


def coefficient_array(value, K, P, G, *, strict=True):
    result = owned_array(value, shape=(K, P, G))
    if (result < 0).any() or (result.sum(axis=1) > 1+64*np.finfo(float).eps).any():
        raise ValueError("Nonnegative capped reference simplices required")
    if strict:
        for k in range(K):
            for g in range(G):
                if sum((Fraction.from_float(float(x)) for x in result[k, :, g]), Fraction(0)) > 1:
                    raise ValueError("Exact stored coefficient row exceeds its simplex")
    return result


def mix_native(direct, branches, basis, coefficients):
    """CPU64 native means; zero/null return is exact, roundoff recipe explicit."""
    direct = np.asarray(direct, dtype=np.float64)
    branches = np.asarray(branches, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if direct.ndim != 2 or branches.ndim != 3 or basis.ndim != 2 or coefficients.ndim != 3:
        raise ValueError("Native mixture axes [N,G]/[P,N,G]/[N,K]/[K,P,G] required")
    n, g = direct.shape; p = branches.shape[0]; k = basis.shape[1]
    if (branches.shape != (p,n,g) or basis.shape != (n,k)
            or coefficients.shape != (k,p,g) or k < 1):
        raise ValueError("Native mixture axes disagree")
    for value in (direct,branches,basis,coefficients):
        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError("Finite nonnegative native means/basis/coefficients required")
    tolerance = 64*np.finfo(float).eps*max(1,k,p)
    sums = basis.sum(axis=1)
    if ((np.abs(sums-1) > tolerance).any()
            or (coefficients.sum(axis=1) > 1+tolerance).any()):
        raise ValueError("Declared partition-of-unity/capped simplices required")
    if p == 0 or not np.any(coefficients):
        return direct.copy()
    # Stable softmax rows and capped coefficients can accumulate a few ulps.
    pi = basis / sums[:,None]
    weights = np.einsum("nk,kpg->npg", pi, coefficients, optimize=False)
    total = weights.sum(axis=1)
    if (total > 1+tolerance).any():
        raise ValueError("Substantive mixture simplex violation")
    weights = weights / np.maximum(1.,total)[:,None,:]
    remainder = np.maximum(0.,1-weights.sum(axis=1))
    value = remainder*direct + np.sum(weights*branches.transpose(1,0,2),axis=1)
    # Zero-weight reference values cannot alter nullness. Calibration may retain
    # their outputs while deployment skips them; both must return the SAME float.
    null = np.all((branches == direct[None,:,:])
                  | (weights.transpose(1,0,2)==0),axis=0)
    value = np.where(null | (weights.sum(axis=1)==0), direct, value)
    if not np.isfinite(value).all() or (value < 0).any():
        raise FloatingPointError("Nonfinite native mixture")
    return np.ascontiguousarray(value)


@dataclass(frozen=True)
class SolverConfig:
    ridge: float = .1
    outer_steps: int = 32
    inner_steps: int = 32
    dual_step: float = .5
    gap_tolerance: float = 1e-8
    certificate_shrinks: int = 8

    def __post_init__(self):
        for name in ("ridge", "dual_step"):
            value = getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Positive finite "+name+" required")
        if (type(self.gap_tolerance) not in (int,float)
                or not math.isfinite(self.gap_tolerance) or self.gap_tolerance < 0):
            raise ValueError("Nonnegative finite gap tolerance required")
        for name in ("outer_steps","inner_steps"):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError("Prospective positive finite step budget required")
        if type(self.certificate_shrinks) is not int or self.certificate_shrinks<0:
            raise ValueError("Prospective nonnegative shrink budget required")


class CalibrationCase:
    """Training-only owned arrays. Public access never aliases installed data."""
    def __init__(self,case_id,patient_id,direct,branches,basis,counts,observed,
                 scenario_ids,gene_ids,reference_ids,metadata=None):
        self.case_id, = checked_ids((case_id,),"calibration case")
        self.patient_id, = checked_ids((patient_id,),"calibration patient")
        self.scenario_ids = checked_ids(scenario_ids,"calibration scenarios")
        self.gene_ids = checked_ids(gene_ids,"calibration genes")
        self.reference_ids = checked_ids(reference_ids,"reference patients") if reference_ids else ()
        self._direct = owned_array(direct,ndim=2)
        n,g = self._direct.shape; s,p = len(self.scenario_ids),len(self.reference_ids)
        if g != len(self.gene_ids) or n<1 or self.scenario_ids[0]!="canonical":
            raise ValueError("Complete declared canonical calibration axes required")
        self._branches = owned_array(branches,shape=(s,p,n,g))
        self._basis = owned_array(basis,ndim=2)
        if self._basis.shape[0]!=n or self._basis.shape[1]<1:
            raise ValueError("Nonempty H-only calibration basis required")
        self._counts = owned_array(counts,shape=(n,g),finite=False)
        if np.asarray(observed).dtype != np.dtype(np.bool_):
            raise TypeError("Explicit boolean observed mask required")
        self._observed = owned_array(observed,dtype=np.bool_,shape=(n,g))
        y = self._counts[self._observed]
        if (not np.isfinite(y).all() or (y<0).any() or (y!=np.floor(y)).any()
                or (self._direct<0).any() or (self._branches<0).any()):
            raise ValueError("Observed integer counts and nonnegative native means required")
        # Validate the declared basis/mean axes through a structural zero mixture.
        mix_native(self._direct,self._branches[0],self._basis,
                   np.zeros((self._basis.shape[1],p,g),dtype=np.float64))
        self._metadata = clean_metadata({} if metadata is None else metadata)

    @property
    def direct(self): return self._direct.copy()
    @property
    def branches(self): return self._branches.copy()
    @property
    def basis(self): return self._basis.copy()
    @property
    def counts(self): return self._counts.copy()
    @property
    def observed(self): return self._observed.copy()
    @property
    def metadata(self): return json.loads(canonical(self._metadata))
    @property
    def identity(self):
        return identity(dict(case_id=self.case_id,patient_id=self.patient_id,
            scenarios=self.scenario_ids,genes=self.gene_ids,references=self.reference_ids,
            arrays={name:array_identity(getattr(self,"_"+name)) for name in
                    ("direct","branches","basis","counts","observed")},metadata=self._metadata))

    def snapshot(self):
        return {name:getattr(self,name) for name in
                ("direct","branches","basis","counts","observed")}
