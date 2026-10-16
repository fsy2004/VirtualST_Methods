"""Fixed-mean direct query residual ridge, with explicit H-only feature ancestry.

Fits T_query - Q_mu, never a fitted-mean-centered observed product. The sample
rows are declared QUERY observations, not automatically independent edges. No
real-data loader, clinical program, kernel selection or positivity clip is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


def _freeze(value, dtype=float):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be a nonempty identity')
    return value


def _ids(values, name, n, unique=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(name + ' must be an identity sequence')
    values = tuple(values)
    if len(values) != n or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(name + ' must match the declared rows')
    if unique and len(set(values)) != n:
        raise ValueError(name + ' must be unique')
    return values


@dataclass(frozen=True, eq=False)
class QueryFeatureBatch:
    features: np.ndarray
    mean_product: np.ndarray
    available: np.ndarray
    feature_names: tuple[str, ...]
    sample_ids: tuple[str, ...]
    instance_query_fingerprints: tuple[str, ...]
    input_ancestry: tuple[str, ...]
    query_contract_id: str
    mean_checkpoint_id: str
    image_feature_id: str
    granularity: str = 'query'

    def __post_init__(self):
        x = np.asarray(self.features, float)
        baseline = np.asarray(self.mean_product, float)
        available = np.asarray(self.available)
        if x.ndim != 2 or not x.size or baseline.shape != (len(x),):
            raise ValueError('Features N x P and mean product N are required')
        if available.shape != (len(x),) or available.dtype != bool:
            raise ValueError('Explicit query availability must be a boolean N-vector')
        if self.granularity != 'query':
            raise ValueError('This estimator targets query risk; edge risk requires a different contract')
        if not np.isfinite(x[available]).all() or not np.isfinite(baseline[available]).all() or (baseline[available] < 0).any():
            raise ValueError('Available H-only features and mean products must be finite')
        names = _ids(self.feature_names, 'feature_names', x.shape[1], True)
        if names[:2] != ('intercept', 'Q_mu') or x.shape[1] < 2:
            raise ValueError('Feature schema must start with intercept and Q_mu')
        if not np.all(x[available, 0] == 1.) or not np.array_equal(x[available, 1], baseline[available]):
            raise ValueError('Mean-product feature and additive baseline must match exactly')
        for name in ('query_contract_id', 'mean_checkpoint_id', 'image_feature_id'):
            _text(getattr(self, name), name)
        for name, unique in [('sample_ids', True), ('instance_query_fingerprints', False), ('input_ancestry', False)]:
            object.__setattr__(self, name, _ids(getattr(self, name), name, len(x), unique))
        object.__setattr__(self, 'feature_names', names)
        object.__setattr__(self, 'features', _freeze(x))
        object.__setattr__(self, 'mean_product', _freeze(baseline))
        object.__setattr__(self, 'available', _freeze(available, bool))


def oriented_query_features(mean_product, left_image_features, right_image_features, *,
        available, sample_ids, instance_query_fingerprints, input_ancestry,
        query_contract_id, mean_checkpoint_id, image_feature_id, context_features=None,
        directed_pair_outer=None):
    """intercept, Q_mu, separate side pools, oriented outer product, context.

    Inputs must already be kernel/program-pooled H-only features. Their production
    and native-query correspondence are caller responsibilities. Left/right are
    never symmetrized. The default outer is the OUTER OF SIDE POOLS. To supply
    the stronger kernel-weighted average of pair outers, pass directed_pair_outer
    of shape N x D x D; its different feature schema is bound to the model.
    These are generally different features. No query label or target RNA enters.
    """
    baseline = np.asarray(mean_product, float)
    left, right = np.asarray(left_image_features, float), np.asarray(right_image_features, float)
    if baseline.ndim != 1 or left.ndim != 2 or right.ndim != 2 or left.shape != right.shape or len(left) != len(baseline) or not left.size:
        raise ValueError('Mean product and equal-width left/right H-only pools must align')
    n, d = left.shape
    with np.errstate(over='ignore', invalid='ignore'):
        outer = np.einsum('ni,nj->nij', left, right) if directed_pair_outer is None else np.asarray(directed_pair_outer,float)
    if outer.shape != (n,d,d):
        raise ValueError('Directed pair outer features must have shape N x D x D')
    outer = outer.reshape(n,d*d)
    pieces = [np.ones((n, 1)), baseline[:, None], left, right, outer]
    prefix = 'left_' if directed_pair_outer is None else 'kernel_left_'
    names = ['intercept', 'Q_mu'] + [f'left_{i}' for i in range(d)] + [f'right_{i}' for i in range(d)] + [f'{prefix}{i}_right_{j}' for i in range(d) for j in range(d)]
    if context_features is not None:
        context = np.asarray(context_features, float)
        if context.ndim != 2 or len(context) != n:
            raise ValueError('Context feature rows must align')
        pieces.append(context)
        names += [f'context_{i}' for i in range(context.shape[1])]
    return QueryFeatureBatch(np.column_stack(pieces), baseline, available, tuple(names),
        sample_ids, instance_query_fingerprints, input_ancestry,
        query_contract_id, mean_checkpoint_id, image_feature_id)


@dataclass(frozen=True, eq=False)
class QueryPrediction:
    values: np.ndarray
    available: np.ndarray
    sample_ids: tuple[str, ...]
    instance_query_fingerprints: tuple[str, ...]
    input_ancestry: tuple[str, ...]
    query_contract_id: str
    mean_checkpoint_id: str
    image_feature_id: str

    def __post_init__(self):
        values, mask = np.asarray(self.values,float), np.asarray(self.available)
        if values.ndim != 1 or not values.size or mask.dtype != bool or mask.shape != values.shape:
            raise ValueError('Prediction values and boolean availability must align')
        if not np.isfinite(values[mask]).all():
            raise ValueError('Available predictions must be finite')
        for key,unique in [('sample_ids',True),('instance_query_fingerprints',False),('input_ancestry',False)]:
            object.__setattr__(self,key,_ids(getattr(self,key),key,len(values),unique))
        for key in ('query_contract_id','mean_checkpoint_id','image_feature_id'):
            _text(getattr(self,key),key)
        object.__setattr__(self, 'values', _freeze(self.values))
        object.__setattr__(self, 'available', _freeze(self.available, bool))


def mean_product_prediction(batch: QueryFeatureBatch) -> QueryPrediction:
    values = np.where(batch.available, batch.mean_product, np.nan)
    return QueryPrediction(values, batch.available, batch.sample_ids,
        batch.instance_query_fingerprints, batch.input_ancestry,
        batch.query_contract_id, batch.mean_checkpoint_id, batch.image_feature_id)


@dataclass(frozen=True)
class QueryRisk:
    available: bool
    value: float | None
    reason: str


def query_squared_risk(prediction: QueryPrediction, targets, target_available, weights, *,
        target_sample_ids, target_query_fingerprints, target_query_contract_id) -> QueryRisk:
    n = len(prediction.values)
    target_ids = _ids(target_sample_ids, 'target_sample_ids', n, True)
    fingerprints = _ids(target_query_fingerprints, 'target_query_fingerprints', n)
    if target_ids != prediction.sample_ids or fingerprints != prediction.instance_query_fingerprints or target_query_contract_id != prediction.query_contract_id:
        raise ValueError('Risk must use the exact same ordered query instances')
    mask = np.asarray(target_available)
    y, w = np.asarray(targets, float), np.asarray(weights, float)
    if mask.dtype != bool or mask.shape != (n,) or y.shape != (n,) or w.shape != (n,):
        raise ValueError('Targets, availability and query weights must align')
    if not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError('Nonnegative declared query weights must sum to one')
    if not np.all(mask & prediction.available):
        return QueryRisk(False, None, 'unavailable_query; no implicit row removal or renormalization')
    if not np.isfinite(y).all():
        raise ValueError('Available query targets must be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        active = w > 0
        residual = np.sqrt(w[active]) * (prediction.values[active] - y[active])
        risk = float(residual @ residual)
    if not np.isfinite(risk):
        raise ArithmeticError('Query squared risk exceeds the numerical domain')
    return QueryRisk(True, risk, 'complete_fixed_query_population')


@dataclass(frozen=True, eq=False)
class ResidualRidge:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    penalty_weights: np.ndarray
    ridge_lambda: float
    rank_rtol: float
    feature_names: tuple[str, ...]
    query_contract_id: str
    mean_checkpoint_id: str
    image_feature_id: str
    fitting_boundary: str
    training_sample_ids: tuple[str, ...]
    training_query_fingerprints: tuple[str, ...]
    training_input_ancestry: tuple[str, ...]
    training_target_ancestry: tuple[str, ...]

    def __post_init__(self):
        arrays = [np.asarray(getattr(self, key), float) for key in ('center', 'scale', 'coefficients', 'penalty_weights')]
        p = len(self.feature_names)
        if any(a.shape != (p,) or not np.isfinite(a).all() for a in arrays) or (arrays[1] <= 0).any() or (arrays[3] < 0).any():
            raise ValueError('Finite compatible ridge state is required')
        if not np.isfinite(self.ridge_lambda) or self.ridge_lambda < 0 or not np.isfinite(self.rank_rtol) or not 0 < self.rank_rtol < 1:
            raise ValueError('Invalid fixed ridge/tolerance parameters')
        _ids(self.feature_names, 'feature_names', p, True)
        object.__setattr__(self,'feature_names',tuple(self.feature_names))
        n = len(self.training_sample_ids)
        for key,unique in [('training_sample_ids',True),('training_query_fingerprints',False),('training_input_ancestry',False),('training_target_ancestry',False)]:
            object.__setattr__(self,key,_ids(getattr(self,key),key,n,unique))
        for key in ('query_contract_id', 'mean_checkpoint_id', 'image_feature_id', 'fitting_boundary'):
            _text(getattr(self, key), key)
        for key, a in zip(('center', 'scale', 'coefficients', 'penalty_weights'), arrays):
            object.__setattr__(self, key, _freeze(a))

    def predict(self, batch: QueryFeatureBatch) -> QueryPrediction:
        for key in ('feature_names', 'query_contract_id', 'mean_checkpoint_id', 'image_feature_id'):
            if getattr(batch, key) != getattr(self, key):
                raise ValueError('Prediction changed fixed ' + key)
        values = np.full(len(batch.features), np.nan)
        valid = batch.available
        with np.errstate(over='ignore', invalid='ignore'):
            values[valid] = batch.mean_product[valid] + (batch.features[valid] / self.scale - self.center / self.scale) @ self.coefficients
        if not np.isfinite(values[valid]).all():
            raise ArithmeticError('Nonfinite direct-query prediction')
        # Unconstrained squared-loss predictor: no unilateral positivity clipping.
        return QueryPrediction(values, batch.available, batch.sample_ids,
            batch.instance_query_fingerprints, batch.input_ancestry,
            batch.query_contract_id, batch.mean_checkpoint_id, batch.image_feature_id)

    def save(self, stem):
        stem = Path(stem)
        arrays_path, meta_path = Path(str(stem)+'.npz'), Path(str(stem)+'.json')
        if arrays_path.exists() or meta_path.exists():
            raise FileExistsError('Refusing to overwrite a query model')
        stem.parent.mkdir(parents=True, exist_ok=True)
        metadata = {k: getattr(self, k) for k in ('ridge_lambda','rank_rtol','feature_names','query_contract_id','mean_checkpoint_id','image_feature_id','fitting_boundary','training_sample_ids','training_query_fingerprints','training_input_ancestry','training_target_ancestry')}
        metadata['schema'] = 'virtualst.direct_query_residual_ridge.v1'
        arrays = {k: getattr(self,k) for k in ('center','scale','coefficients','penalty_weights')}
        metadata['array_hashes'] = {k: _array_hash(v) for k,v in arrays.items()}
        metadata['metadata_hash'] = _json_hash(metadata)
        np.savez(arrays_path, **arrays)
        meta_path.write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n', encoding='utf-8')

    @classmethod
    def load(cls, stem):
        metadata = json.loads(Path(str(stem)+'.json').read_text(encoding='utf-8'))
        if not isinstance(metadata, dict):
            raise ValueError('Invalid ridge metadata')
        digest = metadata.pop('metadata_hash', None)
        if digest != _json_hash(metadata) or metadata.pop('schema', None) != 'virtualst.direct_query_residual_ridge.v1':
            raise ValueError('Ridge metadata integrity failure')
        hashes = metadata.pop('array_hashes')
        with np.load(Path(str(stem)+'.npz'), allow_pickle=False) as data:
            if set(data.files) != {'center','scale','coefficients','penalty_weights'}:
                raise ValueError('Unexpected ridge arrays')
            arrays = {k:data[k] for k in data.files}
        if any(v.dtype != np.dtype(float) or _array_hash(v) != hashes.get(k) for k,v in arrays.items()):
            raise ValueError('Ridge array integrity failure')
        for key in ('feature_names','training_sample_ids','training_query_fingerprints','training_input_ancestry','training_target_ancestry'):
            metadata[key] = tuple(metadata[key])
        return cls(**arrays, **metadata)


@dataclass(frozen=True)
class RidgeFit:
    model: ResidualRidge
    training_query_risk: float
    augmented_rank: int
    augmented_singular_values: tuple[float, ...]


def fit_residual_ridge(batch: QueryFeatureBatch, targets, weights, *, ridge_lambda,
        fitting_boundary, target_available, target_sample_ids,
        target_query_fingerprints, target_query_contract_id, target_input_ancestry,
        penalty_weights=None, rank_rtol=1e-12) -> RidgeFit:
    """One deterministic fit with train-only scaling and fixed regularizer.

    Any unavailable query fails: a separately declared observable population must
    be constructed by the caller, not silently selected/reweighted here.
    """
    if not np.all(batch.available):
        raise ValueError('Cannot fit unavailable query; declare the observable population explicitly')
    x, qmu = batch.features, batch.mean_product
    y, w = np.asarray(targets, float), np.asarray(weights, float)
    n, p = x.shape
    mask = np.asarray(target_available)
    if mask.shape != (n,) or mask.dtype != bool or not mask.all():
        raise ValueError('Unavailable/malformed target query; no implicit selection')
    if (_ids(target_sample_ids,'target_sample_ids',n,True) != batch.sample_ids or
            _ids(target_query_fingerprints,'target_query_fingerprints',n) != batch.instance_query_fingerprints or
            target_query_contract_id != batch.query_contract_id):
        raise ValueError('Fit targets must match the exact ordered query instances')
    target_ancestry = _ids(target_input_ancestry,'target_input_ancestry',n)
    if y.shape != (n,) or not np.isfinite(y).all() or w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(),1.,rtol=0.,atol=1e-12):
        raise ValueError('Finite query targets and normalized nonnegative weights required')
    if not np.isfinite(ridge_lambda) or ridge_lambda < 0 or not 0 < rank_rtol < 1:
        raise ValueError('Declare a finite nonnegative ridge and valid numerical tolerance')
    _text(fitting_boundary, 'fitting_boundary')
    penalty = np.r_[0.,np.ones(p-1)] if penalty_weights is None else np.asarray(penalty_weights,float)
    if penalty.shape != (p,) or not np.isfinite(penalty).all() or (penalty < 0).any():
        raise ValueError('Invalid fixed regularization weights')
    with np.errstate(over='ignore',invalid='ignore'):
        active = w > 0
        moment_weights = w[active]/np.sum(w[active])
        magnitude = np.max(np.abs(x[active]),axis=0)
        safe_magnitude = np.where(magnitude>0,magnitude,1.)
        normalized = x[active]/safe_magnitude
        normalized_center = np.sum(moment_weights[:,None]*normalized,axis=0)
        normalized_sd = np.sqrt(np.sum(moment_weights[:,None]*(normalized-normalized_center)**2,axis=0))
        center = safe_magnitude*normalized_center
        scale = np.where(normalized_sd>0,safe_magnitude*normalized_sd,1.)
        constant = np.max(x[active],axis=0)==np.min(x[active],axis=0)
        center[constant] = x[active][0,constant]
        scale[constant] = 1.
        center[0],scale[0] = 0.,1.  # Preserve the explicit intercept.
        z = x[active]/scale-center/scale
        residual_target = y-qmu  # This exact subtraction is the target contract.
        design = np.vstack((np.sqrt(w[active])[:,None]*z,np.diag(np.sqrt(ridge_lambda*penalty))))
        response = np.r_[np.sqrt(w[active])*residual_target[active],np.zeros(p)]
    if not np.isfinite(design).all() or not np.isfinite(response).all() or not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ArithmeticError('Ridge scaling/system exceeds the finite numerical domain')
    coefficients,_,rank,singular = np.linalg.lstsq(design,response,rcond=rank_rtol)
    model = ResidualRidge(center,scale,coefficients,penalty,float(ridge_lambda),float(rank_rtol),
        batch.feature_names,batch.query_contract_id,batch.mean_checkpoint_id,batch.image_feature_id,
        fitting_boundary,batch.sample_ids,batch.instance_query_fingerprints,batch.input_ancestry,target_ancestry)
    prediction = model.predict(batch)
    risk = query_squared_risk(prediction,y,np.ones(n,bool),w,target_sample_ids=batch.sample_ids,
        target_query_fingerprints=batch.instance_query_fingerprints,target_query_contract_id=batch.query_contract_id)
    return RidgeFit(model,risk.value,int(rank),tuple(float(v) for v in singular))


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _array_hash(array):
    header=json.dumps({'dtype':array.dtype.str,'shape':array.shape},sort_keys=True).encode()
    return hashlib.sha256(header+np.ascontiguousarray(array).tobytes()).hexdigest()
