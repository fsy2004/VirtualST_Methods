"""H-only inputs, observed training examples, global sparse assembly and finite work."""
from dataclasses import dataclass
import hashlib
import json
import math
import time
import numpy as np
from virtualst.he_st_measure_v001.operator import SupportOperator, frozen_array
from virtualst.he_st_native_geometry_v001 import ImageBagGeometry


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def charge(ledger, key, amount=1):
    if ledger is not None:
        ledger[key] = ledger.get(key, 0) + amount


class BudgetExceeded(RuntimeError):
    def __init__(self, status, detail=''):
        self.status = status
        super().__init__(status + (': ' + detail if detail else ''))


class LearnerBudget:
    """Every caller supplies actual finite limits; no unlimited training default."""
    def __init__(self, *, seconds, max_bytes, max_prefix_calls, max_late_calls,
                 max_backwards, max_updates, max_trials, max_outer, max_head,
                 max_root, max_cg, replay_atol=1e-7, replay_rtol=1e-7, clock=time.monotonic):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be positive finite')
        values = dict(prefix_calls=max_prefix_calls, late_calls=max_late_calls,
            backwards=max_backwards, updates=max_updates, trials=max_trials,
            outer=max_outer, head=max_head, root=max_root, cg=max_cg)
        if type(max_bytes) is not int or max_bytes <= 0 or any(type(x) is not int or x < 0 for x in values.values()):
            raise ValueError('byte cap positive, primitive caps nonnegative integers')
        if any(not math.isfinite(x) or x < 0 for x in (replay_atol, replay_rtol)):
            raise ValueError('replay tolerances must be finite nonnegative')
        self.seconds, self.max_bytes, self.limits = float(seconds), max_bytes, values
        self.clock, self.started, self.counts = clock, clock(), {key: 0 for key in values}
        self.replay_atol, self.replay_rtol = replay_atol, replay_rtol

    def check(self, bytes_used=None):
        if self.clock() - self.started >= self.seconds:
            raise BudgetExceeded('TIME_LIMIT')
        if bytes_used is not None and bytes_used > self.max_bytes:
            raise BudgetExceeded('MEMORY_LIMIT', str(bytes_used))

    def consume(self, key, amount=1):
        self.check()
        if key not in self.limits or type(amount) is not int or amount < 0:
            raise ValueError('Unknown primitive or invalid increment')
        if self.counts[key] + amount > self.limits[key]:
            status = {'trials': 'STALLED_LINE_SEARCH', 'root': 'PROFILE_ROOT_LIMIT',
                      'cg': 'MAX_CG', 'head': 'MAX_HEAD', 'outer': 'MAX_OUTER'}.get(key, 'WORK_LIMIT')
            raise BudgetExceeded(status, key)
        self.counts[key] += amount

    def report(self):
        return {'limits': dict(self.limits), 'counts': dict(self.counts),
                'elapsed_seconds': self.clock() - self.started, 'seconds': self.seconds,
                'max_bytes': self.max_bytes}


@dataclass(frozen=True, eq=False)
class ImageInput:
    rgb: np.ndarray
    geometry: ImageBagGeometry

    def __post_init__(self):
        if type(self.geometry) is not ImageBagGeometry:
            raise TypeError('ImageBagGeometry required')
        value = np.asarray(self.rgb)
        if value.dtype != np.uint8 or value.shape != (self.geometry.image_height, self.geometry.image_width, 3):
            raise ValueError('RGB uint8 shape must match declared image geometry')
        object.__setattr__(self, 'rgb', frozen_array(value, np.uint8))

    def metadata(self):
        return {'schema': 'virtualst.native_learner.image.v001',
            'source_id': self.geometry.source_id, 'image_id': self.geometry.image_id,
            'shape': list(self.rgb.shape), 'pixel_sha256': hashlib.sha256(memoryview(self.rgb).cast('B')).hexdigest(),
            'geometry_identity': self.geometry.identity}

    @property
    def identity(self):
        return identity(self.metadata())


@dataclass(frozen=True, eq=False)
class Example:
    image: ImageInput
    targets: np.ndarray
    observed: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        if type(self.image) is not ImageInput:
            raise TypeError('ImageInput required')
        y, m, w = np.asarray(self.targets), np.asarray(self.observed), np.asarray(self.weights)
        n = self.image.geometry.operator.n_supports
        if (y.dtype != np.float64 or y.ndim != 2 or y.shape[0] != n or y.shape[1] < 1
                or m.dtype != np.bool_ or m.shape != y.shape or w.dtype != np.float64 or w.shape != (n,)):
            raise ValueError('Aligned targets float64/mask bool/weights float64 required')
        if (not np.array_equal(np.isnan(y), ~m) or not np.isfinite(y[m]).all() or np.any(y[m] < 0)
                or not np.isfinite(w).all() or np.any(w < 0)):
            raise ValueError('Observed nonnegative finite values; missing exactly NaN; fixed nonnegative weights')
        object.__setattr__(self, 'targets', frozen_array(y))
        object.__setattr__(self, 'observed', frozen_array(m, np.bool_))
        object.__setattr__(self, 'weights', frozen_array(w))


@dataclass(frozen=True, eq=False)
class GlobalBatch:
    examples: tuple
    gene_ids: tuple

    def __post_init__(self):
        examples, genes = tuple(self.examples), tuple(self.gene_ids)
        if not examples or any(type(x) is not Example for x in examples):
            raise ValueError('Nonempty collection of Example required')
        if (not genes or any(type(g) is not str or not g for g in genes) or len(set(genes)) != len(genes)
                or any(e.targets.shape[1] != len(genes) for e in examples)):
            raise ValueError('One common ordered gene panel required')
        if len({(e.image.geometry.source_id, e.image.geometry.image_id) for e in examples}) != len(examples):
            raise ValueError('Duplicate source/image identity in shared batch')
        rows, cols, values, support_ids, atom_ids = [], [], [], [], []
        offsets, nr, nj = [], 0, 0
        for index, example in enumerate(examples):
            op = example.image.geometry.operator
            offsets.append((nr, nj))
            rows.extend((op.rows + nr).tolist()); cols.extend((op.cols + nj).tolist()); values.extend(op.values.tolist())
            support_ids.extend(f'image{index}:{s}' for s in op.support_ids)
            atom_ids.extend(f'image{index}:{s}' for s in op.atom_ids)
            nr += op.n_supports; nj += op.n_atoms
        object.__setattr__(self, 'examples', examples)
        object.__setattr__(self, 'gene_ids', genes)
        object.__setattr__(self, 'offsets', tuple(offsets))
        object.__setattr__(self, 'operator', SupportOperator(np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64),
            np.array(values, dtype=np.float64), (nr, nj), tuple(support_ids), tuple(atom_ids),
            'block_diagonal_shared_global_image_bag_v001'))
        object.__setattr__(self, 'targets', frozen_array(np.concatenate([e.targets for e in examples])))
        object.__setattr__(self, 'observed', frozen_array(np.concatenate([e.observed for e in examples]), np.bool_))
        object.__setattr__(self, 'weights', frozen_array(np.concatenate([e.weights for e in examples])))

    def validate_binding(self):
        return self

    @property
    def identity(self):
        return identity({'images': [e.image.identity for e in self.examples], 'genes': list(self.gene_ids),
                         'operator': self.operator.identity,
                         'arrays': [hashlib.sha256(memoryview(a).cast('B')).hexdigest() for a in (self.targets, self.observed, self.weights)]})
