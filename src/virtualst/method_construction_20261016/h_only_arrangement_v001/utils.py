"""Small explicit identity and immutable-array utilities for this namespace."""
from collections.abc import Mapping
from hashlib import sha256
import json
import numpy as np
from types import MappingProxyType


def plain(value):
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def frozen(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(frozen(v) for v in value)
    return value


def digest(value):
    return sha256(json.dumps(plain(value), sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def readonly(value, dtype=np.float64):
    value = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def array_hash(value):
    value = np.ascontiguousarray(value)
    return digest({'shape': value.shape, 'dtype': value.dtype.str,
                   'sha256': sha256(value.tobytes()).hexdigest()})
