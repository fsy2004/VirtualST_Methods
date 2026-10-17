"""Immutable sparse native-support operator; no implicit row normalization."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import torch


def frozen_array(value, dtype=np.float64):
    """A bytes-backed array cannot be made writable again by its recipient."""
    a = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _ids(values, size, prefix):
    result = tuple(f"{prefix}{i}" for i in range(size)) if values is None else tuple(values)
    if len(result) != size or len(set(result)) != size or any(not isinstance(x, str) or not x for x in result):
        raise ValueError(f"{prefix} IDs must be distinct nonempty strings of length {size}")
    return result


@dataclass(frozen=True, eq=False)
class SupportOperator:
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    shape: tuple
    support_ids: tuple
    atom_ids: tuple
    convention: str = "synthetic_image_bag_v001"

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2 or any(not isinstance(v, (int, np.integer)) or v <= 0 for v in shape):
            raise ValueError("operator shape must have two positive integer dimensions")
        rows, cols = np.asarray(self.rows), np.asarray(self.cols)
        values = np.asarray(self.values, dtype=np.float64)
        if rows.ndim != 1 or cols.ndim != 1 or values.ndim != 1 or not (len(rows) == len(cols) == len(values)):
            raise ValueError("sparse coordinates/values must be aligned vectors")
        if rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError("sparse indices must be integers")
        if np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(cols < 0) or np.any(cols >= shape[1]):
            raise ValueError("sparse coordinate outside operator shape")
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("stored sparse values must be finite and strictly positive; omit structural zeros")
        order = np.lexsort((cols, rows))
        rows, cols, values = rows[order], cols[order], values[order]
        if len(rows) > 1 and np.any((rows[1:] == rows[:-1]) & (cols[1:] == cols[:-1])):
            raise ValueError("duplicate sparse coordinates are forbidden")
        if len(np.unique(rows)) != shape[0]:
            raise ValueError("empty support rows are invalid")
        if not isinstance(self.convention, str) or not self.convention:
            raise ValueError("an explicit support convention is required")
        object.__setattr__(self, "shape", tuple(int(x) for x in shape))
        object.__setattr__(self, "rows", frozen_array(rows, np.int64))
        object.__setattr__(self, "cols", frozen_array(cols, np.int64))
        object.__setattr__(self, "values", frozen_array(values))
        object.__setattr__(self, "support_ids", _ids(self.support_ids, shape[0], "support"))
        object.__setattr__(self, "atom_ids", _ids(self.atom_ids, shape[1], "atom"))

    @classmethod
    def from_dense(cls, A, support_ids=None, atom_ids=None, convention="synthetic_image_bag_v001"):
        a = np.asarray(A, dtype=np.float64)
        if a.ndim != 2 or min(a.shape, default=0) <= 0 or not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("A must be a finite nonnegative nonempty matrix")
        rows, cols = np.nonzero(a)
        return cls(rows, cols, a[rows, cols], a.shape, support_ids, atom_ids, convention)

    @property
    def n_supports(self):
        return self.shape[0]

    @property
    def n_atoms(self):
        return self.shape[1]

    @property
    def nnz(self):
        return len(self.values)

    def _apply(self, x, adjoint):
        source = self.n_supports if adjoint else self.n_atoms
        target = self.n_atoms if adjoint else self.n_supports
        from_index, to_index = (self.rows, self.cols) if adjoint else (self.cols, self.rows)
        if isinstance(x, torch.Tensor):
            if x.dtype != torch.float64 or x.device.type != "cpu":
                raise ValueError("operator tensors must use CPU float64")
            if x.ndim < 1 or x.shape[0] != source or not bool(torch.isfinite(x).all()):
                raise ValueError("operator input has invalid shape or nonfinite values")
            fi = torch.tensor(from_index.copy(), dtype=torch.int64)
            ti = torch.tensor(to_index.copy(), dtype=torch.int64)
            val = torch.tensor(self.values.copy(), dtype=x.dtype).reshape((-1,) + (1,) * (x.ndim - 1))
            return torch.zeros((target,) + tuple(x.shape[1:]), dtype=x.dtype).index_add(0, ti, x.index_select(0, fi) * val)
        x = np.asarray(x)
        if x.dtype != np.float64 or x.ndim < 1 or x.shape[0] != source or not np.isfinite(x).all():
            raise ValueError("operator input must be finite float64 with aligned first dimension")
        out = np.zeros((target,) + x.shape[1:], dtype=np.float64)
        np.add.at(out, to_index, x[from_index] * self.values.reshape((-1,) + (1,) * (x.ndim - 1)))
        return out

    def forward(self, V):
        return self._apply(V, False)

    def adjoint(self, Q):
        return self._apply(Q, True)

    def to_dense(self):
        if self.n_supports * self.n_atoms > 1_000_000:
            raise ValueError("to_dense is restricted to tiny checks")
        out = np.zeros(self.shape, dtype=np.float64)
        out[self.rows, self.cols] = self.values
        return out

    def _state(self):
        return {"schema": "virtualst.he_st_measure.support_operator.v1", "shape": list(self.shape),
                "rows": self.rows.tolist(), "cols": self.cols.tolist(), "values": self.values.tolist(),
                "support_ids": list(self.support_ids), "atom_ids": list(self.atom_ids), "convention": self.convention}

    @property
    def identity(self):
        return hashlib.sha256(json.dumps(self._state(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    @property
    def metadata(self):
        return {**self._state(), "identity": self.identity, "nnz": self.nnz, "implicit_normalization": False}

    def to_jsonable(self):
        return {**self._state(), "identity": self.identity}

    @classmethod
    def from_jsonable(cls, state):
        if state.get("schema") != "virtualst.he_st_measure.support_operator.v1":
            raise ValueError("unsupported operator schema")
        obj = cls(np.asarray(state["rows"], dtype=np.int64), np.asarray(state["cols"], dtype=np.int64),
                  state["values"], tuple(state["shape"]), tuple(state["support_ids"]), tuple(state["atom_ids"]), state["convention"])
        if state.get("identity") != obj.identity:
            raise ValueError("operator identity mismatch")
        return obj
