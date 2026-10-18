"""Float64 native-support deployment with an explicit, fixed H-only context.

The signed readout is rectified after native support aggregation.  It does not
define a positive atomic field or an additive arbitrary-support estimator.
"""
from __future__ import annotations

import copy
import json
import math

import torch

from .preprocessing import NativePreprocessor


_FORBIDDEN = {"l", "c", "v", "d", "targets", "target", "counts", "rna",
              "optimizer", "callback", "teacher", "nuisance", "training_arrays",
              "reference_bank", "posterior", "state_dict"}


def _provenance(value, *, name="training_metadata"):
    """Own bounded JSON status/identities; numerical training payloads are absent."""
    if value is None:
        return None
    if type(value) is not dict:
        raise ValueError(f"{name} must be a plain JSON object or None")
    pending, count = [(value, 0)], 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if depth > 8 or count > 4096:
            raise ValueError(f"{name} exceeds bounded provenance domain")
        if item is None or type(item) is bool:
            continue
        if type(item) is str:
            if len(item) > 8192 or any(ord(char) < 32 for char in item):
                raise ValueError(f"{name} contains an invalid string")
        elif type(item) is int:
            if not -(2**63) <= item < 2**63:
                raise ValueError(f"{name} contains an unbounded integer")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError(f"{name} must be finite")
        elif type(item) is dict:
            if not all(type(key) is str and key and len(key) <= 512 for key in item):
                raise ValueError(f"{name} has invalid keys")
            if any(key.lower() in _FORBIDDEN for key in item):
                raise ValueError(f"{name} contains forbidden training state")
            pending.extend((child, depth + 1) for child in item.values())
        elif type(item) is list:
            # ID lists and lists of named provenance records are lawful.  Dense
            # numerical arrays, including nested arrays, are not fit receipts.
            if any(type(child) not in (str, dict) for child in item):
                raise ValueError(f"{name} cannot contain numerical training arrays")
            pending.extend((child, depth + 1) for child in item)
        else:
            raise ValueError(f"{name} must contain bounded plain JSON only")
    if len(json.dumps(value, allow_nan=False, ensure_ascii=True).encode()) > 65536:
        raise ValueError(f"{name} exceeds 64 KiB")
    return copy.deepcopy(value)


def _beta(value, name):
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.float64 or value.ndim != 0:
            raise ValueError(f"{name} must be a float64 scalar")
        value = value.detach().item()
    if type(value) not in (int, float) or not math.isfinite(value) or not .25 <= value <= 4.:
        raise ValueError(f"{name} must be finite and in [0.25,4]")
    return float(value)


def _tensor(value, shape, name, device):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
            or tuple(value.shape) != tuple(shape) or value.device != device
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"{name} must be finite float64 with shape {tuple(shape)} on {device}")
    return value.detach().clone()


class NativeTransferModel:
    """Composed predictor; no training head, query nuisance or trainer callback."""

    def __init__(self, preprocessor, gene_ids, q, coefficients, *,
                 beta_between=1., beta_within=1., mode="meta", training_metadata=None):
        if type(preprocessor) is not NativePreprocessor:
            raise TypeError("preprocessor must be an exact NativePreprocessor")
        if isinstance(gene_ids, (str, bytes)):
            raise ValueError("gene_ids must be a sequence of unique identifiers")
        genes = tuple(gene_ids)
        if (not genes or len(genes) > 4096 or len(set(genes)) != len(genes)
                or any(type(gene) is not str or not gene or gene.strip() != gene
                       or len(gene) > 512 or any(ord(char) < 32 for char in gene) for gene in genes)):
            raise ValueError("invalid unique ordered gene_ids")
        if mode not in ("meta", "erm", "ridge"):
            raise ValueError("mode must be meta, erm or ridge")
        self.preprocessor = preprocessor
        self.gene_ids = genes
        device = preprocessor.mbar.device
        k = 1 + preprocessor.between_basis.shape[1] + preprocessor.within_basis.shape[1]
        self.q = _tensor(q, (len(genes),), "q", device)
        if bool((self.q < 0).any()):
            raise ValueError("q must be a nonnegative native-count anchor")
        self.coefficients = _tensor(coefficients, (k, len(genes)), "coefficients", device)
        self.beta_between = _beta(beta_between, "beta_between")
        self.beta_within = _beta(beta_within, "beta_within")
        self.mode = mode
        if mode == "ridge" and (self.beta_between != 1. or self.beta_within != 1.):
            raise ValueError("ridge deployment requires both beta values equal one")
        self.training_metadata = _provenance(training_metadata)

    def predict_signed(self, case, *, context):
        """Return native signed counts using the caller's unchanged full context."""
        if context is None:
            raise ValueError("an explicit fixed H-only context is required")
        design = self.preprocessor.design(case, context, self.beta_between, self.beta_within)
        return design[:, :1] * self.q.unsqueeze(0) + design @ self.coefficients

    def predict_mean(self, case, *, context):
        """ReLU native signed counts, using derivative zero at an exact zero."""
        return torch.relu(self.predict_signed(case, context=context))

    def predict_q_only(self, case, *, context):
        """Unfitted constant-density readout using the same context contract."""
        if context is None:
            raise ValueError("an explicit fixed H-only context is required")
        mass, _, _ = self.preprocessor.query_components(case, context)
        return mass[:, None] * self.q[None, :]

    def config(self):
        return {"input_dim": self.preprocessor.input_dim, "gene_ids": list(self.gene_ids),
                "beta_between": self.beta_between, "beta_within": self.beta_within,
                "mode": self.mode, "dtype": "float64"}
