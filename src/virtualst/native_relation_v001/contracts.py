"""Count-free shared inputs and owned compiled fitted relation state."""
from collections.abc import Mapping
from hashlib import sha256
import json

import torch

from virtualst.native_query_v001.contracts import (
    NativeHOnlyBatch, NativeTrainingCase, FittedPreprocessing, canonical, checked_ids,
)
from virtualst.native_query_v001.encoder import NativeImageEncoder


class CompiledRelationState:
    """Only compact fitted operator state; all tensor/JSON accessors own copies."""
    def __init__(self, patient_ids, gene_ids, codes, available, model_identity, metadata):
        self.patient_ids = checked_ids(patient_ids, "reference patients") if patient_ids else ()
        self.gene_ids = checked_ids(gene_ids, "compiled genes")
        p, g = len(self.patient_ids), len(self.gene_ids)
        if (not isinstance(codes, torch.Tensor) or codes.device.type != "cpu"
                or codes.dtype != torch.float64 or codes.ndim != 3
                or tuple(codes.shape[:2]) != (p, g) or not 1 <= codes.shape[2] <= 4096
                or not bool(torch.isfinite(codes).all()) or codes.requires_grad
                or not isinstance(available, torch.Tensor) or available.device.type != "cpu"
                or available.dtype != torch.bool or tuple(available.shape) != (p, g)
                or bool((codes[~available] != 0).any())):
            raise ValueError("Finite detached CPU64[P,G,R] codes and bool availability required")
        if (not isinstance(model_identity, str) or len(model_identity) != 64
                or any(c not in "0123456789abcdef" for c in model_identity)):
            raise ValueError("Explicit prediction-state SHA256 required")
        if not isinstance(metadata, Mapping):
            raise TypeError("Bounded fitted JSON metadata required")
        raw = canonical(dict(metadata))
        if len(raw) > 8*1024**2:
            raise ValueError("Compiled metadata bound exceeded")
        pending = [json.loads(raw)]
        forbidden = {"raw_counts", "counts", "targets", "images", "local_views", "context_views",
                     "optimizer", "training_state", "prefix_cache", "cache", "teacher", "teachers",
                     "moments", "raw_moments", "moment_arrays"}
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if any(key.casefold() in forbidden for key in item):
                    raise ValueError("Compiled state metadata contains a fitting payload")
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        self._metadata_json = raw.decode("utf-8")
        self._codes = codes.detach().contiguous().clone()
        self._available = available.detach().contiguous().clone()
        self.model_identity = model_identity

    @property
    def codes(self):
        return self._codes.clone()

    @property
    def available(self):
        return self._available.clone()

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @property
    def identity(self):
        return sha256(canonical(dict(patient_ids=self.patient_ids, gene_ids=self.gene_ids,
            shape=list(self._codes.shape), model_identity=self.model_identity,
            codes_sha256=sha256(self._codes.numpy().tobytes()).hexdigest(),
            available_sha256=sha256(self._available.numpy().tobytes()).hexdigest(),
            metadata=self.metadata))).hexdigest()

    def copy(self):
        return type(self)(self.patient_ids, self.gene_ids, self._codes,
                          self._available, self.model_identity, self.metadata)
