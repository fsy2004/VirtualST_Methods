"""Nonzero-start PMRI and independently learned probe-matched controls.

The frozen v001 input, moment, compiled-state and image-read contracts are reused
without changing that module. Query PMRI keeps its original image computation;
the direct/readout controls add their own image-only probe to the direct head.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import canonical
from virtualst.native_relation_v001 import model as _frozen


MODEL_SCHEMA = "virtualst.native_relation_model.v2"
LEARNING_RECIPE = "fanin_probe_controls_v002"
RelationConfig = _frozen.RelationConfig

# Exact private initialization recipe: SHA256(canonical JSON of namespace, seed,
# stream), first eight digest bytes interpreted little-endian, modulo 2**63.
# These streams are independent of the frozen base stream and each other. Every
# mode instantiates the same modules, so mode never shifts a common random draw.
INITIALIZATION_NAMESPACE = "virtualst.native_relation_v002.private_init.v1"
RELATION_READOUT_STREAM = "relation_readout.weight"
DIRECT_ADAPTER_STREAM = "direct_adapter"
READOUT_ADAPTER_STREAM = "readout_adapter"


def _named_seed(seed, stream):
    payload = canonical(dict(namespace=INITIALIZATION_NAMESPACE, seed=seed, stream=stream))
    return int.from_bytes(sha256(payload).digest()[:8], "little") % (2**63)


def _frozen_architecture(architecture):
    """Validate the exact v2 recipe before normalizing an owned shallow copy."""
    if not isinstance(architecture, Mapping):
        raise ValueError("Exact native-relation v2 architecture required")
    if (architecture.get("schema") != MODEL_SCHEMA
            or architecture.get("learning_recipe") != LEARNING_RECIPE):
        raise ValueError("Exact native-relation v2 schema and learning recipe required")
    normalized = dict(architecture)
    normalized.pop("learning_recipe")
    normalized["schema"] = _frozen.MODEL_SCHEMA
    _frozen._architecture_dimensions(normalized)
    return normalized


def prediction_state_spec(architecture):
    """Pure exact nonencoder tensor inventory, including both control adapters."""
    normalized = _frozen_architecture(architecture)
    spec = _frozen.prediction_state_spec(normalized)
    config = RelationConfig(**normalized["config"])
    width, probe, code = config.width, 2 * config.probe_width, config.code_width
    spec["direct_adapter.0.weight"] = dict(shape=[width, width + probe], dtype="float64")
    spec["direct_adapter.0.bias"] = dict(shape=[width], dtype="float64")
    spec["direct_adapter.2.weight"] = dict(shape=[1, width], dtype="float64")
    spec["direct_adapter.2.bias"] = dict(shape=[1], dtype="float64")
    spec["readout_adapter.0.weight"] = dict(shape=[width, width + probe + code], dtype="float64")
    return spec


def prediction_identity_from_state(architecture, heads, selected_image):
    """Hash full v2 architecture and the same array-only prediction state."""
    _frozen_architecture(architecture)
    tensors = {}
    for prefix, state in (("head.", heads), ("image.", selected_image)):
        for name, tensor in sorted(state.items()):
            value = tensor.detach().to("cpu").contiguous()
            tensors[prefix + name] = dict(shape=list(value.shape),
                dtype=str(value.dtype).removeprefix("torch."),
                sha256=sha256(value.numpy().tobytes()).hexdigest())
    return sha256(canonical(dict(architecture=architecture, tensors=tensors))).hexdigest()


@dataclass(frozen=True, eq=False)
class EncodedRelation(_frozen.EncodedRelation):
    # The candidate never computes an extra query probe. Both controls retain
    # the same image-only zeta used in their direct and output-only heads.
    zeta: torch.Tensor | None = None


class NativeRelationModel(_frozen.NativeRelationModel):
    def __init__(self, encoder, preprocessing, *, config):
        super().__init__(encoder, preprocessing, config=config)
        width, probe = config.width, 2 * config.probe_width
        # Construct on CPU inside isolated streams, then move to the image device.
        # CPU fork_rng plus CPU-only generators preserve caller CPU and CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(_named_seed(config.seed, DIRECT_ADAPTER_STREAM))
            direct_adapter = nn.Sequential(
                nn.Linear(width + probe, width, dtype=torch.float64), nn.GELU(),
                nn.Linear(width, 1, dtype=torch.float64))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(_named_seed(config.seed, READOUT_ADAPTER_STREAM))
            readout_adapter = nn.Sequential(
                nn.Linear(width + probe + config.code_width, width, dtype=torch.float64), nn.GELU(),
                nn.Linear(width, width, dtype=torch.float64))
        self.direct_adapter = direct_adapter.to(device=self.encoder.compute_device)
        self.readout_adapter = readout_adapter.to(device=self.encoder.compute_device)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_named_seed(config.seed, RELATION_READOUT_STREAM))
        weight = torch.empty((1, width), dtype=torch.float64, device="cpu")
        nn.init.uniform_(weight, -1 / math.sqrt(width), 1 / math.sqrt(width), generator=generator)
        if not bool(torch.isfinite(weight).all()) or not bool(weight.square().sum() > 0):
            raise RuntimeError("Ordinary private fan-in readout draw must have finite positive norm")
        with torch.no_grad():
            self.relation_readout.weight.copy_(weight.to(device=self.encoder.compute_device))

    def architecture(self):
        architecture = super().architecture()
        architecture["schema"] = MODEL_SCHEMA
        architecture["learning_recipe"] = LEARNING_RECIPE
        _frozen_architecture(architecture)
        return architecture

    def prediction_identity(self):
        heads = {name: value for name, value in self.state_dict().items() if not name.startswith("encoder.")}
        return prediction_identity_from_state(self.architecture(), heads, self.encoder.selected_state_dict())

    def _probe_from_state(self, state):
        query = (self.probe_query.expand(state.tokens.shape[0], -1, -1)
                 + self.local_query(state.summary).unsqueeze(1)
                 + self.probe_context(state.context).unsqueeze(1)
                 + self.probe_geometry(state.geometry).unsqueeze(1))
        u = self.probe_output(self.probe_read(query, *self._read_args(state)).squeeze(1))
        self._charge("probe_calls")
        self._charge("probe_reads")
        self._charge("probe_supports", len(u))
        return torch.cat((u, u.square()), dim=-1)

    def probe(self, batch, *, prefix_cache=None):
        return self._probe_from_state(self._image_state(batch, prefix_cache))

    def encode(self, batch, *, prefix_cache=None):
        encoded = super().encode(batch, prefix_cache=prefix_cache)
        zeta, ellD = None, encoded.ellD
        if self.config.mode in ("direct", "readout"):
            zeta = self._probe_from_state(encoded)
            features = zeta.unsqueeze(1).expand(-1, len(self.gene_ids), -1)
            ellD = ellD + self.direct_adapter(torch.cat((encoded.hD, features), dim=-1)).squeeze(-1)
            self._charge("control_direct_adapter_calls")
            self._charge("control_query_probe_calls")
        return EncodedRelation(encoded.tokens, encoded.weights, encoded.positions, encoded.geometry,
            encoded.context, encoded.summary, encoded.h0, encoded.hD, ellD, zeta)

    def means_from_codes(self, encoded, codes):
        if self.config.mode != "readout":
            return super().means_from_codes(encoded, codes)
        if not isinstance(encoded, EncodedRelation) or not isinstance(encoded.zeta, torch.Tensor):
            raise TypeError("H-only encoded relation state with its image probe required")
        if (tuple(encoded.zeta.shape) != (encoded.hD.shape[0], 2 * self.config.probe_width)
                or encoded.zeta.dtype != torch.float64 or encoded.zeta.device != encoded.ellD.device
                or not bool(torch.isfinite(encoded.zeta).all())):
            raise ValueError("Finite same-state image-only control probe required")
        if (not isinstance(codes, torch.Tensor) or codes.ndim != 3
                or tuple(codes.shape[1:]) != (len(self.gene_ids), self.config.code_width)
                or codes.dtype != torch.float64 or codes.device != encoded.ellD.device
                or not bool(torch.isfinite(codes).all())):
            raise ValueError("Finite current-device64[K,G,R] relation codes required")
        if len(codes) == 0:
            raise ValueError("Conditional PMRI needs references; select explicit direct mode")
        direct = self.direct_mean(encoded)
        zeta = encoded.zeta.unsqueeze(1).expand(-1, len(self.gene_ids), -1)
        features = torch.cat((encoded.hD, zeta), dim=-1)
        zeros = encoded.hD.new_zeros((*encoded.hD.shape[:2], self.config.code_width))
        null = self.readout_adapter(torch.cat((features, zeros), dim=-1))
        self._charge("readout_null_calls")
        mean = None
        for index, reference in enumerate(codes.unbind(0)):
            context = reference.unsqueeze(0).expand(encoded.hD.shape[0], -1, -1)
            conditioned = self.readout_adapter(torch.cat((features, context), dim=-1))
            self._charge("readout_conditional_calls")
            delta = self.relation_readout(conditioned - null).squeeze(-1)
            branch = F.softplus(encoded.ellD + delta)
            mean = branch if mean is None else mean + (branch - mean) / (index + 1)
        return mean, direct
