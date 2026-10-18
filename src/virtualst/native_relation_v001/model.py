"""PMRI: image-only probes, molecularly induced reads and owned compiled codes.

The reusable image/context/read implementations are frozen native_query_v001
dependencies. No provisional expression, gene grouping or patient embedding is
an input to these heads. Reference-conditioned native means are averaged only
after their complete nonlinear reads and softplus links.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (
    CompiledRelationState, FittedPreprocessing, NativeHOnlyBatch,
    NativeImageEncoder, canonical, checked_ids,
)
from virtualst.native_query_v001.contracts import EncodedNative
from virtualst.native_query_v001.model import _ContextEncoder, _ImageRead


MODEL_SCHEMA = "virtualst.native_relation_model.v1"


@dataclass(frozen=True)
class RelationConfig:
    width: int = 32
    heads: int = 4
    probe_width: int = 8
    code_width: int = 16
    seed: int = 0
    mode: str = "query"

    def __post_init__(self):
        if (type(self.width) is not int or not 1 <= self.width <= 4096
                or type(self.heads) is not int or not 1 <= self.heads <= 128
                or self.width % self.heads
                or type(self.probe_width) is not int or not 1 <= self.probe_width <= 2048
                or type(self.code_width) is not int or not 1 <= self.code_width <= 4096
                or type(self.seed) is not int or not 0 <= self.seed < 2**63
                or self.mode not in ("query", "readout", "direct")):
            raise ValueError("Bounded divisible widths, private seed and query/readout/direct mode required")


def _architecture_dimensions(architecture):
    keys = {"schema", "config", "gene_ids", "preprocessing_identity",
            "preprocessing_metadata", "global_scale_squared", "encoder",
            "input_recipe_id", "geometry_feature_names"}
    if not isinstance(architecture, Mapping) or set(architecture) != keys:
        raise ValueError("Exact native-relation architecture keys required")
    if len(canonical(dict(architecture))) > 16 * 1024**2:
        raise ValueError("Architecture metadata size limit")
    if architecture["schema"] != MODEL_SCHEMA:
        raise ValueError("Unknown native-relation architecture schema")
    config = architecture["config"]
    if not isinstance(config, Mapping) or set(config) != set(RelationConfig.__dataclass_fields__):
        raise ValueError("Exact relation configuration keys required")
    config = RelationConfig(**config)
    genes = checked_ids(architecture["gene_ids"], "saved gene IDs")
    names = checked_ids(architecture["geometry_feature_names"], "saved geometry names")
    recipe, digest = architecture["input_recipe_id"], architecture["preprocessing_identity"]
    metadata, scale, encoder = (architecture["preprocessing_metadata"],
        architecture["global_scale_squared"], architecture["encoder"])
    if (len(genes) > 65536 or len(names) > 1024 or "log_native_mass" not in names
            or not isinstance(recipe, str) or not recipe or len(recipe) > 512
            or not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or not isinstance(metadata, Mapping)
            or metadata.get("gene_ids") != list(genes)
            or metadata.get("input_recipe_id") != recipe
            or metadata.get("geometry_feature_names") != list(names)
            or type(scale) not in (float, int) or not math.isfinite(scale) or scale < 1
            or not isinstance(encoder, Mapping)
            or type(encoder.get("embedding_dim")) is not int
            or not 1 <= encoder["embedding_dim"] <= 65536):
        raise ValueError("Inconsistent fitted identities, recipe or encoder dimensions")
    return config, len(genes), len(names), encoder["embedding_dim"]


def prediction_state_spec(architecture):
    """Pure exact nonencoder tensor schema; no backbone or module construction."""
    config, genes, geometry, embedding = _architecture_dimensions(architecture)
    width, heads, code = config.width, config.heads, config.code_width
    spec = {}

    def add(name, shape, dtype="float64"):
        spec[name] = {"shape": list(shape), "dtype": dtype}

    def linear(name, output, input_, bias=False):
        add(name + ".weight", (output, input_))
        if bias:
            add(name + ".bias", (output,))

    def norm(name):
        add(name + ".weight", (width,))
        add(name + ".bias", (width,))

    def attention(name):
        for part in ("query", "key", "value", "output"):
            linear(name + "." + part, width, width)

    def feedforward(name):
        linear(name + ".0", 2 * width, width, True)
        linear(name + ".2", width, 2 * width, True)

    def read(name):
        attention(name + ".attention")
        linear(name + ".attention.geometry_bias.0", width, geometry + 2, True)
        linear(name + ".attention.geometry_bias.2", heads, width, True)
        norm(name + ".norm1")
        norm(name + ".norm2")
        feedforward(name + ".feedforward")

    add("group_index", (genes,), "int64")
    add("scales", (genes,))
    add("initial_means", (genes,))
    add("gene_embedding.weight", (genes, width))
    add("gene_skip", (genes, embedding))
    add("count_bias", (genes,))
    linear("local_projection", width, embedding)
    linear("local_query", width, embedding)
    linear("context_query", width, width)
    linear("geometry_query.0", width, geometry, True)
    linear("geometry_query.2", width, width, True)
    linear("context_encoder.project", width, embedding, True)
    linear("context_encoder.geometry", width, geometry, True)
    add("context_encoder.summary_query", (1, 1, width))
    attention("context_encoder.attention")
    attention("context_encoder.summary")
    for name in ("norm1", "norm2", "summary_norm"):
        norm("context_encoder." + name)
    feedforward("context_encoder.feedforward")
    for name in ("initial_read", "direct_read", "relation_read", "probe_read"):
        read(name)
    linear("direct_readout", 1, width)
    linear("relation_projection", width, code)
    linear("relation_readout", 1, width)
    linear("readout_adapter.0", width, width + code, True)
    linear("readout_adapter.2", width, width, True)
    add("probe_query", (1, 1, width))
    linear("probe_context", width, width)
    linear("probe_geometry", width, geometry)
    linear("probe_output", config.probe_width, width, True)
    linear("phi.0", width, 6 * config.probe_width, True)
    linear("phi.2", code, width, True)
    return spec


def prediction_identity_from_state(architecture, heads, selected_image):
    """Array-only digest shared with before-factory persistence validation.

    The namespace and raw-byte convention are an explicit artifact contract.
    Codes and their reference-patient inventory do not enter this identity.
    """
    _architecture_dimensions(architecture)
    tensors = {}
    for prefix, state in (("head.", heads), ("image.", selected_image)):
        for name, tensor in sorted(state.items()):
            value = tensor.detach().to("cpu").contiguous()
            tensors[prefix + name] = dict(shape=list(value.shape),
                dtype=str(value.dtype).removeprefix("torch."),
                sha256=sha256(value.numpy().tobytes()).hexdigest())
    return sha256(canonical(dict(architecture=architecture, tensors=tensors))).hexdigest()


@dataclass(frozen=True, eq=False)
class _ImageState:
    tokens: torch.Tensor
    weights: torch.Tensor
    positions: torch.Tensor
    geometry: torch.Tensor
    context: torch.Tensor
    summary: torch.Tensor


@dataclass(frozen=True, eq=False)
class EncodedRelation(_ImageState):
    h0: torch.Tensor
    hD: torch.Tensor
    ellD: torch.Tensor


class NativeRelationModel(nn.Module):
    def __init__(self, encoder, preprocessing, *, config):
        super().__init__()
        if not isinstance(encoder, NativeImageEncoder) or not isinstance(preprocessing, FittedPreprocessing):
            raise TypeError("NativeImageEncoder and fitted preprocessing required")
        if not isinstance(config, RelationConfig):
            raise TypeError("Explicit RelationConfig required")
        self.config, self.gene_ids = config, preprocessing.gene_ids
        self.encoder = encoder
        metadata = preprocessing.metadata
        self.input_recipe_id = metadata.get("input_recipe_id")
        self.geometry_feature_names = checked_ids(metadata.get("geometry_feature_names", ()), "fitted geometry")
        if (not isinstance(self.input_recipe_id, str) or not self.input_recipe_id
                or len(self.input_recipe_id) > 512 or "log_native_mass" not in self.geometry_feature_names
                or not torch.equal(preprocessing.group_index, torch.arange(len(self.gene_ids)))):
            raise ValueError("Declared recipe/geometry and unused singleton compatibility indices required")
        self.global_scale_squared = preprocessing.global_scale_squared
        self._preprocessing_metadata_json = canonical(metadata).decode("utf-8")
        device, embedding = encoder.compute_device, encoder.embedding_dim
        for name, value in preprocessing.state_dict().items():
            self.register_buffer(name, value.to(device=device))
        width, heads, geometry = config.width, config.heads, len(self.geometry_feature_names)
        # Heads originate on CPU with a forked generator; moving them afterwards
        # neither initializes device modules nor consumes caller CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config.seed)
            self.gene_embedding = nn.Embedding(len(self.gene_ids), width, dtype=torch.float64)
            self.local_projection = nn.Linear(embedding, width, bias=False, dtype=torch.float64)
            self.local_query = nn.Linear(embedding, width, bias=False, dtype=torch.float64)
            self.context_query = nn.Linear(width, width, bias=False, dtype=torch.float64)
            self.geometry_query = nn.Sequential(nn.Linear(geometry, width, dtype=torch.float64), nn.GELU(),
                                                nn.Linear(width, width, dtype=torch.float64))
            self.context_encoder = _ContextEncoder(embedding, geometry, width, heads)
            self.initial_read = _ImageRead(width, heads, geometry)
            self.direct_read = _ImageRead(width, heads, geometry)
            self.relation_read = _ImageRead(width, heads, geometry)
            # A normally initialized direct readout gives immediate image-path
            # gradients; unlike old CMQR, its initial mean is not identically q.
            self.direct_readout = nn.Linear(width, 1, bias=False, dtype=torch.float64)
            self.gene_skip = nn.Parameter(torch.zeros(len(self.gene_ids), embedding, dtype=torch.float64))
            q = preprocessing.initial_means.clamp_min(1e-6)
            self.count_bias = nn.Parameter(q + torch.log(-torch.expm1(-q)))
            self.relation_projection = nn.Linear(config.code_width, width, bias=False, dtype=torch.float64)
            self.relation_readout = nn.Linear(width, 1, bias=False, dtype=torch.float64)
            nn.init.zeros_(self.relation_readout.weight)
            self.readout_adapter = nn.Sequential(
                nn.Linear(width + config.code_width, width, dtype=torch.float64), nn.GELU(),
                nn.Linear(width, width, dtype=torch.float64))
            self.probe_query = nn.Parameter(torch.randn(1, 1, width, dtype=torch.float64) / math.sqrt(width))
            self.probe_context = nn.Linear(width, width, bias=False, dtype=torch.float64)
            self.probe_geometry = nn.Linear(geometry, width, bias=False, dtype=torch.float64)
            self.probe_read = _ImageRead(width, heads, geometry)
            self.probe_output = nn.Linear(width, config.probe_width, dtype=torch.float64)
            self.phi = nn.Sequential(nn.Linear(6 * config.probe_width, width, dtype=torch.float64), nn.GELU(),
                                     nn.Linear(width, config.code_width, dtype=torch.float64))
        for name, module in self.named_children():
            if name != "encoder":
                module.to(device=device)
        for name in ("gene_skip", "count_bias", "probe_query"):
            getattr(self, name).data = getattr(self, name).data.to(device=device)
        self._compiled_state = None
        self._compiled_versions = None
        self._compiled_code_versions = None
        self.costs = {}
        self.encoder.eval()

    def _charge(self, name, amount=1):
        self.costs[name] = self.costs.get(name, 0) + amount

    @property
    def preprocessing(self):
        return FittedPreprocessing.from_state(self.gene_ids,
            {name: getattr(self, name).detach().cpu().clone()
             for name in ("group_index", "scales", "initial_means")},
            global_scale_squared=self.global_scale_squared,
            metadata=json.loads(self._preprocessing_metadata_json))

    def architecture(self):
        preprocessing = self.preprocessing
        result = dict(schema=MODEL_SCHEMA, config=asdict(self.config), gene_ids=list(self.gene_ids),
            preprocessing_identity=preprocessing.identity, preprocessing_metadata=preprocessing.metadata,
            global_scale_squared=self.global_scale_squared, encoder=self.encoder.architecture(),
            input_recipe_id=self.input_recipe_id, geometry_feature_names=list(self.geometry_feature_names))
        _architecture_dimensions(result)
        return json.loads(canonical(result))

    def prediction_identity(self):
        heads = {name: value for name, value in self.state_dict().items() if not name.startswith("encoder.")}
        return prediction_identity_from_state(self.architecture(), heads, self.encoder.selected_state_dict())

    def image_parameters(self):
        return self.encoder.selected_parameters()

    def new_parameters(self):
        image_ids = {id(parameter) for parameter in self.encoder.parameters()}
        return (parameter for parameter in self.parameters() if id(parameter) not in image_ids)

    def relation_parameters(self):
        yield self.probe_query
        for name in ("probe_context", "probe_geometry", "probe_read", "probe_output", "phi",
                     "relation_projection", "relation_read", "relation_readout", "readout_adapter"):
            yield from getattr(self, name).parameters()

    def set_image_adaptation(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Boolean image adaptation required")
        self.encoder.set_adapt_late(enabled)

    def set_relation_learning(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Boolean relation-learning flag required")
        for parameter in self.relation_parameters():
            parameter.requires_grad_(enabled)

    def train(self, mode=True):
        if type(mode) is not bool:
            raise ValueError("Boolean training mode required")
        super().train(mode)
        self.encoder.eval()
        return self

    def _image_state(self, batch, prefix_cache):
        if not isinstance(batch, NativeHOnlyBatch):
            raise TypeError("Only NativeHOnlyBatch is an image/prediction input")
        if prefix_cache is None:
            batch.validate()
        if (batch.input_recipe_id != self.input_recipe_id
                or batch.geometry_feature_names != self.geometry_feature_names):
            raise ValueError("Prediction recipe/ordered geometry differ from fitted inputs")
        encoded = self.encoder(batch, cache=prefix_cache)
        if not isinstance(encoded, EncodedNative):
            raise TypeError("Encoder must return EncodedNative")
        n, embedding, geometry = batch.n_supports, self.encoder.embedding_dim, len(self.geometry_feature_names)
        for name, shape, dtype in (("local", (n, 196, embedding), torch.float32),
                ("context", (n, 197, embedding), torch.float32), ("weights", (n, 196), torch.float64),
                ("positions", (n, 196, 2), torch.float64), ("geometry", (n, geometry), torch.float64)):
            value = getattr(encoded, name)
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype
                    or value.device != self.encoder.compute_device or not bool(torch.isfinite(value).all())):
                raise ValueError("Invalid encoded " + name)
        if (any(getattr(encoded, name).requires_grad for name in ("context", "weights", "positions", "geometry"))
                or bool((encoded.weights < 0).any()) or bool((encoded.weights.sum(1) <= 0).any())):
            raise ValueError("Frozen context and lawful positive-mass geometry required")
        if self.count_bias.dtype != torch.float64 or self.count_bias.device != self.encoder.compute_device:
            raise ValueError("Declared float64 head/image device bridge was altered")
        local = encoded.local.to(dtype=torch.float64)
        pi = encoded.weights / encoded.weights.sum(1, keepdim=True)
        summary = (pi.unsqueeze(-1) * local).sum(1)
        context = self.context_encoder(encoded.context.to(dtype=torch.float64), encoded.geometry)
        self._charge("image_state_calls")
        self._charge("context_summary_supports", n)
        return _ImageState(self.local_projection(local), encoded.weights, encoded.positions,
                           encoded.geometry, context, summary)

    @staticmethod
    def _read_args(encoded):
        return encoded.tokens, encoded.weights, encoded.positions, encoded.geometry

    def encode(self, batch, *, prefix_cache=None):
        state = self._image_state(batch, prefix_cache)
        query = (self.gene_embedding.weight.unsqueeze(0)
                 + self.local_query(state.summary).unsqueeze(1)
                 + self.context_query(state.context).unsqueeze(1)
                 + self.geometry_query(state.geometry).unsqueeze(1))
        h0 = self.initial_read(query, *self._read_args(state))
        hD = self.direct_read(h0, *self._read_args(state))
        ellD = (self.count_bias.unsqueeze(0) + state.summary @ self.gene_skip.transpose(0, 1)
                + self.direct_readout(hD).squeeze(-1))
        self._charge("encode_calls")
        self._charge("initial_reads")
        self._charge("direct_reads")
        return EncodedRelation(state.tokens, state.weights, state.positions, state.geometry,
                               state.context, state.summary, h0, hD, ellD)

    def direct_mean(self, encoded):
        if not isinstance(encoded, EncodedRelation):
            raise TypeError("H-only encoded relation state required")
        return F.softplus(encoded.ellD)

    def probe(self, batch, *, prefix_cache=None):
        state = self._image_state(batch, prefix_cache)
        query = (self.probe_query.expand(state.tokens.shape[0], -1, -1)
                 + self.local_query(state.summary).unsqueeze(1)
                 + self.probe_context(state.context).unsqueeze(1)
                 + self.probe_geometry(state.geometry).unsqueeze(1))
        u = self.probe_output(self.probe_read(query, *self._read_args(state)).squeeze(1))
        self._charge("probe_calls")
        self._charge("probe_reads")
        self._charge("probe_supports", len(u))
        return torch.cat((u, u.square()), dim=-1)

    def codes_from_moments(self, a, v, C, available):
        shape = tuple(a.shape) if isinstance(a, torch.Tensor) else ()
        if len(shape) != 3 or shape[1:] != (len(self.gene_ids), 2 * self.config.probe_width):
            raise ValueError("Gene-specific [P,G,2*probe_width] moments required")
        for value in (a, v, C):
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != torch.float64 or value.device != self.encoder.compute_device
                    or not bool(torch.isfinite(value).all())):
                raise ValueError("Finite current-device64 a/v/C moments required")
        if (not isinstance(available, torch.Tensor) or available.dtype != torch.bool
                or tuple(available.shape) != shape[:2] or available.device != a.device
                or bool((v < 0).any())):
            raise ValueError("Boolean current-device availability and nonnegative variances required")
        # Same deterministic network and image moments in both evaluations.
        # No dropout, count mean or provisional query count is present.
        relation = torch.asinh(C)
        value = self.phi(torch.cat((a, v, relation), dim=-1))
        null = self.phi(torch.cat((a, v, torch.zeros_like(relation)), dim=-1))
        codes = torch.where(available.unsqueeze(-1), value - null, torch.zeros_like(value))
        if not bool(torch.isfinite(codes).all()):
            raise FloatingPointError("Nonfinite compiled relation codes")
        self._charge("phi_calls", 2)
        self._charge("code_batches")
        return codes

    def means_from_codes(self, encoded, codes):
        if not isinstance(encoded, EncodedRelation):
            raise TypeError("H-only encoded relation state required")
        if (not isinstance(codes, torch.Tensor) or codes.ndim != 3
                or tuple(codes.shape[1:]) != (len(self.gene_ids), self.config.code_width)
                or codes.dtype != torch.float64 or codes.device != encoded.ellD.device
                or not bool(torch.isfinite(codes).all())):
            raise ValueError("Finite current-device64[K,G,R] relation codes required")
        direct = self.direct_mean(encoded)
        if self.config.mode == "direct":
            return direct, direct
        if len(codes) == 0:
            raise ValueError("Conditional PMRI needs references; select explicit direct mode")
        if self.config.mode == "query":
            null = self.relation_read(encoded.h0, *self._read_args(encoded))
            self._charge("null_reads")
        else:
            zeros = encoded.hD.new_zeros((*encoded.hD.shape[:2], self.config.code_width))
            null = self.readout_adapter(torch.cat((encoded.hD, zeros), dim=-1))
            self._charge("readout_null_calls")
        mean = None
        for index, reference in enumerate(codes.unbind(0)):
            if self.config.mode == "query":
                query = encoded.h0 + self.relation_projection(reference).unsqueeze(0)
                conditioned = self.relation_read(query, *self._read_args(encoded))
                self._charge("conditional_reads")
            else:
                context = reference.unsqueeze(0).expand(encoded.hD.shape[0], -1, -1)
                conditioned = self.readout_adapter(torch.cat((encoded.hD, context), dim=-1))
                self._charge("readout_conditional_calls")
            delta = self.relation_readout(conditioned - null).squeeze(-1)
            branch = F.softplus(encoded.ellD + delta)
            # Online native-mean averaging avoids subtracting an arbitrarily
            # large direct value from a small conditional mean. Identical null
            # branches retain bit-exact direct fallback and their derivatives.
            mean = branch if mean is None else mean + (branch - mean) / (index + 1)
        return mean, direct

    def _versions(self):
        tensors = list(self.named_parameters()) + list(self.named_buffers())
        return (self.config, self.gene_ids, self.input_recipe_id, self.geometry_feature_names,
                self.global_scale_squared, self._preprocessing_metadata_json, self.encoder.adapt_late,
                tuple((name, id(value), value._version, str(value.dtype), str(value.device), tuple(value.shape))
                      for name, value in tensors))

    def _code_versions(self):
        state = self._compiled_state
        return (state.patient_ids, state.gene_ids, state.model_identity, state._metadata_json,
                id(state._codes), state._codes._version, id(state._available), state._available._version)

    def install_codes(self, state):
        if not isinstance(state, CompiledRelationState):
            raise TypeError("CompiledRelationState required")
        fitting_patients = checked_ids(json.loads(self._preprocessing_metadata_json).get(
            "training_patient_ids", ()), "fitted reference-patient ancestry")
        expected_patients = () if self.config.mode == "direct" else fitting_patients
        if (state.gene_ids != self.gene_ids or state.codes.shape[2] != self.config.code_width
                or state.patient_ids != expected_patients
                or (len(state.patient_ids) < 2 and self.config.mode != "direct")
                or state.model_identity != self.prediction_identity()):
            raise ValueError("Compiled codes must bind exact fitted patient ancestry, prediction state and panel")
        self._compiled_state = state.copy()
        self._compiled_versions = self._versions()
        self._compiled_code_versions = self._code_versions()
        return self

    def _check_compiled(self):
        if self._compiled_state is None:
            raise ValueError("No complete compiled predictor installed")
        if (self._compiled_versions != self._versions()
                or self._compiled_code_versions != self._code_versions()):
            raise ValueError("Compiled relation state is stale or was mutated; recompile current weights")

    @property
    def compiled_state(self):
        self._check_compiled()
        return self._compiled_state.copy()

    def forward(self, batch, *, prefix_cache=None):
        self._check_compiled()
        encoded = self.encode(batch, prefix_cache=prefix_cache)
        # The owned CPU artifact is the sole unregistered tensor payload.
        codes = self._compiled_state._codes.to(device=self.encoder.compute_device)
        self._charge("compiled_forward_calls")
        return self.means_from_codes(encoded, codes)[0]

    def predict_mean(self, batch, *, gene_ids=None, prefix_cache=None):
        requested = self.gene_ids if gene_ids is None else checked_ids(gene_ids, "requested gene IDs")
        index = {gene: i for i, gene in enumerate(self.gene_ids)}
        if any(gene not in index for gene in requested):
            raise ValueError("Unknown gene query; unseen-gene prediction is not defined")
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            with torch.no_grad():
                mean = self(batch, prefix_cache=prefix_cache)
                order = torch.tensor([index[gene] for gene in requested], device=mean.device, dtype=torch.int64)
                return mean.index_select(1, order)
        finally:
            for module, mode in modes:
                module.training = mode
            self.encoder.eval()
