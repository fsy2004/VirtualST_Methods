"""Continuous H-only molecular queries with differentiable native image rereads.

This implements CMQR equations (3)--(7). Fitted count statistics initialize and
condition queries; observed counts and training-case objects are never inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (
    EncodedNative, FittedPreprocessing, NativeHOnlyBatch, QueryOutput,
    canonical, checked_ids,
)


MODEL_SCHEMA = "virtualst.native_query_model.v1"


@dataclass(frozen=True)
class QueryConfig:
    width: int = 32
    heads: int = 4
    seed: int = 0
    feedback: bool = True
    head_dtype: str = "float64"

    def __post_init__(self):
        if (type(self.width) is not int or not 1 <= self.width <= 4096
                or type(self.heads) is not int or not 1 <= self.heads <= 128
                or self.width % self.heads
                or type(self.seed) is not int or not 0 <= self.seed < 2**63
                or type(self.feedback) is not bool or self.head_dtype != "float64"):
            raise ValueError("Positive divisible query width/heads, saved seed and float64 head required")


def _architecture_dimensions(architecture):
    """Validate bounded JSON structure without constructing a model or a base."""
    keys = {"schema", "config", "gene_ids", "preprocessing_identity",
            "preprocessing_metadata", "global_scale_squared", "encoder",
            "input_recipe_id", "geometry_feature_names"}
    if not isinstance(architecture, Mapping) or set(architecture) != keys:
        raise ValueError("Exact native-query architecture keys required")
    if len(canonical(dict(architecture))) > 16 * 1024**2:
        raise ValueError("Architecture metadata size limit")
    if architecture["schema"] != MODEL_SCHEMA:
        raise ValueError("Unknown native-query architecture schema")
    config = architecture["config"]
    if not isinstance(config, Mapping) or set(config) != set(QueryConfig.__dataclass_fields__):
        raise ValueError("Exact query configuration keys required")
    config = QueryConfig(**config)
    genes = checked_ids(architecture["gene_ids"], "saved gene IDs")
    names = checked_ids(architecture["geometry_feature_names"], "saved geometry names")
    recipe = architecture["input_recipe_id"]
    digest = architecture["preprocessing_identity"]
    metadata = architecture["preprocessing_metadata"]
    scale = architecture["global_scale_squared"]
    encoder = architecture["encoder"]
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
        raise ValueError("Inconsistent saved fitted identities, recipe or encoder dimensions")
    return config, len(genes), len(names), encoder["embedding_dim"]


def prediction_state_spec(architecture):
    """Exact non-encoder tensor schema for safe pre-construction archive checks.

    This function uses only JSON dimensions. It neither initializes torch modules
    nor resolves a backbone or a serialized callback.
    """
    config, genes, geometry, embedding = _architecture_dimensions(architecture)
    width, heads = config.width, config.heads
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
    add("context_omission", (width,))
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
    for name in ("initial_read", "group_read", "final_read"):
        read(name)
    linear("group_context", width, width)
    linear("group_count", width, 1)
    linear("self_count", width, 1)
    linear("group_message", width, width)
    linear("group_gate", 1, 2 * width, True)
    linear("initial_readout", 1, width)
    linear("final_readout", 1, width)
    return spec


class _DenseAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        for name in ("query", "key", "value", "output"):
            setattr(self, name, nn.Linear(width, width, bias=False, dtype=torch.float64))

    def _split(self, value):
        return value.reshape(value.shape[0], value.shape[1], self.heads,
                             self.head_width).transpose(1, 2)

    def forward(self, query, source):
        q, k, v = self._split(self.query(query)), self._split(self.key(source)), self._split(self.value(source))
        probability = ((q @ k.transpose(-1, -2)) / math.sqrt(self.head_width)).softmax(-1)
        value = (probability @ v).transpose(1, 2).reshape(query.shape)
        return self.output(value)


def _feedforward(width):
    return nn.Sequential(nn.Linear(width, 2 * width, dtype=torch.float64), nn.GELU(),
                         nn.Linear(2 * width, width, dtype=torch.float64))


class _ContextEncoder(nn.Module):
    """One within-support context block followed by a learned attention summary."""
    def __init__(self, embedding, geometry, width, heads):
        super().__init__()
        self.project = nn.Linear(embedding, width, dtype=torch.float64)
        self.geometry = nn.Linear(geometry, width, dtype=torch.float64)
        self.attention = _DenseAttention(width, heads)
        self.norm1 = nn.LayerNorm(width, dtype=torch.float64)
        self.norm2 = nn.LayerNorm(width, dtype=torch.float64)
        self.feedforward = _feedforward(width)
        self.summary_query = nn.Parameter(torch.randn(1, 1, width, dtype=torch.float64) / math.sqrt(width))
        self.summary = _DenseAttention(width, heads)
        self.summary_norm = nn.LayerNorm(width, dtype=torch.float64)

    def forward(self, tokens, geometry):
        state = self.project(tokens) + self.geometry(geometry).unsqueeze(1)
        state = self.norm1(state + self.attention(state, state))
        state = self.norm2(state + self.feedforward(state))
        query = self.summary_query.expand(state.shape[0], -1, -1)
        return self.summary_norm(query + self.summary(query, state)).squeeze(1)


class _SupportAttention(_DenseAttention):
    def __init__(self, width, heads, geometry):
        super().__init__(width, heads)
        self.geometry_bias = nn.Sequential(
            nn.Linear(geometry + 2, width, dtype=torch.float64), nn.GELU(),
            nn.Linear(width, heads, dtype=torch.float64))

    def forward(self, query, source, weights, positions, geometry):
        q, k, v = self._split(self.query(query)), self._split(self.key(source)), self._split(self.value(source))
        pi = weights / weights.sum(1, keepdim=True)
        # A zero-area token has exactly zero probability; no epsilon pseudo-area.
        log_pi = torch.where(pi > 0, pi.clamp_min(torch.finfo(pi.dtype).tiny).log(),
                             torch.full_like(pi, -torch.inf))
        features = torch.cat((positions, geometry.unsqueeze(1).expand(-1, source.shape[1], -1)), -1)
        bias = self.geometry_bias(features).transpose(1, 2).unsqueeze(2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_width)
        probability = (scores + bias + log_pi[:, None, None, :]).softmax(-1)
        value = (probability @ v).transpose(1, 2).reshape(query.shape)
        return self.output(value)


class _ImageRead(nn.Module):
    def __init__(self, width, heads, geometry):
        super().__init__()
        self.attention = _SupportAttention(width, heads, geometry)
        self.norm1 = nn.LayerNorm(width, dtype=torch.float64)
        self.norm2 = nn.LayerNorm(width, dtype=torch.float64)
        self.feedforward = _feedforward(width)

    def forward(self, query, tokens, weights, positions, geometry):
        state = self.norm1(query + self.attention(query, tokens, weights, positions, geometry))
        return self.norm2(state + self.feedforward(state))


class NativeQueryModel(nn.Module):
    """Two leaf image reads and optional predicted-group conditioned rereading."""
    def __init__(self, encoder, preprocessing, *, config):
        super().__init__()
        if not isinstance(encoder, nn.Module) or not isinstance(preprocessing, FittedPreprocessing):
            raise TypeError("Image encoder and fitted preprocessing required")
        if not isinstance(config, QueryConfig):
            raise TypeError("An explicit QueryConfig is required")
        embedding = getattr(encoder, "embedding_dim", None)
        device = getattr(encoder, "compute_device", None)
        if type(embedding) is not int or embedding < 1 or not isinstance(device, torch.device):
            raise ValueError("Encoder must expose embedding_dim and compute_device")
        metadata = preprocessing.metadata
        self.input_recipe_id = metadata.get("input_recipe_id")
        self.geometry_feature_names = checked_ids(metadata.get("geometry_feature_names", ()), "fitted geometry names")
        if (not isinstance(self.input_recipe_id, str) or not self.input_recipe_id
                or len(self.input_recipe_id) > 512 or "log_native_mass" not in self.geometry_feature_names):
            raise ValueError("Fitted image recipe and ordered geometry feature names required")
        self.config, self.gene_ids = config, preprocessing.gene_ids
        self.global_scale_squared = preprocessing.global_scale_squared
        self._preprocessing_metadata_json = canonical(metadata).decode("utf-8")
        self.encoder = encoder
        for name, value in preprocessing.state_dict().items():
            self.register_buffer(name, value.to(device=device))
        width, heads, geometry = config.width, config.heads, len(self.geometry_feature_names)
        # All randomized new modules originate on CPU inside a private RNG scope;
        # copying them to the encoder device consumes no caller CPU/CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config.seed)
            self.gene_embedding = nn.Embedding(len(self.gene_ids), width, dtype=torch.float64)
            self.local_projection = nn.Linear(embedding, width, bias=False, dtype=torch.float64)
            self.local_query = nn.Linear(embedding, width, bias=False, dtype=torch.float64)
            self.context_query = nn.Linear(width, width, bias=False, dtype=torch.float64)
            self.geometry_query = nn.Sequential(nn.Linear(geometry, width, dtype=torch.float64), nn.GELU(),
                                                nn.Linear(width, width, dtype=torch.float64))
            self.context_encoder = _ContextEncoder(embedding, geometry, width, heads)
            self.context_omission = nn.Parameter(torch.randn(width, dtype=torch.float64) / math.sqrt(width))
            self.initial_read = _ImageRead(width, heads, geometry)
            self.group_read = _ImageRead(width, heads, geometry)
            self.final_read = _ImageRead(width, heads, geometry)
            self.group_context = nn.Linear(width, width, bias=False, dtype=torch.float64)
            self.group_count = nn.Linear(1, width, bias=False, dtype=torch.float64)
            self.self_count = nn.Linear(1, width, bias=False, dtype=torch.float64)
            self.group_message = nn.Linear(width, width, bias=False, dtype=torch.float64)
            self.group_gate = nn.Linear(2 * width, 1, dtype=torch.float64)
            self.initial_readout = nn.Linear(width, 1, bias=False, dtype=torch.float64)
            self.final_readout = nn.Linear(width, 1, bias=False, dtype=torch.float64)
            self.gene_skip = nn.Parameter(torch.zeros(len(self.gene_ids), embedding, dtype=torch.float64))
            q = preprocessing.initial_means.clamp_min(1e-6)
            self.count_bias = nn.Parameter(q + torch.log(-torch.expm1(-q)))
            nn.init.zeros_(self.initial_readout.weight)
            nn.init.zeros_(self.final_readout.weight)
        # Move only new modules: the pretrained float32 encoder is never cast.
        for name, module in self.named_children():
            if name != "encoder":
                module.to(device=device)
        for name in ("context_omission", "gene_skip", "count_bias"):
            getattr(self, name).data = getattr(self, name).data.to(device=device)
        self.encoder.eval()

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

    def set_image_adaptation(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Boolean image-adaptation flag required")
        self.encoder.set_adapt_late(enabled)

    def image_parameters(self):
        return self.encoder.selected_parameters()

    def new_parameters(self):
        image_ids = {id(parameter) for parameter in self.encoder.parameters()}
        return (parameter for parameter in self.parameters() if id(parameter) not in image_ids)

    def train(self, mode=True):
        if type(mode) is not bool:
            raise ValueError("Boolean training mode required")
        super().train(mode)
        self.encoder.eval()
        return self

    def _group_sum(self, value):
        groups = int(self.group_index.max().item()) + 1
        result = value.new_zeros((value.shape[0], groups) + tuple(value.shape[2:]))
        return result.index_add(1, self.group_index, value)

    def _encoded(self, batch, prefix_cache):
        if not isinstance(batch, NativeHOnlyBatch):
            raise TypeError("Forward accepts only NativeHOnlyBatch")
        # Prefix-cache creation validated the complete rendered inputs. Replay
        # binds that same object/tensor versions in NativeImageEncoder, avoiding
        # another full pixel scan on every differentiable late-block replay.
        if prefix_cache is None:
            batch.validate()
        if (batch.input_recipe_id != self.input_recipe_id
                or batch.geometry_feature_names != self.geometry_feature_names):
            raise ValueError("Prediction recipe/ordered geometry differ from fitted inputs")
        encoded = self.encoder(batch, cache=prefix_cache)
        if not isinstance(encoded, EncodedNative):
            raise TypeError("Encoder must return EncodedNative")
        n, d, q = batch.n_supports, self.encoder.embedding_dim, len(self.geometry_feature_names)
        for name, shape, dtype in (("local", (n, 196, d), torch.float32),
                ("context", (n, 197, d), torch.float32), ("weights", (n, 196), torch.float64),
                ("positions", (n, 196, 2), torch.float64), ("geometry", (n, q), torch.float64)):
            value = getattr(encoded, name)
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype
                    or value.device != self.encoder.compute_device or not bool(torch.isfinite(value).all())):
                raise ValueError("Invalid encoded " + name)
        if (encoded.context.requires_grad or encoded.weights.requires_grad or encoded.positions.requires_grad
                or encoded.geometry.requires_grad or bool((encoded.weights < 0).any())
                or bool((encoded.weights.sum(1) <= 0).any())):
            raise ValueError("Frozen context and lawful positive-mass geometry required")
        if self.count_bias.dtype != torch.float64 or self.count_bias.device != self.encoder.compute_device:
            raise ValueError("Declared float64 head/device bridge was altered")
        return encoded

    def forward(self, batch, *, local_only=False, feedback=None, prefix_cache=None):
        if type(local_only) is not bool or (feedback is not None and type(feedback) is not bool):
            raise ValueError("Boolean local-only/feedback flags required")
        encoded = self._encoded(batch, prefix_cache)
        local = encoded.local.to(dtype=torch.float64)
        tokens = self.local_projection(local)
        pi = encoded.weights / encoded.weights.sum(1, keepdim=True)
        summary = (pi.unsqueeze(-1) * local).sum(1)
        context = (self.context_omission.expand(batch.n_supports, -1) if local_only else
                   self.context_encoder(encoded.context.to(dtype=torch.float64), encoded.geometry))
        query = (self.gene_embedding.weight.unsqueeze(0)
                 + self.local_query(summary).unsqueeze(1)
                 + self.context_query(context).unsqueeze(1)
                 + self.geometry_query(encoded.geometry).unsqueeze(1))
        args = (tokens, encoded.weights, encoded.positions, encoded.geometry)
        initial_state = self.initial_read(query, *args)
        direct = self.count_bias.unsqueeze(0) + summary @ self.gene_skip.transpose(0, 1)
        initial = F.softplus(direct + self.initial_readout(initial_state).squeeze(-1))
        enabled = self.config.feedback if feedback is None else feedback
        final_query = initial_state
        if enabled:
            group_counts = self._group_sum(initial)
            group_scales = self._group_sum(self.scales.unsqueeze(0))
            group_sizes = self._group_sum(torch.ones_like(self.scales).unsqueeze(0)).unsqueeze(-1)
            group_state = self._group_sum(initial_state) / group_sizes
            identities = self._group_sum(self.gene_embedding.weight.unsqueeze(0)) / group_sizes
            group_query = (group_state + identities + self.group_context(context).unsqueeze(1)
                           + self.group_count(torch.log1p(group_counts / group_scales).unsqueeze(-1)))
            reread = self.group_read(group_query, *args)
            message = reread / reread.norm(dim=-1, keepdim=True).clamp_min(1)
            message = self.group_message(message).index_select(1, self.group_index)
            gate_context = context.unsqueeze(1).expand(-1, len(self.gene_ids), -1)
            gate = torch.sigmoid(self.group_gate(torch.cat((initial_state, gate_context), -1)))
            final_query = (initial_state + self.self_count(torch.log1p(initial / self.scales).unsqueeze(-1))
                           + gate * message)
        final_state = self.final_read(final_query, *args)
        mean = F.softplus(direct + self.final_readout(final_state).squeeze(-1))
        return QueryOutput(mean=mean, initial_mean=initial, group_mean=self._group_sum(mean))

    def predict_mean(self, batch, *, gene_ids=None, prefix_cache=None):
        requested = self.gene_ids if gene_ids is None else checked_ids(gene_ids, "requested gene IDs")
        index = {gene: i for i, gene in enumerate(self.gene_ids)}
        if any(gene not in index for gene in requested):
            raise ValueError("Unknown gene query; unseen-gene prediction is not defined")
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            with torch.no_grad():
                mean = self(batch, prefix_cache=prefix_cache).mean
                order = torch.tensor([index[gene] for gene in requested], device=mean.device, dtype=torch.int64)
                return mean.index_select(1, order)
        finally:
            for module, mode in modes:
                module.training = mode
            self.encoder.eval()
