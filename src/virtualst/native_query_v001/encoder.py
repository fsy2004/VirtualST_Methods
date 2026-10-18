"""Replay a frozen image prefix while training the genuine retained-token tail."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from collections.abc import Mapping
import json

import torch
from torch import nn

from .contracts import NativeHOnlyBatch, EncodedNative, canonical, identity


BOUNDARY = "complete197_tokens_before_backbone_block11"


def _digest(tensor):
    value = tensor.detach().to("cpu").contiguous()
    return sha256(canonical([str(value.dtype), list(value.shape)])
                  + value.numpy().tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class NativePrefixCache:
    """Ephemeral count-free cache bound to one input object and frozen prefix."""
    _owner: object
    _batch: NativeHOnlyBatch
    _input_versions: tuple
    _frozen_versions: tuple
    _local: torch.Tensor
    _context: torch.Tensor
    _cache_versions: tuple
    _metadata_json: str

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self._local, self._context))

    @property
    def identity(self):
        return identity(self.metadata)


class NativeImageEncoder(nn.Module):
    """Float32 12-block image path with trainable block11/norm and frozen context.

    The supplied backbone is resolved by the caller. No checkpoint, image file or
    external model loader is accessed here. Real and constructed provenance is
    explicit in base_reference; a constructed backbone is never real evidence.
    """
    def __init__(self, backbone, *, base_reference, adapt_late=True, device="cpu"):
        super().__init__()
        required = ("patch_embed", "_pos_embed", "patch_drop", "norm_pre", "norm")
        if (not isinstance(backbone, nn.Module)
                or any(not callable(getattr(backbone, key, None)) for key in required)
                or not isinstance(getattr(backbone, "blocks", None), (nn.ModuleList, nn.Sequential))
                or len(backbone.blocks) != 12 or getattr(backbone, "num_prefix_tokens", None) != 1
                or type(getattr(backbone, "embed_dim", None)) is not int or backbone.embed_dim < 1
                or getattr(backbone.patch_embed, "num_patches", 196) != 196
                or type(adapt_late) is not bool):
            raise ValueError("Explicit timm-style12blocks/oneCLS/196patch backbone required")
        if not isinstance(base_reference, Mapping) or not base_reference:
            raise ValueError("Explicit JSON base reference required; no automatic weight load")
        if getattr(backbone, "constructed_fake", False) and base_reference.get("kind") != "constructed_fake":
            raise ValueError("Constructed backbone must be labeled constructed_fake")
        self._base_reference_json = canonical(dict(base_reference)).decode()
        self.embedding_dim = backbone.embed_dim
        self.compute_device = torch.device(device)
        if self.compute_device.type not in ("cpu", "cuda"):
            raise ValueError("Explicit CPU or CUDA image execution required")
        if self.compute_device.type == "cuda" and self.compute_device.index is None:
            self.compute_device = torch.device("cuda", torch.cuda.current_device())
        roles = {}
        for name, parameter in backbone.named_parameters(remove_duplicate=False):
            roles.setdefault(id(parameter), set()).add(self._selected(name))
        if any(len(r) != 1 for r in roles.values()):
            raise ValueError("Selected/frozen image parameters may not alias")
        self.backbone = backbone.to(device=self.compute_device, dtype=torch.float32)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.adapt_late = adapt_late
        self.set_adapt_late(adapt_late)
        frozen = self._frozen_state()
        self._frozen_manifest = {name: dict(shape=list(value.shape), dtype=str(value.dtype),
            sha256=_digest(value)) for name, value in sorted(frozen.items())}
        self._frozen_fingerprint = identity(self._frozen_manifest)
        self._reference_versions = self._frozen_versions()
        self._initial_selected_identity = self.selected_identity()
        self.costs = dict(prefix_batch_calls=0, prefix_view_forwards=0, prefix_cache_bytes=0,
                          cache_replay_calls=0, late_batch_calls=0, late_view_forwards=0,
                          frozen_context_views=0)
        self.eval()

    @staticmethod
    def _selected(name):
        return name.startswith(("blocks.11.", "norm."))

    @property
    def base_reference(self):
        return json.loads(self._base_reference_json)

    def _frozen_state(self):
        return {name: value for name, value in self.backbone.state_dict().items()
                if not self._selected(name)}

    def _frozen_versions(self):
        return tuple((name, id(value), value._version) for name, value in
            list(self.backbone.named_parameters()) + list(self.backbone.named_buffers())
            if not self._selected(name))

    @staticmethod
    def _input_versions(batch):
        fields = ("local_views", "context_views", "native_weights", "token_positions", "geometry")
        return tuple((name, id(getattr(batch, name)), getattr(batch, name)._version) for name in fields)

    def _check_frozen(self):
        if self._frozen_versions() != self._reference_versions:
            raise ValueError("Frozen image state changed; rebuild from the declared base")
        if any(p.dtype != torch.float32 or p.device != self.compute_device for p in self.backbone.parameters()):
            raise ValueError("Backbone must retain explicit float32/image device")

    def train(self, mode=True):
        super().train(False)
        return self

    def set_adapt_late(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("Explicit boolean image adaptation required")
        self.adapt_late = enabled
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad_(enabled and self._selected(name))
        self.backbone.eval()
        return self

    def selected_named_parameters(self):
        return tuple((name, p) for name, p in self.backbone.named_parameters() if self._selected(name))

    def selected_parameters(self):
        return tuple(p for _, p in self.selected_named_parameters())

    def selected_state_dict(self):
        return {name: value.detach().cpu().clone() for name, value in self.backbone.state_dict().items()
                if self._selected(name)}

    def selected_identity(self):
        return identity({name: dict(shape=list(value.shape), dtype=str(value.dtype), sha256=_digest(value))
                         for name, value in self.selected_state_dict().items()})

    def load_selected_state_dict(self, state):
        expected = {name: value for name, value in self.backbone.state_dict().items()
                    if self._selected(name)}
        if not isinstance(state, Mapping) or set(state) != set(expected):
            raise ValueError("Exact late-image selected state keys required")
        for name, target in expected.items():
            value = state[name]
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or value.dtype != target.dtype or value.shape != target.shape
                    or not bool(torch.isfinite(value).all())):
                raise ValueError("Invalid selected image tensor: " + name)
        with torch.no_grad():
            for name, target in expected.items():
                target.copy_(state[name].to(target.device))
        return self

    def architecture(self):
        self._check_frozen()
        return dict(schema="virtualst.native_query.encoder.v001", embedding_dim=self.embedding_dim,
            blocks=12, prefix_tokens=1, spatial_tokens=196, image_dtype="float32",
            base_reference=self.base_reference, frozen_base_fingerprint=self._frozen_fingerprint,
            adapt_late=self.adapt_late,
            selected_state_spec={name: dict(shape=list(value.shape),
                dtype=str(value.dtype).removeprefix("torch."))
                for name, value in self.backbone.state_dict().items() if self._selected(name)},
            selected_prefixes=["blocks.11.", "norm."], prefix_boundary=BOUNDARY,
            context="frozen prefix before block11; new context module trains separately",
            input_shape=[3, 224, 224], backbone_eval=True,
            actual_base_loading="caller factory responsibility; no loader called by encoder")

    def _prefix(self, views):
        x = self.backbone.norm_pre(self.backbone.patch_drop(
            self.backbone._pos_embed(self.backbone.patch_embed(views))))
        for block in self.backbone.blocks[:11]:
            x = block(x)
        if tuple(x.shape) != (len(views), 197, self.embedding_dim) or x.dtype != torch.float32:
            raise ValueError("Complete float32 prefix token sequence required")
        return x

    def prefix_cache(self, batch):
        if not isinstance(batch, NativeHOnlyBatch):
            raise TypeError("Only count-free native image inputs accepted")
        if torch.is_inference_mode_enabled():
            raise ValueError("Use ordinary no_grad for reusable image prefix state")
        batch.validate()
        self._check_frozen()
        self.backbone.eval()
        n = batch.n_supports
        with torch.no_grad():
            views = torch.cat((batch.local_views, batch.context_views), dim=0).to(self.compute_device)
            full = self._prefix(views)
            local, context = (full[:n].detach().cpu().contiguous().clone(),
                              full[n:].detach().cpu().contiguous().clone())
        if not bool(torch.isfinite(local).all()) or not bool(torch.isfinite(context).all()):
            raise ValueError("Nonfinite frozen prefix outputs")
        metadata = dict(schema="virtualst.native_query.prefix.v001", boundary=BOUNDARY,
            case_id=batch.case_id, patient_id=batch.patient_id, support_ids=list(batch.support_ids),
            input_recipe_id=batch.input_recipe_id, geometry_feature_names=list(batch.geometry_feature_names),
            frozen_base_fingerprint=self._frozen_fingerprint,
            input_sha256={name: _digest(getattr(batch, name)) for name in
                ("local_views", "context_views", "native_weights", "token_positions", "geometry")},
            local_prefix_sha256=_digest(local), context_prefix_sha256=_digest(context))
        self.costs["prefix_batch_calls"] += 1
        self.costs["prefix_view_forwards"] += 2*n
        self.costs["prefix_cache_bytes"] += (local.numel()+context.numel())*4
        return NativePrefixCache(self, batch, self._input_versions(batch), self._frozen_versions(),
            local, context, (local._version, context._version), canonical(metadata).decode())

    def _validate_cache(self, batch, cache):
        self._check_frozen()
        if (not isinstance(cache, NativePrefixCache) or cache._owner is not self or cache._batch is not batch
                or cache._input_versions != self._input_versions(batch)
                or cache._frozen_versions != self._frozen_versions()
                or cache._cache_versions != (cache._local._version, cache._context._version)):
            raise ValueError("Image prefix cache binding/state changed")

    def forward(self, batch, *, cache=None):
        if not isinstance(batch, NativeHOnlyBatch):
            raise TypeError("Encoder never accepts a fitting case or truth object")
        if cache is None:
            cache = self.prefix_cache(batch)
        self._validate_cache(batch, cache)
        if torch.is_inference_mode_enabled() and torch.is_grad_enabled():
            raise ValueError("Differentiable late replay unavailable in inference_mode")
        # Local complete197 sequence survives the actual late attention and norm.
        local = cache._local.to(self.compute_device)
        late = self.backbone.norm(self.backbone.blocks[11](local))
        if tuple(late.shape) != (batch.n_supports, 197, self.embedding_dim):
            raise ValueError("Late sequence shape changed")
        self.costs["cache_replay_calls"] += 1
        self.costs["late_batch_calls"] += 1
        self.costs["late_view_forwards"] += batch.n_supports
        self.costs["frozen_context_views"] += batch.n_supports
        return EncodedNative(local=late[:, 1:], context=cache._context.to(self.compute_device),
            weights=batch.native_weights.to(self.compute_device),
            positions=batch.token_positions.to(self.compute_device),
            geometry=batch.geometry.to(self.compute_device))
