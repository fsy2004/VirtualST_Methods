"""Complete original Kaiko ViT-B/16 block11 + final norm, never truncated.

Architecture derived from the retained timm 1.0.30 vision_transformer/layers
source and native_response_optimized_v001.RoleTail. This transparent PyTorch
implementation preserves the 768/12-head/3072-GELU equations, not a claim of
bitwise equivalence across SDPA implementations. Kaiko material license remains
separate and unchanged. No weights are loaded or acquired here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections.abc import Mapping
import hashlib
import json
import torch
from torch import Tensor, nn
from torch.nn import functional as F


BASE_WEIGHT_SHA256 = "a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78"
VISION_SOURCE_SHA256 = "88891e4af894a7797b2d625db1be93c85c9843110d8491fd6aba927320b06df7"
ORIGINAL_PREFIX_IDENTITY = "fbfa9992e8c661502ffd889765b5288c598c3d415a9c0b8f332a2b5e25db0ddd"
INITIAL_TAIL_IDENTITY = "49d56553767d448045ff70a678b7e1ef99856da07c1300e22824325a8dd663e0"
TAIL_SHAPES = {
    "block.norm1.weight": (768,), "block.norm1.bias": (768,),
    "block.attn.qkv.weight": (2304, 768), "block.attn.qkv.bias": (2304,),
    "block.attn.proj.weight": (768, 768), "block.attn.proj.bias": (768,),
    "block.norm2.weight": (768,), "block.norm2.bias": (768,),
    "block.mlp.fc1.weight": (3072, 768), "block.mlp.fc1.bias": (3072,),
    "block.mlp.fc2.weight": (768, 3072), "block.mlp.fc2.bias": (768,),
    "norm.weight": (768,), "norm.bias": (768,),
}


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class OriginalTailProvenance:
    source_identity: str
    prefix_identity: str
    initial_tail_identity: str
    base_weight_sha256: str
    vision_source_sha256: str
    ancestry_manifest_sha256: str
    provenance: tuple[str, ...]
    material_scope: str = "original_image_only_ancestry"

    def __post_init__(self):
        if self.material_scope != "original_image_only_ancestry" or not self.source_identity:
            raise ValueError("only original image-only ancestry initializes this tail")
        if not all(_hex(getattr(self, name)) for name in ("prefix_identity", "initial_tail_identity", "base_weight_sha256", "vision_source_sha256", "ancestry_manifest_sha256")):
            raise ValueError("exact original source/material SHA identities required")
        if self.base_weight_sha256 != BASE_WEIGHT_SHA256 or self.vision_source_sha256 != VISION_SOURCE_SHA256:
            raise ValueError("not the reviewed original Kaiko/source architecture")
        if self.prefix_identity != ORIGINAL_PREFIX_IDENTITY or self.initial_tail_identity != INITIAL_TAIL_IDENTITY:
            raise ValueError("only the recorded original prefix/tail identities are admitted, never an arbitrary renamed state")
        if not isinstance(self.provenance, tuple) or not self.provenance or not all(isinstance(x, str) and x for x in self.provenance):
            raise ValueError("original-material provenance required")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, cls):
            return value
        value = dict(value)
        value["provenance"] = tuple(value["provenance"])
        return cls(**value)


def tail_state_identity(state: Mapping[str, Tensor]) -> str:
    """Same canonical raw-tensor identity used by the recorded initial tail."""
    if set(state) != set(TAIL_SHAPES):
        raise ValueError("exact complete block./norm. parameter set required")
    records = {}
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, Tensor) or value.requires_grad or value.dtype != torch.float32 or tuple(value.shape) != TAIL_SHAPES[name] or not bool(torch.isfinite(value).all()):
            raise ValueError("original tail requires complete finite float32 parameter tensors")
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        records[name] = dict(dtype="float32", shape=list(value.shape), sha256=hashlib.sha256(raw).hexdigest())
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def tail_from_original_ancestry(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Select full-shaped original backbone keys; never slice or use model.tail.*."""
    selected = {}
    for key, value in state.items():
        if key.startswith("blocks.11."):
            selected["block." + key[len("blocks.11."):]] = value
        elif key.startswith("norm."):
            selected[key] = value
    tail_state_identity(selected)
    return {name: value.detach().clone() for name, value in selected.items()}


class _Attention(nn.Module):
    def __init__(self, backend: str):
        super().__init__()
        self.qkv = nn.Linear(768, 2304, bias=True)
        self.proj = nn.Linear(768, 768, bias=True)
        self.backend = backend

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind(0)
        if self.backend == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        else:
            out = ((q * (64 ** -.5)) @ k.transpose(-2, -1)).softmax(-1) @ v
        return self.proj(out.transpose(1, 2).reshape(b, n, 768))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072, bias=True)
        self.fc2 = nn.Linear(3072, 768, bias=True)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="none"))


class _Block(nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = _Attention(backend)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = _Mlp()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class OriginalKaikoTail(nn.Module):
    def __init__(self, *, provenance: dict | None = None, attention_backend: str = "sdpa"):
        super().__init__()
        if attention_backend not in ("sdpa", "manual"):
            raise ValueError("explicit deterministic attention backend required")
        self.block = _Block(attention_backend)
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.attention_backend = attention_backend
        self.origin = None if provenance is None else OriginalTailProvenance.from_dict(provenance)
        self.register_buffer("_qualified_original", torch.zeros((), dtype=torch.uint8))

    def initialize_original(self, state: Mapping[str, Tensor], provenance) -> dict:
        origin = OriginalTailProvenance.from_dict(provenance)
        actual = tail_state_identity(state)
        if actual != origin.initial_tail_identity:
            raise ValueError("state is not the recorded ORIGINAL initial tail; RNA-trained role tails are forbidden")
        if self.origin is not None and self.origin != origin:
            raise ValueError("configured original ancestry differs from supplied material")
        if any(p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("proper original tail must remain float32")
        with torch.no_grad():
            current = dict(self.named_parameters())
            for name, value in state.items():
                current[name].copy_(value.to(device=current[name].device))
            self._qualified_original.fill_(1)
        self.origin = origin
        return dict(material_scope=origin.material_scope, original_tail_identity=actual,
                    original_prefix_identity=origin.prefix_identity,
                    loaded_parameters=sum(v.numel() for v in state.values()),
                    hashed_parameter_bytes=sum(v.numel() * v.element_size() for v in state.values()),
                    status="pure_tensor_original_state_verified_and_applied; no forward or efficacy result")

    def forward(self, prefix: Tensor) -> Tensor:
        if self.origin is None or int(self._qualified_original.item()) != 1:
            raise ValueError("SOURCE_GAP: original image-only tail has not been qualified/applied")
        if prefix.ndim != 3 or tuple(prefix.shape[1:]) != (197, 768) or prefix.dtype != torch.float32 or any(p.dtype != torch.float32 or p.device != prefix.device for p in self.parameters()):
            raise ValueError("complete197 raw float32 prefix and full768 tail on one device required")
        if prefix.device.type not in ("cpu", "cuda"):
            raise ValueError("proper retained tail has an explicit CPU/CUDA arithmetic contract")
        with torch.autocast(device_type=prefix.device.type, enabled=False):
            result = self.norm(self.block(prefix))
        if result.dtype != torch.float32 or not bool(torch.isfinite(result).all()):
            raise FloatingPointError("nonfinite complete late tokens")
        return result

    def role_features(self, local_prefix: Tensor, context_prefix: Tensor, weights: Tensor) -> Tensor:
        """Original RoleTail pooling formula; no context-tail forward."""
        if context_prefix.shape != local_prefix.shape or weights.shape != (local_prefix.shape[0], 196) or weights.requires_grad or weights.dtype != torch.float64 or not bool((weights >= 0).all()) or not bool((weights.sum(1) > 0).all()):
            raise ValueError("explicit original local/context/float64 weight contract required")
        late = self(local_prefix)[:, 1:].to(torch.float64)
        w = weights.to(late.device)
        w = w / w.sum(1, keepdim=True)
        return torch.cat(((late * w[..., None]).sum(1), context_prefix[:, 0].to(device=late.device, dtype=torch.float64)), -1)
