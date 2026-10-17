"""Deterministic, trainable raw-pixel native-mean family for constructed checks.

This deliberately small CPU/float64 encoder is not a pretrained pathology model.
The context view averages *encoded* tokens; it does not add measurement mass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURE_SCHEMA = "virtualst.he_st_measure.tiny_raw_image.v001"
POOLING_MODES = ("unpooled", "destructive_spatial_mean")
MAX_STATE_BYTES = 64 * 1024 * 1024


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _seed(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    return value


def state_shapes(architecture: Mapping) -> dict[str, tuple[int, ...]]:
    """Validate the closed architecture schema before allocating saved tensors."""
    required = {
        "schema", "n_genes", "n_profiles", "hidden", "channels", "height",
        "width_pixels", "seed", "pooling", "dtype", "device", "activation",
        "context", "preprocessing", "backbone", "stochastic_forward",
    }
    if not isinstance(architecture, Mapping) or set(architecture) != required:
        raise ValueError("unknown or incomplete architecture schema")
    if architecture["schema"] != ARCHITECTURE_SCHEMA:
        raise ValueError("unsupported architecture schema")
    constants = {
        "dtype": "float64", "device": "cpu", "activation": "silu",
        "context": "whole_field_mean_of_encoded_tokens_shared_fusion",
        "preprocessing": "fixed_identity_except_declared_pooling",
        "backbone": "none_raw_pixels_trainable", "stochastic_forward": False,
    }
    if any(architecture[k] != v for k, v in constants.items()):
        raise ValueError("unsupported architecture behavior")
    g, k, h, c, y, x = (
        _positive_int(architecture[name], name)
        for name in ("n_genes", "n_profiles", "hidden", "channels", "height", "width_pixels")
    )
    if c != 3:
        raise ValueError("this image contract requires three RGB channels")
    _seed(architecture["seed"])
    if architecture["pooling"] not in POOLING_MODES:
        raise ValueError("unknown pooling mode")
    shapes = {
        "encoder.local1.weight": (h, c * y * x), "encoder.local1.bias": (h,),
        "encoder.local2.weight": (h, h), "encoder.local2.bias": (h,),
        "encoder.fusion.weight": (h, 2 * h), "encoder.fusion.bias": (h,),
        "amplitude_head.weight": (1, h), "amplitude_head.bias": (1,),
        "gate_head.weight": (k, h), "gate_head.bias": (k,),
        "profile_logits": (k, g),
    }
    if sum(math.prod(shape) * 8 for shape in shapes.values()) > MAX_STATE_BYTES:
        raise ValueError("architecture exceeds the 64 MiB tensor bound")
    return shapes


def _validate_pixels(pixels: torch.Tensor, channels: int, height: int, width: int) -> None:
    if not isinstance(pixels, torch.Tensor):
        raise TypeError("pixels must be a torch.Tensor")
    if pixels.device.type != "cpu" or pixels.dtype != torch.float64:
        raise ValueError("pixels must be CPU float64")
    if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (channels, height, width) or pixels.shape[0] < 1:
        raise ValueError("pixels have the wrong [J,C,H,W] shape")
    if not bool(torch.isfinite(pixels).all()):
        raise ValueError("pixels must be finite")


def _pool(pixels: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "destructive_spatial_mean":
        return pixels.mean(dim=(-2, -1), keepdim=True).expand_as(pixels)
    return pixels


def _initial_linear(n_in: int, n_out: int, generator: torch.Generator, scale: float) -> nn.Linear:
    # Linear's default initializer consumes global RNG. Restore it around creation;
    # all actual initial values below use the private CPU generator.
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(n_in, n_out, device="cpu", dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator, dtype=torch.float64) * scale)
        layer.bias.copy_(torch.randn(layer.bias.shape, generator=generator, dtype=torch.float64) * scale)
    return layer


class TinyRawImageEncoder(nn.Module):
    """Flatten(C*H*W)->hidden SiLU->hidden SiLU plus shared local/context fusion."""

    def __init__(self, channels: int = 3, height: int = 2, width_pixels: int = 2,
                 hidden: int = 8, seed: int = 20261017) -> None:
        super().__init__()
        self.channels = _positive_int(channels, "channels")
        self.height = _positive_int(height, "height")
        self.width_pixels = _positive_int(width_pixels, "width_pixels")
        self.hidden = _positive_int(hidden, "hidden")
        self.seed = _seed(seed)
        if self.channels != 3:
            raise ValueError("this image contract requires three RGB channels")
        raw_dimension = channels * height * width_pixels
        if (hidden * raw_dimension + 3 * hidden * hidden + 3 * hidden) * 8 > MAX_STATE_BYTES:
            raise ValueError("encoder exceeds tensor size bound")
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.local1 = _initial_linear(raw_dimension, hidden, generator, 0.15)
        self.local2 = _initial_linear(hidden, hidden, generator, 0.15)
        self.fusion = _initial_linear(2 * hidden, hidden, generator, 0.15)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        _validate_pixels(pixels, self.channels, self.height, self.width_pixels)
        local = F.silu(self.local2(F.silu(self.local1(pixels.reshape(pixels.shape[0], -1)))))
        context = local.mean(dim=0, keepdim=True).expand_as(local)
        return F.silu(self.fusion(torch.cat((local, context), dim=1)))


class MeasureModel(nn.Module):
    """Positive image amplitude/profile mixture with native mean ``A @ V @ B``."""

    def __init__(self, n_genes: int = 3, n_profiles: int = 2, hidden: int = 8,
                 channels: int = 3, height: int = 2, width_pixels: int = 2,
                 seed: int = 20261017, pooling: str = "unpooled") -> None:
        super().__init__()
        self.n_genes = _positive_int(n_genes, "n_genes")
        self.n_profiles = _positive_int(n_profiles, "n_profiles")
        self.hidden = _positive_int(hidden, "hidden")
        self.channels = _positive_int(channels, "channels")
        self.height = _positive_int(height, "height")
        self.width_pixels = _positive_int(width_pixels, "width_pixels")
        self.seed = _seed(seed)
        if pooling not in POOLING_MODES:
            raise ValueError("unknown pooling mode")
        self.pooling = pooling
        state_shapes(self.architecture)
        self.encoder = TinyRawImageEncoder(channels, height, width_pixels, hidden, seed)
        generator = torch.Generator(device="cpu").manual_seed((seed + 1) % 2**63)
        self.amplitude_head = _initial_linear(hidden, 1, generator, 0.025)
        self.gate_head = _initial_linear(hidden, n_profiles, generator, 0.025)
        self.profile_logits = nn.Parameter(torch.randn(
            (n_profiles, n_genes), generator=generator, dtype=torch.float64) * 0.025)

    @property
    def architecture(self) -> dict:
        return {
            "schema": ARCHITECTURE_SCHEMA, "n_genes": self.n_genes,
            "n_profiles": self.n_profiles, "hidden": self.hidden,
            "channels": self.channels, "height": self.height,
            "width_pixels": self.width_pixels, "seed": self.seed,
            "pooling": self.pooling, "dtype": "float64", "device": "cpu",
            "activation": "silu", "context": "whole_field_mean_of_encoded_tokens_shared_fusion",
            "preprocessing": "fixed_identity_except_declared_pooling",
            "backbone": "none_raw_pixels_trainable", "stochastic_forward": False,
        }

    def components(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        _validate_pixels(pixels, self.channels, self.height, self.width_pixels)
        z = self.encoder(_pool(pixels, self.pooling))
        a = torch.exp(self.amplitude_head(z).squeeze(-1))
        w = torch.softmax(self.gate_head(z), dim=1)
        B = torch.softmax(self.profile_logits, dim=1)
        V = a[:, None] * w
        if any(not bool(torch.isfinite(value).all()) or not bool((value > 0).all())
               for value in (a, w, B, V)):
            raise ValueError("model components are nonfinite or outside positive support")
        return {"a": a, "w": w, "V": V, "B": B}

    def forward(self, pixels: torch.Tensor, operator) -> torch.Tensor:
        parts = self.components(pixels)
        mu = operator.forward(parts["V"]) @ parts["B"]
        if not bool(torch.isfinite(mu).all()) or not bool((mu > 0).all()):
            raise ValueError("native means must be finite and strictly positive")
        return mu

    def neural_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(parameter for name, parameter in self.named_parameters() if name != "profile_logits")

    def get_profiles(self) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.profile_logits, dim=1).cpu().numpy().copy()

    def set_profiles(self, profiles) -> None:
        values = np.asarray(profiles, dtype=np.float64)
        if (values.shape != (self.n_profiles, self.n_genes)
                or not np.isfinite(values).all() or not (values > 0).all()
                or not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)):
            raise ValueError("profiles must be a positive finite row simplex of the declared shape")
        with torch.no_grad():
            self.profile_logits.copy_(torch.from_numpy(np.log(values).copy()))

    def set_amplitude_bias(self, logscale: float) -> None:
        if isinstance(logscale, bool) or not isinstance(logscale, (float, int)) or not math.isfinite(logscale):
            raise ValueError("logscale must be a finite scalar")
        with torch.no_grad():
            self.amplitude_head.bias.fill_(float(logscale))


def frozen_components(pixels: torch.Tensor, architecture: Mapping,
                      state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The identical deterministic forward, with explicit stored tensors and no initializer."""
    _validate_pixels(pixels, architecture["channels"], architecture["height"], architecture["width_pixels"])
    x = _pool(pixels, architecture["pooling"]).reshape(pixels.shape[0], -1)
    local = F.silu(F.linear(x, state["encoder.local1.weight"], state["encoder.local1.bias"]))
    local = F.silu(F.linear(local, state["encoder.local2.weight"], state["encoder.local2.bias"]))
    context = local.mean(dim=0, keepdim=True).expand_as(local)
    z = F.silu(F.linear(torch.cat((local, context), dim=1), state["encoder.fusion.weight"], state["encoder.fusion.bias"]))
    a = torch.exp(F.linear(z, state["amplitude_head.weight"], state["amplitude_head.bias"]).squeeze(-1))
    w = torch.softmax(F.linear(z, state["gate_head.weight"], state["gate_head.bias"]), dim=1)
    B = torch.softmax(state["profile_logits"], dim=1)
    V = a[:, None] * w
    if any(not bool(torch.isfinite(value).all()) or not bool((value > 0).all())
           for value in (a, w, B, V)):
        raise ValueError("stored model components are nonfinite or outside positive support")
    return {"a": a, "w": w, "V": V, "B": B}
