"""Q/V adapters for the Wave-3 Midnight-12k and Phikon-v2 encoders."""
from __future__ import annotations

import torch
from torch import nn


def inverse8_attention(module, q, k, v, attention_mask=None, scaling=None, **kwargs):
    """Algebraic attention for the strict, matched-encoder CoPIR comparison."""
    if attention_mask is not None:
        raise ValueError("CoPIR attention expects dense RGB crops")
    with torch.autocast(q.device.type, enabled=False):
        scale = q.shape[-1] ** -.5 if scaling is None else scaling
        logits = (q.float() @ k.float().transpose(-2, -1)) * scale
        weights = (1 + (logits.amax(-1, keepdim=True) - logits) / 8).pow(-8)
        result = (weights / weights.sum(-1, keepdim=True)) @ v.float()
    return result.to(v.dtype).transpose(1, 2).contiguous(), None


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        y = self.base(x)
        delta = self.up(self.down(x.to(self.down.weight.dtype)))
        return y + (self.scale * delta).to(y.dtype)


def attach_dual_lora(midnight, phikon, *, rank=8, alpha=16, strict_attention=True,
                     gradient_checkpointing=True, backbone_dtype=torch.bfloat16):
    """Attach to already loaded encoders, preserving their current devices.

    Call once, after device placement and before building the optimizer. Base
    weights run in BF16 and adapter parameters stay FP32. During feature replay,
    use encoder-device BF16 autocast for adapter matrix multiplications. The
    selected blocks run non-reentrant checkpointing with stochastic modules
    frozen. For pure evaluation, callers can subsequently use encoder.eval().
    """
    if rank < 1 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    encoders = [(midnight, 1536, 40, 8), (phikon, 1024, 24, 6)]
    targets = []
    for encoder, width, depth, tail in encoders:
        layers = encoder.encoder.layer
        if (encoder.config.hidden_size, len(layers)) != (width, depth):
            raise ValueError("Expected the Midnight-12k and Phikon-v2 DINOv2 encoders")
        blocks = list(layers[-tail:])
        for block in blocks:
            attention = block.attention.attention
            if any(not isinstance(getattr(attention, name), nn.Linear) for name in ("query", "value")):
                raise ValueError("Expected unadapted DINOv2 query and value projections")
            if gradient_checkpointing and not hasattr(block, "gradient_checkpointing"):
                raise ValueError("CoPIR checkpointing requires Transformers DINOv2 checkpointable blocks")
        targets.append((encoder, layers, blocks))
    if strict_attention:
        from transformers import AttentionInterface

        AttentionInterface.register("copir_inverse8", inverse8_attention)
    params = []
    for encoder, layers, blocks in targets:
        if strict_attention:
            encoder.set_attn_implementation("copir_inverse8")
        encoder.requires_grad_(False).eval().to(dtype=backbone_dtype)
        if gradient_checkpointing:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            active = set(blocks)
            for block in layers:
                block.gradient_checkpointing = block in active
                # Only this flag activates the checkpoint wrapper. Dropout and
                # drop-path children remain in eval mode for exact replay.
                block.training = block in active
        for block in blocks:
            attention = block.attention.attention
            for name in ("query", "value"):
                adapter = LoRALinear(getattr(attention, name), rank, alpha)
                setattr(attention, name, adapter)
                params.extend((*adapter.down.parameters(), *adapter.up.parameters()))
    return params


def encode_lora_batch(encoder, patches_rgb, encoder_name):
    """Differentiable official CLS readout from one registered RGB microbatch.

    Input is uint8 BHWC. Keep the same fixed preprocessing in the no-grad
    feature pass and the gradient replay. Returns FP32 for fold PCA and CoPIR.
    """
    from ..server.encoders import get_encoder_spec

    if encoder_name not in ("midnight-12k", "phikon-v2"):
        raise ValueError("Expected Midnight-12k or Phikon-v2")
    spec = get_encoder_spec(encoder_name)
    base = next(encoder.parameters())
    rgb = torch.as_tensor(patches_rgb, device=base.device)
    if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (spec.img_size, spec.img_size, 3):
        raise ValueError(f"Expected uint8 BHWC crops at {spec.img_size} x {spec.img_size}")
    pixels = rgb.permute(0, 3, 1, 2).float() / 255
    mean = pixels.new_tensor(spec.mean)[None, :, None, None]
    std = pixels.new_tensor(spec.std)[None, :, None, None]
    with torch.autocast(base.device.type, dtype=torch.bfloat16, enabled=base.dtype == torch.bfloat16):
        tokens = encoder(pixel_values=((pixels - mean) / std).to(base.dtype)).last_hidden_state
    prefix = 1 + int(getattr(encoder.config, "num_register_tokens", spec.reg_tokens))
    if tokens.shape[1:] != (prefix + spec.num_spatial_tokens, spec.embed_dim):
        raise ValueError(f"{encoder_name}: received unexpected CLS/prefix/spatial token layout")
    tokens = tokens.float()
    cls = tokens[:, 0]
    return torch.cat((cls, tokens[:, prefix:].mean(1)), dim=1) if spec.concat_mean_patch_to_cls else cls
