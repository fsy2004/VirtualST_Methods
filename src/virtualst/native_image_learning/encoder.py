"""Deterministic ordered H-information shared by native and measure estimators.

No acquisition or fitting executes on import. Local spatial processing precedes
pooling. Source features/full summaries never consume C0; capture views do.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import hashlib
import json
import math
from typing import Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .evidence import SceneEvidence, SceneGeometry, EvidenceIdentity, EvidenceScaler, MODES
from .pretrained_tail import OriginalKaikoTail, OriginalTailProvenance, tail_state_identity


def _moments(x: Tensor, weights: Tensor) -> Tensor:
    mass = weights.sum()
    if not bool(torch.isfinite(mass)) or not bool(mass > 0):
        raise ValueError("summary requires finite positive support weight")
    w = weights / mass
    return torch.cat(((w[:, None] * x).sum(0), (w[:, None] * x.square()).sum(0)), 0)


def _indices(ids: tuple[str, ...], requested: tuple[str, ...] | None, device) -> Tensor:
    if requested is None:
        return torch.arange(len(ids), device=device)
    if not isinstance(requested, tuple) or not requested or len(set(requested)) != len(requested):
        raise ValueError("query subset requires unique ordered native IDs")
    lookup = {name: j for j, name in enumerate(ids)}
    if any(name not in lookup for name in requested):
        raise ValueError("query requested a support outside canonical native universe")
    return torch.tensor([lookup[name] for name in requested], dtype=torch.long, device=device)


@dataclass(frozen=True)
class EncodedScene:
    unit_features: Tensor
    atom_features: Tensor | None
    native_features: Tensor
    native_second_moment: Tensor
    native_geometry_features: Tensor
    full_summary: Tensor
    capture_summary: Tensor
    summary_features: Tensor
    geometry: SceneGeometry
    identity: EvidenceIdentity
    evidence_mode: str
    encoder_state_id: str
    parameter_versions: tuple[int, ...]
    encoder_instance_id: int

    @property
    def source_kind(self) -> str:
        return self.geometry.source_kind

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return self.geometry.unit_ids

    @property
    def native_ids(self) -> tuple[str, ...]:
        return self.geometry.native_ids

    @property
    def summary_mass_kind(self) -> str:
        return "relative_image_area" if self.source_kind == "microdomain" else "native_index_count"

    @property
    def native_geometry_feature_names(self) -> tuple[str, str, str]:
        first = "log_captured_reference_area" if self.source_kind == "microdomain" else "log_unit_index_weight"
        return first, "relative_native_x", "relative_native_y"

    def kernel_features(self, *, include_full_summary: bool = True) -> Tensor:
        """Capture-independent function inputs; no capture_summary/native view."""
        if not include_full_summary:
            return self.unit_features
        return torch.cat((self.unit_features, self.full_summary.expand(self.unit_features.shape[0], -1)), -1)

    def require_atoms(self) -> Tensor:
        if self.atom_features is None:
            raise ValueError("native-index descriptors/prefixes do not supply a tissue atom measure")
        return self.atom_features


class _OrderedBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        h = self.norm1(tokens)
        # Same-valued view keeps the mathematical self-attention but prevents
        # nn.MHA's separate eval-only self-attention fast path. This is local to
        # this module; no global backend flag is mutated. Hardware SDPA rounding
        # is still an explicit numerical limitation, not bitwise portability.
        update, _ = self.attention(h, h, h.view_as(h), key_padding_mask=valid <= 0, need_weights=False)
        tokens = tokens + update
        tokens = tokens + self.ffn(self.norm2(tokens))
        return torch.where(valid[..., None] > 0, tokens, torch.zeros_like(tokens))


class _RecomputeContext:
    """Reusable checkpoint bookkeeping for retained graphs and repeat VJPs."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.previous = []

    def __enter__(self):
        self.previous.append(self.encoder._in_recompute)
        self.encoder._in_recompute = True
        self.encoder.work["checkpoint_recomputations"] += 1
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.encoder._in_recompute = self.previous.pop()
        return False


class ImageEvidenceEncoder(nn.Module):
    """Complete finite image conditioner; deterministic for profile/backtracking.

    `native_prefix` means supplied CLS+row-major native crop prefixes. It neither
    loads nor assumes availability of any particular block/weight/cache.
    """
    def __init__(self, *, mode: str, input_width: int, hidden: int = 32,
                 heads: int = 4, local_layers: int = 2, context_layers: int = 2,
                 pooled_grid: int = 4, use_halo: bool = False,
                 max_attention_pairs: int = 1_000_000_000,
                 max_convolution_sites: int = 100_000_000,
                 unit_batch_size: int = 8, checkpoint_local: bool = True,
                 input_staging: bool = True, max_staged_bytes: int = 268_435_456,
                 prefix_backbone: str = "small_adapter", context_policy: str = "frozen_prefix_cls",
                 proper_tail_origin: dict | None = None, tail_attention_backend: str = "sdpa"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown encoder evidence mode")
        integer_args = dict(input_width=input_width, hidden=hidden, heads=heads, local_layers=local_layers,
                            context_layers=context_layers, pooled_grid=pooled_grid,
                            max_attention_pairs=max_attention_pairs, max_convolution_sites=max_convolution_sites,
                            unit_batch_size=unit_batch_size, max_staged_bytes=max_staged_bytes)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in integer_args.values()) or hidden % heads:
            raise ValueError("positive finite dimensions/budgets and hidden divisible by heads required")
        if not isinstance(use_halo, bool) or mode == "native_descriptor" and use_halo:
            raise ValueError("native descriptor mode has no ordered halo evidence")
        if not isinstance(checkpoint_local, bool) or not isinstance(input_staging, bool):
            raise ValueError("explicit staging/checkpoint boolean choices required")
        if prefix_backbone not in ("small_adapter", "kaiko_block11") or context_policy not in ("frozen_prefix_cls", "shared_tail"):
            raise ValueError("explicit prefix backbone/context policy required")
        if prefix_backbone == "kaiko_block11" and (mode != "native_prefix" or input_width != 778 or not use_halo):
            raise ValueError("proper Kaiko route requires full native local/context prefixes and 768+10 declared H-only channels")
        if prefix_backbone == "small_adapter" and proper_tail_origin is not None:
            raise ValueError("small adapter cannot claim proper-tail initialization")
        self.config = dict(mode=mode, **integer_args, use_halo=use_halo,
                           checkpoint_local=checkpoint_local, input_staging=input_staging,
                           prefix_backbone=prefix_backbone, context_policy=context_policy,
                           proper_tail_origin=None if proper_tail_origin is None else OriginalTailProvenance.from_dict(proper_tail_origin).to_dict(),
                           tail_attention_backend=tail_attention_backend)
        self.mode, self.input_width, self.hidden = mode, input_width, hidden
        self.heads, self.local_layers, self.context_layers = heads, local_layers, context_layers
        self.pooled_grid, self.use_halo = pooled_grid, use_halo
        self.max_attention_pairs, self.max_convolution_sites = max_attention_pairs, max_convolution_sites
        self.unit_batch_size, self.checkpoint_local = unit_batch_size, checkpoint_local
        self.input_staging, self.max_staged_bytes = input_staging, max_staged_bytes
        self.prefix_backbone, self.context_policy = prefix_backbone, context_policy
        if prefix_backbone == "kaiko_block11":
            self.kaiko_tail = OriginalKaikoTail(provenance=proper_tail_origin, attention_backend=tail_attention_backend)
            self.tail_local_projection = nn.Sequential(nn.Linear(1544, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.tail_context_projection = nn.Linear(768, hidden)
        elif mode == "native_descriptor":
            self.descriptor_stem = nn.Sequential(nn.Linear(input_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        else:
            if mode == "ordered_patch":
                self.pixel_stem = nn.Sequential(nn.Conv2d(input_width + 1, hidden, 3, padding=1), nn.SiLU(),
                                                nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
            else:
                self.token_stem = nn.Linear(input_width, hidden)
            self.position = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            if mode == "native_prefix":
                self.cls_type = nn.Parameter(torch.zeros(hidden))
            self.local_blocks = nn.ModuleList([_OrderedBlock(hidden, heads) for _ in range(local_layers)])
            self.pool_score = nn.Linear(hidden, 1)
            if use_halo:
                self.halo_attention = nn.MultiheadAttention(hidden, heads, dropout=0., batch_first=True)
        self.neighbor_value = nn.Linear(hidden, hidden, bias=False)
        self.neighbor_position = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden, bias=False))
        self.neighbor_fusion = nn.Sequential(nn.Linear(2 * hidden if use_halo else hidden, hidden), nn.SiLU())
        self.context_self = nn.Linear(hidden, hidden)
        self.context_neighbor = nn.Linear(hidden, hidden, bias=False)
        self.context_global = nn.Linear(2 * hidden, hidden, bias=False)
        self.source_fusion = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.reset_work()

    def reset_work(self):
        self.work = dict(encode_attempts=0, encode_returns=0, input_value_visits=0,
                        local_token_visits=0, convolution_sites=0, attention_pairs=0,
                        graph_directed_edge_visits=0, context_unit_visits=0,
                        source_summary_unit_visits=0, capture_nnz_visits=0,
                        native_unit_visits=0, anchor_scene_encodes=0,
                        fingerprint_calls=0, fingerprint_bytes=0, local_chunk_calls=0,
                        staged_value_bytes=0, checkpoint_calls=0, checkpoint_recomputations=0,
                        recompute_input_value_visits=0, recompute_attention_pairs=0,
                        recompute_convolution_sites=0, late_tail_attempts=0, late_tail_returns=0,
                        late_tail_rows=0, late_tail_recompute_rows=0, late_tail_mac_estimate=0,
                        evidence_guard_checks=0, evidence_full_validations=0)
        self._in_recompute = False

    def parameter_versions(self) -> tuple[int, ...]:
        return tuple(p._version for p in self.parameters())

    def state_fingerprint(self) -> str:
        """Explicit terminal-state identity operation; not a per-forward hidden cost."""
        digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode())
        self.work["fingerprint_calls"] += 1
        for name, value in self.state_dict().items():
            x = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(x.dtype).encode())
            digest.update(str(tuple(x.shape)).encode())
            digest.update(x.numpy().tobytes())
            self.work["fingerprint_bytes"] += x.numel() * x.element_size()
        return digest.hexdigest()

    def assert_current(self, encoded: EncodedScene):
        if encoded.encoder_instance_id != id(self) or encoded.parameter_versions != self.parameter_versions():
            raise ValueError("encoded context is stale; refresh full scene and inducing anchor features after encoder changes")

    def initialize_original_tail(self, state, provenance) -> dict:
        if self.prefix_backbone != "kaiko_block11":
            raise ValueError("proper-tail material cannot initialize a small adapter")
        receipt = self.kaiko_tail.initialize_original(state, provenance)
        self.config["proper_tail_origin"] = self.kaiko_tail.origin.to_dict()
        return receipt

    def require_material_ready(self) -> dict:
        if self.prefix_backbone == "kaiko_block11":
            if self.kaiko_tail.origin is None or int(self.kaiko_tail._qualified_original.item()) != 1:
                raise ValueError("SOURCE_GAP: required original image-only tail material is not qualified")
            if any(p.dtype != torch.float32 for p in self.kaiko_tail.parameters()):
                raise ValueError("proper original late-block arithmetic must remain float32")
            return dict(prefix_backbone=self.prefix_backbone, original_tail_identity=self.kaiko_tail.origin.initial_tail_identity,
                        prefix_identity=self.kaiko_tail.origin.prefix_identity, context_policy=self.context_policy)
        return dict(prefix_backbone=self.prefix_backbone, material="no proper pretrained tail claimed")

    def require_original_initial_tail(self) -> None:
        """Use at clean initialization, never as a requirement on fitted query state."""
        self.require_material_ready()
        if self.prefix_backbone == "kaiko_block11":
            state = {name: value.detach() for name, value in self.kaiko_tail.named_parameters()}
            if tail_state_identity(state) != self.kaiko_tail.origin.initial_tail_identity:
                raise ValueError("RNA-adapted tail cannot be declared clean image-only initialization")

    def parameter_role(self, name: str) -> str:
        if name not in dict(self.named_parameters()):
            raise ValueError("unknown encoder parameter")
        return "pretrained_tail" if name.startswith("kaiko_tail.") else "image_adapter"

    def optimizer_groups(self, *, base_lr: float, tail_lr_factor: float = .1) -> list[dict]:
        if not all(math.isfinite(x) and x > 0 for x in (base_lr, tail_lr_factor)):
            raise ValueError("positive explicit adapter/tail learning rates required")
        grouped = {"pretrained_tail": [], "image_adapter": []}
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                grouped["pretrained_tail" if name.startswith("kaiko_tail.") else "image_adapter"].append(parameter)
        return [dict(params=values, lr=base_lr * (tail_lr_factor if role == "pretrained_tail" else 1.), role=role)
                for role, values in grouped.items() if values]

    def _admit_attention(self, batch: int, query: int, key: int):
        work = batch * query * key * self.heads
        self.work["attention_pairs"] += work
        if self._in_recompute:
            self.work["recompute_attention_pairs"] += work

    def _recompute_context(self):
        # torch's nonreentrant checkpoint retains this context object and may
        # re-enter it for another VJP on a retained graph. A generator context
        # manager is single-use and fails on that valid second backward.
        return _RecomputeContext(self)

    def _preflight_local_work(self, scene: SceneEvidence, parameter: Tensor):
        n = scene.values.shape[0]
        pairs, sites = 0, 0
        token_sizes = []
        inputs = [scene.values] + ([scene.halo_values] if self.use_halo else [])
        if self.prefix_backbone == "kaiko_block11":
            if scene.prefix_auxiliary is None or scene.grid_shape != (14, 14) or parameter.dtype != torch.float32:
                raise ValueError("proper original tail requires exact float64 auxiliaries, 14x14 layout and float32 computation")
            if not bool((scene.valid == 1).all()) or not bool((scene.halo_valid == 1).all()):
                raise ValueError("complete original prefixes cannot be token-masked or treated as crop-weight masks")
            if self.kaiko_tail.origin is None or self.kaiko_tail.origin.prefix_identity not in scene.identity.feature_recipe_id:
                raise ValueError("proper tail/prefix material identity is not bound to the evidence recipe")
            expected_side = "log_native_crop_mass,valid_fraction,local_rgb_mean_r,local_rgb_mean_g,local_rgb_mean_b,context_rgb_mean_r,context_rgb_mean_g,context_rgb_mean_b"
            if not scene.identity.feature_recipe_id.endswith(":native_prefix_aux_v1:local_weights=present:" + expected_side):
                raise ValueError("proper tail requires the recorded complete auxiliary channel layout")
            pairs = n * 197 * 197 * 12 * (2 if self.context_policy == "shared_tail" else 1)
        for x in inputs:
            if self.prefix_backbone == "kaiko_block11":
                continue
            if self.mode == "native_descriptor":
                token_sizes.append(0)
                continue
            if self.mode == "ordered_patch":
                t = min(self.pooled_grid, x.shape[2], x.shape[3]) ** 2
                sites += 2 * n * x.shape[2] * x.shape[3]
            else:
                t = x.shape[1]
            token_sizes.append(t)
            pairs += self.local_layers * n * t * t * self.heads
        if self.use_halo and self.prefix_backbone != "kaiko_block11":
            pairs += n * token_sizes[1] * self.heads
        if pairs > self.max_attention_pairs or sites > self.max_convolution_sites:
            raise ValueError("declared complete local/halo work exceeds per-encode cap")
        chunk = min(n, self.unit_batch_size)
        # Three feature-sized buffers price raw staging/normalization/temp work;
        # attention/model activations are separately bounded by dimensions/work.
        feature_values = sum(math.prod(x.shape[1:]) for x in inputs) * chunk
        if 3 * feature_values * parameter.element_size() > self.max_staged_bytes:
            raise ValueError("local staging-buffer budget exceeded; choose an explicit smaller chunk")

    def _spatial_tokens(self, x: Tensor, valid: Tensor, positions: Tensor | None) -> tuple[Tensor, Tensor]:
        if self.mode == "ordered_patch":
            sites = 2 * x.shape[0] * x.shape[2] * x.shape[3]
            self.work["convolution_sites"] += sites
            if self._in_recompute:
                self.work["recompute_convolution_sites"] += sites
            u = self.pixel_stem(torch.cat((x, (valid > 0).to(x.dtype)[:, None]), 1))
            p = min(self.pooled_grid, x.shape[2], x.shape[3])
            weight = F.adaptive_avg_pool2d(valid[:, None], (p, p))
            pooled = F.adaptive_avg_pool2d(u * valid[:, None], (p, p))
            pooled = pooled / torch.where(weight > 0, weight, torch.ones_like(weight))
            tokens = pooled.flatten(2).transpose(1, 2)
            valid_tokens = weight.flatten(1)
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, p, dtype=x.dtype, device=x.device),
                                   torch.linspace(-1, 1, p, dtype=x.dtype, device=x.device), indexing="ij")
            pos = torch.stack((xx, yy), -1).reshape(-1, 2)
        else:
            tokens = self.token_stem(x)
            valid_tokens, pos = valid, positions
        tokens = tokens + self.position(pos)
        if self.mode == "native_prefix":
            indicator = tokens.new_zeros((1, tokens.shape[1], 1))
            indicator[:, 0] = 1
            tokens = tokens + indicator * self.cls_type
        self.work["local_token_visits"] += tokens.shape[0] * tokens.shape[1]
        for block in self.local_blocks:
            self._admit_attention(tokens.shape[0], tokens.shape[1], tokens.shape[1])
            tokens = block(tokens, valid_tokens)
        return tokens, valid_tokens

    def _local_chunk(self, raw: Tensor, valid: Tensor, positions: Tensor | None,
                     halo_raw: Tensor | None, halo_valid: Tensor | None, halo_positions: Tensor | None,
                     aux_weights: Tensor | None = None, aux_geometry: Tensor | None = None, aux_rgb: Tensor | None = None,
                     *, scaler: EvidenceScaler, device, dtype) -> Tensor:
        self.work["local_chunk_calls"] += 1
        values = raw.numel() + (0 if halo_raw is None else halo_raw.numel())
        self.work["input_value_visits"] += values
        if self._in_recompute:
            self.work["recompute_input_value_visits"] += values

        def stage(x, chosen_dtype=None):
            if x is None:
                return None
            chosen_dtype = dtype if chosen_dtype is None else chosen_dtype
            if x.device != torch.device(device) or x.dtype != chosen_dtype:
                self.work["staged_value_bytes"] += x.numel() * torch.empty((), dtype=chosen_dtype).element_size()
            return x.to(device=device, dtype=chosen_dtype)

        raw, valid, positions = stage(raw), stage(valid), stage(positions)
        if self.prefix_backbone == "kaiko_block11":
            # NEVER fit-rescale the first 768 prefix channels before the original tail.
            halo_raw = stage(halo_raw)
            weights = stage(aux_weights, torch.float64)
            geo, rgb = stage(aux_geometry, torch.float64), stage(aux_rgb, torch.float64)
            late = self._proper_tail(raw[..., :768])
            patches = late[:, 1:].to(torch.float64)
            weights = weights / weights.sum(1, keepdim=True)
            mean = (patches * weights[..., None]).sum(1)
            variance = ((patches - mean[:, None]).square() * weights[..., None]).sum(1)
            side = torch.cat((geo, rgb), -1).to(dtype)
            side = (side - side.new_tensor(scaler.mean[770:778])) / side.new_tensor(scaler.scale[770:778])
            local = self.tail_local_projection(torch.cat((mean.to(dtype), (variance.clamp_min(0) + 1e-12).sqrt().to(dtype), side), -1))
            context = (self._proper_tail(halo_raw[..., :768])[:, 0] if self.context_policy == "shared_tail" else halo_raw[:, 0, :768])
            return torch.cat((local, self.tail_context_projection(context)), -1)
        x = scaler.normalize_values(raw, valid)
        if self.mode == "native_descriptor":
            return self.descriptor_stem(x)
        tokens, token_valid = self._spatial_tokens(x, valid, positions)
        local = self._pool(tokens, token_valid)
        if not self.use_halo:
            return local
        halo_raw, halo_valid, halo_positions = stage(halo_raw), stage(halo_valid), stage(halo_positions)
        halo, halo_weights = self._spatial_tokens(scaler.normalize_values(halo_raw, halo_valid), halo_valid, halo_positions)
        self._admit_attention(local.shape[0], 1, halo.shape[1])
        halo_read, _ = self.halo_attention(local[:, None], halo, halo, key_padding_mask=halo_weights <= 0, need_weights=False)
        return torch.cat((local, halo_read[:, 0]), -1)

    def _proper_tail(self, values: Tensor) -> Tensor:
        n = values.shape[0]
        self.work["late_tail_attempts"] += 1
        self.work["late_tail_rows"] += n
        self.work["late_tail_mac_estimate"] += n * (12 * 197 * 768 * 768 + 2 * 197 * 197 * 768)
        self.work["attention_pairs"] += n * 12 * 197 * 197
        if self._in_recompute:
            self.work["late_tail_recompute_rows"] += n
            self.work["recompute_attention_pairs"] += n * 12 * 197 * 197
        value = self.kaiko_tail(values)
        self.work["late_tail_returns"] += 1
        return value

    def _pool(self, tokens: Tensor, valid: Tensor) -> Tensor:
        logits = self.pool_score(tokens).squeeze(-1) + torch.where(valid > 0, valid, torch.ones_like(valid)).log()
        logits = logits.masked_fill(valid <= 0, -torch.inf)
        weights = logits.softmax(-1)
        return (weights[..., None] * tokens).sum(1)

    def _neighbors(self, x: Tensor, g: SceneGeometry, *, positional: bool) -> Tensor:
        left, right = g.edge_index
        a, b = torch.cat((left, right)), torch.cat((right, left))
        w = torch.cat((g.edge_weight, g.edge_weight))
        values = self.neighbor_value(x[b]) if positional else self.context_neighbor(x[b])
        if positional:
            delta = (g.unit_coordinates[b] - g.unit_coordinates[a]) / g.coordinate_scale
            values = values + self.neighbor_position(delta)
        out = torch.zeros_like(x).index_add(0, a, w[:, None] * values)
        degree = x.new_zeros(x.shape[0]).index_add(0, a, w)
        self.work["graph_directed_edge_visits"] += a.numel()
        return out / torch.where(degree > 0, degree, torch.ones_like(degree))[:, None]

    def _native_view(self, x: Tensor, g: SceneGeometry) -> tuple[Tensor, Tensor, Tensor]:
        if g.source_kind == "native_index":
            mean, second = x, x.square()
            area = x.new_ones(x.shape[0])
        else:
            c = g.capture
            idx = c.indices()
            w = c.values() * g.areas[idx[1]]
            area = x.new_zeros(len(g.native_ids)).index_add(0, idx[0], w)
            if not bool(torch.isfinite(area).all()) or not bool((area > 0).all()):
                raise FloatingPointError("invalid native captured-area weights")
            weighted = torch.sparse_coo_tensor(idx, w, c.shape, dtype=x.dtype, device=x.device).coalesce()
            mean = torch.sparse.mm(weighted, x) / area[:, None]
            second = torch.sparse.mm(weighted, x.square()) / area[:, None]
            self.work["capture_nnz_visits"] += 2 * c._nnz()
        # Native coordinates are readout geometry; they never feed source x through C.
        relative = (g.native_coordinates - g.unit_coordinates.mean(0)) / g.coordinate_scale
        self.work["native_unit_visits"] += mean.shape[0]
        return mean, second, torch.cat((area.log()[:, None], relative), -1)

    def forward(self, scene: SceneEvidence, scaler: EvidenceScaler, *, encoder_state_id: str = "live") -> EncodedScene:
        self.work["encode_attempts"] += 1
        admission = scene.validate()
        self.work["evidence_guard_checks" if admission == "guard" else "evidence_full_validations"] += 1
        self.require_material_ready()
        if scene.mode != self.mode or scene.feature_width != self.input_width or not isinstance(encoder_state_id, str) or not encoder_state_id:
            raise ValueError("encoder/evidence mode or width/state identity mismatch")
        parameter = next(self.parameters())
        if parameter.dtype not in (torch.float32, torch.float64):
            raise ValueError("encoder computation requires float32/64")
        if not self.input_staging and (scene.values.dtype != parameter.dtype or scene.values.device != parameter.device):
            raise ValueError("evidence/model dtype/device mismatch")
        if self.input_staging and scene.values.device.type != "cpu" and scene.values.device != parameter.device:
            raise ValueError("implicit cross-GPU evidence transfer is not admitted")
        if self.use_halo and scene.halo_values is None:
            raise ValueError("encoder requires its declared halo evidence")
        scaler.validate_contract(scene)
        self._preflight_local_work(scene, parameter)
        geometry = scene.geometry.to(device=parameter.device, dtype=parameter.dtype)
        chunks = []
        use_checkpoint = self.checkpoint_local and torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())

        def compute(*args):
            return self._local_chunk(*args, scaler=scaler, device=parameter.device, dtype=parameter.dtype)

        for start in range(0, scene.values.shape[0], self.unit_batch_size):
            stop = min(start + self.unit_batch_size, scene.values.shape[0])
            def sliced(x, position=False):
                if x is None:
                    return None
                return x if position and x.ndim == 2 else x[start:stop]
            args = (sliced(scene.values), sliced(scene.valid), sliced(scene.positions, True),
                    sliced(scene.halo_values) if self.use_halo else None,
                    sliced(scene.halo_valid) if self.use_halo else None,
                    sliced(scene.halo_positions, True) if self.use_halo else None,
                    None if scene.prefix_auxiliary is None else sliced(scene.prefix_auxiliary.weights),
                    None if scene.prefix_auxiliary is None else sliced(scene.prefix_auxiliary.geometry),
                    None if scene.prefix_auxiliary is None else sliced(scene.prefix_auxiliary.rgb))
            if use_checkpoint:
                self.work["checkpoint_calls"] += 1
                result = checkpoint(compute, *args, use_reentrant=False, preserve_rng_state=False,
                                    context_fn=lambda: (nullcontext(), self._recompute_context()))
            else:
                result = compute(*args)
            chunks.append(result)
        combined = torch.cat(chunks, 0)
        local = combined[:, :self.hidden]
        neighbor = self._neighbors(local, geometry, positional=True)
        if self.use_halo:
            neighbor = torch.cat((neighbor, combined[:, self.hidden:]), -1)
        neighbor = self.neighbor_fusion(neighbor)
        contextual = local
        weights = geometry.full_weights
        for _ in range(self.context_layers):
            summary = _moments(contextual, weights)
            self.work["source_summary_unit_visits"] += local.shape[0]
            contextual = F.silu(self.context_self(contextual) + self._neighbors(contextual, geometry, positional=False)
                                + self.context_global(summary)[None])
            self.work["context_unit_visits"] += local.shape[0]
        # This boundary is deliberately before every capture-dependent computation.
        units = self.source_fusion(torch.cat((local, neighbor, contextual), -1))
        full = _moments(units, weights)
        captured_weights = geometry.capture_weights
        captured = _moments(units, captured_weights)
        summary_features = torch.cat((full, captured, weights.sum().log()[None], captured_weights.sum().log()[None]), 0)
        native, native_second, native_geometry = self._native_view(units, geometry)
        self.work["source_summary_unit_visits"] += 2 * units.shape[0]
        if not all(bool(torch.isfinite(z).all()) for z in (units, full, captured, native, native_second, native_geometry, summary_features)):
            raise FloatingPointError("nonfinite learned H context")
        result = EncodedScene(units, units if geometry.source_kind == "microdomain" else None,
                              native, native_second, native_geometry, full, captured, summary_features, geometry, scene.identity, scene.mode,
                              encoder_state_id, self.parameter_versions(), id(self))
        self.work["encode_returns"] += 1
        return result

    encode = forward

    def encode_anchors(self, scenes: Sequence[SceneEvidence], refs: tuple[tuple[str, str], ...],
                       scaler: EvidenceScaler, *, encoder_state_id: str,
                       include_full_summary: bool = True) -> Tensor:
        """Refresh fitting anchors from full scene context; caller restricts fit membership.

        Returns differentiable kernel inputs. Final frozen coordinates can be
        persisted with the encoder/global posterior; query needs no training H.
        """
        if not refs or len(set(refs)) != len(refs):
            raise ValueError("unique nonempty (scene_id,unit_id) anchor refs required")
        by_id = {scene.identity.scene_id: scene for scene in scenes}
        if len(by_id) != len(scenes) or any(sid not in by_id for sid, _ in refs):
            raise ValueError("anchor scene identity mismatch")
        if any(sid not in scaler.fit_scene_ids for sid, _ in refs):
            raise ValueError("anchors must come from explicit fitting scenes")
        encoded = {}
        for sid in dict.fromkeys(sid for sid, _ in refs):
            self.work["anchor_scene_encodes"] += 1
            encoded[sid] = self.encode(by_id[sid], scaler, encoder_state_id=encoder_state_id)
        result = []
        for sid, uid in refs:
            context = encoded[sid]
            if uid not in context.unit_ids:
                raise ValueError("anchor unit absent from its fitting scene")
            result.append(context.kernel_features(include_full_summary=include_full_summary)[context.unit_ids.index(uid)])
        return torch.stack(result)


class PositiveNativeHead(nn.Module):
    """Strong ordinary native predictor on the identical complete learned context."""
    def __init__(self, *, hidden: int, n_genes: int, head_width: int = 64,
                 kind: str = "generic", positive_floor: float = 1e-8,
                 pooling: str = "moments", n_programs: int = 7):
        super().__init__()
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (hidden, n_genes, head_width)):
            raise ValueError("positive head dimensions required")
        if kind not in ("generic", "total_profile", "fixed_program") or pooling not in ("moments", "attention") or not (math.isfinite(positive_floor) and positive_floor > 0):
            raise ValueError("unknown head kind/invalid floor")
        if isinstance(n_programs, bool) or not isinstance(n_programs, int) or n_programs < 2 or kind == "fixed_program" and pooling != "moments":
            raise ValueError("fixed-program native head requires >=2 programs and native-row pooling")
        if kind == "fixed_program" and n_genes < 2:
            raise ValueError("distinct fixed-program profile contrasts require at least two genes")
        self.config = dict(hidden=hidden, n_genes=n_genes, head_width=head_width, kind=kind, positive_floor=positive_floor, pooling=pooling, n_programs=n_programs)
        self.hidden, self.n_genes, self.kind, self.positive_floor = hidden, n_genes, kind, positive_floor
        self.n_programs = n_programs
        self.pooling = pooling
        if pooling == "attention":
            self.attention_score = nn.Sequential(nn.Linear(3 * hidden + 2, head_width), nn.SiLU(), nn.Linear(head_width, 1))
        input_dim = (7 * hidden + 5) if kind == "fixed_program" else (6 * hidden + 5)
        output_dim = n_programs if kind == "fixed_program" else n_genes + (kind == "total_profile")
        if kind == "fixed_program":
            self.profile_logits = nn.Parameter(.02 * torch.randn(n_programs, n_genes))
        self.network = (nn.Sequential(nn.Linear(input_dim, output_dim)) if kind == "fixed_program" else
                        nn.Sequential(nn.Linear(input_dim, head_width), nn.SiLU(),
                                      nn.Linear(head_width, head_width), nn.SiLU(), nn.Linear(head_width, output_dim)))
        self.reset_work()

    def reset_work(self):
        self.work = dict(calls=0, native_rows=0, gene_outputs=0, capture_attention_visits=0,
                         program_neighbor_visits=0, program_gene_products=0)

    def _readout_moments(self, context: EncodedScene) -> tuple[Tensor, Tensor]:
        if self.pooling == "moments":
            return context.native_features, context.native_second_moment
        g, x = context.geometry, context.unit_features
        if g.source_kind != "microdomain":
            raise ValueError("capture attention requires E1 microdomain geometry; E0 uses its native-index moments")
        indices, values = g.capture.indices(), g.capture.values()
        positive = values > 0
        row, col = indices[:, positive]
        weight = values[positive] * g.areas[col]
        delta = (g.unit_coordinates[col] - g.native_coordinates[row]) / g.coordinate_scale
        score_input = torch.cat((x[col], context.full_summary.expand(row.numel(), -1), delta), -1)
        score = self.attention_score(score_input).flatten()
        # A detached stability shift leaves the exact softmax derivative unchanged.
        maximum = x.new_full((len(g.native_ids),), -torch.inf).scatter_reduce(0, row, score.detach(), reduce="amax", include_self=True)
        exp_weight = torch.exp(score - maximum[row]) * weight
        denominator = x.new_zeros(len(g.native_ids)).index_add(0, row, exp_weight)
        normalized = exp_weight / denominator[row]
        mean = x.new_zeros((len(g.native_ids), self.hidden)).index_add(0, row, normalized[:, None] * x[col])
        second = x.new_zeros((len(g.native_ids), self.hidden)).index_add(0, row, normalized[:, None] * x[col].square())
        self.work["capture_attention_visits"] += row.numel()
        return mean, second

    def forward(self, context: EncodedScene, *, native_ids: tuple[str, ...] | None = None) -> Tensor:
        if context.native_features.shape[1] != self.hidden or context.summary_features.shape != (4 * self.hidden + 2,):
            raise ValueError("head/context width mismatch")
        rows = _indices(context.native_ids, native_ids, context.native_features.device)
        if self.kind == "fixed_program":
            if context.source_kind != "native_index":
                raise ValueError("fixed-program transfer is defined on native rows, not a relabeled atom graph")
            z, g = context.unit_features, context.geometry
            i, j = g.edge_index
            target, source = torch.cat((i, j)), torch.cat((j, i))
            weight = torch.cat((g.edge_weight, g.edge_weight))
            total = z.new_zeros(z.shape[0]).index_add(0, target, weight)
            neighbor = torch.zeros_like(z).index_add(0, target, weight[:, None] * z[source])
            neighbor = neighbor / torch.where(total > 0, total, torch.ones_like(total))[:, None]
            features = torch.cat((z[rows], neighbor[rows], z[rows] * neighbor[rows],
                                  context.native_geometry_features[rows], context.summary_features.expand(rows.numel(), -1)), -1)
            self.work["program_neighbor_visits"] += target.numel()
        else:
            mean, second = self._readout_moments(context)
            features = torch.cat((mean[rows], second[rows], context.native_geometry_features[rows], context.summary_features.expand(rows.numel(), -1)), -1)
        self.work["calls"] += 1
        self.work["native_rows"] += rows.numel()
        self.work["gene_outputs"] += rows.numel() * self.n_genes
        output = self.network(features)
        if self.kind == "generic":
            mean = F.softplus(output) + self.positive_floor
        elif self.kind == "total_profile":
            total = F.softplus(output[:, :1]) + self.positive_floor
            mean = total * output[:, 1:].softmax(-1)
        else:
            amplitude = F.softplus(output) + self.positive_floor
            mean = amplitude @ self.profile_logits.softmax(-1)
            self.work["program_gene_products"] += rows.numel() * self.n_programs * self.n_genes
        if not bool(torch.isfinite(mean).all()) or not bool((mean > 0).all()):
            raise FloatingPointError("nonfinite/nonpositive native mean")
        return mean


class DirectNativeModel(nn.Module):
    """Ready-to-fit ordinary estimator; optimizer/selection belongs to shared learner."""
    def __init__(self, *, encoder: dict, head: dict):
        super().__init__()
        self.encoder = ImageEvidenceEncoder(**encoder)
        self.head = PositiveNativeHead(**head)
        if self.encoder.hidden != self.head.hidden:
            raise ValueError("encoder/head widths differ")
        self.config = dict(encoder=dict(self.encoder.config), head=dict(self.head.config))

    def refresh_config(self):
        self.config = dict(encoder=dict(self.encoder.config), head=dict(self.head.config))
        return self.config

    def reset_work(self):
        self.encoder.reset_work()
        self.head.reset_work()

    def work_snapshot(self) -> dict:
        return dict(encoder=dict(self.encoder.work), head=dict(self.head.work))

    def forward(self, scene: SceneEvidence, scaler: EvidenceScaler, *, native_ids: tuple[str, ...] | None = None,
                encoder_state_id: str = "live") -> Tensor:
        context = self.encoder(scene, scaler, encoder_state_id=encoder_state_id)
        return self.head(context, native_ids=native_ids)

    def mean_from_context(self, context: EncodedScene, *, native_ids: tuple[str, ...] | None = None) -> Tensor:
        self.encoder.assert_current(context)
        return self.head(context, native_ids=native_ids)


def native_mean_risk(mean: Tensor, counts: Tensor, observed: Tensor) -> Tensor:
    """Unnormalized half squared native error; caller applies explicit group weights."""
    if mean.shape != counts.shape or observed.shape != mean.shape or observed.dtype != torch.bool or observed.device != mean.device or counts.device != mean.device or counts.requires_grad:
        raise ValueError("fixed native counts/mask shape/device mismatch")
    if not mean.is_floating_point() or not bool(torch.isfinite(mean).all()):
        raise FloatingPointError("native risk requires finite floating predictions")
    y = counts[observed]
    if not bool(observed.any()) or not bool(torch.isfinite(y).all()) or not bool((y >= 0).all()) or not bool((y == y.round()).all()) or not bool((counts[~observed] == 0).all()):
        raise ValueError("observed integer counts and explicit zero-storage missing entries required")
    return .5 * (mean[observed] - y).square().sum()
