"""Plug-and-play frozen pathology foundation encoders with streaming orthonormal sketching.

Supports:
- UNI2-h (MahmoodLab/UNI2-h): ViT-H/14, 1536d, 16x16=256 spatial tokens, 8 register tokens
- Virchow2 (paige-ai/Virchow2): ViT-H/14, 1280d (2560d [CLS, mean_patch]), 16x16=256 tokens, 4 registers
- Kaiko ViT-B/16: 768d, 14x14=196 spatial tokens, 0 registers
- synthetic-debug / synthetic-virchow2: deterministic zero-download encoders for local tests

High-VRAM saturation features (RTX PRO 6000 96 GB / A100 / 4090):
- HardwareProfile auto-detection by GPU VRAM (batch size, RAM DataLoader workers, GPU pool width)
- Multi-worker RAM-prefetched WSIPatchDataset (per-worker lazy OpenSlide handles, pin_memory=True)
- Single-pass multi-encoder extraction (decode each WSI patch ONCE into RAM, run UNI2-h + Virchow2
  simultaneously on GPU in BF16, stream directly into seed-42 QR orthonormal 64d FP16 cache)
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence
from uuid import uuid4

import numpy as np

from .geometry_warp import GEOMETRY_VERSION, aligned_roi, as_affine, warp_aligned_patch

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
    DataLoader = None
    Dataset = object


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    extract_batch_size: int
    extract_num_workers: int
    prefetch_factor: int
    gpu_workers: int
    use_checkpointing: bool
    use_bf16: bool
    token_chunk_size: int  # 0 = chunkless full-tensor GEMM for high-VRAM GPUs
    pin_memory: bool = True


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "local": HardwareProfile(
        name="local_8gb",
        extract_batch_size=32,
        extract_num_workers=0,
        prefetch_factor=2,
        gpu_workers=1,
        use_checkpointing=True,
        use_bf16=False,
        token_chunk_size=1024,
        pin_memory=False,
    ),
    "4090": HardwareProfile(
        name="rtx4090_24gb",
        extract_batch_size=192,
        extract_num_workers=6,
        prefetch_factor=3,
        gpu_workers=2,
        use_checkpointing=False,
        use_bf16=True,
        token_chunk_size=4096,
        pin_memory=True,
    ),
    "a100": HardwareProfile(
        name="a100_40gb",
        extract_batch_size=384,
        extract_num_workers=8,
        prefetch_factor=4,
        gpu_workers=4,
        use_checkpointing=False,
        use_bf16=True,
        token_chunk_size=0,
        pin_memory=True,
    ),
    "pro6000": HardwareProfile(
        name="rtx_pro6000_96gb",
        extract_batch_size=768,
        extract_num_workers=12,
        prefetch_factor=4,
        gpu_workers=6,
        use_checkpointing=False,
        use_bf16=True,
        token_chunk_size=0,
        pin_memory=True,
    ),
}


def resolve_hardware_profile(profile: str = "auto", *, vram_gb_override: float | None = None) -> HardwareProfile:
    """Resolve hardware saturation settings automatically from GPU VRAM or explicit preset."""
    key = profile.strip().lower()
    if key != "auto":
        if key not in HARDWARE_PROFILES:
            raise KeyError(f"Unknown hardware profile '{profile}'. Expected auto or {sorted(HARDWARE_PROFILES)}")
        return HARDWARE_PROFILES[key]

    vram_gb = vram_gb_override
    if vram_gb is None:
        if torch is not None and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        else:
            vram_gb = 0.0

    if vram_gb >= 70.0:
        return HARDWARE_PROFILES["pro6000"]
    if vram_gb >= 35.0:
        return HARDWARE_PROFILES["a100"]
    if vram_gb >= 18.0:
        return HARDWARE_PROFILES["4090"]
    return HARDWARE_PROFILES["local"]


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    hf_repo: str | None
    timm_name: str | None
    img_size: int
    patch_size: int
    embed_dim: int
    cls_dim: int
    reg_tokens: int
    concat_mean_patch_to_cls: bool = False
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    gated: bool = True
    backend: str = "timm"  # "timm" | "hf_transformers" | "synthetic"

    @property
    def grid_size(self) -> int:
        if self.img_size % self.patch_size != 0:
            raise ValueError(f"img_size={self.img_size} not divisible by patch_size={self.patch_size}")
        return self.img_size // self.patch_size

    @property
    def num_spatial_tokens(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def num_prefix_tokens(self) -> int:
        return 1 + self.reg_tokens

    @property
    def total_tokens(self) -> int:
        return self.num_prefix_tokens + self.num_spatial_tokens


ENCODER_REGISTRY: dict[str, EncoderSpec] = {
    "midnight-12k": EncoderSpec(
        name="midnight-12k",
        hf_repo="kaiko-ai/midnight",
        timm_name=None,
        img_size=224,
        patch_size=14,
        embed_dim=1536,
        cls_dim=3072,  # Official Midnight classification embedding: concat([CLS, mean(spatial_patches)])
        reg_tokens=0,
        concat_mean_patch_to_cls=True,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        gated=False,
        backend="hf_transformers",
    ),
    "phikon-v2": EncoderSpec(
        name="phikon-v2",
        hf_repo="owkin/phikon-v2",
        timm_name=None,
        img_size=224,
        patch_size=16,
        embed_dim=1024,
        cls_dim=1024,
        reg_tokens=0,
        concat_mean_patch_to_cls=False,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        gated=False,
        backend="hf_transformers",
    ),
    "uni2-h": EncoderSpec(
        name="uni2-h",
        hf_repo="MahmoodLab/UNI2-h",
        timm_name="hf-hub:MahmoodLab/UNI2-h",
        img_size=224,
        patch_size=14,
        embed_dim=1536,
        cls_dim=1536,
        reg_tokens=8,
        concat_mean_patch_to_cls=False,
        gated=True,
        backend="timm",
    ),
    "virchow2": EncoderSpec(
        name="virchow2",
        hf_repo="paige-ai/Virchow2",
        timm_name="hf-hub:paige-ai/Virchow2",
        img_size=224,
        patch_size=14,
        embed_dim=1280,
        cls_dim=2560,  # Official Virchow2 embedding: concat([CLS, mean(spatial_patches)])
        reg_tokens=4,
        concat_mean_patch_to_cls=True,
        gated=True,
        backend="timm",
    ),
    "kaiko-vitb16": EncoderSpec(
        name="kaiko-vitb16",
        hf_repo="1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms",
        timm_name="hf-hub:1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms",
        img_size=224,
        patch_size=16,
        embed_dim=768,
        cls_dim=768,
        reg_tokens=0,
        concat_mean_patch_to_cls=False,
        gated=False,
        backend="timm",
    ),
    "synthetic-debug": EncoderSpec(
        name="synthetic-debug",
        hf_repo=None,
        timm_name=None,
        img_size=224,
        patch_size=14,
        embed_dim=1536,
        cls_dim=1536,
        reg_tokens=8,
        concat_mean_patch_to_cls=False,
        gated=False,
        backend="synthetic",
    ),
    "synthetic-virchow2": EncoderSpec(
        name="synthetic-virchow2",
        hf_repo=None,
        timm_name=None,
        img_size=224,
        patch_size=14,
        embed_dim=1280,
        cls_dim=2560,
        reg_tokens=4,
        concat_mean_patch_to_cls=True,
        gated=False,
        backend="synthetic",
    ),
}


def get_encoder_spec(name: str) -> EncoderSpec:
    key = name.strip().lower()
    if key not in ENCODER_REGISTRY:
        raise KeyError(f"Unknown encoder '{name}'. Available: {sorted(ENCODER_REGISTRY)}")
    return ENCODER_REGISTRY[key]


def strip_prefix_and_verify(raw_tokens: np.ndarray, spec: EncoderSpec) -> tuple[np.ndarray, np.ndarray]:
    """Split [B, 1 + reg + G*G, D] into (cls [B, cls_dim], spatial [B, G*G, D]).

    Explicitly discards register tokens [1 : 1 + reg_tokens] and verifies finite values
    and exact token count so spatial indexing can never silently shift by register count.
    """
    arr = np.asarray(raw_tokens)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D token tensor [B, T, D], got shape {arr.shape}")
    expected_t = spec.total_tokens
    if arr.shape[1] != expected_t or arr.shape[2] != spec.embed_dim:
        raise ValueError(
            f"{spec.name}: expected [B, {expected_t}, {spec.embed_dim}] "
            f"(1 CLS + {spec.reg_tokens} registers + {spec.num_spatial_tokens} spatial), "
            f"got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{spec.name}: non-finite values in raw encoder tokens")

    cls_tok = arr[:, 0, :].astype(np.float32, copy=False)
    spatial = arr[:, spec.num_prefix_tokens :, :].astype(np.float32, copy=False)
    if spatial.shape[1] != spec.num_spatial_tokens:
        raise AssertionError("Spatial token slice length mismatch")

    if spec.concat_mean_patch_to_cls:
        cls_out = np.concatenate((cls_tok, spatial.mean(axis=1)), axis=-1)
    else:
        cls_out = cls_tok
    if cls_out.shape[1] != spec.cls_dim:
        raise ValueError(f"{spec.name}: expected cls_dim={spec.cls_dim}, got {cls_out.shape[1]}")
    return cls_out, spatial


class OrthonormalSketcher:
    """Data-independent QR orthonormal projection D -> width with unit token RMS."""

    def __init__(self, embed_dim: int, width: int = 64, seed: int = 42):
        if width <= 0 or width > embed_dim:
            raise ValueError(f"Sketch width {width} must lie in [1, {embed_dim}]")
        self.embed_dim = int(embed_dim)
        self.width = int(width)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        q, _ = np.linalg.qr(rng.standard_normal((self.embed_dim, self.width)), mode="reduced")
        self.axes = q.astype(np.float32)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.axes).tobytes()).hexdigest()

    def project(self, spatial_tokens: np.ndarray, *, normalize_rms: bool = True) -> np.ndarray:
        """Project [B, T, D] -> [B, T, width] FP16."""
        arr = np.asarray(spatial_tokens, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[-1] != self.embed_dim:
            raise ValueError(f"Expected [B, T, {self.embed_dim}], got {arr.shape}")
        projected = arr @ self.axes
        if normalize_rms:
            rms = np.sqrt(np.mean(projected * projected, axis=-1, keepdims=True))
            if not np.all(np.isfinite(rms) & (rms > 0)):
                raise ValueError("Invalid projected token RMS (zero or non-finite patch token)")
            projected = projected / rms
        return projected.astype(np.float16)

    def project_torch(self, spatial_t: "torch.Tensor", *, normalize_rms: bool = True) -> "torch.Tensor":
        """On-GPU projection [B, T, D] -> [B, T, width] FP16 (avoids copying dense 1536d over PCIe!)."""
        axes_t = torch.as_tensor(self.axes, dtype=torch.float32, device=spatial_t.device)
        proj = spatial_t.float() @ axes_t
        if normalize_rms:
            rms = proj.square().mean(dim=-1, keepdim=True).sqrt()
            if not bool(torch.isfinite(rms).all() and (rms > 0).all()):
                raise ValueError("Invalid projected token RMS on GPU")
            proj = proj / rms
        return proj.to(torch.float16)


def _coords_signature(xy: np.ndarray, crop_px: float) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.asarray(xy, dtype=np.float64)).tobytes())
    digest.update(f"|crop={float(crop_px):.4f}".encode("utf-8"))
    return digest.hexdigest()


class WSIPatchDataset(Dataset):
    """Multi-worker RAM-prefetched WSI patch Dataset (OpenSlide -> tifffile+zarr -> PIL fallback).

    Critically uses tiled `tifffile` + `zarr` windowed slicing for BigTIFF (`.btf`) and
    OME-TIFF (`.ome.tif`) files rejected by OpenSlide so 30k x 30k RGB images are NEVER
    decoded whole into host RAM.
    """

    def __init__(self, wsi_path: str | Path, xy_px: np.ndarray, *, crop_px: float = 224.0,
                 out_size: int = 224, patch_to_he: np.ndarray | None = None):
        self.wsi_path = str(wsi_path)
        self.xy_px = np.asarray(xy_px, dtype=np.float64)
        self.crop_px = float(crop_px)
        self.crop_int = max(1, int(round(self.crop_px)))
        self.out_size = int(out_size)
        self.patch_to_he = None if patch_to_he is None else as_affine(patch_to_he)
        if self.patch_to_he is not None and self.patch_to_he.shape != (len(self.xy_px), 3, 3):
            raise ValueError("Expected one unit-window H&E transform per spot")
        self._slide = None
        self._tif = None
        self._zarr_arr = None
        self._zarr_layout: str | None = None  # "HWC" | "CHW" | "HW"
        self._img_wh: tuple[int, int] | None = None
        self._pil = None

    def __len__(self) -> int:
        return len(self.xy_px)

    def _open_tifffile_zarr(self) -> bool:
        ext = Path(self.wsi_path).suffix.lower()
        if ext not in (".tif", ".tiff", ".btf", ".svs"):
            return False
        try:
            import tifffile
            import zarr

            tif = tifffile.TiffFile(self.wsi_path)
            series = tif.series[0]
            store = series.aszarr(level=0)
            arr = zarr.open(store, mode="r")
            if isinstance(arr, zarr.Group):
                arr = arr["0"]
            shape = arr.shape
            if len(shape) == 3 and shape[2] in (3, 4):
                layout = "HWC"
                h, w = int(shape[0]), int(shape[1])
            elif len(shape) == 3 and shape[0] in (3, 4):
                layout = "CHW"
                h, w = int(shape[1]), int(shape[2])
            elif len(shape) == 2:
                layout = "HW"
                h, w = int(shape[0]), int(shape[1])
            else:
                tif.close()
                return False
            self._tif = tif
            self._zarr_arr = arr
            self._zarr_layout = layout
            self._img_wh = (w, h)
            return True
        except Exception:
            if self._tif is not None:
                try:
                    self._tif.close()
                except Exception:
                    pass
                self._tif = None
            return False

    def _ensure_open(self) -> None:
        if self._slide is not None or self._zarr_arr is not None or self._pil is not None:
            return
        from PIL import Image

        # 1) Try OpenSlide first (fastest for pyramid SVS/BTF).
        try:
            import openslide

            self._slide = openslide.OpenSlide(self.wsi_path)
            self._img_wh = tuple(int(v) for v in self._slide.dimensions)
            return
        except Exception:
            self._slide = None

        # 2) Try tiled tifffile + zarr windowed reads (handles Xenium OME-TIFF & BigTIFF without OOM!).
        if self._open_tifffile_zarr():
            return

        # 3) Fallback to PIL (for JPEG/PNG slides like STNet).
        Image.MAX_IMAGE_PIXELS = None
        self._pil = Image.open(self.wsi_path).convert("RGB")
        self._img_wh = self._pil.size

    def _read_zarr_rgb_window(self, x0: int, y0: int, width: int, height: int) -> np.ndarray:
        w, h = self._img_wh
        out = np.full((height, width, 3), 255, dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x0 + width), min(h, y0 + height)
        if sx1 <= sx0 or sy1 <= sy0:
            return out
        if self._zarr_layout == "HWC":
            patch = np.asarray(self._zarr_arr[sy0:sy1, sx0:sx1, :3])
        elif self._zarr_layout == "CHW":
            patch = np.transpose(np.asarray(self._zarr_arr[:3, sy0:sy1, sx0:sx1]), (1, 2, 0))
        else:
            gray = np.asarray(self._zarr_arr[sy0:sy1, sx0:sx1])
            patch = np.repeat(gray[..., None], 3, axis=-1)
        if patch.dtype != np.uint8:
            max_v = 65535.0 if patch.dtype == np.uint16 else max(float(patch.max()), 1.0)
            patch = np.clip(np.rint(patch.astype(np.float32) * (255.0 / max_v)), 0, 255).astype(np.uint8)
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = patch
        return out

    def _read_aligned_rgb(self, matrix) -> np.ndarray:
        x0, y0, width, height = aligned_roi(matrix)
        if self._zarr_arr is not None:
            roi = self._read_zarr_rgb_window(x0, y0, width, height)
        else:
            from PIL import Image

            w, h = self._img_wh
            x1, y1 = max(0, x0), max(0, y0)
            x2, y2 = min(w, x0 + width), min(h, y0 + height)
            canvas = Image.new("RGB", (width, height), (255, 255, 255))
            if x2 > x1 and y2 > y1:
                if self._slide is not None:
                    rgba = self._slide.read_region((x1, y1), 0, (x2 - x1, y2 - y1)).convert("RGBA")
                    canvas.paste(rgba, (x1 - x0, y1 - y0), rgba.getchannel("A"))
                else:
                    canvas.paste(self._pil.crop((x1, y1, x2, y2)), (x1 - x0, y1 - y0))
            roi = np.asarray(canvas)
        return warp_aligned_patch(roi, matrix, self.out_size, origin_xy=(x0, y0))

    def __getitem__(self, index: int) -> np.ndarray:
        from PIL import Image

        self._ensure_open()
        if self.patch_to_he is not None:
            return self._read_aligned_rgb(self.patch_to_he[index])
        cx, cy = self.xy_px[index]
        half = self.crop_px / 2.0
        x0 = int(round(cx - half))
        y0 = int(round(cy - half))
        if self._slide is not None:
            region = self._slide.read_region((x0, y0), 0, (self.crop_int, self.crop_int)).convert("RGB")
        elif self._zarr_arr is not None:
            arr = self._read_zarr_rgb_window(x0, y0, self.crop_int, self.crop_int)
            if self.crop_int == self.out_size:
                return arr
            region = Image.fromarray(arr, mode="RGB")
        else:
            w, h = self._pil.size
            canvas = Image.new("RGB", (self.crop_int, self.crop_int), (255, 255, 255))
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x0 + self.crop_int), min(h, y0 + self.crop_int)
            if sx1 > sx0 and sy1 > sy0:
                crop = self._pil.crop((sx0, sy0, sx1, sy1))
                canvas.paste(crop, (sx0 - x0, sy0 - y0))
            region = canvas
        if self.crop_int != self.out_size:
            region = region.resize((self.out_size, self.out_size), Image.Resampling.BICUBIC)
        return np.asarray(region, dtype=np.uint8)

    def __del__(self) -> None:
        for attr in ("_slide", "_tif", "_pil"):
            handle = getattr(self, attr, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass


def iter_wsi_patches(
    wsi_path: str | Path,
    xy_px: np.ndarray,
    *,
    crop_px: float = 224.0,
    out_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 0,
    prefetch_factor: int = 4,
    pin_memory: bool = False,
    patch_to_he: np.ndarray | None = None,
) -> Iterable[np.ndarray]:
    """Stream RGB uint8 patches [B, H, W, 3] using multi-worker RAM prefetching when num_workers > 0."""
    ds = WSIPatchDataset(wsi_path, xy_px, crop_px=crop_px, out_size=out_size, patch_to_he=patch_to_he)
    if torch is not None and DataLoader is not None and num_workers > 0:
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            prefetch_factor=prefetch_factor,
            drop_last=False,
        )
        for batch in loader:
            yield batch.numpy() if isinstance(batch, torch.Tensor) else np.asarray(batch, dtype=np.uint8)
        return

    buf: list[np.ndarray] = []
    for idx in range(len(ds)):
        buf.append(ds[idx])
        if len(buf) >= batch_size:
            yield np.stack(buf, axis=0)
            buf.clear()
    if buf:
        yield np.stack(buf, axis=0)


class FrozenPathologyExtractor:
    """Batched frozen encoder runner with on-GPU orthonormal sketching & atomic caching."""

    def __init__(
        self,
        encoder_name: str = "uni2-h",
        *,
        sketch_width: int = 64,
        sketch_seed: int = 42,
        device: str | None = None,
        dtype: str = "bfloat16",
        hf_token: str | None = None,
        compile_model: bool = False,
    ):
        self.spec = get_encoder_spec(encoder_name)
        self.sketcher = OrthonormalSketcher(self.spec.embed_dim, width=sketch_width, seed=sketch_seed)
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.compile_model = bool(compile_model)
        if torch is not None:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.amp_dtype = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }[dtype.lower()]
        else:
            self.device = None
            self.amp_dtype = None
        self._model = None

    def _build_backend_model(self):
        if self.spec.backend == "synthetic" or self.spec.name.startswith("synthetic-"):
            return self.spec.name
        if torch is None:
            raise RuntimeError("PyTorch is required to run real pathology foundation encoders")

        if self.hf_token:
            os.environ.setdefault("HF_TOKEN", self.hf_token)

        if self.spec.backend == "hf_transformers":
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise ImportError(
                    f"transformers is required for {self.spec.name} ({self.spec.hf_repo}). "
                    "Install dependencies via `pip install -r requirements_server.txt`."
                ) from exc
            model = AutoModel.from_pretrained(self.spec.hf_repo, token=self.hf_token)
        else:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    "timm is required for UNI2-h / Virchow2 extraction. "
                    "Install dependencies via `pip install -r requirements_server.txt`."
                ) from exc

            if self.spec.name == "uni2-h":
                timm_kwargs = {
                    "img_size": 224,
                    "patch_size": 14,
                    "depth": 24,
                    "num_heads": 24,
                    "init_values": 1e-5,
                    "embed_dim": 1536,
                    "mlp_ratio": 2.66667 * 2,
                    "num_classes": 0,
                    "no_embed_class": True,
                    "mlp_layer": timm.layers.SwiGLUPacked,
                    "act_layer": torch.nn.SiLU,
                    "reg_tokens": 8,
                    "dynamic_img_size": True,
                }
                model = timm.create_model(self.spec.timm_name, pretrained=True, **timm_kwargs)
            elif self.spec.name == "virchow2":
                model = timm.create_model(
                    self.spec.timm_name,
                    pretrained=True,
                    mlp_layer=timm.layers.SwiGLUPacked,
                    act_layer=torch.nn.SiLU,
                )
            else:
                model = timm.create_model(self.spec.timm_name, pretrained=True, num_classes=0)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.device)
        if self.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model, mode="reduce-overhead")
        return model

    @property
    def model(self):
        if self._model is None:
            self._model = self._build_backend_model()
        return self._model

    def _preprocess_uint8_to_gpu(self, patches_u8: np.ndarray) -> "torch.Tensor":
        """Move uint8 [B, H, W, 3] directly to GPU and normalize on-GPU (saves 4x PCIe bandwidth!)."""
        arr = np.asarray(patches_u8)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected RGB patch batch [B, H, W, 3], got {arr.shape}")
        if arr.shape[1] != self.spec.img_size or arr.shape[2] != self.spec.img_size:
            raise ValueError(
                f"{self.spec.name}: expected {self.spec.img_size}x{self.spec.img_size} patches, "
                f"got {arr.shape[1]}x{arr.shape[2]}"
            )
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device, non_blocking=True)
        x = t.permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(self.spec.mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.spec.std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        return x.sub_(mean).div_(std)

    def _synthetic_forward_tokens(self, patches_u8: np.ndarray) -> np.ndarray:
        b = len(patches_u8)
        g = self.spec.grid_size
        p = self.spec.patch_size
        d = self.spec.embed_dim
        arr = patches_u8.astype(np.float32) / 255.0
        cells = arr.reshape(b, g, p, g, p, 3).mean(axis=(2, 4)).reshape(b, g * g, 3)
        rng = np.random.default_rng(1337 + d)
        lift = rng.standard_normal((3, d)).astype(np.float32) / np.sqrt(3.0)
        spatial = cells @ lift + 0.05
        cls_tok = spatial.mean(axis=1, keepdims=True)
        regs = np.full((b, self.spec.reg_tokens, d), 9999.0, dtype=np.float32)
        return np.concatenate((cls_tok, regs, spatial), axis=1)

    def encode_batch(self, patches_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (cls_fp16 [B, cls_dim], sketched_tokens_fp16 [B, G*G, sketch_width])."""
        if self.spec.name.startswith("synthetic-"):
            raw = self._synthetic_forward_tokens(patches_u8)
            cls_vec, spatial = strip_prefix_and_verify(raw, self.spec)
            sketched = self.sketcher.project(spatial, normalize_rms=True)
            return cls_vec.astype(np.float16), sketched

        x = self._preprocess_uint8_to_gpu(patches_u8)
        use_amp = self.device.type == "cuda" and self.amp_dtype != torch.float32
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=use_amp
        ):
            if self.spec.backend == "hf_transformers":
                raw_t = self.model(pixel_values=x).last_hidden_state
            else:
                raw_t = self.model.forward_features(x)
        # Auto-detect register token count from HF config if present, else use spec.reg_tokens.
        reg_count = int(getattr(getattr(self.model, "config", None), "num_register_tokens", self.spec.reg_tokens))
        prefix_tokens = 1 + reg_count
        expected_t = prefix_tokens + self.spec.num_spatial_tokens
        if raw_t.ndim != 3 or raw_t.shape[1] != expected_t or raw_t.shape[2] != self.spec.embed_dim:
            raise ValueError(f"{self.spec.name}: expected [B, {expected_t}, {self.spec.embed_dim}], got {tuple(raw_t.shape)}")
        if not bool(torch.isfinite(raw_t).all()):
            raise ValueError(f"{self.spec.name}: non-finite values in raw encoder tokens")
        cls_t = raw_t[:, 0, :].float()
        spatial_t = raw_t[:, prefix_tokens:, :].float()
        if self.spec.concat_mean_patch_to_cls:
            cls_t = torch.cat((cls_t, spatial_t.mean(dim=1)), dim=-1)
        sketched_t = self.sketcher.project_torch(spatial_t, normalize_rms=True)
        return cls_t.to(torch.float16).cpu().numpy(), sketched_t.cpu().numpy()

    def build_cache_meta(self, slide_id: str, xy: np.ndarray, crop_px: float, *,
                         patch_to_he=None, wsi_path=None) -> tuple[dict, str]:
        meta = {
            "schema": "virtualst.server.slide_features.v1",
            "slide_id": slide_id,
            "encoder": self.spec.name,
            "embed_dim": self.spec.embed_dim,
            "cls_dim": self.spec.cls_dim,
            "grid_size": self.spec.grid_size,
            "num_spatial_tokens": self.spec.num_spatial_tokens,
            "reg_tokens_stripped": self.spec.reg_tokens,
            "sketch_width": self.sketcher.width,
            "sketch_seed": self.sketcher.seed,
            "n_spots": int(len(xy)),
            "crop_px": float(crop_px),
        }
        suffix = ""
        if patch_to_he is None:
            meta.update(sketch_sha256=self.sketcher.sha256, coord_sha256=_coords_signature(xy, crop_px))
        else:
            if wsi_path is None or np.shape(patch_to_he) != (len(xy), 3, 3):
                raise ValueError("Aligned caches require the source WSI and one affine per spot")
            source = Path(wsi_path).resolve()
            stat = source.stat()
            meta.update(schema="virtualst.server.slide_features.aligned.v1", geometry=GEOMETRY_VERSION,
                        interpolation="bilinear_level0", image_size=self.spec.img_size,
                        mean=list(self.spec.mean), std=list(self.spec.std), model=self.spec.hf_repo,
                        wsi_path=str(source), wsi_mtime_ns=stat.st_mtime_ns, wsi_size=stat.st_size)
            suffix = f"__{GEOMETRY_VERSION}"
        filename = f"{slide_id}__{self.spec.name}__w{self.sketcher.width}{suffix}.npz"
        return meta, filename

    def try_load_cached(self, slide_id: str, xy: np.ndarray, cache_dir: str | Path, *, crop_px: float = 224.0,
                        patch_to_he=None, wsi_path=None):
        meta, fname = self.build_cache_meta(slide_id, xy, crop_px, patch_to_he=patch_to_he, wsi_path=wsi_path)
        out_path = Path(cache_dir) / fname
        if not out_path.exists():
            return None
        with np.load(out_path, allow_pickle=False) as z:
            cached_meta = json.loads(z["meta"].item())
            same_geometry = patch_to_he is None or (
                "patch_to_he" in z and np.array_equal(z["patch_to_he"], as_affine(patch_to_he))
                and np.array_equal(z["sketch_axes"], self.sketcher.axes)
            )
            if cached_meta == meta and same_geometry:
                return {
                    "cls": z["cls"].astype(np.float32),
                    "tokens": z["tokens"].astype(np.float16),
                    "meta": cached_meta,
                    "cache_path": str(out_path),
                    "cache_hit": True,
                }
        return None

    def save_cached(
        self,
        slide_id: str,
        xy: np.ndarray,
        cls_all: np.ndarray,
        tok_all: np.ndarray,
        cache_dir: str | Path,
        *,
        crop_px: float = 224.0,
        patch_to_he=None,
        wsi_path=None,
    ) -> dict[str, np.ndarray | dict]:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        meta, fname = self.build_cache_meta(slide_id, xy, crop_px, patch_to_he=patch_to_he, wsi_path=wsi_path)
        out_path = cache_root / fname
        if len(cls_all) != len(xy) or len(tok_all) != len(xy):
            raise ValueError(f"{slide_id}: extracted {len(cls_all)} spots but xy has {len(xy)} coordinates")
        tmp_path = out_path.with_name(f".{out_path.name}.{uuid4().hex}.tmp.npz")
        geometry = ({} if patch_to_he is None else
                    {"patch_to_he": as_affine(patch_to_he), "sketch_axes": self.sketcher.axes})
        try:
            np.savez(
                tmp_path,
                cls=cls_all.astype(np.float16),
                tokens=tok_all.astype(np.float16),
                meta=np.array(json.dumps(meta, sort_keys=True)),
                **geometry,
            )
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return {
            "cls": cls_all.astype(np.float32),
            "tokens": tok_all.astype(np.float16),
            "meta": meta,
            "cache_path": str(out_path),
            "cache_hit": False,
        }

    def extract_or_load_slide(
        self,
        slide_id: str,
        xy: np.ndarray,
        patch_batch_iter: Callable[[], Iterable[np.ndarray]],
        cache_dir: str | Path,
        *,
        crop_px: float = 224.0,
        force: bool = False,
        patch_to_he=None,
        wsi_path=None,
    ) -> dict[str, np.ndarray | dict]:
        """Extract frozen features once and atomically cache compressed FP16 arrays on disk."""
        if not force:
            hit = self.try_load_cached(slide_id, xy, cache_dir, crop_px=crop_px,
                                       patch_to_he=patch_to_he, wsi_path=wsi_path)
            if hit is not None:
                return hit
        cls_chunks, tok_chunks = [], []
        for batch_u8 in patch_batch_iter():
            c, t = self.encode_batch(batch_u8)
            cls_chunks.append(c)
            tok_chunks.append(t)
        if not cls_chunks:
            raise ValueError(f"{slide_id}: empty patch iterator")
        return self.save_cached(
            slide_id,
            xy,
            np.concatenate(cls_chunks, axis=0),
            np.concatenate(tok_chunks, axis=0),
            cache_dir,
            crop_px=crop_px,
            patch_to_he=patch_to_he,
            wsi_path=wsi_path,
        )


def extract_multi_encoder_slide(
    extractors: Sequence[FrozenPathologyExtractor],
    slide_id: str,
    xy: np.ndarray,
    patch_batch_iter: Callable[[], Iterable[np.ndarray]],
    cache_dir: str | Path,
    *,
    crop_px: float = 224.0,
    force: bool = False,
    patch_to_he=None,
    wsi_path=None,
) -> dict[str, dict[str, np.ndarray | dict]]:
    """Single-pass multi-encoder WSI extraction (ideal for 96 GB RTX PRO 6000).

    Decodes each WSI patch batch from disk/RAM ONCE and runs every uncached encoder
    (e.g., UNI2-h + Virchow2) on that batch, eliminating duplicate WSI I/O completely.
    """
    if not extractors:
        raise ValueError("Expected at least one FrozenPathologyExtractor")
    results: dict[str, dict[str, np.ndarray | dict]] = {}
    missing: list[FrozenPathologyExtractor] = []
    for ext in extractors:
        hit = None if force else ext.try_load_cached(
            slide_id, xy, cache_dir, crop_px=crop_px, patch_to_he=patch_to_he, wsi_path=wsi_path
        )
        if hit is not None:
            results[ext.spec.name] = hit
        else:
            missing.append(ext)

    if not missing:
        return results

    cls_buf: dict[str, list[np.ndarray]] = {ext.spec.name: [] for ext in missing}
    tok_buf: dict[str, list[np.ndarray]] = {ext.spec.name: [] for ext in missing}
    got_batch = False
    for batch_u8 in patch_batch_iter():
        got_batch = True
        for ext in missing:
            c, t = ext.encode_batch(batch_u8)
            cls_buf[ext.spec.name].append(c)
            tok_buf[ext.spec.name].append(t)
    if not got_batch:
        raise ValueError(f"{slide_id}: empty patch iterator")

    for ext in missing:
        name = ext.spec.name
        results[name] = ext.save_cached(
            slide_id,
            xy,
            np.concatenate(cls_buf[name], axis=0),
            np.concatenate(tok_buf[name], axis=0),
            cache_dir,
            crop_px=crop_px,
            patch_to_he=patch_to_he,
            wsi_path=wsi_path,
        )
    return results
