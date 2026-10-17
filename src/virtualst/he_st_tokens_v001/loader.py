"""Pinned local Kaiko loading. No network, fallback package, or unsafe checkpoint."""
from __future__ import annotations

import hashlib
import importlib
import sys
import time
from pathlib import Path

import torch

WEIGHT_PATH = "data/encoders/kaiko-vitb16/0.0.1/vitb16.pth"
WEIGHT_BYTES = 343240902
EXPECTED_WEIGHT_SHA256 = "a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78"
RUNTIME_PATH = "data/runtime/b13_pkgs"
VISION_PATH = RUNTIME_PATH + "/timm/models/vision_transformer.py"
EXPECTED_TIMM_SOURCE_SHA256 = "88891e4af894a7797b2d625db1be93c85c9843110d8491fd6aba927320b06df7"
LICENSE_PATH = "data/encoders/kaiko-vitb16/0.0.1/LICENSE.original.txt"
LICENSE_SHA256 = "58d29a8cbffdf401be211864482425bcb5023eeeecf20e0218d883fdd9bd83d2"
TIMM_VERSION = "1.0.30"
CONSTRUCTOR = {"model_name": "vit_base_patch16_224", "num_classes": 0,
               "dynamic_img_size": True, "pretrained": False}


def base_reference() -> dict:
    """The sole permitted base identity; never an output copy of the base weights."""
    return {"schema": "virtualst.he_st_tokens.base_reference.v001",
            "weight_path": WEIGHT_PATH, "weight_sha256": EXPECTED_WEIGHT_SHA256,
            "weight_bytes": WEIGHT_BYTES, "runtime_path": RUNTIME_PATH,
            "timm_version": TIMM_VERSION,
            "vision_transformer_sha256": EXPECTED_TIMM_SOURCE_SHA256,
            "license_path": LICENSE_PATH, "license_sha256": LICENSE_SHA256,
            "constructor": dict(CONSTRUCTOR)}


def _event(ledger, stage: str, started: float, **fields):
    record = {"stage": stage, "elapsed_s": time.perf_counter() - started, **fields}
    if ledger is not None:
        if type(ledger) is not dict:
            raise TypeError("ledger must be a mutable dict")
        ledger.setdefault("events", []).append(record)
    return record


def _increment(ledger, key: str, amount: int = 1):
    if ledger is not None:
        if type(ledger) is not dict:
            raise TypeError("ledger must be a mutable dict")
        ledger[key] = ledger.get(key, 0) + amount


def _scoped_file(root: Path, relative: str) -> Path:
    candidate = root / relative
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or candidate.is_symlink() or not resolved.is_file():
        raise ValueError("base dependency is not a scoped regular file")
    return resolved


def _hash_stream(stream, expected: str, label: str, ledger):
    started = time.perf_counter()
    _increment(ledger, "hash_calls")
    digest = hashlib.sha256()
    size = 0
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    actual = digest.hexdigest()
    _event(ledger, "hash", started, dependency=label, bytes=size, sha256=actual,
           matched=actual == expected)
    if actual != expected:
        raise ValueError(f"pinned dependency SHA256 mismatch: {label}")
    return size


def _import_pinned_timm(root: Path):
    runtime = (root / RUNTIME_PATH).resolve(strict=True)
    if not runtime.is_relative_to(root) or not runtime.is_dir():
        raise ValueError("runtime escapes the repository")
    existing = sys.modules.get("timm")
    if existing is not None:
        origin = getattr(existing, "__file__", None)
        if origin is None or not Path(origin).resolve().is_relative_to(runtime):
            raise ValueError("an external timm is already imported; fallback/reload is prohibited")
    sys.path.insert(0, str(runtime))
    try:
        module = importlib.import_module("timm")
    finally:
        sys.path.remove(str(runtime))
    if (getattr(module, "__version__", None) != TIMM_VERSION
            or not Path(module.__file__).resolve().is_relative_to(runtime)):
        raise ValueError("timm origin/version is not the pinned local runtime")
    vision = sys.modules.get("timm.models.vision_transformer")
    if (vision is None or Path(vision.__file__).resolve()
            != (root / VISION_PATH).resolve()):
        raise ValueError("vision_transformer module is not the pinned source")
    return module


def _construct_backbone(timm):
    return timm.create_model(**CONSTRUCTOR)


def load_base(root, *, device="cuda:0", expected_weight_sha256=EXPECTED_WEIGHT_SHA256,
              ledger=None, seed=20261017) -> torch.nn.Module:
    """Verify, strictly load on CPU, release duplicate CPU state, then move once.

    Calling this function is a charged base-load attempt. It never calls forward.
    Unit checks replace the constructor/import and ``torch.load`` with small fakes.
    """
    started = time.perf_counter()
    if type(seed) is not int or seed < 0 or seed > 2**63 - 1:
        raise ValueError("seed must be a bounded nonnegative integer")
    if expected_weight_sha256 != EXPECTED_WEIGHT_SHA256:
        raise ValueError("caller weight digest differs from the frozen base identity")
    if ledger is not None and type(ledger) is not dict:
        raise TypeError("ledger must be a mutable dict")
    root = Path(root).resolve(strict=True)
    weight = _scoped_file(root, WEIGHT_PATH)
    if weight.stat().st_size != WEIGHT_BYTES:
        raise ValueError("weight byte size differs from the pinned base")
    for relative, digest in ((VISION_PATH, EXPECTED_TIMM_SOURCE_SHA256),
                             (LICENSE_PATH, LICENSE_SHA256)):
        path = _scoped_file(root, relative)
        with path.open("rb") as stream:
            _hash_stream(stream, digest, relative, ledger)
    timm = _import_pinned_timm(root)
    stage = time.perf_counter()
    _increment(ledger, "model_initializations")
    _event(ledger, "model_initialization_attempt", stage, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _construct_backbone(timm)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("local constructor did not return a torch module")
    _event(ledger, "model_initialization", stage,
           parameters=sum(parameter.numel() for parameter in model.parameters()))
    with weight.open("rb") as stream:
        if _hash_stream(stream, expected_weight_sha256, WEIGHT_PATH, ledger) != WEIGHT_BYTES:
            raise ValueError("weight size changed during verification")
        stream.seek(0)
        stage = time.perf_counter()
        _increment(ledger, "base_loads")
        _event(ledger, "base_load_attempt", stage, weights_only=True, map_location="cpu")
        state = torch.load(stream, weights_only=True, map_location="cpu")
        _event(ledger, "checkpoint_read", stage)
    if (type(state) is not dict or not state
            or any(type(key) is not str or type(value) is not torch.Tensor
                   for key, value in state.items())):
        raise ValueError("checkpoint must be a plain string-to-Tensor state dictionary")
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("checkpoint keys differ from the local model")
    stage = time.perf_counter()
    for name, tensor in state.items():
        reference = expected[name]
        if (tensor.device.type != "cpu" or tensor.layout != torch.strided
                or tensor.shape != reference.shape or tensor.dtype != reference.dtype
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError(f"invalid checkpoint tensor shape/dtype/device/finite state: {name}")
    model.load_state_dict(state, strict=True)
    loaded_numel = sum(tensor.numel() for tensor in state.values())
    _increment(ledger, "loaded_parameters", loaded_numel)
    _event(ledger, "strict_state_validation_and_apply", stage, tensor_numel=loaded_numel,
           tensor_count=len(state))
    del state, expected, tensor, reference
    model.requires_grad_(False)
    model.eval()
    stage = time.perf_counter()
    model = model.to(device)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))
    _event(ledger, "device_transfer", stage, device=str(device))
    record = _event(ledger, "load_base_total", started, device=str(device),
                    loaded_tensor_numel=loaded_numel, seed=seed)
    model._token_base_reference = base_reference()
    model._token_load_record = record
    return model
