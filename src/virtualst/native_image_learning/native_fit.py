"""Full finite ordinary native-mean learner, separate H query and training state.

Authored for later controlled execution. No data/fit/checkpoint I/O at import.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from typing import Any, Sequence

import torch
from torch import Tensor

from .evidence import SceneEvidence, EvidenceScaler, _ids, _object_guard, _tensor_guard
from .encoder import DirectNativeModel, native_mean_risk, _indices
from .observation import ObservationContract, normalize_observation_contract


@dataclass(frozen=True)
class NativeInitialization:
    supervision_ancestry: str
    source_identity: str
    fit_group_ids: tuple[str, ...] = ()
    seed: int | None = None
    state_sha256: str = ""

    def validate(self, fitting_groups: tuple[str, ...]):
        if self.supervision_ancestry not in ("fresh", "image_only", "fitting_rna") or not self.source_identity:
            raise ValueError("explicit model initialization ancestry required")
        _ids(self.fit_group_ids, len(self.fit_group_ids), "initialization groups")
        if self.supervision_ancestry == "fitting_rna":
            if not self.fit_group_ids or not set(self.fit_group_ids).issubset(fitting_groups):
                raise ValueError("RNA-trained initialization exceeds this fitting scope")
        elif self.fit_group_ids:
            raise ValueError("fresh/image-only initialization cannot declare RNA training groups")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63):
            raise ValueError("invalid initialization seed")
        if len(self.state_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.state_sha256):
            raise ValueError("initialization ancestry must bind actual complete parameter bytes")


def _model_fingerprint(model: DirectNativeModel) -> str:
    model.refresh_config()
    digest = hashlib.sha256(json.dumps(model.config, sort_keys=True).encode())
    for name, value in model.state_dict().items():
        x = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(x.dtype).encode())
        digest.update(str(tuple(x.shape)).encode())
        digest.update(x.numpy().tobytes())
    return digest.hexdigest()


def bind_native_initialization(model: DirectNativeModel, *, supervision_ancestry: str,
                               source_identity: str, fit_group_ids: tuple[str, ...] = (), seed=None) -> NativeInitialization:
    """Explicit parameter-byte binding, not a claim that provenance is self-proving."""
    return NativeInitialization(supervision_ancestry, source_identity, fit_group_ids, seed, _model_fingerprint(model))


@dataclass(frozen=True)
class NativeSchedule:
    steps: int = 100
    learning_rate: float = 1e-3
    parameter_l2: float = 1e-6
    normalization: str = "fit"
    adaptation: str = "all"
    max_seconds: float | None = None
    gradient_clip: float | None = None
    native_initialization: str = "empirical_mean"
    tail_lr_factor: float = .1
    objective: str = "native_mse"
    program_contrast: float = .1
    max_retained_encoder_scenes: int = 0

    def __post_init__(self):
        if type(self.max_retained_encoder_scenes) is not int or not 0 <= self.max_retained_encoder_scenes <= 4:
            raise ValueError("retained encoder scene budget must be integer0..4")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("positive finite optimizer step budget required")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0) or not (math.isfinite(self.parameter_l2) and self.parameter_l2 >= 0):
            raise ValueError("finite learning rate/nonnegative penalty required")
        if self.normalization not in ("fit", "identity") or self.adaptation not in ("all", "head_only"):
            raise ValueError("unknown preprocessing/adaptation schedule")
        if self.native_initialization not in ("empirical_mean", "preserve"):
            raise ValueError("unknown fitting-only native head initialization")
        if not math.isfinite(self.tail_lr_factor) or self.tail_lr_factor <= 0:
            raise ValueError("explicit positive pretrained-tail learning-rate factor required")
        if self.objective not in ("native_mse", "poisson_mean") or not (math.isfinite(self.program_contrast) and 0 < self.program_contrast < 1):
            raise ValueError("explicit objective and bounded nonzero program contrast required")
        for name in ("max_seconds", "gradient_clip"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive or None")


@dataclass(frozen=True)
class NativeTrainingScene:
    evidence: SceneEvidence
    counts: Tensor
    observed: Tensor
    group_id: str
    gene_ids: tuple[str, ...]
    native_ids: tuple[str, ...]
    observation_contract: ObservationContract | dict

    def __post_init__(self):
        object.__setattr__(self, "observation_contract", ObservationContract.from_dict(self.observation_contract))
        if not isinstance(self.counts, Tensor) or not isinstance(self.observed, Tensor) or self.counts.requires_grad:
            raise ValueError("fixed native supervision tensors required")
        object.__setattr__(self, "counts", self.counts.detach().clone())
        object.__setattr__(self, "observed", self.observed.detach().clone())
        self.validate()

    def validate(self):
        self.evidence.validate()
        ObservationContract.from_dict(self.observation_contract)
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("explicit source/patient weighting group required")
        _ids(self.gene_ids, len(self.gene_ids), "genes")
        if not self.gene_ids or self.native_ids != self.evidence.geometry.native_ids:
            raise ValueError("supervision native IDs must exactly match canonical evidence order")
        shape = (len(self.native_ids), len(self.gene_ids))
        if self.counts.shape != shape or self.observed.shape != shape or self.observed.dtype != torch.bool:
            raise ValueError("native count/mask shape mismatch")
        if self.counts.device != self.evidence.values.device or self.observed.device != self.counts.device or self.counts.requires_grad:
            raise ValueError("fixed supervision/evidence device mismatch")
        y = self.counts[self.observed]
        if not bool(self.observed.any()) or not bool(torch.isfinite(y).all()) or not bool((y >= 0).all()) or not bool((y == y.round()).all()):
            raise ValueError("observed native counts must be nonnegative integers, including observed zeros")
        if not bool((self.counts[~self.observed] == 0).all()):
            raise ValueError("missing entries require false mask and zero storage")


def align_native_supervision(*, counts: Tensor, observed: Tensor, source_native_ids: tuple[str, ...],
                             source_gene_ids: tuple[str, ...], native_ids: tuple[str, ...],
                             gene_ids: tuple[str, ...], allow_missing: bool = False) -> tuple[Tensor, Tensor]:
    """Explicit fitting/truth-side ID join; never called by an H query loader."""
    if not isinstance(counts, Tensor) or counts.ndim != 2 or not isinstance(observed, Tensor):
        raise ValueError("fixed 2D count/mask tensors required")
    _ids(source_native_ids, counts.shape[0], "source native IDs")
    _ids(source_gene_ids, counts.shape[1], "source genes")
    _ids(native_ids, len(native_ids), "requested native IDs")
    _ids(gene_ids, len(gene_ids), "requested genes")
    if counts.ndim != 2 or counts.requires_grad or observed.shape != counts.shape or observed.dtype != torch.bool or observed.device != counts.device:
        raise ValueError("fixed 2D count/mask input required")
    ri, gi = {x: i for i, x in enumerate(source_native_ids)}, {x: i for i, x in enumerate(source_gene_ids)}
    if not allow_missing and (any(x not in ri for x in native_ids) or any(x not in gi for x in gene_ids)):
        raise ValueError("requested native/gene identity absent; missingness must be explicit")
    output = counts.new_zeros((len(native_ids), len(gene_ids)))
    mask = torch.zeros(output.shape, dtype=torch.bool, device=counts.device)
    rows = [(i, ri[x]) for i, x in enumerate(native_ids) if x in ri]
    cols = [(i, gi[x]) for i, x in enumerate(gene_ids) if x in gi]
    if rows and cols:
        out_r = torch.tensor([x[0] for x in rows], device=counts.device)
        in_r = torch.tensor([x[1] for x in rows], device=counts.device)
        out_g = torch.tensor([x[0] for x in cols], device=counts.device)
        in_g = torch.tensor([x[1] for x in cols], device=counts.device)
        selected_mask = observed[in_r[:, None], in_g[None, :]]
        selected = counts[in_r[:, None], in_g[None, :]]
        output[out_r[:, None], out_g[None, :]] = torch.where(selected_mask, selected, torch.zeros_like(selected))
        mask[out_r[:, None], out_g[None, :]] = selected_mask
    return output, mask


def _finite(value) -> bool:
    if isinstance(value, Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(x) for x in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _cpu(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _identity(value: dict) -> dict:
    if not isinstance(value, dict) or not value or "source_identity" not in value or "observation_contract" not in value:
        raise ValueError("explicit JSON-compatible source identity required")
    value = dict(value)
    value["observation_contract"] = normalize_observation_contract(value["observation_contract"])
    return json.loads(json.dumps(value, allow_nan=False))


def _native_dispatch_guard():
    return (torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cuda"), torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cuda"), torch.get_autocast_dtype("cpu"),
        torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())


def _native_graph_guard(model, scaler, scene):
    """Metadata/version identity only; no parameter SHA or prefix traversal.

    RNG is irrelevant under this source-pinned deterministic module contract:
    zero-dropout attention/MLPs, no augmentation, no mutable running statistics.
    Unknown custom stochastic behavior/hostile .data writes are unsupported.
    """
    scene.validate()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p != 0:
            raise ValueError("accepted graph reuse forbids stochastic dropout")
        if isinstance(module, torch.nn.MultiheadAttention) and module.dropout != 0:
            raise ValueError("accepted graph reuse requires zero attention dropout")
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.training:
            raise ValueError("accepted graph reuse forbids changing running statistics")
    scalar_attributes = tuple((name, tuple(sorted((key, value) for key, value in vars(module).items()
        if value is None or type(value) in (str, int, float, bool)))) for name, module in model.named_modules())
    # Bound-method objects are recreated on attribute access; inspect the stable
    # instance override slot and registered callback entries instead.
    operations = tuple((name, id(type(module).forward), id(vars(module).get("forward")),
        tuple((kind, tuple((key, id(callback)) for key, callback in getattr(module, kind, {}).items()))
              for kind in ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")),
        tuple((kind, tuple(getattr(module, kind, {}).items())) for kind in
              ("_forward_pre_hooks_with_kwargs", "_forward_hooks_with_kwargs", "_forward_hooks_always_called")))
        for name, module in model.named_modules())
    return (id(model), tuple((name, id(module), type(module), module.training) for name, module in model.named_modules()), scalar_attributes, operations,
        tuple((name, _tensor_guard(p)) for name, p in model.named_parameters()),
        tuple((name, _tensor_guard(b)) for name, b in model.named_buffers()),
        json.dumps(dict(model=model.config, encoder=model.encoder.config, head=model.head.config,
                        scaler=scaler.to_dict()), sort_keys=True, allow_nan=False),
        id(scaler), _object_guard(scene), _native_dispatch_guard())


class NativeAcceptedContexts:
    """Volatile first-K accepted encoder roots; consume once, never serialize.

    All model parameters, including the recomputed head, are guarded. Counter and
    .grad writes are permitted; parameter/buffer/config/input/dispatch writes are
    not. The caller drops every old generation before optimizer mutation.
    """
    def __init__(self):
        self.roots = {}
        self.states = {}

    def add(self, model, scaler, scene, context):
        key = scene.identity.scene_id
        if key in self.states:
            raise ValueError("duplicate accepted scene root")
        guard = _native_graph_guard(model, scaler, scene)
        self.roots[key] = (context, guard, _object_guard(context))
        self.states[key] = "LIVE"

    def consume(self, model, scaler, scene):
        key = scene.identity.scene_id
        if self.states.get(key) != "LIVE":
            raise ValueError("accepted encoder root stale, absent or already consumed")
        context, guard, context_guard = self.roots.pop(key)
        self.states[key] = "CONSUMED"  # A failed guard cannot retry the tape.
        if guard != _native_graph_guard(model, scaler, scene) or context_guard != _object_guard(context):
            raise ValueError("accepted encoder root model/input/dispatch changed")
        model.encoder.assert_current(context)
        return context

    def clear(self):
        for key in self.roots:
            self.states[key] = "INVALID"
        self.roots.clear()


def _source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("__init__.py", "evidence.py", "encoder.py", "native_fit.py", "cache_io.py", "observation.py", "pretrained_tail.py")}


def geometry_contract(evidence: SceneEvidence) -> dict:
    g = evidence.geometry
    return dict(source_kind=g.source_kind, reference_area_px2=g.reference_area_px2,
                capture_kind=g.capture_kind if g.source_kind == "microdomain" else "native_index_only",
                coordinate_transform_id=evidence.identity.coordinate_transform_id,
                coordinate_scale_policy="per_scene_declared_positive")


def _atomic_new_save(path, payload):
    """Publish complete bytes without replacing an existing destination.

    Requires same-directory hard-link support. Failure never falls back to an
    overwrite. Only the uniquely created temporary file is cleaned up.
    """
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def initialize_native_model(*, encoder: dict, head: dict, seed: int,
                            dtype: torch.dtype = torch.float32, device="cpu"):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63 or dtype not in (torch.float32, torch.float64):
        raise ValueError("explicit valid seed and float32/64 required")
    # Seed CPU construction without resetting any unrelated CUDA generator.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(generator.get_state())
        model = DirectNativeModel(encoder=encoder, head=head).to(device=device, dtype=dtype)
    initialization = bind_native_initialization(model, supervision_ancestry="fresh", source_identity="fresh-native-model-seed:" + str(seed), seed=seed)
    return model, initialization


def _initialize_native_head(model: DirectNativeModel, scenes, groups, contrast: float) -> dict:
    """Fitting-risk constant mean, with an explicit positive-floor approximation.

    Only the final head is calibrated. The encoder and hidden head initialization
    are preserved; every admitted parameter remains trainable afterwards.
    """
    n_genes = model.head.n_genes
    numerator = torch.zeros(n_genes, dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for scene in scenes:
        weight = 1 / (len(groups) * groups[scene.group_id])
        y = scene.counts.detach().to(device="cpu", dtype=torch.float64)
        mask = scene.observed.detach().to(device="cpu")
        numerator += weight * torch.where(mask, y, torch.zeros_like(y)).sum(0)
        denominator += weight * mask.sum(0)
    if not bool((denominator > 0).all()):
        raise ValueError("every predicted gene needs fitting count calibration; unseen genes are not silently initialized")
    mean = numerator / denominator
    if not _finite(mean):
        raise FloatingPointError("nonfinite fitting-only native means")
    floor = model.head.positive_floor
    target = mean.clamp_min(2 * floor * (model.head.n_programs if model.head.kind == "fixed_program" else 1))
    final = model.head.network[-1]

    def inverse_softplus(x):
        return x + torch.log(-torch.expm1(-x))

    if model.head.kind == "generic":
        bias = inverse_softplus(target - floor)
    elif model.head.kind == "total_profile":
        total = target.sum()
        logits = target.log()
        logits = logits - logits.mean()
        bias = torch.cat((inverse_softplus(total - floor)[None], logits))
    else:
        k = model.head.n_programs
        profile = target / target.sum()
        seed = model.head.profile_logits.detach().cpu().to(torch.float64)
        centered = seed - seed.mean(0, keepdim=True)
        centered = centered - (centered * profile[None]).sum(1, keepdim=True)
        bound = centered.abs().max()
        if not bool(bound > 0) and n_genes > 1:
            raise ValueError("initial program seed lacks distinct balanced contrasts")
        delta = contrast * profile[None] * centered / bound if bool(bound > 0) else centered
        profiles = profile[None] + delta
        if not bool((profiles > 0).all()):
            raise FloatingPointError("nonpositive calibrated program profile")
        with torch.no_grad():
            logits = profiles.log()
            logits = logits - logits.mean(1, keepdim=True)
            model.head.profile_logits.copy_(logits.to(model.head.profile_logits))
        bias = inverse_softplus(target.sum() / k - floor).expand(k)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.copy_(bias.to(device=final.bias.device, dtype=final.bias.dtype))
    if not _finite(final.state_dict()):
        raise FloatingPointError("native head initialization exceeds declared arithmetic range")
    return dict(kind="fitting_group_mask_weighted_native_constant", head_kind=model.head.kind,
                mean_floor=2 * floor * (model.head.n_programs if model.head.kind == "fixed_program" else 1),
                mean_min=float(mean.min()), mean_max=float(mean.max()), program_contrast=contrast if model.head.kind == "fixed_program" else None,
                target_sha256=hashlib.sha256(target.numpy().tobytes()).hexdigest(),
                observed_entries=sum(groups.values()),
                interpretation="data-dependent initialization only; first-step feature gradient can be zero because final weights start zero")


@dataclass(frozen=True)
class NativePrediction:
    mean: Tensor
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    source_kind: str
    work: dict
    observation_contract: ObservationContract
    scene_id: str
    interpretation: str = "H-only native expected counts; no calibrated distribution asserted"
    query_kind: str = "native"
    full_domain_id: str = ""
    canonical_C0_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "observation_contract", ObservationContract.from_dict(self.observation_contract))
        if self.mean.ndim != 2 or not self.mean.is_floating_point() or not bool(torch.isfinite(self.mean).all()) or not bool((self.mean >= 0).all()):
            raise ValueError("finite nonnegative native mean matrix required")
        _ids(self.native_ids, self.mean.shape[0], "predicted native IDs")
        _ids(self.gene_ids, self.mean.shape[1], "predicted genes")
        if not self.scene_id or not self.full_domain_id or not self.canonical_C0_id or self.query_kind not in ("native", "same_event_union", "weighted_summary"):
            raise ValueError("prediction scene/query identity required")

    def unions(self, weights: Tensor, *, union_ids: tuple[str, ...]) -> "NativePrediction":
        if weights.requires_grad or weights.ndim != 2 or weights.shape[1] != self.mean.shape[0] or weights.dtype != self.mean.dtype or weights.device != self.mean.device or not bool(torch.isfinite(weights).all()) or not bool((weights >= 0).all()):
            raise ValueError("fixed nonnegative same-event union weights with native columns required")
        _ids(union_ids, weights.shape[0], "union IDs")
        if not union_ids:
            raise ValueError("nonempty requested unions required")
        return NativePrediction(weights @ self.mean, union_ids, self.gene_ids, self.source_kind,
                                dict(self.work), self.observation_contract, self.scene_id,
                                "linear summaries of same native means; fractional weights are not integer counts",
                                "same_event_union" if bool(((weights == 0) | (weights == 1)).all()) else "weighted_summary",
                                self.full_domain_id, self.canonical_C0_id)


class NativePredictor:
    schema = "virtualst.native_image_learning.direct_prediction.v1"

    def __init__(self, model: DirectNativeModel, *, scaler: EvidenceScaler, gene_ids: tuple[str, ...],
                 identity: dict, geometry_identity: dict, schedule: NativeSchedule,
                 initialization: NativeInitialization, receipt: dict):
        _ids(gene_ids, model.head.n_genes, "prediction genes")
        initialization.validate(scaler.fit_group_ids)
        self._model = copy.deepcopy(model).eval()
        self._model.requires_grad_(False)
        self.scaler, self.gene_ids = scaler, gene_ids
        self.identity, self.geometry_identity = _identity(identity), copy.deepcopy(geometry_identity)
        self.observation_contract = ObservationContract.from_dict(self.identity["observation_contract"])
        self.schedule, self.initialization, self.receipt = schedule, initialization, copy.deepcopy(receipt)
        self.source_pins = copy.deepcopy(receipt["source_pins"]) if "source_pins" in receipt else _source_pins()
        self.receipt.setdefault("source_pins", self.source_pins)
        self.receipt.setdefault("runtime_torch", str(torch.__version__))

    @torch.no_grad()
    def predict(self, evidence: SceneEvidence, *, native_ids: tuple[str, ...] | None = None,
                requested_contract: ObservationContract | dict | None = None) -> NativePrediction:
        evidence.validate()
        if geometry_contract(evidence) != self.geometry_identity:
            raise ValueError("query source/area/capture convention differs from fitted model")
        self.observation_contract.validate_request(requested_contract)
        # Scaler admission checks the full invariant evidence recipe and ancestry.
        before = self._model.work_snapshot()
        mean = self._model(evidence, self.scaler, native_ids=native_ids, encoder_state_id="persisted-native-model")
        rows = _indices(evidence.geometry.native_ids, native_ids, mean.device)
        ids = tuple(evidence.geometry.native_ids[int(j)] for j in rows.cpu())
        return NativePrediction(mean, ids, self.gene_ids, evidence.geometry.source_kind,
                                dict(before=before, after=self._model.work_snapshot()),
                                observation_contract=self.observation_contract, scene_id=evidence.identity.scene_id,
                                full_domain_id=evidence.geometry.full_domain_id, canonical_C0_id=evidence.geometry.canonical_C0_id)

    def save(self, path):
        dtype = next(self._model.parameters()).dtype
        self._model.refresh_config()
        _atomic_new_save(path, dict(schema=self.schema, model_config=copy.deepcopy(self._model.config),
            model_state=_cpu(self._model.state_dict()), dtype=str(dtype).removeprefix("torch."),
            model_state_sha256=_model_fingerprint(self._model),
            scaler=self.scaler.to_dict(), gene_ids=self.gene_ids, identity=self.identity,
            geometry_identity=self.geometry_identity, schedule=asdict(self.schedule),
            initialization=asdict(self.initialization), receipt=self.receipt))

    @classmethod
    def load(cls, path, *, device="cpu") -> "NativePredictor":
        value = torch.load(path, map_location="cpu", weights_only=True)
        keys = {"schema", "model_config", "model_state", "model_state_sha256", "dtype", "scaler", "gene_ids", "identity",
                "geometry_identity", "schedule", "initialization", "receipt"}
        if not isinstance(value, dict) or set(value) != keys or value["schema"] != cls.schema or value["dtype"] not in ("float32", "float64"):
            raise ValueError("not a native deployment checkpoint; training state is not query state")
        if value["receipt"].get("source_pins") != _source_pins() or value["receipt"].get("runtime_torch") != str(torch.__version__):
            raise ValueError("saved native model requires its exact source/runtime version")
        with torch.random.fork_rng(devices=[]):
            model = DirectNativeModel(**value["model_config"]).to(device=device, dtype=getattr(torch, value["dtype"]))
        model.load_state_dict(value["model_state"], strict=True)
        if not _finite(model.state_dict()):
            raise ValueError("saved model contains nonfinite values")
        if _model_fingerprint(model) != value["model_state_sha256"]:
            raise ValueError("saved complete model identity mismatch")
        init = dict(value["initialization"])
        init["fit_group_ids"] = tuple(init["fit_group_ids"])
        return cls(model, scaler=EvidenceScaler.from_dict(value["scaler"]), gene_ids=tuple(value["gene_ids"]),
                   identity=value["identity"], geometry_identity=value["geometry_identity"],
                   schedule=NativeSchedule(**value["schedule"]), initialization=NativeInitialization(**init),
                   receipt=value["receipt"])


@dataclass
class NativeFitResult:
    predictor: NativePredictor
    receipt: dict
    training_state: dict = field(repr=False)

    def save_training(self, path):
        _atomic_new_save(path, self.training_state)


def score_native_prediction(prediction: NativePrediction, *, counts: Tensor, observed: Tensor,
                            native_ids: tuple[str, ...], gene_ids: tuple[str, ...], scene_id: str,
                            group_id: str, observation_contract: ObservationContract | dict,
                            full_domain_id: str, canonical_C0_id: str) -> dict:
    """Score sealed means against separately supplied truth; no H or encoder read."""
    contract = ObservationContract.from_dict(observation_contract)
    if prediction.query_kind != "native":
        raise ValueError("native primary scorer does not silently substitute union/weighted-summary endpoints")
    if contract != prediction.observation_contract or scene_id != prediction.scene_id or native_ids != prediction.native_ids or gene_ids != prediction.gene_ids or full_domain_id != prediction.full_domain_id or canonical_C0_id != prediction.canonical_C0_id:
        raise ValueError("prediction/truth observation units or ordered scene/native/gene identities differ")
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("explicit scoring group identity required")
    risk = native_mean_risk(prediction.mean.detach(), counts.to(device=prediction.mean.device, dtype=torch.float64),
                            observed.to(device=prediction.mean.device))
    count = int(observed.sum())
    return dict(scene_id=scene_id, group_id=group_id, native_ids=native_ids, gene_ids=gene_ids,
                full_domain_id=full_domain_id, canonical_C0_id=canonical_C0_id,
                observation_contract=contract.to_dict(), sum_squared_error=float(2 * risk),
                observed_entries=count, mse=float(2 * risk / count),
                interpretation="one declared-scene native error; group aggregation and confirmation status are external")


def fit_native(model: DirectNativeModel, scenes: Sequence[NativeTrainingScene], *,
               schedule: NativeSchedule, initialization: NativeInitialization,
               identity: dict) -> NativeFitResult:
    """Finite deterministic whole-fitting-set native-risk updates, with rollback.

    This is a complete optimizer schedule, not an optimum/descent certificate.
    No held outcomes, target-total offset, private scene posterior or early-stop
    label is consulted. Input mistakes fail before any update.
    """
    if not scenes:
        raise ValueError("nonempty fitting scenes required")
    identity = _identity(identity)
    started = time.monotonic()
    source_pins = _source_pins()
    private = copy.deepcopy(model)
    private.requires_grad_(True)
    if schedule.adaptation == "head_only":
        private.encoder.requires_grad_(False)
    private.train()
    private.reset_work()
    material = private.encoder.require_material_ready()
    params = [p for p in private.parameters() if p.requires_grad]
    named_params = [(n, p) for n, p in private.named_parameters() if p.requires_grad]
    if not params or not _finite(private.state_dict()):
        raise ValueError("finite initialized trainable model required")
    gene_ids = scenes[0].gene_ids
    contract = geometry_contract(scenes[0].evidence)
    groups, ids = {}, []
    for scene in scenes:
        scene.validate()
        if scene.observation_contract.to_dict() != identity["observation_contract"]:
            raise ValueError("all fitting scenes must carry the same explicitly declared observation target")
        if scene.gene_ids != gene_ids or len(gene_ids) != private.head.n_genes or geometry_contract(scene.evidence) != contract:
            raise ValueError("fitting gene/source/area/capture contract mismatch")
        if not private.encoder.input_staging and (scene.evidence.values.dtype != params[0].dtype or scene.evidence.values.device != params[0].device):
            raise ValueError("fitting dtype/device differs from model")
        ids.append(scene.evidence.identity.scene_id)
        groups[scene.group_id] = groups.get(scene.group_id, 0) + int(scene.observed.sum())
    _ids(tuple(ids), len(ids), "fitting scenes")
    group_ids = tuple(groups)
    initialization.validate(group_ids)
    if initialization.supervision_ancestry in ("fresh", "image_only"):
        private.encoder.require_original_initial_tail()
    if _model_fingerprint(private) != initialization.state_sha256:
        raise ValueError("supplied model changed after its initialization ancestry was bound")
    scaler_factory = EvidenceScaler.fit if schedule.normalization == "fit" else EvidenceScaler.identity
    scaler = scaler_factory([s.evidence for s in scenes], fit_scene_ids=tuple(ids),
                            scaler_id="native-fitting:" + str(identity["source_identity"]), fit_group_ids=group_ids)
    native_init = (_initialize_native_head(private, scenes, groups, schedule.program_contrast) if schedule.native_initialization == "empirical_mean"
                   else dict(kind="preserved_bound_initial_state", interpretation="no native-count calibration applied"))
    optimizer_groups = private.encoder.optimizer_groups(base_lr=schedule.learning_rate, tail_lr_factor=schedule.tail_lr_factor)
    optimizer_groups.append(dict(params=[p for p in private.head.parameters() if p.requires_grad], lr=schedule.learning_rate, role="native_head"))
    grouped_params = [p for group in optimizer_groups for p in group["params"]]
    if len({id(p) for p in grouped_params}) != len(grouped_params) or {id(p) for p in grouped_params} != {id(p) for p in params}:
        raise ValueError("optimizer role groups must cover each admitted parameter exactly once")
    optimizer = torch.optim.Adam(optimizer_groups)
    work = dict(steps_attempted=0, steps_returned=0, steps_committed=0,
                backwards_attempted=0, backwards_returned=0, snapshot_attempts=0,
                snapshot_returns=0, scene_visits=0, observed_entry_visits=0,
                postupdate_evaluations_attempted=0, postupdate_evaluations_returned=0,
                supervision_staged_bytes=0, accepted_encoder_roots_created=0,
                accepted_encoder_roots_committed=0,
                accepted_encoder_roots_consumed=0, accepted_encoder_replay_forwards_saved=0,
                live_encoder_roots_peak=0, live_encoder_roots_terminal=0,
                initialization_hash_bytes=sum(x.numel() * x.element_size() for x in private.state_dict().values()),
                fitting_preflight_visits=len(scenes), scaler_scene_visits=len(scenes))
    history = []
    phase, step, status, failure = "initial_snapshot", -1, "completed_finite_schedule", None

    def expired():
        return schedule.max_seconds is not None and time.monotonic() - started >= schedule.max_seconds

    def snapshot(metrics=None):
        work["snapshot_attempts"] += 1
        state = dict(model=copy.deepcopy(private.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()), metrics=metrics)
        work["snapshot_returns"] += 1
        return state

    accepted = snapshot()

    def data_risk(mean, scene):
        # Only the small supervised target is moved here. It is never an encoder
        # input. Accumulate native squared error in float64 even with FP32 H.
        if scene.counts.device != mean.device or scene.counts.dtype != torch.float64:
            work["supervision_staged_bytes"] += scene.counts.numel() * 8
        if scene.observed.device != mean.device:
            work["supervision_staged_bytes"] += scene.observed.numel()
        counts = scene.counts.to(device=mean.device, dtype=torch.float64)
        observed = scene.observed.to(device=mean.device)
        raw_risk = native_mean_risk(mean, counts, observed)
        if schedule.objective == "native_mse":
            return raw_risk, raw_risk
        rate = mean[observed].to(torch.float64)
        score = (rate - counts[observed] * rate.log()).sum()
        return score, raw_risk

    accepted_contexts = NativeAcceptedContexts()
    proposed_contexts = None
    context = post_context = post_mean = None
    mean = term = score_term = raw_term = None
    try:
        for step in range(schedule.steps):
            phase = "prestep"
            if expired():
                raise TimeoutError("native fitting deadline reached before step")
            work["steps_attempted"] += 1
            optimizer.zero_grad(set_to_none=True)
            risk_value, score_value = 0., 0.
            for scene in scenes:
                phase = "full_scene_forward"
                if expired():
                    raise TimeoutError("native fitting deadline reached before scene")
                work["scene_visits"] += 1
                if accepted_contexts.states.get(scene.evidence.identity.scene_id) == "LIVE":
                    context = accepted_contexts.consume(private, scaler, scene.evidence)
                    mean = private.mean_from_context(context)
                    work["accepted_encoder_roots_consumed"] += 1
                    work["accepted_encoder_replay_forwards_saved"] += 1
                else:
                    mean = private(scene.evidence, scaler, encoder_state_id=f"step:{step}")
                score_term, raw_term = data_risk(mean, scene)
                weight = 1 / (len(groups) * groups[scene.group_id])
                term = weight * score_term
                work["observed_entry_visits"] += int(scene.observed.sum())
                if not _finite(term):
                    raise FloatingPointError("nonfinite native scene objective")
                score_value += float(term.detach())
                risk_value += float((weight * raw_term).detach())
                phase = "scene_backward"
                work["backwards_attempted"] += 1
                term.backward()
                work["backwards_returned"] += 1
                del mean, term, score_term, raw_term
                context = None
            accepted_contexts.clear()
            phase = "complete_gradient"
            penalty = .5 * schedule.parameter_l2 * sum(p.detach().square().sum() for p in params)
            loss_value = score_value + float(penalty)
            if not math.isfinite(loss_value):
                raise FloatingPointError("nonfinite native objective")
            missing = [n for n, p in named_params if p.grad is None]
            if missing:
                raise FloatingPointError("unused trainable parameters: " + ", ".join(missing))
            # Apply the exact L2 covector explicitly, so a penalty cannot conceal
            # a parameter disconnected from the native data objective.
            if schedule.parameter_l2:
                for p in params:
                    p.grad.add_(schedule.parameter_l2 * p.detach())
            if not all(_finite(p.grad) for p in params):
                raise FloatingPointError("nonfinite native gradient")
            grad_norm = math.sqrt(sum(float(p.grad.detach().square().sum()) for p in params))
            if not math.isfinite(grad_norm):
                raise FloatingPointError("nonfinite native gradient norm")
            if schedule.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(params, schedule.gradient_clip)
            phase = "optimizer"
            optimizer.step()
            work["steps_returned"] += 1
            if not _finite(private.state_dict()) or not _finite(optimizer.state_dict()):
                raise FloatingPointError("nonfinite optimizer return")
            if expired():
                raise TimeoutError("deadline exceeded in optimizer return")
            phase = "postupdate_native_objective"
            work["postupdate_evaluations_attempted"] += 1
            proposed_contexts = NativeAcceptedContexts()
            # K0 and retained paths deliberately share grad-enabled deterministic
            # dispatch. Acceptance metrics use detached head outputs; only the
            # selected encoder roots survive for the next complete update.
            with torch.enable_grad():
                post_terms, post_scores = [], []
                for scene_number, scene in enumerate(scenes):
                    if expired():
                        raise TimeoutError("deadline exceeded during postupdate verification")
                    work["scene_visits"] += 1
                    post_context = private.encoder(scene.evidence, scaler, encoder_state_id=f"poststep:{step}")
                    post_mean = private.mean_from_context(post_context)
                    post_score, post_raw = data_risk(post_mean.detach(), scene)
                    post_terms.append(post_raw / (len(groups) * groups[scene.group_id]))
                    post_scores.append(post_score / (len(groups) * groups[scene.group_id]))
                    work["observed_entry_visits"] += int(scene.observed.sum())
                    if step + 1 < schedule.steps and scene_number < schedule.max_retained_encoder_scenes:
                        proposed_contexts.add(private, scaler, scene.evidence, post_context)
                        work["accepted_encoder_roots_created"] += 1
                        work["live_encoder_roots_peak"] = max(work["live_encoder_roots_peak"], len(proposed_contexts.roots))
                    post_context = post_mean = None
                    del post_score, post_raw
                post_risk = torch.stack(post_terms).sum()
                post_objective = torch.stack(post_scores).sum() + .5 * schedule.parameter_l2 * sum(p.detach().square().sum() for p in params)
                if not _finite(post_objective):
                    raise FloatingPointError("nonfinite postupdate native objective")
                metrics = dict(native_risk=float(post_risk), objective=float(post_objective))
            work["postupdate_evaluations_returned"] += 1
            if expired():
                raise TimeoutError("deadline exceeded after postupdate verification")
            event = dict(step=step, preupdate_native_risk=risk_value, preupdate_objective=loss_value,
                         postupdate_native_risk=metrics["native_risk"], postupdate_objective=metrics["objective"],
                         gradient_norm=grad_norm, meaning="finite complete native-risk update; no descent or efficacy claim")
            phase = "commit_snapshot"
            proposed = snapshot(metrics)
            if expired():
                raise TimeoutError("deadline exceeded while preparing state commit")
            history.append(event)
            accepted = proposed
            work["accepted_encoder_roots_committed"] += len(proposed_contexts.roots)
            accepted_contexts = proposed_contexts
            proposed_contexts = None
            work["steps_committed"] += 1
    except (FloatingPointError, RuntimeError, ValueError, TimeoutError, MemoryError) as exc:
        accepted_contexts.clear()
        if proposed_contexts is not None:
            proposed_contexts.clear()
        context = post_context = post_mean = None
        mean = term = score_term = raw_term = None
        private.load_state_dict(accepted["model"])
        optimizer.load_state_dict(accepted["optimizer"])
        status = "deadline_last_finite_state" if isinstance(exc, TimeoutError) else "numerical_failure_last_finite_state"
        failure = dict(type=type(exc).__name__, message=str(exc), phase=phase, step=step)
    finally:
        accepted_contexts.clear()
        if proposed_contexts is not None:
            proposed_contexts.clear()
        context = post_context = post_mean = None
        mean = term = score_term = raw_term = None
        work["live_encoder_roots_terminal"] = len(accepted_contexts.roots)
        optimizer.zero_grad(set_to_none=True)
    receipt = dict(status=status, failure=failure, history=history, work=work,
                   model_work=private.work_snapshot(), elapsed_seconds=time.monotonic() - started,
                   fit_scene_ids=ids, fit_group_ids=list(group_ids), group_observed_entries=groups,
                   native_initialization=native_init,
                   image_material=material,
                   optimizer_roles=[dict(role=g["role"], lr=g["lr"], parameters=sum(p.numel() for p in g["params"])) for g in optimizer_groups],
                   objective=schedule.objective + "; equal-group observed-entry scale plus declared penalty; Poisson mode omits label-only factorial constant",
                   randomness="deterministic fixed full-scene evidence; initialization seed/provenance recorded separately",
                   terminal_objective=accepted["metrics"],
                   terminal_objective_status="postupdate full fitting objective" if accepted["metrics"] is not None else "initial parameters only; no accepted update",
                   source_pins=source_pins, runtime_torch=str(torch.__version__),
                   scientific_status="UNVALIDATED")
    predictor = NativePredictor(private, scaler=scaler, gene_ids=gene_ids, identity=identity,
                                geometry_identity=contract, schedule=schedule, initialization=initialization, receipt=receipt)
    training = dict(schema="virtualst.native_image_learning.direct_training_terminal.v1",
                    model_config=copy.deepcopy(private.config), model_state=_cpu(accepted["model"]),
                    optimizer_state=_cpu(accepted["optimizer"]), schedule=asdict(schedule),
                    initialization=asdict(initialization), scaler=scaler.to_dict(),
                    gene_ids=gene_ids, identity=identity, receipt=receipt,
                    resume_contract="terminal record only; no automatic resume API")
    return NativeFitResult(predictor, receipt, training)
