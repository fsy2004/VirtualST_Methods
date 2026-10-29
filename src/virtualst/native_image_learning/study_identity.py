"""Frozen study provenance translated into the actual family APIs.

No scientific dependency or material I/O occurs on import. These declarations
bind provenance; they do not establish source integrity or physical calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json

from .observation import ObservationContract


def identity_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def ordered_ids(value, label):
    if not isinstance(value, tuple) or not value or len(set(value)) != len(value) or any(
            not isinstance(v, str) or not v or any(c in v for c in "\t\r\n") for v in value):
        raise ValueError("unique ordered nonempty " + label + " required")
    return value


@dataclass(frozen=True)
class StudySourceIdentity:
    source_identity: str
    input_admission_id: str
    calibration_flags: tuple[str, ...]
    observation_contract: ObservationContract
    git: str = ""

    def __post_init__(self):
        if not all(isinstance(v, str) and v for v in (self.source_identity, self.input_admission_id)) or not isinstance(self.calibration_flags, tuple) or any(
                not isinstance(x, str) or not x for x in self.calibration_flags):
            raise ValueError("explicit source, admission and immutable calibration flags required")
        object.__setattr__(self, "observation_contract", ObservationContract.from_dict(self.observation_contract))

    def native_identity(self):
        return dict(source_identity=self.source_identity, input_admission_id=self.input_admission_id,
                    calibration_flags=list(self.calibration_flags),
                    observation_contract=self.observation_contract.to_dict())

    def function_identity(self):
        # function_fit._source_identity rejects additional keys.
        return dict(source_id=self.source_identity, input_admission_id=self.input_admission_id,
                    calibration_flags=list(self.calibration_flags),
                    observation_contract=self.observation_contract.to_dict())

    def profile_identity(self):
        if not self.git:
            raise ValueError("Family S requires explicit Git provenance")
        return dict(self.native_identity(), git=self.git)


@dataclass(frozen=True)
class StudySceneIdentity:
    scene_id: str
    group_id: str
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    source_kind: str
    full_domain_id: str
    canonical_C0_id: str
    coordinate_id: str
    observation_contract: ObservationContract

    def __post_init__(self):
        ordered_ids(self.native_ids, "native IDs")
        ordered_ids(self.gene_ids, "gene IDs")
        if self.source_kind not in ("native_index", "microdomain") or any(
                not isinstance(getattr(self, k), str) or not getattr(self, k)
                for k in ("scene_id", "group_id", "full_domain_id", "canonical_C0_id", "coordinate_id")):
            raise ValueError("explicit complete scene provenance required")
        object.__setattr__(self, "observation_contract", ObservationContract.from_dict(self.observation_contract))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_evidence(cls, evidence, *, group_id, gene_ids, observation_contract):
        evidence.validate()
        g = evidence.geometry
        return cls(evidence.identity.scene_id, group_id, g.native_ids, gene_ids,
                   g.source_kind, g.full_domain_id, g.canonical_C0_id,
                   g.coordinate_id, observation_contract)

    @property
    def digest(self):
        return identity_digest(self.to_dict())

    def validate_evidence(self, evidence):
        evidence.validate()
        g = evidence.geometry
        if (evidence.identity.scene_id != self.scene_id or g.native_ids != self.native_ids or
                g.source_kind != self.source_kind or g.full_domain_id != self.full_domain_id or
                g.canonical_C0_id != self.canonical_C0_id or g.coordinate_id != self.coordinate_id):
            raise ValueError("evidence differs from complete frozen scene identity")


@dataclass(frozen=True)
class NativePredictionEnvelope:
    mean: object
    identity: StudySceneIdentity
    family: str
    work_json: str


def prediction_identity(prediction, evidence, identity: StudySceneIdentity, *, family: str):
    """Validate differing M/K7/F/Q/S predictions without relabeling their axes."""
    identity.validate_evidence(evidence)
    if family not in ("M", "K7", "F", "Q", "S"):
        raise ValueError("unknown learner family")
    from .native_fit import NativePrediction
    from .function_fit import FunctionPrediction
    from .profile_fit import SNativePrediction
    expected = NativePrediction if family in ("M", "K7") else FunctionPrediction if family in ("F", "Q") else SNativePrediction
    if not isinstance(prediction, expected):
        raise TypeError("prediction type does not match family")
    if family == "S" and identity.source_kind != "microdomain":
        raise ValueError("E0 native indices cannot be admitted as S atoms")
    if family in ("M", "K7") and (prediction.source_kind != identity.source_kind or prediction.query_kind != "native"):
        raise ValueError("native prediction source/query mismatch")
    if family in ("F", "Q"):
        from .shared_function import SharedFunctionModel
        from .quadratic_function import QuadraticKernelModel
        tag = QuadraticKernelModel.family_tag if family == "Q" else SharedFunctionModel.family_tag
        if prediction.model_family != tag:
            raise ValueError("function prediction family mismatch")
    for key in ("native_ids", "gene_ids", "scene_id", "full_domain_id", "canonical_C0_id"):
        if getattr(prediction, key) != getattr(identity, key):
            raise ValueError("prediction " + key + " differs from frozen scene")
    identity.observation_contract.validate_request(prediction.observation_contract)
    import torch
    mean = prediction.mean
    if mean.shape != (len(identity.native_ids), len(identity.gene_ids)) or not mean.is_floating_point() or not bool(torch.isfinite(mean).all()) or bool((mean < 0).any()):
        raise ValueError("finite nonnegative complete native prediction required")
    work = prediction.receipt if family == "S" else prediction.work
    return NativePredictionEnvelope(mean.detach().clone(), identity, family,
                                    json.dumps(work, sort_keys=True, allow_nan=False))
