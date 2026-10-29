"""Shared lawful H-information and ordinary native prediction interfaces."""
from .evidence import EvidenceLimits, EvidenceIdentity, SceneGeometry, SceneEvidence, EvidenceScaler, NativePrefixAux, assemble_native_prefix_evidence
from .encoder import EncodedScene, ImageEvidenceEncoder, PositiveNativeHead, DirectNativeModel, native_mean_risk
from .observation import ObservationContract, normalize_observation_contract
from .pretrained_tail import OriginalKaikoTail, OriginalTailProvenance, tail_state_identity, tail_from_original_ancestry
from .native_fit import (NativeInitialization, NativeSchedule, NativeTrainingScene, NativePrediction,
                         NativePredictor, NativeFitResult, initialize_native_model, bind_native_initialization, fit_native,
                         align_native_supervision, score_native_prediction)

__all__ = ["EvidenceLimits", "EvidenceIdentity", "SceneGeometry", "SceneEvidence", "EvidenceScaler", "NativePrefixAux", "assemble_native_prefix_evidence",
           "EncodedScene", "ImageEvidenceEncoder", "PositiveNativeHead", "DirectNativeModel", "native_mean_risk"]
__all__ += ["NativeInitialization", "NativeSchedule", "NativeTrainingScene", "NativePrediction", "NativePredictor",
            "NativeFitResult", "initialize_native_model", "bind_native_initialization", "fit_native", "align_native_supervision",
            "score_native_prediction", "ObservationContract", "normalize_observation_contract",
            "OriginalKaikoTail", "OriginalTailProvenance", "tail_state_identity", "tail_from_original_ancestry"]
