"""Bounded JSON/NPZ_STORED composed prediction state; no executable fit state.

Hashes bind content and compatibility, not authenticity.  All metadata, headers,
payloads and numerical contracts are checked before either deployment constructor.
The frozen fused-native parser is reused unchanged and its import closure pinned.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from virtualst.fused_native_v001.persistence import (
    MAX_METADATA_BYTES, MAX_ARCHIVE_BYTES, MAX_HEADER_BYTES, MAX_MEMBERS, MAX_ELEMENTS,
    _canonical, _sha, _keys, _integer, _identifier, _ids, _shape, _json_domain,
    _plain_path, _read_file, _unique_pairs, _read_arrays,
)
from .context import CONTEXT_RULE, NORMALIZATION
from .preprocessing import NativePreprocessor, _STATE_KEYS, _COST_UNITS
from .model import NativeTransferModel, _beta, _provenance


SCHEMA = "virtualst.native_transfer.h_only.v001"
SOURCE_FILES = tuple("native_transfer_v001/" + name for name in (
    "__init__.py", "context.py", "preprocessing.py", "solver.py", "model.py", "training.py", "persistence.py"
)) + tuple("fused_native_v001/" + name for name in (
    "__init__.py", "contracts.py", "model.py", "reference.py", "persistence.py"
)) + ("__init__.py",)
_CONVENTIONS = {
    "input": "frozen_H_native_COO_positive_mass_and_explicit_fixed_context",
    "output": "expected_observed_native_count",
    "prediction": "relu(native_mass_times_q_plus_native_design_times_composed_B)",
    "relu_derivative_at_zero": 0,
    "query_nuisance": False, "positive_atomic_field": False, "arbitrary_support_additivity": False,
    "normalization": NORMALIZATION, "context_rule": CONTEXT_RULE,
}
_TOP_KEYS = {"schema", "config", "config_sha256", "preprocessor", "panel", "conventions",
             "source_pins", "ancestry", "training_metadata", "arrays", "archive", "identity"}
_PP_KEYS = {"schema", "input_dim", "feature_identity", "dtype", "context_size", "context_seed",
            "context_rule", "normalization", "case_ids", "patient_ids", "context_identities",
            "between", "within", "arrays", "construction_costs", "identity"}
_REPORT_KEYS = {"shape", "rank", "tolerance", "singular_values", "borderline_indices",
                "borderline_rule", "retention_rule"}


def _hash(value, name):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"invalid {name} SHA256")
    return value


def _identity(value, name):
    _hash(value.get("identity"), name)
    if value["identity"] != _sha(_canonical({key: val for key, val in value.items() if key != "identity"})):
        raise ValueError(f"{name} identity mismatch")


def _source_pins():
    root = Path(__file__).absolute().parent.parent
    result = {}
    for name in sorted(SOURCE_FILES):
        payload = _read_file(root / name, MAX_METADATA_BYTES)
        result["src/virtualst/" + name] = {"bytes": len(payload), "sha256": _sha(payload)}
    return result


def _panel(panel, config, pp):
    _keys(panel, {"schema", "training_case_ids", "patient_ids", "gene_ids", "rule", "size", "identity"}, "panel")
    if (panel["schema"] != "virtualst.fusion.fit_panel.v001"
            or panel["rule"] != "case_equal_observed_native_mean_descending_lexical_ties"
            or panel["gene_ids"] != config["gene_ids"]
            or type(panel["size"]) is not int or panel["size"] != len(config["gene_ids"])
            or panel["training_case_ids"] != pp["case_ids"] or panel["patient_ids"] != pp["patient_ids"]):
        raise ValueError("panel/config/preprocessing fitting ancestry mismatch")
    _identity(panel, "panel")


def _preprocessing(pp, config):
    _keys(pp, _PP_KEYS, "preprocessing metadata")
    _identity(pp, "preprocessing")
    d = _integer(pp["input_dim"], 1, 8192, "input_dim")
    if (d != config["input_dim"] or pp["schema"] != "virtualst.native_transfer.preprocessing.v001"
            or pp["dtype"] != "float64" or pp["context_rule"] != CONTEXT_RULE
            or pp["normalization"] != NORMALIZATION):
        raise ValueError("unsupported preprocessing protocol")
    _identifier(pp["feature_identity"], "feature_identity")
    context_size = _integer(pp["context_size"], 1, 4096, "context_size")
    _integer(pp["context_seed"], 0, 2**63 - 1, "context_seed")
    cases = _ids(pp["case_ids"], "case_ids", 64)
    patients = _ids(pp["patient_ids"], "patient_ids", 64)
    contexts = _ids(pp["context_identities"], "context_identities", 64)
    if not len(cases) == len(patients) == len(contexts):
        raise ValueError("preprocessing case/patient/context ancestry mismatch")
    for identity in contexts:
        _hash(identity, "context")
    if type(pp["construction_costs"]) is not dict or not set(pp["construction_costs"]) <= set(_COST_UNITS):
        raise ValueError("preprocessing costs must be a JSON object")
    for name, count in pp["construction_costs"].items():
        _identifier(name, "cost unit")
        _integer(count, 0, 2**63 - 1, "construction count")
    shapes = {"mbar": [d], "between_scale": [], "within_scale": []}
    for branch, rows in (("between", len(cases)), ("within", len(cases) * context_size)):
        report = pp[branch]
        _keys(report, _REPORT_KEYS, "SVD report")
        rank = _integer(report["rank"], 0, min(rows, d), "rank")
        if not _shape(report["shape"], [rows, d]):
            raise ValueError("SVD input shape mismatch")
        if (type(report["tolerance"]) not in (int, float) or report["tolerance"] < 0
                or not math.isfinite(report["tolerance"])
                or type(report["singular_values"]) is not list
                or len(report["singular_values"]) != min(rows, d)
                or any(type(value) not in (int, float) or value < 0 or not math.isfinite(value)
                       for value in report["singular_values"])):
            raise ValueError("invalid SVD tolerance/singular values")
        if (report["borderline_rule"] != "[threshold/2,2*threshold],diagnostic_only"
                or report["retention_rule"] != "singular_value_strictly_greater_than_threshold"
                or type(report["borderline_indices"]) is not list
                or any(type(value) is not int or not 0 <= value < min(rows, d)
                       for value in report["borderline_indices"])):
            raise ValueError("invalid fixed rank/borderline convention")
        shapes[branch + "_basis"] = [d, rank]
        shapes[branch + "_singular_values"] = [min(rows, d)]
    _keys(pp["arrays"], _STATE_KEYS, "preprocessing tensor manifest")
    expected = {}
    for key, shape in shapes.items():
        record = pp["arrays"][key]
        _keys(record, {"shape", "dtype", "sha256"}, "preprocessing tensor record")
        if not _shape(record["shape"], shape) or record["dtype"] != "float64":
            raise ValueError("preprocessing tensor shape/dtype mismatch")
        _hash(record["sha256"], "preprocessing tensor")
        expected["preprocessor." + key + ".npy"] = (shape, "float64")
    return expected


def _metadata(metadata):
    _json_domain(metadata)
    _keys(metadata, _TOP_KEYS, "deployment metadata")
    _identity(metadata, "deployment")
    if metadata["schema"] != SCHEMA or _canonical(metadata["conventions"]) != _canonical(_CONVENTIONS):
        raise ValueError("unsupported deployment schema/conventions")
    if metadata["source_pins"] != _source_pins():
        raise ValueError("exact source closure pins mismatch")
    _provenance(metadata["ancestry"], name="ancestry")
    _provenance(metadata["training_metadata"])
    config = metadata["config"]
    _keys(config, {"input_dim", "gene_ids", "beta_between", "beta_within", "mode", "dtype"}, "config")
    if metadata["config_sha256"] != _sha(_canonical(config)):
        raise ValueError("config identity mismatch")
    _integer(config["input_dim"], 1, 8192, "input_dim")
    genes = _ids(config["gene_ids"], "gene_ids", 4096)
    for name in ("beta_between", "beta_within"):
        _beta(config[name], name)
    if config["dtype"] != "float64" or config["mode"] not in ("meta", "erm", "ridge"):
        raise ValueError("unsupported deployment dtype/mode")
    if config["mode"] == "ridge" and (config["beta_between"] != 1 or config["beta_within"] != 1):
        raise ValueError("ridge requires unit beta values")
    expected = _preprocessing(metadata["preprocessor"], config)
    _panel(metadata["panel"], config, metadata["preprocessor"])
    if (metadata["training_metadata"] is None
            or metadata["training_metadata"].get("panel_metadata") != metadata["panel"]):
        raise ValueError("model/persisted panel provenance mismatch")
    k = 1 + metadata["preprocessor"]["between"]["rank"] + metadata["preprocessor"]["within"]["rank"]
    expected.update({"model.q.npy": ([len(genes)], "float64"),
                     "model.coefficients.npy": ([k, len(genes)], "float64"),
                     "model.betas.npy": ([2], "float64")})
    if len(expected) > MAX_MEMBERS or sum(math.prod(shape) for shape, _ in expected.values()) > MAX_ELEMENTS:
        raise ValueError("deployment member/element bounds exceeded")
    _keys(metadata["arrays"], expected, "array manifest")
    total = 0
    for name, (shape, dtype) in expected.items():
        record = metadata["arrays"][name]
        _keys(record, {"shape", "dtype", "bytes", "sha256", "data_sha256"}, "array record")
        if not _shape(record["shape"], shape) or record["dtype"] != dtype:
            raise ValueError("array shape/dtype mismatch")
        size = _integer(record["bytes"], 1, MAX_ARCHIVE_BYTES, "NPY bytes")
        payload_size = math.prod(shape) * 8
        if not payload_size + 10 <= size <= payload_size + MAX_HEADER_BYTES + 12:
            raise ValueError("NPY byte/header bounds mismatch")
        for key in ("sha256", "data_sha256"):
            _hash(record[key], "array")
        if name.startswith("preprocessor.") and record["data_sha256"] != metadata["preprocessor"]["arrays"][name[13:-4]]["sha256"]:
            raise ValueError("preprocessing/array payload identity mismatch")
        total += size
    _keys(metadata["archive"], {"name", "bytes", "sha256"}, "archive")
    if metadata["archive"]["name"] != "state.npz":
        raise ValueError("archive filename is fixed")
    if total > _integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "archive bytes"):
        raise ValueError("archive/member size mismatch")
    _hash(metadata["archive"]["sha256"], "archive")
    return expected


def _numeric(arrays, metadata):
    """Validate every numerical identity before converting arrays to tensors."""
    pp = metadata["preprocessor"]
    state = {key: arrays["preprocessor." + key + ".npy"] for key in _STATE_KEYS}
    for key in _STATE_KEYS:
        if _sha(state[key].tobytes(order="C")) != pp["arrays"][key]["sha256"]:
            raise ValueError("preprocessing tensor data hash mismatch")
    if np.linalg.norm(state["mbar"]) > 1. + 1e-10:
        raise ValueError("normalized H context mean is outside unit ball")
    for branch, rows in (("between", len(pp["case_ids"])), ("within", len(pp["case_ids"]) * pp["context_size"])):
        basis, singular = state[branch + "_basis"], state[branch + "_singular_values"]
        scale, report = float(state[branch + "_scale"]), pp[branch]
        tol = max(rows, pp["input_dim"]) * np.finfo(np.float64).eps * float(singular[0])
        rank = int(np.count_nonzero(singular > tol))
        border = [] if tol == 0 else np.flatnonzero((singular >= tol / 2) & (singular <= tol * 2)).tolist()
        if (np.any(singular < 0) or np.any(singular[:-1] < singular[1:])
                or report["singular_values"] != singular.tolist() or report["tolerance"] != tol
                or report["rank"] != rank or basis.shape[1] != rank or report["borderline_indices"] != border):
            raise ValueError("fixed SVD rank/tolerance/report mismatch")
        expected_scale = float(np.sqrt(np.square(singular).sum() / rows)) if rank else 0.
        if (scale < 0 or (rank and scale <= 0) or (not rank and scale != 0)
                or not math.isclose(scale, expected_scale, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("invalid SVD/RMS branch scale")
        if rank:
            if not np.allclose(basis.T @ basis, np.eye(rank), rtol=1e-10, atol=1e-10):
                raise ValueError("basis is not orthonormal")
            indices = np.abs(basis).argmax(axis=0)
            if np.any(basis[indices, np.arange(rank)] <= 0):
                raise ValueError("basis signs are not canonical")
    if np.any(arrays["model.q.npy"] < 0):
        raise ValueError("q anchor must be nonnegative")
    betas = [metadata["config"]["beta_between"], metadata["config"]["beta_within"]]
    if arrays["model.betas.npy"].tolist() != betas:
        raise ValueError("stored beta/config mismatch")


def save_h_only(model, directory, *, ancestry=None):
    """Write an exclusive two-file directory; failed partial exports are retained."""
    if type(model) is not NativeTransferModel:
        raise TypeError("only an exact NativeTransferModel can be exported")
    ancestry = _provenance(ancestry, name="ancestry")
    training = _provenance(model.training_metadata)
    if training is None or "panel_metadata" not in training:
        raise ValueError("export requires final fitting panel_metadata provenance")
    config = model.config()
    metadata = {"schema": SCHEMA, "config": config, "config_sha256": _sha(_canonical(config)),
                "preprocessor": model.preprocessor.metadata(), "panel": training["panel_metadata"],
                "conventions": dict(_CONVENTIONS), "source_pins": _source_pins(),
                "ancestry": ancestry, "training_metadata": training, "arrays": {}, "archive": {}}
    state = {"preprocessor." + key + ".npy": value for key, value in model.preprocessor.state_dict().items()}
    state.update({"model.q.npy": model.q, "model.coefficients.npy": model.coefficients,
                  "model.betas.npy": torch.tensor([model.beta_between, model.beta_within], dtype=torch.float64)})
    if (len(state) > MAX_MEMBERS or sum(value.numel() for value in state.values()) > MAX_ELEMENTS
            or sum(value.numel() * 8 + MAX_HEADER_BYTES + 256 for value in state.values()) > MAX_ARCHIVE_BYTES):
        raise ValueError("deployment state exceeds storage bounds")
    stream, arrays = io.BytesIO(), {}
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(state):
            value = state[name]
            if value.dtype != torch.float64 or not bool(torch.isfinite(value).all()):
                raise ValueError("deployment state must be finite float64")
            array = value.detach().cpu().contiguous().numpy()
            arrays[name] = array
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
            payload = buffer.getvalue()
            metadata["arrays"][name] = {"shape": list(array.shape), "dtype": "float64", "bytes": len(payload),
                                         "sha256": _sha(payload), "data_sha256": _sha(array.tobytes(order="C"))}
            archive.writestr(name, payload)
    payload = stream.getvalue()
    metadata["archive"] = {"name": "state.npz", "bytes": len(payload), "sha256": _sha(payload)}
    metadata["identity"] = _sha(_canonical(metadata))
    _metadata(metadata)
    _numeric(arrays, metadata)
    encoded = _canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES or len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("deployment encoded byte bounds exceeded")
    destination = _plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    with (destination / "state.npz").open("xb") as handle:
        handle.write(payload)
    with (destination / "metadata.json").open("xb") as handle:
        handle.write(encoded)
    return metadata


def load_h_only(directory, *, device="cpu", dtype=None):
    """Validate the entire state before constructing one preprocessor and model."""
    if dtype not in (None, "float64", torch.float64):
        raise ValueError("only float64 deployment is supported; casting to float32 is forbidden")
    target_device = torch.device(device)
    destination = _plain_path(directory, directory=True)
    if set(item.name for item in destination.iterdir()) != {"metadata.json", "state.npz"}:
        raise ValueError("deployment directory requires exactly metadata.json and state.npz")
    encoded = _read_file(destination / "metadata.json", MAX_METADATA_BYTES)
    try:
        metadata = json.loads(encoded, object_pairs_hook=_unique_pairs,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid bounded UTF-8 deployment JSON") from error
    expected = _metadata(metadata)
    payload = _read_file(destination / "state.npz", MAX_ARCHIVE_BYTES)
    if len(payload) != metadata["archive"]["bytes"] or _sha(payload) != metadata["archive"]["sha256"]:
        raise ValueError("archive byte/hash identity mismatch")
    arrays = _read_arrays(payload, metadata, expected)
    _numeric(arrays, metadata)
    state = {key: torch.from_numpy(arrays["preprocessor." + key + ".npy"]).to(target_device) for key in _STATE_KEYS}
    preprocessor = NativePreprocessor.from_state(metadata["preprocessor"], state)
    config = metadata["config"]
    model = NativeTransferModel(preprocessor, config["gene_ids"], torch.from_numpy(arrays["model.q.npy"]).to(target_device),
                                torch.from_numpy(arrays["model.coefficients.npy"]).to(target_device),
                                beta_between=config["beta_between"], beta_within=config["beta_within"],
                                mode=config["mode"], training_metadata=metadata["training_metadata"])
    return model, metadata
