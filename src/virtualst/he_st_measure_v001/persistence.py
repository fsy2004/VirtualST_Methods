"""Bounded explicit NPZ/JSON H-only snapshots; never pickle or target RNA.

The immutable state consists of bytes-backed float64 arrays and canonical JSON.
Inference executes functional tensor operations, without constructing or fitting a
new model. This serializer has no dependency on any historical archive helper.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import torch

from .contract import ImageInputs
from .model import MeasureModel, MAX_STATE_BYTES, frozen_components, state_shapes


SNAPSHOT_SCHEMA = "virtualst.he_st_measure.native_mean_snapshot.v001"
MAX_JSON_BYTES = 1024 * 1024
MAX_NPY_HEADER_BYTES = 4096
MAX_MEMBERS = 32
FIT_INFO_KEYS = frozenset({
    "algorithm", "status", "options", "history", "histories", "cost",
    "fit_source_groups", "held_source_groups", "training_record_identity",
    "initialization", "objective_initial", "objective_final", "stationarity",
    "deployable", "model_pooling", "source_boundary", "input_ancestry",
    "evidence_kind", "scaler_metadata",
})
FORBIDDEN_METADATA_KEYS = frozenset({
    "counts", "count_state", "target_counts", "target_values", "targets",
    "y", "mask", "m", "depth", "library_depth", "ehat", "allocations",
    "sufficient_statistics", "pixels", "pixel_values", "rna", "target_rna",
    "optimizer_state", "e_step_state",
})
NONDEPLOYABLE_STATUSES = frozenset({
    "NUMERICAL_FAILURE", "OBSERVED_DESCENT_FAILURE", "PROFILE_FAILURE",
})


def _json_safe(value, *, depth: int = 0):
    if depth > 24:
        raise ValueError("metadata nesting exceeds bound")
    if value is None or type(value) in (bool, int, str):
        if isinstance(value, str) and len(value) > 16384:
            raise ValueError("metadata string exceeds bound")
        if type(value) is int and abs(value) > 2**63 - 1:
            raise ValueError("metadata integer exceeds bound")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("metadata numbers must be finite")
        return value
    if type(value) in (list, tuple):
        if len(value) > 10000:
            raise ValueError("metadata sequence exceeds bound")
        return [_json_safe(item, depth=depth + 1) for item in value]
    if type(value) is dict:
        if len(value) > 1000:
            raise ValueError("metadata mapping exceeds bound")
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key or len(key) > 256:
                raise ValueError("metadata keys must be bounded strings")
            if key.casefold() in FORBIDDEN_METADATA_KEYS:
                raise ValueError(f"target/training state is forbidden in metadata: {key}")
            result[key] = _json_safe(item, depth=depth + 1)
        return result
    raise TypeError("metadata accepts only JSON scalar containers, never arrays or tensors")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def _readonly(array) -> np.ndarray:
    contiguous = np.asarray(array, dtype=np.float64, order="C")
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.float64).reshape(contiguous.shape)


def _fit_info(value: Mapping | None) -> dict:
    if value is None:
        value = {"status": "UNFIT_PRIMITIVE", "deployable": True,
                 "evidence_kind": "constructed_unfit_component_check"}
    if type(value) is not dict or set(value) - FIT_INFO_KEYS:
        raise ValueError("unknown fit_info fields")
    clean = _json_safe(value)
    if "deployable" in clean and type(clean["deployable"]) is not bool:
        raise ValueError("deployable must be boolean")
    if clean.get("deployable") is False or clean.get("status") in NONDEPLOYABLE_STATUSES:
        raise ValueError("failed/nondeployable fitting state cannot be exported")
    if len(_canonical(clean).encode("utf-8")) > MAX_JSON_BYTES // 2:
        raise ValueError("fit_info exceeds metadata bound")
    return clean


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("missing, linked or oversized metadata JSON")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicates,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid metadata JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("metadata JSON must be an object")
    return value


def _write_archive(path: Path, state: Mapping[str, np.ndarray]) -> dict:
    entries = []
    total = 0
    with zipfile.ZipFile(path, mode="x", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for index, (name, values) in enumerate(state.items()):
            buffer = io.BytesIO()
            np.save(buffer, values, allow_pickle=False)
            content = buffer.getvalue()
            total += len(content)
            if total > MAX_STATE_BYTES or len(state) > MAX_MEMBERS:
                raise ValueError("state archive exceeds bound")
            member = f"tensor_{index:03d}.npy"
            archive.writestr(member, content)
            entries.append({"name": name, "member": member, "shape": list(values.shape),
                            "dtype": "float64", "npy_bytes": len(content),
                            "sha256": hashlib.sha256(content).hexdigest()})
    size = path.stat().st_size
    if size > MAX_STATE_BYTES:
        raise ValueError("state archive exceeds bound")
    return {"file": "state.npz", "bytes": size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tensors": entries}


def _read_archive(path: Path, specification: dict, shapes: Mapping[str, tuple]) -> dict:
    if set(specification) != {"file", "bytes", "sha256", "tensors"} or specification["file"] != "state.npz":
        raise ValueError("invalid archive specification")
    size = specification["bytes"]
    if type(size) is not int or not 0 < size <= MAX_STATE_BYTES:
        raise ValueError("invalid archive byte count")
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("missing, linked or wrong-size tensor archive")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != specification["sha256"]:
        raise ValueError("tensor archive hash mismatch")
    entries = specification["tensors"]
    if not isinstance(entries, list) or len(entries) != len(shapes) or len(entries) > MAX_MEMBERS:
        raise ValueError("invalid tensor member census")
    names, members = set(), set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"name", "member", "shape", "dtype", "npy_bytes", "sha256"}:
            raise ValueError("invalid tensor metadata")
        name, member = entry["name"], entry["member"]
        if (name not in shapes or name in names or member != f"tensor_{index:03d}.npy"
                or member in members or entry["shape"] != list(shapes[name]) or entry["dtype"] != "float64"
                or type(entry["npy_bytes"]) is not int or not 0 < entry["npy_bytes"] <= MAX_STATE_BYTES):
            raise ValueError("unknown/duplicate/wrong-shape tensor member")
        names.add(name)
        members.add(member)
    if names != set(shapes):
        raise ValueError("incomplete tensor state")
    result, total = {}, 0
    try:
        with zipfile.ZipFile(io.BytesIO(content), "r") as archive:
            infos = archive.infolist()
            if len(infos) != len(entries) or {info.filename for info in infos} != members:
                raise ValueError("unexpected or duplicate archive members")
            for entry in entries:
                info = archive.getinfo(entry["member"])
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
                        or info.file_size != entry["npy_bytes"] or info.compress_size != info.file_size):
                    raise ValueError("unsupported or oversized archive member")
                total += info.file_size
                if total > MAX_STATE_BYTES:
                    raise ValueError("expanded archive exceeds bound")
                raw = archive.read(info)
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError("tensor member hash mismatch")
                buffer = io.BytesIO(raw)
                version = np.lib.format.read_magic(buffer)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(buffer, max_header_size=MAX_NPY_HEADER_BYTES)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(buffer, max_header_size=MAX_NPY_HEADER_BYTES)
                else:
                    raise ValueError("unsupported NPY header version")
                if (shape != shapes[entry["name"]] or fortran or dtype != np.dtype("float64")
                        or dtype.hasobject or len(raw) - buffer.tell() != math.prod(shape) * 8):
                    raise ValueError("wrong dtype/shape/order/length in NPY member")
                values = np.frombuffer(raw, dtype=np.float64, offset=buffer.tell()).reshape(shape)
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite tensor state")
                result[entry["name"]] = _readonly(values)
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("invalid tensor archive") from exc
    return result


def _validate_metadata(metadata: dict) -> tuple[dict, dict, dict]:
    required = {"schema", "architecture", "image_schema", "fit_info", "fit_ancestry",
                "estimand", "assay", "deployment_inputs", "format"}
    if set(metadata) != required or metadata["schema"] != SNAPSHOT_SCHEMA:
        raise ValueError("unknown/incomplete snapshot metadata")
    architecture = metadata["architecture"]
    state_shapes(architecture)
    schema = metadata["image_schema"]
    expected = {"schema", "channels", "height", "width_pixels", "dtype", "pixel_range",
                "gene_ids", "operator_convention", "producer"}
    if not isinstance(schema, dict) or set(schema) != expected:
        raise ValueError("unknown image schema")
    if (schema["schema"] != "virtualst.he_st_measure.h_only_image_schema.v001"
            or schema["dtype"] != "float64" or schema["pixel_range"] != [0.0, 1.0]
            or schema["producer"] != "constructed_raw_rgb_fixed_identity_preprocessing"
            or any(schema[k] != architecture[k] for k in ("channels", "height", "width_pixels"))):
        raise ValueError("image/architecture schema mismatch")
    genes = schema["gene_ids"]
    if (not isinstance(genes, list) or len(genes) != architecture["n_genes"]
            or len(set(genes)) != len(genes) or any(not isinstance(g, str) or not g for g in genes)
            or not isinstance(schema["operator_convention"], str) or not schema["operator_convention"]):
        raise ValueError("invalid panel or support convention")
    if (metadata["estimand"] != "expected_observed_captured_gene_counts_on_native_supports"
            or metadata["assay"] != "constructed_count_assay_not_a_biological_capture_kernel"
            or metadata["deployment_inputs"] != ["H_rgb_pixels", "geometry_operator", "saved_fit_state"]
            or metadata["format"] != "bounded_float64_npz_plus_json_no_pickle"):
        raise ValueError("unsupported deployment/assay contract")
    ancestry = metadata["fit_ancestry"]
    ancestry_keys = {"image_template_identity", "input_id", "source_group", "section_id", "pixel_sha256"}
    if (not isinstance(ancestry, dict) or set(ancestry) != ancestry_keys
            or any(not isinstance(v, str) or not v for v in ancestry.values())):
        raise ValueError("missing source-fit ancestry")
    return architecture, schema, _fit_info(metadata["fit_info"])


@dataclass(frozen=True, slots=True)
class NativeMeanModel:
    """Immutable image-only snapshot; no training targets or optimizer state."""

    _metadata_json: str
    _state: tuple[tuple[str, np.ndarray], ...]

    def __post_init__(self) -> None:
        metadata = json.loads(self._metadata_json)
        architecture, _, _ = _validate_metadata(metadata)
        shapes = state_shapes(architecture)
        state = dict(self._state)
        if len(state) != len(self._state) or set(state) != set(shapes):
            raise ValueError("unexpected tensor state")
        for name, values in state.items():
            if not isinstance(values, np.ndarray) or values.dtype != np.float64 or values.shape != shapes[name] or not np.isfinite(values).all():
                raise ValueError("invalid state tensor")
        object.__setattr__(self, "_metadata_json", _canonical(metadata))
        object.__setattr__(self, "_state", tuple((name, _readonly(state[name])) for name in shapes))

    @classmethod
    def from_model(cls, model: MeasureModel, image_template: ImageInputs,
                   fit_info: Mapping | None = None) -> "NativeMeanModel":
        if type(model) is not MeasureModel or type(image_template) is not ImageInputs:
            raise TypeError("export requires exact MeasureModel and count-free ImageInputs")
        image_template.validate()
        architecture = model.architecture
        if (len(image_template.gene_ids) != model.n_genes
                or tuple(image_template.pixels.shape[1:]) != (model.channels, model.height, model.width_pixels)):
            raise ValueError("image template panel/shape disagrees with model")
        info = _fit_info(fit_info)
        if "model_pooling" in info and info["model_pooling"] != model.pooling:
            raise ValueError("fit report pooling disagrees with model")
        metadata = {
            "schema": SNAPSHOT_SCHEMA, "architecture": architecture,
            "image_schema": {"schema": "virtualst.he_st_measure.h_only_image_schema.v001",
                             "channels": model.channels, "height": model.height, "width_pixels": model.width_pixels,
                             "dtype": "float64", "pixel_range": [0.0, 1.0],
                             "gene_ids": list(image_template.gene_ids),
                             "operator_convention": image_template.operator.convention,
                             "producer": "constructed_raw_rgb_fixed_identity_preprocessing"},
            "fit_info": info,
            "fit_ancestry": {"image_template_identity": image_template.identity,
                             "input_id": image_template.input_id, "source_group": image_template.source_group,
                             "section_id": image_template.section_id,
                             "pixel_sha256": image_template.metadata["pixel_sha256"]},
            "estimand": "expected_observed_captured_gene_counts_on_native_supports",
            "assay": "constructed_count_assay_not_a_biological_capture_kernel",
            "deployment_inputs": ["H_rgb_pixels", "geometry_operator", "saved_fit_state"],
            "format": "bounded_float64_npz_plus_json_no_pickle",
        }
        state = tuple((name, tensor.detach().cpu().numpy()) for name, tensor in model.state_dict().items())
        result = cls(_canonical(metadata), state)
        result.predict(image_template)  # Reject nonfinite/underflowed exported forward.
        return result

    @property
    def metadata(self) -> dict:
        return json.loads(self._metadata_json)

    @property
    def architecture(self) -> dict:
        return self.metadata["architecture"]

    def predict(self, image: ImageInputs) -> np.ndarray:
        if type(image) is not ImageInputs:
            raise TypeError("deployment accepts exact count-free ImageInputs only")
        image.validate()
        metadata = self.metadata
        schema = metadata["image_schema"]
        if (list(image.gene_ids) != schema["gene_ids"]
                or tuple(image.pixels.shape[1:]) != (schema["channels"], schema["height"], schema["width_pixels"])
                or image.operator.convention != schema["operator_convention"]):
            raise ValueError("deployment image panel/shape/support convention mismatch")
        with torch.no_grad():
            pixels = torch.from_numpy(image.pixels.copy())
            state = {name: torch.from_numpy(values.copy()) for name, values in self._state}
            parts = frozen_components(pixels, metadata["architecture"], state)
            mu = image.operator.forward(parts["V"]) @ parts["B"]
            if not bool(torch.isfinite(mu).all()) or not bool((mu > 0).all()):
                raise ValueError("deployment produced invalid native means")
            return _readonly(mu.cpu().numpy())

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        if path.is_symlink():
            raise ValueError("snapshot directory cannot be a symlink")
        path.mkdir(parents=True, exist_ok=True)
        json_path, npz_path = path / "metadata.json", path / "state.npz"
        if json_path.exists() or npz_path.exists():
            raise FileExistsError("snapshot destination already contains saved state")
        payload = self.metadata
        payload["archive"] = _write_archive(npz_path, dict(self._state))
        content = _canonical(payload).encode("utf-8")
        if len(content) > MAX_JSON_BYTES:
            raise ValueError("snapshot metadata exceeds bound")
        with json_path.open("xb") as stream:
            stream.write(content)
        return json_path

    @classmethod
    def load(cls, directory: str | Path) -> "NativeMeanModel":
        path = Path(directory)
        if path.is_symlink():
            raise ValueError("snapshot directory cannot be a symlink")
        payload = _read_json(path / "metadata.json")
        if "archive" not in payload:
            raise ValueError("missing archive specification")
        specification = payload.pop("archive")
        architecture, _, _ = _validate_metadata(payload)
        state = _read_archive(path / "state.npz", specification, state_shapes(architecture))
        return cls(_canonical(payload), tuple(state.items()))
