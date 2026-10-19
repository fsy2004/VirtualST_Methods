"""Bounded joint H-only envelope export composed with the frozen v002 exporter.

Only coefficients, morphology-basis state, and lawful identities are added to the
frozen base's prediction state. Every outer and base payload is validated before
the caller's backbone factory runs. Hashes check integrity/compatibility; they
are not a signature or a trainer-resume checkpoint.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from virtualst.native_relation_v002 import persistence as _base
from virtualst.native_query_v001.persistence import (
    MAX_ARCHIVE_BYTES, MAX_HEADER_BYTES, MAX_METADATA_BYTES,
    _DTYPES, _array_spec, _hash, _integer, _json_domain, _keys,
    _plain_path, _read_arrays, _read_file, _sha, _unique_pairs,
)

from .basis import BasisState
from .contracts import MAX_ELEMENTS, MIXTURE_RECIPE, canonical, coefficient_array
from .model import (
    NativeEnvelopePredictor, _checked_architecture, _source_pins,
    architecture_state_spec, prediction_identity_from_state,
)


SCHEMA = "virtualst.native_envelope.h_only.v001"
_TOP_KEYS = {"schema", "architecture", "architecture_sha256", "source_pins",
             "base", "ancestry", "arrays", "archive", "prediction_identity", "identity"}
_BASE_KEYS = {"schema", "metadata_identity", "prediction_identity", "compiled_identity", "files"}
_ARRAY_NAMES = {"coefficients.npy", "basis.mean.npy", "basis.scale.npy", "basis.anchors.npy"}
_OUTER_MEMBERS = {"base", "envelope.json", "envelope.npz"}
_BASE_MEMBERS = {"metadata.json", "state.npz"}
_NEW_SOURCES = {"__init__.py", "contracts.py", "training.py", "risk.py", "certificate.py",
                "basis.py", "dictionary.py", "model.py", "persistence.py"}
_FORBIDDEN_PAYLOAD = _base._FORBIDDEN_PAYLOAD | {
    "calibration", "calibration_cases", "calibration_matrices", "calibration_counts",
    "risk", "risks", "risk_matrix", "risk_matrices", "gram", "grams", "alignment",
    "residuals", "deleted_codes", "deleted_banks", "scenario_bank", "scenario_banks",
    "coefficients", "basis", "state_dict", "checkpoint", "pickle",
}


def _identity_provenance(value):
    """Free export ancestry carries ID/hash strings, never numerical payloads."""
    if value is None:
        return None
    if type(value) is not dict:
        raise ValueError("envelope ancestry must be a plain identity object or None")
    _json_domain(value, max_depth=8, max_items=4096)
    pending = [value]
    while pending:
        item = pending.pop()
        if type(item) is not dict:
            raise ValueError("nested ancestry must remain a plain identity object")
        for key, child in item.items():
            lowered = key.casefold()
            if lowered in _FORBIDDEN_PAYLOAD:
                raise ValueError("envelope ancestry contains a fitting payload key")
            if type(child) is dict:
                pending.append(child)
                continue
            allowed = (lowered in {"schema", "kind", "mode", "note"}
                       or lowered.endswith(("_id", "_ids", "_identity", "_sha256")))
            if not allowed:
                raise ValueError("envelope ancestry permits only declared ID/hash leaves")
            values = child if type(child) is list else [child]
            if any(type(entry) is not str or not entry or len(entry) > 8192 for entry in values):
                raise ValueError("envelope ancestry identity leaves must be bounded strings")
            if lowered.endswith(("_identity", "_sha256")):
                if type(child) is not str:
                    raise ValueError("one SHA256 string required for an identity leaf")
                _hash(child, "ancestry identity")
    return json.loads(canonical(value))


def _read_json(path):
    encoded = _read_file(path, MAX_METADATA_BYTES)
    try:
        value = json.loads(encoded, object_pairs_hook=_unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid bounded UTF-8 JSON") from error
    _json_domain(value)
    return value


def _basis_metadata(value):
    """Permit fitted B identities/recipe scalars, excluding any training payload."""
    if type(value) is not dict:
        raise ValueError("morphology-basis metadata must be a plain JSON object")
    _json_domain(value, max_depth=12, max_items=65536)
    pending = [value]
    while pending:
        item = pending.pop()
        if type(item) is dict:
            for key, child in item.items():
                if key == "image_sha256":
                    # These five raw-input names carry only their frozen hashes.
                    _keys(child, _base._IMAGE_IDENTITY_KEYS, "B image identity hashes")
                    for digest in child.values():
                        _hash(digest, "B image identity")
                elif key.casefold() in _FORBIDDEN_PAYLOAD:
                    raise ValueError("morphology-basis metadata contains a fitting payload key")
                else:
                    pending.append(child)
        elif type(item) is list:
            pending.extend(item)
    return value


def _current_sources():
    """Require exactly NEW9 plus the immutable base's complete23-file closure."""
    pins = _source_pins()
    frozen = _base._source_pins()
    expected = set(frozen) | {"src/virtualst/native_envelope_v001/" + name for name in _NEW_SOURCES}
    if len(expected) != 32 or set(pins) != expected:
        raise ValueError("exact 32-file joint envelope/base source closure required")
    if any(pins[name] != record for name, record in frozen.items()):
        raise ValueError("envelope source closure disagrees with the frozen base")
    package = _plain_path(Path(__file__).absolute().parent, directory=True)
    for name in _NEW_SOURCES:
        payload = _read_file(package / name, MAX_METADATA_BYTES)
        if pins["src/virtualst/native_envelope_v001/" + name] != dict(bytes=len(payload), sha256=_sha(payload)):
            raise ValueError("plain current envelope source binding mismatch")
    return pins


def _inventory(directory):
    destination = _plain_path(directory, directory=True)
    if set(item.name for item in destination.iterdir()) != _OUTER_MEMBERS:
        raise ValueError("envelope directory requires exactly base, envelope.json and envelope.npz")
    base_directory = _plain_path(destination / "base", directory=True)
    if set(item.name for item in base_directory.iterdir()) != _BASE_MEMBERS:
        raise ValueError("frozen base directory requires exactly metadata.json and state.npz")
    for name in ("envelope.json", "envelope.npz"):
        _plain_path(destination / name)
    for name in _BASE_MEMBERS:
        _plain_path(base_directory / name)
    return destination, base_directory


def _base_record(metadata, files):
    return dict(schema=_base.SCHEMA, metadata_identity=metadata["identity"],
        prediction_identity=metadata["prediction_identity"],
        compiled_identity=metadata["compiled"]["identity"], files=files)


def _base_files(base_directory):
    payloads, records = {}, {}
    for name in sorted(_BASE_MEMBERS):
        limit = MAX_METADATA_BYTES if name == "metadata.json" else MAX_ARCHIVE_BYTES
        payload = _read_file(base_directory / name, limit)
        payloads[name] = payload
        records[name] = dict(bytes=len(payload), sha256=_sha(payload))
    return payloads, records


def _expected(architecture, base_metadata):
    """Pure recipe and ordered-axis checks; no image/base factory construction."""
    architecture = _checked_architecture(architecture)
    if architecture["schema"] != SCHEMA or architecture["mixture_recipe"] != MIXTURE_RECIPE:
        raise ValueError("exact envelope schema and CPU64 native-mixture recipe required")
    original = base_metadata["architecture"]
    compiled = base_metadata["compiled"]
    if (architecture["base_schema"] != original["schema"]
            or architecture["base_learning_recipe"] != original["learning_recipe"]
            or architecture["base_prediction_identity"] != base_metadata["prediction_identity"]
            or architecture["canonical_identity"] != compiled["identity"]
            or architecture["gene_ids"] != original["gene_ids"]
            or architecture["gene_ids"] != compiled["gene_ids"]
            or architecture["reference_ids"] != compiled["patient_ids"]
            or architecture["input_recipe_id"] != original["input_recipe_id"]
            or architecture["basis"]["dimension"] != original["config"]["probe_width"]):
        raise ValueError("envelope recipe/ordered axes/current base identities disagree")
    provenance = architecture["provenance"]
    basis_metadata = _basis_metadata(architecture["basis"]["metadata"])
    fitted_patients = original["preprocessing_metadata"].get("training_patient_ids")
    if provenance["B_patient_ids"] != fitted_patients:
        raise ValueError("envelope B ancestry must equal the actual base fitting patient axis")
    fitted_cases = original["preprocessing_metadata"].get("training_cases")
    basis_images = basis_metadata.get("B_images")
    fields = {"case_id", "patient_id", "support_ids", "image_sha256"}
    if (type(fitted_cases) is not list or not fitted_cases
            or type(basis_images) is not list or not basis_images
            or any(type(row) is not dict or not fields <= set(row) for row in fitted_cases)
            or any(type(row) is not dict or set(row) != fields for row in basis_images)):
        raise ValueError("complete B image identity inventory required")
    if any(type(row["case_id"]) is not str or not row["case_id"]
           or type(row["patient_id"]) is not str or not row["patient_id"]
           for row in fitted_cases + basis_images):
        raise ValueError("plain nonempty B case/patient identity strings required")
    fitted_images = {row["case_id"]: {key: row[key] for key in fields} for row in fitted_cases}
    declared_images = {row["case_id"]: row for row in basis_images}
    if (len(fitted_images) != len(fitted_cases) or len(declared_images) != len(basis_images)
            or declared_images != fitted_images or set(provenance["B_case_ids"]) != set(fitted_images)):
        raise ValueError("basis/provenance must retain the exact actual base B image ancestry")
    expected = {name + ".npy": _array_spec(record, "envelope prediction state")
                for name, record in architecture_state_spec(architecture).items()}
    if set(expected) != _ARRAY_NAMES:
        raise ValueError("exact coefficient and morphology-basis array inventory required")
    if (any(dtype != "float64" for _, dtype in expected.values())
            or sum(math.prod(shape) for shape, _ in expected.values()) > MAX_ELEMENTS):
        raise ValueError("bounded CPU64 envelope state required")
    return expected


def _metadata(metadata, base_metadata):
    _json_domain(metadata)
    _keys(metadata, _TOP_KEYS, "envelope deployment metadata")
    if metadata["schema"] != SCHEMA:
        raise ValueError("unsupported envelope deployment schema")
    _hash(metadata["identity"], "envelope deployment")
    if metadata["identity"] != _sha(canonical({key: value for key, value in metadata.items() if key != "identity"})):
        raise ValueError("envelope metadata identity mismatch")
    if metadata["source_pins"] != _current_sources():
        raise ValueError("exact 32-file envelope source closure pins mismatch")
    architecture = metadata["architecture"]
    if metadata["architecture_sha256"] != _sha(canonical(architecture)):
        raise ValueError("envelope architecture hash mismatch")
    expected = _expected(architecture, base_metadata)
    if architecture["source_pins"] != metadata["source_pins"]:
        raise ValueError("outer and predictor source bindings disagree")
    _identity_provenance(metadata["ancestry"])
    _keys(metadata["base"], _BASE_KEYS, "frozen base binding")
    base_record = metadata["base"]
    _keys(base_record["files"], _BASE_MEMBERS, "frozen base files")
    for name, record in base_record["files"].items():
        _keys(record, {"bytes", "sha256"}, "frozen base file")
        limit = MAX_METADATA_BYTES if name == "metadata.json" else MAX_ARCHIVE_BYTES
        _integer(record["bytes"], 1, limit, "frozen base file bytes")
        _hash(record["sha256"], "frozen base file")
    if base_record != _base_record(base_metadata, base_record["files"]):
        raise ValueError("outer/base prediction and compiled identity binding mismatch")
    _hash(metadata["prediction_identity"], "joint prediction state")
    _keys(metadata["arrays"], expected, "envelope array manifest")
    total = 0
    for name, (shape, dtype) in expected.items():
        record = metadata["arrays"][name]
        _keys(record, {"shape", "dtype", "bytes", "sha256", "data_sha256"}, "envelope array record")
        if (type(record["shape"]) is not list or any(type(axis) is not int for axis in record["shape"])
                or record["shape"] != shape or record["dtype"] != dtype):
            raise ValueError("envelope array manifest shape/dtype mismatch")
        size = _integer(record["bytes"], 1, MAX_ARCHIVE_BYTES, "envelope NPY bytes")
        data_size = math.prod(shape) * _DTYPES[dtype].itemsize
        if not data_size + 10 <= size <= data_size + MAX_HEADER_BYTES + 12:
            raise ValueError("envelope array byte/header bounds mismatch")
        _hash(record["sha256"], "envelope array")
        _hash(record["data_sha256"], "envelope array data")
        total += size
    _keys(metadata["archive"], {"name", "bytes", "sha256"}, "envelope archive")
    if metadata["archive"]["name"] != "envelope.npz":
        raise ValueError("envelope archive filename is fixed")
    if total > _integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "envelope archive bytes"):
        raise ValueError("envelope archive/member size disagreement")
    _hash(metadata["archive"]["sha256"], "envelope archive")
    return expected


def _state(arrays, metadata):
    architecture = metadata["architecture"]
    basis_record = architecture["basis"]
    basis = BasisState(arrays["basis.mean.npy"], arrays["basis.scale.npy"],
        arrays["basis.anchors.npy"], basis_record["metadata"])
    if (basis.identity != basis_record["identity"] or basis.K != basis_record["K"]
            or basis.dimension != basis_record["dimension"]):
        raise ValueError("morphology-basis metadata/payload identity mismatch")
    k, p, g = architecture["coefficients"]["shape"]
    coefficients = coefficient_array(arrays["coefficients.npy"], k, p, g, strict=True)
    if architecture["provenance"]["mode"] != "REFERENCE_ENVELOPE" and np.any(coefficients):
        raise ValueError("declared direct envelope modes require structural zero coefficients")
    if prediction_identity_from_state(architecture, coefficients, basis) != metadata["prediction_identity"]:
        raise ValueError("joint envelope coefficient/basis prediction identity mismatch")
    return basis, coefficients


def _preflight(directory):
    destination, base_directory = _inventory(directory)
    metadata = _read_json(destination / "envelope.json")
    # Frozen metadata and every base tensor/code binding are checked without a
    # backbone; the old loader will subsequently restore only its allowed head.
    base_metadata = _read_json(base_directory / "metadata.json")
    base_expected = _base._metadata(base_metadata)
    expected = _metadata(metadata, base_metadata)
    base_payloads, base_files = _base_files(base_directory)
    if metadata["base"]["files"] != base_files:
        raise ValueError("exact frozen base file byte/hash binding mismatch")
    payload = base_payloads["state.npz"]
    if (len(payload) != base_metadata["archive"]["bytes"]
            or _sha(payload) != base_metadata["archive"]["sha256"]):
        raise ValueError("frozen base archive byte/hash identity mismatch")
    base_arrays = _read_arrays(payload, base_metadata, base_expected)
    _base._preprocessing(base_arrays, base_metadata)
    _base._compiled(base_arrays, base_metadata)
    payload = _read_file(destination / "envelope.npz", MAX_ARCHIVE_BYTES)
    if len(payload) != metadata["archive"]["bytes"] or _sha(payload) != metadata["archive"]["sha256"]:
        raise ValueError("envelope archive byte/hash identity mismatch")
    basis, coefficients = _state(_read_arrays(payload, metadata, expected), metadata)
    return destination, base_directory, metadata, base_metadata, basis, coefficients


def _failure(destination, error):
    try:
        failure = canonical(dict(schema="virtualst.native_envelope.export_failure.v001",
            phase="exclusive_export", error_type=type(error).__name__, complete_predictor=False))
        with (destination / "failure.json").open("xb") as handle:
            handle.write(failure)
    except OSError:
        pass


def save_h_only(model, directory, *, ancestry=None):
    """Write a NEW exclusive joint artifact; partial failures remain unloadable."""
    if type(model) is not NativeEnvelopePredictor:
        raise TypeError("only the exact native-envelope predictor may be exported")
    ancestry = _identity_provenance(ancestry)
    architecture = _checked_architecture(model.architecture())
    sources = _current_sources()
    if architecture["source_pins"] != sources:
        raise ValueError("predictor source binding is stale")
    basis, coefficients = model.basis, model.coefficients
    prediction_identity = model.prediction_identity()
    arrays = {"coefficients.npy": coefficients, "basis.mean.npy": basis.mean,
              "basis.scale.npy": basis.scale, "basis.anchors.npy": basis.anchors}
    spec = {name + ".npy": _array_spec(record, "envelope prediction state")
            for name, record in architecture_state_spec(architecture).items()}
    if set(spec) != _ARRAY_NAMES:
        raise ValueError("exact four-array envelope state required")
    if (sum(math.prod(shape) for shape, _ in spec.values()) > MAX_ELEMENTS
            or sum(value.nbytes + MAX_HEADER_BYTES + 256 for value in arrays.values()) > MAX_ARCHIVE_BYTES):
        raise ValueError("envelope prediction state exceeds element/archive bound")
    metadata = dict(schema=SCHEMA, architecture=architecture,
        architecture_sha256=_sha(canonical(architecture)), source_pins=sources,
        base={}, ancestry=ancestry, arrays={}, archive={}, prediction_identity=prediction_identity)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(arrays):
            value = arrays[name]
            shape, dtype = spec[name]
            if (type(value) is not np.ndarray or list(value.shape) != shape
                    or value.dtype != _DTYPES[dtype] or not np.isfinite(value).all()):
                raise ValueError("finite declared CPU64 envelope array required")
            value = np.array(value, dtype=np.float64, order="C", copy=True)
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, value, version=(1, 0), allow_pickle=False)
            raw = buffer.getvalue()
            metadata["arrays"][name] = dict(shape=shape, dtype=dtype, bytes=len(raw),
                sha256=_sha(raw), data_sha256=_sha(value.tobytes(order="C")))
            archive.writestr(name, raw)
    payload = stream.getvalue()
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("encoded envelope archive exceeds byte bound")
    metadata["archive"] = dict(name="envelope.npz", bytes=len(payload), sha256=_sha(payload))
    destination = _plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    try:
        base_metadata = _base.save_h_only(model.base_model, destination / "base")
        _, files = _base_files(destination / "base")
        metadata["base"] = _base_record(base_metadata, files)
        metadata["identity"] = _sha(canonical(metadata))
        _metadata(metadata, base_metadata)
        _state(arrays, metadata)
        if (model.architecture() != architecture or model.prediction_identity() != prediction_identity
                or model.base_model.compiled_state.identity != metadata["base"]["compiled_identity"]):
            raise ValueError("joint predictor changed while preparing exclusive export")
        encoded = canonical(metadata)
        if len(encoded) > MAX_METADATA_BYTES:
            raise ValueError("encoded envelope metadata exceeds byte bound")
        with (destination / "envelope.npz").open("xb") as handle:
            handle.write(payload)
        with (destination / "envelope.json").open("xb") as handle:
            handle.write(encoded)
    except Exception as error:
        _failure(destination, error)
        raise
    return metadata


def load_h_only(directory, *, backbone_factory, device="cpu"):
    """Validate outer and frozen-base state before invoking a caller factory."""
    destination, base_directory, metadata, base_metadata, basis, coefficients = _preflight(directory)
    if not callable(backbone_factory):
        raise TypeError("explicit caller-supplied backbone factory required")

    def bound_factory(reference):
        # The frozen loader rereads the base. Keep the outer binding current at
        # the actual factory boundary as well, including possible file changes.
        _, current = _base_files(base_directory)
        if current != metadata["base"]["files"] or _current_sources() != metadata["source_pins"]:
            raise ValueError("base/source binding changed before caller factory")
        return backbone_factory(reference)

    base_model, restored = _base.load_h_only(base_directory,
        backbone_factory=bound_factory, device=device)
    if restored != base_metadata:
        raise ValueError("frozen base metadata changed after joint preflight")
    model = NativeEnvelopePredictor(base_model, basis, coefficients,
        provenance=metadata["architecture"]["provenance"])
    if (model.architecture() != metadata["architecture"]
            or model.prediction_identity() != metadata["prediction_identity"]):
        raise ValueError("restored joint envelope prediction identity mismatch")
    return model, metadata
