"""Source-bound, bounded PMRI deployment state with no fitting payload.

The immutable native_query_v001 persistence module supplies only its generic
finite-JSON, plain-path, bounded ZIP_STORED/NPY guards and encoder convention.
This module owns the v002 schema, compiled-state binding and head-only restore.
Integrity hashes are compatibility checks, not an authenticity signature.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from virtualst.native_query_v001.persistence import (
    MAX_ARCHIVE_BYTES, MAX_ELEMENTS, MAX_HEADER_BYTES, MAX_MEMBERS,
    MAX_METADATA_BYTES, _CONVENTIONAL_ENCODER, _DTYPES, _array_spec, _hash,
    _integer, _json_domain, _keys, _plain_path, _read_arrays, _read_file,
    _sha, _unique_pairs,
)

from virtualst.native_relation_v001.persistence import _source_pins as _relation_source_pins

from .contracts import CompiledRelationState, FittedPreprocessing, NativeImageEncoder, canonical, checked_ids
from .model import (
    NativeRelationModel, RelationConfig, prediction_identity_from_state,
    prediction_state_spec,
)


SCHEMA = "virtualst.native_relation.h_only.v002"
_REQUIRED_SOURCES = {"__init__.py", "contracts.py", "model.py", "preprocessing.py",
                     "relations.py", "training.py", "persistence.py"}
_TOP_KEYS = {"schema", "architecture", "architecture_sha256", "source_pins",
             "preprocessing", "adapt_late", "ancestry", "compiled", "prediction_identity",
             "arrays", "archive", "identity"}
_PP_KEYS = {"gene_ids", "metadata", "global_scale_squared", "identity"}
_COMPILED_KEYS = {"patient_ids", "gene_ids", "code_width", "model_identity", "metadata", "identity"}
_FORBIDDEN_PAYLOAD = {
    "counts", "raw_counts", "target_counts", "targetcounts", "images", "fitting_images", "fittingimages",
    "targets", "rna", "raw_rna", "moments", "raw_moments", "moment_arrays",
    "a", "v", "c", "b", "n", "optimizer", "optimizers", "teacher", "teachers",
    "callback", "callbacks", "factory", "training_state", "local_views", "context_views",
    "cache", "caches", "prefix_cache", "demonstrations", "demonstration_pairs",
    "rng", "rng_state", "random_state", "generator", "generators",
}
_IMAGE_IDENTITY_KEYS = {"local_views", "context_views", "native_weights", "token_positions", "geometry"}


def _provenance(value, *, name="ancestry", allow_none=True, fitted_metadata=False):
    if type(value) is not dict and not (allow_none and value is None):
        raise ValueError(f"{name} must be a plain JSON object")
    if fitted_metadata:
        # Fitted panel/assay identities can exceed the smaller free-ancestry bound.
        _json_domain(value)
    else:
        _json_domain(value, max_depth=8, max_items=4096)
    pending = [value]
    while pending:
        item = pending.pop()
        if type(item) is dict:
            for key, child in item.items():
                if fitted_metadata and key == "image_sha256":
                    # Preserve the frozen preprocessor's image ancestry hashes,
                    # without allowing their raw-view names to carry pixels.
                    _keys(child, _IMAGE_IDENTITY_KEYS, "fitted image identity hashes")
                    for digest in child.values():
                        _hash(digest, "fitted image identity")
                else:
                    if key.casefold() in _FORBIDDEN_PAYLOAD:
                        raise ValueError("deployment metadata contains a forbidden fitting payload key")
                    pending.append(child)
        elif type(item) is list:
            pending.extend(item)
    return json.loads(canonical(value))


def _source_pins():
    """Bind exactly seven NEW files plus the frozen sixteen-file dependency closure."""
    package = Path(__file__).absolute().parent
    names = sorted(path.relative_to(package).as_posix() for path in package.rglob("*.py"))
    if set(names) != _REQUIRED_SOURCES:
        raise ValueError("exact settled seven-file native-relation v002 source closure required")
    result = _relation_source_pins()
    frozen = {"src/virtualst/native_relation_v001/" + name for name in _REQUIRED_SOURCES}
    query = _REQUIRED_SOURCES | {"encoder.py", "losses.py"}
    query.remove("relations.py")
    frozen.update("src/virtualst/native_query_v001/" + name for name in query)
    frozen.add("src/virtualst/__init__.py")
    if set(result) != frozen:
        raise ValueError("exact frozen relation/query/root source closure required")
    for name in names:
        payload = _read_file(package / name, MAX_METADATA_BYTES)
        result["src/virtualst/native_relation_v002/" + name] = {"bytes": len(payload), "sha256": _sha(payload)}
    return result


def _expected(architecture, compiled):
    """Pure inventory/shape checks precede array or backbone construction."""
    head_spec = prediction_state_spec(architecture)
    encoder = architecture["encoder"]
    _keys(encoder, set(_CONVENTIONAL_ENCODER) | {"embedding_dim", "base_reference",
          "frozen_base_fingerprint", "selected_state_spec", "adapt_late"}, "encoder architecture")
    for key, value in _CONVENTIONAL_ENCODER.items():
        if type(encoder[key]) is not type(value) or encoder[key] != value:
            raise ValueError("unsupported image prefix/output convention")
    _integer(encoder["embedding_dim"], 1, 8192, "embedding_dim")
    if type(encoder["adapt_late"]) is not bool:
        raise ValueError("explicit image adaptation flag required")
    _hash(encoder["frozen_base_fingerprint"], "frozen base")
    if type(encoder["base_reference"]) is not dict or not encoder["base_reference"]:
        raise ValueError("explicit JSON base reference required")
    _provenance(encoder["base_reference"], name="base reference", allow_none=False)
    _provenance(architecture["preprocessing_metadata"], name="fitted preprocessing metadata",
        allow_none=False, fitted_metadata=True)
    selected = encoder["selected_state_spec"]
    if type(selected) is not dict or not selected or len(selected) > MAX_MEMBERS:
        raise ValueError("explicit bounded selected image state spec required")
    expected = {}
    for prefix, spec in (("head.", head_spec), ("image.", selected)):
        for key, record in spec.items():
            if (type(key) is not str or not key or len(key) > 110
                    or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_." for char in key)
                    or (prefix == "head." and key.startswith("encoder."))
                    or (prefix == "image." and not NativeImageEncoder._selected(key))):
                raise ValueError("undeclared prediction state name")
            expected[prefix + key + ".npy"] = _array_spec(record, "prediction state")
    _keys(compiled, _COMPILED_KEYS, "compiled state")
    patients, genes = compiled["patient_ids"], compiled["gene_ids"]
    if (type(patients) is not list or type(genes) is not list
            or any(type(value) is not str or not value or len(value) > 512 for value in patients + genes)):
        raise ValueError("compiled axes must be ordered plain JSON lists")
    if patients:
        checked_ids(patients, "reference patients")
    checked_ids(genes, "compiled genes")
    p, g = len(patients), len(genes)
    _integer(p, 0, MAX_ELEMENTS, "patient count")
    r = _integer(compiled["code_width"], 1, 4096, "code width")
    if genes != architecture["gene_ids"] or r != architecture["config"]["code_width"]:
        raise ValueError("compiled axes/code width disagree with prediction architecture")
    if architecture["config"]["mode"] == "direct":
        if patients:
            raise ValueError("direct prediction requires an empty compiled reference axis")
    else:
        fitted_patients = architecture["preprocessing_metadata"].get("training_patient_ids")
        if p < 2:
            raise ValueError("query/readout require at least two compiled reference patients")
        if type(fitted_patients) is not list or patients != fitted_patients:
            raise ValueError("compiled reference axis must equal the exact ordered fitted patient axis")
    _hash(compiled["model_identity"], "compiled model")
    _hash(compiled["identity"], "compiled state")
    _provenance(compiled["metadata"], name="compiled metadata", allow_none=False)
    expected["compiled.codes.npy"] = _array_spec({"shape": [p, g, r], "dtype": "float64"}, "compiled codes")
    expected["compiled.available.npy"] = _array_spec({"shape": [p, g], "dtype": "bool"}, "compiled availability")
    if (len(expected) > MAX_MEMBERS
            or sum(math.prod(shape) for shape, _ in expected.values()) > MAX_ELEMENTS):
        raise ValueError("deployment member/element bounds exceeded")
    return expected


def _metadata(metadata):
    _json_domain(metadata)
    _keys(metadata, _TOP_KEYS, "deployment metadata")
    if metadata["schema"] != SCHEMA or type(metadata["adapt_late"]) is not bool:
        raise ValueError("unsupported deployment schema/adaptation flag")
    _hash(metadata["identity"], "deployment")
    if metadata["identity"] != _sha(canonical({key: value for key, value in metadata.items() if key != "identity"})):
        raise ValueError("deployment metadata identity mismatch")
    if metadata["source_pins"] != _source_pins():
        raise ValueError("exact raw Python source closure pins mismatch")
    _provenance(metadata["ancestry"])
    architecture = metadata["architecture"]
    if metadata["architecture_sha256"] != _sha(canonical(architecture)):
        raise ValueError("architecture identity mismatch")
    expected = _expected(architecture, metadata["compiled"])
    _hash(metadata["prediction_identity"], "prediction state")
    if metadata["compiled"]["model_identity"] != metadata["prediction_identity"]:
        raise ValueError("compiled and prediction state identities disagree")
    if architecture["encoder"]["adapt_late"] != metadata["adapt_late"]:
        raise ValueError("encoder/predictor image adaptation flags disagree")
    pp = metadata["preprocessing"]
    _keys(pp, _PP_KEYS, "preprocessing")
    if (pp["gene_ids"] != architecture["gene_ids"]
            or pp["metadata"] != architecture["preprocessing_metadata"]
            or pp["identity"] != architecture["preprocessing_identity"]
            or pp["global_scale_squared"] != architecture["global_scale_squared"]):
        raise ValueError("preprocessing/architecture disagreement")
    _hash(pp["identity"], "preprocessing")
    _keys(metadata["arrays"], expected, "array manifest")
    total = 0
    for name, (shape, dtype) in expected.items():
        record = metadata["arrays"][name]
        _keys(record, {"shape", "dtype", "bytes", "sha256", "data_sha256"}, "array record")
        if (type(record["shape"]) is not list or any(type(axis) is not int for axis in record["shape"])
                or record["shape"] != shape or record["dtype"] != dtype):
            raise ValueError("array manifest shape/dtype mismatch")
        size = _integer(record["bytes"], 1, MAX_ARCHIVE_BYTES, "NPY bytes")
        data_size = math.prod(shape) * _DTYPES[dtype].itemsize
        if not data_size + 10 <= size <= data_size + MAX_HEADER_BYTES + 12:
            raise ValueError("array byte/header bounds mismatch")
        _hash(record["sha256"], "array")
        _hash(record["data_sha256"], "array data")
        total += size
    _keys(metadata["archive"], {"name", "bytes", "sha256"}, "archive")
    if metadata["archive"]["name"] != "state.npz":
        raise ValueError("archive filename is fixed")
    if total > _integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "archive bytes"):
        raise ValueError("archive/member size disagreement")
    _hash(metadata["archive"]["sha256"], "archive")
    return expected


def _preprocessing(arrays, metadata):
    pp = metadata["preprocessing"]
    state = {key: torch.from_numpy(arrays["head." + key + ".npy"])
             for key in ("group_index", "scales", "initial_means")}
    preprocessing = FittedPreprocessing.from_state(pp["gene_ids"], state,
        global_scale_squared=pp["global_scale_squared"], metadata=pp["metadata"])
    if not torch.equal(preprocessing.group_index, torch.arange(len(preprocessing.gene_ids), dtype=torch.int64)):
        raise ValueError("relation preprocessing requires unused singleton compatibility indices")
    if preprocessing.identity != pp["identity"]:
        raise ValueError("fitted preprocessing payload identity mismatch")
    return preprocessing


def _compiled(arrays, metadata):
    """Validate code payload, availability and exact weight binding before factory."""
    record = metadata["compiled"]
    state = CompiledRelationState(record["patient_ids"], record["gene_ids"],
        torch.from_numpy(arrays["compiled.codes.npy"]),
        torch.from_numpy(arrays["compiled.available.npy"]), record["model_identity"], record["metadata"])
    heads = {name[5:-4]: torch.from_numpy(value) for name, value in arrays.items() if name.startswith("head.")}
    selected = {name[6:-4]: torch.from_numpy(value) for name, value in arrays.items() if name.startswith("image.")}
    if prediction_identity_from_state(metadata["architecture"], heads, selected) != state.model_identity:
        raise ValueError("compiled code/model weight binding mismatch")
    if state.identity != record["identity"]:
        raise ValueError("compiled state payload identity mismatch")
    return state


def save_h_only(model, directory, *, ancestry=None):
    """Export a complete joint predictor into a NEW directory; retain partial writes."""
    if type(model) is not NativeRelationModel or type(model.encoder) is not NativeImageEncoder:
        raise TypeError("only the exact native-relation deployment model/encoder may be exported")
    compiled = model.compiled_state
    if type(compiled) is not CompiledRelationState:
        raise ValueError("a complete installed compiled relation state is required")
    architecture, preprocessing = model.architecture(), model.preprocessing
    metadata = dict(schema=SCHEMA, architecture=architecture,
        architecture_sha256=_sha(canonical(architecture)), source_pins=_source_pins(),
        preprocessing=dict(gene_ids=list(preprocessing.gene_ids), metadata=preprocessing.metadata,
            global_scale_squared=preprocessing.global_scale_squared, identity=preprocessing.identity),
        adapt_late=model.encoder.adapt_late, ancestry=_provenance(ancestry),
        compiled=dict(patient_ids=list(compiled.patient_ids), gene_ids=list(compiled.gene_ids),
            code_width=compiled.codes.shape[2], model_identity=compiled.model_identity,
            metadata=_provenance(compiled.metadata, name="compiled metadata", allow_none=False), identity=compiled.identity),
        prediction_identity=compiled.model_identity, arrays={}, archive={})
    expected = _expected(architecture, metadata["compiled"])
    state = {"head." + key + ".npy": value for key, value in model.state_dict().items() if not key.startswith("encoder.")}
    state.update({"image." + key + ".npy": value for key, value in model.encoder.selected_state_dict().items()})
    state.update({"compiled.codes.npy": compiled.codes, "compiled.available.npy": compiled.available})
    if set(state) != set(expected):
        raise ValueError("model contains missing or undeclared prediction tensor state")
    if sum(value.numel() * value.element_size() + MAX_HEADER_BYTES + 256 for value in state.values()) > MAX_ARCHIVE_BYTES:
        raise ValueError("deployment state exceeds archive byte bound")
    stream, arrays = io.BytesIO(), {}
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(state):
            tensor, (shape, dtype) = state[name], expected[name]
            if (not isinstance(tensor, torch.Tensor) or list(tensor.shape) != shape
                    or str(tensor.dtype).removeprefix("torch.") != dtype):
                raise ValueError("deployment tensor shape/dtype mismatch")
            array = tensor.detach().cpu().contiguous().clone().numpy()
            if not np.isfinite(array).all():
                raise ValueError("deployment arrays must be finite")
            arrays[name] = array
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
            payload = buffer.getvalue()
            metadata["arrays"][name] = dict(shape=shape, dtype=dtype, bytes=len(payload),
                sha256=_sha(payload), data_sha256=_sha(array.tobytes(order="C")))
            archive.writestr(name, payload)
    payload = stream.getvalue()
    metadata["archive"] = dict(name="state.npz", bytes=len(payload), sha256=_sha(payload))
    metadata["identity"] = _sha(canonical(metadata))
    _metadata(metadata)
    _preprocessing(arrays, metadata)
    _compiled(arrays, metadata)
    if model.compiled_state.identity != compiled.identity:
        raise ValueError("installed prediction state changed while preparing export")
    encoded = canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES or len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("encoded deployment byte bounds exceeded")
    destination = _plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    try:
        with (destination / "state.npz").open("xb") as handle:
            handle.write(payload)
        with (destination / "metadata.json").open("xb") as handle:
            handle.write(encoded)
    except Exception as error:
        # A failed exclusive output remains inspectable and is never loadable.
        try:
            failure = canonical(dict(schema="virtualst.native_relation.export_failure.v1",
                phase="exclusive_write", error_type=type(error).__name__, complete_predictor=False))
            with (destination / "failure.json").open("xb") as handle:
                handle.write(failure)
        except OSError:
            pass
        raise
    return metadata


def load_h_only(directory, *, backbone_factory, device="cpu"):
    """Preflight every state tensor and code binding before caller factory execution."""
    destination = _plain_path(directory, directory=True)
    if set(item.name for item in destination.iterdir()) != {"metadata.json", "state.npz"}:
        raise ValueError("deployment directory requires exactly metadata.json and state.npz")
    encoded = _read_file(destination / "metadata.json", MAX_METADATA_BYTES)
    try:
        metadata = json.loads(encoded, object_pairs_hook=_unique_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid bounded UTF-8 JSON") from error
    expected = _metadata(metadata)
    payload = _read_file(destination / "state.npz", MAX_ARCHIVE_BYTES)
    if len(payload) != metadata["archive"]["bytes"] or _sha(payload) != metadata["archive"]["sha256"]:
        raise ValueError("archive byte/hash identity mismatch")
    arrays = _read_arrays(payload, metadata, expected)
    preprocessing, compiled = _preprocessing(arrays, metadata), _compiled(arrays, metadata)
    if not callable(backbone_factory):
        raise TypeError("explicit caller-supplied backbone factory required")
    target_device = torch.device(device)
    if target_device.type not in ("cpu", "cuda"):
        raise ValueError("native relation deployment supports CPU or CUDA")
    architecture = metadata["architecture"]
    declared_encoder = architecture["encoder"]
    backbone = backbone_factory(json.loads(canonical(declared_encoder["base_reference"])))
    encoder = NativeImageEncoder(backbone, base_reference=declared_encoder["base_reference"],
        adapt_late=metadata["adapt_late"], device=target_device)
    if encoder.architecture() != declared_encoder:
        raise ValueError("caller base/frozen prefix or selected image architecture mismatch")
    encoder.load_selected_state_dict({name[6:-4]: torch.from_numpy(value)
        for name, value in arrays.items() if name.startswith("image.")})
    model = NativeRelationModel(encoder, preprocessing, config=RelationConfig(**architecture["config"]))
    current = {name: value for name, value in model.state_dict().items() if not name.startswith("encoder.")}
    head = {name[5:-4]: torch.from_numpy(value).to(target_device)
            for name, value in arrays.items() if name.startswith("head.")}
    if set(head) != set(current):
        raise ValueError("constructed head differs from the validated state spec")
    for name, target in current.items():
        value = head[name]
        if value.shape != target.shape or value.dtype != target.dtype or value.device != target.device:
            raise ValueError("constructed head differs from the validated shape/dtype/device")
    # Never load a whole state_dict: equal-value frozen copies invalidate its
    # version-bound prefix. Only the selected tail and validated head are copied.
    with torch.no_grad():
        for name in sorted(current):
            current[name].copy_(head[name])
    if model.architecture() != architecture or model.prediction_identity() != compiled.model_identity:
        raise ValueError("restored prediction architecture/state identity mismatch")
    model.install_codes(compiled)
    model.eval()
    return model, metadata
