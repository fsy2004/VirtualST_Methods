"""Bounded, non-executable H-only deployment state.

The declared H basis is an input contract.  This format never saves a trainer,
variational posterior, optimizer, RNA target, or arbitrary preprocessing callback.
Source pins are compatibility/integrity checks, not an authenticity signature.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import zipfile

import numpy as np
import torch

from .model import FusionModel
from .reference import ReferenceBank


SCHEMA = "virtualst.fused_native_h_only.v001"
SOURCE_FILES = ("__init__.py", "contracts.py", "reference.py", "model.py",
                "joint.py", "training.py", "persistence.py")
MAX_METADATA_BYTES = 2 * 1024**2
MAX_ARCHIVE_BYTES = 256 * 1024**2
MAX_MEMBERS = 256
MAX_HEADER_BYTES = 16 * 1024
MAX_ELEMENTS = 32_000_000
_QUALITY = ["max_cosine", "normalized_entropy"]
_CONVENTIONS = {
    "features": "declared_shared_H_basis_recipe_no_query_RNA",
    "support": "fixed_nonnegative_COO_W_row_mass_positive",
    "output": "native_observed_gene_expression_mean_W_times_atomic_m",
    "preprocessing": "caller_supplies_declared_H_basis_or_reconstructs_lawful_transform_separately",
}
_DTYPES = {"float32": np.dtype("<f4"), "float64": np.dtype("<f8"),
           "bool": np.dtype("bool"), "int64": np.dtype("<i8")}
_TOP_KEYS = {"schema", "config", "config_sha256", "bank", "flags",
             "expected_feature_identity", "conventions", "source_pins", "ancestry",
             "arrays", "archive"}
_BANK_KEYS = {"schema", "epsilon", "gene_ids", "patient_ids", "case_ids",
              "support_ids", "feature_identities", "fitted_case_ids", "fitted_patient_ids",
              "normalization", "patient_exclusion", "support_convention", "storage_limits",
              "tensors", "identity"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"{name} has missing or undeclared keys")


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} outside bounded integer domain")
    return value


def _identifier(value, name):
    if (type(value) is not str or not value or value.strip() != value
            or len(value) > 512 or any(ord(c) < 32 for c in value)):
        raise ValueError(f"invalid {name}")
    return value


def _ids(value, name, maximum, unique=True):
    if type(value) is not list or not value or len(value) > maximum:
        raise ValueError(f"invalid bounded {name}")
    for item in value:
        _identifier(item, name)
    if unique and len(set(value)) != len(value):
        raise ValueError(f"duplicate {name}")
    return value


def _shape(actual, expected):
    return type(actual) is list and all(type(value) is int for value in actual) and actual == expected


def _json_domain(value, *, max_depth=12, max_items=200_000, max_string=8192):
    pending, count = [(value, 0)], 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if count > max_items or depth > max_depth:
            raise ValueError("JSON exceeds depth/item bounds")
        if item is None or type(item) is bool:
            continue
        if type(item) is str:
            if len(item) > max_string:
                raise ValueError("JSON string exceeds bound")
        elif type(item) is int:
            if not -(2**63) <= item < 2**63:
                raise ValueError("JSON integer exceeds bound")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("JSON must be finite")
        elif type(item) is list:
            pending.extend((child, depth + 1) for child in item)
        elif type(item) is dict and all(type(key) is str for key in item):
            pending.extend((child, depth + 1) for pair in item.items() for child in pair)
        else:
            raise ValueError("only finite, bounded plain JSON is supported")


def _ancestry(value):
    if value is not None and type(value) is not dict:
        raise ValueError("ancestry must be a plain JSON object or None")
    _json_domain(value, max_depth=8, max_items=4096)


def _plain_path(value, *, directory=False):
    path = Path(value).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or (part.exists() and getattr(part.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("symlink/reparse paths are forbidden")
    if path.exists():
        mode = path.lstat().st_mode
        if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
            raise ValueError("path is not a plain directory/file")
    return path


def _read_file(path, limit):
    path = _plain_path(path)
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > limit or not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("file exceeds size bound or is not regular")
        data = handle.read(limit + 1)
    if len(data) != size or len(data) > limit:
        raise ValueError("file changed or exceeded size bound")
    return data


def _source_pins():
    root = Path(__file__).absolute().parent
    result = {}
    for name in SOURCE_FILES:
        payload = _read_file(root / name, 2 * 1024**2)
        result[name] = {"bytes": len(payload), "sha256": _sha(payload)}
    return result


def _config_shapes(config):
    _keys(config, {"input_dim", "gene_ids", "hidden", "shared_rank", "latent_dim",
                   "seed", "loading_cap", "loading_init", "reference_cap", "dtype",
                   "reference_quality_features"}, "config")
    d = _integer(config["input_dim"], 1, 8192, "input_dim")
    h = _integer(config["hidden"], 1, 1024, "hidden")
    r = _integer(config["shared_rank"], 1, 256, "shared_rank")
    q = _integer(config["latent_dim"], 1, 32, "latent_dim")
    g = len(_ids(config["gene_ids"], "gene_ids", 4096))
    _integer(config["seed"], 0, 2**63 - 1, "seed")
    for name, zero in (("loading_cap", False), ("loading_init", True), ("reference_cap", True)):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
            raise ValueError(f"invalid {name}")
    if config["dtype"] not in ("float32", "float64") or config["reference_quality_features"] != _QUALITY:
        raise ValueError("unsupported model dtype/reference quality contract")
    shapes = {
        "shared_mean_factor": [r, g], "mean_bias": [g], "residual_logit": [g],
        "reference_mean_weight": [g], "reference_mean_bias": [g],
        "reference_loading_weight": [g, q], "reference_loading_bias": [g, q],
        "image_adapter.weight": [h, d], "image_adapter.bias": [h],
        "shared_programs.weight": [r, h], "shared_programs.bias": [r],
        "gene_residual.weight": [g, h], "gene_residual.bias": [g],
        "key_projection.weight": [h, d], "reference_gate.weight": [1, h + 2],
        "reference_gate.bias": [1], "loading_head.weight": [g * q, h],
        "loading_head.bias": [g * q],
    }
    if sum(math.prod(shape) for shape in shapes.values()) > MAX_ELEMENTS:
        raise ValueError("model exceeds element bound")
    return {f"model.{key}.npy": (shape, config["dtype"]) for key, shape in shapes.items()}


def _bank_shapes(bank, config, expected_identity):
    _keys(bank, _BANK_KEYS, "bank")
    if (bank["schema"] != "virtualst.fused_native_reference_bank.v001"
            or bank["normalization"] != "patient_equal_observed_mean_native_count_per_support_mass_then_ratio_minus_one"
            or bank["patient_exclusion"] != "refit_scale_and_values_using_only_other_patient_groups"
            or bank["support_convention"] != _CONVENTIONS["support"]
            or bank["storage_limits"] != {"max_patients": 64, "max_excluded_elements": 20_000_000}):
        raise ValueError("unsupported bank conventions")
    if type(bank["epsilon"]) not in (int, float) or not math.isfinite(bank["epsilon"]) or bank["epsilon"] <= 0:
        raise ValueError("invalid bank epsilon")
    if bank["gene_ids"] != config["gene_ids"]:
        raise ValueError("bank/model ordered genes mismatch")
    patients = _ids(bank["patient_ids"], "patient_ids", 200_000, False)
    n, g = len(patients), len(config["gene_ids"])
    cases = _ids(bank["case_ids"], "case_ids", n, False)
    supports = _ids(bank["support_ids"], "support_ids", n, False)
    if len(cases) != n or len(supports) != n or len(set(zip(cases, supports))) != n:
        raise ValueError("bank row identities mismatch")
    fit_p = _ids(bank["fitted_patient_ids"], "fitted_patient_ids", 64)
    fit_c = _ids(bank["fitted_case_ids"], "fitted_case_ids", n)
    if set(fit_p) != set(patients) or set(fit_c) != set(cases):
        raise ValueError("bank fitting boundary mismatch")
    association = {}
    for case, patient in zip(cases, patients):
        if case in association and association[case] != patient:
            raise ValueError("case belongs to multiple patients")
        association[case] = patient
    basis = _ids(bank["feature_identities"], "feature_identities", 1)
    if expected_identity is not None and basis != [expected_identity]:
        raise ValueError("bank/model declared feature basis mismatch")
    shapes = {"base_keys": [n, config["input_dim"]], "values": [n, g],
              "value_mask": [n, g], "gene_scale": [g]}
    excluded_elements = 0
    for index, patient in enumerate(fit_p):
        rows = n - patients.count(patient)
        shapes[f"excluded_{index:04d}_values"] = [rows, g]
        shapes[f"excluded_{index:04d}_gene_scale"] = [g]
        excluded_elements += rows * g + g
    if excluded_elements > 20_000_000:
        raise ValueError("bank excluded transform element bound exceeded")
    _keys(bank["tensors"], shapes, "bank tensor digests")
    result = {}
    if type(bank["tensors"]["values"]) is not dict:
        raise ValueError("invalid bank tensor digest")
    molecular_dtype = bank["tensors"]["values"].get("dtype")
    for key, shape in shapes.items():
        record = bank["tensors"][key]
        _keys(record, {"shape", "dtype", "sha256"}, "bank tensor digest")
        dtype = record["dtype"]
        if (not _shape(record["shape"], shape) or dtype not in ("float32", "float64", "bool")
                or (key == "value_mask" and dtype != "bool")
                or (key != "value_mask" and dtype == "bool")
                or (key not in ("base_keys", "value_mask") and dtype != molecular_dtype)):
            raise ValueError("bank tensor shape/dtype mismatch")
        result[f"bank.{key}.npy"] = (shape, dtype)
    body = {key: value for key, value in bank.items() if key != "identity"}
    if bank["identity"] != _sha(_canonical(body)):
        raise ValueError("bank metadata identity mismatch")
    return result


def _metadata(metadata):
    _json_domain(metadata)
    _keys(metadata, _TOP_KEYS, "metadata")
    if metadata["schema"] != SCHEMA or metadata["conventions"] != _CONVENTIONS:
        raise ValueError("unsupported deployment schema/conventions")
    _keys(metadata["flags"], {"reference_enabled", "joint_training_enabled"}, "flags")
    if any(type(value) is not bool for value in metadata["flags"].values()):
        raise ValueError("saved flags must be strict booleans")
    identity = metadata["expected_feature_identity"]
    _identifier(identity, "expected_feature_identity")
    _ancestry(metadata["ancestry"])
    if metadata["source_pins"] != _source_pins():
        raise ValueError("exact fixed package source pins mismatch")
    if metadata["config_sha256"] != _sha(_canonical(metadata["config"])):
        raise ValueError("config hash mismatch")
    expected = _config_shapes(metadata["config"])
    expected.update(_bank_shapes(metadata["bank"], metadata["config"], identity))
    if len(expected) > MAX_MEMBERS or sum(math.prod(shape) for shape, _ in expected.values()) > MAX_ELEMENTS:
        raise ValueError("deployment state exceeds member/element bounds")
    _keys(metadata["arrays"], expected, "array manifest")
    total_bytes = 0
    for member, (shape, dtype) in expected.items():
        record = metadata["arrays"][member]
        _keys(record, {"shape", "dtype", "bytes", "sha256", "data_sha256"}, "array record")
        if not _shape(record["shape"], shape) or record["dtype"] != dtype:
            raise ValueError("array manifest shape/dtype mismatch")
        size = _integer(record["bytes"], 1, MAX_ARCHIVE_BYTES, "array bytes")
        payload_size = math.prod(shape) * _DTYPES[dtype].itemsize
        if not payload_size + 10 <= size <= payload_size + MAX_HEADER_BYTES + 12:
            raise ValueError("array byte count/header bound mismatch")
        for name in ("sha256", "data_sha256"):
            value = record[name]
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid array hash")
        if member.startswith("bank.") and record["data_sha256"] != metadata["bank"]["tensors"][member[5:-4]]["sha256"]:
            raise ValueError("bank/manifest data hash mismatch")
        total_bytes += size
    _keys(metadata["archive"], {"name", "bytes", "sha256"}, "archive")
    if metadata["archive"]["name"] != "state.npz":
        raise ValueError("archive name is fixed")
    archive_bytes = _integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "archive bytes")
    if total_bytes > archive_bytes:
        raise ValueError("archive/member byte bound mismatch")
    return expected


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON keys")
        result[key] = value
    return result


def _zip_preflight(payload, expected):
    """Bound/scan ZIP directory before ZipFile can allocate its entry objects."""
    if len(payload) < 22:
        raise ValueError("truncated ZIP")
    end = struct.unpack_from("<4s4H2LH", payload, len(payload) - 22)
    signature, disk, directory_disk, disk_count, count, size, offset, comment = end
    if (signature != b"PK\x05\x06" or disk or directory_disk or comment
            or disk_count != count or count != len(expected) or count > MAX_MEMBERS
            or size > MAX_MEMBERS * (46 + 128) or offset + size != len(payload) - 22):
        raise ValueError("unsupported ZIP64/multidisk/trailing/comment/directory bounds")
    cursor, local_cursor, names = offset, 0, set()
    for _ in range(count):
        if cursor + 46 > offset + size:
            raise ValueError("truncated ZIP central directory")
        header = struct.unpack_from("<4s6H3L5H2L", payload, cursor)
        sig, _, needed, flags, method, _, _, crc, compressed, uncompressed, length, extra, note, start_disk, _, attrs, local = header
        if (sig != b"PK\x01\x02" or needed > 20 or flags or method != zipfile.ZIP_STORED
                or not 1 <= length <= 128 or extra or note or start_disk
                or compressed != uncompressed or stat.S_ISLNK(attrs >> 16)
                or cursor + 46 + length > offset + size or local != local_cursor):
            raise ValueError("unsupported ZIP central member")
        name_bytes = payload[cursor + 46:cursor + 46 + length]
        try:
            name = name_bytes.decode("ascii")
        except UnicodeError as error:
            raise ValueError("non-ASCII ZIP member") from error
        if name not in expected or name in names or local + 30 > offset:
            raise ValueError("extra/duplicate/path-traversal ZIP member")
        names.add(name)
        local_header = struct.unpack_from("<4s5H3L2H", payload, local)
        if (local_header != (b"PK\x03\x04", needed, flags, method, header[5], header[6],
                             crc, compressed, uncompressed, length, 0)
                or payload[local + 30:local + 30 + length] != name_bytes):
            raise ValueError("ZIP local/central header mismatch or local extras")
        local_cursor = local + 30 + length + compressed
        if local_cursor > offset:
            raise ValueError("ZIP local member exceeds data boundary")
        cursor += 46 + length
    if cursor != offset + size or local_cursor != offset or names != set(expected):
        raise ValueError("ZIP central directory count/size mismatch")


def _read_arrays(archive_bytes, metadata, expected):
    """Inspect every member/header first; only then allocate array payloads."""
    _zip_preflight(archive_bytes, expected)
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as archive:
        if archive.comment:
            raise ValueError("ZIP archive comments are unsupported")
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(members) > MAX_MEMBERS or len(set(names)) != len(names) or set(names) != set(expected):
            raise ValueError("missing/extra/duplicate ZIP members")
        offsets = {}
        for member in members:
            if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits != 0
                    or member.is_dir() or member.file_size != member.compress_size
                    or member.extra or member.comment
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError("unsupported compressed/encrypted/symlink ZIP member")
            record = metadata["arrays"][member.filename]
            if member.file_size != record["bytes"]:
                raise ValueError("ZIP member size mismatch")
            with archive.open(member, "r") as handle:
                version = np.lib.format.read_magic(handle)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError("only NPY versions 1 and 2 are supported")
                length_size = 2 if version == (1, 0) else 4
                length_bytes = handle.read(length_size)
                if len(length_bytes) != length_size or int.from_bytes(length_bytes, "little") > MAX_HEADER_BYTES:
                    raise ValueError("NPY header exceeds bound")
                handle.seek(8)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle, max_header_size=MAX_HEADER_BYTES)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle, max_header_size=MAX_HEADER_BYTES)
                offset = handle.tell()
            target_shape, target_dtype = expected[member.filename]
            if (fortran or dtype.hasobject or dtype != _DTYPES[target_dtype]
                    or dtype.str not in ("<f4", "<f8", "|b1", "<i8")
                    or any(type(axis) is not int for axis in shape)
                    or tuple(shape) != tuple(target_shape) or offset > MAX_HEADER_BYTES + 12
                    or offset + math.prod(shape) * dtype.itemsize != member.file_size):
                raise ValueError("NPY header shape/dtype/order/size mismatch")
            offsets[member.filename] = offset
        result = {}
        for member in members:
            payload = archive.read(member)
            record = metadata["arrays"][member.filename]
            raw = memoryview(payload)[offsets[member.filename]:]
            if _sha(payload) != record["sha256"] or _sha(raw) != record["data_sha256"]:
                raise ValueError("array payload hash mismatch")
            shape, dtype = expected[member.filename]
            array = np.frombuffer(raw, dtype=_DTYPES[dtype]).reshape(shape)
            if not np.isfinite(array).all():
                raise ValueError("deployment arrays must be finite")
            result[member.filename] = array.copy()
    return result


def _bank_values(arrays, bank):
    values, mask, scale = (arrays[f"bank.{key}.npy"] for key in ("values", "value_mask", "gene_scale"))
    if np.any(scale <= 0) or np.any(values[~mask] != 0):
        raise ValueError("invalid bank scale/missing values")
    patients = np.asarray(bank["patient_ids"])
    for index, patient in enumerate(bank["fitted_patient_ids"]):
        val = arrays[f"bank.excluded_{index:04d}_values.npy"]
        sc = arrays[f"bank.excluded_{index:04d}_gene_scale.npy"]
        if np.any(sc <= 0) or np.any(val[~mask[patients != patient]] != 0):
            raise ValueError("invalid patient-excluded bank values")


def save_h_only(model, bank, directory, *, ancestry=None):
    """Write a NEW exclusive directory, leaving any failed partial export intact."""
    if type(model) is not FusionModel or type(bank) is not ReferenceBank:
        raise TypeError("only exact FusionModel/ReferenceBank deployment objects are supported")
    _ancestry(ancestry)
    config = model.config()
    _identifier(model.expected_feature_identity, "expected_feature_identity")
    bank_metadata = bank.metadata()
    metadata = {
        "schema": SCHEMA, "config": config, "config_sha256": _sha(_canonical(config)),
        "bank": bank_metadata,
        "flags": {"reference_enabled": model.reference_enabled,
                  "joint_training_enabled": model.joint_training_enabled},
        "expected_feature_identity": model.expected_feature_identity,
        "conventions": dict(_CONVENTIONS), "source_pins": _source_pins(),
        "ancestry": ancestry, "arrays": {}, "archive": {"name": "state.npz", "bytes": 1, "sha256": ""},
    }
    expected = _config_shapes(config)
    expected.update(_bank_shapes(bank_metadata, config, model.expected_feature_identity))
    if len(expected) > MAX_MEMBERS or sum(math.prod(shape) for shape, _ in expected.values()) > MAX_ELEMENTS:
        raise ValueError("deployment state exceeds member/element bounds")
    state = {f"model.{key}.npy": value for key, value in model.state_dict().items()}
    state.update({f"bank.{key}.npy": value for key, value in bank.state_dict().items()})
    if set(state) != set(expected):
        raise ValueError("model/bank contains undeclared tensor state")
    predicted_bytes = 0
    for name, tensor in state.items():
        shape, dtype = expected[name]
        if list(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError("deployment tensor shape/dtype mismatch")
        predicted_bytes += tensor.numel() * tensor.element_size() + MAX_HEADER_BYTES + 256
    if predicted_bytes > MAX_ARCHIVE_BYTES:
        raise ValueError("deployment exceeds archive byte bound")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(state):
            array = state[name].detach().cpu().contiguous().numpy()
            if not np.isfinite(array).all():
                raise ValueError("deployment arrays must be finite")
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
            payload = buffer.getvalue()
            metadata["arrays"][name] = {"shape": list(array.shape), "dtype": expected[name][1],
                                        "bytes": len(payload), "sha256": _sha(payload),
                                        "data_sha256": _sha(array.tobytes(order="C"))}
            archive.writestr(name, payload)
    payload = stream.getvalue()
    metadata["archive"] = {"name": "state.npz", "bytes": len(payload), "sha256": _sha(payload)}
    _metadata(metadata)
    encoded = _canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds byte bound")
    destination = _plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    with (destination / "state.npz").open("xb") as handle:
        handle.write(payload)
    with (destination / "metadata.json").open("xb") as handle:
        handle.write(encoded)
    return metadata


def load_h_only(directory, *, device="cpu", dtype=None):
    """Validate the complete artifact before constructing bank/model deployment state."""
    destination = _plain_path(directory, directory=True)
    if set(item.name for item in destination.iterdir()) != {"metadata.json", "state.npz"}:
        raise ValueError("deployment directory must contain exactly metadata.json and state.npz")
    encoded = _read_file(destination / "metadata.json", MAX_METADATA_BYTES)
    try:
        metadata = json.loads(encoded, object_pairs_hook=_unique_pairs,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid bounded UTF-8 JSON") from error
    expected = _metadata(metadata)
    payload = _read_file(destination / "state.npz", MAX_ARCHIVE_BYTES)
    if len(payload) != metadata["archive"]["bytes"] or _sha(payload) != metadata["archive"]["sha256"]:
        raise ValueError("archive bytes/hash mismatch")
    arrays = _read_arrays(payload, metadata, expected)
    _bank_values(arrays, metadata["bank"])
    if isinstance(dtype, str):
        dtype = {"float32": torch.float32, "float64": torch.float64}.get(dtype, "unsupported")
    if dtype is not None and dtype not in (torch.float32, torch.float64):
        raise ValueError("optional model dtype must be float32/float64")
    target_device = torch.device(device)
    # Retain original bank dtypes through ReferenceBank's content identity check.
    bank_state = {name[5:-4]: torch.from_numpy(value).to(device=target_device)
                  for name, value in arrays.items() if name.startswith("bank.")}
    bank = ReferenceBank.from_state(metadata["bank"], bank_state)
    model = FusionModel(**metadata["config"])
    model.load_state_dict({name[6:-4]: torch.from_numpy(value)
                           for name, value in arrays.items() if name.startswith("model.")}, strict=True)
    model.to(device=target_device, dtype=dtype)
    if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError("model state cannot be represented in requested dtype")
    model.reference_enabled = metadata["flags"]["reference_enabled"]
    model.joint_training_enabled = metadata["flags"]["joint_training_enabled"]
    model.expected_feature_identity = metadata["expected_feature_identity"]
    model.eval()
    return model, bank, metadata
