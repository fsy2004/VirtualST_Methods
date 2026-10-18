"""Bounded JSON/NPZ_STORED deployment state for native molecular queries.

Only the selected image tail and the new prediction head are numeric deployment
state. The caller resolves the declared lawful frozen base. No checkpoint loader,
pickle, executable factory reference, optimizer, targets or cache is serialized.
Hashes check compatibility/integrity and are not an authenticity signature.

The ZIP/NPY preflight follows the inspected fused_native_v001 parser, implemented
locally so this package has no executable dependency on a historical learner.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import stat
import struct
from hashlib import sha256
import zipfile

import numpy as np
import torch

from .contracts import FittedPreprocessing, canonical
from .encoder import NativeImageEncoder
from .model import NativeQueryModel, QueryConfig, prediction_state_spec


SCHEMA = "virtualst.native_query.h_only.v001"
MAX_METADATA_BYTES = 16 * 1024**2
MAX_ARCHIVE_BYTES = 512 * 1024**2
MAX_MEMBERS = 1024
MAX_ELEMENTS = 96_000_000
MAX_HEADER_BYTES = 16 * 1024
_DTYPES = {"float32": np.dtype("<f4"), "float64": np.dtype("<f8"),
           "int64": np.dtype("<i8"), "bool": np.dtype("bool")}
_REQUIRED_SOURCES = {"__init__.py", "contracts.py", "encoder.py", "model.py",
                     "preprocessing.py", "losses.py", "training.py", "persistence.py"}
_TOP_KEYS = {"schema", "architecture", "architecture_sha256", "source_pins",
             "preprocessing", "adapt_late", "ancestry", "arrays", "archive", "identity"}
_PP_KEYS = {"gene_ids", "metadata", "global_scale_squared", "identity"}
_CONVENTIONAL_ENCODER = {
    "schema": "virtualst.native_query.encoder.v001", "blocks": 12,
    "prefix_tokens": 1, "spatial_tokens": 196, "image_dtype": "float32",
    "selected_prefixes": ["blocks.11.", "norm."],
    "prefix_boundary": "complete197_tokens_before_backbone_block11",
    "context": "frozen prefix before block11; new context module trains separately",
    "input_shape": [3, 224, 224], "backbone_eval": True,
    "actual_base_loading": "caller factory responsibility; no loader called by encoder",
}
_FORBIDDEN_PROVENANCE = {"counts", "images", "targets", "optimizer", "optimizers",
                         "teacher", "teachers", "callback", "callbacks", "training_state",
                         "local_views", "context_views", "prefix_cache"}


def _sha(payload):
    return sha256(payload).hexdigest()


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"{name} has missing or undeclared keys")


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} outside bounded integer domain")
    return value


def _hash(value, name):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"invalid {name} SHA256")
    return value


def _json_domain(value, *, max_depth=24, max_items=600_000):
    pending, count = [(value, 0)], 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if count > max_items or depth > max_depth:
            raise ValueError("JSON exceeds depth/item bounds")
        if item is None or type(item) is bool:
            continue
        if type(item) is str:
            if len(item) > 8192:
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
            raise ValueError("only finite bounded plain JSON is supported")


def _provenance(value):
    if value is not None and type(value) is not dict:
        raise ValueError("ancestry must be a plain JSON object or None")
    _json_domain(value, max_depth=8, max_items=4096)
    pending = [value]
    while pending:
        item = pending.pop()
        if type(item) is dict:
            if any(key.casefold() in _FORBIDDEN_PROVENANCE for key in item):
                raise ValueError("deployment ancestry may contain identities, not training payloads")
            pending.extend(item.values())
        elif type(item) is list:
            pending.extend(item)
    return json.loads(canonical(value))


def _plain_path(value, *, directory=False):
    path = Path(value).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or (part.exists() and getattr(part.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("symlink/reparse paths are forbidden")
    if path.exists() and not (stat.S_ISDIR(path.lstat().st_mode) if directory
                              else stat.S_ISREG(path.lstat().st_mode)):
        raise ValueError("path is not a plain directory/file")
    return path


def _read_file(path, limit):
    path = _plain_path(path)
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if info.st_size > limit or not stat.S_ISREG(info.st_mode):
            raise ValueError("file exceeds size bound or is not regular")
        data = handle.read(limit + 1)
    if len(data) != info.st_size or len(data) > limit:
        raise ValueError("file changed or exceeded size bound")
    return data


def _source_pins():
    """Bind raw bytes of the complete new Python package and its package root."""
    package = Path(__file__).absolute().parent
    names = sorted(path.relative_to(package).as_posix() for path in package.rglob("*.py"))
    if not _REQUIRED_SOURCES <= set(names) or len(names) > 64:
        raise ValueError("complete settled native-query Python source closure required")
    result = {}
    for name in names:
        payload = _read_file(package / name, MAX_METADATA_BYTES)
        result["src/virtualst/native_query_v001/" + name] = {"bytes": len(payload), "sha256": _sha(payload)}
    payload = _read_file(package.parent / "__init__.py", MAX_METADATA_BYTES)
    result["src/virtualst/__init__.py"] = {"bytes": len(payload), "sha256": _sha(payload)}
    return result


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON keys")
        result[key] = value
    return result


def _array_spec(value, name):
    _keys(value, {"shape", "dtype"}, name)
    shape, dtype = value["shape"], value["dtype"]
    if (type(shape) is not list or len(shape) > 8
            or any(type(axis) is not int or not 0 <= axis <= MAX_ELEMENTS for axis in shape)
            or math.prod(shape) > MAX_ELEMENTS or type(dtype) is not str or dtype not in _DTYPES):
        raise ValueError(f"invalid bounded {name} shape/dtype")
    return shape, dtype


def _expected(architecture):
    """A shape-only model contract executes no backbone or predictor constructor."""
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
    if metadata["architecture_sha256"] != _sha(canonical(metadata["architecture"])):
        raise ValueError("architecture identity mismatch")
    expected = _expected(metadata["architecture"])
    if metadata["architecture"]["encoder"]["adapt_late"] != metadata["adapt_late"]:
        raise ValueError("encoder/predictor image adaptation flags disagree")
    pp = metadata["preprocessing"]
    _keys(pp, _PP_KEYS, "preprocessing")
    architecture = metadata["architecture"]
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
        for key in ("sha256", "data_sha256"):
            _hash(record[key], "array")
        total += size
    _keys(metadata["archive"], {"name", "bytes", "sha256"}, "archive")
    if metadata["archive"]["name"] != "state.npz":
        raise ValueError("archive filename is fixed")
    if total > _integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "archive bytes"):
        raise ValueError("archive/member size disagreement")
    _hash(metadata["archive"]["sha256"], "archive")
    return expected


def _zip_preflight(payload, expected):
    """Bound ZIP directory objects and all local offsets before ZipFile opens."""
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
        raise ValueError("ZIP directory count/size mismatch")


def _read_arrays(payload, metadata, expected):
    """Inspect all bounded headers before allocating any numerical array."""
    _zip_preflight(payload, expected)
    with zipfile.ZipFile(io.BytesIO(payload), "r") as archive:
        members = archive.infolist()
        offsets = {}
        for member in members:
            record = metadata["arrays"][member.filename]
            if (member.file_size != record["bytes"] or member.compress_type != zipfile.ZIP_STORED
                    or member.flag_bits or member.is_dir() or member.extra or member.comment
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError("unsupported ZIP member or member size")
            with archive.open(member, "r") as handle:
                version = np.lib.format.read_magic(handle)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError("only NPY versions 1 and 2 supported")
                length_size = 2 if version == (1, 0) else 4
                length_bytes = handle.read(length_size)
                if len(length_bytes) != length_size or int.from_bytes(length_bytes, "little") > MAX_HEADER_BYTES:
                    raise ValueError("NPY header exceeds bound")
                handle.seek(8)
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = reader(handle, max_header_size=MAX_HEADER_BYTES)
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
            member_payload = archive.read(member)
            record = metadata["arrays"][member.filename]
            raw = memoryview(member_payload)[offsets[member.filename]:]
            if _sha(member_payload) != record["sha256"] or _sha(raw) != record["data_sha256"]:
                raise ValueError("array payload hash mismatch")
            shape, dtype = expected[member.filename]
            array = np.frombuffer(raw, dtype=_DTYPES[dtype]).reshape(shape)
            if not np.isfinite(array).all():
                raise ValueError("deployment arrays must be finite")
            result[member.filename] = array.copy()
    return result


def _preprocessing(arrays, metadata):
    pp = metadata["preprocessing"]
    state = {key: torch.from_numpy(arrays["head." + key + ".npy"])
             for key in ("group_index", "scales", "initial_means")}
    preprocessing = FittedPreprocessing.from_state(pp["gene_ids"], state,
        global_scale_squared=pp["global_scale_squared"], metadata=pp["metadata"])
    if preprocessing.identity != pp["identity"]:
        raise ValueError("fitted preprocessing payload identity mismatch")
    return preprocessing


def save_h_only(model, directory, *, ancestry=None):
    """Write exactly two files into a NEW directory, preserving partial failures."""
    if type(model) is not NativeQueryModel or type(model.encoder) is not NativeImageEncoder:
        raise TypeError("only the exact native-query deployment model/encoder may be exported")
    architecture = model.architecture()
    expected = _expected(architecture)
    preprocessing = model.preprocessing
    metadata = dict(schema=SCHEMA, architecture=architecture,
        architecture_sha256=_sha(canonical(architecture)), source_pins=_source_pins(),
        preprocessing=dict(gene_ids=list(preprocessing.gene_ids), metadata=preprocessing.metadata,
            global_scale_squared=preprocessing.global_scale_squared, identity=preprocessing.identity),
        adapt_late=model.encoder.adapt_late, ancestry=_provenance(ancestry), arrays={}, archive={})
    state = {"head." + key + ".npy": value for key, value in model.state_dict().items()
             if not key.startswith("encoder.")}
    state.update({"image." + key + ".npy": value for key, value in model.encoder.selected_state_dict().items()})
    if set(state) != set(expected):
        raise ValueError("model contains missing or undeclared prediction tensor state")
    upper_bytes = sum(value.numel() * value.element_size() + MAX_HEADER_BYTES + 256 for value in state.values())
    if upper_bytes > MAX_ARCHIVE_BYTES:
        raise ValueError("deployment state exceeds archive byte bound")
    stream, arrays = io.BytesIO(), {}
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(state):
            tensor = state[name]
            shape, dtype = expected[name]
            if (not isinstance(tensor, torch.Tensor) or list(tensor.shape) != shape
                    or str(tensor.dtype).removeprefix("torch.") != dtype):
                raise ValueError("deployment tensor shape/dtype mismatch")
            array = tensor.detach().cpu().contiguous().numpy()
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
    encoded = canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES or len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("encoded deployment byte bounds exceeded")
    destination = _plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    with (destination / "state.npz").open("xb") as handle:
        handle.write(payload)
    with (destination / "metadata.json").open("xb") as handle:
        handle.write(encoded)
    return metadata


def load_h_only(directory, *, backbone_factory, device="cpu"):
    """Validate source, JSON and every array before invoking the caller factory."""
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
    preprocessing = _preprocessing(arrays, metadata)
    if not callable(backbone_factory):
        raise TypeError("explicit caller-supplied backbone factory required")
    target_device = torch.device(device)
    if target_device.type not in ("cpu", "cuda"):
        raise ValueError("native query deployment supports CPU or CUDA")
    architecture = metadata["architecture"]
    declared_encoder = architecture["encoder"]
    # Factory code is provided by the caller, never read or evaluated from JSON.
    backbone = backbone_factory(json.loads(canonical(declared_encoder["base_reference"])))
    encoder = NativeImageEncoder(backbone, base_reference=declared_encoder["base_reference"],
        adapt_late=metadata["adapt_late"], device=target_device)
    if encoder.architecture() != declared_encoder:
        raise ValueError("caller base/frozen prefix or selected image architecture mismatch")
    # A different frozen base is rejected before any adapted image state is used.
    encoder.load_selected_state_dict({name[6:-4]: torch.from_numpy(value)
        for name, value in arrays.items() if name.startswith("image.")})
    model = NativeQueryModel(encoder, preprocessing, config=QueryConfig(**architecture["config"]))
    current = {name: value for name, value in model.state_dict().items()
               if not name.startswith("encoder.")}
    head = {name[5:-4]: torch.from_numpy(value).to(target_device)
            for name, value in arrays.items() if name.startswith("head.")}
    if set(head) != set(current):
        raise ValueError("constructed head differs from the validated state spec")
    for name, target in current.items():
        value = head[name]
        if value.shape != target.shape or value.dtype != target.dtype or value.device != target.device:
            raise ValueError("constructed head tensor differs from the validated shape/dtype/device")
    # state_dict tensors share module storage. Copy only the fully validated head;
    # even equal-value copies of frozen encoder tensors change their _version and
    # invalidate the encoder's frozen-prefix binding. Selected image state was
    # loaded independently above and the frozen base must never be rewritten.
    with torch.no_grad():
        for name in sorted(current):
            current[name].copy_(head[name])
    if model.architecture() != architecture:
        raise ValueError("restored prediction architecture mismatch")
    model.eval()
    return model, metadata
