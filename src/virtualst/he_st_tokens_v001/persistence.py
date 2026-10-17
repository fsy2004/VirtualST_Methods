"""Bounded base-reference + selected tensors. No full base, pickle, RNA or forwards."""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import loader

SCHEMA = "virtualst.he_st_tokens.h_only_snapshot.v001"
MAX_BYTES = 128 * 1024**2
MAX_JSON_BYTES = 1024**2
MAX_HEADER_BYTES = 4096
MAX_MEMBERS = 64
PROBE_INFO_KEYS = frozenset({"status", "evidence_kind", "probe_id", "seed", "lambda_R",
    "optimizer_updates", "actual_biological_payload", "source_pins", "input_pins",
    "package_versions", "device", "cost", "call_counts", "gradient_summary",
    "legacy_cls_tolerance", "reload_tolerance", "source_binding", "input_identity"})
FORBIDDEN_KEYS = frozenset({"pixels", "pixel_values", "canvas", "counts", "targets",
    "target_counts", "target_values", "observed", "mask", "weights", "depth",
    "library_depth", "rna", "target_rna", "e_state", "e_step_state", "allocations",
    "sufficient_statistics", "optimizer_state", "y", "ehat"})
HEAD_NAMES = frozenset({"fusion.weight", "fusion.bias", "amplitude.weight",
    "amplitude.bias", "gate.weight", "gate.bias", "profile_logits"})
ARCHITECTURE_CONSTANTS = {"schema": "virtualst.he_st_tokens.native_adapter.v001", "K": 2, "G": 3,
    "backbone_dtype": "float32", "head_dtype": "float32", "native_dtype": "float64",
    "native_device": "cpu", "profile_parameterization": "CPU_float64_softmax_logits",
    "trainable_backbone_prefixes": ["blocks.11.", "norm."],
    "new_head_prefixes": ["fusion.", "amplitude.", "gate.", "profile_logits"],
    "fusion": "SiLU(Linear(concat(local,mapped_context)))", "amplitude": "exp",
    "gate": "softmax", "eval_mode": True}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _clean(value, depth=0):
    if depth > 20:
        raise ValueError("metadata nesting exceeds bound")
    if value is None or type(value) is bool:
        return value
    if type(value) is str and len(value) <= 16384:
        return value
    if type(value) is int and abs(value) <= 2**63 - 1:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (list, tuple) and len(value) <= 10000:
        return [_clean(item, depth + 1) for item in value]
    if type(value) is dict and len(value) <= 1024:
        result = {}
        for key, item in value.items():
            if (type(key) is not str or not key or len(key) > 256
                    or key.casefold() in FORBIDDEN_KEYS):
                raise ValueError("unknown or target-bearing metadata key")
            result[key] = _clean(item, depth + 1)
        return result
    raise ValueError("metadata accepts bounded finite JSON only, without tensors or arrays")


def _allowed(name):
    return (name in HEAD_NAMES or name.startswith("backbone.blocks.11.")
            or name.startswith("backbone.norm."))


def _dtype(name):
    return np.dtype("float64" if name == "profile_logits" else "float32")


def _readonly(values):
    values = np.ascontiguousarray(values)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _state_dict(state):
    if type(state) is not dict or not 1 <= len(state) <= MAX_MEMBERS:
        raise ValueError("invalid selected tensor dictionary")
    if not HEAD_NAMES.issubset(state) or not any(k.startswith("backbone.blocks.11.") for k in state):
        raise ValueError("missing head or selected late block")
    if not any(k.startswith("backbone.norm.") for k in state):
        raise ValueError("missing final norm")
    result, total = {}, 0
    for name, value in state.items():
        if type(name) is not str or len(name) > 200 or not _allowed(name):
            raise ValueError("unselected/full-base tensor is forbidden")
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                raise ValueError("state tensors must be dense")
            value = value.detach().cpu().numpy()
        if (type(value) is not np.ndarray or value.dtype != _dtype(name)
                or not 1 <= value.ndim <= 2 or any(n < 1 or n > 4096 for n in value.shape)
                or not np.isfinite(value).all()):
            raise ValueError("selected tensor has wrong dtype/shape/finite state")
        if name == "profile_logits" and value.shape != (2, 3):
            raise ValueError("profile must have the fixed K2/G3 shape")
        total += value.nbytes
        if total > MAX_BYTES - MAX_JSON_BYTES:
            raise ValueError("selected state exceeds cap")
        result[name] = _readonly(value)
    return result


def _validate_metadata(value):
    required = {"schema", "architecture", "geometry", "image_binding", "base_reference",
                "probe_info", "format", "deployment_inputs"}
    if type(value) is not dict or set(value) != required or value["schema"] != SCHEMA:
        raise ValueError("incomplete/unknown snapshot metadata")
    value = _clean(value)
    if value["base_reference"] != loader.base_reference():
        raise ValueError("snapshot references an unknown base/path/license/runtime")
    if (value["format"] != "bounded_float32_selected_float64_profile_npz_json_no_pickle"
            or value["deployment_inputs"] != ["H_rgb_canvas", "declared_geometry", "saved_selected_state"]):
        raise ValueError("unsupported deployment contract")
    architecture = value["architecture"]
    if type(architecture) is not dict:
        raise ValueError("invalid architecture")
    if (set(architecture) != set(ARCHITECTURE_CONSTANTS) | {"embedding_dim", "hidden", "seed", "geometry_identity"}
            or any(architecture.get(key) != expected for key, expected in ARCHITECTURE_CONSTANTS.items())):
        raise ValueError("unsupported native adapter architecture")
    for key, ceiling in (("embedding_dim", 1024), ("hidden", 256)):
        if type(architecture.get(key)) is not int or not 1 <= architecture[key] <= ceiling:
            raise ValueError("invalid bounded architecture dimension")
    if type(architecture.get("seed")) is not int or not 0 <= architecture["seed"] < 2**63:
        raise ValueError("invalid architecture seed")
    if type(value["probe_info"]) is not dict or set(value["probe_info"]) - PROBE_INFO_KEYS:
        raise ValueError("unknown probe_info fields")
    from .geometry import TokenGeometry
    geometry = TokenGeometry.from_metadata(value["geometry"])
    binding = value["image_binding"]
    if (type(binding) is not dict or binding.get("geometry_identity") != geometry.identity
            or binding.get("operator_identity") != geometry.operator.identity
            or architecture.get("geometry_identity") != geometry.identity):
        raise ValueError("image/geometry/architecture binding differs")
    expected_binding = {"schema", "evidence_kind", "geometry_identity", "operator_identity", "gene_ids", "source_group",
                        "section_id", "input_id", "shape", "canvas_sha256"}
    if set(binding) != expected_binding:
        raise ValueError("unknown image binding fields")
    if (binding["schema"] != "virtualst.he_st_tokens.h_only_inputs.v001"
            or binding["evidence_kind"] != "constructed_image_only"
            or binding["shape"] != [448, 448, 3] or len(binding["gene_ids"]) != 3
            or len(set(binding["gene_ids"])) != 3
            or any(type(g) is not str or not g for g in binding["gene_ids"])
            or any(type(binding[k]) is not str or not binding[k]
                   for k in expected_binding - {"shape", "gene_ids"})
            or len(binding["canvas_sha256"]) != 64):
        raise ValueError("invalid image/panel/source identity")
    return value


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read_json(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("missing, linked or oversized metadata")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicates,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid metadata JSON") from exc
    return value


def _write_archive(path, state):
    entries = []
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for index, (name, values) in enumerate(sorted(state.items())):
            buffer = io.BytesIO()
            np.save(buffer, values, allow_pickle=False)
            raw = buffer.getvalue()
            member = f"tensor_{index:03d}.npy"
            archive.writestr(member, raw)
            entries.append({"name": name, "member": member, "shape": list(values.shape),
                "dtype": values.dtype.name, "npy_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()})
    size = path.stat().st_size
    if size > MAX_BYTES - MAX_JSON_BYTES:
        raise ValueError("archive exceeds output cap")
    return {"file": "state.npz", "bytes": size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tensors": entries}


def _read_archive(path, spec):
    if (type(spec) is not dict or set(spec) != {"file", "bytes", "sha256", "tensors"}
            or spec["file"] != "state.npz" or type(spec["bytes"]) is not int
            or not 0 < spec["bytes"] <= MAX_BYTES - MAX_JSON_BYTES):
        raise ValueError("invalid archive specification")
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError("archive missing/linked/wrong size")
    entries = spec["tensors"]
    if type(entries) is not list or not 1 <= len(entries) <= MAX_MEMBERS:
        raise ValueError("invalid member count")
    names, members, total = set(), set(), 0
    for index, entry in enumerate(entries):
        if (type(entry) is not dict or set(entry) != {"name", "member", "shape", "dtype", "npy_bytes", "sha256"}
                or type(entry["name"]) is not str or not _allowed(entry["name"])
                or entry["name"] in names or entry["member"] != f"tensor_{index:03d}.npy"
                or type(entry["shape"]) is not list or not 1 <= len(entry["shape"]) <= 2
                or any(type(n) is not int or not 1 <= n <= 4096 for n in entry["shape"])
                or entry["dtype"] != _dtype(entry["name"]).name
                or type(entry["npy_bytes"]) is not int):
            raise ValueError("invalid selected tensor specification")
        raw_bytes = math.prod(entry["shape"]) * _dtype(entry["name"]).itemsize
        if not raw_bytes <= entry["npy_bytes"] <= raw_bytes + MAX_HEADER_BYTES:
            raise ValueError("member shape/size exceeds bound")
        total += entry["npy_bytes"]
        if total > MAX_BYTES - MAX_JSON_BYTES:
            raise ValueError("expanded state exceeds cap")
        names.add(entry["name"])
        members.add(entry["member"])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError("archive hash mismatch")
    state = {}
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos = archive.infolist()
            if len(infos) != len(members) or {i.filename for i in infos} != members:
                raise ValueError("duplicate/unexpected archive members")
            for entry in entries:
                info = archive.getinfo(entry["member"])
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
                        or info.file_size != entry["npy_bytes"] or info.compress_size != info.file_size):
                    raise ValueError("unsupported compressed/encrypted/wrong-size member")
                raw = archive.read(info)
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError("member hash mismatch")
                stream = io.BytesIO(raw)
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, order, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=MAX_HEADER_BYTES)
                elif version == (2, 0):
                    shape, order, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=MAX_HEADER_BYTES)
                else:
                    raise ValueError("unsupported NPY header")
                if (list(shape) != entry["shape"] or dtype != _dtype(entry["name"])
                        or dtype.hasobject or order
                        or len(raw) - stream.tell() != math.prod(shape) * dtype.itemsize):
                    raise ValueError("NPY header dtype/shape/order/size mismatch")
                state[entry["name"]] = np.frombuffer(raw, dtype=dtype, offset=stream.tell()).reshape(shape)
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("invalid tensor archive") from exc
    return _state_dict(state)


@dataclass(frozen=True)
class TokenSnapshot:
    """Immutable count-free selected state. Export/save/load never calls forward."""
    _metadata_json: str
    _state: tuple

    def __post_init__(self):
        metadata = _validate_metadata(json.loads(self._metadata_json))
        state = _state_dict(dict(self._state))
        if len(state) != len(self._state):
            raise ValueError("duplicate selected state name")
        object.__setattr__(self, "_metadata_json", _canonical(metadata))
        object.__setattr__(self, "_state", tuple(sorted(state.items())))

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @classmethod
    def from_adapter(cls, adapter, image_template, base_reference, probe_info):
        from .model import NativeTokenAdapter
        from .contract import TokenHOnlyInputs
        if type(adapter) is not NativeTokenAdapter or type(image_template) is not TokenHOnlyInputs:
            raise TypeError("exact native adapter and count-free H-only input are required")
        image_template.validate()
        if base_reference != loader.base_reference():
            raise ValueError("unrecognized base reference")
        attached = getattr(adapter.backbone, "_token_base_reference", None)
        if attached != base_reference:
            raise ValueError("adapter/base identity mismatch")
        metadata = {"schema": SCHEMA, "architecture": adapter.architecture(),
            "geometry": adapter.geometry.metadata(), "image_binding": image_template.metadata(),
            "base_reference": base_reference, "probe_info": probe_info,
            "format": "bounded_float32_selected_float64_profile_npz_json_no_pickle",
            "deployment_inputs": ["H_rgb_canvas", "declared_geometry", "saved_selected_state"]}
        return cls(_canonical(_clean(metadata)), tuple(adapter.selected_state_dict().items()))

    def save(self, directory):
        path = Path(directory)
        if path.is_symlink():
            raise ValueError("snapshot directory cannot be a link")
        path.mkdir(parents=True, exist_ok=True)
        json_path, npz_path = path / "metadata.json", path / "state.npz"
        if json_path.exists() or npz_path.exists():
            raise FileExistsError("snapshot already exists")
        value = self.metadata
        value["archive"] = _write_archive(npz_path, dict(self._state))
        raw = _canonical(value).encode("utf-8")
        if len(raw) > MAX_JSON_BYTES or len(raw) + npz_path.stat().st_size > MAX_BYTES:
            raise ValueError("total snapshot output exceeds cap")
        with json_path.open("xb") as stream:
            stream.write(raw)
        return json_path

    @classmethod
    def load(cls, directory, root, device="cuda:0", ledger=None):
        path = Path(directory)
        if path.is_symlink():
            raise ValueError("snapshot directory cannot be a link")
        value = _read_json(path / "metadata.json")
        if type(value) is not dict or "archive" not in value:
            raise ValueError("missing archive metadata")
        spec = value.pop("archive")
        metadata = _validate_metadata(value)
        state = _read_archive(path / "state.npz", spec)
        snapshot = cls(_canonical(metadata), tuple(state.items()))
        from .model import NativeTokenAdapter
        from .geometry import TokenGeometry
        architecture = metadata["architecture"]
        backbone = loader.load_base(root, device=device,
            expected_weight_sha256=metadata["base_reference"]["weight_sha256"],
            ledger=ledger, seed=architecture["seed"])
        adapter = NativeTokenAdapter(backbone, embedding_dim=architecture["embedding_dim"],
            hidden=architecture["hidden"], seed=architecture["seed"], device=device,
            geometry=TokenGeometry.from_metadata(metadata["geometry"]))
        if adapter.architecture() != architecture:
            raise ValueError("saved architecture differs from the supported native adapter")
        tensors = {name: torch.from_numpy(values.copy()) for name, values in snapshot._state}
        adapter.load_selected_state_dict(tensors)
        adapter.eval()
        if ledger is not None:
            ledger["saved_selected_parameters"] = sum(v.size for _, v in snapshot._state)
            ledger["selected_state_applies"] = ledger.get("selected_state_applies", 0) + 1
        return HOnlyTokenModel(adapter, snapshot)


@dataclass(frozen=True)
class HOnlyTokenModel:
    adapter: object
    snapshot: TokenSnapshot

    @property
    def backbone(self):
        return self.adapter.backbone

    @property
    def metadata(self):
        return self.snapshot.metadata

    def predict(self, image):
        from .contract import TokenHOnlyInputs
        if type(image) is not TokenHOnlyInputs:
            raise TypeError("prediction accepts exact count-free TokenHOnlyInputs")
        image.validate()
        if image.metadata() != self.metadata["image_binding"]:
            raise ValueError("prediction image/geometry/transforms/panel/source binding changed")
        self.adapter.eval()
        with torch.no_grad():
            mu = self.adapter(image)["mu"]
        if (mu.device.type != "cpu" or mu.dtype != torch.float64
                or not bool(torch.isfinite(mu).all()) or not bool((mu > 0).all())):
            raise ValueError("prediction must be positive finite native CPU float64")
        return _readonly(mu.numpy())
