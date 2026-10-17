"""Selected H-only deployment and a separate, count-free resumable state format.

``backbone_factory(base_reference)`` is mandatory on reload. It is responsible
for resolving the existing base; this module never invokes a pinned loader,
copies full base weights, runs a forward, or moves the CPU64 terminal head.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
import torch

H_ONLY_SCHEMA = "virtualst.native_learner.h_only.v001"
RESUME_SCHEMA = "virtualst.native_learner.resume.v001"
SOURCE_PROTOCOL = "global_native_selected_image_cpu64_head_v001"
MAX_BYTES = 256 * 1024**2
MAX_JSON_BYTES = 1024**2
MAX_HEADER_BYTES = 4096
MAX_MEMBERS = 128
_HEX = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[A-Za-z0-9_.]+$")
_FORBIDDEN = frozenset({"pixels", "pixel_values", "rgb", "canvas", "counts", "count",
    "targets", "target", "target_values", "target_counts", "observed", "mask", "masks",
    "weights", "depth", "library_depth", "rna", "target_rna", "e_state", "e_step_state",
    "allocations", "sufficient_statistics", "gradients", "gradient", "training_cache",
    "training_payload", "optimizer_state", "optimizer", "y", "ehat"})
_FORBIDDEN_NORMALIZED = frozenset(key.replace("_", "") for key in _FORBIDDEN)
_MODEL_KEYS = frozenset({"schema", "arm", "gene_ids", "K", "seed", "feature_width",
                         "head_dtype", "head_device", "encoder"})
_SOURCE_MODULES = ("virtualst.he_st_native_learner_v001.contracts",
    "virtualst.he_st_native_learner_v001.encoder", "virtualst.he_st_native_learner_v001.model",
    "virtualst.he_st_native_learner_v001.render", "virtualst.he_st_native_learner_v001.persistence",
    "virtualst.he_st_native_geometry_v001.geometry", "virtualst.he_st_measure_v001.operator")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _clean(value, depth=0, *, deployment=True):
    if depth > 16:
        raise ValueError("JSON nesting exceeds bound")
    if value is None or type(value) is bool:
        return value
    if isinstance(value, str) and len(value) <= 4096:
        # torch.__version__ is a str subclass, still ordinary JSON text.
        return str(value)
    if type(value) is int and abs(value) < 2**63:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (list, tuple) and len(value) <= 4096:
        return [_clean(v, depth + 1, deployment=deployment) for v in value]
    if type(value) is dict and len(value) <= 256:
        result = {}
        for key, item in value.items():
            if type(key) is not str or not key or len(key) > 256:
                raise ValueError("bounded string JSON keys required")
            forbidden = _FORBIDDEN_NORMALIZED if deployment else _FORBIDDEN_NORMALIZED - {"optimizer"}
            if key.casefold().replace("_", "").replace("-", "") in forbidden:
                raise ValueError("payload-bearing metadata is forbidden: " + key)
            result[key] = _clean(item, depth + 1, deployment=deployment)
        return result
    raise ValueError("metadata accepts bounded finite JSON, without tensors or arrays")


def _reference(value):
    if type(value) is not dict or not value or set(value) - {"path", "sha256", "bytes", "schema", "id", "version", "ref"}:
        raise ValueError("reference must contain bounded identity fields only")
    result = _clean(value)
    for key, item in result.items():
        if key == "bytes":
            if type(item) is not int or item < 0:
                raise ValueError("reference bytes must be nonnegative")
        elif type(item) is not str or not item or len(item) > 1024:
            raise ValueError("reference identity must be a nonempty bounded string")
        if key == "sha256" and not _HEX.fullmatch(item):
            raise ValueError("reference requires SHA256")
    return result


def _ancestry(value):
    ids = {"fit_id", "run_id", "method_id", "evidence_kind", "config_sha256"}
    lists = {"source_ids", "image_ids", "input_ids", "parent_artifact_ids"}
    if type(value) is not dict or set(value) - ids - lists - {"source_pins", "config_refs", "seed"}:
        raise ValueError("fit ancestry accepts IDs and source/config references only")
    result = _clean(value)
    for key, item in result.items():
        if key in ids:
            if type(item) is not str or not item or len(item) > 1024:
                raise ValueError("ancestry ID must be a bounded nonempty string")
            if key == "config_sha256" and not _HEX.fullmatch(item):
                raise ValueError("ancestry config requires SHA256")
        elif key in lists:
            if type(item) is not list or any(type(x) is not str or not x or len(x) > 256 for x in item):
                raise ValueError("ancestry accepts ID lists only")
        elif key == "seed":
            if type(item) is not int or item < 0:
                raise ValueError("ancestry seed must be nonnegative integer")
        else:
            if type(item) is not list or len(item) > 256:
                raise ValueError("source/config references must be a bounded list")
            result[key] = [_reference(x) for x in item]
    return result


def implementation_identity():
    """Pin actual source implementations, not a training image or canvas."""
    pins = {}
    for module in _SOURCE_MODULES:
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            raise ValueError("required source module unavailable: " + module)
        path = Path(spec.origin)
        if not path.is_file():
            raise ValueError("required source is not a regular file")
        pins[module] = _sha(path.read_bytes())
    return {"protocol": SOURCE_PROTOCOL, "sha256_by_module": pins}


def _backbone_identity(backbone):
    cls = type(backbone)
    result = {"module": cls.__module__, "class": cls.__qualname__,
              "constructed_fake": getattr(backbone, "constructed_fake", False),
              "fake_id": getattr(backbone, "fake_id", None)}
    if type(result["constructed_fake"]) is not bool or (result["fake_id"] is not None and type(result["fake_id"]) is not str):
        raise ValueError("invalid backbone construction identity")
    return _clean(result)


def _architecture(value):
    value = _clean(value)
    if (type(value) is not dict or set(value) != _MODEL_KEYS
            or value["schema"] != "virtualst.native_learner.model.v001"
            or value["arm"] not in ("profile", "mil") or value["head_dtype"] != "float64"
            or value["head_device"] != "cpu" or type(value["encoder"]) is not dict):
        raise ValueError("unsupported learner architecture")
    for key, lower, upper in (("K", 1, 4096), ("seed", 0, 2**63 - 1), ("feature_width", 2, 4097)):
        if type(value[key]) is not int or not lower <= value[key] <= upper:
            raise ValueError("invalid bounded architecture field: " + key)
    genes = value["gene_ids"]
    if (type(genes) is not list or not 1 <= len(genes) <= 4096
            or any(type(g) is not str or not g or len(g) > 256 for g in genes) or len(set(genes)) != len(genes)):
        raise ValueError("invalid ordered common gene panel")
    encoder = value["encoder"]
    if encoder.get('token_retention') not in ('patch', 'cls_broadcast') or type(encoder.get('adapt_late')) is not bool:
        raise ValueError('Saved token retention/late adaptation contract invalid')
    try:
        saved_device = torch.device(encoder["image_device"])
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("invalid saved image device") from exc
    if (saved_device.type not in ("cpu", "cuda")
            or encoder.get("execution_kind") != ("constructed_cpu" if saved_device.type == "cpu" else "cuda_image_path")):
        raise ValueError("saved execution kind must be derived only from image device")
    return value


def _selected_allowed(name, arm):
    heads = {"head.alpha", "head.W", "head.eta"} if arm == "profile" else {"head.D"}
    return name in heads or name.startswith(("encoder.backbone.blocks.11.", "encoder.backbone.norm.", "encoder.fusion."))


def _selected_specs(state, architecture):
    arm, d, K, G = (architecture[k] for k in ("arm", "feature_width", "K", "gene_ids"))
    G = len(G)
    heads = {"head.alpha": [d], "head.W": [d, K], "head.eta": [K, G]} if arm == "profile" else {"head.D": [d, G]}
    if not set(heads).issubset(state):
        raise ValueError("selected terminal state missing")
    for prefix in ("encoder.backbone.blocks.11.", "encoder.backbone.norm.", "encoder.fusion."):
        if not any(name.startswith(prefix) for name in state):
            raise ValueError("selected image state missing: " + prefix)
    result = {}
    for name, spec in state.items():
        if not _selected_allowed(name, arm) or not _NAME.fullmatch(name) or len(name) > 200:
            raise ValueError("unselected/full-base state forbidden")
        dtype = "float64" if name.startswith("head.") else "float32"
        if spec["dtype"] != dtype or (name in heads and spec["shape"] != heads[name]):
            raise ValueError("selected shape or precision differs: " + name)
        result[name] = spec
    return result


def _arrays(state, *, resume=False):
    if type(state) is not dict or not 1 <= len(state) <= MAX_MEMBERS:
        raise ValueError("bounded nonempty numeric state required")
    result, total = {}, 0
    for name, value in state.items():
        if type(name) is not str or not _NAME.fullmatch(name) or len(name) > 200:
            raise ValueError("invalid numeric state name")
        if resume and not name.startswith(("rms.", "ridge_anchor.", "optimizer.")):
            raise ValueError("resume numeric state namespace forbidden")
        if resume and any(part.casefold().replace("_", "").replace("-", "") in _FORBIDDEN_NORMALIZED - {"optimizer"}
                          for part in name.split(".")):
            raise ValueError("raw training payload/gradient numeric state forbidden")
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.layout != torch.strided:
                raise ValueError("serialized state must be dense CPU")
            if value.dtype not in ((torch.float32, torch.float64, torch.int64) if resume else (torch.float32, torch.float64)):
                raise ValueError("unsupported numeric tensor dtype")
            value = value.detach().numpy()
        allowed = (np.dtype("float32"), np.dtype("float64"), np.dtype("int64")) if resume else (np.dtype("float32"), np.dtype("float64"))
        if (type(value) is not np.ndarray or value.dtype not in allowed
                or not (0 if resume else 1) <= value.ndim <= 4
                or any(not 1 <= n <= 16384 for n in value.shape) or not np.isfinite(value).all()):
            raise ValueError("invalid numeric dtype/shape/finite state")
        if resume and name.startswith(("rms.", "ridge_anchor.")) and value.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("RMS and original ridge anchors require floating point state")
        if resume and name.startswith("rms.") and np.any(value < 0):
            raise ValueError("RMS state must be nonnegative")
        if resume and value.dtype == np.dtype("int64") and (not name.startswith("optimizer.") or value.ndim != 0 or value < 0):
            raise ValueError("integer optimizer state must be a nonnegative scalar counter")
        total += value.nbytes
        if total > MAX_BYTES - MAX_JSON_BYTES:
            raise ValueError("numeric state exceeds byte cap")
        result[name] = np.ascontiguousarray(value).reshape(value.shape).copy()
    return result


def _specs(state):
    return {n: {"dtype": a.dtype.name, "shape": list(a.shape)} for n, a in state.items()}


def _directory(directory, *, create):
    path = Path(directory)
    if path.is_symlink():
        raise ValueError("linked artifact directory forbidden")
    if create:
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("artifact directory must be empty; existing output preserved")
    elif not path.is_dir() or {p.name for p in path.iterdir()} != {"metadata.json", "state.npz"}:
        raise ValueError("artifact must contain only metadata.json and state.npz")
    return path


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read_json(path):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_JSON_BYTES:
        raise ValueError("invalid/oversized metadata")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicates,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid metadata JSON") from exc


def _write_archive(path, state):
    entries = []
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for index, (name, array) in enumerate(sorted(state.items())):
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            raw = buffer.getvalue()
            member = f"tensor_{index:03d}.npy"
            archive.writestr(member, raw)
            entries.append({"name": name, "member": member, "shape": list(array.shape),
                "dtype": array.dtype.name, "npy_bytes": len(raw), "sha256": _sha(raw)})
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES - MAX_JSON_BYTES:
        raise ValueError("archive exceeds byte cap")
    return {"file": "state.npz", "bytes": len(raw), "sha256": _sha(raw), "tensors": entries}


def _archive_specs(spec, *, resume=False):
    if (type(spec) is not dict or set(spec) != {"file", "bytes", "sha256", "tensors"}
            or spec["file"] != "state.npz" or type(spec["bytes"]) is not int
            or not 0 < spec["bytes"] <= MAX_BYTES - MAX_JSON_BYTES
            or type(spec["sha256"]) is not str or not _HEX.fullmatch(spec["sha256"])
            or type(spec["tensors"]) is not list or not 1 <= len(spec["tensors"]) <= MAX_MEMBERS):
        raise ValueError("invalid bounded archive specification")
    result, total = {}, 0
    for i, entry in enumerate(spec["tensors"]):
        if (type(entry) is not dict or set(entry) != {"name", "member", "shape", "dtype", "npy_bytes", "sha256"}
                or type(entry["name"]) is not str or not _NAME.fullmatch(entry["name"])
                or len(entry["name"]) > 200 or entry["name"] in result
                or entry["member"] != f"tensor_{i:03d}.npy" or type(entry["shape"]) is not list
                or not (0 if resume else 1) <= len(entry["shape"]) <= 4
                or any(type(n) is not int or not 1 <= n <= 16384 for n in entry["shape"])
                or entry["dtype"] not in (("float32", "float64", "int64") if resume else ("float32", "float64"))
                or type(entry["npy_bytes"]) is not int or type(entry["sha256"]) is not str
                or not _HEX.fullmatch(entry["sha256"])):
            raise ValueError("invalid numeric tensor specification")
        size = math.prod(entry["shape"]) * np.dtype(entry["dtype"]).itemsize
        if not size <= entry["npy_bytes"] <= size + MAX_HEADER_BYTES:
            raise ValueError("tensor shape/size mismatch")
        total += entry["npy_bytes"]
        if total > MAX_BYTES - MAX_JSON_BYTES:
            raise ValueError("expanded tensor archive exceeds cap")
        result[entry["name"]] = {"dtype": entry["dtype"], "shape": entry["shape"]}
    return result


def _read_archive(path, spec, *, resume=False):
    _archive_specs(spec, resume=resume)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError("archive missing/linked/wrong size")
    content = path.read_bytes()
    if _sha(content) != spec["sha256"]:
        raise ValueError("archive hash mismatch")
    verified = []
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos = archive.infolist()
            members = [entry["member"] for entry in spec["tensors"]]
            if len(infos) != len(members) or {i.filename for i in infos} != set(members):
                raise ValueError("duplicate/unexpected archive members")
            for entry in spec["tensors"]:
                info = archive.getinfo(entry["member"])
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
                        or info.file_size != entry["npy_bytes"] or info.compress_size != info.file_size):
                    raise ValueError("compressed/encrypted/wrong-size tensor member")
                raw = archive.read(info)
                if _sha(raw) != entry["sha256"]:
                    raise ValueError("member hash mismatch")
                stream = io.BytesIO(raw)
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, order, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=MAX_HEADER_BYTES)
                elif version == (2, 0):
                    shape, order, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=MAX_HEADER_BYTES)
                else:
                    raise ValueError("unsupported NPY version")
                if (list(shape) != entry["shape"] or dtype != np.dtype(entry["dtype"])
                        or dtype.hasobject or order or len(raw) - stream.tell() != math.prod(shape) * dtype.itemsize):
                    raise ValueError("NPY header differs from bounded manifest")
                verified.append((entry["name"], raw, dtype, shape, stream.tell()))
        # Every member/hash/header is checked before allocating any state arrays.
        state = {name: np.frombuffer(raw, dtype=dtype, offset=offset).reshape(shape)
                 for name, raw, dtype, shape, offset in verified}
        return _arrays(state, resume=resume)
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("invalid tensor archive") from exc


def _write_metadata(path, metadata):
    raw = _canonical(metadata)
    if len(raw.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("metadata exceeds cap")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(raw + "\n")
    return path


def save_h_only(learner, directory, *, fit_ancestry):
    """Export only selected image state and CPU64 head; never run the learner."""
    from .render import transform_metadata
    architecture = _architecture(learner.architecture())
    state = _arrays(learner.selected_state_dict())
    _selected_specs(_specs(state), architecture)
    base = _clean(learner.encoder.base_reference)
    if type(base) is not dict or not base:
        raise ValueError("explicit nonempty base reference required")
    metadata = {"schema": H_ONLY_SCHEMA, "architecture": architecture, "base_reference": base,
        "frozen_base_sha256": learner.encoder._prefix_identity(),
        "backbone_identity": _backbone_identity(learner.encoder.backbone),
        "transform": _clean(transform_metadata()), "source_identity": implementation_identity(),
        "gene_panel_sha256": _sha(_canonical(architecture["gene_ids"]).encode()),
        "fit_ancestry": _ancestry(fit_ancestry),
        "deployment_inputs": ["RGB_uint8", "NEW_ImageBagGeometry"], "archive": None}
    _clean(metadata)
    directory = _directory(directory, create=True)
    metadata["archive"] = _write_archive(directory / "state.npz", state)
    return _write_metadata(directory / "metadata.json", metadata)


def load_h_only(directory, *, backbone_factory, device="cpu", expected_base_reference=None,
                ledger=None, expected_gene_ids=None):
    """Validate the entire artifact before factory construction or state mutation.

    The explicit factory receives one detached base-reference dictionary. Its
    returned backbone must already satisfy WindowEncoder's frozen-base contract.
    No device conversion is applied to the learner's CPU64 head.
    """
    from .contracts import charge
    from .render import transform_metadata
    from .encoder import WindowEncoder
    from .model import NativeLearner
    if not callable(backbone_factory):
        raise ValueError("explicit backbone_factory(base_reference) required")
    directory = _directory(directory, create=False)
    metadata = _clean(_read_json(directory / "metadata.json"))
    keys = {"schema", "architecture", "base_reference", "transform", "source_identity",
            "frozen_base_sha256", "backbone_identity", "gene_panel_sha256", "fit_ancestry", "deployment_inputs", "archive"}
    if type(metadata) is not dict or set(metadata) != keys or metadata["schema"] != H_ONLY_SCHEMA:
        raise ValueError("unsupported/unknown H-only metadata")
    architecture = _architecture(metadata["architecture"])
    _ancestry(metadata["fit_ancestry"])
    base = metadata["base_reference"]
    if type(base) is not dict or not base or (expected_base_reference is not None and base != _clean(expected_base_reference)):
        raise ValueError("base reference differs")
    if architecture["encoder"].get("base_reference") != base or architecture["encoder"].get("transform") != metadata["transform"]:
        raise ValueError("encoder base/transform references disagree")
    if type(metadata["frozen_base_sha256"]) is not str or not _HEX.fullmatch(metadata["frozen_base_sha256"]):
        raise ValueError("frozen base SHA256 required")
    if metadata["transform"] != transform_metadata() or metadata["source_identity"] != implementation_identity():
        raise ValueError("transform/source implementation differs")
    if (metadata["deployment_inputs"] != ["RGB_uint8", "NEW_ImageBagGeometry"]
            or metadata["gene_panel_sha256"] != _sha(_canonical(architecture["gene_ids"]).encode())
            or (expected_gene_ids is not None and list(expected_gene_ids) != architecture["gene_ids"])):
        raise ValueError("deployment/panel contract differs")
    spec = _archive_specs(metadata["archive"])
    _selected_specs(spec, architecture)
    state = _read_archive(directory / "state.npz", metadata["archive"])
    encoder_architecture = architecture["encoder"]
    hidden, seed = encoder_architecture.get("hidden"), encoder_architecture.get("seed")
    if type(hidden) is not int or not 1 <= hidden <= 4096 or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("saved encoder hidden/seed contract invalid")
    backbone = backbone_factory(json.loads(_canonical(base)))
    charge(ledger, "H_only_backbone_factory_calls")
    if _backbone_identity(backbone) != metadata["backbone_identity"]:
        raise ValueError("resolved backbone construction identity differs; state untouched")
    encoder = WindowEncoder(backbone, hidden=hidden, device=device, seed=seed, base_reference=base,
        token_retention=encoder_architecture['token_retention'], adapt_late=encoder_architecture['adapt_late'])
    learner = NativeLearner(encoder, architecture["gene_ids"], arm=architecture["arm"], K=architecture["K"], seed=architecture["seed"])
    charge(ledger, "H_only_learner_constructions")
    resolved = learner.architecture()
    # These two encoder fields are derived only from the explicitly requested
    # device. Base/source identities and all computational choices remain exact.
    comparable = json.loads(_canonical(resolved))
    for key in ("image_device", "execution_kind"):
        comparable["encoder"][key] = architecture["encoder"].get(key)
    if comparable != architecture or encoder._prefix_identity(ledger) != metadata["frozen_base_sha256"]:
        raise ValueError("resolved backbone/architecture differs; selected state untouched")
    expected = _specs(_arrays(learner.selected_state_dict()))
    if spec != expected:
        raise ValueError("resolved selected tensor names/shapes/dtypes differ; state untouched")
    learner.load_selected_state_dict({n: torch.from_numpy(a.copy()) for n, a in state.items()})
    charge(ledger, "H_only_selected_state_loads")
    charge(ledger, "H_only_archive_bytes", metadata["archive"]["bytes"])
    return learner


def _resume_metadata(metadata, state_specs):
    keys = {"h_only_reference", "fit_ancestry", "accepted_steps", "counters", "damping",
            "optimizer", "cache_references"}
    if type(metadata) is not dict or set(metadata) != keys:
        raise ValueError("resume requires explicit accepted state metadata")
    value = _clean(metadata, deployment=False)
    value["h_only_reference"] = _reference(value["h_only_reference"])
    if "sha256" not in value["h_only_reference"]:
        raise ValueError("resume must pin the accepted H-only artifact by SHA256")
    value["fit_ancestry"] = _ancestry(value["fit_ancestry"])
    if type(value["accepted_steps"]) is not int or value["accepted_steps"] < 0:
        raise ValueError("accepted_steps must be nonnegative integer")
    counter_keys = {"outer", "head", "root", "cg", "trials", "backwards", "updates", "prefix_calls", "late_calls"}
    counters = value["counters"]
    if (type(counters) is not dict or set(counters) - counter_keys
            or any(type(v) is not int or v < 0 for v in counters.values())):
        raise ValueError("invalid accepted counters")
    if type(value["damping"]) not in (float, int) or not math.isfinite(value["damping"]) or value["damping"] < 0:
        raise ValueError("finite nonnegative damping required")
    optimizer = value["optimizer"]
    if (type(optimizer) is not dict or set(optimizer) != {"kind", "config"}
            or type(optimizer["kind"]) is not str or not optimizer["kind"] or len(optimizer["kind"]) > 128
            or type(optimizer["config"]) is not dict
            or any(type(x) not in (str, int, float, bool) for x in optimizer["config"].values())):
        raise ValueError("optimizer accepts kind and scalar config only")
    refs = value["cache_references"]
    if type(refs) is not list or len(refs) > 256:
        raise ValueError("resume accepts cache references only")
    value["cache_references"] = [_reference(ref) for ref in refs]
    if any(not n.startswith(("rms.", "ridge_anchor.", "optimizer.")) for n in state_specs):
        raise ValueError("resume state namespace differs")
    if not any(n.startswith("ridge_anchor.") for n in state_specs) or not any(n.startswith("rms.") for n in state_specs):
        raise ValueError("original ridge anchors and RMS numeric state required")
    return value


def save_resume(metadata, numeric_state, directory):
    """Save count-free accepted optimizer/RMS/anchor state in a separate format."""
    state = _arrays(numeric_state, resume=True)
    metadata = _resume_metadata(metadata, _specs(state))
    directory = _directory(directory, create=True)
    outer = {"schema": RESUME_SCHEMA, "training_state": metadata,
             "source_identity": implementation_identity(),
             "archive": _write_archive(directory / "state.npz", state)}
    return _write_metadata(directory / "metadata.json", outer)


def load_resume(directory):
    """Return accepted metadata and detached CPU tensors; never run a model."""
    directory = _directory(directory, create=False)
    outer = _read_json(directory / "metadata.json")
    if (type(outer) is not dict or set(outer) != {"schema", "training_state", "source_identity", "archive"}
            or outer["schema"] != RESUME_SCHEMA or outer["source_identity"] != implementation_identity()):
        raise ValueError("unsupported/changed resume source format")
    spec = _archive_specs(outer["archive"], resume=True)
    metadata = _resume_metadata(outer["training_state"], spec)
    state = _read_archive(directory / "state.npz", outer["archive"], resume=True)
    return metadata, {name: torch.from_numpy(array.copy()) for name, array in state.items()}
