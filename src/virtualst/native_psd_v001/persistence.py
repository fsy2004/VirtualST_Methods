"""Exclusive, bounded non-executable deployment state for the native PSD mean.

The byte-pinned old parser supplies inspected ZIP/NPY utilities only. No old
model format, arbitrary callback, trainer, optimizer or query RNA is serialized.
Source/config digests check compatibility and integrity, not authenticity.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from virtualst.fused_native_v001 import persistence as safe
from virtualst.fused_native_v001.reference import ReferenceBank
from .model import NativePSDModel


SCHEMA = "virtualst.native_psd.h_only.v001"
MAX_METADATA_BYTES = safe.MAX_METADATA_BYTES
MAX_ARCHIVE_BYTES = safe.MAX_ARCHIVE_BYTES
MAX_ELEMENTS = safe.MAX_ELEMENTS
MAX_MEMBERS = safe.MAX_MEMBERS
SOURCE_FILES = (
    "src/virtualst/__init__.py",
    *("src/virtualst/fused_native_v001/" + name for name in
      ("__init__.py", "contracts.py", "reference.py", "model.py", "persistence.py")),
    *("src/virtualst/native_psd_v001/" + name for name in
      ("__init__.py", "psd_solver.py", "reference.py", "model.py", "moments.py", "training.py", "persistence.py")),
)
_CONVENTIONS = {
    "features": "declared_shared_frozen_H_basis_recipe",
    "support": "fixed_nonnegative_COO_W_row_mass_positive",
    "mean": "epsilon_m_times_row_mass_plus_native_positive_quadratic_moments",
    "reference": "fixed_raw_H_cosine_patient_excluded_density_sqrt_ratio_map",
    "phi": "one_plus_tanh_affine_divided_by_sqrt_hidden",
    "preprocessing": "caller_supplies_declared_lawful_H_basis_no_callbacks",
}
_TOP = {"schema", "config", "config_sha256", "bank", "flags",
        "expected_feature_identity", "fit_metadata", "conventions", "source_pins",
        "ancestry", "arrays", "archive"}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _source_pins():
    root = Path(__file__).absolute().parents[3]
    return [{"path": name, "bytes": len(payload), "sha256": _sha(payload)}
            for name in sorted(SOURCE_FILES)
            for payload in [safe._read_file(root / name, MAX_METADATA_BYTES)]]


def _config_shapes(config):
    safe._keys(config, {"input_dim", "gene_ids", "hidden", "seed", "epsilon_m",
                        "reference_enabled", "dtype"}, "native PSD config")
    d = safe._integer(config["input_dim"], 1, 8192, "input_dim")
    h = safe._integer(config["hidden"], 1, 256, "hidden")
    g = len(safe._ids(config["gene_ids"], "gene_ids", 4096))
    safe._integer(config["seed"], 0, 2**63 - 1, "seed")
    if type(config["reference_enabled"]) is not bool:
        raise ValueError("reference_enabled must be strict bool")
    if (type(config["epsilon_m"]) not in (int, float)
            or not np.isfinite(config["epsilon_m"]) or config["epsilon_m"] <= 0):
        raise ValueError("epsilon_m must be finite and positive")
    if config["dtype"] not in ("float32", "float64"):
        raise ValueError("unsupported numeric model dtype")
    k = h + 1 + int(config["reference_enabled"])
    shapes = {"model.Q.npy": [g, k, k], "model.adapter.weight.npy": [h, d],
              "model.adapter.bias.npy": [h]}
    if sum(np.prod(shape, dtype=np.int64).item() for shape in shapes.values()) > MAX_ELEMENTS:
        raise ValueError("native PSD model exceeds element bound")
    return {name: (shape, config["dtype"]) for name, shape in shapes.items()}


def _metadata(metadata):
    safe._json_domain(metadata)
    safe._keys(metadata, _TOP, "native PSD metadata")
    if metadata["schema"] != SCHEMA or metadata["conventions"] != _CONVENTIONS:
        raise ValueError("native PSD schema/convention mismatch")
    if metadata["source_pins"] != _source_pins():
        raise ValueError("exact source closure mismatch")
    if metadata["config_sha256"] != _sha(safe._canonical(metadata["config"])):
        raise ValueError("model configuration hash mismatch")
    expected = _config_shapes(metadata["config"])
    safe._keys(metadata["flags"], {"reference_enabled"}, "native PSD flags")
    if (type(metadata["flags"]["reference_enabled"]) is not bool
            or metadata["flags"]["reference_enabled"] is not metadata["config"]["reference_enabled"]):
        raise ValueError("native PSD flags/config mismatch")
    safe._identifier(metadata["expected_feature_identity"], "expected_feature_identity")
    safe._ancestry(metadata["ancestry"])
    if type(metadata["fit_metadata"]) is not dict:
        raise ValueError("fit_metadata must be bounded plain JSON")
    safe._json_domain(metadata["fit_metadata"], max_depth=8, max_items=4096)
    if len(safe._canonical(metadata["fit_metadata"])) > 65536:
        raise ValueError("fit status metadata exceeds 64 KiB")
    expected.update(safe._bank_shapes(metadata["bank"], metadata["config"],
                                      metadata["expected_feature_identity"]))
    if (len(expected) > MAX_MEMBERS
            or sum(int(np.prod(shape)) for shape, _ in expected.values()) > MAX_ELEMENTS):
        raise ValueError("deployment state exceeds element/member bounds")
    safe._keys(metadata["arrays"], expected, "numeric member manifest")
    total = 0
    for name, (shape, dtype) in expected.items():
        record = metadata["arrays"][name]
        safe._keys(record, {"shape", "dtype", "bytes", "sha256", "data_sha256"}, "array record")
        if not safe._shape(record["shape"], shape) or record["dtype"] != dtype:
            raise ValueError("array manifest shape/dtype mismatch")
        size = safe._integer(record["bytes"], 1, MAX_ARCHIVE_BYTES, "array bytes")
        raw_size = int(np.prod(shape)) * safe._DTYPES[dtype].itemsize
        if not raw_size + 10 <= size <= raw_size + safe.MAX_HEADER_BYTES + 12:
            raise ValueError("array byte/header bound mismatch")
        for key in ("sha256", "data_sha256"):
            value = record[key]
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid array digest")
        if name.startswith("bank.") and record["data_sha256"] != metadata["bank"]["tensors"][name[5:-4]]["sha256"]:
            raise ValueError("bank/manifest content identity mismatch")
        total += size
    safe._keys(metadata["archive"], {"name", "bytes", "sha256"}, "archive")
    if metadata["archive"]["name"] != "state.npz":
        raise ValueError("fixed archive name required")
    size = safe._integer(metadata["archive"]["bytes"], 1, MAX_ARCHIVE_BYTES, "archive bytes")
    if total > size:
        raise ValueError("archive/member size mismatch")
    return expected


def _quadratic_state(Q):
    if not np.isfinite(Q).all():
        raise ValueError("Q must be finite")
    symmetric = 0.5 * (Q + Q.swapaxes(-1, -2))
    eigenvalues = np.linalg.eigvalsh(symmetric)
    scale = np.maximum(1.0, np.max(np.abs(eigenvalues), axis=-1))
    tol = (1e-10 if Q.dtype == np.float64 else 1e-5) * scale
    if (np.any(np.max(np.abs(Q - Q.swapaxes(-1, -2)), axis=(-1, -2)) > tol)
            or np.any(eigenvalues[:, 0] < -tol)):
        raise ValueError("Q must be symmetric positive semidefinite within declared roundoff")


def save_h_only(model, bank, directory, *, ancestry=None):
    """Write only to a NEW exclusive directory; a failed artifact is preserved."""
    if type(model) is not NativePSDModel or type(bank) is not ReferenceBank:
        raise TypeError("exact NativePSDModel and canonical ReferenceBank required")
    config = model.config()
    safe._identifier(model.expected_feature_identity, "expected_feature_identity")
    safe._ancestry(ancestry)
    bank_meta = bank.metadata()
    expected = _config_shapes(config)
    expected.update(safe._bank_shapes(bank_meta, config, model.expected_feature_identity))
    if sum(int(np.prod(shape)) for shape, _ in expected.values()) > MAX_ELEMENTS:
        raise ValueError("deployment state exceeds element bound")
    state = {f"model.{key}.npy": value for key, value in model.state_dict().items()}
    state.update({f"bank.{key}.npy": value for key, value in bank.state_dict().items()})
    if set(state) != set(expected):
        raise ValueError("undeclared deployment state")
    metadata = {
        "schema": SCHEMA, "config": config, "config_sha256": _sha(safe._canonical(config)),
        "bank": bank_meta, "flags": {"reference_enabled": model.reference_enabled},
        "expected_feature_identity": model.expected_feature_identity,
        "fit_metadata": model.fit_metadata, "conventions": _CONVENTIONS,
        "source_pins": _source_pins(), "ancestry": ancestry, "arrays": {},
        "archive": {"name": "state.npz", "bytes": 1, "sha256": ""},
    }
    predicted = sum(value.numel() * value.element_size() + safe.MAX_HEADER_BYTES + 256
                    for value in state.values())
    if predicted > MAX_ARCHIVE_BYTES:
        raise ValueError("deployment archive exceeds byte bound")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(state):
            value = state[name]
            shape, dtype = expected[name]
            if list(value.shape) != shape or str(value.dtype).removeprefix("torch.") != dtype:
                raise ValueError("state shape/dtype mismatch")
            array = value.detach().cpu().contiguous().numpy()
            if not np.isfinite(array).all():
                raise ValueError("deployment numeric state must be finite")
            if name == "model.Q.npy":
                _quadratic_state(array)
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
            payload = buffer.getvalue()
            metadata["arrays"][name] = {"shape": list(array.shape), "dtype": dtype,
                "bytes": len(payload), "sha256": _sha(payload), "data_sha256": _sha(array.tobytes())}
            archive.writestr(name, payload)
    payload = stream.getvalue()
    metadata["archive"] = {"name": "state.npz", "bytes": len(payload), "sha256": _sha(payload)}
    _metadata(metadata)
    encoded = safe._canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("metadata byte bound exceeded")
    destination = safe._plain_path(directory, directory=True)
    destination.mkdir(exist_ok=False)
    with (destination / "state.npz").open("xb") as handle:
        handle.write(payload)
    with (destination / "metadata.json").open("xb") as handle:
        handle.write(encoded)
    return metadata


def load_h_only(directory, *, device="cpu", dtype=None):
    """Validate headers, numeric state and PSD/bank identities before construction."""
    destination = safe._plain_path(directory, directory=True)
    if set(path.name for path in destination.iterdir()) != {"metadata.json", "state.npz"}:
        raise ValueError("exact two-file deployment directory required")
    encoded = safe._read_file(destination / "metadata.json", MAX_METADATA_BYTES)
    try:
        metadata = json.loads(encoded, object_pairs_hook=safe._unique_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid bounded UTF8 JSON") from error
    expected = _metadata(metadata)
    payload = safe._read_file(destination / "state.npz", MAX_ARCHIVE_BYTES)
    if len(payload) != metadata["archive"]["bytes"] or _sha(payload) != metadata["archive"]["sha256"]:
        raise ValueError("archive identity mismatch")
    arrays = safe._read_arrays(payload, metadata, expected)
    safe._bank_values(arrays, metadata["bank"])
    _quadratic_state(arrays["model.Q.npy"])
    if isinstance(dtype, str):
        dtype = {"float32": torch.float32, "float64": torch.float64}.get(dtype, "invalid")
    if dtype is not None and dtype not in (torch.float32, torch.float64):
        raise ValueError("optional model cast must be float32/float64")
    target_device = torch.device(device)
    bank = ReferenceBank.from_state(metadata["bank"], {
        name[5:-4]: torch.from_numpy(array).to(device=target_device)
        for name, array in arrays.items() if name.startswith("bank.")})
    model = NativePSDModel(**metadata["config"])
    model.load_state_dict({name[6:-4]: torch.from_numpy(array)
                           for name, array in arrays.items() if name.startswith("model.")}, strict=True)
    model.to(device=target_device, dtype=dtype)
    if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError("model state cannot be represented in requested precision")
    _quadratic_state(model.Q.detach().cpu().numpy())
    model.expected_feature_identity = metadata["expected_feature_identity"]
    model.fit_metadata = metadata["fit_metadata"]
    model.eval()
    return model, bank, metadata
