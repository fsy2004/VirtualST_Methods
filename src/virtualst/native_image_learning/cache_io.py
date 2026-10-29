"""Read-only, explicitly invoked admission of existing image-only native caches.

No I/O occurs at import or dataclass construction. Metadata planning is distinct
from authorized selected payload hashing/loading. No restore/copy/download path.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Iterator
import zipfile

import numpy as np
import torch
from torch import Tensor

from .evidence import EvidenceIdentity, SceneGeometry, SceneEvidence, NativePrefixAux, assemble_native_prefix_evidence, _ids
from .pretrained_tail import OriginalTailProvenance, TAIL_SHAPES, tail_state_identity


PREFIX_SCHEMA = "virtualst.native_response_optimized.image_bank.v001"
CATALOGUE_SCHEMA = "project_artifact_archive.catalogue.v1"
ROLE_SHAPES = {"local": (197, 768), "context": (197, 768), "weights": (196,), "geometry": (2,), "rgb": (6,), "descriptor": (2312,)}
ROLE_DTYPES = {"local": "<f4", "context": "<f4", "weights": "<f8", "geometry": "<f8", "rgb": "<f8", "descriptor": "<f8"}


def _sha(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("explicit lowercase SHA256 required")


def _inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("cache path escapes the explicit repository root") from exc
    return candidate


def _metadata(root: Path, relative: str, cap: int) -> tuple[dict, dict]:
    path = _inside(root, relative)
    if path.stat().st_size > cap:
        raise ValueError("metadata compressed/file byte cap exceeded")
    raw = path.read_bytes()
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            decoded = stream.read(cap + 1)
        if len(decoded) > cap:
            raise ValueError("metadata decompressed byte cap exceeded")
    else:
        decoded = raw
    value = json.loads(decoded)
    if not isinstance(value, dict):
        raise ValueError("metadata object required")
    return value, dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                      scope="metadata bytes only; not a payload hash")


@dataclass(frozen=True)
class PrefixMember:
    case_id: str
    role: str
    start: int
    stop: int
    logical_path: str
    resolved_path: str
    expected_bytes: int
    expected_dtype: str
    expected_shape: tuple[int, ...]
    recorded_sha256: str
    used_canonical: bool


@dataclass(frozen=True)
class PrefixPlan:
    repository_root: str
    source_identity: str
    bank_identity: str
    prefix_identity: str
    case_ids: tuple[str, ...]
    roles: tuple[str, ...]
    native_ids: tuple[tuple[str, tuple[str, ...]], ...]
    case_h_identities: tuple[tuple[str, str], ...]
    members: tuple[PrefixMember, ...]
    metadata_receipts: tuple[dict, ...]
    status: str = "METADATA_AND_STAT_ONLY_PAYLOAD_UNVERIFIED"

    @property
    def admission_digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class CacheLoadAuthorization:
    authorization_id: str
    source_identity: str
    admission_digest: str
    case_ids: tuple[str, ...]
    roles: tuple[str, ...]
    max_members: int
    max_file_bytes: int
    max_tensor_elements: int
    max_resident_bytes: int
    verify_sha256: bool = True

    def __post_init__(self):
        if not self.authorization_id or not self.source_identity:
            raise ValueError("explicit future execution authorization/source identity required")
        _sha(self.admission_digest)
        _ids(self.case_ids, len(self.case_ids), "authorized cases")
        _ids(self.roles, len(self.roles), "authorized roles")
        if not self.case_ids or not self.roles:
            raise ValueError("explicit nonempty case/member-kind scope required")
        for value in (self.max_members, self.max_file_bytes, self.max_tensor_elements, self.max_resident_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("finite positive loading budgets required")
        if not isinstance(self.verify_sha256, bool):
            raise ValueError("explicit hash policy required")


def plan_prefix_admission(*, repository_root, bank_metadata: str, study_plan: str,
                          catalogue: str | None, case_ids: tuple[str, ...], roles: tuple[str, ...],
                          expected_bank_identity: str, expected_prefix_identity: str,
                          source_identity: str, metadata_byte_cap: int = 32_000_000,
                          metadata_record_cap: int = 100_000) -> PrefixPlan:
    """Read only explicitly named JSON metadata and path stats; no payload open.

    Planning does not assert actual cache integrity or authorize loading. Exact
    bank and prefix identities are supplied from the reviewed source lineage.
    """
    root = Path(repository_root).expanduser().resolve()
    _sha(expected_bank_identity)
    _sha(expected_prefix_identity)
    _ids(case_ids, len(case_ids), "requested cases")
    _ids(roles, len(roles), "requested roles")
    if not source_identity or not case_ids or not roles or not set(roles).issubset(ROLE_SHAPES):
        raise ValueError("explicit known source/case/member scope required")
    if ("local" in roles) != ("context" in roles):
        raise ValueError("local/context ordered prefixes must be admitted as a paired information source")
    bank, bank_receipt = _metadata(root, bank_metadata, metadata_byte_cap)
    study, study_receipt = _metadata(root, study_plan, metadata_byte_cap)
    if bank.get("schema") != PREFIX_SCHEMA or bank.get("identity") != expected_bank_identity:
        raise ValueError("unrecognized bank schema/identity")
    computed_bank = hashlib.sha256(json.dumps({k: v for k, v in bank.items() if k != "identity"},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    if computed_bank != expected_bank_identity:
        raise ValueError("complete bank metadata differs from its original canonical identity")
    spec = bank["image_spec"]
    render = spec["render_recipe"]
    if spec.get("frozen_prefix_identity") != expected_prefix_identity or spec.get("prefix_boundary") != "complete197_before_block11" or spec.get("prefix_tokens") != 1 or spec.get("spatial_tokens") != 196 or spec.get("embedding_dim") != 768:
        raise ValueError("bank is not the reviewed original image-only ordered prefix boundary")
    if spec.get("recipe") != "OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001" or render.get("token_order") != "row_major_y_then_x" or tuple(render.get("grid_hw", ())) != (14, 14) or render.get("physical_capture_claim") is not False:
        raise ValueError("unexpected prefix/render/physical-unit recipe")
    receipts = [bank_receipt, study_receipt]
    mapping = {}
    if catalogue is not None:
        data, receipt = _metadata(root, catalogue, metadata_byte_cap)
        receipts.append(receipt)
        records = data.get("records", [])
        if data.get("schema") != CATALOGUE_SCHEMA or len(records) > metadata_record_cap:
            raise ValueError("unknown/oversized retained-payload catalogue")
        for record in records:
            logical = Path(record["path"]).as_posix()
            if logical in mapping and mapping[logical] != record:
                raise ValueError("ambiguous canonical mapping")
            mapping[logical] = record
    members, native, hids = [], [], []
    for case in case_ids:
        if case not in bank["case_ids"] or case not in study["identity"]:
            raise ValueError("case missing from bank/source-plan identity")
        source = study["identity"][case]
        if source["H_identity"] != bank["cases"][case]:
            raise ValueError("case H identity mismatch")
        ids = tuple(source["support_ids"])
        _ids(ids, len(ids), "case native supports")
        if not ids:
            raise ValueError("empty native support universe")
        native.append((case, ids))
        hids.append((case, source["H_identity"]))
        expected_start = 0
        for shard in bank["shards"][case]:
            start, stop = shard["start"], shard["stop"]
            if not isinstance(start, int) or not isinstance(stop, int) or start != expected_start or not start < stop <= len(ids):
                raise ValueError("shard rows are not a complete ordered native partition")
            expected_start = stop
            for role in roles:
                item = shard["members"][role]
                shape = tuple(item["shape"])
                if shape != (stop - start,) + ROLE_SHAPES[role] or item["dtype"] != ROLE_DTYPES[role]:
                    raise ValueError("recorded member shape/dtype differs from its semantic role")
                _sha(item["sha256"])
                name = item["file"]
                if Path(name).name != name or "/" in name or "\\" in name or not name.endswith("_" + role + ".npy"):
                    raise ValueError("member must be a simple role-matched NPY name")
                logical = (Path(bank_metadata).parent / name).as_posix()
                logical_file = _inside(root, logical)
                resolved, canonical = logical, False
                if not logical_file.is_file():
                    record = mapping.get(logical)
                    if record is None or record.get("case") != case or record.get("role") != role or record.get("bytes") != item["bytes"] or record.get("declared_sha256") != item["sha256"]:
                        raise FileNotFoundError("missing logical member lacks a matching retained-canonical record: " + logical)
                    resolved, canonical = record["canonical_retained_physical_path"], True
                physical = _inside(root, resolved)
                if not physical.is_file() or physical.stat().st_size != item["bytes"]:
                    raise ValueError("resolved member missing/size mismatch; no implicit restore or alternative search")
                members.append(PrefixMember(case, role, start, stop, logical, resolved, item["bytes"],
                                            item["dtype"], shape, item["sha256"], canonical))
                if len(members) > metadata_record_cap:
                    raise ValueError("planned member cap exceeded")
        if expected_start != len(ids):
            raise ValueError("bank does not cover complete canonical native IDs")
    return PrefixPlan(str(root), source_identity, expected_bank_identity, expected_prefix_identity, case_ids, roles,
                      tuple(native), tuple(hids), tuple(members), tuple(receipts))


def _read_npy_bytes(raw: bytes, *, shape: tuple[int, ...], dtype: str, expected_sha256: str,
                    verify_sha256: bool, max_elements: int):
    if math.prod(shape) > max_elements:
        raise ValueError("array element budget exceeded")
    if verify_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("actual loaded member SHA256 differs from recorded identity")
    stream = io.BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        actual_shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=16_384)
    elif version == (2, 0):
        actual_shape, fortran, actual_dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=16_384)
    else:
        raise ValueError("unsupported NPY header version")
    if tuple(actual_shape) != shape or actual_dtype.str != dtype or actual_dtype.hasobject or fortran:
        raise ValueError("actual NPY layout/shape/dtype mismatch; pickle/object/Fortran layouts rejected")
    if stream.tell() + math.prod(shape) * actual_dtype.itemsize != len(raw):
        raise ValueError("NPY byte length mismatch or trailing payload")
    stream.seek(0)
    array = np.load(stream, allow_pickle=False, max_header_size=16_384)
    if not np.isfinite(array).all():
        raise ValueError("image evidence contains nonfinite values")
    return array


@dataclass(frozen=True)
class LoadedPrefixCase:
    case_id: str
    native_ids: tuple[str, ...]
    arrays: dict[str, Tensor]
    receipt: dict

    def as_evidence(self, geometry: SceneGeometry, identity: EvidenceIdentity, *, require_verified: bool = True) -> SceneEvidence:
        if require_verified and not self.receipt["actual_payload_hashes_verified"]:
            raise ValueError("size/header-only data is not admitted as hash-verified fitting evidence")
        if geometry.source_kind != "native_index" or geometry.native_ids != self.native_ids:
            raise ValueError("loaded prefixes require exact separately supplied native geometry/IDs")
        if identity.supervision_ancestry != "image_only":
            raise ValueError("original prefix adapter requires explicit image-only source ancestry")
        if "local" not in self.arrays or "context" not in self.arrays:
            raise ValueError("complete local/context prefixes required")
        local = self.arrays["local"]
        side_width = (2 if "geometry" in self.arrays else 0) + (6 if "rgb" in self.arrays else 0)
        assembled = 2 * local.shape[0] * local.shape[1] * (local.shape[2] + 2 + side_width)
        assembled += 2 * local.shape[0] * local.shape[1] + 2 * local.shape[1] * 2
        peak = sum(x.numel() * x.element_size() for x in self.arrays.values()) + 2 * assembled * local.element_size()
        if all(k in self.arrays for k in ("weights", "geometry", "rgb")):
            peak += sum(self.arrays[k].numel() * 8 for k in ("weights", "geometry", "rgb"))
        if peak > self.receipt["max_resident_bytes"]:
            raise ValueError("auxiliary assembly/immutable evidence copy exceeds explicit loading memory budget")
        side, names = [], []
        if "geometry" in self.arrays:
            side.append(self.arrays["geometry"])
            names.extend(("log_native_crop_mass", "valid_fraction"))
        if "rgb" in self.arrays:
            side.append(self.arrays["rgb"])
            names.extend(("local_rgb_mean_r", "local_rgb_mean_g", "local_rgb_mean_b", "context_rgb_mean_r", "context_rgb_mean_g", "context_rgb_mean_b"))
        if self.arrays["local"].device != geometry.unit_coordinates.device or self.arrays["local"].dtype != geometry.unit_coordinates.dtype:
            raise ValueError("explicit geometry/prefix dtype/device conversion required before assembly")
        identity = replace(identity,
            feature_recipe_id=identity.feature_recipe_id + ":prefix=" + self.receipt["prefix_identity"],
            provenance=identity.provenance + (
                "cache_source=" + self.receipt["source_identity"], "cache_case=" + self.case_id,
                "bank=" + self.receipt["bank_identity"], "prefix=" + self.receipt["prefix_identity"],
                "H_identity=" + self.receipt["H_identity"],
                "loaded_payload_sha_verified=" + str(self.receipt["actual_payload_hashes_verified"]),))
        exact_aux = None
        if all(k in self.arrays for k in ("weights", "geometry", "rgb")):
            exact_aux = NativePrefixAux(self.native_ids, self.arrays["weights"].to(torch.float64),
                                       self.arrays["geometry"].to(torch.float64), self.arrays["rgb"].to(torch.float64))
        return assemble_native_prefix_evidence(local_prefix=self.arrays["local"], context_prefix=self.arrays["context"],
                    local_patch_weights=None if "weights" not in self.arrays else self.arrays["weights"].to(local.dtype),
                    side_features=torch.cat(side, -1).to(local.dtype) if side else None,
                    side_feature_names=tuple(names), geometry=geometry, identity=identity, grid_shape=(14, 14),
                    exact_prefix_auxiliary=exact_aux)


def iter_loaded_prefix_cases(plan: PrefixPlan, authorization: CacheLoadAuthorization, *,
                             dtype: torch.dtype = torch.float32) -> Iterator[LoadedPrefixCase]:
    """Explicit future payload operation, streamed case by case, never restored.

    Caller authorization is a recorded assertion from the controlling workflow,
    not an independent permission service. Iterating this generator performs I/O.
    Do not retain yielded raw bundles after assembling immutable evidence unless
    their additional memory is separately budgeted. No default whole-bank load.
    """
    if dtype not in (torch.float32, torch.float64) or authorization.source_identity != plan.source_identity or authorization.admission_digest != plan.admission_digest:
        raise ValueError("loading source identity/dtype mismatch")
    if not set(plan.case_ids).issubset(authorization.case_ids) or not set(plan.roles).issubset(authorization.roles):
        raise ValueError("load plan exceeds explicitly authorized case/member kinds")
    total_bytes = sum(m.expected_bytes for m in plan.members)
    elements = sum(math.prod(m.expected_shape) for m in plan.members)
    if len(plan.members) > authorization.max_members or total_bytes > authorization.max_file_bytes or elements > authorization.max_tensor_elements:
        raise ValueError("planned selected load exceeds member/file-byte/element budget")
    root = Path(plan.repository_root).resolve()
    native_ids = dict(plan.native_ids)
    work = dict(file_bytes_read=0, members_loaded=0, actual_hash_bytes=0, finite_value_visits=0,
                output_tensor_bytes=0, canonical_members_used=0)
    itemsize = torch.empty((), dtype=dtype).element_size()
    for case in plan.case_ids:
        selected = [m for m in plan.members if m.case_id == case]
        expected_output = sum(math.prod(m.expected_shape) * (itemsize if m.role in ("local", "context") else np.dtype(m.expected_dtype).itemsize) for m in selected)
        largest_member = max(m.expected_bytes for m in selected)
        # Prices list+concatenation plus active bytes/header/array staging; excludes
        # previously retained caller evidence, which its controller must budget.
        if 3 * expected_output + 3 * largest_member > authorization.max_resident_bytes:
            raise ValueError("one-case conservative resident-buffer budget exceeded")
        chunks = {role: [] for role in plan.roles}
        member_receipts = []
        for member in selected:
            path = _inside(root, member.resolved_path)
            if path.stat().st_size != member.expected_bytes:
                raise ValueError("member changed since metadata planning")
            raw = path.read_bytes()
            work["file_bytes_read"] += len(raw)
            if len(raw) != member.expected_bytes:
                raise ValueError("member size changed during reading")
            array = _read_npy_bytes(raw, shape=member.expected_shape, dtype=member.expected_dtype,
                                   expected_sha256=member.recorded_sha256, verify_sha256=authorization.verify_sha256,
                                   max_elements=authorization.max_tensor_elements)
            tensor = torch.from_numpy(array).to(dtype=dtype) if member.role in ("local", "context") else torch.from_numpy(array)
            if member.role == "weights" and not bool((tensor >= 0).all()):
                raise ValueError("negative clipped-footprint weights")
            chunks[member.role].append((member.start, member.stop, tensor))
            work["members_loaded"] += 1
            work["actual_hash_bytes"] += len(raw) if authorization.verify_sha256 else 0
            work["finite_value_visits"] += array.size
            work["canonical_members_used"] += member.used_canonical
            member_receipts.append(dict(logical_path=member.logical_path, resolved_path=member.resolved_path,
                                        recorded_sha256=member.recorded_sha256,
                                        actual_sha256_verified=authorization.verify_sha256))
            del raw, array
        arrays = {}
        for role, pieces in chunks.items():
            pieces.sort(key=lambda x: x[0])
            end = 0
            for start, stop, _ in pieces:
                if start != end:
                    raise ValueError("loaded shard ordering gap/overlap")
                end = stop
            if end != len(native_ids[case]):
                raise ValueError("loaded case incomplete")
            arrays[role] = torch.cat([x[2] for x in pieces], 0)
            work["output_tensor_bytes"] += arrays[role].numel() * arrays[role].element_size()
        del chunks, pieces
        yield LoadedPrefixCase(case, native_ids[case], arrays,
            dict(authorization_id=authorization.authorization_id, source_identity=plan.source_identity,
                 bank_identity=plan.bank_identity, prefix_identity=plan.prefix_identity,
                 H_identity=dict(plan.case_h_identities)[case], actual_payload_hashes_verified=authorization.verify_sha256,
                 max_resident_bytes=authorization.max_resident_bytes,
                 status="LOADED_SELECTED_HASH_HEADER_VERIFIED" if authorization.verify_sha256 else "LOADED_HEADER_SIZE_ONLY_UNVERIFIED_HASH",
                 members=member_receipts, cumulative_work=dict(work), source_kind="native_index",
                 boundary="original image-only native prefixes; RGB means are not pixels; geometry columns are not XY"))
        # Drop this generator's case references before reading another case.
        # A caller retaining its yielded bundle must budget that memory separately.
        del arrays, member_receipts


def iter_prefix_evidence(plan: PrefixPlan, authorization: CacheLoadAuthorization, *,
                         geometries: dict[str, SceneGeometry], identities: dict[str, EvidenceIdentity],
                         dtype: torch.dtype = torch.float32) -> Iterator[SceneEvidence]:
    """Stream admitted cases into immutable evidence without retaining raw bundles.

    Geometries come from separately verified H-only coordinate joins. The stored
    bank geometry[N,2] is crop mass/validity, and is never mistaken for XY here.
    A controller must additionally budget all evidence objects it chooses to keep.
    """
    if set(geometries) != set(plan.case_ids) or set(identities) != set(plan.case_ids):
        raise ValueError("explicit per-case H-only geometry/identity mapping required")
    for case in plan.case_ids:
        if geometries[case].native_ids != dict(plan.native_ids)[case] or geometries[case].source_kind != "native_index":
            raise ValueError("canonical native geometry does not match planned prefix IDs")
        identities[case].require_fitting_ancestry(())
        n = len(dict(plan.native_ids)[case])
        side_width = (2 if "geometry" in plan.roles else 0) + (6 if "rgb" in plan.roles else 0)
        assembled_elements = 2 * n * 197 * (768 + 2 + side_width) + 2 * n * 197 + 2 * 197 * 2
        case_members = [m for m in plan.members if m.case_id == case]
        itemsize = torch.empty((), dtype=dtype).element_size()
        raw_output = sum(math.prod(m.expected_shape) * (itemsize if m.role in ("local", "context") else np.dtype(m.expected_dtype).itemsize) for m in case_members)
        peak = raw_output + 2 * assembled_elements * itemsize + 3 * max(m.expected_bytes for m in case_members)
        if all(k in plan.roles for k in ("weights", "geometry", "rgb")):
            peak += n * (196 + 2 + 6) * 8
        if peak > authorization.max_resident_bytes:
            raise ValueError("prefix auxiliary assembly plus immutable evidence clones exceed case memory budget")
    for loaded in iter_loaded_prefix_cases(plan, authorization, dtype=dtype):
        result = loaded.as_evidence(geometries[loaded.case_id], identities[loaded.case_id])
        del loaded
        yield result
        del result


def load_pooled_native_npz(*, repository_root, relative_path: str, case_id: str,
                           native_ids: tuple[str, ...], expected_bytes: int, recorded_sha256: str,
                           source_identity: str, authorization: CacheLoadAuthorization,
                           reorder_by_id: bool = False) -> tuple[dict[str, Tensor], dict]:
    """Explicit selected E0 pooled768 load; exact IDs/header/ZIP expansion bounds.

    Returns original image-only descriptors and coordinate arrays, never counts.
    It does not instantiate an atom measure or pick a geometry/calibration policy.
    """
    _sha(recorded_sha256)
    _ids(native_ids, len(native_ids), "pooled native IDs")
    if case_id not in authorization.case_ids or "pooled768" not in authorization.roles or source_identity != authorization.source_identity or authorization.admission_digest != recorded_sha256:
        raise ValueError("pooled load outside explicit authorization/source identity")
    if expected_bytes > authorization.max_file_bytes or authorization.max_members < 4:
        raise ValueError("pooled archive budget exceeded")
    if not native_ids or len(native_ids) * (768 + 2 + 2 + 1) > authorization.max_tensor_elements:
        raise ValueError("pooled element budget exceeded")
    root = Path(repository_root).expanduser().resolve()
    path = _inside(root, relative_path)
    if path.stat().st_size != expected_bytes:
        raise ValueError("pooled archive size mismatch")
    raw = path.read_bytes()
    if len(raw) != expected_bytes or authorization.verify_sha256 and hashlib.sha256(raw).hexdigest() != recorded_sha256:
        raise ValueError("pooled archive actual size/hash mismatch")
    expected = {"embeddings.npy", "spot_ids.npy", "pixel_xy.npy", "grid_xy.npy"}
    result = {}
    actual_ids = None
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        if len(infos) != 4 or {x.filename for x in infos} != expected or any(x.flag_bits & 1 for x in infos):
            raise ValueError("unexpected/encrypted NPZ member; only declared image fields admitted")
        uncompressed = sum(x.file_size for x in infos)
        if 3 * (uncompressed + len(raw)) > authorization.max_resident_bytes:
            raise ValueError("pooled ZIP expansion/resident budget exceeded")
        n = len(native_ids)
        for info in infos:
            data = archive.read(info)
            stream = io.BytesIO(data)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dt = np.lib.format.read_array_header_1_0(stream, max_header_size=16_384)
            elif version == (2, 0):
                shape, fortran, dt = np.lib.format.read_array_header_2_0(stream, max_header_size=16_384)
            else:
                raise ValueError("unsupported pooled NPY version")
            expected_shape = (n,) if info.filename == "spot_ids.npy" else ((n, 768) if info.filename == "embeddings.npy" else (n, 2))
            if tuple(shape) != expected_shape or fortran or dt.hasobject or math.prod(shape) > authorization.max_tensor_elements or stream.tell() + math.prod(shape) * dt.itemsize != len(data):
                raise ValueError("pooled NPY header/shape/storage mismatch before allocation")
            if info.filename == "spot_ids.npy" and dt.kind != "U":
                raise ValueError("original pooled IDs require Unicode, never pickle/object data")
            if info.filename == "embeddings.npy" and dt.str != "<f4":
                raise ValueError("original pooled768 embedding dtype must be float32")
            if info.filename not in ("spot_ids.npy", "embeddings.npy") and dt.kind not in "fi":
                raise ValueError("pooled coordinate dtype must be numeric")
            stream.seek(0)
            arr = np.load(stream, allow_pickle=False, max_header_size=16_384)
            if not isinstance(arr, np.ndarray) or arr.dtype.hasobject or arr.size > authorization.max_tensor_elements:
                raise ValueError("pooled member object/type/element cap violation")
            if info.filename == "spot_ids.npy":
                actual_ids = tuple(str(x) for x in arr.tolist())
                _ids(actual_ids, n, "actual pooled IDs")
                if set(actual_ids) != set(native_ids) or (actual_ids != native_ids and not reorder_by_id):
                    raise ValueError("pooled support IDs/order mismatch; an explicit exact-ID reorder may be requested")
            else:
                shape = (n, 768) if info.filename == "embeddings.npy" else (n, 2)
                if arr.shape != shape or arr.dtype.kind not in "fi" or not np.isfinite(arr).all():
                    raise ValueError("pooled evidence/coordinate shape or finite-value mismatch")
                result[info.filename[:-4]] = torch.from_numpy(arr.copy())
    permutation = list(range(len(native_ids)))
    if actual_ids != native_ids:
        lookup = {name: j for j, name in enumerate(actual_ids)}
        permutation = [lookup[name] for name in native_ids]
        order = torch.tensor(permutation, dtype=torch.long)
        result = {name: value[order] for name, value in result.items()}
    return result, dict(authorization_id=authorization.authorization_id, source_identity=source_identity,
                        path=relative_path, bytes_read=len(raw), recorded_sha256=recorded_sha256,
                        actual_sha256_verified=authorization.verify_sha256, source_kind="native_index",
                        native_ids=native_ids, exact_id_reorder=permutation,
                        boundary="pooled native-crop vectors; coordinate convention/calibration requires separate declared geometry")


@dataclass(frozen=True)
class OriginalTailMember:
    backbone_key: str
    tail_key: str
    path: str
    shape: tuple[int, ...]
    expected_bytes: int
    recorded_sha256: str


@dataclass(frozen=True)
class OriginalTailPlan:
    repository_root: str
    source_identity: str
    origin: OriginalTailProvenance
    members: tuple[OriginalTailMember, ...]
    metadata_receipts: tuple[dict, ...]
    status: str = "SOURCE_GAP_UNTIL_SELECTED_ORIGINAL_TENSORS_ARE_VERIFIED"

    @property
    def admission_digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plan_original_tail(*, repository_root, ancestry_bundle: str, prefix_bank_metadata: str,
                       expected_prefix_identity: str, expected_initial_tail_identity: str,
                       source_identity: str, metadata_byte_cap: int = 32_000_000) -> OriginalTailPlan:
    """Metadata/stat plan selecting only 14 ORIGINAL ancestry parameters.

    The model inventory is intentionally never a material source, irrespective of
    train/eval flags. No full backbone construction, torch.load or tensor load.
    """
    root = Path(repository_root).expanduser().resolve()
    bundle, br = _metadata(root, ancestry_bundle, metadata_byte_cap)
    bank, kr = _metadata(root, prefix_bank_metadata, metadata_byte_cap)
    if bundle.get("schema") != "virtualst.image_context_measure.bundle.v002" or bundle.get("architecture") != "retained_kaiko" or bank.get("schema") != PREFIX_SCHEMA:
        raise ValueError("original retained-Kaiko ancestry and prefix metadata required")
    spec, bank_spec = bundle["image_spec"], bank["image_spec"]
    for name, expected in (("frozen_prefix_identity", expected_prefix_identity), ("initial_tail_identity", expected_initial_tail_identity)):
        if spec.get(name) != expected or bank_spec.get(name) != expected:
            raise ValueError("original ancestry/prefix identity mismatch")
    base = spec["base_reference"]
    if base != bank_spec["base_reference"]:
        raise ValueError("original ancestry/base reference mismatch")
    origin = OriginalTailProvenance(source_identity, expected_prefix_identity, expected_initial_tail_identity,
        base["weight_sha256"], base["vision_transformer_sha256"], br["sha256"],
        ("inventory namespace=ancestry; never model", ancestry_bundle, prefix_bank_metadata,
         "license=" + base["license_path"], "license_sha256=" + base["license_sha256"],
         "source inspection: RoleTail + pinned timm block/attention/MLP/LayerNorm; float32 eps1e-6"))
    records = bundle["inventory"]["ancestry"]
    selected = []
    for tail_key, shape in TAIL_SHAPES.items():
        key = "blocks.11." + tail_key[len("block."):] if tail_key.startswith("block.") else tail_key
        record = records.get(key)
        if record is None or tuple(record["shape"]) != shape or record["dtype"] != "float32":
            raise ValueError("complete full-width original ancestry layout required")
        _sha(record["sha256"])
        filename = record["file"]
        if Path(filename).name != filename or not filename.startswith("ancestry_") or not filename.endswith(".npy"):
            raise ValueError("only original ancestry NPY records are eligible")
        relative = (Path(ancestry_bundle).parent / filename).as_posix()
        path = _inside(root, relative)
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise ValueError("selected original ancestry member missing or stat mismatch")
        selected.append(OriginalTailMember(key, tail_key, relative, shape, record["bytes"], record["sha256"]))
    return OriginalTailPlan(str(root), source_identity, origin, tuple(selected), (br, kr))


def load_original_tail_state(plan: OriginalTailPlan, authorization: CacheLoadAuthorization) -> tuple[dict[str, Tensor], OriginalTailProvenance, dict]:
    """Explicit future selected-original-weight load; never runs an encoder."""
    if authorization.source_identity != plan.source_identity or authorization.admission_digest != plan.admission_digest or authorization.case_ids != ("original_image_only",) or authorization.roles != ("original_ancestry_tail",) or not authorization.verify_sha256:
        raise ValueError("explicit hash-verified ORIGINAL ancestry authorization required")
    size = sum(m.expected_bytes for m in plan.members)
    elements = sum(math.prod(m.shape) for m in plan.members)
    if len(plan.members) > authorization.max_members or size > authorization.max_file_bytes or elements > authorization.max_tensor_elements or 3 * size + 3 * max(m.expected_bytes for m in plan.members) > authorization.max_resident_bytes:
        raise ValueError("selected original-tail material exceeds finite loading budget")
    root, state = Path(plan.repository_root), {}
    for member in plan.members:
        path = _inside(root, member.path)
        if path.stat().st_size != member.expected_bytes:
            raise ValueError("original ancestry changed after planning")
        raw = path.read_bytes()
        if len(raw) != member.expected_bytes:
            raise ValueError("original ancestry size changed while reading")
        array = _read_npy_bytes(raw, shape=member.shape, dtype="<f4", expected_sha256=member.recorded_sha256,
                               verify_sha256=True, max_elements=authorization.max_tensor_elements)
        state[member.tail_key] = torch.from_numpy(array)
        del raw, array
    actual = tail_state_identity(state)
    if actual != plan.origin.initial_tail_identity:
        raise ValueError("selected bytes are not the recorded original tail; no trained-state substitution")
    return state, plan.origin, dict(authorization_id=authorization.authorization_id, source_identity=plan.source_identity,
        file_bytes_read=size, file_hash_bytes=size, raw_parameter_hash_bytes=elements * 4, selected_members=len(plan.members),
        initial_tail_identity=actual, status="SELECTED_ORIGINAL_MATERIAL_VERIFIED_NO_ENCODER_EXECUTION")
