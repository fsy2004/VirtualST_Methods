"""Live, count-free disk prefix shards for the native finite-gradient replay.

Only ``build`` creates a store. Files are not a saved-model/loading interface:
the returned object binds the original source and encoder for its whole lifetime.
The work limit bounds declared block buffers, not arbitrary backbone internals,
the Python allocator, process RSS, or the resident source/base model.
"""
from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import struct

import numpy as np
import torch

from virtualst.native_query_v001.contracts import NativeHOnlyBatch
from virtualst.native_query_v001.encoder import NativeImageEncoder, BOUNDARY
from .contracts import StreamLimits, canonical, plain, check_deadline


_TOKEN = object()
_SCHEMA = "virtualst.native_response_stream.prefix.v001"
_HEADER_LIMIT = 4096
_METADATA_LIMIT = 16 * 1024**2
_HASH_CHUNK = 64 * 1024


def _header(shape, dtype):
    """One exact bounded NPY1 header; replay accepts these bytes only."""
    dtype = np.dtype(dtype)
    text = repr(dict(descr=dtype.str, fortran_order=False, shape=tuple(shape))).encode("ascii")
    padding = (-(10 + len(text) + 1)) % 64
    body = text + b" " * padding + b"\n"
    if len(body) > _HEADER_LIMIT:
        raise ValueError("Bounded plain NPY header required")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(body)) + body


def _ledger():
    return dict(build_attempts=1, build_returns=0, prefix_batch_attempts=0,
        prefix_batch_returns=0, prefix_support_attempts=0, prefix_support_returns=0,
        replay_attempts=0, replay_returns=0, replay_support_attempts=0,
        replay_support_returns=0, shard_write_attempts=0, shard_write_returns=0,
        shard_write_bytes=0, shard_read_attempts=0, shard_read_returns=0,
        shard_read_bytes=0, manifest_read_calls=0, manifest_read_bytes=0,
        manifest_write_bytes=0, digest_calls=0, digest_bytes=0,
        prefix_internal_digest_calls_completed=0, prefix_internal_digest_bytes_completed=0,
        prefix_internal_digest_partial_unknown=False, max_prefix_supports=0,
        max_replay_supports=0, max_replay_supports_attempted=0,
        max_known_work_bytes=0, max_proposed_work_bytes=0, prefix_bytes=0,
        work_bound="declared_block_buffers_excludes_backbone_internal_activations_and_RSS")


def _digest_parts(parts, costs):
    costs["digest_calls"] += 1
    digest = sha256()
    for part in parts:
        digest.update(part)
        costs["digest_bytes"] += len(part)
    return digest.hexdigest()


def _tensor_digest(value, costs):
    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("Contiguous CPU image state required by bounded hash recipe")
    prefix = canonical([str(value.dtype), list(value.shape)])
    raw = memoryview(value.detach().numpy()).cast("B")
    return _digest_parts((prefix, raw), costs)


def _topology(encoder):
    state = list(encoder.backbone.named_parameters()) + list(encoder.backbone.named_buffers())
    return tuple((name, id(value), tuple(value.shape), value.dtype, value.device,
                  value.requires_grad) for name, value in state)


def _selected_versions(encoder):
    return tuple((name, id(value), value._version) for name, value in
        list(encoder.backbone.named_parameters()) + list(encoder.backbone.named_buffers())
        if encoder._selected(name))


def _encoder_check(encoder, role):
    if type(encoder) is not NativeImageEncoder:
        raise TypeError("Exact native image encoder required")
    if role not in ("adaptive", "reference") or type(role) is not str:
        raise ValueError("Explicit adaptive/reference prefix role required")
    if encoder.compute_device != torch.device("cpu") or encoder.adapt_late is not (role == "adaptive"):
        raise ValueError("Native CPU32 encoder and matching adaptation role required")
    encoder._check_frozen()
    if any(module.training for module in encoder.modules()):
        raise ValueError("Canonical eval flags must be preserved before prefix work")
    for name, value in encoder.backbone.named_parameters():
        if value.requires_grad is not (role == "adaptive" and encoder._selected(name)):
            raise ValueError("Canonical selected/frozen requires_grad flags changed")
    for _, value in list(encoder.backbone.named_parameters()) + list(encoder.backbone.named_buffers()):
        if value.device.type != "cpu" or not value.is_contiguous() or (
                value.is_floating_point() and value.dtype != torch.float32):
            raise ValueError("Contiguous CPU32 native image state required")


def _metadata(source):
    source.validate()
    meta = plain(source.describe())
    required = ("case_id", "patient_id", "support_ids", "input_recipe_id",
                "geometry_feature_names", "identity")
    if type(meta) is not dict or any(key not in meta for key in required):
        raise ValueError("Complete original H-only source metadata required")
    for key in ("case_id", "patient_id", "input_recipe_id"):
        if type(meta[key]) is not str or not meta[key] or len(meta[key]) > 512:
            raise ValueError("Bounded explicit original source identities required")
    for key in ("support_ids", "geometry_feature_names"):
        values = meta[key]
        if (type(values) is not list or not values or len(set(values)) != len(values)
                or any(type(value) is not str or not value or len(value) > 512 for value in values)):
            raise ValueError("Complete ordered distinct source roster/features required")
    if "log_native_mass" not in meta["geometry_feature_names"]:
        raise ValueError("Original native support mass geometry required")
    if (type(meta["identity"]) is not str or len(meta["identity"]) != 64
            or any(c not in "0123456789abcdef" for c in meta["identity"])):
        raise ValueError("Content-bound source identity required")
    return meta


def _work_bytes(rows, embedding, geometry):
    view = rows * 3 * 224 * 224 * 4
    prefix = rows * 197 * embedding * 4
    weight = rows * 196 * 8
    batch = 2 * view + weight + rows * 196 * 2 * 8 + rows * geometry * 8
    # Source block, cat views, full + cloned prefix and temporary digest bytes.
    build = batch + 2 * view + 8 * prefix + max(view, prefix) + weight + 4 * _HEADER_LIMIT
    # Three owned arrays, late input/output buffers, CPU64 weighted reduction.
    replay = 6 * prefix + 2 * weight + rows * 196 * embedding * 8 + rows * embedding * 24 + 4 * _HEADER_LIMIT
    return dict(build=build, replay=replay)


def _work_guard(amount, limits, costs):
    costs["max_proposed_work_bytes"] = max(costs["max_proposed_work_bytes"], amount)
    if amount > limits.max_work_bytes:
        raise ValueError("Declared prefix/replay block workspace exceeds max_work_bytes")
    costs["max_known_work_bytes"] = max(costs["max_known_work_bytes"], amount)


def _file_signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _open_shard(directory, record):
    path = directory / record["file"]
    if path.is_symlink():
        raise ValueError("Prefix shards must be owned regular files")
    handle = path.open("rb")
    try:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != record["file_bytes"]:
            raise ValueError("Prefix shard size/type changed")
        return handle, _file_signature(info)
    except BaseException:
        handle.close()
        raise


def _verify_file(directory, record, costs, limits, deadline):
    costs["shard_read_attempts"] += 1
    with _open_shard(directory, record)[0] as handle:
        before = _file_signature(os.fstat(handle.fileno()))
        expected = _header(record["shape"], record["dtype"])
        head = handle.read(len(expected))
        costs["shard_read_bytes"] += len(head)
        if head != expected:
            raise ValueError("Exact bounded prefix NPY header changed")
        costs["digest_calls"] += 1
        digest = sha256(head)
        costs["digest_bytes"] += len(head)
        while True:
            check_deadline(deadline)
            part = handle.read(min(_HASH_CHUNK, limits.max_work_bytes))
            costs["shard_read_bytes"] += len(part)
            if not part:
                break
            digest.update(part)
            costs["digest_bytes"] += len(part)
        if digest.hexdigest() != record["sha256"] or _file_signature(os.fstat(handle.fileno())) != before:
            raise ValueError("Prefix shard content/hash changed")
    costs["shard_read_returns"] += 1


def _read_array(directory, record, costs, deadline):
    """No pickle/np.load/header-directed allocation: shapes come from live build."""
    check_deadline(deadline)
    costs["shard_read_attempts"] += 1
    handle, before = _open_shard(directory, record)
    with handle:
        expected = _header(record["shape"], record["dtype"])
        head = handle.read(len(expected))
        costs["shard_read_bytes"] += len(head)
        if head != expected:
            raise ValueError("Exact bounded prefix NPY header changed")
        array = np.empty(record["shape"], dtype=np.dtype(record["dtype"]))
        raw = memoryview(array).cast("B")
        offset = 0
        while offset < len(raw):
            check_deadline(deadline)
            received = handle.readinto(raw[offset:offset + _HASH_CHUNK])
            if not received:
                raise ValueError("Truncated prefix array")
            costs["shard_read_bytes"] += received
            offset += received
        digest = _digest_parts((head, raw), costs)
        if digest != record["sha256"] or _file_signature(os.fstat(handle.fileno())) != before:
            raise ValueError("Prefix shard content/hash changed during load")
        if not bool(np.isfinite(array).all()):
            raise ValueError("Finite prefix arrays required")
    check_deadline(deadline)
    costs["shard_read_returns"] += 1
    return array


def _write_array(directory, record, array, costs):
    if (array.dtype.str != record["dtype"] or list(array.shape) != record["shape"]
            or not array.flags.c_contiguous or not bool(np.isfinite(array).all())):
        raise ValueError("Exact finite contiguous prefix shard array required")
    head = _header(record["shape"], record["dtype"])
    costs["shard_write_attempts"] += 1
    handle = (directory / record["file"]).open("xb")
    try:
        handle.write(head)
        raw = memoryview(array).cast("B")
        for offset in range(0, len(raw), _HASH_CHUNK):
            handle.write(raw[offset:offset + _HASH_CHUNK])
        handle.flush()
        if handle.tell() != record["file_bytes"]:
            raise ValueError("Prefix shard write size mismatch")
    finally:
        costs["shard_write_bytes"] += handle.tell()
        handle.close()
    record["sha256"] = _digest_parts((head, memoryview(array).cast("B")), costs)
    costs["shard_write_returns"] += 1


class PrefixStore:
    """Typed live source/encoder binding; no disk restoration API is offered."""

    def __init__(self, token, *, source, encoder, role, directory, limits, metadata,
                 manifest, manifest_bytes, costs, topology, modules, frozen_versions):
        if token is not _TOKEN:
            raise TypeError("Use PrefixStore.build with the original live source/encoder")
        self._source = source
        self._encoder = encoder
        self._role = role
        self._directory = directory
        self._limits = limits
        self._metadata = metadata
        self._manifest = manifest
        self._manifest_bytes = manifest_bytes
        self._identity = _digest_parts((manifest_bytes,), costs)
        self._costs = costs
        self._topology = topology
        self._modules = modules
        self._frozen_versions = frozen_versions
        self._block_map = {(item["start"], item["stop"]): item for item in manifest["shards"]}
        self._closed = False
        info = directory.stat()
        self._directory_owner = (info.st_dev, info.st_ino)

    @property
    def encoder(self):
        return self._encoder

    @property
    def source(self):
        return self._source

    @property
    def role(self):
        return self._role

    @property
    def identity(self):
        return self._identity

    @property
    def costs(self):
        return plain(self._costs)

    @classmethod
    def build(cls, source, encoder, *, role, directory, limits, deadline=float("inf")):
        if cls is not PrefixStore or type(limits) is not StreamLimits:
            raise TypeError("Exact live PrefixStore and StreamLimits required")
        directory = Path(directory).absolute()
        # Existing roots (including empty ones) belong to their original owner.
        directory.mkdir(parents=True, exist_ok=False)
        costs = _ledger()
        try:
            check_deadline(deadline)
            if torch.is_inference_mode_enabled():
                raise ValueError("Ordinary no_grad is required for native reusable prefixes")
            _encoder_check(encoder, role)
            meta = _metadata(source)
            metadata_bytes = len(canonical(meta))
            if metadata_bytes > min(_METADATA_LIMIT, limits.max_work_bytes):
                raise ValueError("Bounded original source metadata required")
            topology = _topology(encoder)
            modules = tuple((name, id(module)) for name, module in encoder.named_modules())
            frozen_versions = encoder._frozen_versions()
            frozen = {}
            for name, value in encoder._frozen_state().items():
                check_deadline(deadline)
                spec = dict(shape=list(value.shape), dtype=str(value.dtype), sha256=_tensor_digest(value, costs))
                if spec != encoder._frozen_manifest[name]:
                    raise ValueError("Frozen image bytes differ from the declared base")
                frozen[name] = spec
            n, embedding = len(meta["support_ids"]), encoder.embedding_dim
            shards = []
            npy_bytes = 0
            for index, start in enumerate(range(0, n, limits.support_block)):
                stop = min(start + limits.support_block, n)
                work = _work_bytes(stop - start, embedding, len(meta["geometry_feature_names"]))
                _work_guard(max(work.values()) + metadata_bytes, limits, costs)
                item = dict(start=start, stop=stop, workspace_bytes=work,
                            prefix_metadata_identity="0" * 64, arrays={})
                for name, shape, dtype in (("local", (stop-start, 197, embedding), "<f4"),
                        ("context", (stop-start, 197, embedding), "<f4"),
                        ("weights", (stop-start, 196), "<f8")):
                    data_bytes = math.prod(shape) * np.dtype(dtype).itemsize
                    file_bytes = len(_header(shape, dtype)) + data_bytes
                    item["arrays"][name] = dict(file=f"{index:08d}.{name}.npy", shape=list(shape),
                        dtype=dtype, data_bytes=data_bytes, file_bytes=file_bytes, sha256="0" * 64)
                    npy_bytes += file_bytes
                shards.append(item)
                if npy_bytes > limits.max_prefix_bytes:
                    raise ValueError("Prefix array/header bytes exceed max_prefix_bytes")
            manifest = dict(schema=_SCHEMA, boundary=BOUNDARY, source=meta, role=role,
                encoder_architecture=encoder.architecture(), frozen=frozen, shards=shards,
                image_dtype="float32", feature_dtype="float64", device="cpu",
                limits=plain(limits.__dict__), npy_bytes=npy_bytes, total_prefix_bytes=0)
            # Fixed point only changes the number of decimal digits in this field.
            while True:
                draft = canonical(manifest)
                total = npy_bytes + len(draft)
                if manifest["total_prefix_bytes"] == total:
                    break
                manifest["total_prefix_bytes"] = total
            if len(draft) > min(_METADATA_LIMIT, limits.max_work_bytes):
                raise ValueError("Bounded plain prefix manifest required")
            if total > limits.max_prefix_bytes:
                raise ValueError("Prefix arrays, NPY headers and manifest exceed max_prefix_bytes")
            manifest_size = len(draft)
            del draft
            for item in shards:
                _work_guard(max(item["workspace_bytes"].values()) + manifest_size, limits, costs)
            for item in shards:
                check_deadline(deadline)
                source.validate()
                _encoder_check(encoder, role)
                if _topology(encoder) != topology or encoder._frozen_versions() != frozen_versions:
                    raise ValueError("Image/source binding changed during prefix construction")
                rows = item["stop"] - item["start"]
                _work_guard(max(item["workspace_bytes"].values()) + manifest_size, limits, costs)
                batch = source.read_batch(item["start"], item["stop"])
                if (type(batch) is not NativeHOnlyBatch or batch.case_id != meta["case_id"]
                        or batch.patient_id != meta["patient_id"]
                        or list(batch.support_ids) != meta["support_ids"][item["start"]:item["stop"]]
                        or batch.input_recipe_id != meta["input_recipe_id"]
                        or list(batch.geometry_feature_names) != meta["geometry_feature_names"]):
                    raise ValueError("Source block must preserve the complete original roster/recipe")
                costs["prefix_batch_attempts"] += 1
                costs["prefix_support_attempts"] += rows
                costs["max_prefix_supports"] = max(costs["max_prefix_supports"], rows)
                try:
                    with torch.no_grad():
                        cache = encoder.prefix_cache(batch)
                except BaseException:
                    costs["prefix_internal_digest_partial_unknown"] = True
                    raise
                costs["prefix_batch_returns"] += 1
                costs["prefix_support_returns"] += rows
                encoder._validate_cache(batch, cache)
                cache_metadata_bytes = canonical(cache.metadata)
                item["prefix_metadata_identity"] = _digest_parts((cache_metadata_bytes,), costs)
                # Charge the exact successful old-prefix digest recipe separately.
                tensors = [getattr(batch, name) for name in ("local_views", "context_views",
                    "native_weights", "token_positions", "geometry")] + [cache._local, cache._context]
                costs["prefix_internal_digest_calls_completed"] += len(tensors)
                costs["prefix_internal_digest_bytes_completed"] += sum(
                    len(canonical([str(value.dtype), list(value.shape)])) + value.numel()*value.element_size()
                    for value in tensors)
                for name, value in (("local", cache._local), ("context", cache._context),
                                    ("weights", batch.native_weights)):
                    if value.device.type != "cpu" or not value.is_contiguous():
                        raise ValueError("Owned CPU contiguous prefix data required")
                    _write_array(directory, item["arrays"][name], value.detach().numpy(), costs)
                del tensors, value, cache, batch
                source.validate()
                if plain(source.describe()) != meta:
                    raise ValueError("Original source identity changed during prefix construction")
                check_deadline(deadline)
            _encoder_check(encoder, role)
            if (_topology(encoder) != topology or encoder._frozen_versions() != frozen_versions
                    or tuple((name, id(module)) for name, module in encoder.named_modules()) != modules):
                raise ValueError("Frozen image topology changed during prefix construction")
            for item in shards:
                for record in item["arrays"].values():
                    _verify_file(directory, record, costs, limits, deadline)
            source.validate()
            if plain(source.describe()) != meta:
                raise ValueError("Original source identity changed before prefix completion")
            for name, value in encoder._frozen_state().items():
                if _tensor_digest(value, costs) != frozen[name]["sha256"]:
                    raise ValueError("Frozen image bytes changed during prefix construction")
            final = canonical(manifest)
            if len(final) != manifest_size or npy_bytes + len(final) != total:
                raise ValueError("Prefix metadata changed its prechecked bounded size")
            check_deadline(deadline)
            # Completion manifest is last and atomically installed in our exclusive root.
            with (directory / "manifest.pending").open("xb") as handle:
                handle.write(final)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(directory / "manifest.pending", directory / "manifest.json")
            costs["manifest_write_bytes"] = len(final)
            costs["prefix_bytes"] = total
            result = cls(_TOKEN, source=source, encoder=encoder, role=role, directory=directory,
                limits=limits, metadata=meta, manifest=manifest, manifest_bytes=final, costs=costs,
                topology=topology, modules=modules, frozen_versions=frozen_versions)
            costs["build_returns"] = 1
            return result
        except BaseException as error:
            for name in ("manifest.json", "manifest.pending"):
                path = directory / name
                if path.exists():
                    path.unlink()
            failure = dict(schema=_SCHEMA, status="FAILED_UNLOADABLE", error_type=type(error).__name__,
                           error=str(error)[:1024], costs=costs)
            try:
                with (directory / "FAILED").open("xb") as handle:
                    handle.write(canonical(failure))
            except OSError:
                pass  # Preserve the original build exception if failure-receipt I/O also fails.
            raise

    def describe(self):
        return plain(dict(schema=_SCHEMA, identity=self.identity, boundary=BOUNDARY,
            source_identity=self._metadata["identity"], role=self.role,
            case_id=self._metadata["case_id"], patient_id=self._metadata["patient_id"],
            support_ids=self._metadata["support_ids"], input_recipe_id=self._metadata["input_recipe_id"],
            geometry_feature_names=self._metadata["geometry_feature_names"],
            embedding_dim=self._manifest["encoder_architecture"]["embedding_dim"],
            feature_shape=[len(self._metadata["support_ids"]), 2*self._manifest["encoder_architecture"]["embedding_dim"]],
            local_prefix_shape=[len(self._metadata["support_ids"]), 197, self._manifest["encoder_architecture"]["embedding_dim"]],
            context_prefix_shape=[len(self._metadata["support_ids"]), 197, self._manifest["encoder_architecture"]["embedding_dim"]],
            prefix_bytes=self._manifest["total_prefix_bytes"], closed=self._closed,
            image_dtype="float32", feature_dtype="float64", device="cpu",
            disk_restoration_supported=False))

    def blocks(self):
        return tuple(self._block_map)

    def _live(self, deadline):
        check_deadline(deadline)
        if self._closed or self._encoder is None or self._source is None:
            raise ValueError("Prefix store is closed")
        _encoder_check(self._encoder, self._role)
        if (_topology(self._encoder) != self._topology
                or self._encoder._frozen_versions() != self._frozen_versions
                or self._encoder.architecture() != self._manifest["encoder_architecture"]
                or tuple((name, id(module)) for name, module in self._encoder.named_modules()) != self._modules):
            raise ValueError("Bound encoder frozen topology/flags changed")
        self._source.validate()
        if plain(self._source.describe()) != self._metadata:
            raise ValueError("Bound original source identity changed")
        if self._directory.is_symlink() or not self._directory.is_dir() or (self._directory / "FAILED").exists():
            raise ValueError("Complete owned prefix directory required")
        info = self._directory.stat()
        if (info.st_dev, info.st_ino) != self._directory_owner:
            raise ValueError("Exclusive prefix directory owner changed")
        path = self._directory / "manifest.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Complete owned prefix manifest required")
        self._costs["manifest_read_calls"] += 1
        with path.open("rb") as handle:
            value = handle.read(len(self._manifest_bytes) + 1)
        self._costs["manifest_read_bytes"] += len(value)
        if value != self._manifest_bytes:
            raise ValueError("Bound prefix manifest changed")

    def validate(self):
        self._live(float("inf"))
        for name, value in self._encoder._frozen_state().items():
            if _tensor_digest(value, self._costs) != self._manifest["frozen"][name]["sha256"]:
                raise ValueError("Bound frozen image bytes changed")
        expected = {"manifest.json"}
        for item in self._manifest["shards"]:
            for record in item["arrays"].values():
                expected.add(record["file"])
                _verify_file(self._directory, record, self._costs, self._limits, float("inf"))
        if {value.name for value in self._directory.iterdir()} != expected:
            raise ValueError("Exclusive prefix directory contents changed")
        self._live(float("inf"))

    def features(self, start, stop, *, deadline=float("inf")):
        self._costs["replay_attempts"] += 1
        if type(start) is not int or type(stop) is not int or (start, stop) not in self._block_map:
            raise ValueError("Only exact stored contiguous block boundaries may replay")
        if torch.is_inference_mode_enabled():
            raise ValueError("Ordinary no_grad/grad native replay required")
        self._live(deadline)
        item = self._block_map[(start, stop)]
        rows = stop - start
        self._costs["replay_support_attempts"] += rows
        self._costs["max_replay_supports_attempted"] = max(self._costs["max_replay_supports_attempted"], rows)
        _work_guard(item["workspace_bytes"]["replay"] + len(self._manifest_bytes), self._limits, self._costs)
        selected = _selected_versions(self._encoder)
        arrays = {name: _read_array(self._directory, record, self._costs, deadline)
                  for name, record in item["arrays"].items()}
        self._live(deadline)
        local = torch.from_numpy(arrays["local"])
        context = torch.from_numpy(arrays["context"])
        weights = torch.from_numpy(arrays["weights"])
        if bool((weights < 0).any()) or bool((weights.sum(1) <= 0).any()):
            raise ValueError("Nonnegative native weights and positive row mass required")
        # This is the genuine complete197 late forward, never an old-cache transplant.
        self._costs["max_replay_supports"] = max(self._costs["max_replay_supports"], rows)
        late = self._encoder.backbone.norm(self._encoder.backbone.blocks[11](local))
        if tuple(late.shape) != tuple(local.shape) or late.dtype != torch.float32 or late.device.type != "cpu":
            raise ValueError("Complete native CPU32 late sequence required")
        normalized = weights / weights.sum(dim=1, keepdim=True)
        weighted = (late[:, 1:] * normalized[:, :, None]).sum(dim=1)
        result = torch.cat((weighted, context[:, 0, :]), dim=1).to(torch.float64)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Finite CPU64 native adaptive features required")
        self._live(deadline)
        if _selected_versions(self._encoder) != selected:
            raise ValueError("Selected image state changed within one replay call")
        self._costs["replay_returns"] += 1
        self._costs["replay_support_returns"] += rows
        return result

    def close(self):
        self._closed = True
        self._source = None
        self._encoder = None
