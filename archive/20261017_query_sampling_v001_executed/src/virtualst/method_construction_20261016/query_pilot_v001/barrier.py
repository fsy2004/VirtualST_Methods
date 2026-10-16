"""Persisted-artifact barrier preceding the four held-truth provider roles.

The caller supplies the complete required ID sets from its frozen runner protocol.
This module verifies exact registration, real file bytes and ordering; it cannot
infer H-only semantics, forecast-array contents, scientific validity, or whether
the caller omitted a protocol requirement from those constructor arguments.
No file discovery, NumPy/CSV decoding, truth normalization or provider inspection
occurs here. Hash verification is point-in-time; external filesystem writers and
direct provider bypass are outside this in-process gate's control.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from threading import RLock
from types import MappingProxyType


HELD_CASE_IDS = ("E1", "F1", "G2", "H1")
_RECEIPT_NAME = "prediction_barrier.json"


class BarrierViolation(RuntimeError):
    """The required persisted prediction barrier has not been established."""


def _required_ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a nonempty sequence of IDs")
    result = tuple(values)
    if (not result or any(not isinstance(item, str) or not item or item != item.strip()
                          for item in result) or len(set(result)) != len(result)):
        raise ValueError(f"{name} must contain unique nonempty trimmed string IDs")
    return result


@dataclass(frozen=True)
class _FileRecord:
    relative_path: str
    resolved_relative_path: str
    sha256: str
    bytes: int


class PredictionBarrier:
    """An immutable required-ID contract and one exclusive-create seal receipt.

    Relative registration paths are interpreted relative to output_root. Original
    and resolved paths must both remain below that root. Registration fingerprints
    are fixed: modification before seal is a failure, not an implicit new version.
    The same persisted file may serve several explicitly required logical fields;
    this module does not infer whether such aliases are scientifically adequate.
    """

    __slots__ = ("_output_root", "_required_models", "_required_fields", "_models", "_fields",
                 "_sealed", "_receipt_record", "_events", "_lock")

    def __init__(self, output_root, required_model_ids, required_field_ids):
        try:
            root = Path(output_root).resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise BarrierViolation("exclusive output root must already exist") from error
        if not root.is_dir():
            raise BarrierViolation("exclusive output root must be a directory")
        self._output_root = root
        self._required_models = _required_ids(required_model_ids, "required model IDs")
        self._required_fields = _required_ids(required_field_ids, "required field IDs")
        self._models, self._fields = {}, {}
        self._sealed, self._receipt_record = False, None
        self._events, self._lock = [], RLock()
        self._event("barrier_constructed", required_models=len(self._required_models),
                    required_fields=len(self._required_fields))

    @property
    def output_root(self):
        return self._output_root

    @property
    def required_model_ids(self):
        return self._required_models

    @property
    def required_field_ids(self):
        return self._required_fields

    @property
    def receipt_path(self):
        return self._output_root / _RECEIPT_NAME

    @property
    def sealed(self):
        """In-process seal state; verify() additionally checks actual current bytes."""
        return self._sealed

    @property
    def audit_events(self):
        with self._lock:
            return tuple(MappingProxyType(dict(event)) for event in self._events)

    def audit_snapshot(self):
        """JSON-safe defensive event copies for the runner's separate audit record."""
        with self._lock:
            return [dict(event) for event in self._events]

    def _event(self, event, **details):
        self._events.append({"index": len(self._events), "event": event,
            "utc": datetime.now(timezone.utc).isoformat(), **details})

    def _fingerprint(self, supplied_path):
        raw = Path(supplied_path)
        candidate = raw if raw.is_absolute() else self._output_root / raw
        # Lexical containment prevents ../ escape; resolved containment handles
        # symlinks/junctions. Open the resolved filename, not an unchecked link.
        lexical = Path(os.path.abspath(candidate))
        if not lexical.is_relative_to(self._output_root):
            raise BarrierViolation("artifact path escapes exclusive output root")
        try:
            resolved = lexical.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise BarrierViolation(f"registered output file does not exist: {lexical}") from error
        if not resolved.is_relative_to(self._output_root):
            raise BarrierViolation("resolved artifact path escapes exclusive output root")
        try:
            with resolved.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
                    raise BarrierViolation("registered artifact must be a nonempty regular file")
                digest, byte_count = sha256(), 0
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    byte_count += len(chunk)
                after = os.fstat(stream.fileno())
        except BarrierViolation:
            raise
        except OSError as error:
            raise BarrierViolation(f"cannot hash registered output file: {lexical}") from error
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after or byte_count != before.st_size:
            raise BarrierViolation("registered artifact changed while being hashed")
        return _FileRecord(lexical.relative_to(self._output_root).as_posix(),
            resolved.relative_to(self._output_root).as_posix(), digest.hexdigest(), byte_count)

    def _register(self, kind, artifact_id, paths):
        with self._lock:
            if self._sealed:
                raise BarrierViolation("sealed barrier forbids further registration")
            required, registry = ((self._required_models, self._models) if kind == "model"
                                  else (self._required_fields, self._fields))
            if artifact_id not in required:
                raise ValueError(f"{kind} ID is outside the fixed required set")
            if artifact_id in registry:
                raise ValueError(f"{kind} ID has already been registered")
            if isinstance(paths, (str, os.PathLike)):
                paths = (paths,)
            else:
                paths = tuple(paths)
            if not paths:
                raise ValueError("registration requires at least one explicit file path")
            records = tuple(self._fingerprint(path) for path in paths)
            if len({record.relative_path for record in records}) != len(records):
                raise ValueError("duplicate file paths inside one artifact registration")
            if any(record.relative_path == _RECEIPT_NAME or record.resolved_relative_path == _RECEIPT_NAME
                   for record in records):
                raise ValueError("barrier receipt cannot be registered as a model/field")
            registry[artifact_id] = records
            self._event(f"{kind}_registered", artifact_id=artifact_id, files=len(records))

    def register_model(self, model_id, paths):
        self._register("model", model_id, paths)

    def register_field(self, field_id, paths):
        self._register("field", field_id, paths)

    def _check_exact_sets(self):
        if set(self._models) != set(self._required_models) or set(self._fields) != set(self._required_fields):
            raise BarrierViolation("exact required model/field sets must be complete before sealing")

    def _rehash_all(self):
        checked = 0
        for required, registry in ((self._required_models, self._models),
                                   (self._required_fields, self._fields)):
            for artifact_id in required:
                for expected in registry[artifact_id]:
                    actual = self._fingerprint(expected.relative_path)
                    if actual != expected:
                        raise BarrierViolation(f"registered artifact changed: {artifact_id}/{expected.relative_path}")
                    checked += 1
        return checked

    def seal(self):
        """Rehash every file and exclusively persist the receipt before enabling truth."""
        with self._lock:
            if self.receipt_path.exists():
                raise FileExistsError("prediction_barrier.json already exists; overwrite is forbidden")
            if self._sealed:
                raise BarrierViolation("barrier is already sealed; missing receipt is an integrity failure")
            self._check_exact_sets()
            self._event("seal_requested")
            checked = self._rehash_all()
            self._event("seal_artifacts_rehashed", files_verified=checked)
            payload = {"schema": "virtualst.query_pilot_v001.prediction_barrier.v1",
                "output_root": str(self._output_root),
                "required_model_ids": list(self._required_models),
                "required_field_ids": list(self._required_fields),
                "models": {key: [asdict(record) for record in self._models[key]] for key in self._required_models},
                "fields": {key: [asdict(record) for record in self._fields[key]] for key in self._required_fields},
                "audit_before_receipt": self.audit_snapshot(),
                "limitations": [
                    "Required ID completeness comes from the caller protocol; hashes do not prove H-only semantics or array contents.",
                    "Verification is point-in-time; external filesystem writers and direct provider bypass are outside this process gate."]}
            # Exclusive creation also protects against another process creating a
            # receipt after the exists() check. Partial-write failure stays unsealed.
            with self.receipt_path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._receipt_record = self._fingerprint(self.receipt_path)
            self._sealed = True
            self._event("barrier_sealed", receipt_sha256=self._receipt_record.sha256,
                        receipt_bytes=self._receipt_record.bytes)
            return self.receipt_path

    def verify(self):
        """Verify the immutable receipt plus ALL model/field files on every call."""
        with self._lock:
            if not self._sealed:
                self._event("verification_denied", reason="unsealed")
                raise BarrierViolation("prediction barrier must be sealed before held truth")
            self._event("verification_started")
            try:
                self._check_exact_sets()
                try:
                    receipt = self._fingerprint(self.receipt_path)
                except BarrierViolation as error:
                    raise BarrierViolation("barrier receipt is missing/unreadable") from error
                if receipt != self._receipt_record:
                    raise BarrierViolation("barrier receipt changed after seal")
                checked = self._rehash_all()
            except BarrierViolation:
                self._event("verification_failed")
                raise
            self._event("artifacts_verified", files_verified=checked,
                        model_ids=len(self._models), field_ids=len(self._fields))
            return True


class HeldTruthGate:
    """Invoke an opaque provider only after current persisted-byte verification."""
    __slots__ = ("_barrier", "_provider", "_provider_cases")

    def __init__(self, barrier, provider):
        if not isinstance(barrier, PredictionBarrier):
            raise TypeError("barrier must be PredictionBarrier")
        if not callable(provider):
            raise TypeError("provider must be callable")
        self._barrier, self._provider, self._provider_cases = barrier, provider, []
        with barrier._lock:
            barrier._event("truth_gate_constructed")

    @property
    def actual_provider_reads(self):
        return len(self._provider_cases)

    @property
    def provider_read_case_ids(self):
        return tuple(self._provider_cases)

    @property
    def audit_events(self):
        return self._barrier.audit_events

    def read(self, case_id):
        with self._barrier._lock:
            self._barrier._event("held_truth_read_requested", case_id=case_id)
            if case_id not in HELD_CASE_IDS:
                self._barrier._event("held_truth_read_denied", case_id=case_id, reason="forbidden_role")
                raise PermissionError("only E1/F1/G2/H1 held truth may enter this gate")
            self._barrier.verify()
            self._barrier._event("provider_read_started", case_id=case_id)
            self._provider_cases.append(case_id)
            try:
                result = self._provider(case_id)
            except BaseException as error:
                self._barrier._event("provider_read_failed", case_id=case_id,
                                     error_type=type(error).__name__)
                raise
            # A provider can change files even on the final held case. Verify
            # again BEFORE returning its truth object to the evaluator.
            try:
                self._barrier.verify()
            except BarrierViolation as error:
                self._barrier._event('provider_return_rejected_artifact_change',case_id=case_id,
                                     error_type=type(error).__name__)
                raise
            self._barrier._event("provider_read_returned", case_id=case_id)
            return result
