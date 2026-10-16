"""Pinned H intake and isolated retrospective sparse-endpoint acquisition.

Import is inert. Full E-H six-gene decoding occurs once per case only after the
new six-model/eight-case-plan seal. Inference receives EndpointCounts only; a
separate evaluator obtains edge truth after persisted case predictions.

Full release/barrier hashing brackets each held decode and the first evaluation.
Sparse hypothetical observations use immutable decoded inputs and a lightweight
output/lease/start-marker/seal-receipt snapshot. Path ancestry is validated once
at capture and at full boundaries; sparse checks directly lstat those four exact
paths, rejecting links/reparse points without repeated resolve/ancestor walks.
The runner fully rechecks
the release/barrier around each case prediction. This is point-in-time workflow
integrity, not protection against an adversarial external filesystem writer.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import stat
from threading import RLock
from types import MappingProxyType
import zipfile

from ..query_pilot_v001.real_adapter import (
    MAX_FILE_BYTES, MAX_ARRAY_BYTES, SUPPORT, _FitCountProvider,
    _selection_grid, _input_identity, _provenance)

MODEL_IDS = ("projection", "edge_scaler", "padded_rb_helper",
             "padded_ordinary_helper", "packet_helper", "direct_query")
CASE_FIELD_PREFIX = "case_plan:"
INTEGRITY_POLICY = ("full_release_and_barrier_before_after_one_held_case_decode",
    "immutable_decoded_counts_and_fixed_designs_for_sparse_hypotheses",
    "parent_path_ancestry_validated_at_capture_and_full_case_boundaries",
    "four_exact_control_paths_direct_nofollow_lstat_snapshot_per_observation",
    "runner_full_release_and_barrier_before_after_case_prediction",
    "full_release_and_barrier_before_first_case_truth_and_prediction_artifact_SHA_checks",
    "point_in_time_only_no_adversarial_external_writer_guarantee")
_SIM_TOKEN = object()


def _assert_release(release):
    from .release import VerifiedSamplingRelease
    if not isinstance(release, VerifiedSamplingRelease):
        raise TypeError("Sampling numeric intake requires VerifiedSamplingRelease")
    release.assert_claimed()
    if release.invocation_started is not True:
        raise PermissionError("Sampling numeric intake requires a consumed release invocation")
    if release.options.get("execution_kind") != "actual_scientific":
        raise PermissionError("Actual inputs require actual_scientific execution kind")


def _preflight_projection(path):
    """Reject oversized or mismatched NPY allocations before historical np.load."""
    import numpy as np
    from ...cohort import _npy_header
    shapes = {"projection_magnitudes.npy": (768,),
        "projection_center_scaled.npy": (768,), "projection_scale_scaled.npy": (768,),
        "projection_components.npy": (8, 768), "projection_singular_values.npy": (8,)}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) != 6 or set(names) != set(shapes) | {"projection_fit_weights.npy"}:
            raise ValueError("Frozen PCA must contain exactly its six projection arrays")
        if sum(m.file_size for m in members) > 64*1024**2:
            raise ValueError("Frozen PCA uncompressed byte cap exceeded")
        for member in members:
            if (member.flag_bits & 1 or member.compress_type not in
                    (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or member.file_size > MAX_ARRAY_BYTES):
                raise ValueError("Frozen PCA archive allocation/type exceeds cap")
            shape, dtype, header = _npy_header(archive, member, 16384)
            if dtype != np.dtype(np.float64):
                raise ValueError("Frozen PCA requires native float64 arrays")
            if member.filename in shapes:
                valid = shape == shapes[member.filename]
            else:
                valid = len(shape) == 1 and 3 <= shape[0] <= 300000
            if not valid or header + math.prod(shape)*8 != member.file_size:
                raise ValueError("Frozen PCA array shape/byte allocation mismatch")


def _projection(release, images):
    from .release import _guard
    from ..query_pilot_v001.learning import WeightedPCAProjection
    from .features import validate_frozen_h_projection
    from ..query_pilot_v001.contract import FIT_CASE_IDS
    spec = release.configuration["projection"]
    for key in ("metadata", "arrays"):
        _guard._pin(dict(spec[key]), release.input_root, _guard._INPUT_CAP).verify()
    meta = _guard._path(release.input_root, spec["metadata"]["path"], "projection metadata")
    arrays = _guard._path(release.input_root, spec["arrays"]["path"], "projection arrays")
    # This metadata check is before the numerical archive loader as well.
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    if metadata.get("kind") != "projection" or metadata.get("identity") != spec["expected_identity"]:
        raise ValueError("Frozen PCA metadata differs from the approved projection identity")
    producers = {image.image_producer_identity for image in images.values()}
    if len(producers) != 1:
        raise ValueError("All cases must share the frozen image producer identity")
    _preflight_projection(arrays)
    projection = WeightedPCAProjection.load(meta.with_suffix(""))
    validate_frozen_h_projection(projection, expected_identity=spec["expected_identity"],
        feature_producer_identity=next(iter(producers)),
        fitting_case_input_ids={case: images[case].input_identity for case in FIT_CASE_IDS},
        fitting_source_groups={case: images[case].source_group for case in FIT_CASE_IDS})
    _assert_release(release)
    return projection


def _barrier_plan(release, case_id, barrier, designs, image):
    import numpy as np
    from ..query_pilot_v001.barrier import PredictionBarrier, BarrierViolation
    from .release import ALL_CASE_IDS, _guard
    from .geometry import FiniteObservationDesign
    from .packet import acquisition_metadata, active_support_ids
    if not isinstance(barrier, PredictionBarrier):
        raise TypeError("Held sampling intake requires a typed PredictionBarrier")
    if (barrier.output_root != Path(release.output_dir).resolve()
            or set(barrier.required_model_ids) != set(MODEL_IDS)
            or set(barrier.required_field_ids) != {CASE_FIELD_PREFIX+c for c in ALL_CASE_IDS}
            or not barrier.sealed):
        raise BarrierViolation("Held sampling intake requires exact sealed six-model/eight-plan barrier")
    barrier.verify()
    if not isinstance(designs, Mapping) or any(not isinstance(fp, str) for fp in designs):
        raise TypeError("Allowed designs must be an exact fingerprint-to-typed-design mapping")
    expected_path = "plans/" + case_id + "_case_plan.json"
    receipt = json.loads(barrier.receipt_path.read_text(encoding="utf-8"))
    records = receipt["fields"][CASE_FIELD_PREFIX + case_id]
    matches = [r for r in records if r["relative_path"] == expected_path]
    if len(matches) != 1:
        raise BarrierViolation("Case plan must be registered at its exact prospective path")
    record = matches[0]
    path = _guard._path(release.output_dir, expected_path, "case plan")
    if _guard._hash_file(path, record["bytes"], MAX_FILE_BYTES) != record["sha256"]:
        raise BarrierViolation("Case plan differs from the sealed bytes")
    plan = json.loads(path.read_text(encoding="utf-8"))
    group = release.cases[case_id]["source_group"]
    if (plan.get("case_id") != case_id or plan.get("source_group") != group
            or plan.get("allowed_design_fingerprints") != sorted(designs)):
        raise BarrierViolation("Allowed designs differ from the sealed case/source design manifest")
    catalogue = set(release.cases[case_id]["coverage"]["support_ids"])
    positions = {ident: xy for ident, xy in zip(image.support_ids, image.native_grid_xy)}
    for fp, design in designs.items():
        if (not isinstance(design, FiniteObservationDesign) or fp != design.fingerprint
                or design.source_group != group or not design.query_id.startswith(case_id+":tile:")
                or design.geometry_input_id != image.input_identity
                or not set(design.support_ids) <= set(positions)
                or not set(active_support_ids(design.base_geometry)) <= catalogue):
            raise BarrierViolation("Allowed typed design changed its source/query/native count catalogue")
        if not np.array_equal(design.native_grid_xy, [positions[ident] for ident in design.support_ids]):
            raise BarrierViolation("Allowed design changed original catalogue lattice coordinates")
        acquisition_metadata(design)  # Reproduce the fixed, truth-blind rule.
    barrier.verify()
    return MappingProxyType(dict(designs))


@dataclass
class _SimulatorState:
    attempted: set = field(default_factory=set)
    evaluation_verified: bool = False
    lock: object = field(default_factory=RLock)


def _session_lstat(path, directory=False):
    """Check an already ancestry-validated exact control path, without following it."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise RuntimeError("Sampling session control path became a link/reparse point")
    if (not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
            or not directory and info.st_size <= 0):
        raise RuntimeError("Sampling session control artifact changed type or disappeared")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _session_stat(path, root, directory=False):
    """Capture boundary: validate ancestry before freezing the exact control path."""
    from .release import _guard
    _guard._no_links(path, root)
    return _session_lstat(path, directory)


@dataclass(frozen=True, slots=True)
class _SessionSnapshot:
    release: object
    records: tuple

    @classmethod
    def capture(cls, release, barrier):
        root = release.output_dir
        paths = ((root, True), (root/"actual_release_lease.json", False),
                 (root/"invocation_started.json", False), (barrier.receipt_path, False))
        # Directory contents legitimately grow as predictions are persisted;
        # its stable device/inode identify the exclusive output itself.
        records = tuple((path, directory, _session_stat(path, root, directory)) for path, directory in paths)
        return cls(release, records)

    def verify(self):
        if (not self.release._state.claimed or self.release.invocation_started is not True):
            raise PermissionError("Sampling session lost its claimed/consumed invocation")
        for path, directory, expected in self.records:
            actual = _session_lstat(path, directory)
            if (actual[:2] if directory else actual) != (expected[:2] if directory else expected):
                raise RuntimeError("Sampling session lease/marker/barrier receipt stat identity changed")


@dataclass(frozen=True, slots=True, init=False)
class _RetrospectiveCase:
    __release: object
    __barrier: object
    __counts: object
    __designs: object
    __state: object
    __session: object

    def __init__(self, token, release, barrier, counts, designs):
        if token is not _SIM_TOKEN:
            raise TypeError("Retrospective cases can only be opened by the released adapter")
        for name, value in (("release", release), ("barrier", barrier),
                ("counts", counts), ("designs", designs), ("state", _SimulatorState()),
                ("session", _SessionSnapshot.capture(release, barrier))):
            object.__setattr__(self, "_RetrospectiveCase__" + name, value)

    def __verify(self):
        self.__session.verify()

    def __design(self, fingerprint):
        try:
            return self.__designs[fingerprint]
        except (KeyError, TypeError) as error:
            raise PermissionError("Acquisition design is outside the sealed case plan") from error

    def observe(self, request):
        """Return only the exact predeclared S rows and unchanged six genes."""
        import numpy as np
        from .inference import AcquisitionRequest, EndpointCounts, _validate_request
        self.__verify()
        if not isinstance(request, AcquisitionRequest):
            raise TypeError("Only a typed predeclared AcquisitionRequest is accepted")
        design = self.__design(request.geometry_fingerprint)
        _validate_request(design, request)
        if not request.endpoint_ids:
            raise PermissionError("Unavailable queries cannot open a molecular endpoint assay")
        with self.__state.lock:
            if request.fingerprint in self.__state.attempted:
                raise PermissionError("Endpoint request was already attempted; no retry")
            self.__state.attempted.add(request.fingerprint)
            native = self.__counts.aligned(request.endpoint_ids)
            result = EndpointCounts(request.fingerprint, request.query_id, request.source_group,
                request.endpoint_ids, request.gene_ids, native.values, native.observed,
                self.__counts.input_identity)
        self.__verify()
        return result

    def truth_for_evaluation(self, design, *, predictions_path, expected_sha256):
        """Edge truth is an evaluator-only result after saved case predictions."""
        import numpy as np
        from .release import _guard
        self.__verify()
        with self.__state.lock:
            if not self.__state.evaluation_verified:
                _assert_release(self.__release)
                self.__barrier.verify()
                self.__state.evaluation_verified = True
        approved = self.__design(design.fingerprint)
        if approved is not design:
            raise PermissionError("Evaluator requires the exact approved typed design object")
        digest = _guard._digest(expected_sha256, "persisted prediction SHA")
        case_id = self.__counts.case_id
        expected = self.__release.output_dir / "predictions" / (case_id + "_predictions.json")
        path = Path(predictions_path).absolute()
        _guard._no_links(path, self.__release.output_dir)
        if path != expected or not path.is_file():
            raise PermissionError("Evaluation requires the corresponding persisted case prediction file")
        size = path.stat().st_size
        if _guard._hash_file(path, size, self.__release.options["max_output_bytes"]) != digest:
            raise ValueError("Persisted case prediction SHA-256 mismatch")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("case_id") != case_id
                or saved.get("source_group") != self.__counts.source_group
                or saved.get("status") != "ALL_SPARSE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION"
                or saved.get("allowed_design_fingerprints") != sorted(self.__designs)):
            raise PermissionError("Persisted predictions differ from the approved case/design bank")
        artifact = saved.get("predictions")
        _guard._keys(artifact, ("path", "bytes", "sha256"), "case prediction artifact")
        if artifact["path"] != "predictions/" + case_id + ".npz":
            raise PermissionError("Case prediction archive must have its exact exclusive output path")
        _guard._pin(artifact, self.__release.output_dir,
                    self.__release.options["max_output_bytes"]).verify()
        native = self.__counts.aligned(design.support_ids)
        active = sorted({int(i) for edge in design.edges for i in edge})
        if not native.observed[active].all():
            raise ValueError("Evaluation cannot zero-fill missing query endpoints or genes")
        a, b = native.values[:, :2].sum(axis=1), native.values[:, 2:].sum(axis=1)
        i, j = design.edges.T
        values = (a[i]*b[j]+a[j]*b[i])/2
        if not np.isfinite(values).all():
            raise FloatingPointError("Evaluation edge truth exceeds the finite numerical domain")
        self.__verify()
        return np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.float64)


class _CountAccess:
    def __init__(self, release, coverage, images):
        self._release, self._coverage, self._images = release, coverage, images
        self._reader = _FitCountProvider(release, coverage)
        self._fit_attempts, self._held_attempts = set(), set()
        self._lock = RLock()

    def load_fitting_counts(self, case_id):
        _assert_release(self._release)
        from ..query_pilot_v001.contract import FIT_CASE_IDS
        if case_id not in FIT_CASE_IDS:
            raise PermissionError("Fitting intake permits only B1/C1/D1; A1 is never opened")
        with self._lock:
            if case_id in self._fit_attempts:
                raise PermissionError("Fitting count decode was already attempted; no retry")
            self._fit_attempts.add(case_id)
        result = self._reader._read(case_id)
        _assert_release(self._release)
        return result

    def open_held_case(self, case_id, barrier, allowed_designs):
        _assert_release(self._release)
        from ..query_pilot_v001.contract import EVAL_CASE_IDS
        if case_id not in EVAL_CASE_IDS:
            raise PermissionError("Held intake permits only E1/F1/G2/H1; A1 is never opened")
        designs = _barrier_plan(self._release, case_id, barrier, allowed_designs, self._images[case_id])
        with self._lock:
            if case_id in self._held_attempts:
                raise PermissionError("Held case decode was already attempted; no retry")
            self._held_attempts.add(case_id)
        counts = self._reader._read(case_id)
        _assert_release(self._release)
        barrier.verify()
        return _RetrospectiveCase(_SIM_TOKEN, self._release, barrier, counts, designs)


@dataclass(frozen=True)
class SamplingInputs:
    images: object
    coverage: object
    projection: object
    load_fitting_counts: object
    open_held_case: object


def load_sampling_inputs(release):
    """Load eight H+C cases and the pinned PCA; every count magnitude stays lazy."""
    _assert_release(release)
    import numpy as np
    from ...cohort import load_cached_image
    from ..query_pilot_v001.contract import ALL_CASE_IDS, PilotImageCase, CountCoverage, NATIVE_ASSAY
    images, coverage = {}, {}
    for case_id in ALL_CASE_IDS:
        _assert_release(release)
        record = release.cases[case_id]
        native = _selection_grid(record, release.input_root)
        cached = load_cached_image(record, release.input_root, assay=NATIVE_ASSAY,
            support=SUPPORT, max_bytes=MAX_FILE_BYTES, max_uncompressed_bytes=64*1024**2,
            max_array_bytes=MAX_ARRAY_BYTES, max_header_bytes=16384, graph_radius=1.)
        grid = np.asarray([native[ident] for ident in cached.support_ids], dtype=np.int64)
        provenance = _provenance(release, case_id, record)
        images[case_id] = PilotImageCase(case_id, record["source_group"], cached.support_ids,
            grid, cached.features.detach().cpu().numpy(),
            _input_identity(release, case_id, "H+C", {"features": dict(record["features"]),
                                                    "selection": dict(record["selection"])}),
            record["image_producer_identity"], provenance)
        coverage[case_id] = CountCoverage(case_id, record["source_group"],
            tuple(record["coverage"]["support_ids"]), tuple(record["coverage"]["gene_ids"]),
            _input_identity(release, case_id, "counts", {"counts": None if record["counts"] is None
                else dict(record["counts"]), "coverage": {k: list(v) for k, v in record["coverage"].items()}}), provenance)
    projection = _projection(release, images)
    _assert_release(release)
    images, coverage = MappingProxyType(images), MappingProxyType(coverage)
    access = _CountAccess(release, coverage, images)
    return SamplingInputs(images, coverage, projection, access.load_fitting_counts, access.open_held_case)
