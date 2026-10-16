"""New joint-law held-count boundary, sharing one decode with old controls.

The frozen sampling H/PCA loader and bounded native count reader are explicitly
reused. The NEW held provider accepts only presealed joint population/solution
pairs or a separate typed old-control bank. Full pin/barrier checks bracket
case decode and first evaluation; sparse requests reuse the audited runtime-fix
four-exact-path lstat snapshot without ancestry walks. This is point-in-time
workflow integrity, not protection against an adversarial filesystem writer.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import RLock
from types import MappingProxyType

from ..query_sampling_v001.real_adapter import (
    MAX_FILE_BYTES, _FitCountProvider, _SessionSnapshot,
    load_sampling_inputs as _load_frozen_sampling_inputs,
)


MODEL_IDS = ("projection", "edge_scaler", "packet_helper", "padded_rb_helper",
             "moment_B1", "moment_C1", "moment_D1", "joint_direct")
CASE_FIELD_PREFIX = "case_plan:"
PREDICTION_STATUS = "ALL_JOINT_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION"
INTEGRITY_POLICY = (
    "new_joint_schema_and_exclusive_lease_before_any_numeric_intake",
    "reuse_frozen_sampling_H_PCA_ancestry_loader_and_bounded_native_count_reader",
    "one_shared_held_six_gene_decode_after_all_H_models_and_eight_case_plans_sealed",
    "separate_presealed_joint_solution_and_old_control_typed_request_banks",
    "joint_laws_privately_prepared_once_after_full_sealed_case_validation_before_sparse_observations",
    "private_native_row_and_six_gene_indices_cached_once_after_the_single_decode_only_requested_rows_copied",
    "runtime_fixed_session_four_exact_control_paths_nofollow_lstat_per_request",
    "full_release_barrier_hashes_at_case_boundaries_and_first_evaluation",
    "case_and_law_bound_persisted_prediction_manifest_and_archive_hash_before_truth",
    "point_in_time_only_no_adversarial_external_writer_guarantee",
)
_SIM_TOKEN = object()


def _assert_release(release):
    from .release import VerifiedJointRelease, SCHEMA
    if not isinstance(release, VerifiedJointRelease):
        raise TypeError("Joint numeric intake requires VerifiedJointRelease")
    release.assert_claimed()
    if release.invocation_started is not True:
        raise PermissionError("Joint numeric intake requires a consumed invocation")
    if (release.options.get("execution_kind") != "actual_scientific"
            or release.configuration.get("schema") != SCHEMA):
        raise PermissionError("Joint intake requires the NEW actual_scientific release schema")


def _validate_base_for_case(base, case_id, release, image):
    import numpy as np
    from .population import _verify_base
    _verify_base(base)
    group = release.cases[case_id]["source_group"]
    catalogue = set(release.cases[case_id]["coverage"]["support_ids"])
    positions = dict(zip(image.support_ids, image.native_grid_xy))
    active = {name for edge in base.edge_ids for name in edge}
    if (not base.available or base.source_group != group
            or not base.query_id.startswith(case_id + ":tile:")
            or base.geometry_input_id != image.input_identity
            or not set(base.support_ids) <= set(positions) or not active <= catalogue):
        raise PermissionError("Allowed law changed case/source/query/native count catalogue")
    if not np.array_equal(base.native_grid_xy, [positions[ident] for ident in base.support_ids]):
        raise PermissionError("Allowed law changed original native lattice coordinates")


def _barrier_plan(release, case_id, barrier, joint_laws, controls, image):
    import numpy as np
    from ..query_pilot_v001.barrier import PredictionBarrier, BarrierViolation
    from ..query_sampling_v001.geometry import FiniteObservationDesign
    from ..query_sampling_v001.packet import acquisition_metadata
    from .release import ALL_CASE_IDS, _guard
    from .population import JointPopulation, compile_joint_population
    from .inference import _law
    if not isinstance(barrier, PredictionBarrier):
        raise TypeError("Held joint intake requires a typed PredictionBarrier")
    if (barrier.output_root != Path(release.output_dir).resolve()
            or set(barrier.required_model_ids) != set(MODEL_IDS)
            or set(barrier.required_field_ids) != {CASE_FIELD_PREFIX + c for c in ALL_CASE_IDS}
            or not barrier.sealed):
        raise BarrierViolation("Held joint intake requires exact sealed eight-model/eight-plan barrier")
    barrier.verify()
    if (not isinstance(joint_laws, Mapping) or not isinstance(controls, Mapping)
            or any(not isinstance(fp, str) for fp in tuple(joint_laws) + tuple(controls))):
        raise TypeError("Allowed laws require explicit fingerprint-to-typed-object mappings")
    expected_path = "plans/" + case_id + "_case_plan.json"
    receipt = json.loads(barrier.receipt_path.read_text(encoding="utf-8"))
    records = receipt["fields"][CASE_FIELD_PREFIX + case_id]
    matches = [r for r in records if r["relative_path"] == expected_path]
    if len(matches) != 1:
        raise BarrierViolation("Case plan must be sealed at its exact prospective path")
    record = matches[0]
    path = _guard._path(release.output_dir, expected_path, "joint case plan")
    if _guard._hash_file(path, record["bytes"], MAX_FILE_BYTES) != record["sha256"]:
        raise BarrierViolation("Case plan differs from sealed bytes")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if (plan.get("case_id") != case_id
            or plan.get("source_group") != release.cases[case_id]["source_group"]
            or plan.get("allowed_joint_solution_fingerprints") != sorted(joint_laws)
            or plan.get("allowed_control_design_fingerprints") != sorted(controls)):
        raise BarrierViolation("Allowed laws differ from the sealed case/source law bank")
    for fp, pair in joint_laws.items():
        if not isinstance(pair, tuple) or len(pair) != 2 or not isinstance(pair[0], JointPopulation):
            raise TypeError("Joint law values must be exact (JointPopulation, JointSolution) pairs")
        population, solution = pair
        _validate_base_for_case(population.base_geometry, case_id, release, image)
        rebuilt = compile_joint_population(population.base_geometry)
        for name in ("fingerprint", "base_fingerprint", "query_id", "source_group", "support_ids",
                     "edge_ids", "endpoint_sets", "edge_lists", "n_states", "n_variables", "n_edges",
                     "endpoint_budget"):
            if getattr(population, name) != getattr(rebuilt, name):
                raise BarrierViolation("Joint population changed behind its fixed identity: " + name)
        for name in ("native_grid_xy", "state_indices", "edge_indices", "offsets", "reference_q",
                     "reference_p", "edge_mass"):
            if not np.array_equal(getattr(population, name), getattr(rebuilt, name)):
                raise BarrierViolation("Joint population array changed: " + name)
        _law(population, solution)
        if fp != solution.fingerprint:
            raise BarrierViolation("Joint law bank key differs from the sealed solution identity")
    for fp, design in controls.items():
        if not isinstance(design, FiniteObservationDesign) or fp != design.fingerprint:
            raise BarrierViolation("Control bank requires exact typed finite designs")
        _validate_base_for_case(design.base_geometry, case_id, release, image)
        acquisition_metadata(design)
    barrier.verify()
    return MappingProxyType(dict(joint_laws)), MappingProxyType(dict(controls))


@dataclass
class _SimulatorState:
    attempted: set = field(default_factory=set)
    evaluation_verified: bool = False
    lock: object = field(default_factory=RLock)


@dataclass(frozen=True, slots=True, init=False)
class _RetrospectiveJointCase:
    __release: object
    __barrier: object
    __counts: object
    __joint_laws: object
    __prepared_joint_laws: object
    __row_indices: object
    __gene_indices: object
    __controls: object
    __state: object
    __session: object

    def __init__(self, token, release, barrier, counts, joint_laws, controls, prepared_joint_laws):
        if token is not _SIM_TOKEN:
            raise TypeError("Retrospective joint cases can only be opened by the released adapter")
        for name, value in (("release", release), ("barrier", barrier), ("counts", counts),
                            ("joint_laws", joint_laws), ("controls", controls),
                            ("state", _SimulatorState()),
                            ("session", _SessionSnapshot.capture(release, barrier))):
            object.__setattr__(self, "_RetrospectiveJointCase__" + name, value)
        object.__setattr__(self, "_RetrospectiveJointCase__prepared_joint_laws", MappingProxyType(dict(prepared_joint_laws)))
        from .release import SIX_GENE_IDS
        object.__setattr__(self, "_RetrospectiveJointCase__row_indices", MappingProxyType({s:i for i,s in enumerate(counts.support_ids)}))
        object.__setattr__(self, "_RetrospectiveJointCase__gene_indices", tuple(counts.gene_ids.index(g) for g in SIX_GENE_IDS))

    def __observe(self, request, kind):
        import numpy as np
        from .inference import JointRequest, _request
        from ..query_sampling_v001.inference import AcquisitionRequest, EndpointCounts, _validate_request
        self.__session.verify()
        if kind == "joint":
            if not isinstance(request, JointRequest):
                raise TypeError("Joint provider accepts only typed JointRequest")
            try:
                population, solution = self.__prepared_joint_laws[request.solution_fingerprint]
            except (KeyError, TypeError) as error:
                raise PermissionError("Joint solution is outside the sealed case plan") from error
            _request(population, solution, request)
        else:
            if not isinstance(request, AcquisitionRequest):
                raise TypeError("Control provider accepts only typed AcquisitionRequest")
            try:
                design = self.__controls[request.geometry_fingerprint]
            except (KeyError, TypeError) as error:
                raise PermissionError("Control design is outside the sealed case plan") from error
            _validate_request(design, request)
        if not request.endpoint_ids:
            raise PermissionError("Unavailable queries cannot open an endpoint assay")
        with self.__state.lock:
            key = (kind, request.fingerprint)
            if key in self.__state.attempted:
                raise PermissionError("Endpoint request was already attempted; no retry")
            self.__state.attempted.add(key)
            rows = [self.__row_indices[s] for s in request.endpoint_ids]
            indices = np.ix_(rows, self.__gene_indices)
            result = EndpointCounts(request.fingerprint, request.query_id, request.source_group,
                                    request.endpoint_ids, request.gene_ids, self.__counts.counts[indices],
                                    self.__counts.observed[indices], self.__counts.input_identity)
        self.__session.verify()
        return result

    def observe_joint(self, request):
        """Only S rows for an exact presealed population/solution request."""
        return self.__observe(request, "joint")

    def observe_control(self, request):
        """Old typed controls share this case's single private full-field decode."""
        return self.__observe(request, "control")

    def truth_for_evaluation(self, population_or_design, *, predictions_path, expected_sha256):
        """Original ordered edge t only after bound prediction manifest/archive pins."""
        import numpy as np
        from .population import JointPopulation
        from .release import _guard
        self.__session.verify()
        with self.__state.lock:
            if not self.__state.evaluation_verified:
                _assert_release(self.__release)
                self.__barrier.verify()
                self.__state.evaluation_verified = True
        if isinstance(population_or_design, JointPopulation):
            if not any(pair[0] is population_or_design for pair in self.__joint_laws.values()):
                raise PermissionError("Evaluator requires an exact approved joint population")
            base = population_or_design.base_geometry
        else:
            approved = self.__controls.get(getattr(population_or_design, "fingerprint", None))
            if approved is not population_or_design or approved is None:
                raise PermissionError("Evaluator requires an exact approved control design")
            base = approved.base_geometry
        digest = _guard._digest(expected_sha256, "persisted prediction SHA")
        case = self.__counts.case_id
        expected = self.__release.output_dir / "predictions" / (case + "_predictions.json")
        path = Path(predictions_path).absolute()
        _guard._no_links(path, self.__release.output_dir)
        if path != expected or not path.is_file():
            raise PermissionError("Evaluation requires the exact persisted case prediction file")
        if _guard._hash_file(path, path.stat().st_size, self.__release.options["max_output_bytes"]) != digest:
            raise ValueError("Persisted case prediction SHA-256 mismatch")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("case_id") != case or saved.get("source_group") != self.__counts.source_group
                or saved.get("status") != PREDICTION_STATUS
                or saved.get("allowed_joint_solution_fingerprints") != sorted(self.__joint_laws)
                or saved.get("allowed_control_design_fingerprints") != sorted(self.__controls)):
            raise PermissionError("Persisted predictions differ from the approved case/law banks")
        artifact = saved.get("predictions")
        _guard._keys(artifact, ("path", "bytes", "sha256"), "case prediction artifact")
        if artifact["path"] != "predictions/" + case + ".npz":
            raise PermissionError("Case prediction archive requires its exact exclusive output path")
        _guard._pin(artifact, self.__release.output_dir,
                    self.__release.options["max_output_bytes"]).verify()
        native = self.__counts.aligned(base.support_ids)
        active = sorted({int(i) for edge in base.edges for i in edge})
        if not native.observed[active].all():
            raise ValueError("Evaluation cannot zero-fill missing active endpoints or genes")
        a, b = native.values[:, :2].sum(axis=1), native.values[:, 2:].sum(axis=1)
        i, j = base.edges.T
        t = (a[i] * b[j] + a[j] * b[i]) / 2
        if not np.isfinite(t).all():
            raise FloatingPointError("Evaluation edge truth exceeds the finite numerical domain")
        self.__session.verify()
        return np.frombuffer(np.ascontiguousarray(t).tobytes(), dtype=np.float64)


class _CountAccess:
    def __init__(self, release, coverage, images):
        self._release, self._coverage, self._images = release, coverage, images
        self._reader = _FitCountProvider(release, coverage)
        self._held_attempts = set()
        self._lock = RLock()

    def open_held_case(self, case_id, barrier, allowed_joint_laws, allowed_control_designs):
        _assert_release(self._release)
        from ..query_pilot_v001.contract import EVAL_CASE_IDS
        if case_id not in EVAL_CASE_IDS:
            raise PermissionError("Held intake permits only E1/F1/G2/H1; A1 is never opened")
        joint, controls = _barrier_plan(self._release, case_id, barrier, allowed_joint_laws,
                                        allowed_control_designs, self._images[case_id])
        with self._lock:
            if case_id in self._held_attempts:
                raise PermissionError("Held case decode was already attempted; no retry")
            self._held_attempts.add(case_id)
        from .inference import prepare_joint_law
        prepared = {fp: (population, prepare_joint_law(population, solution))
                    for fp, (population, solution) in joint.items()}
        counts = self._reader._read(case_id)
        _assert_release(self._release)
        barrier.verify()
        return _RetrospectiveJointCase(_SIM_TOKEN, self._release, barrier, counts, joint, controls, prepared)


@dataclass(frozen=True)
class JointInputs:
    images: object
    coverage: object
    projection: object
    load_fitting_counts: object
    open_held_case: object


def load_joint_inputs(release):
    """Strict NEW release marker; reuse bounded H/PCA path and lazy B-D counts."""
    _assert_release(release)
    inherited = _load_frozen_sampling_inputs(release)
    _assert_release(release)
    access = _CountAccess(release, inherited.coverage, inherited.images)
    return JointInputs(inherited.images, inherited.coverage, inherited.projection,
                       inherited.load_fitting_counts, access.open_held_case)
