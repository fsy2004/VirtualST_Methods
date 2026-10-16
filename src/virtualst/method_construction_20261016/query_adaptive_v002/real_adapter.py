"""One sealed held-case decode behind a fresh two-round assay capability.

The private bank owns the complete six-gene count table.  The learner receives
only the broker's typed two-row pilot; its private observer copies just issued
endpoint rows.  Complete edge truth is evaluator-only after the matching case
prediction receipt and numerical archive have both been persisted and hashed.
This is local workflow integrity, not an adversarial Python/filesystem sandbox.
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

MODEL_IDS = ("projection", "feature_scaler", "moment_adaptive", "moment_no_rna", "adaptive_direct")
CASE_FIELD_PREFIX = "case_plan:"
PREDICTION_STATUS = "ALL_ADAPTIVE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION"
INTEGRITY_POLICY = (
    "new_exact_config_source_input_card_and_cached_metadata_pins_before_one_lease",
    "frozen_B_D_H_PCA_compiler_and_bounded_native_count_reader",
    "all_fitted_states_H_geometry_policies_and_eight_case_plans_sealed_before_held_decode",
    "complete_RNA_dependent_laws_are_computed_after_each_typed_two_row_pilot",
    "one_private_held_six_gene_decode_per_case_no_public_full_field_provider",
    "only_fresh_broker_issued_active_endpoint_rows_copied_with_fixed_six_gene_order",
    "four_exact_control_paths_nofollow_lstat_per_sparse_read_no_repeated_artifact_hashing",
    "full_release_and_barrier_hashes_bracket_held_decode_and_first_evaluation",
    "same_case_context_policy_receipt_and_archive_exact_SHA_before_full_truth",
    "point_in_time_workflow_integrity_not_adversarial_external_writer_protection",
)
_SIM_TOKEN = object()


def _assert_release(release):
    from .release import VerifiedAdaptiveRelease, SCHEMA
    if not isinstance(release, VerifiedAdaptiveRelease):
        raise TypeError("Adaptive numeric intake requires VerifiedAdaptiveRelease")
    release.assert_claimed()
    if release.invocation_started is not True:
        raise PermissionError("Adaptive numeric intake requires a consumed invocation")
    if (release.options.get("execution_kind") != "actual_scientific"
            or release.configuration.get("schema") != SCHEMA):
        raise PermissionError("Adaptive intake requires the NEW actual_scientific schema")


def _barrier_plan(release, case_id, barrier, contexts, image, projection):
    import numpy as np
    from ..query_pilot_v001.barrier import PredictionBarrier, BarrierViolation
    from ..query_sampling_v001.features import compile_h_context
    from .contract import PreparedContext
    from .release import ALL_CASE_IDS, _guard
    if not isinstance(barrier, PredictionBarrier):
        raise TypeError("Held adaptive intake requires a typed PredictionBarrier")
    if (barrier.output_root != Path(release.output_dir).resolve()
            or set(barrier.required_model_ids) != set(MODEL_IDS)
            or set(barrier.required_field_ids) != {CASE_FIELD_PREFIX+c for c in ALL_CASE_IDS}
            or not barrier.sealed):
        raise BarrierViolation("Held adaptive intake requires exact sealed five-model/eight-plan barrier")
    barrier.verify()
    if (not isinstance(contexts, Mapping) or not contexts
            or any(not isinstance(ident, str) for ident in contexts)):
        raise TypeError("Allowed contexts require a nonempty identity-to-PreparedContext mapping")
    expected_path = "plans/" + case_id + "_case_plan.json"
    receipt = json.loads(barrier.receipt_path.read_text(encoding="utf-8"))
    records = receipt["fields"][CASE_FIELD_PREFIX + case_id]
    matches = [r for r in records if r["relative_path"] == expected_path]
    if len(matches) != 1:
        raise BarrierViolation("Case plan must be sealed at its exact prospective path")
    record = matches[0]
    path = _guard._path(release.output_dir, expected_path, "adaptive case plan")
    if _guard._hash_file(path, record["bytes"], MAX_FILE_BYTES) != record["sha256"]:
        raise BarrierViolation("Adaptive case plan differs from sealed bytes")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if (plan.get("case_id") != case_id
            or plan.get("source_group") != release.cases[case_id]["source_group"]
            or plan.get("allowed_prepared_context_identities") != sorted(contexts)):
        raise BarrierViolation("Allowed contexts differ from the sealed case/source/H/geometry plan")
    policy_ids = plan.get("allowed_policy_identities")
    if (not isinstance(policy_ids, list) or len(policy_ids) != 3
            or any(not isinstance(p, str) or not p or p != p.strip() for p in policy_ids)
            or policy_ids != sorted(set(policy_ids))):
        raise BarrierViolation("Case plan must seal exactly three adaptive/noRNA/uniform policy identities")
    group = release.cases[case_id]["source_group"]
    catalogue = set(release.cases[case_id]["coverage"]["support_ids"])
    positions = dict(zip(image.support_ids, image.native_grid_xy))
    for identity, prepared in contexts.items():
        if type(prepared) is not PreparedContext or identity != prepared.identity:
            raise BarrierViolation("Allowed context key must match its exact typed immutable identity")
        prepared.validate_binding()
        base, h = prepared.design, prepared.image_context
        if (not base.available or base.source_group != group
                or not base.query_id.startswith(case_id + ":tile:")
                or base.geometry_input_id != image.input_identity
                or h.input_identity != image.input_identity
                or not set(base.support_ids) <= set(positions)
                or not set(prepared.active_endpoint_ids) <= catalogue):
            raise BarrierViolation("Allowed context changed source/query/native count catalogue or H ancestry")
        if not np.array_equal(base.native_grid_xy, [positions[ident] for ident in base.support_ids]):
            raise BarrierViolation("Allowed context changed original native lattice coordinates")
        expected_h = compile_h_context(base, image, projection,
            expected_projection_identity=release.projection["expected_identity"])
        if (h.identity != expected_h.identity or h.feature_identity != expected_h.feature_identity
                or not np.array_equal(h.features, expected_h.features)):
            raise BarrierViolation("Allowed H differs from the frozen training-only PCA8 compiler")
        # Reproduce preparation once before held RNA, never once per S/history.
        if PreparedContext(base, h).identity != identity:
            raise BarrierViolation("Prepared H/geometry identity changed before held decode")
    barrier.verify()
    return MappingProxyType(dict(contexts)), tuple(policy_ids)


@dataclass
class _BankState:
    acquisition_ids: set = field(default_factory=set)
    evaluation_verified: bool = False
    lock: object = field(default_factory=RLock)


@dataclass(frozen=True, slots=True, init=False)
class _RetrospectiveAdaptiveCase:
    __release: object
    __barrier: object
    __counts: object
    __contexts: object
    __policy_ids: tuple
    __row_indices: object
    __gene_indices: tuple
    __state: object
    __session: object

    def __init__(self, token, release, barrier, counts, contexts, policy_ids):
        if token is not _SIM_TOKEN:
            raise TypeError("Retrospective adaptive banks can only be opened by the released adapter")
        from .release import SIX_GENE_IDS
        import numpy as np
        row_indices = {s:i for i, s in enumerate(counts.support_ids)}
        try:
            gene_indices = tuple(counts.gene_ids.index(g) for g in SIX_GENE_IDS)
            active = {s for prepared in contexts.values() for s in prepared.active_endpoint_ids}
            rows = [row_indices[s] for s in active]
        except (ValueError, KeyError) as error:
            raise ValueError("Missing active native endpoint row or required gene; zero imputation forbidden") from error
        if not counts.observed[np.ix_(rows, gene_indices)].all():
            raise ValueError("Missing active native count rows/genes cannot be zero-filled")
        for name, value in (("release", release), ("barrier", barrier), ("counts", counts),
                ("contexts", contexts), ("policy_ids", policy_ids),
                ("row_indices", MappingProxyType(row_indices)), ("gene_indices", gene_indices),
                ("state", _BankState()), ("session", _SessionSnapshot.capture(release, barrier))):
            object.__setattr__(self, "_RetrospectiveAdaptiveCase__" + name, value)

    def __prepared(self, prepared):
        from .contract import PreparedContext
        if type(prepared) is not PreparedContext or self.__contexts.get(prepared.identity) is not prepared:
            raise PermissionError("Acquisition/evaluation requires the exact presealed PreparedContext object")
        prepared.validate_binding()
        return prepared

    def new_acquisition(self, prepared, score_pilot, *, policy_identity, acquisition_identity):
        """Create one fresh broker; no full truth or arbitrary-ID reader is public."""
        import numpy as np
        from .adapter import SequentialAcquisition
        prepared = self.__prepared(prepared)
        self.__session.verify()
        if policy_identity not in self.__policy_ids:
            raise PermissionError("Policy identity is outside the preheld sealed policy bank")
        if (not isinstance(acquisition_identity, str) or not acquisition_identity
                or acquisition_identity != acquisition_identity.strip()):
            raise ValueError("Acquisition identity must be exact and nonempty")
        if not callable(score_pilot):
            raise TypeError("Frozen conditional score callable required")
        with self.__state.lock:
            if acquisition_identity in self.__state.acquisition_ids:
                raise PermissionError("Acquisition identity was already consumed; no retry")
            self.__state.acquisition_ids.add(acquisition_identity)
        seen, requests = set(), set()
        holder = []

        def observe(endpoint_ids, *, stage, request_identity):
            # The broker has issued its exact next request before invoking us.
            # Check that capability event instead of publishing a full-array
            # callback accepting arbitrary row IDs to the learner.
            self.__session.verify()  # Exactly four nofollow lstat control guards.
            prepared.validate_binding()
            broker = holder[0]
            identifiers = tuple(endpoint_ids)
            if (not broker._started or broker.prepared is not prepared
                    or broker.policy_identity != policy_identity
                    or broker.acquisition_identity != acquisition_identity or not broker._events):
                raise PermissionError("Observer requires its issued single-use broker capability")
            event = broker._events[-1]
            if (event.get("event") != "REQUEST_ISSUED" or event.get("stage") != stage
                    or event.get("endpoint_ids") != identifiers
                    or event.get("request_identity") != request_identity):
                raise PermissionError("Observer refuses an unissued or changed request")
            if (not identifiers or len(set(identifiers)) != len(identifiers)
                    or not set(identifiers) <= set(prepared.active_endpoint_ids)
                    or seen.intersection(identifiers) or request_identity in requests
                    or len(seen) + len(identifiers) > prepared.support_budget):
                raise PermissionError("Only fresh issued active endpoints within B are observable")
            if prepared.is_census:
                valid_stage = not seen and stage == "census" and identifiers == prepared.active_endpoint_ids
            elif not seen:
                valid_stage = stage == "pilot" and identifiers in prepared.design.edge_ids
            else:
                frozen = any(e.get("event") == "CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA"
                             for e in broker._events[:-1])
                valid_stage = stage in ("second_edge", "padding") and frozen
            if not valid_stage:
                raise PermissionError("RNA stage requires pilot before q freeze before second/padding read")
            with self.__state.lock:
                requests.add(request_identity)
                seen.update(identifiers)  # Exceptions consume these rows too.
                rows = [self.__row_indices[s] for s in identifiers]
                index = np.ix_(rows, self.__gene_indices)
                if not self.__counts.observed[index].all():
                    raise ValueError("Issued endpoint has missing active counts/genes")
                values = np.ascontiguousarray(self.__counts.counts[index], dtype=np.float64)
                return np.frombuffer(values.tobytes(), dtype=np.float64).reshape(len(rows), 6)

        broker = SequentialAcquisition(prepared, score_pilot, observe,
            policy_identity=policy_identity, acquisition_identity=acquisition_identity)
        holder.append(broker)
        return broker

    def truth_for_evaluation(self, prepared, *, predictions_path, expected_sha256):
        """Same original ordered edge t, only after the case prediction SHA receipt."""
        import numpy as np
        from .release import _guard
        prepared = self.__prepared(prepared)
        self.__session.verify()
        with self.__state.lock:
            if not self.__state.evaluation_verified:
                _assert_release(self.__release)
                self.__barrier.verify()
                self.__state.evaluation_verified = True
        digest = _guard._digest(expected_sha256, "persisted prediction SHA")
        case = self.__counts.case_id
        expected = self.__release.output_dir / "predictions" / (case + "_predictions.json")
        path = Path(predictions_path).absolute()
        _guard._no_links(path, self.__release.output_dir)
        if path != expected or not path.is_file():
            raise PermissionError("Evaluation requires the exact persisted case prediction receipt")
        if _guard._hash_file(path, path.stat().st_size, self.__release.options["max_output_bytes"]) != digest:
            raise ValueError("Persisted case prediction SHA-256 mismatch")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("case_id") != case or saved.get("source_group") != self.__counts.source_group
                or saved.get("status") != PREDICTION_STATUS
                or saved.get("allowed_prepared_context_identities") != sorted(self.__contexts)
                or saved.get("allowed_policy_identities") != list(self.__policy_ids)):
            raise PermissionError("Persisted predictions differ from the approved case/context/policy bank")
        artifact = saved.get("predictions")
        _guard._keys(artifact, ("path", "bytes", "sha256"), "case prediction artifact")
        if artifact["path"] != "predictions/" + case + ".npz":
            raise PermissionError("Case prediction archive requires its exact exclusive output path")
        _guard._pin(artifact, self.__release.output_dir, self.__release.options["max_output_bytes"]).verify()
        base = prepared.design
        # Index by endpoints directly: isolated H-only rows need no RNA and
        # are never filled with a numeric value or included in the estimand.
        edge_rows = [(self.__row_indices[a], self.__row_indices[b]) for a, b in base.edge_ids]
        indices = np.asarray(edge_rows, dtype=np.int64)
        x = self.__counts.counts[indices[:, 0]][:, self.__gene_indices]
        y = self.__counts.counts[indices[:, 1]][:, self.__gene_indices]
        t = (x[:, :2].sum(axis=1) * y[:, 2:].sum(axis=1)
             + y[:, :2].sum(axis=1) * x[:, 2:].sum(axis=1)) / 2
        if not np.isfinite(t).all():
            raise FloatingPointError("Evaluation edge truth exceeds finite numerical representation")
        self.__session.verify()
        return np.frombuffer(np.ascontiguousarray(t).tobytes(), dtype=np.float64)


class _CountAccess:
    def __init__(self, release, coverage, images, projection):
        self._release, self._coverage, self._images, self._projection = release, coverage, images, projection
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

    def open_held_case(self, case_id, barrier, allowed_prepared_contexts):
        _assert_release(self._release)
        from ..query_pilot_v001.contract import EVAL_CASE_IDS
        if case_id not in EVAL_CASE_IDS:
            raise PermissionError("Held intake permits only E1/F1/G2/H1; A1 is never opened")
        contexts, policies = _barrier_plan(self._release, case_id, barrier,
            allowed_prepared_contexts, self._images[case_id], self._projection)
        with self._lock:
            if case_id in self._held_attempts:
                raise PermissionError("Held case decode was already attempted; no retry")
            self._held_attempts.add(case_id)
        counts = self._reader._read(case_id)
        _assert_release(self._release)
        barrier.verify()
        return _RetrospectiveAdaptiveCase(_SIM_TOKEN, self._release, barrier, counts, contexts, policies)


@dataclass(frozen=True)
class AdaptiveInputs:
    images: object
    coverage: object
    projection: object
    load_fitting_counts: object
    open_held_case: object


def load_adaptive_inputs(release):
    """Load H/PCA only; B-D fitting and sealed E-H held counts stay separate/lazy."""
    _assert_release(release)
    inherited = _load_frozen_sampling_inputs(release)
    _assert_release(release)
    access = _CountAccess(release, inherited.coverage, inherited.images, inherited.projection)
    return AdaptiveInputs(inherited.images, inherited.coverage, inherited.projection,
                          access.load_fitting_counts, access.open_held_case)
