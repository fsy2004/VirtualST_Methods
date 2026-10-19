"""Complete, finite native control fits with separate B/C and full-F budgets.

Only regression uses the generic numerical envelope solver. Its numerical
reference axis denotes the single control operator, never a reference patient.
The extra-read control uses all F labels and the caller's B-defined gene panel.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import json
import math
import time

import numpy as np
import torch

from virtualst.native_joint_operator_v001.basis import BasisState, BASIS_SCHEMA, STD_FLOOR, basis_values
from virtualst.native_joint_operator_v001.dictionary import _check_B_images, _check_B_cases
from virtualst.native_joint_operator_v001.moments import compile_contrast_moments
from virtualst.native_joint_operator_v001.operator import solve_joint
from virtualst.native_joint_operator_v001.training import _costed_call
from virtualst.native_relation_v002.preprocessing import align_case
from virtualst.native_envelope_v001.contracts import CalibrationCase as _NumericCase
from virtualst.native_envelope_v001.risk import fit_coefficients
from virtualst.native_envelope_v001.certificate import repair_and_certify
from .contracts import (ControlFitConfig, JointOperatorConfig, NativeTrainingCase,
    SolverConfig, array_identity, checked_ids, checked_sha, checked_kind,
    clean_metadata, deadline_check, identity, owned_array)
from .controls import (ControlDictionary, ControlFitResult, NativeExplanationPredictor,
    compile_control_dictionary, decompose_control_batch, fit_control_dictionary)


def _add_costs(target, increment, prefix=""):
    for key, value in increment.items():
        if type(value) in (int, float) and math.isfinite(value):
            target[prefix + key] = target.get(prefix + key, 0) + value


def _operator_report(value):
    """The reused numeric solver's reference_ids is a control axis here."""
    if isinstance(value, dict):
        return {("operator_ids" if key == "reference_ids" else key): _operator_report(child)
            for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_operator_report(child) for child in value]
    return value


class ControlCalibrationCase:
    """Owned fitting-only calibration arrays and an explicit control operator."""
    def __init__(self, case_id, patient_id, direct, branches, basis, counts, observed,
                 scenario_ids, gene_ids, operator_ids, metadata=None):
        self.operator_ids = checked_ids(operator_ids, "calibration control axis")
        if self.operator_ids != ("joint_regression",):
            raise ValueError("Exactly the joint_regression calibration operator required")
        self._numeric = _NumericCase(case_id, patient_id, direct, branches, basis, counts,
            observed, scenario_ids, gene_ids, self.operator_ids, metadata=metadata)
        self.case_id, self.patient_id = self._numeric.case_id, self._numeric.patient_id
        self.scenario_ids, self.gene_ids = self._numeric.scenario_ids, self._numeric.gene_ids

    @property
    def identity(self):
        return identity(dict(schema="virtualst.native_joint_controls.calibration_case.v001",
            operator_ids=self.operator_ids, numeric_identity=self._numeric.identity))

    def numeric_adapter(self):
        values = self._numeric.snapshot()
        return _NumericCase(self.case_id, self.patient_id, values["direct"], values["branches"],
            values["basis"], values["counts"], values["observed"], self.scenario_ids,
            self.gene_ids, self.operator_ids, metadata=dict(self._numeric.metadata,
                numerical_axis_kind="CONTROL_OPERATOR_NOT_REFERENCE_PATIENT"))


def fit_control_basis(dictionary, images, *, anchors, caches=None, deadline=math.inf):
    """Fit immutable full-z morphology on actual B/F images and OWN identity.

    The exact K1 specialization performs no probe call. For K>1, all D=3r
    coordinates enter stable standardization and deterministic farthest anchors.
    No compiled JCO state is created or inspected.
    """
    started = time.monotonic(); deadline_check(deadline)
    if type(dictionary) is not ControlDictionary:
        raise TypeError("Exact own ControlDictionary required")
    if type(anchors) is not int or not 1 <= anchors <= 256:
        raise ValueError("Prospective anchor count in [1,256] required")
    bound = dictionary.identity; base = dictionary.base_model
    versions, model_identity = base._versions(), base.prediction_identity()
    images = _check_B_images(base, images, caches)
    D = base.config.dimension
    records = {row["case_id"]: row for row in base.preprocessing.metadata["training_cases"]}
    provenance = [{key: records[batch.case_id][key] for key in
        ("case_id", "patient_id", "support_ids", "image_sha256")} for batch in images]
    costs = dict(probe_case_forwards=0, probe_support_forwards=0, probe_cpu_bridge_bytes=0,
        standardization_coordinates=0, anchor_distance_coordinates=0,
        original_ancestry_cases=len(images), ancestry_image_hash_bytes=sum(
            sum(getattr(batch, name).numel() * getattr(batch, name).element_size() for name in
                ("local_views", "context_views", "native_weights", "token_positions", "geometry"))
            for batch in images if caches is None or caches.get(batch.case_id) is None))
    mean, scale, anchor_values, selected = np.zeros(D), np.ones(D), np.zeros((1, D)), []
    modes = [(module, module.training) for module in base.modules()]
    try:
        if anchors > 1:
            rows = []; base.eval()
            with torch.no_grad():
                for batch in images:
                    deadline_check(deadline)
                    z = base.probe(batch, prefix_cache=None if caches is None else caches.get(batch.case_id))
                    value = z.detach().cpu().numpy().copy()
                    if value.shape != (batch.n_supports, D) or not np.isfinite(value).all():
                        raise ValueError("Finite complete bounded full-z coordinates required")
                    rows.extend(((batch.patient_id, batch.case_id, support), value[i])
                        for i, support in enumerate(batch.support_ids))
                    costs["probe_case_forwards"] += 1
                    costs["probe_support_forwards"] += batch.n_supports
                    costs["probe_cpu_bridge_bytes"] += value.nbytes
            rows.sort(key=lambda row: row[0])
            X = np.stack([row[1] for row in rows]); offset = X - X[0]
            offset_mean = offset.mean(axis=0); mean = X[0] + offset_mean
            centered = offset - offset_mean
            centered[:, np.all(X == X[0], axis=0)] = 0.
            scale = np.maximum(np.sqrt(np.mean(centered**2, axis=0)), STD_FLOOR)
            Z = (X - mean) / scale
            if not np.isfinite(Z).all():
                raise FloatingPointError("Unsupported full-z morphology scale")
            costs["standardization_coordinates"] = int(X.size)
            chosen = [0]; minimum = np.sum((Z - Z[0])**2, axis=1)
            costs["anchor_distance_coordinates"] += int(Z.size)
            for _ in range(1, min(anchors, len(Z))):
                deadline_check(deadline)
                candidate = int(np.argmax(minimum))
                if minimum[candidate] == 0: break
                chosen.append(candidate)
                minimum = np.minimum(minimum, np.sum((Z - Z[candidate])**2, axis=1))
                costs["anchor_distance_coordinates"] += int(Z.size)
            anchor_values = Z[chosen].copy()
            selected = [dict(patient_id=rows[i][0][0], case_id=rows[i][0][1],
                support_id=rows[i][0][2]) for i in chosen]
        deadline_check(deadline)
        if (versions != base._versions() or model_identity != base.prediction_identity()
                or bound != dictionary.identity):
            raise ValueError("Control dictionary/model/flags changed during basis fitting")
        costs["seconds"] = time.monotonic() - started
        costs["owned_state_bytes"] = mean.nbytes + scale.nbytes + anchor_values.nbytes
        return BasisState(mean, scale, anchor_values, dict(schema=BASIS_SCHEMA,
            dictionary_identity=bound, model_identity=model_identity, requested_anchors=anchors,
            actual_anchors=len(anchor_values), probe_width=D, std_floor=STD_FLOOR,
            B_images=provenance, selected_anchor_ids=selected, costs=costs))
    finally:
        for module, mode in modes: module.training = mode
        base.encoder.eval()


class ControlScenarioBank:
    """Owned fitting-only raw native beta[S,G,D], canonical scenario first."""
    def __init__(self, betas, scenario_ids, gene_ids, model_identity, canonical_identity,
                 training_patient_ids, metadata):
        self.scenario_ids = checked_ids(scenario_ids, "control scenario IDs")
        self.gene_ids = checked_ids(gene_ids, "control scenario genes")
        self.operator_ids = ("joint_regression",)
        self.training_patient_ids = checked_ids(training_patient_ids, "original B patients")
        self.model_identity, self.canonical_identity = checked_sha(model_identity), checked_sha(canonical_identity)
        self._betas = owned_array(betas, ndim=3)
        if (self.scenario_ids[0] != "canonical" or len(self.training_patient_ids) < 2
                or self._betas.shape[:2] != (len(self.scenario_ids), len(self.gene_ids))
                or not 3 <= self._betas.shape[2] <= 192 or self._betas.shape[2] % 3):
            raise ValueError("Complete original-B raw-beta [S,G,3r] bank required")
        self._metadata_json = json.dumps(clean_metadata(metadata), sort_keys=True)
        self._identity = self._compute_identity()

    @property
    def betas(self): return self._betas.copy()
    @property
    def payloads(self): return self._betas.copy()
    @property
    def metadata(self): return json.loads(self._metadata_json)
    @property
    def identity(self):
        self.validate(); return self._identity

    def _compute_identity(self):
        return identity(dict(schema="virtualst.native_joint_controls.scenarios.v001",
            betas=array_identity(self._betas), scenario_ids=self.scenario_ids,
            operator_ids=self.operator_ids, gene_ids=self.gene_ids,
            model_identity=self.model_identity, canonical_identity=self.canonical_identity,
            training_patient_ids=self.training_patient_ids, metadata=self.metadata))

    def validate(self):
        if self._identity != self._compute_identity():
            raise ValueError("Frozen raw-beta bank changed")
        return self


def _manifest(cases, block_manifest):
    if type(block_manifest) is not dict or set(block_manifest) != {case.case_id for case in cases}:
        raise ValueError("Predeclared block manifest must map EXACT B case IDs")
    result = {}
    for case in cases:
        labels = block_manifest[case.case_id]
        if (type(labels) not in (list, tuple) or len(labels) != case.image.n_supports
                or any(type(label) is not str or not label or len(label) > 512 for label in labels)):
            raise ValueError("Nonempty geometric block labels must align original support IDs")
        result[case.case_id] = list(labels)
    return result


def compile_control_scenarios(dictionary, B_cases, block_manifest, *, caches=None, deadline=math.inf):
    """Recompute all patient/block deletions with the ORIGINAL B denominator.

    Every solve receives all original patients, including a wholly deleted one.
    Original images/counts/masks are checked before deletion. Shared trained theta
    retains all its B ancestry; these are sensitivity scenarios, never OOF fits.
    """
    started = time.monotonic(); deadline_check(deadline)
    if type(dictionary) is not ControlDictionary or dictionary.kind != "joint_regression":
        raise TypeError("Own joint_regression dictionary required")
    bound = dictionary.identity; base = dictionary.base_model; versions = base._versions()
    cases = _check_B_cases(base, B_cases, caches); manifest = _manifest(cases, block_manifest)
    patients = dictionary.training_patient_ids
    costs = dict(original_ancestry_cases=len(cases), canonical_recompilations=0,
        deletion_compilations=0, patient_deletion_compilations=0, block_deletion_compilations=0,
        ancestry_count_mask_bytes=sum(case.counts.numel() * case.counts.element_size()
            + case.observed.numel() * case.observed.element_size() for case in cases),
        ancestry_image_hash_bytes=sum(sum(getattr(case.image, name).numel()
            * getattr(case.image, name).element_size() for name in
            ("local_views", "context_views", "native_weights", "token_positions", "geometry"))
            for case in cases if caches is None or caches.get(case.case_id) is None))
    scenarios, betas, scenario_ids = [], [dictionary.beta], ["canonical"]
    try:
        costs["canonical_recompilations"] += 1
        replay = _costed_call(compile_control_dictionary, costs, "canonical_", base, cases,
            base.preprocessing, caches, kind="joint_regression", deadline=deadline)
        _add_costs(costs, replay.costs, "canonical_")
        if replay.identity != bound:
            raise ValueError("Canonical raw-beta replay differs from calibrated own dictionary")
        declarations = []
        for patient in patients:
            own = [case for case in cases if case.patient_id == patient]
            declarations.append(("patient", patient, None,
                {case.case_id: tuple(case.image.support_ids) for case in own}))
            for block in sorted({label for case in own for label in manifest[case.case_id]}):
                excluded = {case.case_id: tuple(support for support, label in
                    zip(case.image.support_ids, manifest[case.case_id]) if label == block) for case in own}
                declarations.append(("block", patient, block, {k: v for k, v in excluded.items() if v}))
        with torch.no_grad():
            for deletion_kind, patient, block, excluded in declarations:
                deadline_check(deadline)
                moments = _costed_call(compile_contrast_moments, costs, "moment_", base, cases,
                    base.preprocessing, caches, deadline=deadline, excluded_supports=excluded)
                _add_costs(costs, moments.costs, "moment_")
                if moments.patient_ids != patients:
                    raise ValueError("Deletion changed the original complete B patient denominator")
                solved = _costed_call(solve_joint, costs, "solve_", moments, patients,
                    config=base.config, deadline=deadline)
                _add_costs(costs, solved.costs, "solve_")
                value = solved.beta.detach().cpu().numpy().copy()
                if value.shape != betas[0].shape or not np.isfinite(value).all():
                    raise ValueError("Deletion must retain complete finite raw native beta")
                betas.append(value)
                scenario_ids.append("delete:" + identity(dict(kind=deletion_kind,
                    patient_id=patient, block_id=block)))
                scenarios.append(dict(kind=deletion_kind, patient_id=patient, block_id=block,
                    excluded_supports={key: list(value) for key, value in excluded.items()},
                    moments_identity=moments.identity, solve_identity=solved.identity,
                    moments_costs=moments.costs, solve_costs=solved.costs))
                costs["deletion_compilations"] += 1
                costs[deletion_kind + "_deletion_compilations"] += 1
        deadline_check(deadline)
        if versions != base._versions() or dictionary.identity != bound:
            raise ValueError("Control dictionary/flags changed during deletion compilation")
        costs["seconds"] = time.monotonic() - started
        costs["owned_beta_bank_bytes"] = sum(value.nbytes for value in betas)
        return ControlScenarioBank(np.stack(betas), scenario_ids, dictionary.gene_ids,
            base.prediction_identity(), bound, patients,
            dict(schema="virtualst.native_joint_controls.scenarios.v001", dictionary_identity=bound,
                B_patient_ids=list(patients), B_case_ids=[case.case_id for case in cases],
                block_manifest=manifest, scenarios=scenarios, costs=costs,
                interpretation="FIXED_THETA_SENSITIVITY_ORIGINAL_B_DENOMINATOR_NOT_OOF",
                response="RAW_NATIVE_BETA_NO_SCALE_ASINH_PHI", centering="FRESH_REMAINING_OBSERVED_SET"))
    except BaseException as error:
        costs["seconds"] = time.monotonic() - started
        error.costs = dict(costs)
        raise


@dataclass(frozen=True)
class ControlEnvelopeFitConfig:
    seconds: float
    base_config: ControlFitConfig
    solver_config: SolverConfig = field(default_factory=SolverConfig)
    basis_anchors: int = 1
    finalization_fraction: float = .2
    base_fraction: float = .6

    def __post_init__(self):
        if (type(self.seconds) not in (int, float) or not math.isfinite(self.seconds) or self.seconds <= 0
                or type(self.base_config) is not ControlFitConfig or type(self.solver_config) is not SolverConfig):
            raise ValueError("Explicit finite control/base/solver budgets required")
        if type(self.basis_anchors) is not int or not 1 <= self.basis_anchors <= 256:
            raise ValueError("Prospective anchor count in [1,256] required")
        for name in ("finalization_fraction", "base_fraction"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError("Prospective fraction in (0,1) required")


@dataclass(frozen=True)
class ControlEnvelopeTrainingCheckpoint:
    """Fitting-only checkpoint; persistent trainer resume is not claimed."""
    base_result: object
    stage: str
    coefficient_fit: object | None = None


def _restrict_full_F_panel(cases, genes, *, deadline=math.inf):
    restricted, originals, patient_seen = [], [], {}
    for case in cases:
        deadline_check(deadline)
        case.validate()
        lookup = {gene: index for index, gene in enumerate(case.gene_ids)}
        y = torch.full((case.image.n_supports, len(genes)), float("nan"), dtype=torch.float64)
        mask = torch.zeros_like(y, dtype=torch.bool)
        for column, gene in enumerate(genes):
            if gene in lookup:
                y[:, column] = case.counts[:, lookup[gene]]
                mask[:, column] = case.observed[:, lookup[gene]]
        if bool((y[mask] != y[mask].floor()).any()):
            raise ValueError("Observed full-F native labels must be integer captured counts")
        patient_seen.setdefault(case.patient_id, torch.zeros(len(genes), dtype=torch.int64))
        patient_seen[case.patient_id] += mask.sum(0)
        restricted.append(NativeTrainingCase(case.image, genes, y, mask))
        originals.append(dict(case_id=case.case_id, patient_id=case.patient_id,
            gene_ids=list(case.gene_ids), counts=array_identity(case.counts.numpy()),
            observed=array_identity(case.observed.numpy())))
    unsupported = [patient for patient, seen in patient_seen.items() if bool((seen == 0).any())]
    return tuple(restricted), originals, unsupported


def fit_control(kind, cases, *, B_patient_ids, block_manifest, backbone_factory, base_reference,
                joint_config, panel_size, config, panel_gene_ids=None, device="cpu", export_directory=None):
    """Fit one complete control; interruption never yields a completed zero.

    Regression: B-only native response fit, B basis/deletions, sealed C H-only
    predictions, finite C envelope and strict actual-float rescore. Fixed read:
    one independent full-F fit on the supplied candidate-B panel, K1/ones and no
    calibration solver/certificate. Every completed path replays its own final
    dictionary before optional exclusive export within the total finite budget.
    """
    kind = checked_kind(kind, joint_config)
    if type(config) is not ControlEnvelopeFitConfig or type(joint_config) is not JointOperatorConfig:
        raise TypeError("Exact finite control-envelope and joint configs required")
    cases = tuple(cases)
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting-only NativeTrainingCase objects required")
    checked_ids(tuple(case.case_id for case in cases), "unique full-F fitting cases")
    declared = checked_ids(B_patient_ids, "candidate panel-B patients")
    patients = {case.patient_id for case in cases}
    if not set(declared) <= patients:
        raise ValueError("Declared B patient missing from full-F fitting pool")
    if not callable(backbone_factory):
        raise TypeError("Caller-supplied backbone factory required")
    if type(panel_size) is not int or panel_size < 1:
        raise ValueError("Prospective positive panel size required")
    if export_directory is not None and Path(export_directory).exists():
        raise FileExistsError("Control export requires an exclusive NEW directory")
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    B = tuple(case for case in cases if case.patient_id in set(declared))
    C = tuple(case for case in cases if case.patient_id not in set(declared)) if kind == "joint_regression" else ()
    started = time.monotonic(); deadline = started + config.seconds
    main_deadline = started + config.seconds * (1 - config.finalization_fraction)
    base_seconds = min(config.base_config.seconds,
        config.seconds * (1 - config.finalization_fraction) * config.base_fraction)
    effective_base = replace(config.base_config, seconds=base_seconds)
    mode = "REFERENCE_ENVELOPE" if kind == "joint_regression" else "FULL_F_FIXED_EXTRA_READ"
    report = dict(schema="virtualst.native_joint_controls.fit.v001", kind=kind,
        status="NO_COMPLETE_PREDICTOR", complete_predictor=False, mode=mode,
        config=asdict(config), joint_config=asdict(joint_config), effective_base_seconds=base_seconds,
        requested_B_patient_ids=list(declared), B_patient_ids=sorted({case.patient_id for case in B}),
        C_patient_ids=sorted({case.patient_id for case in C}), F_patient_ids=sorted(patients),
        B_case_ids=[case.case_id for case in B], C_case_ids=[case.case_id for case in C],
        F_case_ids=[case.case_id for case in cases], panel_B_patient_ids=sorted(set(declared)),
        operator_ids=[kind], dictionary_frozen_before_C=False, C_prediction_pass_completed=False,
        phases=[], costs=dict(C_case_forwards=0, C_target_alignments=0, final_code_replays=0, export_calls=0),
        C_forward_costs={}, export="NOT_REQUESTED", scientific_fits=0,
        scope="CONSTRUCTED_SOURCE_CONTROL_NO_EFFICACY_OR_FINAL_MAINLINE_CLAIM",
        precision="IMAGE32_HEAD64_NATIVE_MIXTURE_CPU64_EXACT_STORED_FLOAT_CALIBRATION",
        independence="SHARED_B_THETA_NOT_OOF_C_IS_COEFFICIENT_SUPERVISION" if kind == "joint_regression"
            else "INDEPENDENT_FULL_F_LABELS_WEIGHTS_SCALES_AND_LIVE_FREE_CODES",
        capacity="FIXED_EXTRA_READ_DISCLOSES_G_TIMES_R_EXTRA_ACTIVE_PARAMETERS_NO_EQUAL_CAPACITY_CLAIM"
            if kind == "fixed_extra_read" else "NATIVE_RESPONSE_BETA_IS_EXPLICIT_FITTED_CONTROL_STATE")
    stage = "entry"; base_result = coefficient_fit = dictionary = predictor = None
    base = None; export_started = False

    def finish(status, complete=False):
        report.update(status=status, complete_predictor=complete, stopped_stage=stage,
            elapsed_seconds=time.monotonic() - started)
        if base is not None:
            report["base_model_costs"], report["base_encoder_costs"] = dict(base.costs), dict(base.encoder.costs)
        checkpoint = None if base_result is None else ControlEnvelopeTrainingCheckpoint(base_result, stage, coefficient_fit)
        return ControlFitResult(predictor if complete else None, report, checkpoint)

    if kind == "joint_regression" and len(patients) < 3:
        report["reason"] = "Regression envelope requires F>=3; independent full-F direct remains a separate control"
        return finish("UNSUPPORTED_LOW_PATIENT_MODE")
    if kind == "joint_regression" and len(declared) < 2:
        raise ValueError("Regression reference episodes require at least two B patients")
    if kind == "fixed_extra_read" and panel_gene_ids is None:
        report["reason"] = "Caller candidate-B common panel is mandatory before full-F fitting"
        return finish("UNSUPPORTED_COMMON_PANEL")
    panel = None if panel_gene_ids is None else checked_ids(panel_gene_ids, "caller common evaluation panel")
    if kind == "fixed_extra_read" and panel_size != len(panel):
        raise ValueError("Fixed extra read panel_size must equal the complete caller common panel")
    try:
        if kind == "joint_regression":
            _manifest(B, block_manifest); fitting = B
        else:
            stage = "full_F_common_panel_restriction"; report["phases"].append(stage)
            fitting, originals, unsupported = _restrict_full_F_panel(cases, panel, deadline=main_deadline)
            report["original_F_inputs"] = originals
            report["panel_gene_ids"] = list(panel)
            report["unsupported_panel_patient_ids"] = unsupported
            if unsupported:
                report["reason"] = "Frozen preprocessor cannot retain every declared panel gene across full-F patients"
                return finish("UNSUPPORTED_COMMON_PANEL")
        stage = "B_dictionary_fit" if kind == "joint_regression" else "full_F_fixed_extra_read_fit"
        report["phases"].append(stage); deadline_check(main_deadline)
        base_result = fit_control_dictionary(fitting, kind=kind, backbone_factory=backbone_factory,
            base_reference=base_reference, joint_config=joint_config, panel_size=panel_size,
            config=effective_base, device=device)
        report["base_fit"] = base_result.report
        if base_result.model is None or not base_result.report.get("complete_predictor", False):
            return finish("NO_COMPLETE_PREDICTOR")
        dictionary = base_result.model
        if type(dictionary) is not ControlDictionary or dictionary.kind != kind:
            raise ValueError("Fitter must return the exact own complete control dictionary")
        base = dictionary.base_model; base.eval(); bound = dictionary.identity
        if panel is None: panel = dictionary.gene_ids
        if set(panel) != set(dictionary.gene_ids):
            raise ValueError("Control fit changed the caller's complete common panel")
        report["panel_gene_ids"] = list(panel)
        report["calibrated_dictionary_identity"] = bound
        report["base_preprocessing_identity"] = base.preprocessing.identity
        report["dictionary_frozen_before_C"] = True
        caches = {}
        for case in fitting:
            deadline_check(main_deadline); caches[case.case_id] = base.encoder.prefix_cache(case.image)
        report["fitting_prefix_cache_bytes"] = sum(cache.nbytes for cache in caches.values())
        stage = "B_basis_and_scenarios" if kind == "joint_regression" else "full_F_constant_basis"
        report["phases"].append(stage)
        basis = fit_control_basis(dictionary, [case.image for case in fitting],
            anchors=config.basis_anchors if kind == "joint_regression" else 1, caches=caches, deadline=main_deadline)
        report["basis_identity"] = basis.identity; report["basis_costs"] = basis.metadata["costs"]
        if kind == "fixed_extra_read":
            coefficients = np.ones((1, 1, len(dictionary.gene_ids)), dtype=np.float64)
            report["calibration"] = dict(status="NOT_APPLICABLE_CALIBRATION", strict=False,
                certificate="NOT_APPLICABLE_FULL_F_FIXED_EXTRA_READ", C_split=False)
        else:
            bank = _costed_call(compile_control_scenarios, report["costs"], "scenario_", dictionary,
                B, block_manifest, caches=caches, deadline=main_deadline)
            if bank.canonical_identity != bound:
                raise ValueError("Raw-beta bank does not bind the frozen own dictionary")
            report["scenario_ids"], report["scenario_metadata"] = list(bank.scenario_ids), bank.metadata
            _add_costs(report["costs"], bank.metadata["costs"], "scenario_")
            # All complete C H-only means precede ANY target alignment/validation.
            stage = "C_H_only_predictions"; report["phases"].append(stage); predictions = []
            payloads = bank.payloads
            for case in C:
                deadline_check(main_deadline)
                direct, branches, z, costs = decompose_control_batch(dictionary, case.image,
                    payloads, deadline=main_deadline)
                pi = basis_values(basis, z)
                predictions.append((case, direct, branches, pi))
                report["costs"]["C_case_forwards"] += 1
                _add_costs(report["C_forward_costs"], costs)
            report["C_prediction_pass_completed"] = True
            if dictionary.identity != bound:
                raise ValueError("Frozen own dictionary changed during sealed C predictions")
            stage = "C_native_target_alignment"; report["phases"].append(stage)
            calibration, unusable = [], []
            patient_n_obs = {patient: 0 for patient in report["C_patient_ids"]}
            for case, direct, branches, pi in predictions:
                deadline_check(main_deadline)
                y, mask = align_case(case, base.preprocessing)
                report["costs"]["C_target_alignments"] += 1
                patient_n_obs[case.patient_id] += int(mask.sum())
                if not bool(mask.any()): unusable.append(case.case_id); continue
                calibration.append(ControlCalibrationCase(case.case_id, case.patient_id, direct, branches, pi,
                    y.detach().cpu().numpy(), mask.detach().cpu().numpy(), bank.scenario_ids,
                    bank.gene_ids, bank.operator_ids, metadata=dict(dictionary_identity=bound)))
            report["unusable_C_case_ids"] = unusable; report["C_patient_n_obs"] = patient_n_obs
            report["excluded_empty_C_patient_ids"] = [p for p, n in patient_n_obs.items() if n == 0]
            report["calibration_case_identities"] = [case.identity for case in calibration]
            if calibration:
                stage = "C_operator_coefficient_fit"; report["phases"].append(stage)
                numeric = tuple(case.numeric_adapter() for case in calibration)
                coefficient_fit = fit_coefficients(numeric, scale_squared=base.global_scale_squared,
                    config=config.solver_config, deadline=main_deadline)
                report["coefficient_solver"] = _operator_report(coefficient_fit.report)
                if not coefficient_fit.report.get("finite_search_completed", False):
                    report["calibration"] = dict(status="INCOMPLETE_COEFFICIENT_SEARCH", strict=False)
                    return finish("NO_COMPLETE_PREDICTOR")
                stage = "strict_saved_float_calibration_rescore"; report["phases"].append(stage)
                certificate = repair_and_certify(numeric, coefficient_fit.coefficients,
                    scale_squared=base.global_scale_squared, ridge=config.solver_config.ridge,
                    max_shrinks=config.solver_config.certificate_shrinks, deadline=deadline)
                coefficients = certificate.coefficients
                report["calibration"] = _operator_report(certificate.report)
                if not (certificate.report.get("strict", False) and certificate.report.get("complete", False)):
                    return finish("NO_COMPLETE_PREDICTOR")
                report["calibrated_zero"] = not bool(np.any(coefficients))
            else:
                coefficients = np.zeros((basis.K, 1, len(dictionary.gene_ids)), dtype=np.float64)
                mode = "DIRECT_NO_CALIBRATION_MODE"; report["mode"] = mode
                report["calibration"] = dict(status="STRUCTURAL_ZERO_NO_USABLE_C", strict=True,
                    certificate="STRUCTURAL_EXACT_DIRECT_ONLY_NO_C_GENERALIZATION_CLAIM")
        stage = "canonical_dictionary_identity_replay"; report["phases"].append(stage)
        deadline_check(deadline); report["costs"]["final_code_replays"] += 1
        replay = _costed_call(compile_control_dictionary, report["costs"], "final_replay_", base,
            fitting, base.preprocessing, caches, kind=kind,
            fixed_codes=dictionary.fixed_codes if kind == "fixed_extra_read" else None, deadline=deadline)
        _add_costs(report["costs"], replay.costs, "final_replay_")
        if replay.identity != bound or basis.metadata.get("dictionary_identity") != bound:
            raise ValueError("Final dictionary/basis differs from the calibrated frozen state")
        receipt = identity(dict(dictionary_identity=bound, basis_identity=basis.identity,
            coefficients=array_identity(coefficients), mode=mode, calibration=report["calibration"]))
        provenance = dict(mode=mode, B_patient_ids=report["B_patient_ids"], C_patient_ids=report["C_patient_ids"],
            F_patient_ids=report["F_patient_ids"], B_case_ids=report["B_case_ids"], C_case_ids=report["C_case_ids"],
            F_case_ids=report["F_case_ids"], panel_gene_ids=list(panel), panel_B_patient_ids=report["B_patient_ids"],
            calibration_receipt_id=receipt)
        predictor = NativeExplanationPredictor(dictionary, basis, coefficients, provenance=provenance)
        report["prediction_identity"] = predictor.prediction_identity()
        report["coefficient_identity"] = array_identity(coefficients)
        report["calibration_receipt_id"] = receipt
        deadline_check(deadline)
        if export_directory is not None:
            stage = "exclusive_H_only_export"; report["phases"].append(stage)
            from .persistence import save_h_only
            export_started = True; report["export"] = "INCOMPLETE"
            report["costs"]["export_calls"] += 1
            save_h_only(predictor, export_directory, deadline=deadline)
            deadline_check(deadline); report["export"] = "COMPLETE_EXCLUSIVE_H_ONLY"
        stage = "control_predictor_complete"
        return finish("COMPLETE" if mode == "REFERENCE_ENVELOPE" else mode, True)
    except (TimeoutError, ValueError, FloatingPointError, RuntimeError, OSError) as error:
        if export_directory is not None and (export_started or isinstance(error, TimeoutError)):
            from .persistence import mark_export_failure
            mark_export_failure(export_directory, error, phase=stage)
            report["export"] = "FAILED_UNLOADABLE"
        report["failure"] = dict(type=type(error).__name__, message=str(error)[:1024])
        return finish("NO_COMPLETE_PREDICTOR")
