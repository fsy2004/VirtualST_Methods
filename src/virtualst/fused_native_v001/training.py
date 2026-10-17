"""Finite patient-grouped learning for the native-count construction.

The auxiliary is a further-Jensen lower bound on an ELBO.  Its coefficient is
fixed within a control, and free case posteriors never enter deployment state.
This small full-batch implementation does not adapt an image encoder's pixels.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import torch

from .contracts import AtomicCase, validate_cases
from .joint import DiagonalPosterior, jensen_elbo_bound
from .model import FusionModel
from .reference import ReferenceBank


@dataclass(frozen=True)
class Control:
    gamma: float = 0.0
    residual: float = 1e-3
    reference: float = 1e-3
    adapter: float = 1e-3
    loadings: float = 1e-3
    reference_enabled: bool = True
    reference_dropout: float = 0.2

    def __post_init__(self) -> None:
        for name in ("gamma", "residual", "reference", "adapter", "loadings"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.reference_enabled, bool):
            raise ValueError("reference_enabled must be boolean")
        if (isinstance(self.reference_dropout, bool)
                or not math.isfinite(self.reference_dropout)
                or not 0 <= self.reference_dropout <= 1):
            raise ValueError("reference_dropout must be in [0, 1]")


@dataclass
class FitResult:
    model: FusionModel
    bank: ReferenceBank
    report: dict[str, Any]


@dataclass
class SelectionResult:
    # A cap before final refitting returns no deployment artifact.  An inner-fold
    # model must never masquerade as a refit on all fitting patients.
    model: FusionModel | None
    bank: ReferenceBank | None
    report: dict[str, Any]
    transform_query: Callable[[AtomicCase], AtomicCase] | None = None


def _patients(cases: Sequence[AtomicCase]) -> dict[str, list[AtomicCase]]:
    groups: dict[str, list[AtomicCase]] = {}
    for case in cases:
        groups.setdefault(case.patient_id, []).append(case)
    return groups


def _normalizers(cases: Sequence[AtomicCase]) -> dict[str, int]:
    normalizers = {
        patient: sum(int(case.observed.sum().item()) for case in grouped)
        for patient, grouped in _patients(cases).items()
    }
    empty = [patient for patient, count in normalizers.items() if count == 0]
    if empty:
        raise ValueError(f"patients with no observed entries cannot be scored: {empty}")
    return normalizers


def patient_mse(
    model: FusionModel,
    cases: Sequence[AtomicCase],
    bank: ReferenceBank | None,
    *,
    reference_enabled: bool = True,
) -> torch.Tensor:
    """Pool all observed entries per patient, then give each patient equal mass."""
    cases = validate_cases(cases, require_truth=True)
    normalizers = _normalizers(cases)
    totals: dict[str, torch.Tensor] = {}
    for case in cases:
        prediction = model.predict_mean(
            case.without_truth(), bank, exclude_patient=case.patient_id,
            reference_enabled=reference_enabled,
        )
        mask = case.observed
        value = (prediction[mask] - case.targets[mask]).square().sum()
        totals[case.patient_id] = totals.get(case.patient_id, value.new_zeros(())) + value
    return torch.stack([totals[p] / normalizers[p] for p in normalizers]).mean()


def _limits(max_steps: int, seconds: float, lr: float) -> None:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")


def _finite_parameters(model: torch.nn.Module, posteriors: Mapping[str, torch.nn.Module]) -> bool:
    return all(bool(torch.isfinite(p).all()) for module in (model, *posteriors.values())
               for p in module.parameters())


def _finite_tree(value: Any) -> bool:
    """Adam moments and scalar state must be finite before a step is committed."""
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, Mapping):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _snapshot(model: torch.nn.Module, posteriors: Mapping[str, torch.nn.Module], optimizer: Any):
    return (
        copy.deepcopy(model.state_dict()),
        {key: copy.deepcopy(q.state_dict()) for key, q in posteriors.items()},
        copy.deepcopy(optimizer.state_dict()),
    )


def _restore(model: torch.nn.Module, posteriors: Mapping[str, torch.nn.Module], optimizer: Any, state) -> None:
    model.load_state_dict(state[0])
    for key, q in posteriors.items():
        q.load_state_dict(state[1][key])
    optimizer.load_state_dict(state[2])


def _objective(model, bank, cases, control, posteriors, reference_modes, normalizers):
    mse_by_patient: dict[str, torch.Tensor] = {}
    neg_bound_by_patient: dict[str, torch.Tensor] = {}
    penalties = []
    raw_bound = None
    for case in cases:
        fields = model.fields(
            case.without_truth(), bank, exclude_patient=case.patient_id,
            reference_enabled=reference_modes[case.case_id],
        )
        prediction = case.aggregate(fields.m)
        mask = case.observed
        sse = (prediction[mask] - case.targets[mask]).square().sum()
        mse_by_patient[case.patient_id] = mse_by_patient.get(
            case.patient_id, sse.new_zeros(())) + sse
        if control.gamma > 0:
            q = posteriors[case.case_id]
            bound = jensen_elbo_bound(case, fields.m, fields.L, q.location, q.logsd)
            neg_bound_by_patient[case.patient_id] = neg_bound_by_patient.get(
                case.patient_id, bound.new_zeros(())) - bound
            raw_bound = bound if raw_bound is None else raw_bound + bound
        penalties.append(model.regularization(
            fields, residual=control.residual, reference=control.reference,
            adapter=control.adapter, loadings=control.loadings if control.gamma > 0 else 0.0,
        ))
    mse = torch.stack([mse_by_patient[p] / n for p, n in normalizers.items()]).mean()
    auxiliary = (torch.stack([neg_bound_by_patient[p] / n
                             for p, n in normalizers.items()]).mean()
                 if control.gamma > 0 else mse.new_zeros(()))
    penalty = torch.stack(penalties).mean()
    objective = mse + control.gamma * auxiliary + penalty
    return objective, {
        "objective": float(objective.detach()), "native_raw_mse": float(mse.detach()),
        "patient_normalized_negative_bound": float(auxiliary.detach()),
        "summed_case_bound": float(raw_bound.detach()) if raw_bound is not None else None,
        "penalty": float(penalty.detach()),
    }


def fit_model(
    cases: Sequence[AtomicCase], gene_ids: Sequence[str], control: Control, *,
    model_kwargs: Mapping[str, Any] | None = None, max_steps: int = 32,
    seconds: float = 30.0, lr: float = 0.01, seed: int = 20261017,
) -> FitResult:
    """Return the latest finite committed state, with irreversible work counters.

    A complete case bound (including its single KL) is summed within patient and
    divided by that patient's TOTAL observed entries across all their cases.
    """
    started = time.perf_counter()
    _limits(max_steps, seconds, lr)
    if not isinstance(control, Control):
        raise TypeError("control must be a Control")
    cases = validate_cases(cases, require_truth=True)
    normalizers = _normalizers(cases)
    bank = ReferenceBank.from_cases(cases, gene_ids)
    kwargs = dict(model_kwargs or {})
    for reserved in ("input_dim", "gene_ids"):
        if reserved in kwargs:
            raise ValueError(f"model_kwargs cannot override {reserved}")
    kwargs.setdefault("seed", seed)
    kwargs.setdefault("dtype", cases[0].features.dtype)
    if control.gamma == 0:
        kwargs["loading_init"] = 0.0
    else:
        kwargs.setdefault("loading_init", 0.01)
    model = FusionModel(cases[0].features.shape[1], gene_ids, **kwargs).to(
        device=cases[0].features.device)
    model.expected_feature_identity = cases[0].feature_identity
    model.reference_enabled = control.reference_enabled
    model.joint_training_enabled = control.gamma > 0
    initialization = model.initialize_mean(bank.gene_scale)
    if control.gamma == 0:
        for parameter in model.loading_parameters():
            parameter.requires_grad_(False)
    model_parameter = next(model.parameters())
    posteriors = {
        case.case_id: DiagonalPosterior(
            model.latent_dim, dtype=model_parameter.dtype, device=model_parameter.device)
        for case in cases
    } if control.gamma > 0 else {}
    parameters = [p for p in model.parameters() if p.requires_grad]
    parameters += [p for q in posteriors.values() for p in q.parameters() if p.requires_grad]
    # No unreported AdamW default weight decay: all penalties are declared above.
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    attempts = executed = committed = 0
    history: list[dict[str, Any]] = []
    enabled = {case.case_id: control.reference_enabled for case in cases}
    latest_reference_modes = dict(enabled)
    status = "max_steps"
    failure = None
    latest_metrics = None
    initial_metrics = None
    latest_finite = False
    state = _snapshot(model, posteriors, optimizer)
    # Saved features can have an upstream encoder graph; preserve that graph.
    # The optimizer here owns only this small learner and free case posteriors.
    retain_graph = any(case.features.requires_grad for case in cases)
    try:
        with torch.no_grad():
            if time.perf_counter() - started < seconds:
                objective, metrics = _objective(
                    model, bank, cases, control, posteriors, enabled, normalizers)
            else:
                objective, metrics = None, None
        if objective is None:
            status = "time_cap"
        elif not bool(torch.isfinite(objective)) or not _finite_parameters(model, posteriors):
            status = "nonfinite_initial_objective"
        else:
            latest_finite = True
            initial_metrics = latest_metrics = metrics
            for step in range(max_steps):
                if time.perf_counter() - started >= seconds:
                    status = "time_cap"
                    break
                modes = {
                    case.case_id: control.reference_enabled and (
                        float(torch.rand((), generator=generator)) >= control.reference_dropout)
                    for case in cases
                }
                optimizer.zero_grad(set_to_none=True)
                objective, before = _objective(
                    model, bank, cases, control, posteriors, modes, normalizers)
                if not bool(torch.isfinite(objective)):
                    status = "nonfinite_pre_step_objective"
                    break
                objective.backward(retain_graph=retain_graph)
                grads = [p.grad for p in parameters if p.grad is not None]
                if any(not bool(torch.isfinite(grad).all()) for grad in grads):
                    status = "nonfinite_gradient"
                    break
                grad_norm = math.sqrt(sum(float(grad.detach().square().sum()) for grad in grads))
                if time.perf_counter() - started >= seconds:
                    status = "time_cap"
                    break
                state = _snapshot(model, posteriors, optimizer)
                event = {"step": step, "before": before, "gradient_norm": grad_norm,
                         "reference_enabled_by_case": modes, "committed": False}
                # Attempt immediately precedes the call; executed means it returned.
                attempts += 1
                try:
                    optimizer.step()
                    executed += 1
                    capped = time.perf_counter() - started >= seconds
                    cap_phase = "post_step_before_objective"
                    finite = (not capped and _finite_parameters(model, posteriors)
                              and _finite_tree(optimizer.state_dict()))
                    if finite:
                        capped = time.perf_counter() - started >= seconds
                        if capped:
                            finite = False
                        else:
                            with torch.no_grad():
                                after_objective, after = _objective(
                                    model, bank, cases, control, posteriors, modes, normalizers)
                            # The verification pass itself may consume the
                            # remaining budget. Never commit an expired proposal.
                            capped = time.perf_counter() - started >= seconds
                            cap_phase = "post_step_objective"
                            finite = not capped and bool(torch.isfinite(after_objective))
                    if not finite:
                        _restore(model, posteriors, optimizer, state)
                        status = "time_cap" if capped else "nonfinite_post_step_rollback"
                        if capped:
                            event["cap_phase"] = f"{cap_phase}; proposal_rolled_back"
                    else:
                        committed += 1
                        latest_metrics = after
                        latest_reference_modes = dict(modes)
                        event["after"] = after
                        event["committed"] = True
                except Exception as error:
                    _restore(model, posteriors, optimizer, state)
                    status = "optimizer_exception_rollback"
                    failure = {"type": type(error).__name__, "message": str(error)}
                event["elapsed_seconds"] = time.perf_counter() - started
                history.append(event)
                if not event["committed"]:
                    break
    except Exception as error:
        # Initial/forward/backward exceptions preserve the most recent committed
        # parameters.  Costs already incurred remain in the receipt.
        status = "objective_exception"
        failure = {"type": type(error).__name__, "message": str(error)}
    final_patient_mse = None
    final_patient_mse_status = "UNKNOWN_no_finite_state"
    if latest_finite:
        if time.perf_counter() - started >= seconds:
            final_patient_mse_status = "UNKNOWN_time_cap_no_extra_forward"
        else:
            try:
                with torch.no_grad():
                    final_score = patient_mse(
                        model, cases, bank, reference_enabled=control.reference_enabled)
                if bool(torch.isfinite(final_score)):
                    final_patient_mse = float(final_score)
                    final_patient_mse_status = "measured_at_latest_finite_state"
                else:
                    final_patient_mse_status = "UNKNOWN_nonfinite_diagnostic"
            except Exception as error:
                final_patient_mse_status = f"UNKNOWN_diagnostic_{type(error).__name__}"
    elapsed = time.perf_counter() - started
    model.eval()
    report = {
        "status": status, "failure": failure, "latest_finite_state": latest_finite,
        "control": asdict(control), "seed": seed, "max_steps": max_steps,
        "seconds_limit": seconds, "elapsed_seconds": elapsed,
        "optimizer_attempts": attempts, "optimizer_executed": executed,
        "optimizer_committed": committed, "history": history,
        "initial_metrics": initial_metrics, "latest_metrics": latest_metrics,
        "latest_metrics_reference_enabled_by_case": latest_reference_modes,
        "final_patient_mse": final_patient_mse,
        "final_patient_mse_status": final_patient_mse_status,
        "final_patient_mse_reference_enabled": control.reference_enabled,
        "final_patient_mse_state_committed_updates": committed,
        "model_constructions": 1, "bank_constructions": 1,
        "reference_bank_constructions": 1,
        "posterior_constructions": len(posteriors),
        "case_ids": [case.case_id for case in cases],
        "patient_ids": list(normalizers), "patient_observed_entries": normalizers,
        "gene_ids": list(gene_ids), "reference_bank_identity": bank.identity,
        "expected_feature_identity": cases[0].feature_identity,
        "reference_enabled": control.reference_enabled,
        "joint_training_enabled": control.gamma > 0,
        "objective_definition": "mean_patient[(pooled_observed_squared_error-gamma*sum_complete_case_bounds)/pooled_observed_entries]+mean_case_penalty",
        "kl_accounting": "once_per_case_inside_patient_observed_entry_normalizer",
        "posterior_count": len(posteriors), "posterior_saved_for_deployment": False,
        "auxiliary_kind": "further_Jensen_lower_bound_on_ELBO" if control.gamma > 0 else "disabled",
        "joint_law_fitted_claim": control.gamma > 0 and committed > 0,
        "distributional_validation_claim": False,
        "loading_initialization": kwargs["loading_init"],
        "explicit_zero_loading_comparator": control.gamma > 0 and kwargs["loading_init"] == 0,
        "mean_initialization": "fitting_bank_patient_equal_gene_scale",
        "mean_initialization_metadata": initialization,
        "feature_training_scope": "small_head_on_supplied_features; no pixel_encoder_optimizer",
        "penalty_aggregation": "mean_over_training_cases",
        "all_missing_case_policy": "allowed_within_observed_patient; one_KL_in_complete_case_bound",
    }
    # q/optimizer deliberately remain local and are discarded here.
    return FitResult(model, bank, report)


BoundaryBuilder = Callable[[Sequence[AtomicCase], Sequence[str]], tuple[
    Sequence[AtomicCase], Sequence[str], Callable[[AtomicCase], AtomicCase], Mapping[str, Any]]]


def _same_geometry(source: AtomicCase, transformed: AtomicCase) -> None:
    if (transformed.case_id != source.case_id or transformed.patient_id != source.patient_id
            or transformed.measurement_id != source.measurement_id
            or transformed.n_supports != source.n_supports
            or transformed.support_ids != source.support_ids):
        raise ValueError("boundary transform must preserve case/patient/measurement/support identities")
    for name in ("row", "col", "weight"):
        if not torch.equal(getattr(source, name), getattr(transformed, name)):
            raise ValueError("boundary transform must preserve the native support operator")


def _boundary(cases, requested_gene_ids, builder):
    if builder is None:
        prepared, genes = tuple(cases), tuple(requested_gene_ids)
        transform = lambda case: case.without_truth()
        metadata = {
            "panel_mode": "fixed_caller_panel", "panel_learning": False,
            "fitted_case_ids": [case.case_id for case in cases],
            "fitted_patient_ids": sorted({case.patient_id for case in cases}),
        }
    else:
        prepared, genes, transform, metadata = builder(tuple(cases), tuple(requested_gene_ids))
        prepared, genes, metadata = tuple(prepared), tuple(genes), dict(metadata)
        if not callable(transform):
            raise ValueError("boundary transform_query must be callable")
    if not genes or len(set(genes)) != len(genes) or any(g not in requested_gene_ids for g in genes):
        raise ValueError("boundary gene panel must be a nonempty unique subset of requested_gene_ids")
    expected_cases = {case.case_id for case in cases}
    expected_patients = {case.patient_id for case in cases}
    for field, expected in (("fitted_case_ids", expected_cases),
                            ("fitted_patient_ids", expected_patients)):
        values = metadata.get(field)
        if (not isinstance(values, (list, tuple)) or len(values) != len(set(values))
                or set(values) != expected):
            raise ValueError(f"boundary metadata {field} must exactly match its fitting boundary")
    json.dumps(metadata, allow_nan=False)
    prepared = validate_cases(prepared, require_truth=True)
    if {case.case_id for case in prepared} != expected_cases:
        raise ValueError("boundary prepared cases must exactly match inner training case identities")
    columns = [requested_gene_ids.index(gene) for gene in genes]
    originals = {case.case_id: case for case in cases}
    for case in prepared:
        original = originals[case.case_id]
        _same_geometry(original, case)
        target, mask = original.targets[:, columns], original.observed[:, columns]
        if (not torch.equal(case.observed, mask)
                or not torch.equal(case.targets[mask], target[mask])):
            raise ValueError("boundary may subset/reorder genes but must preserve raw observed counts")
    return prepared, genes, transform, metadata


def _score_held(model, bank, held, requested_gene_ids, genes, transform, reference_enabled):
    columns = [requested_gene_ids.index(gene) for gene in genes]
    totals: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    with torch.no_grad():
        for original in held:
            query = transform(original.without_truth())
            if query.targets is not None or query.observed is not None:
                raise ValueError("transform_query must return an H-only case")
            _same_geometry(original, query)
            prediction = model.predict_mean(
                query, bank, exclude_patient=original.patient_id,
                reference_enabled=reference_enabled,
            )
            # Held RNA is first accessed AFTER the H-only prediction.
            target = original.targets[:, columns]
            mask = original.observed[:, columns]
            if prediction.shape != target.shape:
                raise ValueError("held prediction must match returned gene panel and native supports")
            value = (prediction[mask] - target[mask]).square().sum()
            totals[original.patient_id] = totals.get(original.patient_id, value.new_zeros(())) + value
            counts[original.patient_id] = counts.get(original.patient_id, 0) + int(mask.sum())
    if any(count == 0 for count in counts.values()):
        raise ValueError("a held patient has no observed entries in the selected panel")
    score = torch.stack([totals[p] / counts[p] for p in counts]).mean()
    if not bool(torch.isfinite(score)):
        raise ValueError("held patient score is nonfinite")
    return float(score), counts


def select_and_refit(
    cases: Sequence[AtomicCase], gene_ids: Sequence[str], controls: Sequence[Control], *,
    model_kwargs: Mapping[str, Any] | None = None, max_steps: int = 32,
    seconds_per_fit: float = 30.0, total_seconds: float = 300.0,
    lr: float = 0.01, seed: int = 20261017,
    boundary_builder: BoundaryBuilder | None = None, max_controls: int = 8,
) -> SelectionResult:
    """Bounded LOPO control choice, then a new boundary and final fitting bank."""
    started = time.perf_counter()
    _limits(max_steps, seconds_per_fit, lr)
    if not math.isfinite(total_seconds) or total_seconds <= 0:
        raise ValueError("total_seconds must be finite and positive")
    if isinstance(max_controls, bool) or not isinstance(max_controls, int) or max_controls < 1:
        raise ValueError("max_controls must be a positive integer")
    controls, gene_ids = tuple(controls), tuple(gene_ids)
    if not controls or len(controls) > max_controls or any(not isinstance(c, Control) for c in controls):
        raise ValueError("provide a small explicit nonempty Control list within max_controls")
    cases = validate_cases(cases, require_truth=True)
    if cases[0].targets.shape[1] != len(gene_ids) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("gene_ids must uniquely index the input truth columns")
    _normalizers(cases)
    groups = _patients(cases)
    if len(groups) < 2:
        raise ValueError("LOPO control selection requires at least two patient groups")
    report: dict[str, Any] = {
        "status": "selecting", "controls": [asdict(c) for c in controls],
        "selection_unit": "patient", "selection_metric": "patient_equal_native_raw_mse",
        "panel_mode": "fixed_caller_panel" if boundary_builder is None else "boundary_callback",
        "inner_fits": [], "candidates": [], "final_fit": None,
        "selected_index": None, "selected_control": None,
        "adaptive_development_only": True,
    }
    all_fit_reports = []

    def remaining():
        return total_seconds - (time.perf_counter() - started)

    def finish(model=None, bank=None, transform_query=None):
        inner = [item["fit"] for item in report["inner_fits"]]
        final = [report["final_fit"]["fit"]] if report["final_fit"] else []
        report["costs"] = {
            "inner_fit_count": len(inner), "final_fit_count": len(final),
            "total_fit_count": len(inner) + len(final),
            "model_constructions": sum(r["model_constructions"] for r in all_fit_reports),
            "bank_constructions": sum(r["bank_constructions"] for r in all_fit_reports),
            "posterior_constructions": sum(r["posterior_constructions"] for r in all_fit_reports),
            "inner_optimizer_attempts": sum(r["optimizer_attempts"] for r in inner),
            "inner_optimizer_executed": sum(r["optimizer_executed"] for r in inner),
            "inner_optimizer_committed": sum(r["optimizer_committed"] for r in inner),
            "final_optimizer_attempts": sum(r["optimizer_attempts"] for r in final),
            "final_optimizer_executed": sum(r["optimizer_executed"] for r in final),
            "final_optimizer_committed": sum(r["optimizer_committed"] for r in final),
            "optimizer_attempts": sum(r["optimizer_attempts"] for r in all_fit_reports),
            "optimizer_executed": sum(r["optimizer_executed"] for r in all_fit_reports),
            "optimizer_committed": sum(r["optimizer_committed"] for r in all_fit_reports),
            "fit_elapsed_seconds": sum(r["elapsed_seconds"] for r in all_fit_reports),
            "elapsed_seconds": time.perf_counter() - started,
            "total_seconds_limit": total_seconds,
        }
        return SelectionResult(model, bank, report, transform_query)

    for index, control in enumerate(controls):
        fold_scores = []
        candidate = {"index": index, "status": "fitting", "fold_scores": fold_scores,
                     "patient_equal_mse": None}
        report["candidates"].append(candidate)
        for fold_index, (held_patient, held) in enumerate(groups.items()):
            if remaining() <= 0:
                candidate["status"] = report["status"] = "total_time_cap_during_selection"
                return finish()
            inner = tuple(case for case in cases if case.patient_id != held_patient)
            prepared, genes, transform, metadata = _boundary(inner, gene_ids, boundary_builder)
            if remaining() <= 0:
                candidate["status"] = report["status"] = "total_time_cap_during_boundary"
                return finish()
            fit = fit_model(
                prepared, genes, control, model_kwargs=model_kwargs, max_steps=max_steps,
                seconds=min(seconds_per_fit, remaining()), lr=lr, seed=seed + fold_index,
            )
            all_fit_reports.append(fit.report)
            receipt = {"control_index": index, "held_patient_id": held_patient,
                       "boundary": metadata, "gene_ids": list(genes), "fit": fit.report,
                       "held_patient_mse": None}
            report["inner_fits"].append(receipt)
            if (not fit.report["latest_finite_state"]
                    or fit.report["status"] not in ("max_steps", "time_cap")):
                candidate["status"] = "inner_fit_failed"
                break
            if remaining() <= 0:
                candidate["status"] = report["status"] = "total_time_cap_before_scoring"
                return finish()
            score, counts = _score_held(
                fit.model, fit.bank, held, gene_ids, genes, transform, control.reference_enabled)
            receipt["held_patient_mse"] = score
            receipt["held_patient_observed_entries"] = counts
            fold_scores.append(score)
        if len(fold_scores) == len(groups):
            candidate["status"] = "complete"
            candidate["patient_equal_mse"] = sum(fold_scores) / len(fold_scores)
    completed = [c for c in report["candidates"] if c["status"] == "complete"]
    if not completed:
        report["status"] = "no_valid_control"
        return finish()
    selected = min(completed, key=lambda c: (c["patient_equal_mse"], c["index"]))
    index = selected["index"]
    report["selected_index"] = index
    report["selected_control"] = asdict(controls[index])
    if remaining() <= 0:
        report["status"] = "total_time_cap_before_final_refit"
        return finish()
    prepared, genes, transform, metadata = _boundary(cases, gene_ids, boundary_builder)
    if remaining() <= 0:
        report["status"] = "total_time_cap_during_final_boundary"
        return finish()
    fit = fit_model(
        prepared, genes, controls[index], model_kwargs=model_kwargs, max_steps=max_steps,
        seconds=min(seconds_per_fit, remaining()), lr=lr, seed=seed,
    )
    all_fit_reports.append(fit.report)
    report["final_fit"] = {"boundary": metadata, "gene_ids": list(genes), "fit": fit.report}
    report["final_gene_ids"] = list(genes)
    report["requires_external_feature_transform"] = boundary_builder is not None
    report["status"] = ("complete" if fit.report["latest_finite_state"]
                        and fit.report["status"] in ("max_steps", "time_cap")
                        else "final_fit_failed")
    return finish(fit.model, fit.bank, transform)
