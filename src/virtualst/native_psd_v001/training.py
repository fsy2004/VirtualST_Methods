"""Finite native PSD fitting, with transactional deadlines and explicit costs.

Each call is one fit on its supplied patient boundary. Panel construction and
patient-grouped selection belong to the caller. No training continuation state
or fitting-only anchor is attached to the exported mean predictor.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import math
import time
from typing import Sequence

import torch

from virtualst.fused_native_v001.contracts import AtomicCase, _ids, validate_cases
from virtualst.fused_native_v001.reference import ReferenceBank
from .model import NativePSDModel
from .moments import compile_moments, concatenate_moments, native_cotangent
from .psd_solver import solve_psd
from .reference import reference_values


_clock = time.perf_counter
_ARMIJO = 1e-4
_TRIALS = 6


@dataclass(frozen=True)
class PSDControl:
    rho: float = 1e-3
    c_trace: float = .1
    nu: float = 1e-3
    reference_on_weight: float = .8
    epsilon_anchor: float = .01
    epsilon_rank: float = 1e-6

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.rho <= 0 or self.epsilon_anchor <= 0 or self.epsilon_rank <= 0:
            raise ValueError("rho and initialization perturbations must be positive")
        if self.c_trace < 0 or self.nu < 0 or not 0 < self.reference_on_weight < 1:
            raise ValueError("nonnegative penalties and an interior on/off mixture required")


@dataclass
class FitResult:
    model: NativePSDModel
    bank: ReferenceBank
    report: dict


class _BudgetExpired(RuntimeError):
    pass


def _digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, str(array.dtype))).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_tree_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def _tree_finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_tree_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_tree_finite(item) for item in value)
    return True


def _boundary(cases, gene_ids, dtype, device):
    """Original observed denominators and unfloored patient-equal gene densities."""
    patients = tuple(dict.fromkeys(case.patient_id for case in cases))
    counts = {patient: sum(int(case.observed.sum()) for case in cases
                          if case.patient_id == patient) for patient in patients}
    if any(count == 0 for count in counts.values()):
        raise ValueError("each supplied patient must have an original observed entry")
    G, P = len(gene_ids), len(patients)
    density_sum = torch.zeros(G, dtype=dtype, device=device)
    present_count = torch.zeros_like(density_sum)
    for patient in patients:
        numerator, denominator = torch.zeros_like(density_sum), torch.zeros_like(density_sum)
        for case in cases:
            if case.patient_id != patient:
                continue
            observed = case.observed
            target = torch.where(observed, case.targets, 0).to(dtype)
            numerator += (target / case.row_mass.to(dtype)[:, None]).sum(0)
            denominator += observed.sum(0)
        present = denominator > 0
        density_sum += numerator / denominator.clamp_min(1)
        present_count += present
    if bool((present_count == 0).any()):
        raise ValueError("each panel gene must have an original observed entry")
    q = density_sum / present_count
    weights = [case.observed.to(dtype) * (G / (P * counts[case.patient_id]))
               for case in cases]
    return patients, counts, q, weights


def fit_model(cases: Sequence[AtomicCase], gene_ids: Sequence[str], control: PSDControl, *,
              solver="profile", reference_enabled=True, model_kwargs=None,
              max_steps=128, outer_steps=4, head_steps=512, seconds=43.,
              head_seconds=8., lr=.003, seed=20261017) -> FitResult:
    """Fit one finite boundary; clocks are read around all expensive proposals.

    ``max_steps`` limits Adam updates only; ``outer_steps`` limits accepted
    profile adapter blocks. A profile block has at most six halving trials,
    including any trials following the one total old-head refinement.
    """
    started = _clock()
    cases = validate_cases(cases, require_truth=True)
    genes = _ids(gene_ids, cases[0].targets.shape[1], "gene_ids")
    if not isinstance(control, PSDControl):
        raise TypeError("control must be PSDControl")
    if solver not in ("profile", "factor_bp") or type(reference_enabled) is not bool:
        raise ValueError("solver is profile/factor_bp and reference_enabled is bool")
    for name, value in (("max_steps", max_steps), ("outer_steps", outer_steps), ("head_steps", head_steps)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, value in (("seconds", seconds), ("head_seconds", head_seconds), ("lr", lr)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if type(seed) is not int:
        raise ValueError("seed must be integer")
    kwargs = dict(model_kwargs or {})
    reserved = {"input_dim", "gene_ids", "seed", "reference_enabled"} & kwargs.keys()
    if reserved:
        raise ValueError(f"model_kwargs overrides reserved arguments: {sorted(reserved)}")
    report = dict(
        schema="virtualst.native_psd.fit.v001", solver=solver, control=asdict(control),
        status="initializing", failure=None, latest_finite_state=False,
        latest_complete_state=False, latest_state=None, last_diagnostics=None,
        seconds_limit=float(seconds), model_constructions=0, bank_constructions=0,
        posterior_count=0, optimizer_attempts=0, optimizer_executed=0,
        optimizer_committed=0, optimizer_constructions=0,
        optimizer_transaction_starts=0, head_solve_calls=0,
        head_attempted_iterations=0, head_spectral_proposals=0,
        head_committed_iterations=0, head_restarts=0, head_spectral_setup_calls=0,
        outer_attempts=0, outer_accepted=0, old_head_refinements=0,
        reference_cache_builds=0, moment_compilations=0, adapter_forwards=0,
        q_validation_spectral_calls=0, factor_cholesky_calls=0,
        head_reports=[], outer_history=[], adam_history=[],
        case_ids=[case.case_id for case in cases],
        patient_ids=list(dict.fromkeys(case.patient_id for case in cases)), gene_ids=list(genes),
        feature_identity=cases[0].feature_identity, reference_enabled=reference_enabled,
        limits=dict(max_steps=max_steps, outer_steps=outer_steps, head_steps=head_steps,
                    head_seconds=float(head_seconds), lr=float(lr), outer_eta=1.,
                    outer_halving_trials=_TRIALS, armijo=_ARMIJO, old_head_refinements=1),
        count_units=dict(adapter_forwards="one AtomicCase encode call",
                         moment_compilations="one case/mode compile_moments call",
                         reference_cache_builds="one case reference_values call",
                         head_spectral_proposals="root solver executed spectral proposals",
                         head_spectral_setup_calls="one batched spectral call; 4 per returned root solve: penalty/anchor/initial validation and initial projection",
                         optimizer_transaction_starts="Adam transaction entered before gradient preparation",
                         optimizer_attempts="actual Adam step call entered",
                         optimizer_executed="Adam step returned",
                         optimizer_committed="Adam proposal verified and committed before deadline"),
        approximation="Envelope partial derivative at returned Q; conditional head certificate does not bound adapter gradient error without derivative-size assumptions.",
        outer_or_scientific_optimum_claim=False,
    )
    report["model_constructions"] += 1
    model = NativePSDModel(cases[0].features.shape[1], genes, seed=seed,
                           reference_enabled=reference_enabled, **kwargs)
    model.to(device=cases[0].features.device)
    model.expected_feature_identity = cases[0].feature_identity
    report["bank_constructions"] += 1
    bank = ReferenceBank.from_cases(cases, genes)
    dtype, device = model.Q.dtype, model.Q.device
    patients, patient_counts, q, base_weights = _boundary(cases, genes, dtype, device)
    report["original_observed_per_patient"] = patient_counts
    report["original_observed_entries"] = sum(patient_counts.values())
    report["anchor_density"] = q.tolist()
    G, k = len(genes), model.Q.shape[-1]
    Q0 = torch.zeros_like(model.Q)
    Q0[:, 0, 0] = q
    T = torch.diag_embed((control.c_trace * control.rho * (q + control.epsilon_anchor))[:, None].expand(-1, k).clone())
    T[:, 0, 0] = 0
    initial_Q = Q0 + torch.diag_embed((control.epsilon_rank * (q + control.epsilon_anchor))[:, None].expand(-1, k))
    report["q_validation_spectral_calls"] += 1
    model.set_Q(initial_Q)
    parameters = tuple(model.adapter.parameters())
    theta0 = tuple(parameter.detach().clone() for parameter in parameters)
    ntheta = sum(parameter.numel() for parameter in parameters)
    report["initialization"] = dict(theta0_sha256=_digest(theta0),
        Q_initial_sha256=_digest((initial_Q,)), full_rank=True,
        dimension=k, factor_shape=[G, k, k], seed=seed)
    report["penalty_diagonal"] = T.diagonal(dim1=-2, dim2=-1).tolist()
    cache = []
    committed_state = None
    committed_Q = model.Q.detach().clone()
    committed_theta = tuple(parameter.detach().clone() for parameter in parameters)
    B = optimizer = None

    def check(stage):
        if _clock() - started >= seconds:
            raise _BudgetExpired(stage)

    def prior():
        return control.nu / (2 * ntheta) * sum((p - p0).square().sum() for p, p0 in zip(parameters, theta0))

    def compile_state():
        items, operators, targets, weights = [], [], [], []
        for index, case in enumerate(cases):
            check("before_adapter_forward")
            report["adapter_forwards"] += 1
            with torch.no_grad():
                phi = model.encode(case)
            check("after_adapter_forward")
            modes = (("on", control.reference_on_weight, cache[index]),
                     ("off", 1 - control.reference_on_weight, None)) if reference_enabled else (("off", 1., None),)
            for mode, mixture_weight, values in modes:
                check("before_moment_compilation")
                report["moment_compilations"] += 1
                operator = compile_moments(case, phi, values, gene_count=G,
                                           reference_enabled=reference_enabled)
                check("after_moment_compilation")
                items.append((index, mode, mixture_weight, values, operator))
                operators.append(operator)
                targets.append(case.targets.to(dtype) - model.epsilon_m * case.row_mass.to(dtype)[:, None])
                weights.append(base_weights[index] * mixture_weight)
        operator = concatenate_moments(operators)
        check("after_moment_concatenation")
        return dict(items=items, operator=operator, targets=torch.cat(targets), weights=torch.cat(weights))

    def evaluate(state, Q, head_report=None):
        check("before_candidate_verification")
        with torch.no_grad():
            if not bool(torch.isfinite(Q).all()):
                raise FloatingPointError("nonfinite Q")
            report["q_validation_spectral_calls"] += 1
            eigenvalues = torch.linalg.eigvalsh(.5 * Q + .5 * Q.transpose(-1, -2))
            tolerance = (1e-5 if dtype == torch.float32 else 1e-10) * eigenvalues.abs().amax(-1).clamp_min(1.)
            if (not bool(torch.isfinite(eigenvalues).all())
                    or bool((eigenvalues[:, 0] < -tolerance).any())
                    or bool(((Q-Q.transpose(-1, -2)).abs().amax((-1, -2)) > tolerance).any())):
                raise FloatingPointError("candidate head is not finite symmetric PSD")
            check("after_candidate_spectral_validation")
            prediction = state["operator"].predict(Q).T
            mask = state["weights"] > 0
            residual = prediction - torch.where(mask, state["targets"], 0)
            data = .5 * (state["weights"] * residual.square()).sum() / G
            regularization = (.5 * control.rho * (Q - Q0).square().sum() + (T * Q).sum()) / G
            value = float(data + regularization + prior())
            risks = {"on": 0., "off": 0.}
            cursor = 0
            for index, mode, _, _, _ in state["items"]:
                n = cases[index].n_supports
                risks[mode] += float((base_weights[index] * residual[cursor:cursor+n].square()).sum() / G)
                cursor += n
            gap = None if head_report is None else head_report.get("normalized_head_gap_upper")
            if gap is not None and (not math.isfinite(gap) or gap < 0):
                raise FloatingPointError("nonfinite/negative head gap")
            diagnostic = dict(objective=value, on_native_raw_mse=risks["on"] if reference_enabled else None,
                off_native_raw_mse=risks["off"], mixture_native_raw_mse=float(2 * data),
                mean_head_gap=gap, head_gap=gap,
                head_certificate=None if head_report is None else head_report.get("certificate"),
                head_status=None if head_report is None else head_report["status"],
                head_gap_status="unknown" if gap is None else "saved_finite_conditional_bound",
                min_eigenvalue=float(eigenvalues.min()),
                raw_mse_denominator="original patient observed entries before mode duplication",
                reference_on_weight=control.reference_on_weight if reference_enabled else 0.)
            if not all(math.isfinite(value) for value in (diagnostic["objective"], diagnostic["off_native_raw_mse"], diagnostic["mixture_native_raw_mse"])):
                raise FloatingPointError("nonfinite candidate diagnostics")
        check("after_candidate_verification")
        state["prediction"], state["diagnostics"] = prediction, diagnostic
        return diagnostic

    def commit(state, Q, kind, step):
        nonlocal committed_state, committed_Q, committed_theta
        check("before_atomic_commit")
        # Q comes either from the PSD solver, or a verified finite B B^T.
        with torch.no_grad():
            model.Q.copy_(Q)
        committed_Q = Q.detach().clone()
        committed_theta = tuple(parameter.detach().clone() for parameter in parameters)
        committed_state = state
        provenance = dict(state_id=(0 if report["latest_state"] is None else report["latest_state"]["state_id"] + 1),
                          kind=kind, step=step, solver=solver)
        state["diagnostics"]["state_provenance"] = provenance
        report["last_diagnostics"] = deepcopy(state["diagnostics"])
        report["latest_state"] = provenance
        report["latest_finite_state"] = report["latest_complete_state"] = True

    def head(state, initial, reason):
        check("before_head_solve")
        remaining = seconds - (_clock() - started)
        if remaining <= 0:
            raise _BudgetExpired("before_head_solve")
        report["head_solve_calls"] += 1
        entry = dict(reason=reason, status="entered", report=None)
        report["head_reports"].append(entry)
        try:
            result = solve_psd(state["operator"], state["targets"], state["weights"], Q0,
                ridge=control.rho, penalty=T, initial=initial, max_steps=head_steps,
                absolute_gap=1e-8, relative_gap=1e-5, normalizer=G,
                seconds=min(float(head_seconds), remaining), clock=_clock)
        except Exception:
            # Core has no partial receipt on an exception; unknown is explicit.
            entry["status"] = "raised_without_partial_cost_receipt"
            report["unknown_head_costs"] = True
            raise
        receipt = result.report
        entry.update(status="returned", report=receipt)
        for destination, source in (("head_attempted_iterations", "attempted_iterations"),
                ("head_spectral_proposals", "executed_spectral_proposals"),
                ("head_committed_iterations", "committed_iterations"), ("head_restarts", "restarts")):
            report[destination] += receipt[source]
        report["head_spectral_setup_calls"] += 4
        check("after_head_solve")
        return result

    def gradient(state, Q):
        check("before_adapter_gradient")
        for parameter in parameters:
            parameter.grad = None
        with torch.no_grad():
            mask = state["weights"] > 0
            residual = state["prediction"] - torch.where(mask, state["targets"], 0)
            coefficients = state["weights"] * residual / G
            Qgradient = state["operator"].adjoint(coefficients.T)
            Qgradient += (control.rho * (Q - Q0) + T) / G
        cursor = 0
        # One encode per case; both mode cotangents share its small graph.
        for index, case in enumerate(cases):
            check("before_gradient_adapter_forward")
            report["adapter_forwards"] += 1
            phi = model.encode(case)
            check("after_gradient_adapter_forward")
            cotangent = torch.zeros_like(phi)
            for item_index, _, _, values, _ in state["items"]:
                if item_index != index:
                    continue
                n = case.n_supports
                check("before_native_cotangent")
                cotangent += native_cotangent(case, phi.detach(), values, Q,
                                               coefficients[cursor:cursor+n])
                cursor += n
                check("after_native_cotangent")
            phi.backward(cotangent)
        prior().backward()
        gradients = tuple(parameter.grad.detach().clone() for parameter in parameters)
        if not all(bool(torch.isfinite(g).all()) for g in gradients) or not bool(torch.isfinite(Qgradient).all()):
            raise FloatingPointError("nonfinite fitting gradient")
        check("after_adapter_gradient")
        return gradients, Qgradient

    def restore():
        with torch.no_grad():
            for parameter, saved in zip(parameters, committed_theta):
                parameter.copy_(saved)
            model.Q.copy_(committed_Q)

    try:
        check("after_fit_initialization")
        if reference_enabled:
            for case in cases:
                check("before_reference_cache")
                report["reference_cache_builds"] += 1
                values = reference_values(case, bank, genes, model.hidden, dtype=dtype, device=device)
                check("after_reference_cache")
                cache.append(values)
        state = compile_state()
        if solver == "profile":
            result = head(state, initial_Q, "initial")
            evaluate(state, result.Q, result.report)
            commit(state, result.Q, "initial_profile_head", 0)
            status = "outer_step_limit"
            for outer in range(outer_steps):
                state, Q = committed_state, committed_Q
                diagnostic = state["diagnostics"]
                if diagnostic["mean_head_gap"] is None:
                    status = "head_limited_stall"
                    break
                gradients, _ = gradient(state, Q)
                norm2 = sum(float(g.square().sum()) for g in gradients)
                if norm2 == 0:
                    status = "checked_partial_stationary"
                    break
                accepted = False
                for trial in range(_TRIALS):
                    restore()
                    check("before_outer_trial")
                    eta = .5 ** trial
                    report["outer_attempts"] += 1
                    entry = dict(outer=outer, trial=trial, eta=eta, gradient_norm_squared=norm2,
                                 old_objective=diagnostic["objective"], old_mean_head_gap=diagnostic["mean_head_gap"],
                                 status="entered", accepted=False)
                    report["outer_history"].append(entry)
                    with torch.no_grad():
                        for parameter, saved, grad in zip(parameters, committed_theta, gradients):
                            parameter.copy_(saved - eta * grad)
                    candidate = compile_state()
                    proposed = head(candidate, Q, "outer_trial")
                    new = evaluate(candidate, proposed.Q, proposed.report)
                    threshold = diagnostic["objective"] - diagnostic["mean_head_gap"] - _ARMIJO * eta * norm2
                    entry.update(status="verified", candidate_objective=new["objective"], acceptance_threshold=threshold,
                                 candidate_mean_head_gap=new["mean_head_gap"])
                    check("after_outer_acceptance_test")
                    if new["objective"] <= threshold:
                        commit(candidate, proposed.Q, "profile_adapter", outer + 1)
                        report["outer_accepted"] += 1
                        entry["accepted"] = True
                        accepted = True
                        break
                    restore()
                    # One refinement in the entire fit; it consumes an existing
                    # trial slot and never starts a second six-trial search.
                    if trial == 0 and report["old_head_refinements"] == 0:
                        check("before_old_head_refinement")
                        report["old_head_refinements"] += 1
                        refined = head(state, Q, "old_head_refinement")
                        evaluate(state, refined.Q, refined.report)
                        commit(state, refined.Q, "old_head_refinement", outer)
                        Q, diagnostic = committed_Q, state["diagnostics"]
                        if diagnostic["mean_head_gap"] is None:
                            break
                        gradients, _ = gradient(state, Q)
                        norm2 = sum(float(g.square().sum()) for g in gradients)
                        if norm2 == 0:
                            break
                if not accepted:
                    status = "head_limited_stall" if diagnostic["mean_head_gap"] is None or diagnostic["mean_head_gap"] > 1e-8 else "line_search_stall"
                    break
            report["status"] = status
        else:
            report["factor_cholesky_calls"] += 1
            B = torch.nn.Parameter(torch.linalg.cholesky(initial_Q))
            optimizer = torch.optim.AdamW((*parameters, B), lr=lr, weight_decay=0.)
            report["optimizer_constructions"] += 1
            evaluate(state, B.detach() @ B.detach().transpose(-1, -2))
            commit(state, B.detach() @ B.detach().transpose(-1, -2), "initial_factor", 0)
            report["status"] = "max_steps"
            for step in range(max_steps):
                check("before_adam_transaction")
                report["optimizer_transaction_starts"] += 1
                snapshot_B = B.detach().clone()
                snapshot_optimizer = deepcopy(optimizer.state_dict())
                snapshot_gradients = [None if p.grad is None else p.grad.detach().clone() for p in (*parameters, B)]
                try:
                    optimizer.zero_grad(set_to_none=True)
                    _, gQ = gradient(committed_state, committed_Q)
                    B.grad = ((gQ + gQ.transpose(-1, -2)) @ B.detach()).detach()
                    check("before_adam_step")
                    report["optimizer_attempts"] += 1
                    optimizer.step()
                    report["optimizer_executed"] += 1
                    check("after_adam_step")
                    if not _tree_finite(optimizer.state_dict()):
                        raise FloatingPointError("nonfinite Adam optimizer state")
                    candidate = compile_state()
                    Q = B.detach() @ B.detach().transpose(-1, -2)
                    evaluate(candidate, Q)
                    check("after_adam_candidate_verification")
                    if not _tree_finite(optimizer.state_dict()):
                        raise FloatingPointError("nonfinite Adam optimizer state before commit")
                    commit(candidate, Q, "factor_adam", step + 1)
                    report["optimizer_committed"] += 1
                    report["adam_history"].append(dict(step=step, committed=True,
                        objective=candidate["diagnostics"]["objective"]))
                except Exception:
                    with torch.no_grad():
                        B.copy_(snapshot_B)
                    optimizer.load_state_dict(snapshot_optimizer)
                    restore()
                    for parameter, saved_grad in zip((*parameters, B), snapshot_gradients):
                        parameter.grad = saved_grad
                    report["adam_history"].append(dict(step=step, committed=False))
                    report["optimizer_rollback_verified"] = dict(
                        factor=torch.equal(B, snapshot_B),
                        theta=all(torch.equal(p, saved) for p, saved in zip(parameters, committed_theta)),
                        model_Q=torch.equal(model.Q, committed_Q),
                        optimizer=_tree_equal(optimizer.state_dict(), snapshot_optimizer),
                        gradients=all((p.grad is None if saved is None else p.grad is not None and torch.equal(p.grad, saved))
                                      for p, saved in zip((*parameters, B), snapshot_gradients)))
                    raise
    except _BudgetExpired as error:
        restore()
        report.update(status="time_cap", failure=None, expired_stage=str(error))
    except (ValueError, RuntimeError, FloatingPointError) as error:
        restore()
        report.update(status="failed", failure=f"{type(error).__name__}: {error}")
    finally:
        restore()
        report["elapsed_seconds"] = float(_clock() - started)
        report["diagnostic_status"] = "saved_before_deadline" if report["latest_finite_state"] else "unknown_no_complete_state"
        report["unknown_diagnostics"] = (["mean_head_gap: factorized BP has no convex-head solve certificate"]
            if solver == "factor_bp" else (["mean_head_gap"] if report["last_diagnostics"] is None or report["last_diagnostics"]["mean_head_gap"] is None else []))
        model.fit_metadata = dict(status=report["status"], failure=report["failure"],
            control=asdict(control), solver=solver, latest_finite_state=report["latest_finite_state"],
            last_diagnostics=deepcopy(report["last_diagnostics"]),
            elapsed_seconds=report["elapsed_seconds"], seconds_limit=float(seconds))
        model.eval()
    return FitResult(model, bank, report)
