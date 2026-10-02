"""D137 targeted engineering checks; no real data or efficacy experiment.

Seven public fit callbacks and two small independent QCQP oracle optimizations
are planned. Every attempted callback is journaled before invocation. No replay.
Run as a script with python -B; stdout retains all diagnostic evidence.
"""
from dataclasses import replace
import inspect
import json
import sys
import traceback
import time
import ctypes
import numpy as np
from scipy.optimize import minimize

from src import m1_guarded_mean_learner as learner
from src.m1_soft_reference_learner import ImagePatient, FitTruth

FIT_JOURNAL = []
ORACLE_JOURNAL = []
HELPER_JOURNAL = []
CHECKS = []


def check(label, condition):
    CHECKS.append({"label": label, "passed": bool(condition)})
    if not condition:
        raise AssertionError(label)


def fit(label, prep, arm, lam=.1):
    if len(FIT_JOURNAL) >= 12:
        raise AssertionError("author callback cap")
    event = {"index": len(FIT_JOURNAL)+1, "label": label, "state": "STARTED"}
    FIT_JOURNAL.append(event)
    try:
        model = learner.fit_correction(prep, arm, lam)
        event.update(state="RETURNED", status=model.status, diagnostics=model.diagnostics)
        return model
    except Exception as exc:
        event.update(state="RAISED", exception=type(exc).__name__, message=str(exc),
                     diagnostics=getattr(exc, "diagnostics", None))
        raise


def image(patient):
    depth = np.array([0., .5, 1.])
    embedding = np.zeros((3, 768))
    embedding[:, 0] = depth
    embedding[:, 1] = np.array([0., 1., 0.])
    mask = np.ones(3, dtype=bool)
    return ImagePatient(patient, embedding, depth, mask, mask, ~mask, mask,
                        np.array([-1., 0., 1.]))


def base_preparation():
    images = {p: image(p) for p in ("P1", "P2", "P3", "P4")}
    truths = {p: FitTruth(p, np.array([.45, .5, .55]), np.ones(3, dtype=bool),
                          z.operator, True) for p, z in images.items()}
    fields = {p: np.full(3, .5) for p in images}
    answer = learner.prepare_fitting(images, truths, fields)
    HELPER_JOURNAL.append({"kind": "in_memory_prepare_fitting", "patients": 4, "native_rows": 12,
                           "preparation_eigendecompositions": 1, "fits": 0})
    return answer


def manual(prep, T, r, h=(1., 1.), native=(1., 1.)):
    H = np.zeros((learner.DIMENSION, learner.DIMENSION))
    H[1, 1], H[2, 2] = native
    hv = np.zeros(learner.DIMENSION)
    hv[1:3] = h
    report = np.zeros((3, learner.DIMENSION))
    report[:, 1:3] = T
    answer = replace(prep, H=H, h=hv, N0=.3, T=report, r=np.array(r),
                     report_patients=prep.patients[:3])
    HELPER_JOURNAL.append({"kind": "manual2coordinate_statistics", "eigendecompositions": 1,
                           "full_dimension": learner.DIMENSION, "fits": 0})
    return answer


def oracle(label, prep, arm, lam=.1):
    if len(ORACLE_JOURNAL) >= 2:
        raise AssertionError("author generic oracle cap")
    event = {"index": len(ORACLE_JOURNAL)+1, "label": label, "state": "STARTED"}
    ORACLE_JOURNAL.append(event)
    T, H, h, r = prep.T[:, 1:3], prep.H[1:3, 1:3], prep.h[1:3], prep.r
    native = {"type": "ineq", "fun": lambda x: float(2*h @ x[:2]-x[:2] @ H @ x[:2]),
              "jac": lambda x: np.r_[2*h-2*H @ x[:2], 0.] if arm == learner.HARD_MAX else 2*h-2*H @ x}
    if arm == learner.GUARD:
        lower, upper = np.minimum(0., 2*r), np.maximum(0., 2*r)
        def objective(x):
            z = T @ x
            return float(np.mean(z*z-2*r*z)+lam*x @ x), 2*T.T @ ((z-r)/3)+2*lam*x
        constraints = (native,
                       {"type": "ineq", "fun": lambda x: T @ x-lower, "jac": lambda x: T},
                       {"type": "ineq", "fun": lambda x: upper-T @ x, "jac": lambda x: -T})
        start = np.zeros(2)
    else:
        def objective(x):
            return float(x[-1]+lam*x[:2] @ x[:2]), np.r_[2*lam*x[:2], 1.]
        def epigraph(x):
            z = T @ x[:2]
            return x[-1]-(z*z-2*r*z)
        def epi_jac(x):
            z = T @ x[:2]
            return np.column_stack((-2*(z-r)[:, None]*T, np.ones(3)))
        constraints = (native, {"type": "ineq", "fun": epigraph, "jac": epi_jac})
        start = np.zeros(3)
    result = minimize(objective, start, jac=True, method="SLSQP", constraints=constraints,
                      options={"maxiter": 150, "ftol": 1e-13, "disp": False})
    event.update(state="RETURNED", success=bool(result.success), message=str(result.message),
                 iterations=int(result.nit), objective_evaluations=int(result.nfev),
                 gradient_evaluations=int(result.njev), x=result.x.tolist(), objective=float(result.fun))
    check(label+" oracle converged", bool(result.success))
    return result


def gradients(prep, arm):
    m = len(prep.r)
    nz, eq, _, _ = learner._layout(prep)
    x = (np.r_[np.full(m, 1/m), .1] if arm == learner.HARD_MAX
         else np.full(2*len(nz)+len(eq)+1, .1))
    counters = {}
    value, gradient, _ = learner._dual(prep, arm, .1, x, counters)
    errors = []
    for i in range(len(x)):
        plus, minus = x.copy(), x.copy()
        plus[i] += 1e-6
        minus[i] -= 1e-6
        vp = learner._dual(prep, arm, .1, plus, counters)[0]
        vm = learner._dual(prep, arm, .1, minus, counters)[0]
        errors.append(abs((vp-vm)/2e-6-gradient[i]))
    HELPER_JOURNAL.append({"kind": "gradient_only", "arm": arm,
                           "dual_evaluations": 1+2*len(x), "counters": counters,
                           "max_error": float(max(errors)), "fits": 0})
    check(arm+" analytic dual gradient", max(errors) < 1e-7)


def run():
    prep = base_preparation()
    check("full773 immutable feature/statistic types", prep.T.shape[1] == 773 and not prep.H.flags.writeable)
    inactive = manual(prep, [[1., 0.], [0., 1.], [1., 1.]], [.5, .2, .7])
    guarded = fit("inactive guards", inactive, learner.GUARD)
    mean = fit("same immutable mean control", inactive, learner.MEAN)
    check("inactive guard exactmean numerical identity", np.linalg.norm(guarded.coef-mean.coef) < 1e-7)
    check("guard all band feasibility", guarded.diagnostics["certificate"]["band_checked"])

    active = manual(prep, [[1., 0.], [1., 1.], [0., 1.]], [1., -.05, -.05],
                    h=(.05, -.05))
    guarded_active = fit("active directional native/bands", active, learner.GUARD)
    guard_oracle = oracle("independent constrained mean", active, learner.GUARD)
    check("guard vs independent2D oracle", np.linalg.norm(guarded_active.coef[1:3]-guard_oracle.x) < 1e-5)
    c = guarded_active.diagnostics["certificate"]
    check("active native and band reported", abs(c["native_q"]) < 1e-7
          and min(np.min(np.abs(active.T @ guarded_active.coef-np.minimum(0, 2*active.r))),
                  np.min(np.abs(active.T @ guarded_active.coef-np.maximum(0, 2*active.r)))) < 1e-7)
    check("active direction protects wrong-sign report", abs((active.T @ guarded_active.coef)[1]) < 1e-7)
    hard = fit("hardmax analytic simplex dual", active, learner.HARD_MAX)
    hard_oracle = oracle("independent convex epigraph", active, learner.HARD_MAX)
    check("hardmax vs independent oracle objective", abs(hard.diagnostics["certificate"]["primal"]-hard_oracle.fun) < 1e-7)
    check("hardmax true max not entropy", abs(hard.diagnostics["certificate"]["primal"]
          -(np.max(hard.diagnostics["certificate"]["report_losses"])+.1*hard.coef @ hard.coef)) < 1e-12)

    equality = manual(prep, [[1., 0.], [0., 1.], [1., 1.]], [.6, 0., .6])
    gradients(equality, learner.GUARD)
    gradients(active, learner.HARD_MAX)
    eq_model = fit("exact zero residual free equality", equality, learner.GUARD)
    check("equality enforced", abs((equality.T @ eq_model.coef)[1]) < 1e-9)
    check("free equality certificate", eq_model.diagnostics["certificate"]["equality_indices"] == [1])
    near = replace(equality, r=np.array([.6, np.nextafter(0., 1.), .6]))
    HELPER_JOURNAL.append({"kind": "nearzero_layout", "eigendecompositions": 1, "fits": 0})
    check("no nearzero equality rounding", learner._layout(near)[1].size == 0)

    zero = manual(prep, [[1., 0.], [0., 1.], [1., 1.]], [.5, .2, .7], h=(0., 0.))
    null_model = fit("legitimate exact h0 null certificate", zero, learner.GUARD)
    check("certified unique zero", null_model.status == "ZERO_CORRECTION" and np.all(null_model.coef == 0))
    bad_null = manual(prep, [[1., 0.], [0., 1.], [1., 1.]], [.5, .2, .7],
                      h=(0., 0.), native=(1., 0.))
    try:
        fit("deliberate unsupported nonSlater rejection", bad_null, learner.GUARD)
    except learner.NumericalFailure as exc:
        check("failure diagnostics retained", exc.diagnostics["status"] == "UNCERTAIN_COMPUTATION_NOT_EFFICACY"
              and exc.code == "NON_SLATER_NULLSPACE_CERTIFICATE_REJECTED"
              and exc.diagnostics["counters"]["fit_calls"] == 1)
    else:
        raise AssertionError("invalid null certificate accepted")

    hard_zero = manual(prep, [[1., 0.], [0., 1.], [1., 0.]], [.5, 0., .5], h=(.5, 0.))
    direct_counts = {}
    cz = learner._fresh_certificate(hard_zero, np.zeros(773), learner.HARD_MAX, .1,
                                    np.array([0., 1., 0., 0.]), direct_counts)
    HELPER_JOURNAL.append({"kind": "direct_hardmax_zero_certificate", "counters": direct_counts,
                           "accepted": cz["accepted"], "gap": cz["gap"], "fits": 0})
    check("hardmax zero valid weakdual", cz["accepted"])
    invalid_w = np.zeros(773)
    invalid_w[1:3] = [2., 2.]
    direct_counts = {}
    cb = learner._fresh_certificate(inactive, invalid_w, learner.GUARD, .1,
                                    np.zeros(7), direct_counts)
    HELPER_JOURNAL.append({"kind": "direct_bad_primal_certificate", "counters": direct_counts,
                           "accepted": cb["accepted"], "native_q": cb["native_q"], "fits": 0})
    check("infeasible or largegap rejected", not cb["accepted"])

    recipient = image("OUT")
    packet = {"field": np.array([.9, .2, .1])}
    out = learner.predict_correction(eq_model, recipient, packet)
    check("one complete lawful field", out["field"].shape == (3,)
          and np.array_equal(out["field"], np.clip(out["baseline"]+out["correction"], 0, 1))
          and np.array_equal(out["raw"], out["baseline"]+out["correction"]))
    check("snapshot deployment state only", not any(k in learner.model_snapshot(eq_model) for k in ("H", "h", "T", "r", "truth", "diagnostics")))
    check("no query or truth API", tuple(inspect.signature(learner.predict_correction).parameters)
          == ("model", "image", "baseline_packet", "alpha"))
    for label, call in (
        ("query rejected", lambda: learner.predict_correction(eq_model, recipient, packet, query=np.ones(3))),
        ("truth rejected", lambda: learner.predict_correction(eq_model, FitTruth("OUT", np.ones(3)*.5,
                np.ones(3, dtype=bool), recipient.operator, True), packet)),
        ("training recipient rejected", lambda: learner.predict_correction(eq_model, image("P1"), packet)),
        ("guard alpha fixed", lambda: learner.predict_correction(eq_model, recipient, packet, alpha=.5))):
        try:
            call()
        except (TypeError, ValueError):
            check(label, True)
        else:
            raise AssertionError(label)
    HELPER_JOURNAL.append({"kind": "deployment_interface", "accepted_predictions": 1,
                           "deliberate_rejected_predictions": 4, "snapshots": 6, "fits": 0})


def run_mean_repair_only():
    prep = base_preparation()
    inactive = manual(prep, [[1., 0.], [0., 1.], [1., 1.]], [.5, .2, .7])
    mean = fit("repair1 strengthened immutable mean acceptance", inactive, learner.MEAN)
    T = inactive.T[:, 1:3]
    Q = T.T @ T/3+.1*np.eye(2)
    v = T.T @ inactive.r/3
    closed_form = np.linalg.solve(Q, v)
    HELPER_JOURNAL.append({"kind": "independent2D_mean_linear_identity", "linear_solves": 1,
                           "optimizer_calls": 0, "fits": 0})
    check("unchanged mean coefficients", np.linalg.norm(mean.coef[1:3]-closed_form) < 1e-12
          and np.linalg.norm(np.delete(mean.coef, [1, 2])) == 0)
    check("old certificate preserved", mean.diagnostics["immutable_mean_certificate"]["accepted"]
          and mean.diagnostics["immutable_mean_counters"]["fresh_certificates"] == 1)
    cert = mean.diagnostics["certificate"]
    check("new valid positiveell weakbound", cert["accepted"] and cert["spectral_lower_floor"] > 0
          and cert["certificate_type"] == "FRESH_ORIGINAL_WEAK_DUAL" and not cert["band_checked"])
    check("mean primal not max", abs(cert["primal"]-(np.mean(cert["report_losses"])+.1*mean.coef @ mean.coef)) < 1e-12)
    c = mean.diagnostics["counters"]
    check("old plus new certificate arithmetic charged", c["fit_calls"] == 1
          and c["fresh_certificates"] == 2 and c["certificate_cholesky_calls"] == 2
          and c["certificate_linear_solves"] == 2 and c["native_spectral_dense_matmuls"] == 4
          and c["certificate_full_matrix_matvecs"] == 8 and c["native_restoration_checks"] == 1)


def run_hardmax_repair_only():
    """Two predefined SMALL full773 inputs; no RESOURCE/source-data replay."""
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    prep = base_preparation()
    near_vertex = manual(prep, [[100., 0.], [0., 1000.], [100., -1000.]],
                         [1., .25, -1.], h=(.1, .1))
    probe = np.zeros(774)
    probe[1:3], probe[-1] = [.001, .0002], .1
    direct = {}
    value, gradient, constraints, jacobian = learner._epigraph_kernel(near_vertex, probe, .01, direct)
    errors = []
    for j in (1, 2, 773):
        plus, minus = probe.copy(), probe.copy()
        plus[j] += 1e-7
        minus[j] -= 1e-7
        vp, _, cp, _ = learner._epigraph_kernel(near_vertex, plus, .01, direct)
        vm, _, cm, _ = learner._epigraph_kernel(near_vertex, minus, .01, direct)
        errors.append(abs((vp-vm)/2e-7-gradient[j]))
        errors.append(float(np.max(np.abs((cp-cm)/2e-7-jacobian[:, j]))))
    HELPER_JOURNAL.append({"kind": "direct_primal_kernel_gradient_only", "kernel_calls": 7,
                           "counters": direct, "max_error": float(max(errors)), "fits": 0})
    check("primal original-coordinate analytic Jacobian", max(errors) < 1e-6)

    # E2 >= -.25**2 globally. This explicitly feasible point has E1=E2,
    # E3 below both and an inactive native constraint; it gives a closed upper
    # bound without another optimizer or refitting any saved input.
    witness = np.zeros(773)
    witness[1], witness[2] = (1-np.sqrt(1-.25**2))/100., .25/1000.
    wz = near_vertex.T @ witness
    witness_losses = wz*wz-2*near_vertex.r*wz
    witness_q = float(witness @ near_vertex.H @ witness-2*near_vertex.h @ witness)
    upper = float(np.max(witness_losses)+.01*witness @ witness)
    HELPER_JOURNAL.append({"kind": "closed_form_hardmax_bracket", "global_lower": -.25**2,
                           "feasible_upper": upper, "witness_native_q": witness_q,
                           "report_matvecs": 1, "native_matvecs": 1, "fits": 0, "optimizer_calls": 0})
    check("closed witness native/report feasible", witness_q < 0
          and abs(witness_losses[0]-witness_losses[1]) < 1e-12
          and witness_losses[2] < witness_losses[1])
    first = fit("repair2 nearvertex signed full773 hardmax", near_vertex, learner.HARD_MAX, .01)
    cert = first.diagnostics["certificate"]
    c = first.diagnostics["counters"]
    check("nearvertex original weakbound accepted", cert["accepted"]
          and cert["primal"] >= -.25**2-1e-12
          and cert["primal"] <= upper+cert["gap_tolerance"]
          and max(cert["patient_weights"]) > .999)
    check("fixed mandatory two stages and shared caps", c["dual_optimizer_invocations"] == 1
          and c["primal_optimizer_invocations"] == 1
          and c["optimizer_iterations"] == c["dual_optimizer_iterations"]+c["primal_optimizer_iterations"] <= 300
          and c["joint_evaluations"] == c["dual_joint_evaluations"]+c["primal_joint_evaluations"] <= 800)
    requests = sum(c["primal_"+key+"_requests"] for key in
                   ("objective", "objective_jacobian", "constraint", "constraint_jacobian", "final"))
    check("cache and original arithmetic charged", requests == c["primal_joint_evaluations"]+c["primal_kernel_cache_hits"]
          and c["primal_full_H_matvecs"] == c["primal_joint_evaluations"]
          and c["primal_report_matvecs"] == c["primal_joint_evaluations"]
          and c["native_restoration_checks"] == 1 and c["fresh_certificates"] == 1)
    check("actual hardmax primal ignores epigraph level", abs(cert["primal"]
          -(np.max(cert["report_losses"])+.01*first.coef @ first.coef)) < 1e-12)

    zero_risk = manual(prep, [[100., 0.], [0., 1000.], [100., 0.]],
                       [1., 0., -1.], h=(.1, .1))
    second = fit("repair2 exactzero riskrow lawful globalzero", zero_risk, learner.HARD_MAX, .01)
    cert = second.diagnostics["certificate"]
    c = second.diagnostics["counters"]
    check("exactzero report proves globalzero without h0 bypass", cert["accepted"]
          and second.status == "CONVERGED" and not np.all(zero_risk.h == 0)
          and 0. <= cert["primal"] <= cert["gap_tolerance"]
          and c["dual_optimizer_invocations"] == 1 and c["primal_optimizer_invocations"] == 1)
    check("exactzero unique field bounded by ridge", np.linalg.norm(second.coef)
          <= np.sqrt(cert["gap_tolerance"]/.01)
          and c["fresh_certificates"] == 1 and c["native_restoration_checks"] == 1)

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    memory = MemoryCounters()
    memory.cb = ctypes.sizeof(memory)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
    get_memory.restype = ctypes.c_int
    memory_ok = bool(get_memory(get_process(), ctypes.byref(memory), memory.cb))
    HELPER_JOURNAL.append({"kind": "genuine_small_correctness_process_cost",
                           "wall_seconds": time.perf_counter()-start_wall,
                           "cpu_seconds": time.process_time()-start_cpu,
                           "OS_peak_working_set_bytes": int(memory.PeakWorkingSetSize) if memory_ok else None,
                           "peak_scope": "entire correctness process including imports/preparations",
                           "internal_SLSQP_QP_cost_instrumented": False,
                           "RESOURCE_replay": False, "efficacy": False, "fits": 0})


if __name__ == "__main__":
    failure = None
    try:
        if sys.argv[1:] == ["--mean-repair-only"]:
            run_mean_repair_only()
        elif sys.argv[1:] == ["--hardmax-repair-only"]:
            run_hardmax_repair_only()
        elif not sys.argv[1:]:
            run()
        else:
            raise ValueError("unknown targeted test mode")
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        traceback.print_exc()
    print("D137_AUTHOR_JOURNAL="+json.dumps({
        "status": "PASS" if failure is None else "FAILED",
        "failure": failure, "fit_callbacks": FIT_JOURNAL,
        "generic_oracle_optimizations": ORACLE_JOURNAL,
        "helpers_and_gradients": HELPER_JOURNAL, "checks": CHECKS}, allow_nan=False))
    sys.exit(0 if failure is None else 1)
