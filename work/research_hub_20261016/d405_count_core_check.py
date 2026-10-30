"""Frozen invented, non-fitting checks for the D405 restricted count core.

Run once: python -B work/research_hub_20261016/d405_count_core_check.py
No old module/data/fit imports, no seeds/grid/benefit estimation, one preset GEM
step only. Independent scalar evaluators use math.lgamma and literal K,L loops.
The JSON preserves every invocation including failures; repairs must be explicit.
"""
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
import traceback

import torch
import d405_count_core as core

HERE = Path(__file__).resolve().parent
DOC_READ_SHA256 = {
    "d405_molecular_operation.md": "52383316f79895c2b34a380ced0d4c0ea8bf9461e0d6ff5dccfbb7d2a0bf8bfe",
    "d405_molecular_operation.json": "12ed7a0b14863f3f032baeee452bb9cffef1930a3c36223e6cd719aa48291fdc",
}
# These fixtures/settings are fixed before the first invocation. No fitting,
# sampling, seed search, grid or outcome-dependent choice is performed.
FIXTURE = {
    "H": [[-.7, .2], [.3, 1.1], [1., -.4], [-.2, -.9], [.8, .5]],
    "Y": [[0., 3., 1.], [2., 1., 4.], [5., 2., 3.], [1., 4., 2.], [3., 2., 6.]],
    "mask": [[True, True, False], [True, False, True], [False, True, True],
             [True, True, True], [True, False, True]],
    "sources": ["invented_source_A", "invented_source_A", "invented_source_A",
                "invented_source_B", "invented_source_B"],
    "W": [[.25, -.15], [-.2, .3]], "b": [.1, -.1],
    "rho": [[.35, .65], [.6, .4]],
    "mean": [[[1.2, 2.1, 3.4], [4.2, 1.3, 2.2]], [[2.6, 4.1, 1.8], [5.3, 3.2, 6.4]]],
    "shape": [[[2.1, 3.2, 4.3], [1.4, 2.5, 3.6]], [[4.2, 2.3, 1.8], [3.1, 5.2, 2.9]]],
}
SETTINGS = {"beta": .2, "penalty_strength": .003, "initial_step": .05,
            "max_backtracks": 8, "gradient_cap": 5., "central_difference_h": 1e-5,
            "gradient_absolute_tolerance": 2e-8, "compute_cap_seconds": 30.,
            "threads": 1, "dtype": "float64", "device": "cpu", "gem_steps": 1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


def fixture():
    H, Y = tensor(FIXTURE["H"]), tensor(FIXTURE["Y"])
    mask = torch.tensor(FIXTURE["mask"], dtype=torch.bool)
    Y[~mask] = float("nan")  # Safely ignored sentinels; never multiply by zero.
    p = {"W": tensor(FIXTURE["W"]), "b": tensor(FIXTURE["b"]),
         "rho_logits": tensor(FIXTURE["rho"]).log(),
         "log_mean": tensor(FIXTURE["mean"]).log(),
         "log_shape": tensor(FIXTURE["shape"]).log()}
    return H, Y, mask, FIXTURE["sources"], p


def softmax(v):
    e = [math.exp(x - max(v)) for x in v]
    return [x / math.fsum(e) for x in e]


def scalar_nb(y, mean, shape):
    return (math.lgamma(y + shape) - math.lgamma(shape) - math.lgamma(y + 1)
            - shape * math.log1p(mean / shape)
            + y * (math.log(mean / shape) - math.log1p(mean / shape)))


def list_params(p):
    return {k: x.detach().tolist() for k, x in p.items()}


def scalar_parts(H, Y, mask, sources, p, frozen=None):
    """Independent scalar full observed J or frozen Q; no core helpers called."""
    K, L, G = len(p["b"]), len(p["rho_logits"][0]), len(p["log_mean"][0][0])
    rho = [softmax(v) for v in p["rho_logits"]]
    row_losses, means, joints, responsibilities = [], [], [], []
    for i, h in enumerate(H):
        pi = softmax([math.fsum(h[d] * p["W"][d][k] for d in range(len(h))) + p["b"][k] for k in range(K)])
        mean_i = [math.fsum(pi[k] * rho[k][l] * math.exp(p["log_mean"][k][l][g])
                             for k in range(K) for l in range(L)) for g in range(G)]
        logj = []
        for k in range(K):
            row = []
            for l in range(L):
                log_nb = math.fsum(scalar_nb(Y[i][g], math.exp(p["log_mean"][k][l][g]),
                                             math.exp(p["log_shape"][k][l][g])) for g in range(G) if mask[i][g])
                row.append(math.log(pi[k]) + math.log(rho[k][l]) + log_nb)
            logj.append(row)
        mass = math.fsum(math.exp(v) for row in logj for v in row)
        r = [[math.exp(v) / mass for v in row] for row in logj]
        row_losses.append(-math.log(mass) if frozen is None else
                          -math.fsum(frozen[i][k][l] * logj[k][l] for k in range(K) for l in range(L)))
        means.append(mean_i)
        joints.append(logj)
        responsibilities.append(r)
    source_nll, source_risk = [], []
    for source in sorted(set(sources)):
        ids = [i for i, s in enumerate(sources) if s == source]
        source_nll.append(math.fsum(row_losses[i] for i in ids) / len(ids))
        squared = [(means[i][g] - Y[i][g]) ** 2 for i in ids for g in range(G) if mask[i][g]]
        source_risk.append(math.fsum(squared) / len(squared))
    def flat(v):
        if isinstance(v, list):
            return [a for b in v for a in flat(b)]
        return [v]
    pen = SETTINGS["penalty_strength"] * math.fsum(x*x for v in p.values() for x in flat(v))
    nll, risk = math.fsum(source_nll)/len(source_nll), math.fsum(source_risk)/len(source_risk)
    return {"composite": nll + SETTINGS["beta"] * risk + pen, "nll_or_q": nll,
            "native_risk": risk, "penalty": pen, "joints": joints, "posterior": responsibilities,
            "means": means, "source_vector_losses": source_nll, "source_entry_risks": source_risk}


def close(a, b, tol=1e-11):
    error = float((torch.as_tensor(a, dtype=torch.float64) - torch.as_tensor(b, dtype=torch.float64)).abs().max())
    if error > tol or not math.isfinite(error):
        raise AssertionError(f"absolute error {error} > {tol}")
    return error


def run():
    torch.set_num_threads(1)
    start = time.perf_counter()
    doc_before = {name: sha(HERE / name) for name in DOC_READ_SHA256}
    source_before = {name: sha(HERE / name) for name in ("d405_count_core.py", "d405_count_core_check.py")}
    result = {"scope": "restricted shared-emission hierarchical product-NB mathematical core",
              "status": "RUNNING", "scientific_learning": False, "real_arrays_read": False,
              "real_gain_evidence": False, "goal20percent": "UNPROVEN",
              "full_encoder_implemented": False, "source_private_refinement_implemented": False,
              "document_read_sha256": DOC_READ_SHA256, "document_before_execution_sha256": doc_before,
              "changed_documents_since_read": [n for n in doc_before if doc_before[n] != DOC_READ_SHA256[n]],
              "source_before_execution_sha256": source_before, "frozen_fixture": FIXTURE,
              "settings": SETTINGS, "torch_version": torch.__version__, "checks": []}
    H, Y, mask, sources, p = fixture()
    h, y, m, pp = H.tolist(), Y.tolist(), mask.tolist(), list_params(p)

    def check(name, fn):
        try:
            if time.perf_counter() - start > SETTINGS["compute_cap_seconds"]:
                raise TimeoutError("fixed compute cap")
            details = fn()
            result["checks"].append({"name": name, "passed": True, "details": details})
        except Exception:
            result["checks"].append({"name": name, "passed": False, "failure": traceback.format_exc()})

    def enumerate_joint():
        independent = scalar_parts(h, y, m, sources, pp)
        joint = core.observed_logjoint(H, Y, mask, sources, p)
        logp, r = core.posterior(H, Y, mask, sources, p)
        return {"max_logjoint_error": close(joint, independent["joints"]),
                "max_posterior_error": close(r, independent["posterior"]),
                "logprob_error": close(logp, [-math.log(1) + math.log(math.fsum(math.exp(v) for row in ji for v in row)) for ji in independent["joints"]])}
    check("literal_component_enumeration_independent_NB_logpmf", enumerate_joint)

    def known_mean():
        q = {k: v.clone() for k, v in p.items()}
        q["W"].zero_(); q["b"].zero_()
        q["rho_logits"] = tensor([[.25, .75], [.6, .4]]).log()
        q["log_mean"] = tensor([[[1, 2, 3], [5, 6, 7]], [[2, 4, 6], [8, 10, 12]]]).log()
        expected = [[4.2, 5.7, 7.2]] * len(H)
        assert list(inspect.signature(core.predict_mean).parameters) == ["H", "fitted_parameters"]
        return {"known_mean_error": close(core.predict_mean(H, q), expected),
                "general_independent_mean_error": close(core.predict_mean(H, p), scalar_parts(h, y, m, sources, pp)["means"]),
                "new_query_error": close(core.predict_mean(tensor([[.6, -.3]]), q), [[4.2, 5.7, 7.2]])}
    check("analytic_H_only_mean_known_mixture", known_mean)

    def marginal():
        logp, r = core.posterior(H, Y, mask, sources, p)
        changed = Y.clone(); changed[~mask] = float("inf")
        lp2, r2 = core.posterior(H, changed, mask, sources, p)
        empty = mask.clone(); empty[0] = False
        eY = Y.clone(); eY[0] = float("nan")
        elp, er = core.posterior(H, eY, empty, sources, p)
        pi = softmax([sum(h[0][d] * pp["W"][d][k] for d in range(2)) + pp["b"][k] for k in range(2)])
        prior = [[pi[k] * softmax(pp["rho_logits"][k])[l] for l in range(2)] for k in range(2)]
        return {"posterior_normalization_error": close(r.sum((1, 2)), [1.] * len(H)),
                "unobserved_inf_logprob_error": close(logp, lp2), "unobserved_inf_posterior_error": close(r, r2),
                "all_missing_logprob_error": close(elp[0], 0.), "all_missing_prior_error": close(er[0], prior),
                "missing_gene_marginal": "independent scalar likelihood sums only observed coordinates; each omitted NB marginal integrates to one"}
    check("exact_posterior_normalization_and_missing_gene_marginal", marginal)

    def gradients():
        independent = scalar_parts(h, y, m, sources, pp)
        frozen = independent["posterior"]
        rr = tensor(frozen)
        active = {k: v.clone().requires_grad_(True) for k, v in p.items()}
        q = core.composite(H, Y, mask, sources, active, .2, .003, rr)
        auto = dict(zip(core.PARAMETERS, torch.autograd.grad(q, [active[k] for k in core.PARAMETERS])))
        close(q.detach(), scalar_parts(h, y, m, sources, pp, frozen)["composite"])
        selected = [("W", (0, 0)), ("b", (1,)), ("rho_logits", (0, 1)),
                    ("log_mean", (0, 1, 2)), ("log_shape", (1, 0, 0))]
        rows = []
        for key, index in selected:
            values = []
            for sign in [-1, 1]:
                params = copy.deepcopy(pp)
                v = params[key]
                for j in index[:-1]:
                    v = v[j]
                v[index[-1]] += sign * SETTINGS["central_difference_h"]
                values.append(scalar_parts(h, y, m, sources, params, frozen)["composite"])
            fd = (values[1]-values[0])/(2*SETTINGS["central_difference_h"])
            ad = float(auto[key][index])
            err = abs(fd-ad)
            assert err <= SETTINGS["gradient_absolute_tolerance"], (key, fd, ad)
            rows.append({"parameter": key, "raw_coordinate": list(index), "autograd": ad,
                         "independent_central_difference": fd, "absolute_error": err})
        return {"selected_frozen_composite_gradients": rows, "posterior_frozen": True}
    check("central_difference_full_frozen_composite_all_parameter_blocks", gradients)

    def step():
        old = scalar_parts(h, y, m, sources, pp)
        newp, receipt = core.gem_step(H, Y, mask, sources, p, core.StepSpec())
        new = scalar_parts(h, y, m, sources, list_params(newp))
        assert receipt["accepted"], "preset step did not produce an accepted update"
        assert new["composite"] <= old["composite"] + 1e-11
        frozen = old["posterior"]
        oldq = scalar_parts(h, y, m, sources, pp, frozen)["composite"]
        newq = scalar_parts(h, y, m, sources, list_params(newp), frozen)["composite"]
        assert newq <= oldq + 1e-11
        moved = {k: float((newp[k]-p[k]).abs().max()) for k in core.PARAMETERS}
        assert all(v > 0 for v in moved.values()), moved
        return {"independent_old_actual_J": old["composite"], "independent_new_actual_J": new["composite"],
                "independent_old_frozen_Q_composite": oldq, "independent_new_frozen_Q_composite": newq,
                "old_parts": {k: old[k] for k in ("nll_or_q", "native_risk", "penalty", "source_vector_losses", "source_entry_risks")},
                "new_parts": {k: new[k] for k in ("nll_or_q", "native_risk", "penalty")},
                "maximum_coordinate_moves": moved, "receipt": receipt,
                "interpretation": "one numerical GEM descent check, not fitted benefit or convergence"}
    check("one_preset_finite_GEM_step_independent_actual_observed_J", step)

    def contracts():
        cases = []
        def reject(name, fn):
            try:
                fn()
            except ValueError:
                cases.append(name)
            else:
                raise AssertionError("failed to reject: " + name)
        def run_data(hh=H, yy=Y, mm=mask, ss=sources, state=p):
            return core.observed_logjoint(hh, yy, mm, ss, state)
        reject("H_float32", lambda: run_data(hh=H.float()))
        reject("H_wrong_dimension", lambda: run_data(hh=H[:, :1]))
        badH = H.clone(); badH[0, 0] = float("nan")
        reject("H_nonfinite", lambda: run_data(hh=badH))
        for value, name in [(-1., "negative_count"), (.5, "fractional_count"), (float("nan"), "observed_nan")]:
            bad = Y.clone(); bad[0, 0] = value
            reject(name, lambda yy=bad: run_data(yy=yy))
        reject("non_boolean_mask", lambda: run_data(mm=mask.double()))
        reject("wrong_Y_shape", lambda: run_data(yy=Y[:, :2]))
        reject("missing_source_ID", lambda: run_data(ss=sources[:-1]))
        reject("empty_source_ID", lambda: run_data(ss=[""] + sources[1:]))
        empty = mask.clone(); empty[3:] = False
        reject("source_without_observed_entry", lambda: run_data(mm=empty))
        badp = {k: v.clone() for k, v in p.items()}; badp["log_mean"][0, 0, 0] = 100.
        reject("out_of_bounds_mean", lambda: run_data(state=badp))
        reject("negative_beta", lambda: core.composite(H, Y, mask, sources, p, -1., .003))
        reject("unbounded_step_budget", lambda: core.gem_step(H, Y, mask, sources, p, core.StepSpec(max_backtracks=100)))
        rr = core.posterior(H, Y, mask, sources, p)[1].detach().requires_grad_(True)
        reject("nonfrozen_teacher", lambda: core.composite(H, Y, mask, sources, p, .2, .003, rr))
        return {"rejected_cases": cases, "unobserved_nan_and_inf_allowed": True,
                "source_denominators": "NLL per observed vector (including empty vector); native MSE per observed entry; each averaged equally across explicit sources"}
    check("input_contracts_and_training_query_boundary", contracts)
    result["compute_seconds"] = time.perf_counter() - start
    result["compute_cap_passed"] = result["compute_seconds"] <= SETTINGS["compute_cap_seconds"]
    result["source_after_execution_sha256"] = {name: sha(HERE / name) for name in source_before}
    result["source_unchanged_during_execution"] = result["source_after_execution_sha256"] == source_before
    result["document_after_execution_sha256"] = {name: sha(HERE / name) for name in DOC_READ_SHA256}
    result["status"] = "PASS_RESTRICTED_MATHEMATICAL_CHECKS" if all(x["passed"] for x in result["checks"]) and result["compute_cap_passed"] and result["source_unchanged_during_execution"] else "FAILED_RETAINED"
    path = HERE / "d405_count_core_result.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"attempts": []}
    previous["attempts"].append(result)
    path.write_text(json.dumps(previous, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md = ["# D405 restricted count-core result", "", "Status: " + result["status"], "",
          "Named prerequisite checks only; no real arrays, scientific fit, encoder, source-private refinement or benefit estimation.",
          "Useful H-only native-ST prediction and >=20% real grouped gain remain UNPROVEN.", "",
          "Shared product-NB emissions, linear H gates and all-parameter finite composite GEM are the implemented restricted core.",
          "Current molecular documents additionally propose a source-private mean-conserving refinement, which this core does not implement.", "",
          f"Compute: {result['compute_seconds']:.6f} seconds, CPU float64, one Torch thread. Prior attempts retained in JSON: {len(previous['attempts'])-1}.", ""]
    for item in result["checks"]:
        md.append("- " + item["name"] + ": " + ("PASS" if item["passed"] else "FAILED; see retained JSON traceback"))
    md += ["", "Source read/execution/after hashes, frozen fixtures, settings, scalar independent evaluations and exact numerical errors are in d405_count_core_result.json.",
           "NLL uses equal source means of vector losses; native MSE uses equal source means of observed-entry errors. No count-total normalization.",
           "Source writes stopped before invocation. No production readiness, scientific efficacy, donor identity, global optimum or convergence is claimed."]
    (HERE / "d405_count_core_result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": [{"name": c["name"], "passed": c["passed"]} for c in result["checks"]],
                      "compute_seconds": result["compute_seconds"], "changed_documents_since_read": result["changed_documents_since_read"]}))
    return 0 if result["status"] == "PASS_RESTRICTED_MATHEMATICAL_CHECKS" else 1


if __name__ == "__main__":
    raise SystemExit(run())
