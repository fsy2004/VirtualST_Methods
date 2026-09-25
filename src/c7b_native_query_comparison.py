"""One frozen C7B artificial native-query comparison.

The runner reads the prospectively saved config and refuses a source/hash
mismatch. It generates no real measurements and fits appearance scales only.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, softmax

from c7_lift_mixture import NativeGaussianMixture, from_lift


ROOT = Path(__file__).resolve().parent.parent
ARM_NAMES = ("TIED", "FIXED-LIFT", "UNTIED-NATIVE", "ORDINARY-APPEARANCE",
             "NATIVE-ISOTROPIC", "MOMENT-GAUSSIAN", "IDENTITY")
ROLE_INDEX = {"fit": 0, "tune": 1, "calibration": 2, "evaluation": 3}
PROCESS_INDEX = {"SUPPORTIVE": 0, "NULL": 1, "HOSTILE-TYING": 2}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_array(value: np.ndarray) -> str:
    a = np.ascontiguousarray(value, dtype="<f8")
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def memory_bytes() -> dict:
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.argtypes = []
        get_process.restype = ctypes.c_void_p
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        get_memory.restype = ctypes.c_int
        handle = get_process()
        if not get_memory(handle, ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return {"working_set": int(c.WorkingSetSize),
                "peak_working_set": int(c.PeakWorkingSetSize)}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"working_set": None, "peak_working_set": int(peak) * 1024}


def geometry() -> dict:
    fine_edges = np.linspace(0.0, 3.0, 7)
    native_edges = np.linspace(0.0, 3.0, 4)
    h = np.zeros((3, 6))
    l = np.zeros((6, 3))
    n = np.zeros((6, 3))
    for v in range(3):
        h[v, 2*v:2*v+2] = 0.5
        l[2*v:2*v+2, v] = 1.0
        n[2*v:2*v+2, v] = (1.0, -1.0)
    g = np.array([1.0, 1.0]) / math.sqrt(2.0)
    warps = []
    inverse_edges = []
    for k in (-1, 0, 1):
        def transform(s: float) -> float:
            return s + k * 0.25 * math.sin(math.pi * s / 3.0)
        if k == 0:
            inverse = fine_edges.copy()
        else:
            inverse = np.array([brentq(lambda s, boundary=y:
                                      transform(s)-boundary, 0.0, 3.0,
                                      xtol=1e-12) if 0.0 < y < 3.0 else y
                                for y in fine_edges])
        w = np.zeros((6, 6))
        for i in range(6):
            for j in range(6):
                overlap = max(0.0, min(fine_edges[i+1], inverse[j+1]) -
                              max(fine_edges[i], inverse[j]))
                w[i, j] = overlap / (fine_edges[i+1]-fine_edges[i])
        assert np.allclose(w.sum(axis=1), 1.0, atol=2e-12, rtol=0)
        assert abs(transform(0.0)) < 1e-14 and abs(transform(3.0)-3.0) < 1e-14
        warps.append(w)
        inverse_edges.append(inverse)
    hf = np.kron(h, np.eye(2))
    lf = np.kron(l, np.eye(2))
    wf = np.stack([np.kron(w, np.eye(2)) for w in warps])
    nf = np.kron(n, g[:, None])
    ne = nf / math.sqrt(2.0)
    assert np.allclose(h @ l, np.eye(3), atol=1e-14, rtol=0)
    assert np.allclose(h @ n, 0, atol=1e-14, rtol=0)
    assert np.allclose(n.T @ (0.5*np.eye(6)) @ n, np.eye(3), atol=1e-14, rtol=0)
    assert np.allclose(hf @ lf, np.eye(6), atol=1e-14, rtol=0)
    assert np.allclose(hf @ nf, 0, atol=1e-14, rtol=0)
    assert np.allclose(ne.T @ ne, np.eye(3), atol=1e-14, rtol=0)
    d = np.stack([hf @ w @ nf for w in wf])
    kk = d @ np.transpose(d, (0, 2, 1))
    # Gram order fixes exact floating symmetry for C7A's covariance contract.
    bb0 = np.stack([hf @ w for w in wf])
    bb = bb0 @ np.transpose(bb0, (0, 2, 1))
    trace_k = float(np.trace(kk, axis1=1, axis2=2).mean())
    trace_b = float(np.trace(bb, axis1=1, axis2=2).mean())
    c_full = trace_k / trace_b
    c_iso = trace_k / 6.0
    assert c_full > 0 and c_iso > 0
    return {"fine_edges": fine_edges, "native_edges": native_edges,
            "H_sp": h, "L0_sp": l, "N_sp": n, "M_sp": 0.5*np.eye(6),
            "g": g, "inverse_edges": np.stack(inverse_edges),
            "W_sp": np.stack(warps), "H_full": hf, "L0_full": lf,
            "W_full": wf, "N_full": nf, "N_E": ne, "D": d, "K": kk,
            "B_raw": bb, "c_full": c_full, "c_iso": c_iso}


def fixed_fields(geo: dict) -> dict:
    contexts = np.array(list(itertools.product((-1, 1), repeat=2)), dtype=np.int32)
    beta = np.array([[-0.5, 0.8, -0.6], [0., 0., 0.],
                     [-0.5, -0.8, 0.6]])
    probs = np.empty((4, 3))
    mu = np.empty((4, 6))
    means = np.empty((4, 3, 6))
    for c, (x1, x2) in enumerate(contexts):
        h = np.array([1., x1, x2])
        probs[c] = softmax(beta @ h)
        mu[c] = np.array([[.2*x1, .2*x2],
                          [1.+.2*x1, .5+.2*x2],
                          [.4+.2*x1, 1.2+.2*x2]]).ravel()
        transformed = np.stack([geo["H_full"] @ w @ geo["L0_full"] @ mu[c]
                                for w in geo["W_full"]])
        means[c] = mu[c] + transformed - probs[c] @ transformed
        assert np.allclose(probs[c] @ means[c], mu[c], atol=1e-12)
    program = geo["g"]
    b = np.kron(np.ones(3)/math.sqrt(3), program)
    omega = np.kron(np.eye(3), np.diag([.15**2, .20**2])) + .10**2*np.outer(b, b)
    omega = (omega+omega.T)/2
    assert np.linalg.eigvalsh(omega).min() > 0
    return {"contexts": contexts, "beta": beta, "pi": probs, "mu": mu,
            "means": means, "Omega": omega}


def reports(g: np.ndarray) -> list[dict]:
    p = []
    for v in range(3):
        row = np.zeros(6)
        row[2*v:2*v+2] = g
        p.append(row)
    null_row = np.zeros(6)
    null_row[2:4] = np.array([1., -1.])/math.sqrt(2.)
    return [
        {"id": "Q1", "rows": np.array([p[0]]), "tau": np.array([.5]), "support": (1,)},
        {"id": "Q2", "rows": np.array([p[1]]), "tau": np.array([.5]), "support": (2,)},
        {"id": "Q3", "rows": np.array([p[2]]), "tau": np.array([.5]), "support": (3,)},
        {"id": "Q4", "rows": np.array([.5*(p[0]+p[1])]), "tau": np.array([.4]), "support": (1,2)},
        {"id": "Q5", "rows": np.array([p[1]-p[2]]), "tau": np.array([.6]), "support": (2,3)},
        {"id": "Q6", "rows": np.array([p[0], p[2]]), "tau": np.array([.5,.5]), "support": (1,3)},
        {"id": "Q7", "rows": np.array([null_row]), "tau": np.array([.5]), "support": (2,)}]


def component_covariances(arm: str, gamma_minus: float, gamma_plus: float,
                          geo: dict, fixed: dict) -> np.ndarray:
    omega = fixed["Omega"]
    if arm in ("TIED", "FIXED-LIFT", "UNTIED-NATIVE", "IDENTITY"):
        basis = geo["K"]
    elif arm == "ORDINARY-APPEARANCE":
        basis = geo["c_full"] * geo["B_raw"]
    elif arm == "NATIVE-ISOTROPIC":
        basis = np.repeat((geo["c_iso"]*np.eye(6))[None], 3, axis=0)
    else:
        raise ValueError(arm)
    scales = np.array([gamma_minus**2, 0.0 if arm in
                       ("TIED", "FIXED-LIFT", "UNTIED-NATIVE", "IDENTITY")
                       else gamma_minus**2, gamma_plus**2])
    return omega[None] + scales[:, None, None]*basis


def law(arm: str, c: int, gm: float, gp: float, geo: dict,
        fixed: dict) -> NativeGaussianMixture:
    mu = fixed["mu"][c]
    pi = fixed["pi"][c]
    means = fixed["means"][c]
    if arm == "IDENTITY":
        assert gm == gp
        return from_lift(geo["H_full"], geo["L0_full"], geo["N_E"],
                         geo["W_full"], mu, pi, math.sqrt(2.)*gm,
                         fixed["Omega"])
    if arm == "MOMENT-GAUSSIAN":
        covs = component_covariances("TIED", gm, gm, geo, fixed)
        delta = means-mu
        vc = np.einsum("k,kij->ij", pi, covs) + np.einsum("k,ki,kj->ij", pi, delta, delta)
        vc = (vc+vc.T)/2
        return NativeGaussianMixture.from_native_parameters(mu, [1.],
                                                              mu[None], vc[None])
    covs = component_covariances(arm, gm, gp, geo, fixed)
    return NativeGaussianMixture.from_native_parameters(mu, pi, means, covs)


def generated_role(seed: int, process: str, role: str, n: int,
                   scales: tuple[float,float], geo: dict, fixed: dict) -> dict:
    seq = np.random.SeedSequence(seed,
                                 spawn_key=(PROCESS_INDEX[process], ROLE_INDEX[role]))
    rng = np.random.default_rng(seq)
    context = rng.integers(0, 4, size=n, dtype=np.int32)
    u = rng.random(n)
    component = np.sum(u[:, None] > np.cumsum(fixed["pi"][context], axis=1)[:, :2],
                       axis=1).astype(np.int32)
    normals = rng.standard_normal((n, 6))
    covs = component_covariances("UNTIED-NATIVE", *scales, geo, fixed)
    factors = np.linalg.cholesky(covs)
    y = fixed["means"][context, component] + np.einsum(
        "nij,nj->ni", factors[component], normals)
    digest = hashlib.sha256()
    for name, arr, dtype in (("context", context, "<i4"),
                             ("component", component, "<i4"),
                             ("native_y", y, "<f8")):
        compact = np.ascontiguousarray(arr, dtype=dtype)
        digest.update(name.encode())
        digest.update(str(compact.shape).encode())
        digest.update(compact.tobytes())
    return {"context": context, "component": component, "y": y,
            "sha256": digest.hexdigest()}


def component_terms(data: dict, covs_by_gamma: np.ndarray, fixed: dict) -> np.ndarray:
    """Return log(pi_k N_k) with shape (3, grid, patients)."""
    contexts = data["context"]
    y = data["y"]
    n = len(y)
    ng = covs_by_gamma.shape[1]
    out = np.empty((3, ng, n))
    for k in range(3):
        delta = y-fixed["means"][contexts, k]
        logpi = np.log(fixed["pi"][contexts,k])
        for ig in range(ng):
            ch = np.linalg.cholesky(covs_by_gamma[k,ig])
            z = solve_triangular(ch, delta.T, lower=True, check_finite=False)
            logdet = 2*np.log(np.diag(ch)).sum()
            out[k,ig] = logpi-.5*(6*math.log(2*math.pi)+logdet+
                                   np.sum(z*z, axis=0))
    return out


def nll_grid(terms: np.ndarray, *, untied: bool=False) -> np.ndarray:
    if untied:
        # Middle component has no appearance in the physical candidate law.
        logp = logsumexp(np.stack(np.broadcast_arrays(
            terms[0,:,None,:], terms[1,0][None,None,:],
            terms[2,None,:,:])), axis=0)
        return -logp.mean(axis=2)/6.0
    return -logsumexp(terms, axis=0).mean(axis=1)/6.0


def model_grid(arm: str, data: dict, grid: np.ndarray,
               geo: dict, fixed: dict) -> np.ndarray:
    if arm == "MOMENT-GAUSSIAN":
        losses = []
        for gamma in grid:
            logp = np.empty(len(data["y"]))
            for c in range(4):
                indices = np.flatnonzero(data["context"]==c)
                if len(indices):
                    logp[indices] = law(arm,c,float(gamma),float(gamma),geo,fixed).logpdf(data["y"][indices])
            losses.append(float(-logp.mean()/6.0))
        return np.asarray(losses)
    cov = np.stack([component_covariances(arm,float(g),float(g),geo,fixed)
                    for g in grid]).transpose(1,0,2,3)
    return nll_grid(component_terms(data,cov,fixed))


def select_untied(fit: np.ndarray, tune: np.ndarray, grid: np.ndarray,
                  penalty_values: list) -> dict:
    candidates = []
    for penalty in penalty_values:
        if penalty == "exact_tie":
            idx = int(np.argmin(np.diag(fit)))
            pair = (idx,idx)
            penalized = float(fit[pair])
            free = 1
        else:
            penalty_f = float(penalty)
            objective = fit + penalty_f*(grid[:,None]-grid[None,:])**2
            pair = tuple(int(x) for x in np.unravel_index(np.argmin(objective), objective.shape))
            penalized = float(objective[pair])
            free = 2
        candidates.append({"lambda": penalty, "gamma_minus": float(grid[pair[0]]),
                           "gamma_plus": float(grid[pair[1]]),
                           "fit_nll_per_dimension": float(fit[pair]),
                           "fit_penalized_objective": penalized,
                           "tune_nll_per_dimension": float(tune[pair]),
                           "free_scale_parameters": free})
    best = min(c["tune_nll_per_dimension"] for c in candidates)
    tied = [c for c in candidates if abs(c["tune_nll_per_dimension"]-best)<=1e-12]
    chosen = min(tied, key=lambda c: (c["free_scale_parameters"],
                                      c["gamma_minus"]+c["gamma_plus"],
                                      c["gamma_minus"], c["gamma_plus"],
                                      penalty_values.index(c["lambda"])))
    return {"selected": chosen, "lambda_candidates": candidates,
            "tie_absolute_tolerance": 1e-12}


def fit_arms(roles: dict, grid: np.ndarray, geo: dict, fixed: dict,
             penalty_values: list) -> tuple[dict, dict]:
    fits = {}
    seconds = {}
    start = time.process_time()
    cov = np.stack([component_covariances("TIED",float(g),float(g),geo,fixed)
                    for g in grid]).transpose(1,0,2,3)
    fit_terms = component_terms(roles["fit"],cov,fixed)
    tune_terms = component_terms(roles["tune"],cov,fixed)
    fit_tied = nll_grid(fit_terms)
    tune_tied = nll_grid(tune_terms)
    fit_un = nll_grid(fit_terms,untied=True)
    tune_un = nll_grid(tune_terms,untied=True)
    ix = int(np.argmin(fit_tied))
    fits["TIED"] = {"gamma_minus":float(grid[ix]), "gamma_plus":float(grid[ix]),
                    "fit_nll_per_dimension":float(fit_tied[ix]),
                    "tune_nll_per_dimension":float(tune_tied[ix]),
                    "grid_points_evaluated":len(grid)}
    fits["FIXED-LIFT"] = {"gamma_minus":0.0,"gamma_plus":0.0,
                          "fit_nll_per_dimension":float(fit_tied[0]),
                          "tune_nll_per_dimension":float(tune_tied[0]),
                          "grid_points_evaluated":1}
    fits["UNTIED-NATIVE"] = select_untied(fit_un,tune_un,grid,penalty_values)
    fits["IDENTITY"] = {**fits["TIED"],"fit_cost_reused_from":"TIED"}
    seconds["tied_fixed_untied_identity_shared_fit_cpu"] = time.process_time()-start
    for arm in ("ORDINARY-APPEARANCE","NATIVE-ISOTROPIC","MOMENT-GAUSSIAN"):
        start = time.process_time()
        fit_loss = model_grid(arm,roles["fit"],grid,geo,fixed)
        tune_loss = model_grid(arm,roles["tune"],grid,geo,fixed)
        ix = int(np.argmin(fit_loss))
        fits[arm] = {"gamma_minus":float(grid[ix]),"gamma_plus":float(grid[ix]),
                     "fit_nll_per_dimension":float(fit_loss[ix]),
                     "tune_nll_per_dimension":float(tune_loss[ix]),
                     "grid_points_evaluated":len(grid)}
        seconds[arm] = time.process_time()-start
    return fits,seconds


def rectangle_probability(model: NativeGaussianMixture, rows: np.ndarray,
                          tau: np.ndarray) -> tuple[float,float]:
    covs = np.einsum("ad,kde,be->kab",rows,model.covariances,rows)
    shifts = (model.component_means-model.mu) @ rows.T
    total = 0.0
    err_total = 0.0
    for k,p in enumerate(model.probabilities):
        v11 = float(covs[k,0,0])
        v22 = float(covs[k,1,1])
        v12 = float(covs[k,0,1])
        condvar = v22-v12*v12/v11
        if v11<=0 or condvar<=0:
            raise ValueError("Q6 projected conditional covariance degenerate")
        s1 = math.sqrt(v11)
        s2 = math.sqrt(condvar)
        m1,m2 = shifts[k]
        def integrand(x: float) -> float:
            cm = m2+v12/v11*(x-m1)
            prob2 = ndtr((tau[1]-cm)/s2)-ndtr((-tau[1]-cm)/s2)
            return math.exp(-.5*((x-m1)/s1)**2)/(math.sqrt(2*math.pi)*s1)*prob2
        val,err = quad(integrand,-float(tau[0]),float(tau[0]),
                       epsabs=1e-8,epsrel=1e-8,limit=100)
        total += p*val
        err_total += p*err
    if not (0<=total<=1 and err_total<=1e-6):
        raise ValueError(f"Q6 invalid quadrature: value={total}, error={err_total}")
    return float(total),float(err_total)


def score_table(arm: str, gm: float, gp: float, geo: dict,
                fixed: dict, query: list[dict]) -> tuple[np.ndarray,np.ndarray]:
    score = np.empty((4,7))
    error = np.zeros((4,7))
    for c in range(4):
        model = law(arm,c,gm,gp,geo,fixed)
        for j,q in enumerate(query):
            if j==5:
                score[c,j],error[c,j] = rectangle_probability(model,q["rows"],q["tau"])
            else:
                score[c,j] = 1-model.margin_tail_probability(q["rows"][0],float(q["tau"][0]))
    if not np.isfinite(score).all() or np.any(score<0) or np.any(score>1):
        raise ValueError("invalid report score")
    return score,error


def truth_table(role: dict, fixed: dict, query: list[dict]) -> np.ndarray:
    delta = role["y"]-fixed["mu"][role["context"]]
    truth = np.empty((len(delta),7),dtype=bool)
    for j,q in enumerate(query):
        errors = delta @ q["rows"].T
        truth[:,j] = np.all(np.abs(errors)<=q["tau"],axis=1)
    return truth


def feasible_subsets(query: list[dict]) -> list[tuple[tuple[int,...],int]]:
    subsets = []
    for n in range(8):
        for chosen in itertools.combinations(range(7),n):
            nodes = set()
            for j in chosen:
                nodes.update(query[j]["support"])
            if len(nodes)<=2:
                subsets.append((chosen,len(nodes)))
    return subsets


def eval_policy(role: dict, truth: np.ndarray, scores: np.ndarray,
                threshold: float, subsets: list) -> tuple[dict,np.ndarray]:
    n = len(truth)
    selected = np.zeros(n)
    wrong = np.zeros(n)
    cost = np.zeros(n)
    utility = np.zeros(n)
    for i in range(n):
        available = scores[role["context"][i]]>threshold
        best = ()
        best_sum = 0.0
        best_cost = 0
        for choice,c in subsets:
            if not all(available[j] for j in choice):
                continue
            s = float(sum(scores[role["context"][i],j] for j in choice))
            if len(choice)>len(best) or (len(choice)==len(best) and
                (s>best_sum or (s==best_sum and choice<best))):
                best,best_sum,best_cost=choice,s,c
        selected[i]=len(best)
        cost[i]=best_cost
        utility[i]=int(truth[i,list(best)].sum()) if best else 0
        wrong[i]=selected[i]-utility[i]
    return {"utility_mean":float(utility.mean()),
            "fwer":float(np.mean(wrong>0)),
            "union_cost_mean":float(cost.mean()),
            "selected_count_mean":float(selected.mean()),
            "wrong_count_mean":float(wrong.mean()),
            "abstention":float(np.mean(selected==0)),
            "n_eval_patients":n},utility


def run_block(seed: int, process: str, scales: tuple[float,float],
              config: dict, geo: dict, fixed: dict,
              query: list[dict], true_scores: np.ndarray) -> dict:
    started_wall=time.monotonic(); started_cpu=time.process_time()
    roles={role:generated_role(seed,process,role,int(n),scales,geo,fixed)
           for role,n in config["role_sizes"].items()}
    role_hashes={role:roles[role]["sha256"] for role in ROLE_INDEX}
    grid=np.asarray(config["gamma_grid"],dtype=float)
    fitted,fit_times=fit_arms(roles,grid,geo,fixed,config["untied_penalties"])
    cal_truth=truth_table(roles["calibration"],fixed,query)
    ev_truth=truth_table(roles["evaluation"],fixed,query)
    subsets=feasible_subsets(query)
    arms={}; vectors={}
    identity_max={"logpdf_abs":0.,"query_probability_abs":0.}
    for arm in ARM_NAMES:
        arm_start=time.process_time()
        f=fitted[arm]["selected"] if arm=="UNTIED-NATIVE" else fitted[arm]
        gm,gp=f["gamma_minus"],f["gamma_plus"]
        scores,qerr=score_table(arm,gm,gp,geo,fixed,query)
        if arm=="IDENTITY":
            tie=fitted["TIED"]
            for c in range(4):
                idx=np.flatnonzero(roles["evaluation"]["context"]==c)
                y=roles["evaluation"]["y"][idx]
                a=law("TIED",c,tie["gamma_minus"],tie["gamma_plus"],geo,fixed)
                b=law("IDENTITY",c,gm,gp,geo,fixed)
                if len(idx):
                    identity_max["logpdf_abs"]=max(identity_max["logpdf_abs"],
                        float(np.max(np.abs(a.logpdf(y)-b.logpdf(y)))))
            identity_max["query_probability_abs"]=float(np.max(np.abs(
                scores-arms["TIED"]["score_table"])))
            if max(identity_max.values())>1e-9:
                raise ValueError(f"IDENTITY mismatch: {identity_max}")
        cal_scores=scores[roles["calibration"]["context"]]
        bad=np.where(~cal_truth,cal_scores,-np.inf)
        t=np.max(bad,axis=1)
        rank=int(config["calibration_rank"])
        q=float(np.sort(t)[rank-1])
        metrics,utility=eval_policy(roles["evaluation"],ev_truth,scores,q,subsets)
        vectors[arm]=utility
        eval_scores=scores[roles["evaluation"]["context"]]
        target=true_scores[roles["evaluation"]["context"]]
        metrics["brier_patient_mean"] = float(np.mean(np.mean((eval_scores-ev_truth)**2,axis=1)))
        metrics["true_probability_mae_eval_context_weighted"] = float(np.mean(np.abs(eval_scores-target)))
        metrics["true_probability_rmse_eval_context_weighted"] = float(np.sqrt(np.mean((eval_scores-target)**2)))
        metrics["true_probability_mae_four_contexts"] = float(np.mean(np.abs(scores-true_scores)))
        arms[arm]={"fit":fitted[arm],"metrics":metrics,
                   "calibration":{"q":None if np.isneginf(q) else q,
                                  "q_is_negative_infinity":bool(np.isneginf(q)),
                                  "rank":rank,"no_bad_calibration_patients":int(np.isneginf(t).sum())},
                   "score_table":scores.tolist(),
                   "q6_quadrature_error_by_context":qerr[:,5].tolist(),
                   "postfit_cpu_seconds":time.process_time()-arm_start}
    arms["TIED"]["identity_max_abs_difference"]=identity_max
    paired={}
    for arm in ARM_NAMES:
        if arm=="TIED":continue
        delta=vectors["TIED"]-vectors[arm]
        paired[arm]={"mean_utility_difference":float(delta.mean()),
                     "patient_difference_sd":float(delta.std(ddof=1)),
                     "difference_min":float(delta.min()),
                     "difference_max":float(delta.max())}
    return {"process":process,"seed":seed,"true_gamma_minus":scales[0],
            "true_gamma_plus":scales[1],"role_sha256":role_hashes,
            "role_component_counts":{role:np.bincount(roles[role]["component"],minlength=3).tolist()
                                     for role in ROLE_INDEX},
            "fit_cpu_seconds_by_group":fit_times,
            "arms":arms,"paired_tied_minus_control":paired,
            "block_cpu_seconds":time.process_time()-started_cpu,
            "block_wall_seconds":time.monotonic()-started_wall,
            "peak_working_set_bytes":memory_bytes()["peak_working_set"]}


def compact_geometry(geo: dict, fixed: dict, query: list[dict]) -> dict:
    names=("H_sp","L0_sp","N_sp","M_sp","W_sp","H_full","L0_full",
           "W_full","N_full","N_E","D","K","B_raw","inverse_edges")
    matrices={name:{"shape":list(geo[name].shape),"values":geo[name].tolist(),
                    "sha256":sha_array(geo[name])} for name in names}
    matrices["Omega"]={"shape":list(fixed["Omega"].shape),
                        "values":fixed["Omega"].tolist(),
                        "sha256":sha_array(fixed["Omega"])}
    return {"matrices":matrices,"c_full":geo["c_full"],"c_iso":geo["c_iso"],
            "contexts":fixed["contexts"].tolist(),"beta":fixed["beta"].tolist(),
            "pi_by_context":fixed["pi"].tolist(),"mu_by_context":fixed["mu"].tolist(),
            "component_means_by_context":fixed["means"].tolist(),
            "queries":[{"id":q["id"],"rows":q["rows"].tolist(),
                        "tau":q["tau"].tolist(),"support":list(q["support"])}
                       for q in query]}


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    args=parser.parse_args()
    config_path=args.config.resolve()
    config=json.loads(config_path.read_text(encoding="utf-8"))
    source_hash=sha_file(Path(__file__).resolve())
    config_hash=sha_file(config_path)
    results_path=config_path.parent/"results.json"
    execution_path=config_path.parent/"execution.json"
    prior=None
    if source_hash!=config["source_sha256"]:
        if not execution_path.exists():
            raise RuntimeError("source SHA-256 differs from pre-outcome config")
        prior=json.loads(execution_path.read_text(encoding="utf-8"))
        if (prior.get("config_sha256")!=config_hash or
            prior.get("authorized_repair_sha256")!=source_hash or
            not prior.get("failures")):
            raise RuntimeError("changed source lacks recorded deterministic-repair lineage")
    for path,hash_value in config["frozen_dependency_sha256"].items():
        if sha_file(ROOT/path)!=hash_value:
            raise RuntimeError(f"frozen dependency mismatch: {path}")
    if not (os.environ.get("OPENBLAS_NUM_THREADS")=="1" and
            os.environ.get("OMP_NUM_THREADS")=="1" and
            os.environ.get("MKL_NUM_THREADS")=="1"):
        raise RuntimeError("numerical thread environment must equal one")
    start_wall=time.monotonic();start_cpu=time.process_time()
    run_utc=utc_now()
    execution={"schema":"virtualst.c7b.execution.v1","status":"in_progress",
               "started_utc":run_utc,"source_sha256":source_hash,
               "config_sha256":config_hash,"command":sys.argv,
               "runtime":{"python":sys.version,"numpy":np.__version__,
                          "scipy":scipy.__version__,"platform":platform.platform(),
                          "thread_env":{x:os.environ.get(x) for x in
                                        ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}},
               "attempts":prior["attempts"] if prior else [],
               "failures":prior["failures"] if prior else [],
               "pre_outcome_source_sha256":config["source_sha256"],
               "prior_attempt_cpu_upper_bound_seconds":
                   prior.get("prior_attempt_cpu_upper_bound_seconds",0.) if prior else 0.,
               "repair_lineage":prior.get("repair_lineage",[]) if prior else [],
               "stop_reason":None}
    save_json(execution_path,execution)
    results={"schema":"virtualst.c7b.results.v1","status":"in_progress",
             "source_sha256":source_hash,"config_sha256":config_hash,
             "blocks":[],"incomplete_blocks":[]}
    try:
        geo=geometry(); fixed=fixed_fields(geo); query=reports(geo["g"])
        results["resolved_fixture"]=compact_geometry(geo,fixed,query)
        save_json(results_path,results)
        true_scores={}
        for process,scales in config["processes"].items():
            true_scores[process],err=score_table("UNTIED-NATIVE",scales[0],scales[1],geo,fixed,query)
            results.setdefault("true_query_probability_by_process",{})[process]=true_scores[process].tolist()
            results.setdefault("true_q6_quadrature_error_by_process",{})[process]=err[:,5].tolist()
        save_json(results_path,results)
        for process,scales in config["processes"].items():
            for seed in config["seeds"]:
                attempt={"process":process,"seed":seed,"started_utc":utc_now(),
                         "status":"running","cpu_before_seconds":time.process_time()-start_cpu}
                execution["attempts"].append(attempt)
                save_json(execution_path,execution)
                block=run_block(int(seed),process,tuple(scales),config,geo,fixed,query,true_scores[process])
                results["blocks"].append(block)
                attempt.update({"status":"completed","ended_utc":utc_now(),
                                "block_cpu_seconds":block["block_cpu_seconds"],
                                "block_wall_seconds":block["block_wall_seconds"]})
                execution["elapsed_process_cpu_seconds"]=time.process_time()-start_cpu
                execution["charged_process_cpu_upper_bound_seconds"]=(
                    execution["elapsed_process_cpu_seconds"]+
                    execution["prior_attempt_cpu_upper_bound_seconds"])
                execution["elapsed_wall_seconds"]=time.monotonic()-start_wall
                execution["memory_bytes"]=memory_bytes()
                execution["new_file_bytes"]=sum(p.stat().st_size for p in
                    (Path(__file__),config_path,results_path,execution_path) if p.exists())
                save_json(results_path,results);save_json(execution_path,execution)
                cap=config["budgets"]
                breaches=[]
                if execution["charged_process_cpu_upper_bound_seconds"]>cap["process_cpu_seconds"]:breaches.append("process_cpu")
                if execution["elapsed_wall_seconds"]>cap["wall_seconds"]:breaches.append("wall")
                if execution["memory_bytes"]["peak_working_set"]>cap["peak_working_set_bytes"]:breaches.append("peak_working_set")
                if execution["new_file_bytes"]>cap["new_file_bytes"]:breaches.append("new_files")
                if breaches:
                    execution["stop_reason"]="budget exceeded after block: "+",".join(breaches)
                    break
            if execution["stop_reason"]:break
        done={(a["process"],a["seed"]) for a in results["blocks"]}
        results["incomplete_blocks"]=[{"process":p,"seed":s} for p in config["processes"]
                                      for s in config["seeds"] if (p,s) not in done]
        status="completed" if not results["incomplete_blocks"] and not execution["stop_reason"] else "incomplete"
        results["status"]=status;execution["status"]=status
    except Exception as exc:
        import traceback
        failure={"utc":utc_now(),"type":type(exc).__name__,"message":str(exc),
                 "traceback":traceback.format_exc()}
        execution["failures"].append(failure)
        if execution["attempts"] and execution["attempts"][-1]["status"]=="running":
            execution["attempts"][-1]["status"]="failed"
        results["status"]="invalid"
        execution["status"]="invalid"
        execution["stop_reason"]="implementation or numerical failure"
    execution["ended_utc"]=utc_now()
    execution["elapsed_process_cpu_seconds"]=time.process_time()-start_cpu
    execution["charged_process_cpu_upper_bound_seconds"]=(
        execution["elapsed_process_cpu_seconds"]+
        execution["prior_attempt_cpu_upper_bound_seconds"])
    execution["elapsed_wall_seconds"]=time.monotonic()-start_wall
    execution["memory_bytes"]=memory_bytes()
    save_json(results_path,results)
    save_json(execution_path,execution)
    print(json.dumps({"status":execution["status"],"blocks":len(results["blocks"]),
                      "cpu_seconds":execution["elapsed_process_cpu_seconds"],
                      "wall_seconds":execution["elapsed_wall_seconds"],
                      "stop_reason":execution["stop_reason"]},allow_nan=False))
    return 0 if execution["status"]=="completed" else 1


if __name__=="__main__":
    raise SystemExit(main())
