"""Independent exact saved-result verification for D056. Standard library only.

This file neither imports nor executes the scientific runner or its kernel.
It refuses to calculate the panel unless the requested saved result exists.
Scores enumerate every attack subset; coherence enumerates Boolean-box vertices.
All mathematical comparisons use Fraction, including covariance inversion.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools as it
import json
import math
import time
from datetime import datetime, timezone
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = ("A", "B")
ARMS = ("single_center_mean", "raw_kmeans", "query_projected_kmeans_identity_operator",
        "whitened_query_kmeans", "kmedoids", "direct_utility_erm",
        "report_coherent_erm", "fit_report_risk_lookup", "full_support_K4_reference")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(x):
    return math.inf if x == "inf" else Q(x)


class Check:
    def __init__(self):
        self.fields = 0
        self.failures = []

    def equal(self, actual, expected, path):
        self.fields += 1
        if isinstance(expected, Q):
            try:
                ok = number(actual) == expected
            except (ValueError, TypeError, ZeroDivisionError):
                ok = False
        elif isinstance(expected, float) and math.isinf(expected):
            ok = actual == "inf"
        else:
            ok = actual == expected
        if not ok:
            self.failures.append({"path": path, "actual": actual, "expected": str(expected)})

    def tree(self, actual, expected, path):
        if isinstance(expected, dict):
            self.equal(set(actual) == set(expected), True, path + ":keys")
            for key, value in expected.items():
                if key in actual:
                    self.tree(actual[key], value, path + "/" + str(key))
        elif isinstance(expected, (list, tuple)):
            self.equal(len(actual), len(expected), path + ":length")
            for i, (a, b) in enumerate(zip(actual, expected)):
                self.tree(a, b, path + "/" + str(i))
        else:
            self.equal(actual, expected, path)


def average(vectors):
    return tuple(sum((Q(row[j]) for row in vectors), Q()) / len(vectors) for j in range(3))


def invert(matrix):
    size = len(matrix)
    work = [list(row) + [Q(i == j) for j in range(size)] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = next((r for r in range(col, size) if work[r][col]), None)
        if pivot is None:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for row in range(size):
            if row != col:
                factor = work[row][col]
                work[row] = [a - factor * b for a, b in zip(work[row], work[col])]
    return tuple(tuple(row[size:]) for row in work)


def quadratic(delta, matrix=None):
    if matrix is None:
        return sum((d * d for d in delta), Q())
    return sum((delta[i] * matrix[i][j] * delta[j] for i in range(3) for j in range(3)), Q())


def is_bad(error, report, margins, eta):
    return Q(sum(Q(error[j]) >= margins[j] for j in report), len(report)) > eta


def all_attack_scores(centers, margins, reports, eta):
    result = {}
    for report in reports:
        attacks = [part for count in range(1, len(report) + 1)
                   for part in it.combinations(report, count) if Q(count, len(report)) > eta]
        # Independent exhaustive projection formula, no smallest-order-statistic shortcut.
        result[report] = min(sum((max(Q(), margins[j] - center[j]) ** 2 for j in attack), Q())
                             for center in centers for attack in attacks)
    return result


def fitting_candidates(case, reports, margins, eta):
    bytype = {}
    for typ in TYPES:
        rows = [r for r in case["roles"]["fit"] if r["type"] == typ]
        atoms = {r["atom"]: tuple(map(Q, r["error"])) for r in rows}
        ids = tuple(sorted(atoms))
        vectors = [tuple(map(Q, r["error"])) for r in rows]
        mu = average(vectors)
        covariance = tuple(tuple(sum(((v[i] - mu[i]) * (v[j] - mu[j]) for v in vectors), Q()) / len(vectors)
                                 for j in range(3)) for i in range(3))
        precision = invert(covariance)
        if len(set(vectors)) == 1:
            partitions = [("homogeneous", (ids,))]
        else:
            partitions = [("merge" + "".join(map(str, pair)),
                           tuple(sorted((pair,) + tuple((a,) for a in ids if a not in pair))))
                          for pair in it.combinations(ids, 2)]
        options = []
        for label, groups in partitions:
            groupvectors = [[tuple(map(Q, r["error"])) for r in rows if r["atom"] in g] for g in groups]
            centers = tuple(average(v) for v in groupvectors)
            sse = sum((quadratic(tuple(v[j] - c[j] for j in range(3)))
                       for vs, c in zip(groupvectors, centers) for v in vs), Q())
            wsse = sum((quadratic(tuple(v[j] - c[j] for j in range(3)), precision)
                        for vs, c in zip(groupvectors, centers) for v in vs), Q()) if precision else Q()
            coherent = True
            for vs in groupvectors:
                masks = [tuple(v[j] >= margins[j] for j in range(3)) for v in vs]
                # Enumerate every vertex of the empirical binary-coordinate box.
                vertices = list(it.product(*(sorted({mask[j] for mask in masks}) for j in range(3))))
                for report in reports:
                    statuses = {Q(sum(mask[j] for j in report), len(report)) > eta for mask in masks}
                    if len(statuses) == 1:
                        target = next(iter(statuses))
                        if any((Q(sum(v[j] for j in report), len(report)) > eta) != target for v in vertices):
                            coherent = False
            options.append({"label": label, "groups": groups, "centers": centers,
                            "fit_sse": sse, "white_sse": wsse, "coherent": coherent})
        bytype[typ] = {"rows": rows, "atoms": atoms, "options": options}
    candidates = {}
    for a, b in it.product(bytype["A"]["options"], bytype["B"]["options"]):
        ident = f'A:{a["label"]}|B:{b["label"]}'
        candidates[ident] = {"identity": ident, "partition_A": a["groups"], "partition_B": b["groups"],
                             "centers": {"A": a["centers"], "B": b["centers"]},
                             "fit_sse": a["fit_sse"] + b["fit_sse"],
                             "whitened_fit_sse": a["white_sse"] + b["white_sse"],
                             "fit_box_coherent": a["coherent"] and b["coherent"]}
    return candidates, bytype


def aggregate(rows):
    if not rows:
        return {"n": 0, "mean_utility": None}
    retained = [r for r in rows if r["report"] is not None]
    nbad = sum(r["actual_bad_report"] is True for r in rows)
    return {"n": len(rows), "retained_n": len(retained), "retention": Q(len(retained), len(rows)),
            "mean_utility": sum((r["utility"] for r in rows), Q()) / len(rows),
            "correct_claims": sum(r["correct_claims"] for r in rows),
            "wrong_claims": sum(r["wrong_claims"] for r in rows), "bad_retained_reports": nbad,
            "bad_retained_fraction": Q(nbad, len(retained)) if retained else None,
            "all_family_bad_report_count": sum(r["all_family_bad_report_count"] for r in rows),
            "all_family_requested_reports": 7 * len(rows),
            "total_union_cost": sum((r["union_cost"] for r in rows), Q())}


def evaluate(model, margins, calibration, evaluation, fixture, keep=False):
    reports = tuple(map(tuple, fixture["report_family"]))
    eta, alpha = Q(fixture["eta"]), Q(fixture["alpha"])
    if model["kind"] == "mode":
        scores = {typ: all_attack_scores(model["centers"][typ], margins, reports, eta) for typ in TYPES}
    else:
        scores = model["scores"]
    cal = [{"id": r["id"], "type": r["type"],
            "T": max([Q()] + [scores[r["type"]][s] for s in reports if is_bad(r["error"], s, margins, eta)])}
           for r in calibration]
    rank = math.ceil((len(cal) + 1) * (1 - alpha))
    quantile = math.inf if rank > len(cal) else sorted(r["T"] for r in cal)[rank - 1]
    costs = {s: sum((Q(fixture["atom_costs"][a]) for a in set().union(*(set(fixture["query_supports"][j]) for j in s))), Q()) for s in reports}
    ev = []
    for row in evaluation:
        typ = row["type"]
        eligible = [s for s in reports if scores[typ][s] > quantile and costs[s] <= Q(fixture["budget"])]
        chosen = min(eligible, key=lambda s: (-sum(Q(fixture["query_utilities"][j]) for j in s), costs[s], s)) if eligible else None
        bad = None if chosen is None else is_bad(row["error"], chosen, margins, eta)
        correct = 0 if chosen is None else sum(Q(row["error"][j]) < margins[j] for j in chosen)
        wrong = 0 if chosen is None else len(chosen) - correct
        ev.append({"id": row["id"], "type": typ, "atom": row["atom"], "report": chosen,
                   "J": None if chosen is None else scores[typ][chosen],
                   "union_cost": Q() if chosen is None else costs[chosen],
                   "utility": Q() if chosen is None or bad else Q(len(chosen), 3),
                   "actual_bad_report": bad, "correct_claims": correct, "wrong_claims": wrong,
                   "all_family_bad_report_count": sum(is_bad(row["error"], s, margins, eta) for s in reports)})
    result = {"q": quantile, "mean_utility": sum((r["utility"] for r in ev), Q()) / len(ev),
              "calibration_n": len(cal), "evaluation_n": len(ev)}
    if keep:
        result.update({"per_type_J": {typ: {",".join(map(str, s)): scores[typ][s] for s in reports} for typ in TYPES},
                       "calibration_T": cal, "evaluation": ev, "overall": aggregate(ev),
                       "by_type": {typ: aggregate([r for r in ev if r["type"] == typ]) for typ in TYPES}})
    return result


def mode(centers):
    return {"kind": "mode", "centers": centers}


def verify_case(saved, case, fixture, version, check):
    prefix = case["name"]
    reports, eta = tuple(map(tuple, fixture["report_family"])), Q(fixture["eta"])
    fitm, finalm = tuple(map(Q, case["fit_margins"])), tuple(map(Q, case["final_margins"]))
    compiled = fitm if version == "initial" else finalm
    check.tree(saved["fit_margins"], fitm, prefix + "/fit_margins")
    check.tree(saved["final_margins"], finalm, prefix + "/final_margins")
    check.tree(saved["compiled_margins"], compiled, prefix + "/compiled_margins")
    check.equal(saved["version"], version, prefix + "/version")
    roleids = [row["id"] for rows in case["roles"].values() for row in rows]
    check.equal(len(roleids), len(set(roleids)), prefix + "/role_id_uniqueness")
    check.tree(saved["role_counts"], {k: len(v) for k, v in case["roles"].items()}, prefix + "/role_counts")
    candidates, fit = fitting_candidates(case, reports, compiled, eta)
    check.equal(saved["candidate_count"], len(candidates), prefix + "/candidate_count")
    actual_candidates = {row["identity"]: row for row in saved["candidates"]}
    check.equal(len(actual_candidates), len(saved["candidates"]), prefix + "/unique_candidate_ids")
    check.equal(set(actual_candidates), set(candidates), prefix + "/candidate_family")
    for ident, expected in candidates.items():
        inner = evaluate(mode(expected["centers"]), compiled, case["roles"]["inner_calibration"], case["roles"]["selection"], fixture)
        expected.update({"inner_q": inner["q"], "inner_mean_utility": inner["mean_utility"],
                         "inner_calibration_n": inner["calibration_n"], "selection_n": inner["evaluation_n"]})
        if ident in actual_candidates:
            # Partition group order has no mathematical content; identity fixes merge-pair tie order.
            actual = dict(actual_candidates[ident])
            for key in ("partition_A", "partition_B"):
                actual[key] = sorted(sorted(g) for g in actual[key])
                expected[key] = sorted(sorted(g) for g in expected[key])
            # Center order is immaterial; compare exact multisets independently of group order.
            for typ in TYPES:
                got = sorted(tuple(map(number, v)) for v in actual["centers"][typ])
                want = sorted(expected["centers"][typ])
                check.equal(got, want, prefix + "/candidate/" + ident + "/center_set/" + typ)
            actual.pop("centers")
            check.tree(actual, {k: v for k, v in expected.items() if k != "centers"}, prefix + "/candidate/" + ident)
    rawbest = min(c["fit_sse"] for c in candidates.values())
    rawties = sorted(k for k, c in candidates.items() if c["fit_sse"] == rawbest)
    whitebest = min(c["whitened_fit_sse"] for c in candidates.values())
    whiteties = sorted(k for k, c in candidates.items() if c["whitened_fit_sse"] == whitebest)
    ranking = lambda ident: (-candidates[ident]["inner_mean_utility"], candidates[ident]["fit_sse"], ident)
    direct = min(candidates, key=ranking)
    feasible = [k for k, c in candidates.items() if c["fit_box_coherent"]]
    coherent = min(feasible, key=ranking) if feasible else None
    sels = saved["selection"]
    check.tree(sels["raw_kmeans"], {"selected": rawties[0], "fit_sse": rawbest, "all_fit_ties": rawties}, prefix + "/selection/raw")
    check.tree(sels["query_projected_kmeans_identity_operator"], {"selected": rawties[0], "identity_operator_equals_raw": True}, prefix + "/selection/projected")
    check.tree(sels["direct_utility_erm"], {"selected": direct, "feasible_candidates": len(candidates)}, prefix + "/selection/direct")
    check.tree(sels["report_coherent_erm"], {"selected": coherent, "feasible_candidates": len(feasible)}, prefix + "/selection/coherent")
    white_oracle = []
    for ident in whiteties:
        result = evaluate(mode(candidates[ident]["centers"]), finalm, case["roles"]["final_calibration"], case["roles"]["evaluation"], fixture)
        white_oracle.append({"identity": ident, "final_q": result["q"], "final_mean_utility": result["mean_utility"]})
    check.tree(sels["whitened_query_kmeans"], {"selected": whiteties[0], "fit_sse": whitebest,
               "all_fit_ties": whiteties, "evaluation_best_tie_oracle_not_deployable": white_oracle}, prefix + "/selection/white")
    medoid_options = {}
    for typ in TYPES:
        atoms = fit[typ]["atoms"]
        choices = [(min(atoms),)] if len(set(atoms.values())) == 1 else list(it.combinations(sorted(atoms), 3))
        medoid_options[typ] = choices
    medoids = {}
    for a, b in it.product(medoid_options["A"], medoid_options["B"]):
        ident = 'A:' + ''.join(map(str, a)) + '|B:' + ''.join(map(str, b))
        centers = {typ: tuple(fit[typ]["atoms"][i] for i in choice) for typ, choice in zip(TYPES, (a, b))}
        sse = sum((min(quadratic(tuple(Q(r["error"][j]) - c[j] for j in range(3))) for c in centers[typ])
                   for typ in TYPES for r in fit[typ]["rows"]), Q())
        medoids[ident] = (sse, centers)
    medbest = min(v[0] for v in medoids.values())
    medties = sorted(k for k, v in medoids.items() if v[0] == medbest)
    check.tree(sels["kmedoids"], {"selected": medties[0], "fit_sse": medbest, "all_fit_ties": medties,
               "all_candidate_fit_sse": [{"identity": k, "fit_sse": v[0]} for k, v in medoids.items()]}, prefix + "/selection/medoids")
    risks = {typ: {s: 1 - Q(sum(is_bad(r["error"], s, compiled, eta) for r in fit[typ]["rows"]), len(fit[typ]["rows"])) for s in reports} for typ in TYPES}
    models = {"single_center_mean": mode({typ: (average([r["error"] for r in fit[typ]["rows"]]),) for typ in TYPES}),
              "raw_kmeans": mode(candidates[rawties[0]]["centers"]),
              "query_projected_kmeans_identity_operator": mode(candidates[rawties[0]]["centers"]),
              "whitened_query_kmeans": mode(candidates[whiteties[0]]["centers"]),
              "kmedoids": mode(medoids[medties[0]][1]), "direct_utility_erm": mode(candidates[direct]["centers"]),
              "report_coherent_erm": mode(candidates[coherent]["centers"]) if coherent else None,
              "fit_report_risk_lookup": {"kind": "risk", "scores": risks},
              "full_support_K4_reference": mode({typ: tuple(sorted(set(fit[typ]["atoms"].values()))) for typ in TYPES})}
    check.equal(set(saved["arms"]), set(ARMS), prefix + "/arm_family")
    summary = {}
    for arm in ARMS:
        got, expected = saved["arms"][arm], models[arm]
        where = prefix + "/arms/" + arm
        if expected is None:
            check.equal(got["status"], "infeasible_fit_box_constraint", where + "/status")
            check.equal(got["feasible_candidates"], 0, where + "/feasible_candidates")
            continue
        check.equal(got["status"], "complete", where + "/status")
        check.equal(got["model"]["kind"], expected["kind"], where + "/kind")
        if expected["kind"] == "mode":
            for typ in TYPES:
                check.equal(sorted(tuple(map(number, c)) for c in got["model"]["centers"][typ]),
                            sorted(expected["centers"][typ]), where + "/model_centers/" + typ)
        else:
            check.tree(got["model"]["fit_score_by_type_report"], {typ: {','.join(map(str, s)): v for s, v in risks[typ].items()} for typ in TYPES}, where + "/risk_scores")
        for role, margin, cal, ev, keep in (("inner", compiled, "inner_calibration", "selection", False),
                                          ("final", finalm, "final_calibration", "evaluation", True)):
            reconstructed = evaluate(expected, margin, case["roles"][cal], case["roles"][ev], fixture, keep)
            check.tree(got[role], reconstructed, where + "/" + role)
            if role == "final":
                summary[arm] = {"utility": str(reconstructed["mean_utility"]), "q": str(reconstructed["q"]),
                                "bad_retained_reports": reconstructed["overall"]["bad_retained_reports"]}
    return {"case": prefix, "candidate_count": len(candidates), "whitened_tie_count": len(whiteties), "arms": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, help="Existing saved result filename in this directory")
    parser.add_argument("--output-prefix", required=True, help="New independent_verification* filename prefix")
    args = parser.parse_args()
    result_path = HERE / args.result
    if not result_path.is_file() or result_path.parent.resolve() != HERE:
        raise SystemExit("Existing saved result in the owned directory is required before any panel calculation")
    if not args.output_prefix.startswith("independent_verification") or Path(args.output_prefix).name != args.output_prefix:
        raise SystemExit("Output prefix must stay within independent_verification* ownership")
    outputs = [HERE / (args.output_prefix + suffix) for suffix in (".json", ".md")]
    if any(p.exists() for p in outputs):
        raise SystemExit("Refusing to overwrite an existing verification")
    start = time.monotonic()
    saved = json.loads(result_path.read_text(encoding="utf-8-sig"))
    if saved.get("status") != "complete" or saved.get("version") not in ("initial", "query_conditional"):
        raise SystemExit("Completed registered version required")
    fixture_path = HERE / "fixture.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
    check = Check()
    check.equal(saved["source_sha256"]["fixture.json"], digest(fixture_path), "fixture_hash")
    check.equal(saved["source_sha256"]["registration.json"], digest(HERE / "registration.json"), "registration_hash")
    check.equal([c["case"] for c in saved["cases"]], [c["name"] for c in fixture["cases"]], "complete_case_order")
    summaries = [verify_case(got, case, fixture, saved["version"], check) for got, case in zip(saved["cases"], fixture["cases"])]
    status = "pass" if not check.failures else "fail"
    receipt = {"schema": "virtualst.n3_method_revision.independent_verification.v1", "status": status,
               "completed_at_utc": datetime.now(timezone.utc).isoformat(), "version": saved["version"],
               "source": {"result": result_path.name, "result_sha256": digest(result_path),
                          "fixture_sha256": digest(fixture_path), "verifier_sha256": digest(__file__)},
               "exact_fields_compared": check.fields, "failures": check.failures, "cases": summaries,
               "verification_wall_seconds": time.monotonic() - start,
               "independence": "Standard-library Fraction implementation; runner and kernel neither imported nor executed. Attack subsets and Boolean-box vertices enumerated independently. Saved scientific result required before panel calculation.",
               "limitations": "Arithmetic and saved-result verification only; not new scientific execution, new data, patient validation, novelty or coverage evidence."}
    outputs[0].write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    lines = ["# D056 independent saved-result verification", "", f"Status: {status}. Version: {saved['version']}.",
             f"Exact fields compared: {check.fields}. Discrepancies: {len(check.failures)}.", "",
             receipt["independence"], "", receipt["limitations"], "", f"Result SHA256: {digest(result_path)}", ""]
    lines += [f"- {c['case']}: {c['candidate_count']} candidate models, {c['whitened_tie_count']} whitened optima, all nine arms checked." for c in summaries]
    if check.failures:
        lines += ["", "Discrepancies are preserved in the paired JSON receipt."]
    outputs[1].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "fields": check.fields, "discrepancies": len(check.failures), "receipt": outputs[0].name}))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
