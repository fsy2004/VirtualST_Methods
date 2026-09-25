"""D056 frozen artificial panel runner. Never imports or reads real patient data.

The two scientific commands are intentionally separate. Importing this module
or calling its pure helpers does not open the fixture or start an experiment.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction as F
from itertools import combinations, product
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Mapping, Sequence

from mode_kernel import (ModeSystem, REPORTS, calibration_score, deploy,
                         report_score, split_quantile, strict_bad_count)


HERE = Path(__file__).resolve().parent
EXPECTED_REGISTRATION_SHA256 = "676e3083750a4587218b0f97fbf56c7693a06d318b25676184eed2cd8a2f64fc"
EXPECTED_FIXTURE_SHA256 = "798c84ba84ac52b830c02631f08e1e9700b4af3d36c4df9804eee6d304bebe8d"
ARMS = (
    "single_center_mean", "raw_kmeans", "query_projected_kmeans_identity_operator",
    "whitened_query_kmeans", "kmedoids", "direct_utility_erm",
    "report_coherent_erm", "fit_report_risk_lookup", "full_support_K4_reference",
)
CASES = ("homogeneous_null", "balanced_topology", "selection_type_omission",
         "changed_margin_contract")
VERSIONS = {"--run-initial": "initial", "--run-query-conditional": "query_conditional"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def fraction(value: int | F, name: str = "number") -> F:
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError(f"{name} must be exact integer/rational")
    return F(value)


def serial(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, float):
        if value == math.inf:
            return "inf"
        if not math.isfinite(value):
            raise ValueError("nonfinite result other than the quantile infinity")
        return value
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def json_bytes(document: dict) -> bytes:
    return (json.dumps(serial(document), sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def exclusive_json(path: Path, document: dict, max_bytes: int = 8388608) -> int:
    raw = json_bytes(document)
    if len(raw) > max_bytes:
        raise RuntimeError("evidence output byte ceiling exceeded before write")
    with path.open("xb") as stream:
        stream.write(raw)
    return len(raw)


def rss_bytes() -> int:
    """Current Windows working set via stdlib, with failure closed."""
    if sys.platform != "win32":
        raise RuntimeError("RSS guard requires Windows process accounting")
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    get_current = ctypes.windll.kernel32.GetCurrentProcess
    get_current.argtypes = []
    get_current.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    if not get_memory(get_current(), ctypes.byref(counters), counters.cb):
        raise RuntimeError(f"GetProcessMemoryInfo failed: {ctypes.get_last_error()}")
    return int(counters.WorkingSetSize)


@dataclass
class Guard:
    wall_start: float
    cpu_start: float
    prior_wall: float
    prior_cpu: float
    rss_limit: int
    wall_limit: int
    cpu_limit: int
    peak_rss: int = 0

    def check(self) -> None:
        self.peak_rss = max(self.peak_rss, rss_bytes())
        if self.peak_rss > self.rss_limit:
            raise RuntimeError("registered RSS ceiling exceeded")
        if self.prior_wall + self.wall_seconds() > self.wall_limit:
            raise RuntimeError("registered cumulative scientific wall ceiling exceeded")
        if self.prior_cpu + self.cpu_seconds() > self.cpu_limit:
            raise RuntimeError("registered cumulative scientific CPU ceiling exceeded")

    def wall_seconds(self) -> float:
        return time.perf_counter() - self.wall_start

    def cpu_seconds(self) -> float:
        return time.process_time() - self.cpu_start


def validate_fixture(registration: dict, fixture: dict) -> None:
    if registration.get("decision") != "D056" or tuple(registration.get("arms", ())) != ARMS:
        raise ValueError("registered decision/arms mismatch")
    if fixture.get("schema") != "virtualst.n3_method_revision_fixture.v1" or fixture.get("artificial_only") is not True:
        raise ValueError("fixture is not the registered artificial schema")
    if fixture.get("K") != 3 or fixture.get("eta") != "1/3" or fixture.get("alpha") != "1/20":
        raise ValueError("registered K/eta/alpha mismatch")
    if tuple(tuple(r) for r in fixture.get("report_family", ())) != REPORTS:
        raise ValueError("complete seven-report family changed")
    if tuple(c.get("name") for c in fixture.get("cases", ())) != CASES:
        raise ValueError("case list/order changed")
    if fixture.get("query_utilities") != [1, 1, 1] or fixture.get("budget") != 4:
        raise ValueError("query utility or support budget changed")
    if fixture.get("query_supports") != [["reference", "target0"],
                                           ["reference", "target1"],
                                           ["reference", "target2"]]:
        raise ValueError("physical support assignment changed")
    if fixture.get("atom_costs") != {"reference": 1, "target0": 1,
                                     "target1": 1, "target2": 1}:
        raise ValueError("physical costs changed")
    ids = set()
    role_names = ("fit", "inner_calibration", "selection", "final_calibration", "evaluation")
    for case in fixture["cases"]:
        fit_margin = tuple(case.get("fit_margins", ()))
        final_margin = tuple(case.get("final_margins", ()))
        if fit_margin != (1, 1, 1) or final_margin != ((4, 1, 1) if case["name"] == CASES[3] else (1, 1, 1)):
            raise ValueError("case margin contract changed")
        if tuple(case.get("roles", ())) != role_names:
            raise ValueError("case roles/order changed")
        for role, rows in case["roles"].items():
            if not rows:
                raise ValueError("empty role")
            for row in rows:
                if set(row) != {"id", "type", "atom", "error"}:
                    raise ValueError("unexpected fixture record fields")
                if not isinstance(row["id"], str) or row["id"] in ids or not row["id"].startswith(case["name"] + ":" + role + ":"):
                    raise ValueError("duplicate/misbound artificial role ID")
                ids.add(row["id"])
                if row["type"] not in ("A", "B") or type(row["atom"]) is not int or row["atom"] not in range(4):
                    raise ValueError("invalid type/atom")
                if len(row["error"]) != 3 or any(type(x) is not int for x in row["error"]):
                    raise ValueError("nonexact artificial error")
        for typ in ("A", "B"):
            fit_atoms = [r["atom"] for r in case["roles"]["fit"] if r["type"] == typ]
            if sorted(fit_atoms) != [0, 1, 2, 3]:
                raise ValueError("fit must have four unique atoms per type")


def fit_rows(case: dict, typ: str) -> dict[int, tuple[F, F, F]]:
    return {r["atom"]: tuple(map(F, r["error"])) for r in case["roles"]["fit"] if r["type"] == typ}


def dot(a: Sequence[F], b: Sequence[F]) -> F:
    return sum((x * y for x, y in zip(a, b)), F(0))


def sqdist(a: Sequence[F], b: Sequence[F]) -> F:
    return sum(((x - y) ** 2 for x, y in zip(a, b)), F(0))


def mean(vectors: Sequence[Sequence[F]]) -> tuple[F, F, F]:
    if not vectors:
        raise ValueError("empty center cluster")
    return tuple(sum((v[j] for v in vectors), F(0)) / len(vectors) for j in range(3))


def partitions(rows: dict[int, tuple[F, F, F]]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    if len(set(rows.values())) == 1:
        return (((0, 1, 2, 3),),)
    return tuple(tuple(sorted(((a, b), *((j,) for j in range(4) if j not in (a, b)))))
                 for a, b in combinations(range(4), 2))


def centers_for(rows: dict[int, tuple[F, F, F]], clusters: tuple[tuple[int, ...], ...]) -> tuple[tuple[F, F, F], ...]:
    return tuple(mean(tuple(rows[atom] for atom in cluster)) for cluster in clusters)


def cluster_sse(rows: dict[int, tuple[F, F, F]], clusters: tuple[tuple[int, ...], ...],
                matrix: tuple[tuple[F, F, F], ...] | None = None) -> F:
    value = F(0)
    for cluster in clusters:
        center = mean(tuple(rows[atom] for atom in cluster))
        for atom in cluster:
            delta = tuple(rows[atom][j] - center[j] for j in range(3))
            value += sqdist(rows[atom], center) if matrix is None else dot(delta, tuple(dot(matrix[i], delta) for i in range(3)))
    return value


def inverse3(matrix: tuple[tuple[F, F, F], ...]) -> tuple[tuple[F, F, F], ...]:
    """Exact Gauss-Jordan inverse, strictly rejecting singular covariance."""
    work = [[*matrix[i], *tuple(F(int(i == j)) for j in range(3))] for i in range(3)]
    for col in range(3):
        pivot = next((row for row in range(col, 3) if work[row][col]), None)
        if pivot is None:
            raise ValueError("nonhomogeneous fit covariance is singular")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for row in range(3):
            if row != col:
                amount = work[row][col]
                work[row] = [work[row][j] - amount * work[col][j] for j in range(6)]
    return tuple(tuple(work[i][3:]) for i in range(3))


def fit_covariance_inverse(rows: dict[int, tuple[F, F, F]]) -> tuple[tuple[F, F, F], ...] | None:
    if len(set(rows.values())) == 1:
        return None
    vectors = tuple(rows[i] for i in range(4))
    center = mean(vectors)
    covariance = tuple(tuple(sum(((v[i] - center[i]) * (v[j] - center[j])
                                   for v in vectors), F(0)) / 4 for j in range(3))
                       for i in range(3))
    inverse = inverse3(covariance)
    for i in range(3):
        for j in range(3):
            if sum((covariance[i][k] * inverse[k][j] for k in range(3)), F(0)) != int(i == j):
                raise ArithmeticError("exact covariance inverse verification failed")
    return inverse


def coherence(rows: dict[int, tuple[F, F, F]], clusters: tuple[tuple[int, ...], ...],
              margins: tuple[F, F, F]) -> bool:
    """Fit-only unanimous Boolean-box report-state constraint."""
    for cluster in clusters:
        masks = [frozenset(j for j in range(3) if rows[atom][j] >= margins[j])
                 for atom in cluster]
        for report in REPORTS:
            need = strict_bad_count(report)
            counts = [len(mask.intersection(report)) for mask in masks]
            if all(value < need for value in counts):
                if len(set().union(*masks).intersection(report)) >= need:
                    return False
            elif all(value >= need for value in counts):
                if len(set.intersection(*(set(mask) for mask in masks)).intersection(report)) < need:
                    return False
    return True


@dataclass(frozen=True)
class Model:
    kind: str  # "mode" or "risk"
    identity: str
    centers: dict[str, tuple[tuple[F, F, F], ...]] | None = None
    risk_scores: dict[str, dict[tuple[int, ...], F]] | None = None


def mode_model(identity: str, center_map: dict[str, tuple[tuple[F, F, F], ...]]) -> Model:
    if set(center_map) != {"A", "B"}:
        raise ValueError("both visible types need frozen centers")
    return Model("mode", identity, center_map)


def risk_model(case: dict, margins: tuple[F, F, F]) -> Model:
    scores = {}
    for typ in ("A", "B"):
        rows = [r for r in case["roles"]["fit"] if r["type"] == typ]
        values = {}
        for report in REPORTS:
            bad_count = sum(sum(F(row["error"][j]) >= margins[j] for j in report)
                            >= strict_bad_count(report) for row in rows)
            values[report] = F(1) - F(bad_count, len(rows))
        scores[typ] = values
    return Model("risk", "fit_report_risk_lookup", None, scores)


def model_scores(model: Model, margins: tuple[F, F, F]) -> dict[str, dict[tuple[int, ...], F]]:
    if model.kind == "risk":
        assert model.risk_scores is not None
        return model.risk_scores
    assert model.centers is not None
    return {typ: {report: report_score(ModeSystem(centers, margins), report)
                  for report in REPORTS}
            for typ, centers in model.centers.items()}


def actual_bad(error: Sequence[int | F], report: tuple[int, ...],
               margins: tuple[F, F, F]) -> bool:
    return sum(F(error[j]) >= margins[j] for j in report) >= strict_bad_count(report)


def t_from_scores(error: Sequence[int | F],
                  scores: dict[tuple[int, ...], F],
                  margins: tuple[F, F, F]) -> F:
    return max((scores[report] for report in REPORTS if actual_bad(error, report, margins)),
               default=F(0))


def choose_from_scores(scores: dict[tuple[int, ...], F], q: F | float,
                       fixture: dict):
    options = []
    supports = fixture["query_supports"]
    costs = fixture["atom_costs"]
    for report in REPORTS:
        atoms = set().union(*(supports[j] for j in report))
        cost = sum((F(costs[atom]) for atom in atoms), F(0))
        if cost <= fixture["budget"] and scores[report] > q:
            utility = sum((F(fixture["query_utilities"][j]) for j in report), F(0))
            options.append((-utility, cost, report, scores[report]))
    return min(options) if options else None


def score_role(model: Model, margins: tuple[F, F, F],
               calibration: list[dict], evaluation: list[dict],
               fixture: dict, *, keep_records: bool) -> dict:
    scores = model_scores(model, margins)
    cal_rows = []
    for row in calibration:
        score = t_from_scores(row["error"], scores[row["type"]], margins)
        if model.kind == "mode":
            assert model.centers is not None
            direct = calibration_score(ModeSystem(model.centers[row["type"]], margins), row["error"])
            if direct != score:
                raise ArithmeticError("complete-family calibration T disagrees with exact kernel")
        cal_rows.append({"id": row["id"], "type": row["type"], "T": score})
    q = split_quantile(tuple(item["T"] for item in cal_rows), F(1, 20))
    eval_rows = []
    total_utility = F(0)
    for row in evaluation:
        typ = row["type"]
        choice = choose_from_scores(scores[typ], q, fixture)
        if model.kind == "mode":
            assert model.centers is not None
            native = deploy(ModeSystem(model.centers[typ], margins), q,
                            fixture["query_supports"], fixture["atom_costs"],
                            fixture["budget"], fixture["query_utilities"])
            if native.report != (None if choice is None else choice[2]):
                raise ArithmeticError("deployment differs from exact kernel")
        report = None if choice is None else choice[2]
        correct = 0 if report is None else sum(F(row["error"][j]) < margins[j] for j in report)
        wrong = 0 if report is None else len(report) - correct
        bad = None if report is None else actual_bad(row["error"], report, margins)
        utility = F(0) if report is None or bad else F(len(report), 3)
        total_utility += utility
        eval_rows.append({"id": row["id"], "type": typ, "atom": row["atom"],
                          "report": report, "J": None if choice is None else choice[3],
                          "union_cost": F(0) if choice is None else choice[1],
                          "utility": utility, "actual_bad_report": bad,
                          "correct_claims": correct, "wrong_claims": wrong,
                          "all_family_bad_report_count": sum(actual_bad(row["error"], r, margins) for r in REPORTS)})
    payload = {"q": q, "mean_utility": total_utility / len(evaluation),
               "calibration_n": len(calibration), "evaluation_n": len(evaluation)}
    if keep_records:
        by_type = {}
        for typ in ("A", "B"):
            rows = [r for r in eval_rows if r["type"] == typ]
            by_type[typ] = aggregate_rows(rows)
        payload.update({"per_type_J": {typ: {",".join(map(str, report)): value
                                              for report, value in scores[typ].items()}
                                      for typ in ("A", "B")},
                        "calibration_T": cal_rows, "evaluation": eval_rows,
                        "overall": aggregate_rows(eval_rows), "by_type": by_type})
    return payload


def aggregate_rows(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0, "mean_utility": None}
    retained = [r for r in rows if r["report"] is not None]
    return {"n": n, "retained_n": len(retained),
            "retention": F(len(retained), n),
            "mean_utility": sum((r["utility"] for r in rows), F(0)) / n,
            "correct_claims": sum(r["correct_claims"] for r in rows),
            "wrong_claims": sum(r["wrong_claims"] for r in rows),
            "bad_retained_reports": sum(r["actual_bad_report"] is True for r in rows),
            "bad_retained_fraction": F(sum(r["actual_bad_report"] is True for r in rows), len(retained)) if retained else None,
            "all_family_bad_report_count": sum(r["all_family_bad_report_count"] for r in rows),
            "all_family_requested_reports": 7 * n,
            "total_union_cost": sum((r["union_cost"] for r in rows), F(0))}


def model_record(model: Model) -> dict:
    if model.kind == "mode":
        assert model.centers is not None
        return {"kind": "mode", "identity": model.identity, "centers": model.centers}
    assert model.risk_scores is not None
    return {"kind": "risk", "identity": model.identity,
            "fit_score_by_type_report": {typ: {",".join(map(str, r)): x for r, x in scores.items()}
                                         for typ, scores in model.risk_scores.items()}}


def partition_id(clusters: tuple[tuple[int, ...], ...]) -> str:
    if len(clusters) == 1:
        return "homogeneous"
    merged = [group for group in clusters if len(group) == 2]
    if len(merged) != 1:
        raise ValueError("noncanonical K3 partition")
    # Lexicographic tie order is the merged pair, not the sorted cluster list.
    return "merge" + "".join(map(str, merged[0]))


def medoid_options(rows: dict[int, tuple[F, F, F]]) -> tuple[tuple[int, ...], ...]:
    if len(set(rows.values())) == 1:
        return ((0,),)
    return tuple(combinations(range(4), 3))


def medoid_sse(rows: dict[int, tuple[F, F, F]], medoids: tuple[int, ...]) -> F:
    return sum((min(sqdist(row, rows[j]) for j in medoids) for row in rows.values()), F(0))


def run_case(case: dict, fixture: dict, version: str, guard: Guard) -> dict:
    name = case["name"]
    fit_margins = tuple(map(F, case["fit_margins"]))
    final_margins = tuple(map(F, case["final_margins"]))
    compiled_margins = fit_margins if version == "initial" else final_margins
    fit = {typ: fit_rows(case, typ) for typ in ("A", "B")}
    choices = {typ: partitions(fit[typ]) for typ in ("A", "B")}
    inverse = {typ: fit_covariance_inverse(fit[typ]) for typ in ("A", "B")}
    candidate_models: dict[str, Model] = {}
    candidates = []
    for part_a, part_b in product(choices["A"], choices["B"]):
        guard.check()
        identity = "A:" + partition_id(part_a) + "|B:" + partition_id(part_b)
        model = mode_model(identity, {"A": centers_for(fit["A"], part_a),
                                      "B": centers_for(fit["B"], part_b)})
        candidate_models[identity] = model
        sse = cluster_sse(fit["A"], part_a) + cluster_sse(fit["B"], part_b)
        white = (cluster_sse(fit["A"], part_a, inverse["A"]) +
                 cluster_sse(fit["B"], part_b, inverse["B"]))
        fit_coherent = coherence(fit["A"], part_a, compiled_margins) and coherence(fit["B"], part_b, compiled_margins)
        inner = score_role(model, compiled_margins,
                           case["roles"]["inner_calibration"],
                           case["roles"]["selection"], fixture,
                           keep_records=False)
        candidates.append({"identity": identity, "partition_A": part_a,
                           "partition_B": part_b, "centers": model.centers,
                           "fit_sse": sse, "whitened_fit_sse": white,
                           "fit_box_coherent": fit_coherent,
                           "inner_q": inner["q"],
                           "inner_mean_utility": inner["mean_utility"],
                           "inner_calibration_n": inner["calibration_n"],
                           "selection_n": inner["evaluation_n"]})
    if len(candidates) != (1 if all(len(choices[t]) == 1 for t in ("A", "B")) else 36):
        raise ArithmeticError("candidate count differs from frozen 36-family/degenerate null")
    by_id = {row["identity"]: row for row in candidates}
    raw_sse = min(row["fit_sse"] for row in candidates)
    raw_ties = sorted(row["identity"] for row in candidates if row["fit_sse"] == raw_sse)
    white_sse = min(row["whitened_fit_sse"] for row in candidates)
    white_ties = sorted(row["identity"] for row in candidates if row["whitened_fit_sse"] == white_sse)
    direct_choice = min(candidates, key=lambda row: (-row["inner_mean_utility"], row["fit_sse"], row["identity"]))
    coherent_candidates = [row for row in candidates if row["fit_box_coherent"]]
    coherent_choice = (min(coherent_candidates,
                           key=lambda row: (-row["inner_mean_utility"], row["fit_sse"], row["identity"]))
                       if coherent_candidates else None)
    medoid_candidates = []
    for med_a, med_b in product(medoid_options(fit["A"]), medoid_options(fit["B"])):
        guard.check()
        identity = "A:" + "".join(map(str, med_a)) + "|B:" + "".join(map(str, med_b))
        model = mode_model(identity, {"A": tuple(fit["A"][j] for j in med_a),
                                      "B": tuple(fit["B"][j] for j in med_b)})
        medoid_candidates.append((medoid_sse(fit["A"], med_a) + medoid_sse(fit["B"], med_b),
                                  identity, model))
    best_medoid_sse = min(item[0] for item in medoid_candidates)
    medoid_ties = sorted(item[1] for item in medoid_candidates if item[0] == best_medoid_sse)
    selected_medoid = min(medoid_candidates, key=lambda item: (item[0], item[1]))[2]
    full_support = mode_model("fit_atom_centers_K4", {
        typ: tuple(dict.fromkeys(fit[typ][j] for j in range(4))) for typ in ("A", "B")})
    single = mode_model("fit_type_means_K1", {
        typ: (mean(tuple(fit[typ][j] for j in range(4))),) for typ in ("A", "B")})
    raw_model = candidate_models[raw_ties[0]]
    white_model = candidate_models[white_ties[0]]
    risk = risk_model(case, compiled_margins)
    arms: dict[str, Model | None] = {
        "single_center_mean": single,
        "raw_kmeans": raw_model,
        "query_projected_kmeans_identity_operator": raw_model,
        "whitened_query_kmeans": white_model,
        "kmedoids": selected_medoid,
        "direct_utility_erm": candidate_models[direct_choice["identity"]],
        "report_coherent_erm": None if coherent_choice is None else candidate_models[coherent_choice["identity"]],
        "fit_report_risk_lookup": risk,
        "full_support_K4_reference": full_support,
    }
    outputs = {}
    for arm in ARMS:
        guard.check()
        model = arms[arm]
        if model is None:
            outputs[arm] = {"status": "infeasible_fit_box_constraint",
                            "feasible_candidates": 0}
            continue
        inner = score_role(model, compiled_margins,
                           case["roles"]["inner_calibration"],
                           case["roles"]["selection"], fixture, keep_records=False)
        final = score_role(model, final_margins,
                           case["roles"]["final_calibration"],
                           case["roles"]["evaluation"], fixture, keep_records=True)
        outputs[arm] = {"status": "complete", "model": model_record(model),
                        "inner": inner, "final": final}
    # Evaluation-best tie is reported only as an oracle diagnostic. The
    # deployable whitened arm above always takes the canonical fit tie.
    whitened_oracle = []
    for identity in white_ties:
        guard.check()
        model = candidate_models[identity]
        diagnostic = score_role(model, final_margins,
                                case["roles"]["final_calibration"],
                                case["roles"]["evaluation"], fixture,
                                keep_records=False)
        whitened_oracle.append({"identity": identity,
                                "final_q": diagnostic["q"],
                                "final_mean_utility": diagnostic["mean_utility"]})
    return {"case": name, "version": version,
            "fit_margins": fit_margins, "compiled_margins": compiled_margins,
            "final_margins": final_margins,
            "candidate_count": len(candidates), "candidates": candidates,
            "selection": {
                "raw_kmeans": {"selected": raw_ties[0], "fit_sse": raw_sse,
                               "all_fit_ties": raw_ties},
                "query_projected_kmeans_identity_operator": {
                    "selected": raw_ties[0], "identity_operator_equals_raw": True},
                "whitened_query_kmeans": {"selected": white_ties[0],
                                            "fit_sse": white_sse,
                                            "all_fit_ties": white_ties,
                                            "evaluation_best_tie_oracle_not_deployable": whitened_oracle},
                "kmedoids": {"selected": selected_medoid.identity,
                             "fit_sse": best_medoid_sse, "all_fit_ties": medoid_ties,
                             "all_candidate_fit_sse": [
                                 {"identity": ident, "fit_sse": sse}
                                 for sse, ident, _ in medoid_candidates]},
                "direct_utility_erm": {"selected": direct_choice["identity"],
                                       "feasible_candidates": len(candidates)},
                "report_coherent_erm": {"selected": None if coherent_choice is None else coherent_choice["identity"],
                                        "feasible_candidates": len(coherent_candidates)}},
            "arms": outputs,
            "role_counts": {role: len(rows) for role, rows in case["roles"].items()},
            "artificial_role_warning": fixture["role_warning"]}


def offline_check() -> dict:
    """Tiny fabricated helper checks; does not open registration or fixture."""
    rows = {0: (F(2), F(-2), F(-2)), 1: (F(-2), F(2), F(-2)),
            2: (F(-2), F(-2), F(2)), 3: (F(-5), F(-5), F(-5))}
    assert [partition_id(p) for p in partitions(rows)] == [
        "merge01", "merge02", "merge03", "merge12", "merge13", "merge23"]
    assert fit_covariance_inverse(rows) is not None
    assert not coherence(rows, ((0, 1), (2,), (3,)), (F(1), F(1), F(1)))
    assert coherence(rows, ((0, 3), (1,), (2,)), (F(1), F(1), F(1)))
    test_fixture = {"query_supports": [["R", "A"], ["R", "B"], ["R", "C"]],
                    "atom_costs": {"R": 1, "A": 1, "B": 1, "C": 1},
                    "query_utilities": [1, 1, 1], "budget": 4}
    toy = mode_model("toy", {"A": ((F(0), F(0), F(0)),),
                             "B": ((F(0), F(0), F(0)),)})
    cal = [{"id": f"c{j}", "type": "A", "atom": 0, "error": [0, 0, 0]}
           for j in range(19)]
    evaluation = [{"id": "e", "type": "A", "atom": 0, "error": [1, 0, 0]}]
    result = score_role(toy, (F(1), F(1), F(1)), cal, evaluation,
                        test_fixture, keep_records=True)
    assert result["q"] == 0 and result["evaluation"][0]["report"] == (0, 1, 2)
    assert result["mean_utility"] == 1
    assert result["overall"]["wrong_claims"] == 1
    assert result["overall"]["bad_retained_reports"] == 0
    resident = rss_bytes()
    assert 0 < resident < 1073741824
    return {"status": "pass", "checks": 11, "rss_guard_probe_bytes": resident,
            "scope": "fabricated_helper_behavior_only",
            "scientific_flags_executed": False}


def source_bindings() -> dict:
    paths = {"registration.json": HERE / "registration.json",
             "fixture.json": HERE / "fixture.json",
             "mode_kernel.py": HERE / "mode_kernel.py",
             "run_revision.py": Path(__file__).resolve()}
    hashes = {name: sha256(path) for name, path in paths.items()}
    if hashes["registration.json"] != EXPECTED_REGISTRATION_SHA256:
        raise RuntimeError("frozen registration hash changed")
    if hashes["fixture.json"] != EXPECTED_FIXTURE_SHA256:
        raise RuntimeError("frozen artificial fixture hash changed")
    return hashes


def run_scientific(version: str) -> None:
    if version not in ("initial", "query_conditional"):
        raise ValueError("invalid scientific version")
    start_path = HERE / f"run_{version}_start.json"
    result_path = HERE / f"run_{version}_result.json"
    failure_path = HERE / f"run_{version}_failure.json"
    if any(path.exists() for path in (start_path, result_path, failure_path)):
        raise RuntimeError("this scientific version already started or ended; no rerun/overwrite")
    hashes = source_bindings()
    previous = None
    trigger_hash = None
    if version == "query_conditional":
        prior_path = HERE / "run_initial_result.json"
        if not prior_path.is_file() or (HERE / "run_initial_failure.json").exists():
            raise RuntimeError("query-conditional version requires a completed initial result")
        previous = json.loads(prior_path.read_text(encoding="utf-8"))
        if previous.get("status") != "complete" or previous.get("source_sha256", {}).get("fixture.json") != hashes["fixture.json"]:
            raise RuntimeError("initial result is incomplete or source-mismatched")
        trigger_path = HERE / "query_conditional_trigger.json"
        if not trigger_path.is_file():
            raise RuntimeError("root's explicit query-conditional trigger receipt is absent")
        trigger = json.loads(trigger_path.read_text(encoding="utf-8"))
        if trigger != {"authorized_by": "root",
                       "trigger": "query_contract_conditioned_compilation",
                       "initial_result_sha256": sha256(prior_path)}:
            raise RuntimeError("query-conditional trigger receipt does not bind completed initial result")
        trigger_hash = sha256(trigger_path)
    previous_resources = {} if previous is None else previous["resources"]
    prior_wall = float(previous_resources.get("scientific_wall_seconds", 0))
    prior_cpu = float(previous_resources.get("scientific_cpu_seconds", 0))
    if prior_wall >= 300 or prior_cpu >= 120:
        raise RuntimeError("cumulative resource ceiling already reached")
    known_outputs = [HERE / f"run_{v}_{kind}.json"
                     for v in ("initial", "query_conditional")
                     for kind in ("start", "result", "failure")]
    prior_evidence_bytes = sum(path.stat().st_size for path in known_outputs if path.exists())
    if prior_evidence_bytes >= 8388608:
        raise RuntimeError("registered cumulative evidence ceiling already reached")

    started_utc = utc()
    start = {"decision": "D056", "version": version, "status": "started",
             "started_utc": started_utc, "monotonic_ns": time.monotonic_ns(),
             "source_sha256": hashes, "query_conditional_trigger_sha256": trigger_hash,
             "previous_scientific_wall_seconds": prior_wall,
             "previous_scientific_cpu_seconds": prior_cpu,
             "previous_evidence_bytes": prior_evidence_bytes,
             "no_auto_retry_or_revision": True}
    start_size = exclusive_json(start_path, start, 8388608 - prior_evidence_bytes)
    guard = Guard(time.perf_counter(), time.process_time(), prior_wall, prior_cpu,
                  1073741824, 300, 120)
    completed_cases = []
    try:
        guard.check()
        registration = json.loads((HERE / "registration.json").read_text(encoding="utf-8"))
        fixture = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
        if registration.get("fixture_sha256") != hashes["fixture.json"]:
            raise ValueError("fixture does not match registration")
        limits = registration.get("limits", {})
        if (limits.get("total_scientific_cpu_seconds") != 120 or
            limits.get("total_scientific_wall_seconds") != 300 or
            limits.get("rss_bytes") != 1073741824 or
            limits.get("evidence_bytes") != 8388608 or
            limits.get("versions_max") != 2):
            raise ValueError("runner resource constants differ from registration")
        validate_fixture(registration, fixture)
        for case in fixture["cases"]:
            guard.check()
            completed_cases.append(run_case(case, fixture, version, guard))
        guard.check()
        result = {"decision": "D056", "version": version, "status": "complete",
                  "source_sha256": hashes, "started_utc": started_utc,
                  "completed_utc": utc(), "query_conditional_trigger_sha256": trigger_hash,
                  "resources": {"scientific_wall_seconds": guard.wall_seconds(),
                                "scientific_cpu_seconds": guard.cpu_seconds(),
                                "prior_scientific_wall_seconds": prior_wall,
                                "prior_scientific_cpu_seconds": prior_cpu,
                                "peak_observed_rss_bytes": guard.peak_rss},
                  "cases": completed_cases,
                  "interpretation": "Deterministic artificial method comparison only; no independent patients, empirical coverage, novelty, or real-data efficacy."}
        raw = json_bytes(result)
        if prior_evidence_bytes + start_size + len(raw) > 8388608:
            raise RuntimeError("cumulative evidence output ceiling exceeded")
        guard.check()
        exclusive_json(result_path, result, 8388608 - prior_evidence_bytes - start_size)
        print(json.dumps({"status": "complete", "version": version,
                          "result": result_path.name, "result_sha256": sha256(result_path),
                          "cases": len(completed_cases)}, sort_keys=True))
    except BaseException as exc:
        failure = {"decision": "D056", "version": version, "status": "failed",
                   "source_sha256": hashes, "started_utc": started_utc,
                   "failed_utc": utc(), "error_type": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc(limit=8),
                   "resources": {"scientific_wall_seconds": guard.wall_seconds(),
                                 "scientific_cpu_seconds": guard.cpu_seconds(),
                                 "prior_scientific_wall_seconds": prior_wall,
                                 "prior_scientific_cpu_seconds": prior_cpu,
                                 "peak_observed_rss_bytes": guard.peak_rss},
                   "completed_partial_cases": completed_cases,
                   "no_automatic_retry": True}
        remaining = 8388608 - prior_evidence_bytes - start_size
        try:
            exclusive_json(failure_path, failure, remaining)
        except Exception:
            exclusive_json(failure_path, {"decision": "D056", "version": version,
                                          "status": "failed", "error_type": type(exc).__name__,
                                          "error": str(exc), "completed_case_names": [c["case"] for c in completed_cases],
                                          "partial_payload_exceeded_evidence_limit": True,
                                          "no_automatic_retry": True}, remaining)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--offline-check", action="store_true")
    action.add_argument("--run-initial", action="store_true")
    action.add_argument("--run-query-conditional", action="store_true")
    args = parser.parse_args(argv)
    if args.offline_check:
        print(json.dumps(offline_check(), sort_keys=True))
    else:
        run_scientific("initial" if args.run_initial else "query_conditional")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
