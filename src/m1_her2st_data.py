"""Prospective count/truth interface; values open only with a frozen card.

Unavailable rows/genes remain NaN. Evaluation library totals define measured
truth only and never enter image features. Sources are unchanged.
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from src.m1_her2st_encoder import ROOT, PIN, digest

PANEL = ("CD3D", "TRAC", "CD3E", "CD8A")


def count_paths():
    inputs = json.loads((ROOT / "manifests/her2st_cohort_inputs_20260930_v001.json").read_text())
    out = {x["section"]: ROOT / x["local_path"] for x in inputs["acquired_files"] if x["kind"] == "native_count"}
    out["B1"] = ROOT / f"data/HER2ST/{PIN}/B1/B1.tsv.gz"
    return out


def read_truth(section, spot_ids, *, frozen_card):
    card_path = Path(frozen_card)
    card = json.loads(card_path.read_text())
    if card.get("status") != "FROZEN_BEFORE_RNA" or section not in card["sections"]:
        raise ValueError("prospective card or section missing")
    path = count_paths()[section]
    if digest(path) != card["count_sha256"][section]:
        raise ValueError("RNA source identity mismatch")
    index = {s: i for i, s in enumerate(spot_ids)}
    if len(index) != len(spot_ids):
        raise ValueError("duplicate selection ID")
    counts = np.full((len(spot_ids), len(PANEL)), np.nan)
    totals = np.full(len(spot_ids), np.nan)
    row_present = np.zeros(len(spot_ids), dtype=bool)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")[1:]
        if len(header) != len(set(header)):
            raise ValueError("duplicate gene headers")
        columns = [header.index(g) if g in header else None for g in PANEL]
        for line in handle:
            ident, payload = line.rstrip("\r\n").split("\t", 1)
            if ident not in index:
                raise ValueError("count ID absent selection")
            i = index[ident]
            if row_present[i]:
                raise ValueError("duplicate count row")
            values = np.fromstring(payload, sep="\t")
            if values.shape != (len(header),) or not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("invalid count values")
            if np.any(values != np.rint(values)):
                raise ValueError("noise-thinning contract requires nonnegative integer native counts")
            totals[i] = values.sum()
            for k, j in enumerate(columns):
                if j is not None:
                    counts[i, k] = values[j]
            row_present[i] = True
    y = np.full_like(counts, np.nan)
    positive = np.isfinite(totals) & (totals > 0)
    y[positive] = np.log1p(10_000 * counts[positive] / totals[positive, None])
    return dict(expression=y, marker_counts=counts, library_totals=totals,
                row_present=row_present, marker_headers=[c is not None for c in columns],
                ordered_gene_count=len(header), source_sha256=digest(path))


def measured_reports(operator, expression, weights):
    """No support renormalization: any needed unavailable value yields NaN."""
    operator, expression, weights = map(np.asarray, (operator, expression, weights))
    out = np.full(len(operator), np.nan)
    for q, a in enumerate(operator):
        needed = a != 0
        channels = weights != 0
        if not np.any(needed) or not np.any(channels):
            continue
        if np.all(np.isfinite(expression[np.ix_(needed, channels)])):
            out[q] = a[needed] @ expression[np.ix_(needed, channels)] @ weights[channels]
    return out


def thinning_repeat_tolerance(training_pairs, *, seed=20260930, repeats=64):
    """Fit-only operational split-count repeat discrepancy, not cell biology.

    Conditional binomial complementary halves approximate molecule sampling
    repeatability at half coverage. Half-vs-half discrepancy is an operational
    sampling sensitivity, without a proven full-depth noise bound, patient
    calibration or biological/clinical margin.
    """
    rng = np.random.default_rng(seed)
    differences, group_scales, group_ms, audit = [], [], [], []
    for ordinal, pair in enumerate(training_pairs):
        if len(pair)==3:
            group,operator,truth=pair
        else:
            operator,truth=pair
            group=f"training_group_{ordinal:03d}"
        record=dict(group=group,requested=repeats,valid=0,zero_half_unavailable=0)
        audit.append(record)
        c = truth["marker_counts"][:, :2]
        total = truth["library_totals"]
        # Fixed-support restriction always applies: an irrelevant zero/low
        # library outside this query must not alter its sampling tolerance.
        use = operator != 0
        if not np.any(use) or not np.all(np.isfinite(c[use])) or not np.all(np.isfinite(total[use])) or np.any(total[use]<=0):
            record["skipped_reason"]="unavailable_fixed_support"
            continue
        c, total, operator = c[use], total[use], operator[use]
        complement = total - c.sum(axis=1)
        if np.any(complement < 0):
            raise ValueError("marker totals exceed whole stored library")
        values = []
        for _ in range(repeats):
            first = rng.binomial(c.astype(np.int64), .5)
            other = rng.binomial(complement.astype(np.int64), .5)
            totals_first = first.sum(axis=1) + other
            totals_second = total - totals_first
            if np.any(totals_first <= 0) or np.any(totals_second <= 0):
                record["zero_half_unavailable"]+=1
                continue
            y1 = np.log1p(10_000 * first / totals_first[:, None]).mean(axis=1)
            y2 = np.log1p(10_000 * (c-first) / totals_second[:, None]).mean(axis=1)
            values.append(float(operator @ (y1-y2)))
        if values:
            record["valid"]=len(values)
            record["quantile_95_abs_discrepancy"]=float(np.quantile(np.abs(values),.95,method="linear"))
            group_scales.append(float(np.quantile(np.abs(values), .95)))
            group_ms.append(float(np.mean(np.square(values))))
            differences.extend(values)
        else:
            record["skipped_reason"]="no_valid_half_allocations"
    if not group_scales:
        raise ValueError("no available fit-only repeat-support report")
    return dict(delta=float(np.median(group_scales)), multiplier_sensitivity=[1,2],
                squared_noise_reference=float(np.mean(group_ms)),
                group_95th_discrepancy=group_scales, repeats=repeats, seed=seed,
                group_allocation_audit=audit,quantile_method="NumPy linear interpolation; median across available groups",
                claim="Operational half-coverage sampling tolerance; no biological threshold or calibration")
