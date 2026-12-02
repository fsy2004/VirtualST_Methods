"""Patient-macro receipts for the dual-foundation-model comparison."""
from __future__ import annotations

from collections import defaultdict
import csv
import json

import numpy as np

from virtualst.eval.v4_metrics import average_records, macro_scores, paired_bootstrap


METRICS = (
    "top50_hvg_pcc", "top250_hvg_pcc", "total_mse", "bias_mse", "within_mse",
    "graph_ssim", "signed_edge_r", "residual_spot_pcc",
)
HEADINGS = ("HVG50 PCC", "HVG250 PCC", "Total MSE", "Bias MSE", "Within MSE",
            "Graph SSIM", "Signed edge r", "Residual spot PCC")
ASSUMPTIONS = {
    "Spot support": "All 67/30,187 aligned STNet records, all filtered in-tissue P08 barcodes, all curated Meylan spots, and A1–D1 registered HER2ST sites for feature extraction.",
    "Physical scaling": "P08 OME metadata checked against the 100 µm Visium lattice. STNet and HER2ST use a 200 µm legacy ST lattice fit. Meylan uses a 100 µm Visium lattice fit in level-zero H&E coordinates.",
    "Image preprocessing": "Concentric square 112/336/560 µm views, subpixel centering, white slide-edge padding, bicubic 224×224 input, checkpoint-specific RGB normalization.",
    "Feature layout": "BF16 forward, raw middle block and terminal normalized sequence. Each FOV/layer stores CLS, the sixteen overlap-area weighted spatial means in raster order and the within-FOV token population SD per channel. FP32 pooling, FP16 output, full channel widths.",
    "S0 control": "Same full-width decoupled Ridge as S1, with both requested Midnight layers from the 112 µm view only.",
    "RNA scale": "Natural log1p(1e4 × count / native whole gene-expression assay library) on positive-depth spots. Zero-library query spots retain predictions and are excluded at score time because the target is undefined. Native coordinate support is provided independently of the predictor. Target RNA and its library appear only in training or scoring.",
    "HVG": "Exact Ensembl IDs after version stripping and summing repeated IDs. Rank genes present in all training assays by patient-balanced mean within-slide logCPM variance. Stable lexical ties. Top 50 nested within 250. Evaluation omits unassayed genes and reports coverage.",
    "Splits": "Five seed-42 patient-permutation folds. Three inner validation donors sampled from outer training with seeds 43–47, for Ridge penalties and MIST epoch count. Outer panel and model are refit on every outer-training donor.",
    "Ridge": "Separate level and within-slide regressions, standardized features and weights equal by patient, then slide, then spot. Inner MSE selects alpha independently from 0.00001/0.0001/0.001/0.01/0.1. Channel-averaged Gram with FP64 slide-level and blocked FP32 accumulation from FP16 within-slide designs.",
    "MIST": "Four layers, width 256, four heads, eight nearest neighbors, dropout 0.1. AdamW 0.001, weight decay 0.01, gradient norm 1, cosine decay over 100 epochs, patience 20 on inner patient-macro HVG250 PCC. BF16 forward and FP32 loss. One donor update per epoch, equal within-donor slide weighting. MSE + 0.5 × gene PCC deficit. Seeds 4201–4205 for tuning, 4301–4305 for outer refits and 4400 for transfer.",
    "S3/S4 morphology": "Full descriptors feed 256 training-only patient-weighted PCs, estimated by two deterministic DCT-initialized subspace iterations. S3 uses centered spot, 6-NN, 18-NN and H&E/physical affinity terms. S4 uses the leading 64 PCs and 6-NN means in the conditional solve.",
    "S3 Bilateral U-stat": "Card 05 visual and gene signed distinct-donor U-statistics, ranks 32 and 24. The visual side adds 128 Pearson-residual SVD scores from exactly 2,048 nonpanel genes detected in at least five fitting donors. Tune visual penalty and gene shrinkage using inner patient-macro HVG250 PCC.",
    "S4 donor context": "Card 13 TabPFN-inspired donor-moment regression. Fit support donors only and select 3/6/12 by H&E similarity at temperature 0.25. Low-pass slope updates are projected onto the connected components of the protected edge graph, so signed changes of S3 on these edges are preserved. Choose the blend on inner patient-macro HVG250 PCC.",
    "S5 PURE": "Card 10 positive-correlation disjoint gene pairs, with q and mu estimated from fitting donors. Choose firm threshold tau in 0/0.5/1/2 by exact single-UMI deletion PURE on inner validation donors. Fit S4 anchor slopes to denoised paired counts using unchanged native depth. Cross-fit M4 anchors over three disjoint donor groups and relearn their molecular and count-pair moments within support. Score only native raw counts.",
    "S5 M4": "Card 05 four-layer anchor residual MIST, AdamW 0.0003 and weight decay 0.01. Divide PCs entering the nonlinear refiner by the fitting-only global PC RMS, preserving their relative variance. Six-epoch cap during tuning, choose epoch by inner patient-macro HVG250 PCC. MSE/PCC use the PURE soft target. Raw targets supervise Graph SSIM, signed edges and residual spot PCC, each with weight 0.15. V-REx 0.10 with Smooth L1 (beta 0.10), molecular auxiliary 0.25 and GSE96583 Batch 2 positive 8-NN gene Laplacian 0.02. Seeds 4501–4505, 4601–4605 and 4700.",
    "External refit": "One all-STNet refit per arm with median internal hyperparameters for both external cohorts. Preprocessing fit exclusively in STNet. Predict all external slides before score-time RNA loading.",
    "Scoring": "Per-slide metrics, equal slide within donor and equal donor across cohort. Graph is the symmetrized physical 6-NN union with uniform two-hop windows. SSIM ranges are the training P99–P1 floored at one. Signed edge r uses both orientations of the top quartile of Midnight final CLS jumps. Residual spot PCC subtracts the training donor-macro mean from predictions and truth.",
    "Uncertainty": "10,000 patient-paired bootstrap draws, seed 942; two-sided percentile interval for S1 minus S0.",
}
ARMS = (
    "S0_SingleFM_Midnight_Ridge", "S1_DualFM_MultiScale_Ridge", "S2_PaperMIST_MSE_PCC",
    "S3_Bilateral_UStat", "S4_TabPFN_InContext_Slope_BoundaryFix",
    "S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner",
)


def gpu_telemetry(telemetry, skip=0):
    if telemetry.exists():
        with telemetry.open() as fp:
            rows = list(csv.reader(fp))[1 + skip:]
        samples = [tuple(float(col.split()[0]) for col in row[1:]) for row in rows
                   if len(row) == 4 and all(col.strip() and col.split()[0][0].isdigit() for col in row[1:])]
        if samples:
            a = np.asarray(samples)
            return {
                "samples": len(a), "vram_max_mib": float(a[:, 0].max()),
                "gpu_util_median_pct": float(np.median(a[:, 1])),
                "gpu_util_max_pct": float(a[:, 1].max()), "max_power_w": float(a[:, 2].max()),
                "gpu_util_90pct_or_more_sample_fraction": float(np.mean(a[:, 1] >= 90)),
            }
    return {}


def extraction_summary(extraction, telemetry):
    if not extraction.exists():
        return None
    data = json.loads(extraction.read_text())
    records = data["slides"]
    data["bytes"] = sum(s["bytes"] for s in records)
    data["feature_write_seconds"] = sum(s["seconds"] for s in records)
    data["spots_per_active_second"] = sum(s["spots"] for s in records) / data["feature_write_seconds"]
    data["max_torch_reserved_mib"] = max(s["vram_peak_mib"] for s in records)
    initial = extraction.parent.parent / "extraction_stnet.json"
    if initial.exists():
        stnet_only = json.loads(initial.read_text())
        data["stnet_phase_seconds"] = stnet_only["elapsed_seconds"]
        data["phase_total_seconds"] = data["stnet_phase_seconds"] + data["elapsed_seconds"]
    data["gpu_telemetry_sampled"] = gpu_telemetry(telemetry)
    return data


def _norm(x):
    return "—" if x is None else f"{x:.5f}"


def _dump(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def write_dualfm_report(base, extraction, audits, folds, transfer, runtime, arms=ARMS):
    measured = set(transfer.get("measured_arms", ()))
    statuses = {arm: ("measured" if arm in measured else "in_progress")
                for arm in arms}
    partition = defaultdict(list)
    for f in folds:
        partition["STNet"].extend(f["slides"])
    for cohort, slides in transfer.get("slides", {}).items():
        partition[cohort].extend(slides)
    scores = {}
    for cohort, slides in partition.items():
        if slides:
            patients, macro = {}, {}
            for arm in arms:
                rows = [{**r, "scores": {arm: r["scores"][arm]}}
                        for r in slides if arm in r["scores"]]
                if not rows:
                    continue
                arm_patients = average_records(rows)
                macro.update(macro_scores(arm_patients))
                for donor, value in arm_patients.items():
                    patients.setdefault(donor, {}).update(value)
            scores[cohort] = {"patients": patients, "macro": macro}
    if "STNet" in scores:
        scores["STNet"]["s1_minus_s0_paired"] = paired_bootstrap(
            scores["STNet"]["patients"], ARMS[1], ARMS[0], 942,
        )
    data = {"status": "partial" if any(v != "measured" for v in statuses.values()) else "complete",
            "assumptions": ASSUMPTIONS, "arms": statuses, "feature_extraction": extraction,
            "native_assay_audit": audits, "folds": folds, "external_refit": transfer,
            "scores": scores, "hardware": runtime}
    base.parent.mkdir(parents=True, exist_ok=True)
    _dump(base.with_suffix(".json"), json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    lines = [
        "# AutoDL dual foundation model × multi-scale study", "",
        f"Status **{data['status']}**. STNet folds with results **{len(folds)}/5**.", "",
    ]
    if extraction:
        lines += ["## Feature extraction", "", "| Cohort | Patients | Slides | Spots |",
                  "| --- | ---: | ---: | ---: |"]
        for name, row in extraction["cohorts"].items():
            lines.append(f"| {name} | {row['patients']} | {row['slides']} | {row['spots']:,} |")
        lines += ["", f"{extraction['bytes']/2**30:.2f} GiB of full-width features. "
                  f"{extraction['spots_per_active_second']:.1f} spots/s during slide extraction. "
                  f"{extraction['max_torch_reserved_mib']:,} MiB peak PyTorch reserved GPU memory.", ""]
        telemetry = extraction["gpu_telemetry_sampled"]
        if telemetry:
            lines += [f"GPU utilization median {telemetry['gpu_util_median_pct']:.0f}% and "
                      f"peak {telemetry['gpu_util_max_pct']:.0f}% across {telemetry['samples']} telemetry samples.", ""]
    if "benchmark_wall_seconds" in runtime:
        lines += ["## Benchmark runtime", "",
                  f"{runtime['benchmark_wall_seconds']/60:.1f} min in the current run on "
                  f"{runtime['gpu']}, peak {runtime['benchmark_peak_reserved_mib']:,} MiB reserved.", ""]
        for phase, label in (("context", "S3/S4"), ("refiner", "S5")):
            if f"{phase}_wall_seconds" in runtime:
                lines += [f"{label} took {runtime[f'{phase}_wall_seconds']/60:.1f} min, "
                          f"peak {runtime[f'{phase}_peak_reserved_mib']:,} MiB reserved.", ""]
    lines += ["## Arms", "", "| Arm | Status |", "| --- | --- |",
              *(f"| `{arm}` | {status} |" for arm, status in statuses.items()), ""]
    for cohort, item in scores.items():
        lines_for_cohort = partition[cohort]
        counts = sum(row["spots"] for row in lines_for_cohort)
        predicted = sum(row["predicted_spots"] for row in lines_for_cohort)
        lines += [f"## {cohort} patient-macro scores", "",
                  f"{len(item['patients'])} patients, {counts:,} scored spots from {predicted:,} predictions. "
                  "Per-slide gene diagnostics and assay-panel coverage are in the JSON.", "",
                  "| Arm | " + " | ".join(HEADINGS) + " |", "| --- |" + " ---: |" * len(METRICS)]
        for arm, result in item["macro"].items():
            lines.append("| " + " | ".join([arm, *(_norm(result[k]) for k in METRICS)]) + " |")
        lines += ["", f"### {cohort} individual patients", "",
                  "| Patient | Arm | " + " | ".join(HEADINGS) + " |",
                  "| --- | --- |" + " ---: |" * len(METRICS)]
        for patient, arms in item["patients"].items():
            for arm, values in arms.items():
                lines.append("| " + " | ".join([patient, arm, *(_norm(values[k]) for k in METRICS)]) + " |")
        lines.append("")
        if "s1_minus_s0_paired" in item:
            lines += ["### Paired S1 minus S0", "",
                      "| Metric | Mean difference | 95% bootstrap interval | Favorable donors |",
                      "| --- | ---: | ---: | ---: |"]
            for metric, heading in zip(METRICS, HEADINGS):
                value = item["s1_minus_s0_paired"].get(metric)
                if value:
                    lo, hi = value["ci95"]
                    lines.append(f"| {heading} | {value['delta']:+.5f} | "
                                 f"[{lo:+.5f}, {hi:+.5f}] | {value['wins']}/{value['n']} |")
            lines.append("")
    lines += ["## Assumptions & Choices", "", "| Item | Choice |", "| --- | --- |"]
    lines.extend(f"| {k} | {v} |" for k, v in ASSUMPTIONS.items())
    lines += ["", "## Sources", "",
              "- [ST-Net assay geometry](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf#page=6)",
              "- [MIST architecture and optimization](https://arxiv.org/html/2610.18769v1)",
              "- [TabPFN in-context tabular regression](https://doi.org/10.1038/s41586-024-08328-6)",
              "- [Single-observation Poisson unbiased risk](https://bigwww.epfl.ch/publications/luisier1002.pdf)",
              "- Project source reports: `q1_wave1_05_live_breakthrough_probes.md`, `q1_wave1_10_xdomain_remote_medrecon.md`, `q1_wave1_13_xdomain_llm_tabpfn_icl.md`, and `q1_wave2_02_crossover_incontext_operator.md`."]
    _dump(base.with_suffix(".md"), "\n".join(lines) + "\n")
