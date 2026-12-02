"""Four-cohort scoring and atomic reports for the AutoDL Job 3 comparisons."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import torch

from virtualst.baselines.dualfm_bilateral import BilateralSpec, fit_bilateral, spatial_design
from virtualst.data.dualfm_assays import assay_audit, read_native, load_assay
from virtualst.data.dualfm_spectral import transcriptome_basis
from virtualst.eval.dualfm_report import ARMS, HEADINGS, METRICS, _dump
from virtualst.eval.v4_metrics import average_records, macro_scores, paired_bootstrap
from virtualst.models.dualfm_copir import align_mean, fit_copir

FROZEN = (ARMS[1], ARMS[3], "S4_BoundaryProjected_CoPIR")
NEURAL = ("PaperMIST_MSE_PCC", "TRIPLEX_DualFM", "DeepSpot_DualFM")
CHOICES = {
    "Panels and normalization": "Reuse Job 2 STNet-only training HVG250 panels, with a nested Top 50. "
    "Rank by donor-balanced within-slide log1p(CP10k) variance. Native gene-expression library size "
    "normalizes targets. Score nonzero libraries and measured genes, retaining all H&E predictions.",
    "Inputs and partitions": "Use the same full-channel FP16 dual-FM features across three physical "
    "views, the five seed-42 STNet patient folds, and a single all-STNet refit for each external cohort.",
    "HER2ST bridge": "Unique HGNC-approved exact gene symbol to stable Ensembl ID. Ambiguous mappings "
    "are excluded from scoring. Six registered H&E spots lack native assay rows and retain predictions "
    "without entering scoring. Normalization retains the full original assay library. "
    "Source: https://www.genenames.org/download/archive/",
    "S1 and S3": "Reuse frozen S1 penalties and S3 U-statistic parameters from Job 2. "
    "S3 contributes its centered within-slide field and takes the same FP64 S1 average as S4.",
    "S4 CoPIR": "64 variance-scaled H&E PCs and four training-only phenotypes. Learn node and signed "
    "edge sufficient statistics from native log1p(CP10k) residuals. Three nearest training donors, "
    "node gate .5, contact gate .25, per-gene edge-energy cap .25 before the gate. Project the node "
    "update in FP64, apply the explicit signed-edge channel, then restore the S1 slide average. "
    "Train contact axes for three fit-only epochs with each slide's donor excluded from its moment bank. "
    "The S3 training anchors use all fit donors. MSE + .5 PCC deficit + .25 signed edge deficit + "
    ".20 Graph SSIM deficit, AdamW .001, decay .01, grad norm 1, seeds 6300–6305.",
    "Neural controls": "Exactly 30 epochs, patient-balanced updates with equal section weighting, "
    "all outer-training patients (or all STNet for transfer), MSE + .5 PCC deficit, AdamW .001 "
    "with .01 decay, cosine scheduling, gradient norm 1, BF16 forward and seeds 6100 + 10 × partition + arm. "
    "PaperMIST uses 8 neighbors and its existing 100-epoch cosine time constant. "
    "TRIPLEX uses three view streams with target, physical neighbor and slide attention; "
    "auxiliary regression .25 and fusion consistency .10. DeepSpot uses spot, 8-neighbor Deep Sets, "
    "and whole-slide Deep Sets branches. These are matched-input readout adaptations.",
    "Scoring": "Patient-macro per-slide metrics and paired 10,000-draw patient bootstrap versus S1 "
    "(seed 6342), with fit-only gene ranges and unchanged physical 6-NN metrics.",
}


def her2st_assay(slide, crosswalk):
    assay = read_native(slide)
    genes = np.array([crosswalk.get(g, g) for g in assay.genes])
    if len(set(genes)) != len(genes):
        raise ValueError(f"{slide.name}: ambiguous mapped gene columns")
    return replace(assay, genes=genes)


def gene_bridge(path):
    table = pd.read_csv(path, sep="\t", dtype=str, usecols=["symbol", "ensembl_gene_id", "status"])
    table = table.loc[table.status.eq("Approved")].dropna()
    if len(table) < 19000:
        raise ValueError(f"HGNC reference incomplete: {len(table)} approved Ensembl mappings")
    unique = table[~table.symbol.duplicated(keep=False) & ~table.ensembl_gene_id.duplicated(keep=False)]
    return dict(zip(unique.symbol, unique.ensembl_gene_id))


def write_result(path, assumptions, folds, transfer, audits, hardware, arms, title):
    rows = {"STNet": [r for f in folds for r in f["slides"]], **transfer.get("slides", {})}
    scores = {}
    for cohort, group in rows.items():
        info = scores[cohort] = {"macro": {}, "patients": {}}
        for arm in arms:
            arm_rows = [{**r, "scores": {arm: r["scores"][arm]}} for r in group if arm in r["scores"]]
            if not arm_rows:
                continue
            patients = average_records(arm_rows)
            info["macro"].update(macro_scores(patients))
            for donor, value in patients.items():
                info["patients"].setdefault(donor, {}).update(value)
        info["paired_vs_s1"] = {}
        for arm in arms[1:]:
            pair = {p: x for p, x in info["patients"].items() if arm in x and arms[0] in x}
            if pair:
                info["paired_vs_s1"][arm] = paired_bootstrap(pair, arm, arms[0], 6342)
    complete = len(folds) == 5 and set(transfer.get("slides", {})) == {"P08", "HER2ST", "Meylan"}
    status = "complete" if complete and all(
        all(set(arms) <= set(r["scores"]) for r in group) for group in rows.values()
    ) else "partial"
    if hardware.get("gate") is not None and hardware["gate"]["advance"] is False and len(folds) == 1:
        status = "fold0_screen_complete"
    result = {"status": status, "assumptions": assumptions, "hardware": hardware, "folds": folds,
              "external_refit": transfer, "scores": scores, "native_assay_audit": audits}
    path.parent.mkdir(parents=True, exist_ok=True)
    _dump(path.with_suffix(".json"), json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
    md = [f"# {title}", "", f"Status **{status}**. STNet folds with results **{len(folds)}/5**.", "",
          "## Assumptions & Choices", "", "| Item | Choice |", "| --- | --- |"]
    md.extend(f"| {k} | {v} |" for k, v in assumptions.items())
    if hardware.get("gate") is not None:
        gate = hardware["gate"]
        md.extend(["", "## Fold 0 continuation gate", "", f"Advance to five folds **{gate['advance']}**.", "",
                   "| Cohort | Δ Top-250 PCC vs S3 | Δ Total MSE vs S3 |",
                   "| --- | ---: | ---: |"])
        md.extend(f"| {cohort} | {vals['top250_delta']:+.5f} | {vals['mse_delta']:+.5f} |"
                  for cohort, vals in gate["cohorts"].items())
    for cohort, summary in scores.items():
        md += ["", f"## {cohort}", "", "| Arm | Patients | " + " | ".join(HEADINGS) + " |",
               "| --- | ---: |" + " ---: |" * len(HEADINGS)]
        for arm, m in summary["macro"].items():
            values = ["—" if m[k] is None else f"{m[k]:.5f}" for k in METRICS]
            md.append("| " + " | ".join([arm, str(sum(arm in x for x in summary["patients"].values())), *values]) + " |")
    _dump(path.with_suffix(".md"), "\n".join(md) + "\n")
    return result


def run_comparisons(args, report, train, external, query, assays, bank, context, partitions):
    bench = context.bench
    folds, transfer = [], {}
    audits = {"STNet": [assay_audit(a) for a in assays.values()]}
    peak = {"gpu": torch.cuda.get_device_name(), "feature_bytes": report["feature_extraction"]["bytes"]}
    for i, (name, row, fit, held, _, _, _) in enumerate(partitions):
        path = args.out / f"{name}_copir_scores.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            panel = row["panel"]
            y = bench.train_targets(fit, assays, panel)
            ref = bench.patient_training_reference(fit, y)
            if name == "external":
                z, e = context.embed(bank, fit, held, args.out / "external_all_cohorts.pt")
                meta = row["context_arms"]
            else:
                z, e = context.embed(bank, fit, held, args.work / "benchmark" / f"outer{row['fold']}.pt")
                meta = row["context_arms"]["outer"]
            saved = torch.load(args.out / f"{name}_ridge.pt", map_location="cuda", weights_only=True)
            if (saved["panel"] != panel or saved["fit"] != [s.name for s in fit]
                    or saved["held"] != [s.name for s in held]):
                raise ValueError(f"{name}: shared S1 refit membership or panel differs")
            ridge = saved["anchors"]
            teacher, _, _ = transcriptome_basis(fit, assays, panel)
            design = spatial_design([*fit, *held], z, bank.neighbors)
            bilateral, _, meta_fit = fit_bilateral(design, y, teacher, fit,
                                                   fixed=BilateralSpec(**meta["bilateral"]))
            s3 = {k: align_mean(v, ridge[k].double().mean(0)) for k, v in bilateral.items()}
            s4, diagnostic = fit_copir(z, e, bank, fit, held, s3, y, ref, 6300 + i)
            models = {FROZEN[0]: ridge, FROZEN[1]: s3, FROZEN[2]: s4}
            pred = bench.predict_models(held, {k: m.__getitem__ for k, m in models.items()})
            record = {"panel": panel, "anchor_and_projection": {**meta_fit, **diagnostic}}
            if name == "external":
                mapping = gene_bridge(args.out / "hgnc.tsv")
                measured = {s.name: her2st_assay(s, mapping) if s.cohort == "HER2ST"
                            else load_assay(s, args.work / "assays") for s in held}
                record["slides"] = {k: bench.score_models(bank, v, measured, panel, pred, ref)
                                    for k, v in external.items()}
                record["audits"] = {k: [assay_audit(measured[s.name]) for s in v] for k, v in external.items()}
            else:
                record.update(fold=i, train_patients=row["train_patients"], held_patients=row["held_patients"],
                              slides=bench.score_models(bank, held, assays, panel, pred, ref))
            bench._atomic_json(path, record)
            print(f"{name}: shared-anchor S1/S3/S4 scored on {len(held)} slides", flush=True)
        for arm in NEURAL:
            path = args.out / f"{name}_{arm}.pt"
            if not path.exists():
                continue
            saved = torch.load(path, weights_only=True)
            panel = row["panel"]
            targets = bench.train_targets(fit, assays, panel)
            ref = bench.patient_training_reference(fit, targets)
            pred = {k: {arm: v.numpy()} for k, v in saved["predictions"].items()}
            record.setdefault("baseline_training", {})[arm] = {"seed": saved["seed"], "trace": saved["trace"]}
            if name == "external":
                mapping = gene_bridge(args.out / "hgnc.tsv")
                measured = {s.name: her2st_assay(s, mapping) if s.cohort == "HER2ST"
                            else load_assay(s, args.work / "assays") for s in held}
                for cohort, slides in external.items():
                    bench._merge_rows(record["slides"][cohort],
                                      bench.score_models(bank, slides, measured, panel, pred, ref))
            else:
                bench._merge_rows(record["slides"], bench.score_models(bank, held, assays, panel, pred, ref))
        if name == "external":
            transfer = record
            audits.update(transfer.pop("audits"))
        else:
            folds.append(record)
        peak["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        write_result(args.out / "server_copir_dualfm_v2", CHOICES, folds, transfer, audits, peak,
                     (*FROZEN, *NEURAL), "AutoDL shared-anchor dual-FM benchmark")
