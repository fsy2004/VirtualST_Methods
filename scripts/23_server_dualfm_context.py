"""Add the bilateral and boundary-protected in-context arms to the AutoDL study."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.baselines.dualfm_bilateral import BilateralSpec, fit_bilateral, spatial_design
from virtualst.data.dualfm_assays import load_assay
from virtualst.data.dualfm_cohorts import load_histology_cohort
from virtualst.data.dualfm_spectral import morphology_basis, transcriptome_basis
from virtualst.eval.dualfm_report import ARMS, gpu_telemetry, write_dualfm_report
from virtualst.models.dualfm_context import ContextSpec, context_slopes


def import_runner(filename):
    spec = importlib.util.spec_from_file_location(filename, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = import_runner("22_server_dualfm_benchmark.py")


def settings(args):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("high")
    torch.cuda.reset_peak_memory_stats()
    return json.loads(args.report.with_suffix(".json").read_text(encoding="utf-8"))


def inputs(args, load_vectors):
    train = load_histology_cohort(args.root, args.work, "STNet")
    external = {k: load_histology_cohort(args.root, args.work, k) for k in ("P08", "Meylan")}
    test = [s for v in external.values() for s in v]
    assays = {s.name: load_assay(s, args.work / "assays") for s in train}
    bank = bench.FeatureBank([*train, *test], args.work / "features", neighbor_count=18,
                             load_vectors=load_vectors)
    return train, external, test, assays, bank


def save_embedding(path, embedding, eigen):
    temp = path.with_suffix(".tmp")
    torch.save(({k: v.cpu() for k, v in embedding.items()}, eigen.cpu()), temp)
    temp.replace(path)


def embed(bank, fit, query, path):
    if path.exists():
        return torch.load(path, map_location="cuda", weights_only=True)
    z, eigen = morphology_basis(bank.dual, fit, query)
    save_embedding(path, z, eigen)
    return z, eigen


def _stage(bank, fit, val, query, assays, panel, path, fixed=None):
    z, eigen = embed(bank, fit, [*val, *query], path)
    design = spatial_design([*fit, *val, *query], z, bank.neighbors)
    y = bench.train_targets([*fit, *val], assays, panel)
    teacher, genes, singular = transcriptome_basis(fit, assays, panel)
    bilat, bs, ctx, cs, info = anchor_models(bank, z, eigen, design, y, teacher, fit, val, fixed)
    info.update(transcriptome_genes=genes, teacher_singular_values=singular,
                bilateral=asdict(bs), context=asdict(cs))
    predictions = bench.predict_models(query, {ARMS[3]: bilat.__getitem__, ARMS[4]: ctx.__getitem__})
    return predictions, (bs, cs), info, bench.patient_training_reference(fit, y)


def anchor_models(bank, z, eigen, design, y, teacher, fit, val=(), fixed=None):
    bs, cs = fixed if fixed is not None else (None, None)
    bilat, bs, info = fit_bilateral(design, y, teacher, fit, val, bs)
    ctx, cs, err = context_slopes(z, eigen, bank.neighbors, bank.graphs, bilat, y, fit, val, cs)
    return bilat, bs, ctx, cs, {**info, "protected_boundary_max_abs_error": err}


def split_for(row, slides):
    fit = [s for s in slides if s.patient in row["train_patients"]]
    held = [s for s in slides if s.patient in row["held_patients"]]
    ids = set(row["inner_validation_patients"])
    return fit, held, [s for s in fit if s.patient not in ids], [s for s in fit if s.patient in ids]


def publish(args, receipt, start, phase, initial):
    hardware = receipt["hardware"]
    hardware[f"{phase}_wall_seconds"] = time.monotonic() - start
    hardware[f"{phase}_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    hardware[f"{phase}_gpu_telemetry"] = gpu_telemetry(args.work / "gpu_telemetry.csv", initial)
    write_dualfm_report(args.report, receipt["feature_extraction"], receipt["native_assay_audit"],
                        receipt["folds"], receipt["external_refit"], hardware)


def arguments(doc):
    parser = ArgumentParser(description=doc)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments(__doc__)
    start = time.monotonic()
    initial = gpu_telemetry(args.work / "gpu_telemetry.csv").get("samples", 0)
    report = settings(args)
    train, external, test, assays, bank = inputs(args, load_vectors=True)
    work = args.work / "benchmark"
    for row in report["folds"]:
        if "context_arms" in row:
            continue
        index = row["fold"]
        fit, held, inner, val = split_for(row, train)
        _, specs, tune, _ = _stage(bank, inner, val, [], assays, row["inner_panel"], work / f"inner{index}.pt")
        pred, _, details, ref = _stage(
            bank, fit, [], held, assays, row["panel"], work / f"outer{index}.pt", specs,
        )
        bench._merge_rows(row["slides"], bench.score_models(bank, held, assays, row["panel"], pred, ref))
        row["context_arms"] = {"tuning": tune, "outer": details}
        bench._atomic_json(work / f"fold{index}.json", row)
        publish(args, report, start, "context", initial)
        print(f"S3/S4 fold {index}/5 saved: {details['bilateral']} {details['context']}", flush=True)

    transfer = report["external_refit"]
    if ARMS[4] not in transfer["measured_arms"]:
        details = [r["context_arms"]["outer"] for r in report["folds"]]
        specs = (
            BilateralSpec(*(float(np.median([r["bilateral"][k] for r in details]))
                            for k in ("penalty", "ratio", "gene_alpha"))),
            ContextSpec(int(np.median([r["context"]["support"] for r in details])),
                        float(np.median([r["context"]["mix"] for r in details]))),
        )
        panel = transfer["panel"]
        pred, _, meta, ref = _stage(bank, train, [], test, assays, panel, work / "external.pt", specs)
        measured = {s.name: load_assay(s, args.work / "assays") for s in test}
        for cohort, slides in external.items():
            scores = bench.score_models(bank, slides, measured, panel, pred, ref)
            bench._merge_rows(transfer["slides"][cohort], scores)
        transfer["context_arms"] = meta
        transfer["measured_arms"].extend(ARMS[3:5])
        publish(args, report, start, "context", initial)
    print("S3/S4 complete including frozen P08 and Meylan", flush=True)


if __name__ == "__main__":
    main()
