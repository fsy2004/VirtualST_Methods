"""Run the shared-anchor frozen dual-FM comparisons on AutoDL."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_runner(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


context = load_runner("23_server_dualfm_context.py")
bench = context.bench

from virtualst.baselines.dualfm_ridge import fit_full_ridge
from virtualst.data.dualfm_assays import assay_audit, load_assay
from virtualst.data.dualfm_cohorts import load_histology_cohort
from virtualst.eval.dualfm_report import ARMS


def arguments():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=["ridge", "neural", "comparisons"], required=True)
    p.add_argument("--fold-only", action="store_true")
    return p.parse_args()


def inputs(args):
    train = load_histology_cohort(args.root, args.work, "STNet")
    external = {k: load_histology_cohort(args.root, args.work, k)
                for k in ("P08", "HER2ST", "Meylan")}
    query = [s for cohort in external.values() for s in cohort]
    assay = {s.name: load_assay(s, args.work / "assays") for s in train}
    return train, external, query, assay


def partitions(report, train, query):
    for i, row in enumerate(report["folds"]):
        fit, held, inner, val = context.split_for(row, train)
        yield f"fold{i}", row, fit, held, inner, val, row["ridge_penalties"][1]
    row = report["external_refit"]
    yield "external", row, train, query, [], [], row["ridge_penalties"][1]


def save_ridge(args, report, train, query, assay, bank):
    for name, row, fit, held, _, _, penalty in partitions(report, train, query):
        path = args.out / f"{name}_ridge.pt"
        if path.exists():
            continue
        target = bench.train_targets(fit, assay, row["panel"])
        model, _ = fit_full_ridge(bank.dual, target, fit, fixed=penalty)
        with torch.inference_mode():
            anchors = {s.name: model(bank.dual(s.name)).cpu() for s in [*fit, *held]}
        tmp = path.with_suffix(".tmp")
        torch.save({"panel": row["panel"], "anchors": anchors,
                    "fit": [s.name for s in fit], "held": [s.name for s in held]}, tmp)
        tmp.replace(path)
        print(f"{name}: saved S1 H&E-only predictions for {len(anchors)} slides", flush=True)


def save_neural(args, report, train, query, assay, bank):
    from virtualst.baselines.dualfm_neural import DeepSpotDualFM, TriplexDualFM, fit_multiview
    from virtualst.models.dualfm_mist import fit_mist

    for i, (name, row, fit, held, _, _, _) in enumerate(partitions(report, train, query)):
        target = bench.train_targets(fit, assay, row["panel"])
        for j, (arm, kind) in enumerate((("PaperMIST_MSE_PCC", None),
                                        ("TRIPLEX_DualFM", TriplexDualFM),
                                        ("DeepSpot_DualFM", DeepSpotDualFM))):
            path = args.out / f"{name}_{arm}.pt"
            if path.exists():
                continue
            seed = 6100 + 10 * i + j
            if kind is None:
                near = {key: ix[:, :8] for key, ix in bank.neighbors.items()}
                model, _, trace = fit_mist(bank.dual, target, near, fit, [], seed, 30)
                predict = lambda s: model(bank.dual(s.name), near[s.name])
            else:
                predict, trace = fit_multiview(kind, bank, fit, target, seed)
            with torch.inference_mode():
                preds = {s.name: predict(s).cpu() for s in held}
            torch.save({"predictions": preds, "trace": trace, "seed": seed}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            del predict
            if kind is None:
                del model
            print(f"{name}: {arm} 30 epochs and H&E-only predictions saved", flush=True)


def main():
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.source.read_text(encoding="utf-8"))
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("high")
    train, external, query, assays = inputs(args)
    load_vectors = args.phase != "comparisons" or (
        not args.fold_only and not (args.out / "external_all_cohorts.pt").exists())
    bank = bench.FeatureBank([*train, *query], args.work / "features", neighbor_count=18,
                             load_vectors=load_vectors)
    if args.phase == "ridge":
        save_ridge(args, report, train, query, assays, bank)
    elif args.phase == "neural":
        save_neural(args, report, train, query, assays, bank)
    else:
        from virtualst.eval.dualfm_job3 import run_comparisons
        groups = partitions(report, train, query)
        if args.fold_only:
            groups = (part for part in groups if part[0] != "external")
        run_comparisons(args, report, train, external, query, assays, bank, context, groups)


if __name__ == "__main__":
    main()
