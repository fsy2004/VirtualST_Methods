"""Run the patient-disjoint AutoDL LoRA screen and conditional five-fold extension."""
from argparse import ArgumentParser
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("job3", ROOT / "scripts/25_server_dualfm_job3.py")
job3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job3)
bench = job3.bench

from virtualst.baselines.dualfm_bilateral import BilateralSpec, fit_bilateral, spatial_design
from virtualst.baselines.dualfm_ridge import fit_full_ridge
from virtualst.data.dualfm_assays import assay_audit, load_assay
from virtualst.data.dualfm_features import SlideViews
from virtualst.data.dualfm_spectral import transcriptome_basis
from virtualst.eval.dualfm_job3 import FROZEN, gene_bridge, her2st_assay, write_result
from virtualst.eval.v4_metrics import average_records, macro_scores, paired_bootstrap
from virtualst.models.dualfm_copir import align_mean
from virtualst.models.dualfm_lora import DualTail, OrthogonalReadout, TrainingSection, patient_groups, train_epoch

ARMS = (*FROZEN[:2], "DualFM_QV_LoRA")
CHOICES = {
    "Splits and panel": "Job 2 seed-42 STNet patient folds. Train on inner donors and select epochs on "
    "three validation donors. Same fitting donor set and inner log1p(CP10k) HVG250 panel across all arms. "
    "The all-STNet external refit uses the full training panel and the median selected epoch.",
    "Conditional screen": "Fold 0 has 15 fit, 3 validation and 5 held donors. Score Fold 0 and "
    "all 8 P08 donors after validation-only epoch choice. Continue if either partition improves "
    "patient-macro HVG250 PCC by at least .008 and its total MSE is no worse than frozen S3. "
    "Inspect paired bootstrap intervals as uncertainty summaries. Fold 0 test and P08 participate in the "
    "continuation decision and should be interpreted as screening evidence.",
    "Images and adapters": "Real 112 and 336 µm concentric 224-pixel crops. Frozen BF16 SDPA backbones and "
    "rank-8 alpha-16 Q/V adapters on the last 8 Midnight / 6 Phikon blocks. Nonreentrant activation "
    "checkpointing and exact full-slide feature gradient replay. Final CLS and mean spatial token "
    "features per scale and model. Four multi-process slide loaders with prefetch factor one.",
    "Stain": "Two approximate H&E OD axes with per-section concentration scale U(.82,1.18), axis "
    "jitter U(-.025,.025), and clean/restyled prediction consistency .10.",
    "Readout": "LayerNorm and 256→64 shared feature projection. Linear slide mean readout and "
    "independent mean-zero spot / 6-NN readout, both on native log1p(CP10k).",
    "Objective": "MSE + .5 PCC deficit + .25 signed boundary edge deficit + .20 Graph SSIM deficit "
    "on both views. Smooth V-REx .10 with Smooth L1 beta .10 across up to 3 patients per update. "
    "Fit-only S1 prediction and standardized frozen PC anchors weighted .05 each, plus .02 morphology "
    "/ gene donor-cross-product spectral moment alignment.",
    "Optimization": "Four-epoch screen cap, AdamW, head LR .0004, adapter LR .0001, decay .01, "
    "cosine decay to 20% of start LR, gradient norm 1, seeds 7100 + fold. "
    "Highest donor-macro validation HVG250 PCC selects checkpoints.",
    "Frozen comparators": "S1 training-only Ridge penalties come from the existing inner validation "
    "selection on the same patient split. S3 reuses the outer fold's U-statistic settings selected on "
    "the same three validation patients. S3 shares S1 slide means.",
}


def crop_loader(slides, workers):
    return DataLoader(SlideViews(slides, fov_um=(112, 336)), batch_size=None, num_workers=workers,
                      pin_memory=True, prefetch_factor=1)


def grouped_crops(group, workers):
    flat = [s for slides in group for s in slides]
    loader = iter(crop_loader(flat, workers))
    for slides in group:
        yield slides, (next(loader)[1] for _ in slides)


@torch.no_grad()
def predict(backbone, head, slides, bank, microbatch, workers):
    predictions = {}
    for idx, tile in crop_loader(slides, workers):
        s = slides[idx]
        z, _ = backbone.slide(tile, microbatch)
        predictions[s.name] = head(z, bank.neighbors[s.name][:, :6])[0].cpu().numpy()
    return predictions


@torch.no_grad()
def matched_reference(args, part, panel, fit, val, query, assays, bank, penalty, specs):
    path = args.out / f"{part}_lora_frozen.pt"
    if path.exists():
        return torch.load(path, map_location="cuda", weights_only=True)
    z, e = job3.context.embed(bank, fit, [*val, *query], args.out / f"{part}_lora_pc.pt")
    y = bench.train_targets(fit, assays, panel)
    model, _ = fit_full_ridge(bank.dual, y, fit, fixed=penalty)
    ridge = {s.name: model(bank.dual(s.name)) for s in [*fit, *val, *query]}
    teacher, _, _ = transcriptome_basis(fit, assays, panel)
    design = spatial_design([*fit, *val, *query], z, bank.neighbors)
    bilateral, _, _ = fit_bilateral(design, y, teacher, fit, fixed=BilateralSpec(**specs))
    s3 = {k: align_mean(v, ridge[k].double().mean(0)) for k, v in bilateral.items()}
    ref = {"ridge": {k: v.cpu() for k, v in ridge.items()},
           "s3": {k: v.cpu() for k, v in s3.items()},
           "pc": {s.name: (z[s.name][:, :64] / e[:64].sqrt()).cpu() for s in fit}}
    torch.save(ref, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return {k: {s: v.cuda() for s, v in part.items()} for k, part in ref.items()}


def graph_tensors(graph):
    win = graph.windows
    csr = torch.sparse_csr_tensor(win.indptr.astype(np.int64), win.indices.astype(np.int64), win.data,
                                   dtype=torch.float32, device="cuda", size=win.shape)
    return torch.as_tensor(graph.boundary, device="cuda"), csr


def state(backbone, head):
    return {"adapters": [p.detach().cpu().clone() for p in backbone.adapters],
            "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}


def train_partition(args, part, panel, fit, val, query, assays, cache, frozen, bank, reference, seed, epochs):
    start = time.monotonic()
    y = bench.train_targets(fit, assays, panel)
    span = torch.as_tensor(reference[1], device="cuda")
    data = {}
    for s in fit:
        key = s.name
        v = frozen["pc"][key]
        v = (v - v.mean(0)) / v.std(0, correction=0).clamp_min(.05)
        data[key] = TrainingSection(y[key], graph_tensors(bank.graphs[key]), bank.neighbors[key][:, :6],
                                    frozen["ridge"][key], v)
    backbone = DualTail(cache, seed)
    head = OrthogonalReadout(len(panel)).cuda()
    lr = (.0001, .0004)
    optimizer = torch.optim.AdamW([{"params": backbone.adapters, "lr": lr[0]},
                                   {"params": list(head.parameters()), "lr": lr[1]}],
                                  weight_decay=.01, fused=True)
    best, selected, trace = -float("inf"), 0, []
    checkpoint = args.out / f"{part}_lora_best.pt"
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        for pg, rate in zip(optimizer.param_groups, lr):
            pg["lr"] = rate * (.6 + .4 * math.cos(math.pi * epoch / epochs))
        loss = train_epoch(backbone, head, lambda g: grouped_crops(g, args.workers), data, optimizer,
                           patient_groups(fit, rng), span, seed + epoch, args.microbatch)
        row = {"epoch": epoch + 1, "training_loss": loss}
        if val:
            v = predict(backbone, head, val, bank, args.microbatch, args.workers)
            val_rows = bench.score_models(bank, val, assays, panel, {k: {ARMS[2]: p} for k, p in v.items()},
                                          reference)
            score = macro_scores(average_records(val_rows))[ARMS[2]]
            row["validation"] = score
            eligible = score["top250_hvg_pcc"] > best
        else:
            eligible = epoch + 1 == epochs
        if eligible:
            best = row["validation"]["top250_hvg_pcc"] if val else 0.
            selected = epoch + 1
            torch.save(state(backbone, head), checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        trace.append(row)
        print(f"{part} LoRA epoch {epoch + 1}/{epochs}: loss {loss:.6f}; "
              f"validation PCC {row.get('validation', {}).get('top250_hvg_pcc')}; "
              f"wall {(time.monotonic() - start):.1f}s", flush=True)
    saved = torch.load(checkpoint, weights_only=True)
    with torch.no_grad():
        for param, value in zip(backbone.adapters, saved["adapters"], strict=True):
            param.copy_(value)
    head.load_state_dict(saved["head"])
    pred = predict(backbone, head, query, bank, args.microbatch, args.workers)
    return pred, {"selected_epoch": selected, "trace": trace, "seed": seed,
                  "adapters": sum(p.numel() for p in backbone.adapters),
                  "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}


def section(args, name, row, fit, val, held, external, assays, penalty, specs, seed, epochs):
    path = args.out / f"{name}_lora_scores.json"
    if path.exists():
        return json.loads(path.read_text())
    panel = row["panel"] if not val else row["inner_panel"]
    query = [*held, *(s for slides in external.values() for s in slides)]
    all_slides = [*fit, *val, *query]
    bank = bench.FeatureBank(all_slides, args.work / "features", neighbor_count=18,
                             load_vectors=not (args.out / f"{name}_lora_frozen.pt").exists())
    frozen = matched_reference(args, name, panel, fit, val, query, assays, bank, penalty, specs)
    bank.vectors.clear()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    reference = bench.patient_training_reference(fit, bench.train_targets(fit, assays, panel))
    pred, trace = train_partition(args, name, panel, fit, val, query, assays, args.root / "hf_cache",
                                  frozen, bank, reference, seed, epochs)
    p = {s.name: {ARMS[0]: frozen["ridge"][s.name].cpu().numpy(),
                  ARMS[1]: frozen["s3"][s.name].cpu().numpy(), ARMS[2]: pred[s.name]} for s in query}
    result = {"panel": panel, "fit_patients": sorted({s.patient for s in fit}),
              "validation_patients": sorted({s.patient for s in val}),
              "held_patients": sorted({s.patient for s in held}),
              "optimization": trace, "slides": bench.score_models(bank, held, assays, panel, p, reference),
              "external": {}, "assays": {}}
    for k, slides in external.items():
        mapping = gene_bridge(args.out / "hgnc.tsv") if k == "HER2ST" else None
        truth = {s.name: her2st_assay(s, mapping) if k == "HER2ST"
                 else load_assay(s, args.work / "assays") for s in slides}
        result["external"][k] = bench.score_models(bank, slides, truth, panel, p, reference)
        result["assays"][k] = [assay_audit(truth[s.name]) for s in slides]
    bench._atomic_json(path, result)
    return result


def gate(first):
    changes = {}
    for name, rows in {"STNet": first["slides"], **first["external"]}.items():
        pair = paired_bootstrap(average_records(rows), ARMS[2], ARMS[1], 7142)
        changes[name] = {"top250_delta": pair["top250_hvg_pcc"]["delta"],
                         "mse_delta": pair["total_mse"]["delta"], "paired_vs_s3": pair}
    return {"advance": any(v["top250_delta"] >= .008 and v["mse_delta"] <= 1e-8
                           for v in changes.values()), "cohorts": changes}


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("root", "work", "source", "out"):
        parser.add_argument(f"--{k}", required=True, type=Path)
    parser.add_argument("--microbatch", default=384, type=int)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    report = json.loads(args.source.read_text())
    train, external, _, assays = job3.inputs(args)
    audit = {"STNet": [assay_audit(a) for a in assays.values()]}
    scores, transfer = [], {}
    hw = {"gpu": torch.cuda.get_device_name(), "microbatch_spots": args.microbatch, "workers": args.workers}
    for i, row in enumerate(report["folds"]):
        _, held, fit, val = job3.context.split_for(row, train)
        result = section(args, f"fold{i}", row, fit, val, held, {"P08": external["P08"]} if i == 0 else {},
                         assays, row["ridge_penalties"][1], row["context_arms"]["outer"]["bilateral"],
                         7100 + i, 4)
        scores.append(result)
        if i == 0:
            hw["gate"] = gate(result)
            transfer = {"slides": result["external"], "scope": "Fold 0 frozen transfer"}
            audit.update(result["assays"])
            print(f"Fold 0 continuation: {hw['gate']['advance']}", flush=True)
        write_result(args.out / "server_dualfm_lora_v1", CHOICES, scores, transfer, audit, hw, ARMS,
                     "AutoDL dual-FM Q/V LoRA")
        if not hw["gate"]["advance"]:
            return
    row = report["external_refit"]
    epochs = int(np.median([x["optimization"]["selected_epoch"] for x in scores]))
    result = section(args, "external", row, train, [], [], external, assays, row["ridge_penalties"][1],
                     row["context_arms"]["bilateral"], 7199, epochs)
    audit.update(result["assays"])
    write_result(args.out / "server_dualfm_lora_v1", CHOICES, scores, {**result, "slides": result["external"]},
                 audit, hw, ARMS, "AutoDL dual-FM Q/V LoRA")


if __name__ == "__main__":
    main()
