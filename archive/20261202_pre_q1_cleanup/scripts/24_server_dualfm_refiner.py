"""Fit the PURE + M4 fusion on patient-disjoint AutoDL anchor episodes."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.baselines.dualfm_bilateral import BilateralSpec, spatial_design
from virtualst.baselines.models import grouped_folds
from virtualst.data.dualfm_assays import load_assay
from virtualst.data.dualfm_pure import fit_pairs, panel_counts, select_tau, soft_targets
from virtualst.data.dualfm_spectral import transcriptome_basis
from virtualst.eval.dualfm_report import ARMS, gpu_telemetry
from virtualst.models.dualfm_context import ContextSpec
from virtualst.models.dualfm_refiner import fit_refiner, gene_laplacian, stable_auxiliary

loader = importlib.util.spec_from_file_location("context_runner", ROOT / "scripts/23_server_dualfm_context.py")
context = importlib.util.module_from_spec(loader)
loader.loader.exec_module(context)
bench = context.bench


def _specs(metadata):
    return BilateralSpec(**metadata["bilateral"]), ContextSpec(**metadata["context"])


def _cross_fitted_anchors(bank, z, eig, design, raw, counts, depths, assays, panel, fit,
                          specs, tau, seed):
    predictions = {}
    rows = []
    for population, recipients in grouped_folds([s.patient for s in fit], 3, seed):
        support = [s for s in fit if s.patient in population]
        held = [s for s in fit if s.patient in recipients]
        names = {s.name for s in support + held}
        mol, _, _ = transcriptome_basis(support, assays, panel)
        rule = fit_pairs(support, raw, counts)
        denoised = soft_targets(rule, support, counts, depths, tau)
        _, _, contextual, _, _ = context.anchor_models(
            bank, {k: z[k] for k in names}, eig, {k: design[k] for k in names},
            denoised, mol, support, [], specs,
        )
        predictions.update({s.name: contextual[s.name] for s in held})
        rows.append({"support_donors": list(population), "recipient_donors": list(recipients)})
    if set(predictions) != {s.name for s in fit}:
        raise ValueError("M4 training-anchor coverage is incomplete")
    return predictions, rows


def _phase(bank, fit, val, query, assays, panel, cached_embedding, specs, profiles, seed,
           tau=None, epochs=6):
    z, eig = torch.load(cached_embedding, map_location="cuda", weights_only=True)
    design = spatial_design([*fit, *val, *query], z, bank.neighbors)
    raw = bench.train_targets([*fit, *val], assays, panel)
    counts, depth = panel_counts(assays, [*fit, *val], panel)
    rule = fit_pairs(fit, raw, counts)
    if tau is None:
        tau, risk = select_tau(rule, val, counts)
    else:
        risk = None
    soft = soft_targets(rule, fit, counts, depth, tau)
    teacher, _, _ = transcriptome_basis(fit, assays, panel)
    # The deployed anchor uses only fitted donors, including for validation and external H&E.
    _, _, anchor, _, _ = context.anchor_models(bank, z, eig, design, soft, teacher, fit, [], specs)
    cross, donor_splits = _cross_fitted_anchors(bank, z, eig, design, raw, counts, depth,
                                               assays, panel, fit, specs, tau, seed)
    aux, auxmask = stable_auxiliary(z, teacher, fit)
    reference = bench.patient_training_reference(fit, raw)
    mean, span = (torch.as_tensor(a, device="cuda") for a in reference)
    lap, lap_info = gene_laplacian(panel, profiles)
    input_scale = eig.mean().clamp_min(1e-8).sqrt()
    refiner_features = {k: v / input_scale for k, v in z.items()}
    turn = time.monotonic()
    model, selected, trace = fit_refiner(refiner_features, cross, anchor, bank.neighbors, bank.graphs,
                                        raw, soft, aux, auxmask, fit, val, mean, span, lap, seed, epochs)
    pred = bench.predict_models(query, {ARMS[5]: model})
    info = {"tau": tau, "pure_validation_risk": risk, "epochs": selected, "trace": trace,
            "gene_pairs": [[panel[i], panel[j]] for i, j in zip(rule.left.tolist(), rule.right.tolist())],
            "scRNA_graph": lap_info, "auxiliary_supported_modes": int(auxmask.sum()),
            "fit_input_rms": float(input_scale),
            "out_of_donor_anchor_splits": donor_splits, "refinement_seconds": time.monotonic() - turn}
    return pred, reference, info


def main():
    args = context.arguments(__doc__)
    start = time.monotonic()
    initial = gpu_telemetry(args.work / "gpu_telemetry.csv").get("samples", 0)
    report = context.settings(args)
    transfer = report["external_refit"]
    if ARMS[4] not in transfer["measured_arms"]:
        raise RuntimeError("S3 and S4 must finish before training the fused refiner")
    if ARMS[5] in transfer["measured_arms"]:
        return
    train, external, test, assays, bank = context.inputs(args, load_vectors=False)
    work = args.work / "benchmark"
    with np.load(args.work / "scRNA_GSE96583_profiles.npz", allow_pickle=False) as prior:
        profiles = dict(zip(prior["genes"], prior["profiles"]))
        report["hardware"]["scRNA_reference_summary"] = str(prior["metadata"].item())
    for row in report["folds"]:
        if "refiner" in row:
            continue
        i = row["fold"]
        fit, held, inner, val = context.split_for(row, train)
        specs = _specs(row["context_arms"]["outer"])
        _, _, tuning = _phase(bank, inner, val, [], assays, row["inner_panel"],
                              work / f"inner{i}.pt", specs, profiles, 4500 + i)
        pred, reference, details = _phase(
            bank, fit, [], held, assays, row["panel"], work / f"outer{i}.pt", specs, profiles,
            4600 + i, tau=tuning["tau"], epochs=tuning["epochs"],
        )
        bench._merge_rows(row["slides"], bench.score_models(bank, held, assays, row["panel"], pred, reference))
        row["refiner"] = {"tuning": tuning, "outer": details}
        bench._atomic_json(work / f"fold{i}.json", row)
        context.publish(args, report, start, "refiner", initial)
        print(f"S5 fold {i}/5 saved, PURE tau {details['tau']}, epochs {details['epochs']}", flush=True)

    panel = transfer["panel"]
    tau = float(np.median([r["refiner"]["outer"]["tau"] for r in report["folds"]]))
    epochs = int(np.median([r["refiner"]["outer"]["epochs"] for r in report["folds"]]))
    pred, reference, info = _phase(bank, train, [], test, assays, panel, work / "external.pt",
                                  _specs(transfer["context_arms"]), profiles, 4700, tau=tau, epochs=epochs)
    measured = {s.name: load_assay(s, args.work / "assays") for s in test}
    for cohort, slides in external.items():
        bench._merge_rows(transfer["slides"][cohort],
                          bench.score_models(bank, slides, measured, panel, pred, reference))
    transfer["refiner"] = info
    transfer["measured_arms"].append(ARMS[5])
    bench._atomic_json(work / "external.json", {"result": transfer, "audits": {
        k: report["native_assay_audit"][k] for k in external}})
    context.publish(args, report, start, "refiner", initial)
    print("S5 complete including frozen P08 and Meylan; all six arms measured", flush=True)


if __name__ == "__main__":
    main()
