"""Run patient-held-out and frozen external dual-FM comparisons on AutoDL."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.baselines.dualfm_ridge import fit_full_ridge, slide_weights
from virtualst.baselines.models import grouped_folds, neighbors
from virtualst.data.dualfm_assays import assay_audit, load_assay, rank_hvg, target
from virtualst.data.dualfm_cohorts import load_histology_cohort
from virtualst.eval.dualfm_report import ARMS, extraction_summary, gpu_telemetry, write_dualfm_report
from virtualst.eval.v4_metrics import physical_edges, slide_metrics
from virtualst.models.dualfm_mist import fit_mist


class FeatureBank:
    def __init__(self, slides, root, neighbor_count=8, load_vectors=True):
        self.vectors, self.graphs, self.neighbors, self.morphology = {}, {}, {}, {}
        for slide in slides:
            path = root / slide.cohort / slide.name
            if not (path / "receipt.json").is_file():
                raise ValueError(f"{slide.name}: feature extraction did not finish")
            if (not np.array_equal(np.load(path / "ids.npy", allow_pickle=False), slide.ids)
                    or not np.array_equal(np.load(path / "xy.npy", allow_pickle=False), slide.xy)):
                raise ValueError(f"{slide.name}: image and count coordinates are not aligned")
            m = np.load(path / "midnight.npy", mmap_mode="r", allow_pickle=False)
            p = np.load(path / "phikon.npy", mmap_mode="r", allow_pickle=False)
            if load_vectors:
                flat = torch.empty((len(m), (m[0].size + p[0].size)), dtype=torch.float16, device="cuda")
                for offset, arr in ((0, m), (m[0].size, p)):
                    values = arr.reshape(len(arr), -1)
                    for i in range(0, len(arr), 512):
                        data = torch.from_numpy(values[i:i+512].copy())
                        flat[i:i+len(data), offset:offset+values.shape[1]].copy_(data)
                self.vectors[slide.name] = flat
            nn = neighbors(np.asarray(slide.xy, dtype=np.float64), neighbor_count)
            self.neighbors[slide.name] = torch.as_tensor(nn, device="cuda")
            self.morphology[slide.name] = np.asarray(m[:, 0, 1, 0], dtype=np.float32)
            self.graphs[slide.name] = physical_edges(nn[:, :6], self.morphology[slide.name])
            if load_vectors:
                print(f"loaded FP16 feature matrix: {slide.cohort}/{slide.name} {tuple(flat.shape)}", flush=True)

    def single(self, name):
        return self.vectors[name][:, :2 * 18 * 1536]

    def dual(self, name):
        return self.vectors[name]


def train_targets(slides, assays, panel):
    values = {}
    for slide in slides:
        truth, available = target(assays[slide.name], panel)
        if not available.all():
            raise ValueError(f"{slide.name}: missing training panel genes")
        values[slide.name] = torch.as_tensor(truth, device="cuda")
    return values


def patient_training_reference(slides, targets):
    mean = sum(w * targets[s.name].mean(0) for s, w in zip(slides, slide_weights(slides)))
    all_truth = torch.cat([targets[s.name] for s in slides])
    ranges = torch.diff(torch.quantile(all_truth, mean.new_tensor((.01, .99)), dim=0), dim=0)[0].clamp_min(1)
    return mean.cpu().numpy(), ranges.cpu().numpy()


@torch.inference_mode()
def predict_models(slides, predictors):
    predictions = {}
    for s in slides:
        name = s.name
        raw = {arm: predict(name) for arm, predict in predictors.items()}
        if not all(bool(torch.isfinite(item).all()) for item in raw.values()):
            raise FloatingPointError(f"{name}: nonfinite predictions")
        predictions[name] = {arm: item.cpu().numpy() for arm, item in raw.items()}
    return predictions


def score_models(bank, slides, assays, panel, predictions, reference):
    mean, ranges = reference
    rows = []
    for s in slides:
        assay = assays[s.name]
        truth, available = target(assay, panel)
        if not np.any(available):
            raise ValueError(f"{s.name}: external assay shares no output genes")
        eligible = assay.depth > 0
        if np.count_nonzero(eligible) < 2:
            raise ValueError(f"{s.name}: fewer than two spots have a defined native target")
        graph = bank.graphs[s.name]
        if not eligible.all():
            final_cls = bank.morphology[s.name]
            graph = physical_edges(neighbors(np.asarray(s.xy[eligible], dtype=np.float64), 6),
                                   final_cls[eligible])
        measured = np.asarray(panel)[available].tolist()
        row = {"slide": s.name, "patient": s.patient, "spots": int(eligible.sum()),
               "predicted_spots": len(s.ids),
               "zero_library_excluded_from_scoring": int((~eligible).sum()) - len(assay.missing_spots),
               "missing_native_assay_spots": list(assay.missing_spots),
               "assayed_hvgs": measured, "assayed_hvg50": int(available[:50].sum()),
               "scores": {}, "by_gene_ordered_as_assayed_hvgs": {}}
        for arm, pred in predictions[s.name].items():
            stats, by_gene = slide_metrics(pred[eligible][:, available], truth[eligible], graph,
                                           mean[available], ranges[available],
                                           (np.arange(len(panel)) < 50)[available])
            if not np.isclose(stats["total_mse"], stats["bias_mse"] + stats["within_mse"], rtol=1e-10):
                raise FloatingPointError(f"{s.name}: MSE decomposition failed")
            row["scores"][arm] = stats
            row["by_gene_ordered_as_assayed_hvgs"][arm] = by_gene
        rows.append(row)
    return rows


def tune_split(index, fit):
    seed = 42 + index
    donors = sorted({s.patient for s in fit})
    val_donors = set(np.random.default_rng(seed).choice(donors, 3, replace=False))
    inner = [s for s in fit if s.patient not in val_donors]
    val = [s for s in fit if s.patient in val_donors]
    return donors, val_donors, inner, val


def ridge_predictors(bank, ridge):
    return {ARMS[0]: lambda name: ridge[0](bank.single(name)),
            ARMS[1]: lambda name: ridge[1](bank.dual(name))}


def fit_ridge_fold(index, fit, held, assays, bank):
    start = time.monotonic()
    donors, val_donors, inner, val = tune_split(index, fit)
    panel_inner = rank_hvg([assays[s.name] for s in inner])
    y_inner = train_targets(fit, assays, panel_inner)
    penalties = []
    for getter in (bank.single, bank.dual):
        tuner, alpha = fit_full_ridge(getter, y_inner, inner, val)
        penalties.append(alpha)
        del tuner
        print(f"fold {index} tuned Ridge ({alpha})", flush=True)
    del y_inner
    panel = rank_hvg([assays[s.name] for s in fit])
    y = train_targets(fit, assays, panel)
    ridge = [fit_full_ridge(getter, y, fit, fixed=alpha)[0]
             for getter, alpha in zip((bank.single, bank.dual), penalties)]
    preds = predict_models(held, ridge_predictors(bank, ridge))
    rows = score_models(bank, held, assays, panel, preds, patient_training_reference(fit, y))
    return {"fold": index, "train_patients": donors, "inner_validation_patients": sorted(val_donors),
            "held_patients": sorted({s.patient for s in held}), "inner_panel": panel_inner, "panel": panel,
            "ridge_penalties": penalties, "ridge_seconds": time.monotonic() - start, "slides": rows}


def _merge_rows(old, new):
    by_slide = {row["slide"]: row for row in new}
    for row in old:
        newer = by_slide[row["slide"]]
        if row["assayed_hvgs"] != newer["assayed_hvgs"]:
            raise ValueError(f"{row['slide']}: model arms have different score panels")
        for key in ("scores", "by_gene_ordered_as_assayed_hvgs"):
            row[key].update(newer[key])


def add_mist_fold(row, fit, held, assays, bank, epochs):
    start = time.monotonic()
    index = row["fold"]
    _, _, inner, val = tune_split(index, fit)
    y_inner = train_targets(fit, assays, row["inner_panel"])
    mist_inner, best, trace = fit_mist(bank.dual, y_inner, bank.neighbors, inner, val, 4200 + index, epochs)
    del mist_inner, y_inner
    panel = row["panel"]
    y = train_targets(fit, assays, panel)
    mist, _, refit_trace = fit_mist(bank.dual, y, bank.neighbors, fit, [], 4300 + index, best)
    preds = predict_models(held, {ARMS[2]: lambda name: mist(bank.dual(name), bank.neighbors[name])})
    rows = score_models(bank, held, assays, panel, preds, patient_training_reference(fit, y))
    _merge_rows(row["slides"], rows)
    row.update(mist_best_epoch=best, mist_inner_trace=trace, mist_refit_trace=refit_trace,
               mist_seconds=time.monotonic() - start)


def fit_external(slides, external, assays, assay_root, bank, folds, transfer, stage):
    start = time.monotonic()
    panel = transfer["panel"] if transfer else rank_hvg([assays[s.name] for s in slides])
    y = train_targets(slides, assays, panel)
    if stage == "ridge":
        penalties = np.median([row["ridge_penalties"] for row in folds], axis=0).tolist()
        ridge = [fit_full_ridge(getter, y, slides, fixed=alpha)[0]
                 for getter, alpha in zip((bank.single, bank.dual), penalties)]
        predictors = ridge_predictors(bank, ridge)
    else:
        epochs = int(np.median([row["mist_best_epoch"] for row in folds]))
        mist, _, trace = fit_mist(bank.dual, y, bank.neighbors, slides, [], 4400, epochs)
        predictors = {ARMS[2]: lambda name: mist(bank.dual(name), bank.neighbors[name])}
    ref = patient_training_reference(slides, y)
    query = [s for slides_in_cohort in external.values() for s in slides_in_cohort]
    preds = predict_models(query, predictors)
    ext_assays = {s.name: load_assay(s, assay_root) for s in query}
    scores = {k: score_models(bank, v, ext_assays, panel, preds, ref) for k, v in external.items()}
    audits = {k: [assay_audit(ext_assays[s.name]) for s in v] for k, v in external.items()}
    if stage == "ridge":
        transfer = {"panel": panel, "ridge_penalties": penalties, "measured_arms": list(ARMS[:2]),
                    "ridge_seconds": time.monotonic() - start, "slides": scores}
    else:
        for cohort, rows in scores.items():
            _merge_rows(transfer["slides"][cohort], rows)
        transfer.update(mist_refit_epochs=epochs, mist_trace=trace, measured_arms=list(ARMS[:3]),
                        mist_seconds=time.monotonic() - start)
    return transfer, audits


def _atomic_json(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(file)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    work = args.work
    assay_root = work / "assays"
    feature_root = work / "features"
    telemetry = work / "gpu_telemetry.csv"
    extraction = extraction_summary(feature_root / "extraction.json", telemetry)
    if extraction is None or set(extraction["cohorts"]) != {"STNet", "HER2ST", "P08", "Meylan"}:
        raise RuntimeError("Complete all four extraction cohorts before starting the study")
    hardware = {"gpu": torch.cuda.get_device_name(), "gpu_total_mib": round(
        torch.cuda.get_device_properties(0).total_memory / 2**20),
        "cpu_cgroup": Path("/sys/fs/cgroup/cpu.max").read_text().split(),
        "memory_cgroup_bytes": int(Path("/sys/fs/cgroup/memory.max").read_text()),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "nvidia_smi": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
    }
    training = load_histology_cohort(args.root, work, "STNet")
    external = {k: load_histology_cohort(args.root, work, k) for k in ("P08", "Meylan")}
    assays = {s.name: load_assay(s, assay_root) for s in training}
    audits = {"STNet": [assay_audit(a) for a in assays.values()]}
    folds, transfer = [], {}
    write_dualfm_report(args.report, extraction, audits, folds, transfer, hardware)
    initial_samples = extraction["gpu_telemetry_sampled"].get("samples", 0)

    def publish():
        hardware["benchmark_wall_seconds"] = time.monotonic() - start
        hardware["benchmark_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        hardware["benchmark_gpu_telemetry"] = gpu_telemetry(telemetry, initial_samples)
        write_dualfm_report(args.report, extraction, audits, folds, transfer, hardware)

    bank = FeatureBank([*training, *(s for v in external.values() for s in v)], feature_root)
    checkpoints = work / "benchmark"
    checkpoints.mkdir(exist_ok=True)
    external_path = checkpoints / "external.json"
    split = []
    for index, (train_ids, test_ids) in enumerate(grouped_folds([s.patient for s in training], 5, 42), 1):
        fit = [s for s in training if s.patient in train_ids]
        held = [s for s in training if s.patient in test_ids]
        path = checkpoints / f"fold{index}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["train_patients"] != list(train_ids) or row["held_patients"] != list(test_ids):
                raise ValueError(f"{path}: saved fold patients differ from run design")
        else:
            row = fit_ridge_fold(index, fit, held, assays, bank)
            _atomic_json(path, row)
        folds.append(row)
        split.append((fit, held, path))
        publish()
        print(f"Ridge fold {index}/5 saved: {len(held)} slides, {len(test_ids)} patients", flush=True)

    if external_path.exists():
        saved = json.loads(external_path.read_text(encoding="utf-8"))
        transfer, external_audits = saved["result"], saved["audits"]
    else:
        transfer, external_audits = fit_external(training, external, assays, assay_root, bank, folds, {}, "ridge")
        _atomic_json(external_path, {"result": transfer, "audits": external_audits})
    audits.update(external_audits)
    publish()
    print("S0-S1 benchmark complete, including both frozen external cohorts", flush=True)

    for row, (fit, held, path) in zip(folds, split):
        if "mist_best_epoch" not in row:
            add_mist_fold(row, fit, held, assays, bank, args.epochs)
            _atomic_json(path, row)
        publish()
        print(f"MIST fold {row['fold']}/5 saved", flush=True)

    if ARMS[2] not in transfer["measured_arms"]:
        transfer, external_audits = fit_external(training, external, assays, assay_root, bank, folds, transfer, "mist")
        _atomic_json(external_path, {"result": transfer, "audits": external_audits})
        audits.update(external_audits)
    publish()
    print("S0-S2 benchmark complete, including both frozen external cohorts", flush=True)


if __name__ == "__main__":
    main()
