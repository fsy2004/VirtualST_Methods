"""One prospective artificial comparison + real-shape RNA-blind resource pilot."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.m1_operator_field import field_design, fit_field

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def operators(q):
    positive = q[:, 0] >= 0
    if positive.all() or not positive.any():
        raise ValueError("Prespecified artificial compartments unavailable")
    contrast = positive / positive.sum() - (~positive) / (~positive).sum()
    centered = q[:, 0] - q[:, 0].mean()
    gradient = centered / np.abs(centered).sum()
    return np.vstack((contrast, gradient))


def reports(field, a):
    return np.r_[a @ field, np.mean((field - field.mean()) ** 2)]


def main(card_path):
    started = time.perf_counter()
    process = psutil.Process()
    before_cpu = sum(process.cpu_times()[:2])
    card_path = ROOT / card_path
    card = json.loads(card_path.read_text(encoding="utf-8-sig"))
    for path, expected in card["source_locks"].items():
        if sha(ROOT / path) != expected:
            raise RuntimeError("Source lock mismatch: " + path)
    out = card_path.parent / "run01"
    out.mkdir(exist_ok=True)
    with (out / "invocation.json").open("x", encoding="utf-8") as stream:
        json.dump({"card_sha256": sha(card_path), "argv": sys.argv,
                   "attempt": 1, "new_real_RNA_read": False}, stream, indent=2)
    peak = process.memory_info().rss

    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        if (time.perf_counter() - started > card["wall_cap_seconds"] or
            sum(process.cpu_times()[:2]) - before_cpu > card["cpu_cap_seconds"] or
            peak > card["memory_cap_bytes"]):
            raise RuntimeError("Resource cap exceeded")

    # One deterministic generation per regime; patient split fixed in advance.
    rng = np.random.default_rng(card["seed"])
    rows, regime_results = [], {}
    fit_count, tune_count, test_count = card["patient_counts"]
    for regime in card["regimes"]:
        patients = []
        for index in range(fit_count + tune_count + test_count):
            q = rng.uniform(-1, 1, (card["native_sites"], 2))
            q[:, 1] = np.clip(q[:, 1] + rng.uniform(-.6, .6), -1.5, 1.5)
            a = operators(q)
            x = field_design(q)
            if regime == "supportive_constructed":
                # Exactly in the candidate span: a software/approximation witness.
                b = np.zeros(x.shape[1]); b[:3] = [.4, .2, -.1]
                b[3:] = np.linspace(-1.8, 1.8, x.shape[1] - 3)
                latent = x @ b
            elif regime == "null_local_linear":
                latent = .3 + .9 * q[:, 0] - .4 * q[:, 1]
            elif regime == "adverse_high_frequency":
                latent = .2 * q[:, 0] + 1.2 * np.sin(7 * q[:, 0]) + .7 * np.cos(7 * q[:, 1])
            else:
                raise ValueError("Unknown regime")
            observed = latent + rng.normal(0, .25, len(q)) + rng.normal(0, .2)
            patients.append((q, a, latent, observed))
        regime_rows = {}
        for family in card["families"]:
            base = "coupled" if family == "coupled_native_ablation" else family
            report_weight = 0. if family == "coupled_native_ablation" else card["report_weight"]
            designs = [field_design(p[0], family=base) for p in patients]
            targets = [p[3] for p in patients[:fit_count]]
            bank = [p[1] for p in patients[:fit_count]]
            tuning = []
            for ridge in card["ridges"]:
                coefficient = fit_field(designs[:fit_count], targets, ridge=ridge,
                                        operators=bank, report_weight=report_weight)
                score = np.mean([np.mean((patients[i][1] @ (designs[i] @ coefficient - patients[i][3])) ** 2)
                                 for i in range(fit_count, fit_count + tune_count)])
                tuning.append((float(score), ridge, coefficient))
                guard()
            _, selected, coefficient = min(tuning, key=lambda item: (item[0], item[1]))
            # No refit on tune. One frozen common field for all report types.
            errors = []
            for i in range(fit_count + tune_count, len(patients)):
                _, a, latent, _ = patients[i]
                field = designs[i] @ coefficient
                truth, predicted = reports(latent, a), reports(field, a)
                error = (predicted - truth) ** 2
                errors.append(error)
                rows.append({"regime": regime, "family": family, "patient": i,
                             "truth_reports": truth.tolist(), "predicted_reports": predicted.tolist(),
                             "squared_errors": error.tolist(), "native_mse": float(np.mean((field-latent)**2))})
            regime_rows[family] = {"selected_ridge": selected,
                                  "tune_scores": [{"ridge": v[1], "score": v[0]} for v in tuning],
                                  "features": designs[0].shape[1],
                                  "mean_report_squared_errors": np.mean(errors, axis=0).tolist()}
        regime_results[regime] = regime_rows

    # Reuse hash-bound lawful H&E embeddings, never count files or numeric RNA.
    receipt_path = ROOT / card["encoder_receipt"]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    shape_rows = []
    for item in receipt["sections"]:
        path = ROOT / item["array_path"]
        if sha(path) != item["array_sha256"]:
            raise RuntimeError("Frozen H&E array mismatch")
        stage = time.perf_counter()
        q = np.tanh(np.load(path)["embeddings"][:, :2])
        x = field_design(q)
        # Artificial amplitude only. No real model fitting or RNA evaluation.
        field = x @ np.linspace(-.1, .1, x.shape[1])
        shape_rows.append({"section": item["section"], "sites": len(q),
                           "features": x.shape[1], "wall_seconds": time.perf_counter()-stage,
                           "field_finite": bool(np.isfinite(field).all()), "RNA_read": False})
        guard()
    result = {"schema": "virtualst.operator_knownlaw.v1", "decision": "COMPUTATIONAL_ONLY_REAL_ENTRY_CLOSED",
              "card_sha256": sha(card_path), "regimes": regime_results,
              "patient_rows": rows, "RNA_blind_shape_pilot": shape_rows,
              "wall_seconds": time.perf_counter()-started,
              "cpu_seconds": sum(process.cpu_times()[:2])-before_cpu,
              "peak_sampled_process_bytes": peak,
              "limits": "Artificial latent-field reports; supportive DGP belongs to candidate span. Fixed seed, no retries/refit/test-driven selection. Same modes ridge identity is established separately. No real efficacy, observation likelihood fit, calibration, biological evidence or S5 pass."}
    (out / "summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if sum(p.stat().st_size for p in out.iterdir()) > card["output_cap_bytes"]:
        raise RuntimeError("Output cap exceeded")
    print(json.dumps({k:result[k] for k in ("decision","wall_seconds","cpu_seconds","peak_sampled_process_bytes")}))


if __name__ == "__main__":
    main(sys.argv[1])
