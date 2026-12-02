"""Run the matched seven-arm Stage 2A real-data experiment on CUDA."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

os.environ.update(OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.baselines.models import constant, grouped_folds, import_cuda
from virtualst.baselines.strong import ALPHAS, DecoupledRidge, LinearHead, RidgeControls
from virtualst.data.loaders import ROOT, GeneMoments, audit_cohort, load_her2st, load_stnet, target
from virtualst.eval.metrics import aggregate, depth_probe, mean, record
from virtualst.models.morphofield import (CONTEXT_HIDDEN, DECAY, LR, MAX_EPOCHS, NEURAL_ARMS,
                                         PATIENCE, PROGRAMS, RELIABILITY, SCALES, SLIDE_BATCH,
                                         WIDTH, MorphoField, SpatialData)
from virtualst.models.paracrine_pde import CHANNELS, SWEEPS, field_statistics, summarize_pde

SEED = 42
PANELS = ("top250_mean", "top250_hvg")
ARMS = ("ConstantMean", "StrongSpotRidge", "StrongDecoupledRidge", *NEURAL_ARMS)
FULL = ARMS[-1]
CONTROLS = (ARMS[1], ARMS[2], ARMS[3])
MARKERS = {"ENSG00000111341": "MGP", "ENSG00000167996": "FTH1", "ENSG00000166710": "B2M",
           "ENSG00000171345": "KRT19", "ENSG00000224389": "C4B"}
OUTPUT = ROOT / "results/stage2a_morphofield"
METRICS = ("total_mse", "between_slide_bias_mse", "within_slide_mse", "within_pearson",
           "within_gene_median", "within_gene_gt_02", "within_gene_gt_03",
           "pooled_gene_mean", "within_r2", "overall_r2")


def metric_row(m):
    r = m["within_gene_r"]
    return [m[k] for k in METRICS[:4]] + [r["median"], r["percent_above"]["0.2"],
            r["percent_above"]["0.3"], m["pooled_gene_r"]["mean"], m["within_r2"], m["overall_r2"]]


def relative_gain(full, control, lower):
    if full is None or control is None or control == 0:
        return None
    return 100 * (control - full if lower else full - control) / abs(control)


def compare(rows):
    full = rows[FULL]
    result = {}
    for arm in CONTROLS:
        ref = rows[arm]
        gains = {key: relative_gain(a, b, j < 3) for j, (key, a, b) in
                 enumerate(zip(METRICS, metric_row(full), metric_row(ref)))}
        paired = {}
        for key, sign in (("total_mse", -1), ("within_pearson", 1)):
            counts = dict(win=0, loss=0, tie=0, undefined=0)
            for p, m in full["patients"].items():
                a, b = m[key], ref["patients"][p][key]
                label = "undefined" if a is None or b is None else (
                    "tie" if abs(a - b) <= 1e-12 else ("win" if sign * (a - b) > 0 else "loss"))
                counts[label] += 1
            paired[key] = counts
        result[arm] = dict(relative_gain_percent=gains, paired=paired)
    return result


def moran_recovery(stage1, metrics):
    report = {}
    for panel, profile in stage1["moran_profile"].items():
        ranked = sorted((g for g in profile if profile[g]["moran_patients"] >= 5),
                        key=lambda g: (profile[g]["moran_i"], g))
        q4 = list(np.array_split(ranked, 4)[-1])
        key = f"{panel}/log1p_cpm"
        historical = stage1["metrics"][key]["SpatialContextRidge"]["all"]["per_gene"]
        arms = {"Stage1-SpatialContextRidge": historical, **{
            arm: metrics[key][arm]["all"]["per_gene"] for arm in (*CONTROLS, FULL)}}
        report[panel] = dict(q4_genes=q4,
                             moran_i={g: profile[g]["moran_i"] for g in set(q4) | MARKERS.keys()},
                             r={arm: {g: genes.get(g, [None])[0] for g in set(q4) | MARKERS.keys()}
                                for arm, genes in arms.items()})
    return report


class Benchmark:
    def __init__(self, slides, stage1, torch):
        self.slides, self.stage1 = slides, stage1
        self.ridge = RidgeControls(slides, torch)
        self.spatial = SpatialData(slides, "cuda")
        self.moments = GeneMoments(slides, [s.library for s in slides])
        self.patients = self.ridge.patients

    def idx(self, patients):
        return np.flatnonzero(np.isin(self.patients, patients))

    def labels(self, idx):
        return {p: self.moments.rank(idx, p) for p in PANELS}

    def counts(self, i, genes):
        lookup = self.moments.columns[i]
        observed = np.array([g in lookup for g in genes])
        raw = np.full((len(self.slides[i].library), len(genes)), np.nan, dtype=np.float32)
        raw[:, observed] = self.slides[i].counts[:, [lookup[g] for g in genes[observed]]]
        return raw

    def pack(self, indices, labels):
        result = {}
        for i in indices:
            lib = self.slides[i].library
            result[i] = np.concatenate([target(self.counts(i, genes), lib, scale)
                                        for genes in labels.values() for scale in SCALES],
                                       axis=1, dtype=np.float32)
        return result

    def inner_data(self, inner):
        for t, v in inner:
            tr, val = self.idx(t), self.idx(v)
            genes = self.labels(tr)
            yield tr, val, self.pack(tr, genes), self.pack(val, genes)

    def fit_fold(self, train, inner, labels, fold):
        ridge = self.ridge
        choices = ridge.tune(self.inner_data(inner), len(PANELS) * len(SCALES))
        packed = self.pack(train, labels)
        baseline = ridge.fit("slide", train, packed, choices["slide"])
        controls = [constant(np.concatenate(list(packed.values()))),
                    ridge.fit("spot", train, packed, choices["spot"]),
                    DecoupledRidge(baseline, ridge.fit("spatial", train, packed, choices["spatial"]))]
        exposure = DecoupledRidge(ridge.fit("depth_slide", train, None, choices["depth_slide"]),
                                  ridge.fit("depth_spatial", train, None, choices["depth_spatial"]))
        tr, val = (self.idx(groups) for groups in inner[0])
        val_labels = self.labels(tr)
        neural, runs = {}, {}
        for p, (panel, genes) in enumerate(labels.items()):
            cols = slice(p * 750, (p + 1) * 750)
            sbase = LinearHead("slide", baseline.coef[:, cols], baseline.bias[cols])
            counts = {i: self.counts(i, genes) for i in train}
            scounts = {i: self.counts(i, val_labels[panel]) for i in tr}
            vcounts = {i: self.counts(i, val_labels[panel]) for i in val}
            ys = [dict(zip(SCALES, np.split(packed[i][:, cols], 3, axis=1))) for i in train]
            neural[panel], runs[panel] = {}, {}
            for arm, mode in NEURAL_ARMS.items():
                tick = perf_counter()
                seed = SEED + 100 * fold + p
                epoch, trajectory = self.spatial.fit(mode, tr, scounts, seed, validation=(val, vcounts))
                model = self.spatial.fit(mode, train, counts, seed, epochs=epoch)
                fit = MorphoField.calibrate(model, sbase, exposure, [self.slides[i] for i in train], ys)
                neural[panel][arm] = fit
                runs[panel][arm] = dict(epoch=epoch, validation_nll=trajectory, seed=seed,
                                        trainable_params=sum(x.numel() for x in model.parameters()
                                                             if x.requires_grad),
                                        zero_gamma_cpm=int(np.count_nonzero(fit.gamma_cpm == 0)))
                print(f"  {panel}/{arm} epoch {epoch}, {perf_counter() - tick:.1f}s", flush=True)
        return controls, neural, exposure, choices, runs

    def run(self, cohort):
        rows, pde, depths, folds, raw_mass = defaultdict(list), defaultdict(list), [], [], defaultdict(dict)
        outer = grouped_folds(self.patients, 5 if cohort == "STNet" else 8, SEED)
        for fold, (t, v) in enumerate(outer, 1):
            tick = perf_counter()
            train, test = self.idx(t), self.idx(v)
            inner = grouped_folds(t, 3, SEED + fold)
            labels = self.labels(train)
            provenance = dict(fold=fold, train_patients=list(t), test_patients=list(v),
                              train_slides=[self.slides[i].name for i in train],
                              test_slides=[self.slides[i].name for i in test],
                              inner_patient_folds=[[list(a), list(b)] for a, b in inner],
                              genes={p: g.tolist() for p, g in labels.items()})
            previous = self.stage1["folds"][fold - 1]
            if any(previous[k] != x for k, x in provenance.items()):
                raise ValueError(f"{cohort} fold {fold} differs from Stage 1")
            print(f"{cohort} {fold}/{len(outer)} held out {', '.join(v)}", flush=True)
            controls, neural, exposure, choices, runs = self.fit_fold(train, inner, labels, fold)
            for i in test:
                s = self.slides[i]
                args = s.embeddings, s.xy
                prediction = {arm: np.split(fit.predict(*args), 6, axis=1)
                              for arm, fit in zip(ARMS, controls)}
                estimated = exposure.predict(*args)
                depths.append(record(s, np.array(["log1p_library"]), self.ridge.depth[i],
                                     s.paired_rows(estimated)))
                for p, (panel, genes) in enumerate(labels.items()):
                    nn = {arm: fit.predict(*args) for arm, fit in neural[panel].items()}
                    for arm in tuple(NEURAL_ARMS)[1:]:
                        _, d = neural[panel][arm].spatial.query(*args, diagnostics=True)
                        pde[panel, arm].append(dict(slide=s.name, patient=s.patient, **field_statistics(d)))
                    raw = self.counts(i, genes)
                    observed = np.isfinite(raw).all(axis=0)
                    for j, scale in enumerate(SCALES):
                        truth = target(raw[:, observed], s.library, scale)
                        preds = {a: x[3 * p + j] for a, x in prediction.items()}
                        preds.update({a: x[scale] for a, x in nn.items()})
                        for arm, estimate in preds.items():
                            pred = s.paired_rows(estimate[:, observed])
                            if arm in NEURAL_ARMS and scale == "raw" and np.any(pred < 0):
                                raise ArithmeticError("Negative neural raw prediction")
                            rows[f"{panel}/{scale}", arm].append(record(s, genes[observed], truth, pred))
                            if arm == FULL and scale == "raw":
                                raw_mass[panel][s.name] = float(pred.sum() / truth.sum())
            folds.append(dict(**provenance, ridge_alpha=choices, neural=runs,
                              seconds=perf_counter() - tick))
            print(f"{cohort} fold {fold} completed in {perf_counter() - tick:.1f}s", flush=True)
        metrics = defaultdict(dict)
        disjoint = {"A1", "B1", "C1", "D1"}
        for (task, arm), rr in rows.items():
            metrics[task][arm] = {"all": aggregate(rr)}
            if cohort == "HER2ST":
                metrics[task][arm]["stnet_disjoint"] = aggregate([r for r in rr if r["slide"] in disjoint])
        return dict(folds=folds, metrics=metrics, depth=depth_probe(depths), raw_mass_ratio=raw_mass,
                    pde={f"{p}/{a}": summarize_pde(rr) for (p, a), rr in pde.items()},
                    comparisons={task: {subset: compare({a: m[subset] for a, m in arms.items()})
                                        for subset in arms[FULL]} for task, arms in metrics.items()},
                    moran=moran_recovery(self.stage1, metrics) if cohort == "STNet" else {})


ASSUMPTIONS = {
    "Cohorts and splits": "Manifest-backed Kaiko embeddings and native counts. STNet five patient folds and HER2ST eight section LOSO, seed 42. Three inner patient folds use seed 42 + outer fold (one-based). Fold IDs, slide membership and both outer panels must exactly match Stage 1 before fitting.",
    "Panels and exposure": "250 genes ranked by training-spot raw mean or population variance of log1p(10000 × count / native library). Recompute independently in each inner training fold. Retain every Stage 1 spot. H&E-only nodes remain in the graph. Missing held-out genes are excluded from scoring and missing inner validation genes have zero reliability.",
    "Constant and Ridge": f"Constant is the training-spot mean. Standardized Ridge uses penalties {ALPHAS} on the mean squared objective with an unpenalized intercept. Tune separately by task and component with pooled inner patient-macro MSE. Use the smallest alpha on ties.",
    "Linear components": "Spot uses local H&E. Slide baseline uses H&E mean and population SD and one target mean per slide, with total fit weight equal for each training patient. Spatial uses centered local, k=6 and k=18 mean H&E blocks and slide-centered targets. Spatial linear predictions carry zero intercept and sum with the slide baseline.",
    "Exposure head": "Log1p(native library) is fit with patient-weighted slide Ridge on mean H&E and separate relative-spot Ridge on centered H&E. Its prediction is centered over query H&E nodes for raw and log1p raw reconstruction. Exposure does not enter CPM prediction.",
    "Graph and PDE": f"Euclidean pixel XY and Stage 1 stable k=6 neighbors. Union of unordered edges, one weight per pair, g=1/(d/median edge distance+0.25). The same conductance is used in both directions. {CHANNELS} channels start at exp(log_len)=0.25. Initialize c=0 and run {SWEEPS} synchronous sweeps in float32 with the positive quadratic root. Use unit decay and unit uptake half-saturation. Isotropic uses p=1. NoSink uses b/a and retains receptor occupation for readout.",
    "Neural architecture": f"Concatenate local and within-slide relative H&E, LayerNorm across input features, then Linear–GELU to {WIDTH}. Secretion, receptor, symmetric permeability and intrinsic program maps are affine. Receptor modulation and the shared {PROGRAMS}-program gene decoder are bias-free. The context arm uses a {CONTEXT_HIDDEN}-unit GELU MLP on local z, mean six-neighbor z and their difference, replacing the PDE branch at closely matched capacity.",
    "Objective and optimizer": f"Mean over slides and expressed slide-genes of allocation cross-entropy, with log(max(native library,1)) as the observed training offset and reliability N/(N+{RELIABILITY:g}). The conditional allocation term is scale-invariant with fixed exposure and reliability, while recomputing reliability after rescaling changes the objective. AdamW lr={LR:g}, weight decay={DECAY:g} on all trainable parameters, PyTorch default layer initialization and AdamW betas/epsilon, no dropout, float32 deterministic CUDA, shuffled batches of {SLIDE_BATCH} intact slides.",
    "Early stopping": f"Use the first of the common three grouped inner folds for every neural arm, at most {MAX_EPOCHS} epochs, patience {PATIENCE}, strict decrease in patient-macro conditional loss, earliest minimum. Reset and refit on all outer training slides for the selected epoch count. Initialization and shuffle seed 42 + 100 × outer fold + zero-based panel index.",
    "Calibration": "Pool paired, within-slide centered outer-training contrasts, observations and predicted depths for per-gene intercept-free least squares, using in-sample outer-training predictions. CPM uses nonnegative gamma. Log1p raw uses nonnegative gamma and unconstrained beta on centered predicted depth. Near-zero normal-equation denominators (≤1e-12) give zero slope in the degenerate direction.",
    "Reconstruction": "CPM = alpha_cpm + gamma_cpm × delta. Log1p raw = alpha_lograw + v, where v = gamma_raw × delta + beta × relative predicted log depth. Raw = max(alpha_raw,0) × exp(v) / mean_H&E(exp(v)), evaluated with max subtraction. The raw mean is exactly the clipped raw Ridge baseline across all H&E spots. Linear arms use Ridge directly in each scale.",
    "Scoring": "Use Stage 1 metrics and patient macro-aggregation. Within r mean is the patient-macro mean; median and percentages use defined patient-averaged gene correlations. Pooled gene r uses pooled spots. Gain is the direction-corrected difference divided by absolute comparator value. Undefined correlations and gains at zero denominators are shown as em dash. Paired ties use 1e-12.",
    "Moran and HER2ST": "Freeze the exact Stage 1 log1p CPM Q4 from eligible genes (at least five patients with Moran I), sorted by Moran I then gene ID. Report the named markers independently. HER2ST models are trained within HER2ST, with A1–D1 reported as the STNet-disjoint assessment subset.",
    "Physical diagnostics": "Absolute residual is evaluated after the twelfth sweep on all held-out H&E nodes in each mode. Pool node-channel residuals and edge-channel gate values. Report length ranges over folds/channels and all channel values per slide in JSON. Divide decoded centered sum of squares between intrinsic and paracrine terms by allocating half of the cross term to each; these are signed variance contributions."
}


def markdown(result):
    def table(headers, rows):
        def cell(x):
            return "—" if x is None else f"{x:.7g}" if isinstance(x, (float, np.floating)) else str(x)
        return ["| " + " | ".join(row) + " |" for row in
                [headers, ["---"] * len(headers), *[[cell(x) for x in r] for r in rows]]]

    out = ["# Stage 2A MorphoField-ST", "",
           f"Completed on {result['gpu']} with PyTorch {result['torch']} in {result['seconds']:.1f} s.",
           "", "## Assumptions & Choices", "", *table(["Item", "Choice"], ASSUMPTIONS.items())]
    headers = ["Panel / scale", "Subset", "Arm", "Total MSE", "Mean-bias MSE", "Within MSE",
               "Within r", "Median", "% > .2", "% > .3", "Pooled gene r", "Within R²", "Overall R²"]
    for cohort in ("STNet", "HER2ST"):
        d = result[cohort]
        audit, depth = d["audit"], d["depth"]
        out += ["", f"## {cohort}", "",
                f"{len(audit['patients'])} patients, {len(audit['slides'])} slides, {audit['spots']:,} RNA spots, "
                f"{audit['zero_fraction']:.2%} zero counts. Patient median-library range "
                f"{audit['patient_median_library']['fold_range']:.2f}×.",
                f"Exposure log1p depth within r {depth['within_pearson']:.4f}, "
                f"across-slide mean r {depth['across_slide_mean_pearson']:.4f}.", "",
                *table(headers, ([task, subset, arm, *metric_row(m)] for task, arms in d["metrics"].items()
                                 for arm in ARMS for subset, m in arms[arm].items())), "",
                "### Full-model gains and paired patient results", "",
                *table(headers[:2] + ["Comparator"] + [h + " gain %" for h in headers[3:]] +
                       ["MSE W/L/T/U", "Within r W/L/T/U"],
                       ([task, subset, arm, *v["relative_gain_percent"].values(),
                         *["/".join(map(str, p.values())) for p in v["paired"].values()]]
                        for task, groups in d["comparisons"].items() for subset, arms in groups.items()
                        for arm, v in arms.items())), "", "### Held-out PDE diagnostics", "",
                *table(["Panel / arm", "Residual mean", "Residual max", "Slides ≥1e-4",
                        "Length min / med / max", "p mean", "p SD", "p10", "p90",
                        "Paracrine %", "Intrinsic %"],
                       ([key, m["residual_mean"], m["residual_max"], m["slides_above_1e_4"],
                         " / ".join(f"{v:.4f}" for v in m["length"].values()),
                         *m["permeability"].values(), 100 * m["paracrine_fraction"], 100 * m["intrinsic_fraction"]]
                        for key, m in d["pde"].items())), "", "### Full-model raw mass calibration", "",
                *table(["Panel", "Median predicted / observed", "Min", "Max"],
                       ([p, np.median(list(m.values())), min(m.values()), max(m.values())]
                        for p, m in d["raw_mass_ratio"].items()))]
        for p, m in d["moran"].items():
            out += ["", f"### Stage 1 Moran I Q4 recovery · {p}", "",
                    *table(["Gene / stratum", "Moran I", *m["r"]],
                           [[f"{symbol} / {g}", m["moran_i"][g], *[v[g] for v in m["r"].values()]]
                            for g, symbol in MARKERS.items()] +
                           [[f"Q4 mean r (n={len(m['q4_genes'])})", None,
                             *[mean([v[g] for g in m["q4_genes"]]) for v in m["r"].values()]]])]
    return "\n".join(out) + "\n"


def main():
    started = perf_counter()
    torch = import_cuda()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    stage1 = json.loads((ROOT / "results/stage1_audit_and_baselines.json").read_text(encoding="utf-8"))
    if stage1["stnet_library_mode"] != "native":
        raise ValueError("Stage 1 provenance must use native libraries")
    result = dict(stage="2A", status="complete", seed=SEED, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), assumptions=ASSUMPTIONS)
    for name, load in (("STNet", load_stnet), ("HER2ST", load_her2st)):
        print(f"Loading manifest-backed {name} data", flush=True)
        slides = load()
        result[name] = Benchmark(slides, stage1[name], torch).run(name)
        result[name]["audit"] = audit_cohort(slides)
        del slides
    result["seconds"] = perf_counter() - started
    payload = json.dumps(result, allow_nan=False)
    report = markdown(result)
    OUTPUT.with_suffix(".json").write_text(payload, encoding="utf-8")
    OUTPUT.with_suffix(".md").write_text(report, encoding="utf-8")
    print(f"Completed all Stage 2A arms in {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
