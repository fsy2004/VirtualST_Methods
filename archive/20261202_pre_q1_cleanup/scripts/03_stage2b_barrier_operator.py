"""Run the Stage 2B nested patient-grouped five-arm benchmark."""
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

from virtualst.baselines.models import grouped_folds, import_cuda
from virtualst.baselines.strong import ALPHAS, DecoupledRidge, RidgeControls
from virtualst.data.loaders import ROOT, GeneMoments, audit_cohort, load_her2st, load_stnet, read_json, target
from virtualst.eval.metrics import aggregate, mean, record
from virtualst.models.barrier_operator import (
    DESIGNS, DOFS, ETAS, BarrierPredictor, ImageDesign, TrainingDesign, center, shrinkage,
)

SEED = 42
PANELS = ("top250_mean", "top250_hvg")
SCALES = ("log1p_cpm", "log1p_raw", "raw")
TASKS = tuple(f"{panel}/{scale}" for panel in PANELS for scale in SCALES)
COLS = [slice(250 * i, 250 * (i + 1)) for i in range(len(TASKS))]
ARMS = ("StrongDecoupledRidge", "IsotropicField", "BarrierField",
        "BarrierInteraction", "WholeTranscriptomePrior")
ARM_DESIGNS = (*DESIGNS, DESIGNS[-1])
GRID = {arm: [(h, eta) for h in DOFS for eta in (ETAS if arm == 5 else (0.,))]
        for arm in range(2, 6)}
COMPARISONS = ((5, 1), (2, 1), (3, 2), (4, 3), (5, 4))
MARKERS = {"ENSG00000111341": "MGP", "ENSG00000167996": "FTH1", "ENSG00000166710": "B2M",
           "ENSG00000171345": "KRT19", "ENSG00000224389": "C4B"}
DEPTHS = ("1-500", "501-3440", ">3440", "count_top_1pct")
RIDGE_KINDS = ("slide", "spatial")
DISJOINT = {"A1", "B1", "C1", "D1"}
OUTPUT = ROOT / "results/stage2b_barrier_operator"


def metric_row(m):
    r = m["within_gene_r"]
    return (m["total_mse"], m["between_slide_bias_mse"], m["within_slide_mse"], m["within_pearson"],
            r["median"], r["percent_above"]["0.2"], r["percent_above"]["0.3"],
            m["pooled_gene_r"]["mean"], m["within_r2"], m["overall_r2"])


def paired_attribution(arms):
    rng = np.random.default_rng(SEED)
    ids = sorted(arms[ARMS[0]]["all"]["patients"])
    if len(ids) != 23:
        raise ValueError("STNet attribution requires all 23 patients")
    draw = rng.integers(0, len(ids), size=(10_000, len(ids)))
    output = {}
    for arm, control in COMPARISONS:
        a, b = (arms[ARMS[j - 1]]["all"]["patients"] for j in (arm, control))
        comparison = {}
        for label, metric in (("delta_r", "within_pearson"), ("delta_mse_percent", "total_mse"),
                              ("delta_within_r2", "within_r2")):
            valid = np.array([a[p][metric] is not None and b[p][metric] is not None and
                              (label != "delta_mse_percent" or b[p][metric] > 0) for p in ids])
            x = np.array([a[p][metric] for p, keep in zip(ids, valid) if keep])
            y = np.array([b[p][metric] for p, keep in zip(ids, valid) if keep])
            delta = 100 * (y - x) / y if label == "delta_mse_percent" else x - y
            win, loss = int((delta > 1e-12).sum()), int((delta < -1e-12).sum())
            indices = draw if valid.all() else np.random.default_rng(SEED).integers(
                0, len(delta), size=(10_000, len(delta)))
            comparison[label] = dict(
                mean=float(delta.mean()), ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
                win=win, loss=loss, tie=len(delta) - win - loss, undefined=int((~valid).sum()),
                per_patient=dict(zip(np.array(ids)[valid], delta.tolist())))
            if label == "delta_mse_percent":
                macro_draws = 100 * (1 - x[indices].mean(axis=1) / y[indices].mean(axis=1))
                comparison["macro_mse_gain_percent"] = dict(
                    mean=float(100 * (1 - x.mean() / y.mean())),
                    ci95=np.quantile(macro_draws, [.025, .975]).tolist(),
                    win=win, loss=loss, tie=len(delta) - win - loss, undefined=int((~valid).sum()))
        output[f"{arm}-{control}"] = comparison
    return output


def moran_summary(stage1, metrics, rows):
    output = {}
    for panel, profile in stage1["moran_profile"].items():
        ranked = sorted((g for g in profile if profile[g]["moran_patients"] >= 5),
                        key=lambda g: (profile[g]["moran_i"], g))
        q4 = np.array_split(ranked, 4)[-1].tolist()
        task = metrics[f"{panel}/log1p_cpm"]
        output[panel] = {}
        for arm, groups in task.items():
            data = groups["all"]["per_gene"]
            scored, defined = defaultdict(set), defaultdict(set)
            for row in rows[f"{panel}/log1p_cpm", arm]:
                for gene, r in zip(row["genes"], row["r"]):
                    scored[gene].add(row["patient"])
                    if np.isfinite(r):
                        defined[gene].add(row["patient"])
            support = {
                g: dict(r=data.get(g, [None])[0], r_patients=len(defined[g]),
                        scored_patients=len(scored[g]), scored_slides=data[g][3] if g in data else 0,
                        moran_i=profile.get(g, {}).get("moran_i"),
                        moran_patients=profile.get(g, {}).get("moran_patients", 0))
                for g in sorted(set(q4) | MARKERS.keys())}
            q4_values = [support[g] for g in q4]
            output[panel][arm] = dict(
                q4=dict(r=mean([a["r"] for a in q4_values]), genes=len(q4),
                        defined_genes=sum(a["r"] is not None for a in q4_values),
                        r_patients=len(set().union(*(defined[g] for g in q4))),
                        scored_patients=len(set().union(*(scored[g] for g in q4))),
                        scored_patient_gene_pairs=sum(a["scored_patients"] for a in q4_values),
                        defined_patient_gene_pairs=sum(a["r_patients"] for a in q4_values),
                        per_gene={g: support[g] for g in q4}),
                markers={symbol: dict(gene_id=gene, **support[gene]) for gene, symbol in MARKERS.items()})
    return output


def fold_diagnostics(fit, query):
    fields = {key: max(e for row in query.values()
                       for e in row["cholesky_relative_residual"][key])
              for key in ("isotropic", "barrier")}
    rms = {key: [row["q_query_rms"][key] for row in query.values()] for key in DESIGNS}
    return dict(**fit.diagnostics, query_slides=query, cholesky_max_by_field=fields,
                cholesky_max_relative_residual=max(fields.values()),
                q_query_rms={key: dict(mean=float(np.mean(values)), max=max(values))
                             for key, values in rms.items()})


class Benchmark:
    def __init__(self, name, slides, stage1, stage2a, torch):
        self.name, self.slides, self.stage1, self.stage2a = name, slides, stage1, stage2a
        self.ridge = RidgeControls(slides, torch)
        self.torch = torch
        self.moments = GeneMoments(slides, [s.library for s in slides])
        self.folds = self.check_splits()
        self.images = [ImageDesign.from_image(s.embeddings, s.xy,
                                             self.ridge.features["spatial"][i] if s.paired is None else None)
                       for i, s in enumerate(slides)]

    def indices(self, patients):
        return np.flatnonzero(np.isin(self.ridge.patients, patients))

    def labels(self, indices):
        return {p: self.moments.rank(indices, p) for p in PANELS}

    def check_splits(self):
        slides = self.slides
        outer = grouped_folds(self.ridge.patients, 5 if self.name == "STNet" else 8, SEED)
        folds = []
        for fold, (tr, te) in enumerate(outer, 1):
            train, test = self.indices(tr), self.indices(te)
            inner = grouped_folds(tr, 3, SEED + fold)
            labels = self.labels(train)
            provenance = dict(fold=fold, train_patients=list(tr), test_patients=list(te),
                              train_slides=[slides[i].name for i in train],
                              test_slides=[slides[i].name for i in test],
                              inner_patient_folds=[[list(a), list(b)] for a, b in inner],
                              genes={p: g.tolist() for p, g in labels.items()})
            for previous in (self.stage1["folds"][fold - 1], self.stage2a["folds"][fold - 1]):
                if any(previous[k] != value for k, value in provenance.items()):
                    raise ValueError(f"{self.name} fold {fold} differs from Stage 1 or 2A")
            folds.append((train, test, inner, labels, provenance))
        return folds

    def counts(self, i, genes):
        lookup, s = self.moments.columns[i], self.slides[i]
        keep = np.array([g in lookup for g in genes])
        raw = np.full((len(s.library), len(genes)), np.nan, dtype=np.float32)
        raw[:, keep] = s.counts[:, [lookup[g] for g in genes[keep]]]
        return raw

    def pack(self, indices, labels):
        return {i: np.concatenate([target(self.counts(i, genes), self.slides[i].library, scale)
                                  for genes in labels.values() for scale in SCALES], axis=1, dtype=np.float32)
                for i in indices}

    def fit_baseline(self, train, packed, alphas):
        return DecoupledRidge(*(self.ridge.fit(kind, train, packed, alphas[kind]) for kind in RIDGE_KINDS))

    def predict_baseline(self, baseline, i):
        s = self.slides[i]
        spatial = self.images[i].spatial @ baseline.spatial.coef + baseline.spatial.bias
        return baseline.slide.predict(s.embeddings, s.xy) + spatial

    def inner_baseline_alphas(self, patients, seed):
        """Tune each Stage 2A Ridge component exclusively within the inner training patients."""
        torch, ridge = self.torch, self.ridge
        scores = {k: np.zeros((len(ALPHAS), len(TASKS))) for k in RIDGE_KINDS}
        splits = grouped_folds(patients, 3, seed)
        for tr, va in splits:
            train, val = self.indices(tr), self.indices(va)
            labels = self.labels(train)
            y, v = self.pack(train, labels), self.pack(val, labels)
            for kind in RIDGE_KINDS:
                actual = torch.as_tensor(ridge.responses(kind, val, v), device="cuda")
                x = torch.as_tensor(np.concatenate([ridge.features[kind][i] for i in val]), device="cuda")
                groups = ridge.patients[val]
                if kind == "spatial":
                    groups = np.repeat(groups, ridge.spots[val])
                masks = [torch.as_tensor(groups == g, device="cuda") for g in va]
                for j, (_, coef, bias) in enumerate(ridge.path(kind, train, ridge.responses(kind, train, y),
                                                              ALPHAS)):
                    estimate = x @ torch.as_tensor(coef, device="cuda") + torch.as_tensor(bias, device="cuda")
                    error = (estimate - actual).square().reshape(-1, len(TASKS), 250)
                    scores[kind][j] += torch.stack([torch.nanmean(error[m], dim=(0, 2)) for m in masks]
                                                   ).nansum(dim=0).cpu().numpy()
        return {k: [ALPHAS[j] for j in np.argmin(a, axis=0)] for k, a in scores.items()}

    def strata_metadata(self):
        hist = {p: np.zeros(0, dtype=np.int64) for p in PANELS}
        for _, test, _, labels, _ in self.folds:
            for i in test:
                for panel, genes in labels.items():
                    raw = self.counts(i, genes)
                    counts = np.bincount(raw[np.isfinite(raw)].astype(np.int64))
                    if len(counts) > len(hist[panel]):
                        hist[panel] = np.pad(hist[panel], (0, len(counts) - len(hist[panel])))
                    hist[panel][:len(counts)] += counts
        info = {}
        for panel, counts in hist.items():
            n = int(counts.sum())
            requested = (n + 99) // 100
            cutoff = len(counts) - 1 - int(np.searchsorted(np.cumsum(counts[::-1]), requested))
            info[panel] = dict(cutoff=cutoff, requested_entries=requested, observed_entries=n,
                               included_entries=int(counts[cutoff:].sum()))
        return info

    def score_slide(self, rows, strata, predictions, i, labels, arm, tail=None):
        slide = self.slides[i]
        pred = slide.paired_rows(predictions)
        for p, (panel, genes) in enumerate(labels.items()):
            raw = self.counts(i, genes)
            observed = np.isfinite(raw).all(axis=0)
            raw, names = raw[:, observed], genes[observed]
            for j, scale in enumerate(SCALES):
                task = f"{panel}/{scale}"
                y = target(raw, slide.library, scale)
                estimate = pred[:, COLS[3 * p + j]][:, observed]
                rows[task, arm].append(record(slide, names, y, estimate))
                if tail is not None:
                    lib = slide.library
                    masks = ((lib >= 1) & (lib <= 500), (lib >= 501) & (lib <= 3440), lib > 3440,
                             raw >= tail[panel]["cutoff"])
                    sq = (y - estimate) ** 2
                    for name, mask in zip(DEPTHS, masks):
                        part = sq[mask]
                        if part.size:
                            strata[task, arm, name].append(
                                (slide.patient, float(part.sum()), int(part.size), int(mask.sum())))

    def summarize(self, rows):
        metrics = defaultdict(dict)
        for (task, arm), rr in rows.items():
            metrics[task][arm] = {"all": aggregate(rr)}
            if self.name == "HER2ST":
                metrics[task][arm]["stnet_disjoint"] = aggregate([r for r in rr if r["slide"] in DISJOINT])
        return metrics

    def verify_baseline(self):
        rows, strata, baselines = defaultdict(list), defaultdict(list), []
        tail = self.strata_metadata() if self.name == "STNet" else None
        for train, test, _, labels, provenance in self.folds:
            alpha = self.stage2a["folds"][provenance["fold"] - 1]["ridge_alpha"]
            baseline = self.fit_baseline(train, self.pack(train, labels), alpha)
            baselines.append(baseline)
            for i in test:
                self.score_slide(rows, strata, self.predict_baseline(baseline, i), i, labels, ARMS[0], tail)
        result = self.summarize(rows)
        differences = {}
        for task, arms in result.items():
            for subset, actual in arms[ARMS[0]].items():
                ref = self.stage2a["metrics"][task][ARMS[0]][subset]
                diffs = [abs(a - b) if a is not None and b is not None else
                         0. if a is b else np.inf for a, b in zip(metric_row(actual), metric_row(ref))]
                for p, v in actual["patients"].items():
                    for key in ("total_mse", "between_slide_bias_mse", "within_slide_mse",
                                "within_pearson", "within_r2", "overall_r2"):
                        a, b = v[key], ref["patients"][p][key]
                        diffs.append(abs(a - b) if a is not None and b is not None else
                                     0. if a is b else np.inf)
                differences[f"{task}/{subset}"] = max(diffs)
        error = max(differences.values())
        if error > 1e-5:
            raise ArithmeticError(f"{self.name} Arm 1 does not reproduce Stage 2A: {differences}")
        print(f"{self.name} preflight: frozen splits, panels, Arm 1 max metric delta {error:.8g}", flush=True)
        return baselines, rows, strata, tail, differences

    def fit_design(self, train, baseline, packed):
        fit = TrainingDesign.fit([self.slides[i] for i in train], [self.images[i] for i in train])
        if self.name == "STNet" and fit.diagnostics["auxiliary_genes"] < 11_790:
            raise ValueError("STNet training auxiliary transcriptome has fewer than 11,790 genes")
        residual = np.concatenate([center(packed[i] - self.slides[i].paired_rows(
            self.predict_baseline(baseline, i)).astype(np.float64)) for i in train])
        return fit, fit.residual_moments(residual)

    def query(self, fit, indices):
        q, diagnostics = {}, {}
        for i in indices:
            q[i], diagnostics[self.slides[i].name] = fit.image_model.query(self.images[i])
        summary = fold_diagnostics(fit, diagnostics)
        if summary["cholesky_max_relative_residual"] >= 1e-6:
            raise ArithmeticError("Held-out Cholesky residual exceeds 1e-6")
        return q, summary

    def inner_scores(self, baseline, fit, moments, val, q, targets):
        errors = {arm: defaultdict(lambda size=len(grid): np.zeros((size, len(TASKS))))
                  for arm, grid in GRID.items()}
        n = defaultdict(lambda: np.zeros(len(TASKS), dtype=np.int64))
        paths = {arm: [shrinkage(len(moments[key]), fit.programs, h, eta)[0] @ moments[key]
                       for h, eta in GRID[arm]] for arm, key in enumerate(ARM_DESIGNS, 2)}
        for i in val:
            slide = self.slides[i]
            residual = targets[i] - slide.paired_rows(self.predict_baseline(baseline, i)).astype(np.float64)
            observed = np.isfinite(residual).all(axis=0)
            residual[:, ~observed] = 0.
            n[slide.patient] += len(residual) * observed.reshape(len(TASKS), -1).sum(axis=1)
            base_sse = (residual ** 2).reshape(len(residual), len(TASKS), -1).sum(axis=(0, 2))
            grams = {}
            for key, arr in q[i].items():
                design = slide.paired_rows(arr)
                grams[key] = design.T @ design, design.T @ residual
            for arm, key in enumerate(ARM_DESIGNS, 2):
                gram, cross = grams[key]
                for j, beta in enumerate(paths[arm]):
                    gain = (beta * (gram @ beta - 2 * cross)).sum(axis=0)
                    gain[~observed] = 0.
                    errors[arm][slide.patient][j] += base_sse + gain.reshape(len(TASKS), -1).sum(axis=1)
        if any(np.any(count == 0) for count in n.values()):
            raise ValueError("An inner validation patient has no observed genes for a task")
        return {a: [e / n[p] for p, e in by_patient.items()] for a, by_patient in errors.items()}

    def select(self, inner, outer_fold):
        by_arm = {arm: [] for arm in GRID}
        diagnostics = []
        for j, (tr, va) in enumerate(inner, 1):
            train, val = self.indices(tr), self.indices(va)
            seed = SEED + outer_fold + j
            alpha = self.inner_baseline_alphas(tr, seed)
            labels = self.labels(train)
            packed = self.pack(train, labels)
            baseline = self.fit_baseline(train, packed, alpha)
            fit, moments = self.fit_design(train, baseline, packed)
            q, diag = self.query(fit, val)
            diagnostics.append(dict(inner_fold=j, ridge_alpha=alpha, ridge_subinner_seed=seed,
                                    ridge_subinner_patient_folds=grouped_folds(tr, 3, seed),
                                    genes={p: g.tolist() for p, g in labels.items()}, **diag))
            for arm, values in self.inner_scores(baseline, fit, moments, val, q, self.pack(val, labels)).items():
                by_arm[arm].extend(values)
            print(f"  inner {j}/3 complete, G={diag['auxiliary_genes']}", flush=True)
        scores = {arm: np.mean(rr, axis=0) for arm, rr in by_arm.items()}
        selected = {arm: [GRID[arm][j] for j in np.argmin(m, axis=0)] for arm, m in scores.items()}
        return selected, diagnostics, {str(arm): [
            dict(h=h, eta=eta, mse=dict(zip(TASKS, row.tolist()))) for (h, eta), row in zip(GRID[arm], m)]
            for arm, m in scores.items()}

    def run(self, preflight):
        baselines, rows, strata, tail, differences = preflight
        results = []
        for baseline, (train, test, inner, labels, provenance) in zip(baselines, self.folds):
            start = perf_counter()
            fold = provenance["fold"]
            print(f"{self.name} fold {fold}/{len(self.folds)} held out {', '.join(provenance['test_patients'])}",
                  flush=True)
            selected, inner_diag, cv = self.select(inner, fold)
            fit, moments = self.fit_design(train, baseline, self.pack(train, labels))
            q, diagnostics = self.query(fit, test)
            choices, models = {}, {}
            for arm, key in enumerate(ARM_DESIGNS, 2):
                coefs = np.zeros_like(moments[key])
                choices[ARMS[arm - 1]] = {}
                for task, col, (h, eta) in zip(TASKS, COLS, selected[arm]):
                    smoother, dof = shrinkage(len(coefs), fit.programs, h, eta)
                    coefs[:, col] = smoother @ moments[key][:, col]
                    choices[ARMS[arm - 1]][task] = dict(h=h, eta=eta, effective_dof=dof)
                models[arm] = BarrierPredictor(baseline, fit.image_model, key, coefs)
            for i in test:
                base = self.predict_baseline(baseline, i)
                for arm, model in models.items():
                    pred = model.add_correction(base, q[i][model.design])
                    self.score_slide(rows, strata, pred, i, labels, ARMS[arm - 1], tail)
            results.append(dict(**provenance, selected=choices,
                                baseline_alpha=self.stage2a["folds"][fold - 1]["ridge_alpha"],
                                inner=inner_diag, inner_cv_patient_macro_mse=cv,
                                **diagnostics, seconds=perf_counter() - start))
            print(f"  outer complete in {results[-1]['seconds']:.1f}s, G={diagnostics['auxiliary_genes']}",
                  flush=True)
        metrics = self.summarize(rows)
        report = dict(folds=results, metrics=metrics, stage2a_arm1_absolute_differences=differences,
                      audit=audit_cohort(self.slides))
        if self.name == "STNet":
            report.update(attribution={task: paired_attribution(arms) for task, arms in metrics.items()},
                          moran=moran_summary(self.stage1, metrics, rows),
                          library_and_count_tail=strata_summary(strata), top_count_tail_definition=tail)
        return report


def strata_summary(rows):
    output = defaultdict(lambda: defaultdict(dict))
    for (task, arm, name), blocks in rows.items():
        patients = defaultdict(lambda: np.zeros(3))
        for patient, error, n, hits in blocks:
            patients[patient] += [error, n, hits]
        values = np.stack(list(patients.values()))
        output[task][arm][name] = dict(
            patient_macro_mse=float(np.mean(values[:, 0] / values[:, 1])),
            pooled_mse=float(values[:, 0].sum() / values[:, 1].sum()),
            patients=len(patients), entries=int(values[:, 1].sum()),
            spots=None if name == "count_top_1pct" else int(values[:, 2].sum()),
            by_patient={p: dict(mse=float(a[0] / a[1]), entries=int(a[1])) for p, a in patients.items()})
    return output


ASSUMPTIONS = {
    "Data and splits": "Use frozen Kaiko embeddings, manifest loaders and native library sizes. Retain all paired RNA rows and all additional H&E-only nodes in the graph. Verify outer and inner folds, slide IDs and outer panels against Stage 1 and 2A before any fitting. Use 5 STNet folds, 8 HER2ST section folds and the frozen 3 inner patient folds.",
    "Panels and scales": "Re-rank top 250 training genes by raw mean or log1p CPM population variance in each fitting split, including Ridge sub-inner splits. Eligible genes appear on every training slide. No additional filtering. CPM uses 10000 times counts divided by native library with floor 1. Other targets are log1p native counts or native raw counts. Exclude absent evaluation gene columns.",
    "Frozen Arm 1": "Refit the exact Stage 2A slide and spatial Ridge heads at saved outer penalties. Verify all reported metrics and the six component metrics for each patient within 1e-5 before fitting any Stage 2B residual arm.",
    "Inner Arm 1": "Tune the same two Ridge components and Stage 2A penalty grid wholly within each Stage 2B inner training set by three grouped sub-inner folds, seed 42 + one-based outer fold + one-based inner fold. Use the Stage 2A component-specific patient-macro objective and the smaller penalty on ties. Refit with all inner training patients before residual tuning.",
    "Weights and PCA": "Equal weight per training patient, slide within patient, and paired spot within slide. Center H&E over the entire slide before taking paired rows for PCA. Use eight float64 weighted covariance eigenvectors, whiten above 1e-8 times the maximum and retain zero coordinates for degenerate directions.",
    "Graph and features": "Use the undirected union of Euclidean 6-NN edges with Stage 1 row-order ties and slide median edge length. The barrier bandwidth is the pooled median squared whitened morphology distance across all H&E edges on training slides with floor 1e-8. Normalize each Laplacian by its own mean degree. Use float64 dense Cholesky for tau 1, 4, 16. The bilinear block flattens the outer product in row-major order. Center each feature across all H&E nodes.",
    "Damped projection": "Use paired slide-centered baseline X (2304 columns) and U or [U, V]. Solve with 1e-2 times mean diagonal of the weighted X Gram. A zero Gram gives zero projection coefficients. Whiten residual features above 1e-6 times the maximum eigenvalue. Center query scores over all H&E nodes. Each Q RMS is over all entries of one slide, with arithmetic mean and maximum across slides.",
    "Cross-patient prior": "Intersect exact native gene IDs across training slides. Use kappa 500, log1p scaled posterior rates, paired slide centering, weighted RMS floor 0.1, clipping at +/-3, and paired slide recentering. Evaluate 512-gene blocks in float64. Sum ordered distinct-patient terms directly. Count strictly positive eigenvalues and drop the positive tied group spanning rank eight at consecutive gaps at most 1e-12.",
    "Residual fit and selection": "Reuse Stage 2A float32 packed training and inner validation targets, promoted to float64 before residual algebra and inner MSE accumulation. Center paired training residuals around Stage 2A predictions. Select DOF 0, 2, 6, 12, or 24 per arm and task by inner Total MSE (equal weight per validation patient and equal weight per observed spot-gene entry within each patient). Cap effective DOF at 0.8p. Arm 5 tunes eta 0 or 3, with smaller h then eta winning equal scores. Use 80 bisection steps. Predictions stay on the fitted scale and use only H&E and pixel coordinates. Score outer truth at native float64 precision.",
    "Metrics and attribution": "Use Stage 1 aggregation within each cohort. The HER2ST disjoint subset scores A1 to D1, with every model fit within HER2ST. STNet patient deltas use new minus reference for r and Within R², and 100 times (reference minus new) / reference for Total MSE. Report both the mean of patient percentages and the percentage gain in macro MSE. Bootstrap 10,000 paired patient resamples with seed 42 and percentile intervals. Positive denotes improvement. Ties use a tolerance of 1e-12 on the reported delta scale.",
    "Moran Q4 and markers": "Reuse Stage 1 log1p CPM Moran Q4 with at least five Moran patients and sorting by Moran I and gene ID. Q4 r is the mean across genes of defined patient-macro r. Report only fold-panel observations for the five named markers, with scored and defined patient denominators. Stage 1 provides the reference Moran denominator.",
    "Depth and count tail": "Use native observed library depths 1–500, 501–3440, and >3440 for audit only. The count tail ranks observed out-of-fold raw spot-gene entries in each panel and takes the largest ceil(1%) with all cutoff ties. Reuse these masks across scales and arms. Compute per-patient entry MSE then average over supported patients. JSON also gives pooled MSE and support.",
}


def cohort_numerics(folds):
    def rms_summary(records):
        return {key: dict(mean=float(np.mean([q["q_query_rms"][key] for q in records])),
                          max=max(q["q_query_rms"][key] for q in records)) for key in DESIGNS}

    outer_slides = [q for f in folds for q in f["query_slides"].values()]
    inner_cases = [(q, f["fold"], g["inner_fold"], slide) for f in folds for g in f["inner"]
                   for slide, q in g["query_slides"].items()]
    peak, outer_fold, inner_fold, slide, design = max(
        (q["q_query_rms"][key], outer, inner, slide, key)
        for q, outer, inner, slide in inner_cases for key in DESIGNS)
    return dict(
        cholesky_max_relative_residual=max(f["cholesky_max_relative_residual"] for f in folds),
        inner_cholesky_max_relative_residual=max(
            g["cholesky_max_relative_residual"] for f in folds for g in f["inner"]),
        whitening_max_absolute_error=max(
            e for f in folds for g in [f, *f["inner"]] for e in g["weighted_whitening_max_error"].values()),
        q_query_rms=rms_summary(outer_slides),
        inner_q_query_rms=rms_summary([case[0] for case in inner_cases]),
        inner_peak_q_query_rms=dict(value=peak, outer_fold=outer_fold, inner_fold=inner_fold,
                                   slide=slide, design=design))


def scorecard(result):
    st, her = (result[name] for name in ("STNet", "HER2ST"))
    baseline = max(v for d in (st, her) for v in d["stage2a_arm1_absolute_differences"].values())
    cholesky = max(d["numerics"][key] for d in (st, her) for key in
                   ("cholesky_max_relative_residual", "inner_cholesky_max_relative_residual"))
    minimum_g = min(g["auxiliary_genes"] for f in st["folds"] for g in [f, *f["inner"]])
    checks = [
        ("Stage 1 and 2A fold and panel identity", True, "13 matched outer folds and all inner splits"),
        ("Arm 1 Stage 2A agreement (≤1e-5)", baseline <= 1e-5, f"{baseline:.12g}"),
        ("Held-out Cholesky relative residual (<1e-6)", cholesky < 1e-6, f"{cholesky:.12g}"),
        ("STNet auxiliary genes per fit (≥11,790)", minimum_g >= 11_790, str(minimum_g)),
    ]
    ci_includes_zero = sum(t["5-1"]["delta_r"]["ci95"][0] <= 0 <= t["5-1"]["delta_r"]["ci95"][1]
                           for t in st["attribution"].values())
    disjoint_mse_delta = {task: (arms[ARMS[-1]]["stnet_disjoint"]["total_mse"] -
                                arms[ARMS[0]]["stnet_disjoint"]["total_mse"])
                          for task, arms in her["metrics"].items()}
    return dict(verdict="PENDING", observations=dict(
        stnet_arm5_vs_arm1_r_intervals_including_zero=ci_includes_zero,
        her2st_disjoint_arm5_minus_arm1_total_mse=disjoint_mse_delta),
        checks=[
        dict(criterion=criterion, status="PASS" if passed else "FAIL", observed=observed)
        for criterion, passed, observed in checks] + [
        dict(criterion="Prespecified scientific Go / Pivot criteria", status="UNSPECIFIED",
             observed="No thresholds or decision rule supplied in the active Stage 2B specification.")])


def table(headers, rows):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.10g}"
        return str(value)

    return ["| " + " | ".join(map(cell, row)) + " |"
            for row in [headers, ["---"] * len(headers), *rows]]


def markdown(result):
    observed = result["go_pivot"]["observations"]
    d = observed["her2st_disjoint_arm5_minus_arm1_total_mse"].values()
    lines = ["# Stage 2B Tissue-Barrier Resolvent and Whole-Transcriptome Prior", "",
             f"Completed on {result['gpu']} with PyTorch {result['torch']} in {result['seconds']:.1f} s.",
             "", "## Assumptions & Choices", "", *table(["Item", "Choice"], ASSUMPTIONS.items()), "",
             "## Go / Pivot Scorecard", "", f"Scientific verdict **{result['go_pivot']['verdict']}**.", "",
             *table(["Criterion", "Status", "Observed"],
                    ([c[k] for k in ("criterion", "status", "observed")] for c in result["go_pivot"]["checks"])),
             "", f"STNet Arm 5 versus Arm 1 paired Within r confidence intervals include zero in "
             f"{observed['stnet_arm5_vs_arm1_r_intervals_including_zero']}/{len(TASKS)} tasks. "
             f"On HER2ST A1–D1, Arm 5 has higher Total MSE in {sum(x > 0 for x in d)}/{len(TASKS)} tasks "
             f"and ties in {sum(x == 0 for x in d)}/{len(TASKS)}."]
    headers = ["Panel / Scale", "Subset", "Arm", "Total MSE", "Mean-bias MSE", "Within MSE", "Within r",
               "Median r", "% > .2", "% > .3", "Pooled r", "Within R²", "Overall R²"]
    for name in ("STNet", "HER2ST"):
        report = result[name]
        audit = report["audit"]
        lib, shift = audit["library"], audit["patient_median_library"]
        numeric = report["numerics"]
        peak = numeric["inner_peak_q_query_rms"]
        lines += ["", f"## {name}", "",
                  f"{len(audit['patients'])} patients, {len(audit['slides'])} slides, "
                  f"{audit['spots']:,} paired RNA spots and {audit['zero_fraction']:.2%} native zeros. "
                  f"Native library min / p01 / median / p99 / max "
                  f"{lib['min']:g} / {lib['p01']:g} / {lib['median']:g} / {lib['p99']:g} / {lib['max']:g}. "
                  f"Patient median libraries span {shift['fold_range']:.4g}×. "
                  f"Maximum native count {max(s['count_max'] for s in audit['slides'].values()):,}.",
                  "", *table(headers, ([task, subset, f"{i} {arm}", *metric_row(metrics)]
                                       for task, arms in report["metrics"].items()
                                       for i, arm in enumerate(ARMS, 1)
                                       for subset, metrics in arms[arm].items())), "",
                  "### Numerical diagnostics", "",
                  f"Maximum outer relative Cholesky residual {numeric['cholesky_max_relative_residual']:.12g}. "
                  f"Maximum inner relative residual {numeric['inner_cholesky_max_relative_residual']:.12g}. "
                  f"Maximum training whitening identity error {numeric['whitening_max_absolute_error']:.12g}.",
                  f"Peak inner validation Q RMS was {peak['value']:.10g} in {peak['design']} on "
                  f"{peak['slide']} (outer fold {peak['outer_fold']}, inner fold {peak['inner_fold']}). "
                  "The weighted training Q RMS is one for nonempty designs.", "",
                  *table(["Design", "Outer mean Q RMS", "Outer max Q RMS", "Inner mean Q RMS", "Inner max Q RMS"],
                         ([key, a["mean"], a["max"], numeric["inner_q_query_rms"][key]["mean"],
                           numeric["inner_q_query_rms"][key]["max"]] for key, a in numeric["q_query_rms"].items())),
                  "", *table(["Outer fold", "Fit", "G", "Positive S eigenvalues", "Retained", "Top S eigenvalues",
                              "Max rel. residual", "Q RMS mean / max (iso, barrier, interaction)"],
                             ([f["fold"], d.get("inner_fold", "outer"), d["auxiliary_genes"],
                               d["positive_eigenvalues"], d["retained_programs"],
                               ", ".join(f"{v:.10g}" for v in d["top_eigenvalues"]),
                               d["cholesky_max_relative_residual"],
                               ", ".join(f"{d['q_query_rms'][k]['mean']:.10g} / {d['q_query_rms'][k]['max']:.10g}"
                                         for k in DESIGNS)]
                              for f in report["folds"] for d in [f, *f["inner"]])), "",
                  "### Selected outer (h, eta)", "",
                  *table(["Fold", "Panel / Scale", *[f"Arm {i}" for i in range(2, 6)]],
                         ([f["fold"], task, *[f"({f['selected'][arm][task]['h']:g}, "
                                              f"{f['selected'][arm][task]['eta']:g})" for arm in ARMS[1:]]]
                          for f in report["folds"] for task in TASKS))]
    st = result["STNet"]
    lines += ["", "## STNet paired patient attribution", "",
              "W/L/T are out of 23 patients. Positive differences favor the first arm.", "",
              *table(["Panel / Scale", "Arms", "Metric", "Mean delta", "95% CI lower", "95% CI upper", "W/L/T"],
                     ([task, pair, metric, item["mean"], *item["ci95"],
                       f"{item['win']}/{item['loss']}/{item['tie']}"]
                      for task, contrasts in st["attribution"].items() for pair, items in contrasts.items()
                      for metric, item in items.items() if isinstance(item, dict))),
              "", "## STNet Stage 1 Moran I Q4 and named markers", "",
              *table(["Panel", "Arm", "Group", "Within r", "Genes defined / scored", "r patients / scored",
                      "Defined / scored patient-gene pairs", "Stage 1 Moran I", "Stage 1 Moran patients"],
                     ([panel, arm, label, v["r"],
                       f"{v['defined_genes']}/{v['genes']}" if label == "Q4" else None,
                       f"{v['r_patients']}/{v['scored_patients']}",
                       f"{v['defined_patient_gene_pairs']}/{v['scored_patient_gene_pairs']}"
                       if label == "Q4" else None, v.get("moran_i"), v.get("moran_patients")]
                      for panel, arms in st["moran"].items()
                      for arm, stats in arms.items()
                      for label, v in [("Q4", stats["q4"]), *stats["markers"].items()])),
              "", "## STNet library depth and count-tail checks", "",
              *table(["Panel", "Raw cutoff", "Requested top entries", "Included with cutoff ties", "Observed entries"],
                     ([panel, d["cutoff"], d["requested_entries"], d["included_entries"], d["observed_entries"]]
                      for panel, d in st["top_count_tail_definition"].items())), "",
              *table(["Panel / Scale", "Arm", "Stratum", "Patient-macro MSE", "Pooled MSE", "Patients",
                      "Observed entries"], ([task, arm, group, d["patient_macro_mse"], d["pooled_mse"],
                                             d["patients"], d["entries"]]
                                            for task, arms in st["library_and_count_tail"].items()
                                            for arm, groups in arms.items() for group, d in groups.items())),
              "", "JSON contains the full per-patient and per-gene error breakdown, fold membership, panel gene "
              "lists, inner validation grids, per-slide diagnostics and exact denominators."]
    return "\n".join(lines) + "\n"


def write_reports(result):
    analytical_report = markdown(result)
    data = json.dumps(result, allow_nan=False, ensure_ascii=False)
    OUTPUT.with_suffix(".json").write_text(data, encoding="utf-8")
    OUTPUT.with_suffix(".md").write_text(analytical_report, encoding="utf-8")


def main():
    start = perf_counter()
    torch = import_cuda()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    stage1 = read_json(ROOT / "results/stage1_audit_and_baselines.json")
    stage2a = read_json(ROOT / "results/stage2a_morphofield.json")
    if stage1["stnet_library_mode"] != "native":
        raise ValueError("Stage 1 must use native libraries")
    jobs = {}
    for name, load in (("STNet", load_stnet), ("HER2ST", load_her2st)):
        print(f"Loading manifest-backed {name}", flush=True)
        jobs[name] = Benchmark(name, load(), stage1[name], stage2a[name], torch)
    preflight = {name: job.verify_baseline() for name, job in jobs.items()}
    result = dict(stage="2B", status="complete", seed=SEED, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), assumptions=ASSUMPTIONS)
    for name, job in jobs.items():
        result[name] = job.run(preflight[name])
        result[name]["numerics"] = cohort_numerics(result[name]["folds"])
    result["go_pivot"] = scorecard(result)
    result["seconds"] = perf_counter() - start
    write_reports(result)
    print(f"Completed Stage 2B on both cohorts in {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
