"""Run the complete real-data Stage 1 audit and baseline benchmark."""
import argparse
import json
import os
import platform
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.baselines.models import (ALPHAS, RidgeDesign, constant, design, grouped_folds,
                                        import_cuda, mlp_train)
from virtualst.data.loaders import ROOT, GeneMoments, audit_cohort, load_her2st, load_stnet, target
from virtualst.eval.metrics import (aggregate, depth_probe, moran_profile, moran_record, ratio,
                                    moran_strata, record)

SEED = 42
PANELS = ("top250_mean", "top250_hvg")
RIDGE = {"SpotRidge": "spot", "SpatialContextRidge": "ridge_context"}
MLP = {"SpotMLP": "spot", "SpatialContextMLP": "mlp_context"}
DEPTH = ("library_size", "log1p_library")
OUTPUT = ROOT / "results" / "stage1_audit_and_baselines"


def libraries(slides, mode):
    if mode == "native":
        return [s.library for s in slides]
    if mode is None:
        return None
    genes = (set(next(s.genes for s in slides if s.name == "BC23209_C1")) if mode == "anchor"
             else set.intersection(*(set(s.genes) for s in slides)))
    return [s.counts[:, [g in genes for g in s.genes]].sum(axis=1, dtype=np.int64) for s in slides]


class Benchmark:
    def __init__(self, slides, lib, stnet, torch):
        self.slides, self.lib, self.stnet, self.torch = slides, lib, stnet, torch
        self.moments = GeneMoments(slides, lib)
        self.patients = np.array([s.patient for s in slides])
        self.kinds = RIDGE | (MLP if torch is not None and stnet else {})
        self.features = {kind: [s.paired_rows(design(s.embeddings, s.xy, kind)) for s in slides]
                         for kind in set(self.kinds.values())}
        scales = ("raw", "log1p_raw", "log1p_cpm") if stnet else ("raw", "log1p_cpm")
        self.tasks = ([(p, s) for p in PANELS for s in scales]
                      if lib is not None else [("top250_mean", s) for s in scales[:2]])
        if stnet and lib is not None:
            self.tasks.append(DEPTH)
        self.widths = [1 if task == DEPTH else 250 for task in self.tasks]
        self.cuts = np.cumsum(self.widths)[:-1]
        self.rows, self.moran, self.folds = defaultdict(list), defaultdict(list), []

    def indices(self, groups):
        return np.flatnonzero(np.isin(self.patients, groups))

    def labels(self, train):
        return {p: self.moments.rank(train, p) for p in dict.fromkeys(p for p, _ in self.tasks)
                if p != DEPTH[0]}

    def targets(self, i, genes, task):
        p, scale = task
        if task == DEPTH:
            return np.log1p(self.lib[i].astype(np.float64))[:, None]
        lookup = self.moments.columns[i]
        available = np.array([g in lookup for g in genes[p]])
        y = self.slides[i].counts[:, [lookup[g] for g in genes[p][available]]]
        lib = self.lib[i] if self.lib is not None else self.slides[i].library
        filled = np.full((len(y), len(available)), np.nan)
        filled[:, available] = target(y, lib, scale)
        return filled

    def pack(self, idx, labels):
        packed = np.empty((self.moments.spots[idx].sum(), sum(self.widths)), dtype=np.float32)
        start = 0
        for i in idx:
            end = start + self.moments.spots[i]
            for block, task in zip(np.split(packed[start:end], self.cuts, axis=1), self.tasks):
                block[:] = self.targets(i, labels, task)
            start = end
        return packed

    def query(self, idx, labels):
        return [[self.targets(i, labels, task) for task in self.tasks] for i in idx]

    def features_for(self, kind, idx):
        return np.concatenate([self.features[kind][i] for i in idx])

    def spot_groups(self, idx):
        return np.repeat(self.patients[idx], self.moments.spots[idx])

    def tune(self, splits):
        scores = {name: np.zeros((len(ALPHAS), len(self.tasks))) for name in RIDGE}
        mlp_validation = None
        for inner, (train, val) in enumerate(splits):
            started = perf_counter()
            labels = self.labels(train)
            y, v = self.pack(train, labels), self.pack(val, labels)
            groups = self.spot_groups(val)
            # The manifest loader orders STNet sections by patient, and HER2ST has one section per patient.
            boundaries = np.flatnonzero(groups[1:] != groups[:-1]) + 1
            valid = np.split(np.isfinite(v), boundaries)
            counts = [m.sum(axis=0) for m in valid]
            if inner == 0:
                mlp_validation = (train, val, y, v, groups)
            for model, kind in RIDGE.items():
                ridge_started = perf_counter()
                fit = RidgeDesign(self.features_for(kind, train), self.torch)
                factor_seconds = perf_counter() - ridge_started
                z = fit.scaler.transform(self.features_for(kind, val))
                for k, (_, beta, mean) in enumerate(fit.path(y)):
                    residual = z @ beta
                    residual += mean
                    residual -= v
                    np.square(residual, out=residual)
                    errors = np.stack([ratio(block.sum(axis=0, dtype=np.float64, where=m), n)
                                       for block, m, n in zip(np.split(residual, boundaries), valid, counts)])
                    scores[model][k] += [np.nanmean(block, axis=1).sum()
                                         for block in np.split(errors, self.cuts, axis=1)]
                    del residual
                del fit, z
                print(f"  Inner {inner + 1}/{len(splits)} {model}: factor {factor_seconds:.2f}s, "
                      f"factor + alpha validation {perf_counter() - ridge_started:.2f}s", flush=True)
            print(f"  Inner {inner + 1}/{len(splits)} finished in {perf_counter() - started:.2f}s", flush=True)
        return {name: [ALPHAS[i] for i in np.argmin(errors, axis=0)]
                for name, errors in scores.items()}, mlp_validation

    def fit(self, train, parts, choices, val_data, fold):
        predictors, epochs = {"ConstantMean": {j: constant(y) for j, y in enumerate(parts)
                                               if self.tasks[j] != DEPTH}}, {}
        for model, kind in RIDGE.items():
            started = perf_counter()
            fit = RidgeDesign(self.features_for(kind, train), self.torch)
            predictors[model] = fit.predictors(np.concatenate(parts, axis=1), choices[model],
                                               self.widths, kind)
            del fit
            print(f"  Refit {model}: {perf_counter() - started:.2f}s", flush=True)
        if self.stnet and self.torch is not None:
            tr, va, y, v, groups = val_data
            for model, kind in MLP.items():
                epochs[model], predictors[model] = {}, {}
                x_tr, x_va = self.features_for(kind, tr), self.features_for(kind, va)
                x_all = self.features_for(kind, train)
                for j, (a, b) in enumerate(zip(np.split(y, self.cuts, axis=1),
                                                 np.split(v, self.cuts, axis=1))):
                    if self.tasks[j] == DEPTH:
                        continue
                    started = perf_counter()
                    seed = SEED + fold * 100 + j
                    best = mlp_train(self.torch, x_tr, a, kind, seed, (x_va, b, groups))
                    epochs[model]["/".join(self.tasks[j])] = best
                    predictors[model][j] = mlp_train(self.torch, x_all, parts[j], kind, seed,
                                                      epochs=best)
                    print(f"  {model} {'/'.join(self.tasks[j])}: {best} epochs, "
                          f"{perf_counter() - started:.2f}s", flush=True)
        return predictors, epochs

    def run(self):
        cohort = "STNet" if self.stnet else "HER2ST"
        outer = grouped_folds(self.patients, 5 if self.stnet else 8, SEED)
        for f, (train_groups, test_groups) in enumerate(outer, 1):
            started = perf_counter()
            train, test = self.indices(train_groups), self.indices(test_groups)
            print(f"{cohort} fold {f}/{len(outer)}: {','.join(test_groups)}", flush=True)
            inner = grouped_folds(train_groups, 3, SEED + f)
            choices, val_data = self.tune([(self.indices(a), self.indices(b)) for a, b in inner])
            labels = self.labels(train)
            parts = np.split(self.pack(train, labels), self.cuts, axis=1)
            predictors, epochs = self.fit(train, parts, choices, val_data, f)
            self.folds.append(dict(fold=f, train_patients=list(train_groups), test_patients=list(test_groups),
                                   train_slides=[self.slides[i].name for i in train],
                                   test_slides=[self.slides[i].name for i in test],
                                   inner_patient_folds=inner, genes={k: v.tolist() for k, v in labels.items()},
                                   ridge_alphas={m: dict(zip(map("/".join, self.tasks), a))
                                                 for m, a in choices.items()}, mlp_epochs=epochs))
            for i, query in zip(test, self.query(test, labels)):
                slide = self.slides[i]
                for j, (panel, scale) in enumerate(self.tasks):
                    y = query[j]
                    mask = np.isfinite(y).all(axis=0)
                    genes = np.array(["log1p_library_size"]) if self.tasks[j] == DEPTH else labels[panel]
                    if self.stnet and scale == "log1p_cpm":
                        self.moran[panel].append(moran_record(slide, genes[mask], y[:, mask]))
                    for model, fit in predictors.items():
                        if j in fit:
                            pred = slide.paired_rows(fit[j].predict(slide.embeddings, slide.xy))
                            self.rows[panel, scale, model].append(record(slide, genes[mask], y[:, mask],
                                                                         pred[:, mask]))
            elapsed = perf_counter() - started
            self.folds[-1]["elapsed_seconds"] = elapsed
            print(f"{cohort} fold {f}/{len(outer)} finished in {elapsed:.2f}s", flush=True)
            del predictors, parts, val_data
        print(f"Summarizing {cohort} held-out metrics", flush=True)
        return self.summarize()

    def summarize(self):
        report = dict(folds=self.folds, panel_jaccard={}, support={}, metrics=defaultdict(dict))
        for panel in self.folds[0]["genes"]:
            pairs = {}
            for a, b in combinations(self.folds, 2):
                x, y = set(a["genes"][panel]), set(b["genes"][panel])
                pairs[f"{a['fold']}-{b['fold']}"] = len(x & y) / len(x | y)
            report["panel_jaccard"][panel] = dict(pairwise=pairs, mean=float(np.mean(list(pairs.values()))))
        report["moran_profile"] = {p: moran_profile(rows) for p, rows in self.moran.items()}
        report["library_size_probe"] = {}
        overlap = {s.name for s in self.slides if s.audit.get("stnet_patient")}
        for (p, scale, model), rows in self.rows.items():
            if (p, scale) == DEPTH:
                report["library_size_probe"][model] = depth_probe(rows)
                continue
            groups = {"all": rows}
            if not self.stnet:
                groups.update(stnet_disjoint=[r for r in rows if r["slide"] not in overlap],
                              stnet_overlap=[r for r in rows if r["slide"] in overlap])
            result = {group: aggregate(subset) for group, subset in groups.items()}
            if self.stnet and scale == "log1p_cpm":
                result["moran_strata"] = moran_strata(report["moran_profile"][p], result["all"])
            report["metrics"][f"{p}/{scale}"][model] = result
            report["support"][f"{p}/{scale}"] = {
                r["slide"]: sorted(set(next(f["genes"][p] for f in self.folds
                                             if r["slide"] in f["test_slides"])) - set(r["genes"]))
                for r in rows if len(r["genes"]) < 250}
        return report


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stnet-library", choices=["native", "anchor", "common"],
                        help="STNet CPM/depth denominator. Omit for independent tasks only.")
    parser.add_argument("--ridge-only", action="store_true", help="Explicitly omit both CUDA MLP baselines.")
    args = parser.parse_args()
    blockers, torch = [], None
    if not args.ridge_only:
        try:
            torch = import_cuda()
        except (ImportError, OSError, RuntimeError) as error:
            blockers.append(f"CUDA MLP unavailable: {error}")
    if args.stnet_library is None:
        blockers.append("STNet CPM/depth pending denominator selection: 16,859 genes occur in one slide only.")
    if args.ridge_only:
        blockers.append("CUDA MLP omitted via --ridge-only.")
    print(f"Run scope: {blockers or 'all Stage 1 tasks'}", flush=True)
    print("Loading manifest-backed real inputs", flush=True)
    stnet, her2st = load_stnet(), load_her2st()
    print(f"Loaded {len(stnet)} STNet and {len(her2st)} HER2ST sections in "
          f"{perf_counter() - started:.2f}s. Preparing data audit and H&E designs.", flush=True)
    st = Benchmark(stnet, libraries(stnet, args.stnet_library), True, torch)
    audit_st, audit_her = audit_cohort(stnet), audit_cohort(her2st)
    audit_st["raw_variance_concentration"] = st.moments.heavy_tail()
    mode = args.stnet_library
    result = dict(stage=1, status="partial" if blockers else "complete", blockers=blockers,
                  stnet_library_mode=mode, python=platform.python_version(), numpy=np.__version__,
                  torch=torch.__version__ if torch else None, seed=SEED,
                  gpu=torch.cuda.get_device_name() if torch else None,
                  audit={"STNet": audit_st, "HER2ST": audit_her})
    result["STNet"] = st.run()
    del st
    result["HER2ST"] = Benchmark(her2st, libraries(her2st, "native"), False, torch).run()
    from virtualst.eval.metrics import markdown_report

    result["runtime_seconds_to_reporting"] = perf_counter() - started
    report = markdown_report(result)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    OUTPUT.with_suffix(".md").write_text(report, encoding="utf-8")
    OUTPUT.with_suffix(".json").write_text(payload, encoding="utf-8")
    print(f"Reports written ({result['status']}) in {perf_counter() - started:.3f}s", flush=True)
    return 2 if blockers and not args.ridge_only else 0


if __name__ == "__main__":
    raise SystemExit(main())
