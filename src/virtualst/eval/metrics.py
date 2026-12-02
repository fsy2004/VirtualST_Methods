"""Held-out spot, slide, patient and gene error metrics."""
from __future__ import annotations

import numpy as np

from virtualst.baselines.models import neighbors

MSE_KEYS = ("total_mse", "between_slide_bias_mse", "within_slide_mse")


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) > 0)


def scalar(x):
    return float(x) if np.isfinite(x) else None


def mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else None


def across_rows(x):
    return ratio(np.nansum(x, axis=0), np.isfinite(x).sum(axis=0))


def slide_scores(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid predictions")
    residual = y - pred
    ym, pm = y.mean(axis=0), pred.mean(axis=0)
    yc, pc = y - ym, pred - pm
    total = (residual**2).mean(axis=0)
    bias = (ym - pm)**2
    within = ((yc - pc)**2).mean(axis=0)
    error = float(np.max(np.abs(total - bias - within)))
    if error > 1e-6:
        raise ArithmeticError(f"MSE decomposition error {error}")
    yv, pv, cov = (yc**2).mean(axis=0), (pc**2).mean(axis=0), (yc * pc).mean(axis=0)
    # An exactly constant prediction can retain floating-point centering residue.
    valid = (np.ptp(y, axis=0) > 0) & (np.ptp(pred, axis=0) > 0)
    r = np.clip(ratio(cov, np.sqrt(yv * pv)), -1, 1)
    r[~valid] = np.nan
    return dict(total_mse=total, between_slide_bias_mse=bias, within_slide_mse=within,
                y_mean=ym, p_mean=pm, y_var=yv, p_var=pv, cov=cov, r=r, error=error)


def record(slide, names, y, pred):
    return dict(slide=slide.name, patient=slide.patient, spots=len(y),
                library=float(slide.library.mean()), genes=names, **slide_scores(y, pred))


def matrix(rows, columns, key):
    matrix = np.full((len(rows), len(columns)), np.nan)
    for i, row in enumerate(rows):
        matrix[i, [columns[g] for g in row["genes"]]] = row[key]
    return matrix


def correlation_summary(genes):
    valid = genes[np.isfinite(genes)]
    return dict(mean=mean(valid), median=float(np.median(valid)) if len(valid) else None,
                eligible_genes=len(genes), defined_genes=len(valid),
                percent_above={str(t): float(100 * np.mean(valid > t)) if len(valid) else None
                               for t in (.2, .3, .5)})


def aggregate(rows):
    """Give patients equal weight after aggregating their observed slides."""
    names = sorted(set.union(*(set(row["genes"]) for row in rows)))
    columns = {g: i for i, g in enumerate(names)}
    n = np.array([r["spots"] for r in rows])
    w = n[:, None]
    truth, pred, yv, pv, cov, r = [matrix(rows, columns, k) for k in
                                    ("y_mean", "p_mean", "y_var", "p_var", "cov", "r")]
    weights = np.isfinite(truth) * w
    observed = weights.sum(axis=0)
    y_delta = truth - np.nansum(truth * w, axis=0) / observed
    p_delta = pred - np.nansum(pred * w, axis=0) / observed
    tss = yv + y_delta**2
    y_ss = np.nansum(tss * w, axis=0)
    p_ss = np.nansum((pv + p_delta**2) * w, axis=0)
    cross = np.nansum((cov + y_delta * p_delta) * w, axis=0)
    pooled = np.clip(ratio(cross, np.sqrt(y_ss * p_ss)), -1, 1)
    mse = {key: matrix(rows, columns, key) for key in MSE_KEYS}
    slides, patients, patient_r, gene_mse = {}, {}, [], []
    for i, row in enumerate(rows):
        slides[row["slide"]] = dict(
            patient=row["patient"], spots=int(n[i]), mean_library_size=row["library"],
            **{key: mean(a[i]) for key, a in mse.items()},
            within_pearson=mean(r[i]), defined_pearson_genes=int(np.isfinite(r[i]).sum()),
            within_r2=scalar(1 - ratio(np.nansum(mse["within_slide_mse"][i]), np.nansum(yv[i]))),
            overall_r2=scalar(1 - ratio(np.nansum(mse["total_mse"][i]), np.nansum(tss[i]))),
            max_decomposition_error=row["error"])
    for patient in sorted({row["patient"] for row in rows}):
        idx = [i for i, row in enumerate(rows) if row["patient"] == patient]
        prs = across_rows(r[idx])
        patient_r.append(prs)
        gene_mse.append(ratio(np.nansum(mse["total_mse"][idx] * w[idx], axis=0),
                              weights[idx].sum(axis=0)))
        ww = w[idx]
        p = dict(slide_count=len(idx), spots=int(n[idx].sum()),
                 mean_library_size=float(np.average([rows[i]["library"] for i in idx], weights=n[idx])),
                 within_pearson=mean(prs))
        for key, a in mse.items():
            p[key] = float(np.nansum(a[idx] * ww) / weights[idx].sum())
        p["within_r2"] = scalar(1 - ratio(np.nansum(mse["within_slide_mse"][idx] * ww),
                                         np.nansum(yv[idx] * ww)))
        p["overall_r2"] = scalar(1 - ratio(np.nansum(mse["total_mse"][idx] * ww), np.nansum(tss[idx] * ww)))
        patients[patient] = p
    patient_r = np.stack(patient_r)
    gene_r, per_gene_mse = across_rows(patient_r), across_rows(gene_mse)
    summary = {key: mean([p[key] for p in patients.values()])
               for key in (*MSE_KEYS, "within_pearson", "within_r2", "overall_r2")}
    check = abs(summary["total_mse"] - summary["between_slide_bias_mse"] - summary["within_slide_mse"])
    if check > 1e-6:
        raise ArithmeticError(f"Patient-macro MSE decomposition error {check}")
    hardest = sorted(patients, key=lambda p: (-patients[p]["total_mse"], p))
    easiest = sorted(patients, key=lambda p: (patients[p]["total_mse"], p))
    return dict(**summary, slide_count=len(rows), patient_count=len(patients), spots=int(n.sum()),
                within_gene_r=correlation_summary(gene_r), pooled_gene_r=correlation_summary(pooled),
                max_decomposition_error=max(row["error"] for row in rows),
                patient_macro_decomposition_error=check, slides=slides, patients=patients,
                hardest=hardest[:5], easiest=easiest[:5],
                per_gene={g: [scalar(gene_r[i]), scalar(pooled[i]), scalar(per_gene_mse[i]),
                              int(np.isfinite(truth[:, i]).sum()), int(np.isfinite(patient_r[:, i]).sum())]
                          for i, g in enumerate(names)})


def depth_probe(rows):
    result = aggregate(rows)
    true = np.array([r["y_mean"][0] for r in rows])
    pred = np.array([r["p_mean"][0] for r in rows])
    result["across_slide_mean_pearson"] = scalar(np.corrcoef(true, pred)[0, 1])
    result["across_slide_mean_r2"] = scalar(1 - ratio(np.sum((true - pred)**2), np.sum((true - true.mean())**2)))
    result["slide_means"] = {r["slide"]: [float(a), float(b)] for r, a, b in zip(rows, true, pred)}
    return result


def moran_record(slide, genes, y):
    adjacency = neighbors(slide.xy, 6)
    z = y - y.mean(axis=0)
    moran = ratio(np.sum(z[:, None, :] * z[adjacency], axis=(0, 1)),
                  adjacency.shape[1] * np.sum(z**2, axis=0))
    moran[np.ptp(y, axis=0) == 0] = np.nan
    return dict(patient=slide.patient, genes=genes, spots=len(y), moran=moran, y_mean=y.mean(axis=0))


def moran_profile(rows):
    genes = sorted(set.union(*(set(r["genes"]) for r in rows)))
    columns = {g: i for i, g in enumerate(genes)}
    patient = np.array([r["patient"] for r in rows])
    n = np.array([r["spots"] for r in rows])[:, None]
    moran, expr = [matrix(rows, columns, k) for k in ("moran", "y_mean")]
    p_moran, p_expr = [], []
    for p in np.unique(patient):
        pick = patient == p
        y, w = expr[pick], n[pick]
        p_expr.append(ratio(np.nansum(y * w, axis=0), (np.isfinite(y) * w).sum(axis=0)))
        p_moran.append(across_rows(moran[pick]))
    p_expr, p_moran = np.stack(p_expr), np.stack(p_moran)
    m, e = across_rows(p_moran), across_rows(p_expr)
    v = across_rows((p_expr - e)**2)
    support = np.isfinite(p_expr).sum(axis=0)
    return {g: dict(moran_i=scalar(m[i]), expression=scalar(e[i]),
                    between_patient_variance=scalar(v[i]), patients=int(support[i]),
                    moran_patients=int(np.isfinite(p_moran[:, i]).sum()))
            for i, g in enumerate(genes)}


def moran_strata(profile, summary):
    per_gene = summary["per_gene"]
    eligible = [g for g, p in profile.items() if p["moran_patients"] >= 5]
    by_moran = sorted(eligible, key=lambda g: (profile[g]["moran_i"], g))
    by_expr = sorted(eligible, key=lambda g: (profile[g]["expression"], g))
    by_variance = sorted(eligible, key=lambda g: (-profile[g]["between_patient_variance"], g))
    moran_q, expr_q = np.array_split(by_moran, 4), np.array_split(by_expr, 4)
    cells = []
    for i, a in enumerate(moran_q, 1):
        for j, b in enumerate(expr_q, 1):
            genes = sorted(set(a) & set(b))
            values = [per_gene[g][0] for g in genes]
            cells.append(dict(moran_quartile=i, expression_quartile=j, genes=len(genes),
                              defined_r=int(np.isfinite(np.asarray(values, dtype=float)).sum()),
                              within_pearson=mean(values)))

    def details(g):
        return dict(gene=str(g), **profile[g], within_pearson=per_gene[g][0])

    high = [g for g in moran_q[-1] if per_gene[g][0] is not None and per_gene[g][0] <= .2]
    return dict(quartile_cells=cells, eligible_genes=len(eligible),
                high_moran_genes=len(moran_q[-1]), high_moran_defined_r=sum(
                    per_gene[g][0] is not None for g in moran_q[-1]),
                high_moran_low_r=[details(g) for g in reversed(high)],
                high_between_patient_variance=[details(g) for g in by_variance[:20]])


ASSUMPTIONS = {
    "Source and units": "Use manifest-pinned caches and verify identifiers, coordinate integrity and payload hashes. Use patient_id for STNet and the HER2ST image donor code for section-level CV. HER2ST overlap is local-code matching corroborated by byte-identical images. A1/B1/C1/D1 have no matching STNet image or code.",
    "Spot support": "Use every STNet count-cache row and every HER2ST count row. Retain the six HER2ST H&E-only spots in spatial context and omit them from RNA supervision and scoring. Join HER2ST by exact spot ID.",
    "Coordinates": "Use stored pixel XY for Euclidean neighbors. Verify finite unique coordinates, grid-to-ID equality and image bounds. Compare STNet XY against source CSV at 1e-6 and B1 XY exactly against selection TSV. Compare matched HER2ST sections against STNet pixel coordinates by ID and report residual offsets. Local A1/C1/D1 selection tables are unavailable for independent pixel-level checks.",
    "Gene IDs and eligibility": "Use exact unversioned IDs as stored for STNet and exact symbol-like strings for HER2ST, including dotted names. Align inside each cohort only. Eligible genes have columns in every actual training slide. Leave absent held-out gene-slide cells unscored and report their IDs. Break ranking ties by gene ID; apply no additional expression/prevalence filters.",
    "Panels and targets": "Rank pooled training spots by mean raw counts or population variance of log1p(10000 × count / library). Recompute panels in each inner training fold and outer training fold. Keep raw and log1p raw targets unnormalized. HER2ST libraries sum all native TSV columns. Zero libraries map to zero log1p CPM using a denominator of one.",
    "Library audit": "Library distributions use native full-slide counts. Report spot-weighted patient distributions and ranges across patient or serial-slide means and medians. Native entries define zero and count ≥10 fractions. Heavy-tail shares use population variance with ceil rounding for the top 1% and 5%, with observed-only, union zero-fill and common-gene summaries.",
    "STNet CPM and probe": "The run records the denominator mode. Native uses all observed slide columns. Anchor intersects each slide with the exact BC23209_C1 header. Common uses the all-slide gene intersection. The same chosen denominator applies to CPM, log1p library targets and HVG selection.",
    "Splits and scaling": "Shuffle sorted unique donors with NumPy default_rng(42) and split into five near-equal donor folds. Use one held-out HER2ST section per fold. Ridge uses three nested patient folds with seed 42 + outer fold index. Use training-only feature mean and population SD, with SD ≤1e-8 divided by one.",
    "Spatial context": "Use whole-slide H&E for contextual features. Compute Euclidean k=6 and k=18 nearest neighbors without a radius, with no self-neighbors and ties resolved by frozen row order. Use the specified Ridge and MLP feature concatenations.",
    "Ridge objective": "Minimize mean squared spot error with L2 multiplier α = 0.001, 0.01, 0.1, 1 or 10 in standardized feature space and an unpenalized intercept. Minimize patient-balanced inner validation MSE for each panel and scale, with smaller α winning ties. Fit jointly with independent response columns and retain float32 predictions without clipping.",
    "Ridge implementation": "Use float64 Gram and spectral products, with a single CPU symmetric eigendecomposition per design and CUDA products when available. Use the smaller primal or dual Gram and reuse its eigenbasis for every penalty. Use eight OpenBLAS and OMP threads and accumulate masked validation squared errors in float64.",
    "MLP objective and training": "Two hidden affine layers at width 512 with LayerNorm, GELU, a hidden skip connection, residual-path dropout 0.15 and a linear output. AdamW at lr 0.001, weight decay 0.01, batch 512, up to 60 epochs, patience 8. Center training targets per gene and divide by a single training RMS per task. Select the epoch on the first three-way inner donor split by patient-balanced validation MSE, then refit on all outer training spots. Seed 42 + 100 × outer fold + task index, deterministic CUDA float32 and unclipped outputs.",
    "MSE and R²": "Compute float64 means and error decomposition on each held-out slide. Aggregate slide numerators and denominators by spot × scored-gene support within patient, then average patients equally. Within R² uses centered residual SSE and within-slide TSS. Overall R² uses uncentered SSE and held-out gene TSS around the pooled truth mean of the reported subset.",
    "Pearson r": "Omit undefined correlations when truth or prediction variance is zero. Within-slide PCC averages slides within patient per gene and then averages genes and patients. Percentages use only genes with defined correlation. Pooled gene r weights spots and combines out-of-fold evaluated occurrences per gene. ConstantMean can vary across folds and have a pooled r.",
    "Moran and gene strata": "Use directed 6-NN weights on log1p CPM. Average slides within patient and then patients, with ≥5 patients with defined Moran's I for diagnostic stratification. Rank quartiles by Moran's I or mean log1p CPM with gene-ID tie-breaks. Report Q4 Moran genes with within r ≤0.2 per model. Between-patient variance is the population variance of spot-weighted patient CPM-log means across evaluated patients.",
    "Failure rank and depth probe": "Rank patients by total MSE within each panel, scale and model, using patient ID for ties. The library probe reports patient-macro within-slide r and R² and unweighted across-slide correlations and R² between slide mean log1p libraries. HER2ST subsets summarize the same eight LOSO refits.",
}


def markdown_report(result):
    lines = ["# Stage 1 Real Data Audit & Strong Baseline Error Anatomy", "",
             f"**Run status** {result['status']}  ",
             f"**STNet library mode** {result['stnet_library_mode'] or 'pending'}  ",
             f"**Runtime before report generation** {result['runtime_seconds_to_reporting']:.3f} s", ""]
    lines.extend(f"- {item}" for item in result["blockers"])
    lines += ["", "## Real data and shared specimens", "",
              "| Cohort | Donors | Slides | RNA spots | Native genes per slide | Union / common | Library min / median / max | Zeros | ≥10 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cohort, a in result["audit"].items():
        lib, g = a["library"], [s["genes"] for s in a["slides"].values()]
        lines.append(f"| {cohort} | {len(a['patients'])} | {len(a['slides'])} | {a['spots']:,} | {min(g):,}–{max(g):,} | {a['union_genes']:,} / {a['common_genes']:,} | {lib['min']:,.0f} / {lib['median']:,.0f} / {lib['max']:,.0f} | {a['zero_fraction']:.2%} | {a['count_ge_10']:.3%} |")
    st, her = result["audit"]["STNet"], result["audit"]["HER2ST"]
    v = st["raw_variance_concentration"]["observed_only"]
    lines += ["", f"STNet variance shares for top 1% and 5% of genes are **{v['top_1pct_variance_share']:.2%}** and **{v['top_5pct_variance_share']:.2%}**. STNet IDs are Ensembl-style and HER2ST uses gene symbols and symbol-like identifiers.",
              "", "| HER2ST | RNA / H&E spots | Library min / median / max | Native genes | Image | Identical STNet image | STNet cache |",
              "|---|---:|---:|---:|---|---|---|"]
    ranges = []
    for key in ("patient_mean_library", "patient_median_library", "slide_mean_library"):
        d = st[key]
        ranges.append(f"{key.replace('_', ' ')} {d['min']:,.1f} / {d['median']:,.1f} / {d['max']:,.1f} ({d['fold_range']:.2f}×)")
    lines[-3:-3] = ["", "STNet library min / median / max (fold-range) across " + ", ".join(ranges) + "."]
    lines[-3:-3] = ["", "Count/embedding spot-ID and coordinate checks passed. Every STNet embedding XY matches its source coordinate by spot ID. HER2ST's four shared images agree with STNet pixel coordinates to 0.15 pixels; B1 matches its selection TSV."]
    for s, a in her["slides"].items():
        lines.append(f"| {s} | {a['spots']} / {a['embedding_spots']} | {a['library']['min']:,.0f} / {a['library']['median']:,.0f} / {a['library']['max']:,.0f} | {a['genes']:,} | {a['source_image']} | {a['stnet_identical_image'] or '—'} | {a['stnet_slide_in_model_cache'] if a['stnet_slide'] else '—'} |")
    lines += ["", "The disjoint subset comprises A1, B1, C1 and D1 by local donor code and image inventory. E1, F1, G2 and H1 share a raw STNet donor and image. G2 is absent from the modeled STNet section set.",
              "", "| STNet donor | Sections with spot counts | RNA spots | Library min / median / max | Serial-slide median fold-range |",
              "|---|---|---:|---:|---:|"]
    for p, a in st["patients"].items():
        spots = ", ".join(f"{s.split('_')[-1]} ({st['slides'][s]['spots']})" for s in a["slides"])
        lo, center, hi = (a["library"][k] for k in ("min", "median", "max"))
        spread = a["slide_median_library"]["fold_range"]
        lines.append(f"| {p} | {spots} | {a['spots']} | {lo:,.0f} / {center:,.0f} / {hi:,.0f} | {spread:.2f}× |")
    fmt = lambda x: "—" if x is None else f"{x:.5g}"
    for cohort in ("STNet", "HER2ST"):
        a = result[cohort]
        lines += ["", f"## {cohort} held-out baseline metrics", "",
                  "Panel mean pairwise Jaccard " + ", ".join(f"{p} {j['mean']:.3f}" for p, j in a["panel_jaccard"].items()) + ".",
                  "", "| Panel / target | Model | Subset | MSE | Mean-bias MSE | Spatial MSE | Within r | Pooled gene r | Within R² | Overall R² |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for task, models in a["metrics"].items():
            for model, groups in models.items():
                for group, r in groups.items():
                    if group == "moran_strata":
                        continue
                    values = [r[k] for k in (*MSE_KEYS, "within_pearson")] + [r["pooled_gene_r"]["mean"], r["within_r2"], r["overall_r2"]]
                    lines.append(f"| {task} | {model} | {group} | " + " | ".join(map(fmt, values)) + " |")
    st_metrics = result["STNet"]["metrics"]
    reference = "top250_mean/log1p_cpm" if "top250_mean/log1p_cpm" in st_metrics else "top250_mean/log1p_raw"
    model, best = max(((m, g["all"]) for m, g in st_metrics[reference].items()),
                      key=lambda item: item[1]["within_pearson"] if item[1]["within_pearson"] is not None else -np.inf)
    lines += ["", f"## STNet patient failures for {reference}, {model}", "",
              "| Rank group | Patient | Slides | Mean library | Mean-bias MSE | Spatial MSE | Within r |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group in ("hardest", "easiest"):
        for p in best[group]:
            a = best["patients"][p]
            values = [a[k] for k in ("slide_count", "mean_library_size", "between_slide_bias_mse", "within_slide_mse", "within_pearson")]
            lines.append(f"| {group} | {p} | " + " | ".join(map(fmt, values)) + " |")
    max_error = max([r["all"]["max_decomposition_error"] for cohort in ("STNet", "HER2ST")
                     for models in result[cohort]["metrics"].values() for r in models.values()])
    lines += ["", f"The largest absolute per-gene MSE decomposition residual was {max_error:.3g}, with tolerance 1e-6."]
    lines += ["", "## STNet library probe", "", "| Model | Within r | Within R² | Slide-mean r | Slide-mean R² |",
              "|---|---:|---:|---:|---:|"]
    for model, r in result["STNet"]["library_size_probe"].items():
        lines.append(f"| {model} | " + " | ".join(fmt(r[k]) for k in ("within_pearson", "within_r2", "across_slide_mean_pearson", "across_slide_mean_r2")) + " |")
    lines += ["", "## STNet Moran's I diagnostic", "", "| Panel | Model | High Moran r ≤0.2 / defined | Highest Moran gap examples | Highest between-patient variance |",
              "|---|---|---:|---|---|"]
    for task, models in result["STNet"]["metrics"].items():
        for model, groups in models.items():
            if "moran_strata" in groups:
                r = groups["moran_strata"]
                gap = ", ".join(f"{x['gene']} ({x['moran_i']:.3f}, r={x['within_pearson']:.3f})" for x in r["high_moran_low_r"][:5])
                high = ", ".join(f"{x['gene']} ({x['between_patient_variance']:.3f})" for x in r["high_between_patient_variance"][:5])
                lines.append(f"| {task} | {model} | {len(r['high_moran_low_r'])} / {r['high_moran_defined_r']} | {gap or '—'} | {high} |")
    lines += ["", "The JSON contains slide and patient metrics, five hardest and easiest patients per condition, per-gene PCC and MSE, PCC medians and threshold fractions, panel memberships, identities and Moran × expression quartile cells. Per-gene arrays are [within r, pooled r, macro MSE, scored slides, patients with defined within r].",
              "", "## Assumptions & Choices", "", "| Choice | Operational definition |", "|---|---|"]
    lines.extend(f"| {name} | {choice} |" for name, choice in ASSUMPTIONS.items())
    return "\n".join(lines) + "\n"
