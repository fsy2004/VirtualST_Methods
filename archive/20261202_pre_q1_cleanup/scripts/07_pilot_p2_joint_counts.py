"""Execute the frozen STNet Paradigm II pilot and HER2ST transfer check on CPU."""

import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

THREADS = 32
for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = str(THREADS)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
from dataclasses import dataclass

import numpy as np
import scipy
from scipy import linalg, optimize, special
from threadpoolctl import threadpool_info, threadpool_limits

from virtualst.baselines.models import grouped_folds
from virtualst.baselines.strong import context
from virtualst.data.loaders import ROOT, audit_cohort, distribution, load_her2st, load_stnet, read_json
from virtualst.pilots.p2_joint_shift_counts import (
    ARMS, FULL, GEOMETRIC, PITCH_UM, SHIFTS, Footprints, PairCounts, adjacent_pairs,
    covariance_terms, gamma_terms, log_weights, pln_log_prob, ridge, shift_prior, zero_probabilities,
)

SEED = 42
BOOT_SEED = 1729
BOOT_DRAWS = 10_000
EXTERNAL = ("A1", "B1", "C1", "D1")
SYMBOLS = {
    "ENSG00000149273": "RPS3", "ENSG00000254709": "IGLL5", "ENSG00000137818": "RPLP1",
    "ENSG00000160180": "TFF3", "ENSG00000231500": "RPS18", "ENSG00000177600": "RPLP2",
    "ENSG00000034510": "TMSB10", "ENSG00000111640": "GAPDH", "ENSG00000197756": "RPL37A",
}
STRATA = ("same", "opposite", "flat")

ASSUMPTIONS = {
    "Data and panel": "Native integer counts, no offsets, normalization, censoring or depth filter. Rank genes present in every training slide by pooled raw count mean (ID breaks ties). Re-rank the top eight separately in every inner training partition and in the outer/full STNet refit. Missing validation genes are omitted from that slide's likelihood.",
    "Splits": "Stage 2A STNet patient folds use seed 42. Three inner folds use seed 42 plus the one-based fold number. External field refit uses all STNet and three inner folds with seed 48. No HER2ST RNA is used in fitting, calibration or preprocessing.",
    "Mean field training": "Training-only patient/slide-balanced PCA uses 96 Kaiko axes. A standardized weighted ridge head predicts log(raw spot mean + 0.5) from slide PC means and SDs, with penalty 2. A second ridge head predicts within-slide-centered log1p(raw count) from centered local, 6- and 18-neighbor PCs, with penalty 0.5. The raw slide mean has a patient-balanced training-only multiplicative retransformation. Each patient, then slide, has equal fitting weight. Spot weight is uniform within slide.",
    "Physical field": "Original ST lattice at 200 µm pitch, circular 50 µm radius. Positive continuous Gaussian lattice interpolation with 100 µm bandwidth and a constant component. H&E-only nearest anchors fill the finite bounding rectangle plus three pitches on each side. Disk masses use the noncentral chi-square CDF and nominal gradients use the analytic boundary integral. One gene-wise scale fixes the nominal integrated slide mean to the H&E slide head. The field is an interpolation of spot-level embeddings.",
    "Geometry and pairing": "Nine shifts: zero and eight directions of length 50 µm. Direction weights are isotropic and learned total nonzero mass is shared across directions, genes and blocks. One deterministic maximum-cardinality cardinal-neighbor matching per slide uses physical spot coordinates and no expression or gradient. Unmatched H&E spots remain in the field and pairs missing an assay partner are omitted from scoring. Gene-pair strata use the sign of the nominal gradient dot product in counts²/µm² with a 1e-14 flat tolerance. The shift radius is a platform-scale perturbation.",
    "Gamma and coupling": "Fit one global shape/rate kappa and one nonzero shift mass by pooled inner out-of-fold patient-macro joint NLL (kappa bounded 0.01–1000, mass 0–1). The geometric rival keeps the same shared block Gamma and enumerates all 81 independent shift combinations, matching each spot vector's marginal. Fixed independent NB shares its Gamma across genes within a spot and draws separate Gammas across spots.",
    "Signed statistical rival": "Rank-two common/contrast lognormal attenuation uses one variance and pair-dependent signed correlation. Correlation is 0.98*tanh of an intercept, standardized H&E cosine distance and absolute log nominal spot-total ratio. It sees no gradients or shifts. Fit on the same inner OOF fields and patient-macro likelihood with a 0.002 ridge penalty on the two correlation slopes. Mode-adaptive Gauss–Hermite integration uses 9 nodes per dimension in fitting and 15 in final scoring; the marginal zero quadrature uses 15 nodes.",
    "Estimand and inference": "Joint likelihood scores all 16 count channels in each STNet spot pair with a single block shift and Gamma. Average pairs within patient then weight patients equally. Positive delta favors Paradigm II. Report percentile paired patient bootstrap (10,000, seed 1729), including reselecting the strongest rival in each resample. Gene-specific diagnostics score the projected two-count joint law and reuse the same fitted blocks. Zero calibration reports both the absolute patient-macro rate gap and the mean within-patient absolute error.",
    "Directional gate": "Go requires gain ≥0.10 nat per spatial pair against the strongest rival, two-sided paired CI lower bound >0, and positive opposite-gradient projected gain against the geometric rival. Observed and predicted total covariance sign flips and brightness-adjusted covariance are mechanism diagnostics.",
    "External transfer": "A1, B1, C1, D1 with no STNet donor or image matches. Exact Ensembl stable-ID to display-symbol crosswalk from Ensembl REST. Carry the same frozen parameters and field into HER2ST and score the intersection of the eight full-STNet genes with all four source gene inventories. No depth adaptation. This checks direction on a reduced common panel.",
}


class Sample:
    def __init__(self, slide):
        self.slide = slide
        self.gene_index = {g: i for i, g in enumerate(slide.genes)}
        self.grid = np.array([tuple(map(int, s.split("x"))) for s in slide.spot_ids])
        self.geometry = Footprints(self.grid)
        self.pairs = adjacent_pairs(self.grid)
        x = slide.embeddings.astype(np.float64)
        self.raw_features = slide.embeddings
        self.local = context(slide.embeddings, self.grid.astype(float))
        self.mean = x.mean(axis=0)
        self.second_moment = x.T @ x / len(x)
        self.raw_totals = slide.counts.sum(axis=0, dtype=np.int64)
        edges = x[self.pairs]
        self.distance = 1 - np.einsum("pd,pd->p", edges[:, 0], edges[:, 1]) / np.maximum(
            np.linalg.norm(edges[:, 0], axis=1) * np.linalg.norm(edges[:, 1], axis=1), 1e-15)

    def design(self, axes):
        projected = self.raw_features @ axes
        slide = np.r_[projected.mean(axis=0), projected.std(axis=0)]
        local = (self.local.reshape(-1, self.raw_features.shape[1]) @ axes).reshape(len(projected), -1)
        return slide, local

    def examples(self, field, genes, external, scored=None):
        view = [SYMBOLS[g] if external else g for g in genes]
        valid = [i for i, gene in enumerate(view) if gene in self.gene_index and (scored is None or genes[i] in scored)]
        if not valid:
            raise ValueError(f"{self.slide.name} has no measurable panel genes")
        m, grad = field.predict(*self.design(field.axes), self.geometry)
        pairs = self.pairs
        assay_rows = np.arange(len(self.grid))
        keep = np.ones(len(pairs), dtype=bool)
        if self.slide.paired is not None:
            keep = self.slide.paired[pairs].all(axis=1)
            assay_rows = np.cumsum(self.slide.paired) - 1
        full = m[pairs[keep]]
        mp = full[:, :, valid]
        g = grad[pairs[keep]][:, :, valid]
        cols = [self.gene_index[view[i]] for i in valid]
        y = self.slide.counts[assay_rows[pairs[keep]][..., None], cols].astype(np.float64)
        dot = np.einsum("pgd,pgd->pg", g[:, 0], g[:, 1])
        contrast = np.abs(np.log(full[:, 0, :, 0].sum(axis=1) / full[:, 1, :, 0].sum(axis=1)))
        return Example(self.slide.patient, self.slide.name, [genes[i] for i in valid],
                       PairCounts(y, mp), dot, np.column_stack((self.distance[keep], contrast)),
                       int((~keep).sum()))


@dataclass
class Example:
    patient: str
    slide: str
    genes: list
    counts: PairCounts
    dot: np.ndarray
    covariates: np.ndarray
    dropped_pairs: int


@dataclass
class MeanField:
    axes: np.ndarray
    slide: tuple
    spatial: tuple
    correction: np.ndarray

    def predict(self, summary, local, geometry):
        mean = np.exp(summary @ self.slide[0] + self.slide[1]) * self.correction
        nodes = np.exp(local @ self.spatial[0] + self.spatial[1])
        m, grad = geometry.integrate(nodes, mean)
        if not np.isfinite(m).all() or np.min(m) <= 0:
            raise ArithmeticError("Nonpositive or nonfinite H&E footprint integral")
        return m, grad


def fit_field(samples, genes):
    nslide = Counter(s.slide.patient for s in samples)
    weight = np.array([1 / (len(nslide) * nslide[s.slide.patient]) for s in samples])
    center = weight @ np.stack([s.mean for s in samples])
    covariance = sum(w * s.second_moment for w, s in zip(weight, samples)) - np.outer(center, center)
    axes = linalg.eigh(covariance, subset_by_index=[len(center) - 96, len(center) - 1])[1]
    summary, local = zip(*(s.design(axes) for s in samples))
    counts = [s.slide.counts[:, [s.gene_index[g] for g in genes]].astype(np.float64) for s in samples]
    means = np.stack([y.mean(axis=0) for y in counts])
    slide = ridge(np.stack(summary), np.log(means + 0.5), weight, 2.0)
    correction = (weight @ means) / (weight @ np.exp(np.stack(summary) @ slide[0] + slide[1]))
    spatial_y = [np.log1p(y) for y in counts]
    spot_weight = np.concatenate([np.full(len(y), w / len(y)) for w, y in zip(weight, counts)])
    spatial = ridge(np.concatenate(local), np.concatenate([y - y.mean(axis=0) for y in spatial_y]),
                    spot_weight, 0.5)
    return MeanField(axes, slide, spatial, correction)


@dataclass
class Calibration:
    kappa: float
    shift_mass: float
    signed_params: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    optimization: dict

    def pln(self, h):
        params = self.signed_params
        return np.exp(params[0]), 0.98 * np.tanh(params[1] + ((h - self.center) / self.scale) @ params[2:])

    def record(self):
        return dict(kappa=self.kappa, shift_mass=self.shift_mass, pi=shift_prior(self.shift_mass).tolist(),
                    pln_log_sigma_and_correlation_coefficients=self.signed_params.tolist(),
                    pln_training_covariate_mean=self.center.tolist(), pln_training_covariate_scale=self.scale.tolist(),
                    optimization=self.optimization)


def fit_calibration(examples):
    patient_n = Counter()
    for e in examples:
        patient_n[e.patient] += len(e.counts.y)
    w = np.concatenate([np.full(len(e.counts.y), 1 / (len(patient_n) * patient_n[e.patient])) for e in examples])
    n, mass, ylogm, factorial = (np.concatenate([getattr(e.counts, name) for e in examples])
                                 for name in ("n", "mass", "ylogm", "factorial"))
    total, exposure = n.sum(axis=1)[:, None], mass.sum(axis=1)
    log_rate, combinatorial = ylogm.sum(axis=1), factorial.sum(axis=1)[:, None]

    def joint(params):
        ll = gamma_terms(exposure, log_rate, total, combinatorial, np.exp(params[0]))
        return -w @ special.logsumexp(ll + log_weights(shift_prior(params[1])), axis=1)

    fit = optimize.minimize(joint, [0.0, 0.5], method="L-BFGS-B",
                            bounds=[(np.log(.01), np.log(1000)), (0, 1)], options={"ftol": 1e-12})
    h = np.concatenate([e.covariates for e in examples])
    center = w @ h
    scale = np.maximum(np.sqrt(w @ (h - center)**2), 1e-8)
    z = (h - center) / scale
    allocation = (ylogm[..., 0] - n * np.log(mass[..., 0]) - factorial).sum(axis=1)

    def signed(params):
        sigma, rho = np.exp(params[0]), 0.98 * np.tanh(params[1] + z @ params[2:])
        return (-w @ (pln_log_prob(n, mass[..., 0], sigma, rho, order=9) + allocation)
                + .002 * np.square(params[2:]).sum())

    pln = optimize.minimize(signed, [-0.4, 0.3, 0., 0.], method="L-BFGS-B",
                           bounds=[(np.log(.03), np.log(2)), (-3, 3), (-3, 3), (-3, 3)],
                           options={"ftol": 1e-10, "eps": 1e-5})
    if not (fit.success and pln.success):
        raise ArithmeticError(f"Calibration failed: Gamma {fit.message}, PLN {pln.message}")
    details = {name: dict(value=float(f.fun), evaluations=int(f.nfev), iterations=int(f.nit), message=str(f.message))
               for name, f in (("gamma", fit), ("pln", pln))}
    details["inner_pairs"] = len(n)
    details["inner_patients"] = len(patient_n)
    return Calibration(float(np.exp(fit.x[0])), float(fit.x[1]), pln.x, center, scale, details)


def ranked_panel(training):
    genes = np.array(sorted(set.intersection(*(set(s.gene_index) for s in training))))
    totals = np.zeros(len(genes))
    n = 0
    for s in training:
        # Accumulate along the native contiguous gene axis before subselecting.
        totals += s.raw_totals[[s.gene_index[g] for g in genes]]
        n += len(s.slide.counts)
    order = np.lexsort((genes, -totals))[:8]
    if len(order) != 8 or np.any(totals[order] <= 0):
        raise ValueError("Fewer than eight expressed genes on the training common support")
    return genes[order].tolist(), dict(zip(genes[order], (totals[order] / n).tolist()))


def train_fold(samples, train, validation, fold, external=False):
    def subset(groups):
        return [s for s in samples if s.slide.patient in groups]

    inner = grouped_folds(train, 3, SEED + fold)
    calibration_set, records = [], []
    for t, v in inner:
        it, iv = subset(t), subset(v)
        genes, means = ranked_panel(it)
        field = fit_field(it, genes)
        generated = [s.examples(field, genes, False) for s in iv]
        calibration_set.extend(generated)
        records.append(dict(train=list(t), validation=list(v), genes=genes, raw_means=means,
                            pairs=sum(len(e.dot) for e in generated),
                            scored_gene_counts={e.slide: len(e.genes) for e in generated}))
    print(f"  fold {fold}: calibrating {sum(len(e.dot) for e in calibration_set):,} inner OOF pairs", flush=True)
    cal = fit_calibration(calibration_set)
    t = subset(train)
    genes, means = ranked_panel(t)
    field = fit_field(t, genes)
    scored = genes
    if external:
        scored = [g for g in genes if all(SYMBOLS[g] in s.gene_index for s in validation)]
    examples = [s.examples(field, genes, external, scored) for s in validation]
    if not external and any(e.genes != genes for e in examples):
        raise ValueError("The planned 16-channel STNet endpoint requires all eight held-out genes")
    details = dict(fold=fold, train_patients=list(train), test_patients=sorted({e.patient for e in examples}),
                   train_slides=[s.slide.name for s in t], test_slides=[e.slide for e in examples],
                   inner=records, genes=genes, raw_means=means, scored_genes=scored, **cal.record())
    return details, [score_example(e, cal) for e in examples]


def score_example(e, cal):
    mc = e.counts
    k, pi = cal.kappa, shift_prior(cal.shift_mass)
    pln = cal.pln(e.covariates)
    primary_nll = -mc.scores(k, pi, pln)
    panel_zero = zero_probabilities(mc.mass, k, pi, pln)
    n, _, g, k_shift = mc.m.shape
    y = mc.y.transpose(0, 2, 1).reshape(-1, 2, 1)
    m = mc.m.transpose(0, 2, 1, 3).reshape(-1, 2, 1, k_shift)
    pair_genes = PairCounts(y, m)
    gene_pln = pln[0], np.repeat(pln[1], g)
    gene_nll = -pair_genes.scores(k, pi, gene_pln)
    gene_zero = zero_probabilities(pair_genes.mass, k, pi, gene_pln)
    mu, brightness, shift = covariance_terms(m[:, :, 0], k, pi)
    residual = (y[:, :, 0] - mu).prod(axis=1)
    independent = mu.prod(axis=1) / k
    covariance = np.column_stack((e.dot.ravel(), residual, brightness, shift, brightness + shift,
                                  residual - independent, (1 + 1/k) * shift))
    check = np.arange(0, n, max(1, n // 12))
    alternate = pln_log_prob(mc.n[check], mc.mass[check, :, 0], pln[0], pln[1][check], order=21)
    standard = pln_log_prob(mc.n[check], mc.mass[check, :, 0], pln[0], pln[1][check])
    return dict(patient=e.patient, slide=e.slide, genes=e.genes, nll=primary_nll,
                gene_nll=gene_nll.reshape(n, g, len(ARMS)), covariance=covariance.reshape(n, g, -1),
                zeros=[panel_zero, gene_zero], zero_truth=[zero_events(mc.n), zero_events(pair_genes.n)],
                paired_y=mc.y, nominal=mc.m[..., 0], min_intensity=float(mc.m.min()),
                max_intensity=float(mc.m.max()), dropped_pairs=e.dropped_pairs,
                pln_rho=distribution(pln[1]), quadrature_max_delta=float(np.max(abs(alternate - standard))))


def zero_events(n):
    return np.column_stack((n == 0, n.sum(axis=1) == 0))


def zero_summary(forecast, truth):
    pred = np.column_stack((forecast[:, :, :2].mean(axis=(0, 2)), forecast[:, :, 2].mean(axis=0)))
    obs = np.array([truth[:, :2].mean(), truth[:, 2].mean()])
    return np.stack((np.broadcast_to(obs, pred.shape), pred, abs(pred - obs)), axis=-1)


def arm_means(a):
    return dict(zip(ARMS, a.mean(axis=0).tolist()))


COV_KEYS = ("mean_gradient_dot", "empirical_residual_cov", "predicted_brightness_cov", "predicted_shift_cov",
            "predicted_total_cov", "empirical_above_independent_shift_cov", "predicted_above_independent_shift_cov")


def strata_summary(cov, nll):
    masks = cov[:, 0] > 1e-14, cov[:, 0] < -1e-14, abs(cov[:, 0]) <= 1e-14
    return {name: dict(n=int(keep.sum()), nll=arm_means(nll[keep]),
                       negative_predicted_fraction=float((cov[keep, 4] < 0).mean()),
                       **dict(zip(COV_KEYS, cov[keep].mean(axis=0).tolist())))
            for name, keep in zip(STRATA, masks) if keep.any()}


def patient_summary(rows):
    genes = sorted({g for row in rows for g in row["genes"]})
    counts = np.concatenate([row["paired_y"] for row in rows])
    strata = strata_summary(np.concatenate([r["covariance"].reshape(-1, len(COV_KEYS)) for r in rows]),
                            np.concatenate([r["gene_nll"].reshape(-1, len(ARMS)) for r in rows]))
    by_gene = {}
    for gene in genes:
        selected = [(r, r["genes"].index(gene)) for r in rows if gene in r["genes"]]
        nll, y, m, cov = (np.concatenate([r[k][:, j] if k in ("gene_nll", "covariance")
                                         else r[k][:, :, j] for r, j in selected])
                           for k in ("gene_nll", "paired_y", "nominal", "covariance"))
        by_gene[gene] = dict(pairs=len(nll), zero_fraction=float((y == 0).mean()), count=distribution(y),
                             nominal_mean=float(m.mean()), nominal_abs_error=float(abs(y-m).mean()),
                             nll=arm_means(nll), strata=strata_summary(cov, nll))
    zeros = [zero_summary(np.concatenate([r["zeros"][i] for r in rows]),
                          np.concatenate([r["zero_truth"][i] for r in rows])) for i in range(2)]
    return dict(pairs=len(counts), paired_gene_observations=int(counts.size),
                nll=arm_means(np.concatenate([r["nll"] for r in rows])),
                projected_nll_sum_per_pair=arm_means(np.concatenate([r["gene_nll"].sum(axis=1) for r in rows])),
                zero_calibration=dict(gene=zeros[1].tolist(), panel=zeros[0].tolist()), strata=strata,
                by_gene=by_gene, paired_count=distribution(counts),
                paired_zero_fraction=float((counts == 0).mean()),
                slides=[dict(slide=r["slide"], pairs=len(r["nll"]), dropped_pairs=r["dropped_pairs"],
                             min_shifted_intensity=r["min_intensity"], max_shifted_intensity=r["max_intensity"],
                             pln_rho=r["pln_rho"], quadrature_max_delta=r["quadrature_max_delta"]) for r in rows])


def summarize(rows):
    groups = {p: patient_summary([row for row in rows if row["patient"] == p])
              for p in sorted({row["patient"] for row in rows})}
    values = np.array([[r["nll"][arm] for arm in ARMS] for r in groups.values()])
    means = values.mean(axis=0)
    best = int(np.argmin(means[:-1]))
    draws = np.random.default_rng(BOOT_SEED).integers(len(groups), size=(BOOT_DRAWS, len(groups)))
    boot = values[draws].mean(axis=1)
    compare = {}
    for i, arm in enumerate(ARMS[:-1]):
        delta = values[:, i] - values[:, -1]
        compare[arm] = dict(delta=float(delta.mean()), ci95=np.quantile(boot[:, i] - boot[:, -1], [.025, .975]).tolist(),
                            wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()),
                            ties=int((abs(delta) <= 1e-12).sum()), patients=dict(zip(groups, delta.tolist())))
    strata = {}
    for name in STRATA:
        available = {p: g["strata"][name] for p, g in groups.items() if name in g["strata"]}
        if not available:
            continue
        score = np.array([[r["nll"][arm] for arm in ARMS] for r in available.values()])
        strata[name] = dict(patients=len(available), n=sum(r["n"] for r in available.values()),
                            nll=arm_means(score), delta_vs_geometric=float((score[:, 2]-score[:, -1]).mean()),
                            delta_vs_primary_rival=float((score[:, best]-score[:, -1]).mean()),
                            **{k: float(np.mean([r[k] for r in available.values()]))
                               for k in (*COV_KEYS, "negative_predicted_fraction")})
    both = [g["strata"] for g in groups.values() if {"same", "opposite"} <= g["strata"].keys()]
    contrasts = {k: float(np.mean([r["opposite"][k] - r["same"][k] for r in both]))
                 for k in ("empirical_residual_cov", "predicted_shift_cov", "predicted_total_cov")}
    return dict(patients=groups, pairs=sum(g["pairs"] for g in groups.values()),
                nll=dict(zip(ARMS, means.tolist())), strongest_rival=ARMS[best], comparisons=compare,
                strongest_reselected_bootstrap_ci95=np.quantile(boot[:, :-1].min(axis=1)-boot[:, -1], [.025, .975]).tolist(),
                strata=strata, opposite_minus_same_covariance=contrasts,
                zero_calibration={k: np.mean([r["zero_calibration"][k] for r in groups.values()], axis=0).tolist()
                                  for k in ("gene", "panel")},
                quadrature_max_delta=max(r["quadrature_max_delta"] for r in rows))


def check_gate(stnet):
    top = stnet["comparisons"][stnet["strongest_rival"]]
    same, opposite = (stnet["strata"][k] for k in ("same", "opposite"))
    parts = dict(meets_0_10=top["delta"] >= 0.10, positive_ci=top["ci95"][0] > 0,
                 opposite_improves_vs_independent_shift=opposite["delta_vs_geometric"] > 0)
    return dict(verdict="Go" if all(parts.values()) else "No-Go", **parts,
                covariance_diagnostics=dict(
                    empirical_sign_flip=same["empirical_residual_cov"] > 0 > opposite["empirical_residual_cov"],
                    predicted_sign_flip=same["predicted_total_cov"] > 0 > opposite["predicted_total_cov"]))


def table(headers, rows):
    def cell(v):
        return f"{v:.8g}" if isinstance(v, (float, np.floating)) else str(v)
    return ["| " + " | ".join(map(cell, row)) + " |"
            for row in (headers, ["---"] * len(headers), *rows)]


def markdown(result):
    st, ex = result["STNet"], result["HER2ST_A1_D1"]
    verdict = result["gate"]["verdict"]
    r = st["strongest_rival"]
    d = st["comparisons"][r]
    geo = st["comparisons"][GEOMETRIC]
    s, o = (st["strata"][q] for q in ("same", "opposite"))
    boundary = sum(f["shift_mass"] >= 1 - 1e-10 for f in result["folds"])
    out = ["# Paradigm II minimal discriminative pilot", "",
           f"**{verdict}.** On {st['pairs']:,} held-out STNet pairs from 23 patients and 67 slides, "
           f"Paradigm II scored {st['nll'][FULL]:.6f} nat/pair. The strongest rival, `{r}`, scored "
           f"{st['nll'][r]:.6f}. The paired gain was {d['delta']:+.6f} nat/pair "
           f"(95% CI [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}], {d['wins']}/23 wins). "
           f"Gain versus the same-marginal geometric rival was {geo['delta']:+.6f} nat/pair.", "",
           f"The exact shift covariance was {s['predicted_shift_cov']:+.6g} on same-gradient gene-pairs and "
           f"{o['predicted_shift_cov']:+.6g} on opposite-gradient gene-pairs. The corresponding empirical "
           f"residual cross-products averaged {s['empirical_residual_cov']:+.6g} and {o['empirical_residual_cov']:+.6g}. "
           "The cross-products include H&E mean error and shared depth. An externally unmeasured registration error cannot be identified from their agreement alone.",
           "", "## Assumptions & Choices", "", *table(("Item", "Choice"), list(ASSUMPTIONS.items())), "",
           "The platform geometry comes from [He et al.](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf) and "
           "[Andersson et al.](https://www.nature.com/articles/s41467-021-26271-2). The frozen symbol crosswalk uses "
           "[Ensembl stable-ID lookup](https://rest.ensembl.org/documentation/info/lookup).", "",
           "For each gene, the interpolated density is proportional to the H&E anchor mean plus a sum of "
           "Gaussian bumps weighted by the anchor deviations from that mean. A common Gaussian lattice "
           "normalizer bounds the sum of the bump weights by one, so this is a positive weighted combination "
           "of the anchor means and the constant component. Integrating one bump over a displaced disk "
           "gives a noncentral chi-square CDF. The resulting multivariate negative binomial likelihood "
           "is a mixture over shared offsets.", "",
           "## STNet patient-macro joint score", "",
           *table(("Arm", "NLL, nat/pair", "Gain of Paradigm II", "Paired 95% CI", "Patient wins"),
                  [(a, st["nll"][a], q["delta"], f"[{q['ci95'][0]:+.6f}, {q['ci95'][1]:+.6f}]", f"{q['wins']}/23")
                   for a, q in st["comparisons"].items()] + [(FULL, st["nll"][FULL], "—", "—", "—")]), "",
           "Go criteria are evaluated individually below. Bootstrap re-selection of the best rival gave "
           f"[{st['strongest_reselected_bootstrap_ci95'][0]:+.6f}, {st['strongest_reselected_bootstrap_ci95'][1]:+.6f}].", "",
           *table(("Criterion", "Passed"), [(k, v) for k, v in result["gate"].items() if isinstance(v, bool)]), "",
           "## Calibrated shift and shared depth", "",
           *table(("Fit", "Inner pairs", "Kappa", "P(nonzero shift)", "PLN sigma"),
                  [(f["fold"], f["optimization"]["inner_pairs"], f["kappa"], f["shift_mass"],
                    np.exp(f["pln_log_sigma_and_correlation_coefficients"][0]))
                   for f in (*result["folds"], result["external_fit"])]), "",
           f"Nonzero shift mass reached the upper bound in {boundary}/5 outer fits. "
           "The fitted mass describes the fixed candidate lattice under this likelihood.", "",
           "## Gradient and covariance diagnostics", "",
           "NLL gains here use the projected two-count joint law in nat per gene-pair. Covariances are in counts². "
           "Subtracting the matched independent-shift covariance removes the shared Gamma baseline with identical spot marginals.", "",
           *table(("Cohort", "Stratum", "Gene-pairs", "Gain vs strongest", "Gain vs independent shift", "Observed covariance",
                   "Brightness", "Shift", "Predicted total", "Observed above independent shift", "Predicted above independent shift", "Fraction negative total"),
                  [(cohort, name, x["n"], x["delta_vs_primary_rival"], x["delta_vs_geometric"], x["empirical_residual_cov"],
                    x["predicted_brightness_cov"], x["predicted_shift_cov"], x["predicted_total_cov"],
                    x["empirical_above_independent_shift_cov"], x["predicted_above_independent_shift_cov"],
                    x["negative_predicted_fraction"])
                   for cohort, data in (("STNet", st), ("HER2ST A1–D1", ex)) for name, x in data["strata"].items()]), "",
           "## Zero calibration", "",
           "Each cell lists the observed rate, predicted rate, absolute gap between those macro rates, "
           "and mean absolute within-patient rate error. Gene and panel windows are scored separately.", ""]
    zrows = []
    for cohort, data in (("STNet", st), ("HER2ST A1–D1", ex)):
        for scope, values in data["zero_calibration"].items():
            for arm, (single, merged) in zip(ARMS, values):
                formatted = [" / ".join(f"{n:.6f}" for n in (obs, pred, abs(obs - pred), err))
                             for obs, pred, err in (single, merged)]
                zrows.append((cohort, scope, arm, *formatted))
    out += table(("Cohort", "Scope", "Arm", "Single spot", "Two spots merged"), zrows)
    f = result["external_fit"]
    out += ["", "## Frozen HER2ST A1–D1 directional check", "",
            f"Scored {ex['pairs']:,} pairs across four disjoint donors. The common panel was "
            f"{', '.join(SYMBOLS[g] for g in f['scored_genes'])} ({len(f['scored_genes'])}/8). "
            f"Absent genes reduce this external endpoint to {2 * len(f['scored_genes'])} observed count channels.", "",
            *table(("Arm", "NLL, nat/pair", "Gain of Paradigm II", "Patient wins"),
                   [(a, n, ex['comparisons'][a]['delta'] if a != FULL else "—",
                     f"{ex['comparisons'][a]['wins']}/4" if a != FULL else "—") for a, n in ex["nll"].items()]), "",
            "## Data and numerical audit", "",
            f"The STNet matching covered {2 * st['pairs']:,} of {result['audit']['STNet']['spots']:,} native spots. "
            "Unmatched spots contributed H&E anchors.", "",
            *table(("Cohort", "Patients", "Slides", "Native spots", "Native zero fraction", "Library median / max", "Patient median-library fold range"),
                   [(name, len(q["patients"]), len(q["slides"]), q["spots"], q["zero_fraction"],
                     f"{q['library']['median']:.0f} / {q['library']['max']:.0f}", q["patient_median_library"]["fold_range"])
                    for name, q in result["audit"].items()]), "",
            f"Adaptive PLN quadrature on systematic paired subsamples changed by at most {st['quadrature_max_delta']:.6g} "
            f"nat on STNet and {ex['quadrature_max_delta']:.6g} nat on HER2ST when increased from 15 to 21 nodes per dimension. "
            "JSON includes the five exact splits, inner calibrations, patient deltas, gene errors and gradient strata, spot and library distributions, and slide-level support.",
            "", f"CPU thread budget {THREADS}, elapsed {result['seconds']:.1f} s. Slide preparation uses a "
            f"{THREADS}-worker pool with one BLAS thread per worker. The installed OpenBLAS backends report "
            f"{', '.join(str(b['num_threads']) for b in result['blas'])} threads during the fitting phase. "
            "Reproduce with `python -B scripts/07_pilot_p2_joint_counts.py`.", ""]
    return "\n".join(out)


def audited_splits(samples):
    prior = read_json(ROOT / "results/stage2a_morphofield.json")["STNet"]["folds"]
    patients = [s.slide.patient for s in samples]
    outer = grouped_folds(patients, 5, SEED)
    for i, (train, test) in enumerate(outer, 1):
        expected = dict(fold=i, train_patients=list(train), test_patients=list(test),
                        train_slides=[s.slide.name for s in samples if s.slide.patient in train],
                        test_slides=[s.slide.name for s in samples if s.slide.patient in test],
                        inner_patient_folds=[[list(a), list(b)] for a, b in grouped_folds(train, 3, SEED+i)])
        if any(prior[i-1][k] != value for k, value in expected.items()):
            raise ValueError(f"STNet fold {i} differs from the Stage 2A receipt")
    return outer


def main():
    start = perf_counter()
    stnet = load_stnet()
    external = [s for s in load_her2st() if s.name in EXTERNAL]
    if tuple(s.name for s in external) != EXTERNAL or len({s.patient for s in external}) != 4:
        raise ValueError("HER2ST A1–D1 inventory or donor count differs")
    if any(s.audit["stnet_same_donor_images"] or s.audit["stnet_identical_image"] for s in external):
        raise ValueError("HER2ST directional check contains STNet source overlap")
    if len({s.audit["encoder_weight_sha256"] for s in stnet + external}) != 1:
        raise ValueError("STNet and HER2ST Kaiko encoder weights differ")
    audit = {name: audit_cohort(slides) for name, slides in (("STNet", stnet), ("HER2ST_A1_D1", external))}
    print(f"Audited STNet ({len(stnet)} slides) and HER2ST A1–D1 ({len(external)} slides)", flush=True)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=THREADS) as pool:
        all_samples = list(pool.map(Sample, stnet + external))
    samples, ext = all_samples[:len(stnet)], all_samples[len(stnet):]
    splits = audited_splits(samples)
    print("Frozen full-STNet transfer to HER2ST A1–D1", flush=True)
    external_fit, ext_rows = train_fold(samples, sorted({s.patient for s in stnet}), ext, 6, external=True)
    transfer = summarize(ext_rows)
    print(f"  frozen HER2ST: {transfer['pairs']:,} pairs, {len(external_fit['scored_genes'])} common genes", flush=True)
    folds, rows = [], []
    for i, (train, test) in enumerate(splits, 1):
        print(f"STNet outer fold {i}/5: {', '.join(test)}", flush=True)
        detail, scored = train_fold(samples, train, [s for s in samples if s.slide.patient in test], i)
        folds.append(detail)
        rows.extend(scored)
        print(f"  freeze kappa={detail['kappa']:.6f} shift_mass={detail['shift_mass']:.6f}", flush=True)
    st = summarize(rows)
    result = dict(schema="virtualst.paradigm_ii_pilot.v1", assumptions=ASSUMPTIONS, threads=THREADS,
                  blas=threadpool_info(), python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  shift_um=(PITCH_UM*SHIFTS).tolist(), arm_order=ARMS, zero_scales=("single", "merged"),
                  zero_stats=("observed", "predicted", "mean_absolute_patient_error"),
                  panel_symbols=SYMBOLS, folds=folds, external_fit=external_fit, STNet=st,
                  HER2ST_A1_D1=transfer, audit=audit, gate=check_gate(st), seconds=perf_counter()-start)
    for path, contents in (("json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)),
                           ("md", markdown(result))):
        (ROOT / f"results/pilot_p2_joint_counts.{path}").write_text(contents.rstrip()+"\n", encoding="utf-8")
    print(f"{result['gate']['verdict']}: {st['pairs']:,} pairs, {st['comparisons'][st['strongest_rival']]['delta']:+.6f} nat/pair", flush=True)


if __name__ == "__main__":
    main()
