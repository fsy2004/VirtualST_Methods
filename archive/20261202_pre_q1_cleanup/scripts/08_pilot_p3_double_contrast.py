"""Run the two real-data Paradigm III pilots entirely on CPU."""
from __future__ import annotations

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "32"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import gzip
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.baselines.models import grouped_folds
from virtualst.data.loaders import distribution, load_her2st, load_stnet, read_json, require, sha256
from virtualst.pilots.p3_double_contrast_state import (
    disjoint, kernel_predict, macro, metric, paired_indices, patient_mean,
    patient_weights, ratio, ridge_path, score_pairs, solve_contrasts, split_program, visual_features,
)

SEED = 42
BANDWIDTHS = (.10, .20, .40, .80)
RIDGE = (.001, .01, .1, 1.)
PI_FLOORS = (.05, .10, .20)
TARGET = "CD14+ Monocytes"
P3 = "ParadigmIII_DoubleContrast_Ratio"
COMPOSITION = "CompositionOnly_Head"
DIRECT = "DirectProgram_Head"
MATCHED = "UnfactorizedMatched_Head"
NAIVE = "NaiveProgram"
UNORTH = "UnorthogonalizedContrast"
OUT = ROOT / "results" / "pilot_p3_double_contrast"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583"
MSIGDB = "https://gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_G2M_CHECKPOINT.html"
# MSigDB human HALLMARK_G2M_CHECKPOINT, M5901 (CC-BY-4.0).
G2M = """
ABL1 AMD1 ARID4A ATF5 ATRX AURKA AURKB BARD1 BCL3 BIRC5 BRCA2 BUB1 BUB3 CASP8AP2 CBX1 CCNA2
CCNB2 CCND1 CCNF CCNT1 CDC20 CDC25A CDC25B CDC27 CDC45 CDC6 CDC7 CDK1 CDK4 CDKN1B CDKN2C CDKN3
CENPA CENPE CENPF CHAF1A CHEK1 CHMP1A CKS1B CKS2 CTCF CUL1 CUL3 CUL4A CUL5 DBF4 DDX39A DKC1 DMD
DR1 DTYMK E2F1 E2F2 E2F3 E2F4 EFNA5 EGF ESPL1 EWSR1 EXO1 EZH2 FANCC FBXO5 FOXN3 G3BP1 GINS2
GSPT1 H2AX H2AZ1 H2AZ2 H2BC12 HIF1A HIRA HMGA1 HMGB3 HMGN2 HMMR HNRNPD HNRNPU HOXC10 HSPA8 HUS1
ILF3 INCENP JPT1 KATNA1 KIF11 KIF15 KIF20B KIF22 KIF23 KIF2C KIF4A KIF5B KMT5A KNL1 KPNA2 KPNB1
LBR LIG3 LMNB1 MAD2L1 MAP3K20 MAPK14 MARCKS MCM2 MCM3 MCM5 MCM6 MEIS1 MEIS2 MKI67 MNAT1 MT2A
MTF2 MYBL2 MYC NASP NDC80 NEK2 NOLC1 NOTCH2 NSD2 NUCLEOLIN NUMA1 NUP50 NUP98 NUSAP1 ODC1 ODF2
ORC5 ORC6 PAFAH1B1 PBK PDS5B PLK1 PLK4 PML POLA2 POLE POLQ PRC1 PRIM2 PRMT5 PRP4K PTTG1 PTTG3P
PURA RACGAP1 RAD21 RAD23B RAD54L RASAL2 RBL1 RBM14 RPA2 RPS6KA5 SAP30 SFPQ SLC12A2 SLC38A1
SLC7A1 SLC7A5 SMAD3 SMARCC1 SMC1A SMC2 SMC4 SNRPD1 SQLE SRSF1 SRSF10 SRSF2 SS18 STAG1 STIL
STMN1 SUV39H1 SYNCRIP TACC3 TENT4A TFDP1 TGFB1 TLE3 TMPO TNPO2 TOP1 TOP2A TPX2 TRA2B TRAIP
TROAP TTK UBE2C UBE2S UCK2 UPF1 WRN XPO1 YTHDC1
""".split()
IFN = "ISG15 MX1 IFIT1 IFIT2 IFIT3 IFI6 IFI44 IFI44L RSAD2 OAS1 OAS2 OAS3 OASL IRF7 XAF1 BST2 HERC5 IFITM1 IFITM3 EPSTI1".split()
PBMC_CONTROLS = "RPLP0 RPL13A RPS27A RPL32 RPL7 RPL8 RPS13".split()
MARKERS = tuple(s.split() for s in (
    "EPCAM KRT7 KRT19 MUC1 TACSTD2",
    "COL1A1 COL1A2 DCN LUM COL3A1 COL6A1",
    "CD52 CD3D TYROBP FCER1G C1QA CD74 CD68 CORO1A",
    "KRT15 KRT17",
    "ESR1 FOXA1 GATA3 KRT8 KRT18",
))
DESIGN_CONTROLS = "ARF1 HPRT1 PPIA CCT2 PSMB2 RAB7A RER1 UQCRC1".split()
VALID_CONTROLS = "COPB1 TBP PPIB CCT3 PSMB4 RAB11A VPS29 SDHA".split()
LINEAGES = ("epithelial", "stromal", "immune")
ST_ONLY_G2M = ("RPA2", "RPS6KA5")


def progress(message):
    print(message, flush=True)


def compressed_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter="\t"))


def unit_rows(counts):
    total = counts.sum(axis=-1, keepdims=True)
    return counts / np.where(total > 0, total, 1)


def load_pbmc(folder):
    gene_map = compressed_tsv(folder / "GSE96583_batch2.genes.tsv.gz")
    annotations = compressed_tsv(folder / "GSE96583_batch2.total.tsne.df.tsv.gz")
    require(annotations[0] == ["tsne1", "tsne2", "ind", "stim", "cluster", "cell", "multiplets"],
            "GSE96583 annotation header")
    hashes = {}
    for receipt in ("matrix_acquisition.json", "metadata_acquisition.json"):
        for row in read_json(folder / receipt)["records"]:
            path = folder / row["file"]
            hashes[path.name] = sha256(path)
            require(path.stat().st_size == row["bytes"] and hashes[path.name] == row["sha256"],
                    f"Input identity differs for {path.name}")
    path = folder / "declared_stim_barcode_map.tsv"
    hashes[path.name] = sha256(path)
    identity = read_json(folder / "annotation_identity.json")
    require(hashes[path.name] == identity["map_sha256"], "Stim barcode crosswalk checksum")
    with path.open(encoding="utf-8", newline="") as handle:
        map_rows = list(csv.DictReader(handle, delimiter="\t"))
    ordered, matrices, conditions = [], [], []
    for access, suffix, condition in (("GSM2560248", "2.1", "ctrl"), ("GSM2560249", "2.2", "stim")):
        ids = [g[0] for g in compressed_tsv(folder / f"{access}_barcodes.tsv.gz")]
        if condition == "stim":
            require(all(x["condition"] == condition for x in map_rows)
                    and [x["raw_barcode"] for x in map_rows] == ids, "Ordered stim barcodes")
            ids = [x["annotation_barcode"] for x in map_rows]
        ordered.extend(ids)
        conditions.extend([condition] * len(ids))
        with gzip.open(folder / f"{access}_{suffix}.mtx.gz", "rb") as handle:
            m = mmread(handle).T.tocsr()
        require(m.shape == (len(ids), len(gene_map)) and np.isfinite(m.data).all()
                and np.all((m.data >= 0) & (m.data == np.floor(m.data))), "Native PBMC counts")
        matrices.append(m.astype(np.int32))
    require(len(set(ordered)) == len(ordered)
            and ordered == [r[0] for r in annotations[1:]]
            and conditions == [r[4] for r in annotations[1:]], "PBMC barcode/condition alignment")
    data = sparse.vstack(matrices, format="csr")
    data.eliminate_zeros()
    meta = np.asarray(annotations[1:])
    good = (meta[:, 7] == "singlet") & (meta[:, 6] != "NA")
    cells = data[good]
    meta = meta[good]
    donors = sorted(set(meta[:, 3]))
    types = sorted(set(meta[:, 6]))
    require(len(donors) == len(types) == 8, "PBMC donor and lineage inventory")
    groups = [[np.flatnonzero((meta[:, 3] == donor) & (meta[:, 6] == lineage) &
                              (meta[:, 4] == cond))
               for lineage in types for cond in ("ctrl", "stim")] for donor in donors]
    require(all(len(g) > 0 for group in groups for g in group), "Incomplete donor-lineage-condition grid")
    libraries = np.asarray(cells.sum(axis=1)).ravel()
    audit = dict(native_shape=list(data.shape), filtered_shape=list(cells.shape),
                 zero_fraction=1 - cells.nnz / (cells.shape[0] * cells.shape[1]),
                 multiplets=dict(Counter(row[-1] for row in annotations[1:])),
                 excluded_unlabelled_singlets=int(((np.asarray(annotations[1:])[:, 7] == "singlet") &
                                                  (np.asarray(annotations[1:])[:, 6] == "NA")).sum()),
                 mapped_stim_ids_changed=sum(r["raw_barcode"] != r["annotation_barcode"] for r in map_rows),
                 input_sha256=hashes, donors=donors, types=types, library=distribution(libraries),
                 donor_library={d: distribution(libraries[meta[:, 3] == d]) for d in donors},
                 cells_by_donor_lineage_condition={
                     d: {t: dict(ctrl=len(g[2*i]), stim=len(g[2*i+1])) for i, t in enumerate(types)}
                     for d, g in zip(donors, groups)})
    return gene_map, cells, donors, types, groups, audit


def pool(cells, groups):
    idx = np.concatenate(groups)
    row = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    collect = sparse.csr_matrix((np.ones(len(idx), dtype=np.int32), (row, idx)),
                                shape=(len(groups), cells.shape[0]))
    return collect @ cells


def pbmc_controls(a, shifts, sigma, b, target, seed):
    z = np.random.default_rng(seed)
    pi = z.uniform(.05, .80, size=1200)
    s = z.uniform(0, 1, size=len(pi))
    background = [i for i in range(a.shape[1]) if i != target]
    nuisance = z.dirichlet(np.full(len(background), .7), size=len(pi)) * (1 - pi[:, None])
    change = nuisance * z.uniform(.05, .95, size=nuisance.shape)
    naive = np.zeros(len(b))
    ranked = np.argsort(-(b / np.sqrt(sigma)), kind="stable")
    hits = ranked[b[ranked] > 0][:25]
    naive[hits] = 1 / len(hits)
    unconstrained = b / sigma
    unconstrained /= b @ unconstrained
    coefs = np.stack((naive, unconstrained), axis=1)
    mapped = (nuisance @ (a[:, background].T @ coefs) + change @ (shifts[:, background].T @ coefs)
              + pi[:, None] * (a[:, target] @ coefs) + (pi * s)[:, None] * (b @ coefs))
    centered = mapped - mapped.mean(axis=0)
    slope = centered.T @ (s - s.mean()) / np.square(centered).sum(axis=0)
    return coefs * slope, s.mean() - mapped.mean(axis=0) * slope, hits


def pbmc_mixtures(pooled, design, validation, ifn_size, coef, offset, target, scenario):
    # Each row is one region made from eight separately sampled molecular spots.
    # Fixed design-panel RNA shares induce exact factorial contrasts.
    low_pi, high_pi, non_pi, non_s = scenario
    roi, replicates = non_pi.shape[:2]
    n_types = pooled.shape[0] // (roi * replicates * 2)
    design_counts = pooled[:, design].astype(np.float64)
    depth = np.asarray(design_counts.sum(axis=1)).ravel()
    require(np.all(depth > 0), "PBMC sampling yielded a zero design library")
    signals = (design_counts @ coef / depth[:, None]).reshape(roi, replicates, n_types, 2, -1)
    back_types = [i for i in range(n_types) if i != target]
    background = np.einsum("bri,brif->brf", non_pi, signals[:, :, back_types, 0] +
                          non_s[..., None] * (signals[:, :, back_types, 1] -
                                              signals[:, :, back_types, 0]))
    v = pooled[:, validation].toarray() / depth[:, None]
    v = v.reshape(roi, replicates, n_types, 2, -1)[:, :, target]
    states, truth, pi_true, assigned = [], [], [], []
    for pi, s in ((low_pi, .15), (low_pi, .85), (high_pi, .15), (high_pi, .85)):
        value = signals[:, :, target, 0] * (1 - s) + signals[:, :, target, 1] * s
        aggregate = ((1 - pi[:, None, None]) * background + pi[:, None, None] * value).mean(axis=1)
        aggregate[:, 2:] += offset
        states.append(aggregate)
        truth.append(unit_rows(((1 - s) * v[:, :, 0] + s * v[:, :, 1]).sum(axis=1))[:, :ifn_size])
        pi_true.append(pi)
        assigned.append(np.full(roi, s))
    return tuple(np.stack(rows, axis=1) for rows in (states, truth, pi_true, assigned))


def score_pbmc_fold(signals, observed, pi, assigned, ref_validation, ifn_symbols):
    p3, covered = ratio(signals[..., 0], signals[..., 1], floor=.025)
    pred = {P3: p3, NAIVE: signals[..., 2], UNORTH: signals[..., 3]}
    lo, hi = ref_validation
    state = (observed.sum(axis=-1) - lo.sum()) / (hi - lo).sum()
    flat = np.arange(state.size).reshape(state.shape)
    same_pi = flat[:, [[0, 1], [2, 3]]].reshape(-1, 2)
    same_state = flat[:, [[0, 2], [1, 3]]].reshape(-1, 2)
    keep_pairs = lambda p: p[covered.ravel()[p].all(axis=1)]
    same_pi, same_state = keep_pairs(same_pi), keep_pairs(same_state)
    results = {}
    for name, y in pred.items():
        results[name] = dict(all=metric(y[covered], state[covered]),
                             assigned_state=metric(y[covered], assigned[covered]),
                             matched_abundance=score_pairs(y.ravel(), state.ravel(), same_pi),
                             matched_state=score_pairs(y.ravel(), state.ravel(), same_state),
                             positive_confounding=metric(y[:, [0, 3]][covered[:, [0, 3]]],
                                                         state[:, [0, 3]][covered[:, [0, 3]]]),
                             negative_confounding=metric(y[:, [1, 2]][covered[:, [1, 2]]],
                                                         state[:, [1, 2]][covered[:, [1, 2]]]))
    per_gene = {
        symbol: {name: metric(y[covered], ((observed[..., j] - lo[j]) / (hi[j] - lo[j]))[covered])
                 for name, y in pred.items()}
        for j, symbol in enumerate(ifn_symbols) if hi[j] - lo[j] > 1e-4
    }
    error = np.abs(p3 - state)
    row, condition = np.unravel_index(np.nanargmax(error), error.shape)
    return dict(metrics=results, validation_genes=per_gene, coverage=float(covered.mean()),
                covered=int(covered.sum()), regions=state.size, assigned_pi=distribution(pi.ravel()),
                denominator=distribution(signals[..., 1].ravel()),
                pi_accuracy=metric(signals[..., 1].ravel(), pi.ravel()),
                observed_state=distribution(state.ravel()),
                largest_error=dict(block=int(row), factorial_condition=int(condition),
                                   prediction=float(p3[row, condition]), truth=float(state[row, condition]),
                                   pi=float(pi[row, condition]), error=float(error[row, condition])))


def native_pbmc_pools(cells, groups, target, n_regions, replicates, seed):
    """Pool native integer UMI counts from 64 observed cells per spot."""
    z = np.random.default_rng(seed + 1000)
    background = [idx for i, idx in enumerate(groups) if i // 2 != target]
    ctrl, stim, others = [], [], []
    shape = (n_regions, 4, replicates)
    for n_target, fraction in ((6, .15), (6, .85), (40, .15), (40, .85)) * n_regions:
        n_stim = round(n_target * fraction)
        for _ in range(replicates):
            ctrl.append(z.choice(groups[2 * target], size=n_target - n_stim))
            stim.append(z.choice(groups[2 * target + 1], size=n_stim))
            quotas = z.multinomial(64 - n_target, z.dirichlet(np.full(len(background), .7)))
            others.append(np.concatenate([z.choice(idx, size=n) for idx, n in zip(background, quotas)]))
    return (pool(cells, ctrl), pool(cells, stim), pool(cells, others)), shape


def score_native_pbmc(pools, shape, design, validation, coefficients, offset, ref_validation):
    control, treated, background = pools
    target = control + treated
    all_counts = (target + background)[:, design]
    depth = np.asarray(all_counts.sum(axis=1)).ravel()
    require(np.all(depth > 0), "Native PBMC mixture has zero design-panel library")
    responses = (all_counts @ coefficients / depth[:, None]).reshape(*shape, -1).mean(axis=2)
    responses[..., 2:] += offset
    independently_measured = (target[:, validation].toarray() / depth[:, None]).reshape(*shape, -1)
    val = unit_rows(independently_measured.sum(axis=2))[..., :len(IFN)].sum(axis=-1)
    baseline, shifted = ref_validation.sum(axis=-1)
    truth = (val - baseline) / (shifted - baseline)
    p3, covered = ratio(responses[..., 0], responses[..., 1], floor=.025)
    predictions = {P3: p3, NAIVE: responses[..., 2], UNORTH: responses[..., 3]}
    pi = np.asarray(target[:, design].sum(axis=1)).ravel() / depth
    pi = pi.reshape(shape).mean(axis=2)
    return dict(coverage=float(covered.mean()), covered=int(covered.sum()), regions=pi.size,
                actual_target_RNA_share=distribution(pi.ravel()),
                panel_UMI_per_64_cell_spot=distribution(depth),
                metrics={key: metric(p[covered], truth[covered]) for key, p in predictions.items()})


def coefficient_stability(weights):
    values = {"c": [], "d": [], "shared_genes": []}
    for i, (genes, a) in enumerate(weights):
        for other, b in weights[:i]:
            common, fi, si = np.intersect1d(genes, other, return_indices=True)
            values["shared_genes"].append(len(common))
            for key, left, right in (("c", a.c, b.c), ("d", a.d, b.d)):
                cos = (left[fi] @ right[si]) / (np.linalg.norm(left) * np.linalg.norm(right))
                values[key].append(float(cos))
    return {key: distribution(value) for key, value in values.items()}


def run_pbmc(gene_map, cells, donors, types, groups, audit, stnet_common, symbols):
    ensembl = np.array([g[0] for g in gene_map])
    require(len(set(ensembl)) == len(ensembl), "PBMC Ensembl IDs not unique")
    val_genes = [symbols[s] for s in IFN + PBMC_CONTROLS]
    idx = {g: i for i, g in enumerate(ensembl)}
    validation = [idx[g] for g in val_genes]
    common = sorted(set(ensembl) & stnet_common)
    eligible = sorted(set(common) - set(val_genes))
    cidx = np.array([idx[g] for g in eligible])
    raw_pb = pool(cells, [g for donor in groups for g in donor]).toarray()
    raw_pb = raw_pb.reshape(len(donors), len(types), 2, -1)
    ref_val = unit_rows(raw_pb[:, types.index(TARGET), :, :][:, :, validation])[..., :len(IFN)]
    folds = {key: [] for key in ("full_common", "top250_mean")}
    stability = {key: [] for key in folds}
    target = types.index(TARGET)
    n_regions, n_replicates = 32, 8
    for hold, donor in enumerate(donors):
        train = np.arange(len(donors)) != hold
        means = raw_pb[train].sum(axis=(0, 1, 2))
        top = cidx[np.lexsort((ensembl[cidx], -means[cidx]))[:250]]
        z = np.random.default_rng(SEED + hold)
        blocks = [z.choice(group, size=16 if group_i // 2 == target else 4,
                           replace=True)
                  for _ in range(n_regions * n_replicates)
                  for group_i, group in enumerate(groups[hold])]
        sampled = pool(cells, blocks)
        native, native_shape = native_pbmc_pools(cells, groups[hold], target, n_regions,
                                               n_replicates, SEED + hold)
        scenario = (z.uniform(.08, .18, n_regions), z.uniform(.55, .80, n_regions),
                    z.dirichlet(np.full(len(types) - 1, .7), (n_regions, n_replicates)),
                    z.uniform(.05, .95, (n_regions, n_replicates, len(types) - 1)))
        for label, design in (("full_common", cidx), ("top250_mean", top)):
            gene_ids = ensembl[design].tolist()
            disjoint(gene_ids, val_genes)
            pseudobulk = unit_rows(raw_pb[..., design])
            ctrl = pseudobulk[train, :, 0].mean(axis=0).T
            shifts = (pseudobulk[train, :, 1] - pseudobulk[train, :, 0]).mean(axis=0).T
            var = pseudobulk[train].var(axis=0, ddof=1).mean(axis=(0, 1))
            var += pseudobulk[train].mean(axis=(0, 1, 2)) / 2500 + 1e-12
            b = shifts[:, target]
            u = np.delete(shifts, target, axis=1)
            contrast = solve_contrasts(ctrl, u, b, var, target)
            held_ctrl = pseudobulk[hold, :, 0].T
            held_shifts = (pseudobulk[hold, :, 1] - pseudobulk[hold, :, 0]).T
            constrained = np.column_stack((contrast.c, contrast.d))
            nuisance = np.delete(held_shifts, target, axis=1)
            observed_moment = np.column_stack((held_ctrl, nuisance, held_shifts[:, target])).T @ constrained
            rhs = np.zeros_like(observed_moment)
            rhs[-1, 0], rhs[target, 1] = 1, 1
            coefs, offset, hits = pbmc_controls(ctrl, shifts, var, b, target, SEED + hold)
            coefficients = np.column_stack((constrained, coefs))
            mixture = pbmc_mixtures(sampled, design, validation, len(IFN),
                                    coefficients, offset, target, scenario)
            ref_validation = ref_val[train].mean(axis=0)
            scored = score_pbmc_fold(*mixture, ref_validation, IFN)
            integer = score_native_pbmc(native, native_shape, design, validation, coefficients, offset,
                                        ref_validation)
            results = dict(held_donor=donor, train_donors=[d for d in donors if d != donor],
                           contrast=contrast.diagnostics, validation_gene_overlap=0,
                           design_genes=len(design), top250_ids=gene_ids if label == "top250_mean" else None,
                           naive_ids=ensembl[design[hits]].tolist(),
                           held_ctrl_loadings={t: row.tolist() for t, row in zip(types, observed_moment)},
                           held_other_state_loadings={
                               t: row.tolist() for t, row in zip((t for t in types if t != TARGET),
                                                               observed_moment[len(types):-1])},
                           held_state_loading=observed_moment[-1].tolist(),
                           held_max_constraint_drift=float(np.abs(observed_moment - rhs).max()),
                           native_integer_spots=integer,
                           **scored)
            folds[label].append(results)
            stability[label].append((gene_ids, contrast))
        progress(f"Part A: completed held donor {donor} on both panels")
    return dict(audit=audit, stnet_common_genes=len(stnet_common), strict_ensembl_intersection=len(common),
                excluded_validation_from_intersection=len(set(common) & set(val_genes)),
                full_design_ids=eligible, validation_ids=val_genes, validation_symbols=IFN + PBMC_CONTROLS,
                target=TARGET, regions_per_donor=n_regions * 4, molecular_spots_per_region=n_replicates,
                panels={name: dict(folds=rows, stability=coefficient_stability(stability[name]),
                                   native_macro={head: macro([r["native_integer_spots"]["metrics"][head]
                                                             for r in rows])
                                                 for head in rows[0]["metrics"]},
                                   macro={head: {m: macro([r["metrics"][head][m] for r in rows])
                                                 for m in rows[0]["metrics"][head]}
                                          for head in rows[0]["metrics"]})
                        for name, rows in folds.items()})

@dataclass
class SpatialRNA:
    design: np.ndarray
    markers: np.ndarray
    controls: np.ndarray
    patient: np.ndarray
    slide: np.ndarray

    def panel(self):
        depth = self.design.sum(axis=1) + self.markers.sum(axis=1) + self.controls
        return self.design / np.maximum(depth, 1)[:, None], depth

    def raw_program(self, rows):
        total = self.design[rows].sum(axis=1)
        depth = total + self.markers[rows].sum(axis=1) + self.controls[rows]
        return total / np.maximum(depth, 1), depth


def marker_totals(counts):
    cuts = np.cumsum([len(g) for g in MARKERS])[:-1]
    return np.stack([a.sum(axis=1) for a in np.split(counts, cuts, axis=1)], axis=1)


def marker_proxy(markers, scale):
    scaled = markers[:, :3] / scale
    composition = unit_rows(scaled)
    zero = scaled.sum(axis=1) == 0
    composition[zero] = 1 / 3
    basal, luminal = (markers[:, 3] / len(MARKERS[3]), markers[:, 4] / len(MARKERS[4]))
    subtype = np.divide(basal, basal + luminal, out=np.full(len(basal), .5), where=basal + luminal > 0)
    return composition, subtype, ~zero


def spatial_training_rna(meta, mapping, design):
    marker_names = sum(MARKERS, [])
    data = [[], [], []]
    patient, slide = [], []
    for path, row in meta:
        counts = np.load(path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
        require(counts.shape == tuple(row["shape"]) and counts.dtype == np.uint32,
                f'{row["section"]}: raw RNA receipt')
        columns = {g: i for i, g in enumerate(row["gene_ids"])}
        key = lambda names: [columns[mapping[g]] for g in names]
        data[0].append(counts[:, key(design)].astype(np.float64))
        data[1].append(marker_totals(counts[:, key(marker_names)]))
        data[2].append(counts[:, key(DESIGN_CONTROLS)].sum(axis=1))
        patient.extend([row["patient"]] * len(counts))
        slide.extend([row["section"]] * len(counts))
    return SpatialRNA(*(np.concatenate(x) for x in data), np.array(patient), np.array(slide))


def strata(mask, value, patients, minimum):
    """Bottom and top quartiles within each training patient, with fixed tie order."""
    low, high = [], []
    for patient in np.unique(patients[mask]):
        rows = np.flatnonzero(mask & (patients == patient))
        if len(rows) < minimum:
            continue
        ordered = rows[np.argsort(value[rows], kind="stable")]
        width = (len(ordered) + 3) // 4
        low.extend(ordered[:width])
        high.extend(ordered[-width:])
    return np.asarray(low, dtype=int), np.asarray(high, dtype=int)


@dataclass
class SpatialReference:
    train: np.ndarray
    labels: np.ndarray
    a: np.ndarray
    b: np.ndarray
    marker_scale: np.ndarray
    strata: list
    diagnostics: dict

    def design_state(self, rna, rows):
        composition, _, valid = marker_proxy(rna.markers[rows], self.marker_scale)
        raw, depth = rna.raw_program(rows)
        truth = state_proxy(raw, composition, self.a.sum(axis=0), self.b.sum())
        return truth, (depth > 0) & valid


def state_proxy(raw, composition, baseline, shift):
    return (raw - composition @ baseline) / (np.maximum(composition[:, 0], .10) * shift)


def fit_spatial_reference(rna, x, depth, rows):
    patients = rna.patient
    rates = rna.markers[rows, :3] / np.maximum(depth[rows], 1)[:, None]
    scale = np.stack([np.quantile(rates[patients[rows] == p], .90, axis=0)
                      for p in np.unique(patients[rows])]).mean(axis=0)
    require(np.all(scale > 0), "One training lineage marker panel has no signal")
    composition, subtype, marker_valid = marker_proxy(rna.markers, scale)
    train_mask = np.isin(np.arange(len(x)), rows)
    pure = train_mask & (rna.controls >= 2)
    cycle = np.log1p(rna.design.sum(axis=1) / np.maximum(rna.controls, 1))
    groups = [strata(pure & (composition[:, col] >= .65) & (rna.markers[:, col] >= 5),
                     cycle, patients, 6) for col in range(3)]
    require(all(len(np.unique(patients[lo])) >= 4 for lo, _ in groups),
            "Fewer than four training patients with enough marker-defined pure spots")
    centroid = lambda idx: patient_mean(x[idx], patients[idx])
    a = np.column_stack([centroid(lo) for lo, _ in groups])
    change = np.column_stack([centroid(hi) - a[:, j] for j, (_, hi) in enumerate(groups)])
    subtype_measured = rna.markers[:, 3:].sum(axis=1) > 0
    subtype_groups = strata(np.isin(np.arange(len(x)), groups[0][0]) & subtype_measured,
                            subtype, patients, 4)
    require(len(np.unique(patients[subtype_groups[0]])) >= 4,
            "Insufficient basal/luminal anchor diversity in epithelial-low strata")
    subtype_change = centroid(subtype_groups[1]) - centroid(subtype_groups[0])
    u = np.column_stack((change[:, 1:], subtype_change))
    b = change[:, 0]
    require(b.sum() > 0, "Epithelial training anchors reverse design G2/M direction")
    train = rows[(depth[rows] > 0) & marker_valid[rows]]
    require(set(patients[rows]) == set(patients[train]), "Training support lost a patient")
    noise = x[train] - composition[train] @ a.T
    weight = patient_weights(patients[train])
    noise -= weight @ noise
    cov = noise.T @ (weight[:, None] * noise)
    cov = .8 * cov + .2 * np.diag(cov.diagonal() + 1e-8)
    fit = solve_contrasts(a, u, b, cov, target=0)
    labels = np.column_stack((x[train] @ fit.c, x[train] @ fit.d, x[train].sum(axis=1),
                              composition[train]))
    pi = float(patient_mean(composition[train, 0], patients[train]))
    diagnostics = dict(fit.diagnostics,
                       variance_unit_target_snr={key: pi / np.sqrt(fit.diagnostics["variance"][key])
                                                 for key in ("c", "d")},
                       reference_epithelial_share=pi, design_program_shift=float(b.sum()),
                       training_rows=len(rows), training_bank=len(train),
                       training_denominator=distribution(labels[:, 1]),
                       marker_scale=scale.tolist(),
                       anchor_counts={
                           name: dict(low=len(lo), high=len(hi),
                                      patients=len(np.unique(patients[lo])),
                                      low_proxy_purity=float(patient_mean(composition[lo, j], patients[lo])),
                                      high_proxy_purity=float(patient_mean(composition[hi, j], patients[hi])))
                           for j, (name, (lo, hi)) in enumerate(zip(LINEAGES, groups))},
                       subtype_anchor_counts=dict(low=len(subtype_groups[0]), high=len(subtype_groups[1]),
                                                  patients=len(np.unique(patients[subtype_groups[0]]))))
    return SpatialReference(train, labels, a, b, scale, groups, diagnostics)


def tune_spatial(features, rna, plan):
    candidates, direct, truth, groups, valid = [], [], [], [], []
    for test, reference in plan:
        y, v = reference.design_state(rna, test)
        p = rna.patient[reference.train]
        bank, query = features[reference.train], features[test]
        candidates.append(kernel_predict(bank, query, reference.labels, p, BANDWIDTHS))
        direct.append(ridge_path(bank, query, reference.labels[:, 2], p, RIDGE))
        truth.append(y)
        groups.append(rna.patient[test])
        valid.append(v)
    truth, group, valid = map(np.concatenate, (truth, groups, valid))
    summaries = []
    for bandwidth in BANDWIDTHS:
        joined = np.concatenate([item[bandwidth] for item in candidates])
        support_floor = float(np.quantile(joined[:, 0], .05))
        for floor in PI_FLOORS:
            prediction, covered = ratio(joined[:, 1], joined[:, 2], floor, joined[:, 0] > support_floor)
            both = valid & covered
            coverage = float(patient_mean(covered.astype(float), group))
            unique = np.unique(group)
            scores = [metric(prediction[both & (group == p)], truth[both & (group == p)]) for p in unique]
            rmse = macro(scores).get("rmse")
            summaries.append(dict(bandwidth=bandwidth, pi_floor=floor, mass_floor=support_floor,
                                  coverage=coverage, design_proxy_rmse=rmse,
                                  scored_patients=sum(s["n"] > 0 for s in scores)))
    eligible = [c for c in summaries if c["design_proxy_rmse"] is not None]
    require(bool(eligible), "No inner-fold kernel candidate with ratio support")
    chosen = min(eligible, key=lambda c: (c["coverage"] < .80,
                 -c["coverage"] if c["coverage"] < .80 else 0, c["design_proxy_rmse"]))
    direct_scores = {}
    for alpha in RIDGE:
        scores = []
        for (rows, ref), prediction in zip(plan, direct):
            y = ref.labels[:, 2]
            error = prediction[alpha] - rna.raw_program(rows)[0]
            # Compare the same raw readout without abundance residualization.
            for patient in np.unique(rna.patient[rows]):
                sub = (rna.patient[rows] == patient) & (rna.controls[rows] > 0)
                if sub.any():
                    scores.append(np.sqrt(np.mean(error[sub] ** 2)) / max(y.mean(), 1e-12))
        direct_scores[alpha] = float(np.mean(scores))
    return chosen, min(direct_scores, key=direct_scores.get), summaries, direct_scores


def spatial_predict(bank, query, patient, reference, selected, ridge):
    h = selected["bandwidth"]
    kernel = kernel_predict(bank, query, reference.labels, patient, (h,))[h]
    r, covered = ratio(kernel[:, 1], kernel[:, 2], selected["pi_floor"],
                       kernel[:, 0] > selected["mass_floor"])
    raw_direct = ridge_path(bank, query, reference.labels[:, 2], patient, (ridge,))[ridge]
    baseline, shift = reference.a[:, 0].sum(), reference.b.sum()
    # Raw program heads use the same fixed affine conversion as each other.
    heads = {COMPOSITION: np.zeros(len(r)), DIRECT: (raw_direct - baseline) / shift,
             MATCHED: (kernel[:, 3] - baseline) / shift, P3: r}
    return dict(heads=heads, covered=covered, mass=kernel[:, 0], denominator=kernel[:, 2],
                predicted_composition=kernel[:, 4:])


def summarize_prediction(prediction):
    import hashlib

    rows = np.column_stack((prediction["covered"], prediction["mass"], prediction["denominator"],
                            prediction["predicted_composition"], *prediction["heads"].values()))
    return dict(sha256_float64_ordered_rows=hashlib.sha256(rows.astype("<f8").tobytes()).hexdigest(),
                spots=len(rows), covered=int(prediction["covered"].sum()),
                observed_support_mass=distribution(prediction["mass"]),
                estimated_denominator=distribution(prediction["denominator"]))


def slide_gene_counts(slides, symbols, mapping, external=False):
    result = []
    for slide in slides:
        lookup = {g: j for j, g in enumerate(slide.genes)}
        indices = [lookup[g if external else mapping[g]] for g in symbols]
        result.append(slide.counts[:, indices])
    return np.concatenate(result)


def validation_reference(validation, measured, patient, fit):
    groups = [(lo[measured[lo]], hi[measured[hi]]) for lo, hi in fit.strata]
    require(all(len(lo) > 0 and len(hi) > 0 for lo, hi in groups),
            "Validation anchor support vanished in a training lineage")
    base = np.stack([patient_mean(validation[lo], patient[lo]) for lo, _ in groups])
    epi_high = groups[0][1]
    shift = patient_mean(validation[epi_high], patient[epi_high]) - base[0]
    return base, shift


def score_spatial_groups(prediction, truth, validation_residual, validation_names,
                         validation_shift, known, composition, subtype, subtype_measured,
                         patient, slide, depth):
    output = {}
    for p in np.unique(patient):
        rows = patient == p
        matched = paired_indices(composition, subtype, slide, rows & known & prediction["covered"] &
                                 subtype_measured)
        keep = rows & known & prediction["covered"]
        any_kept = rows & prediction["covered"]
        heads = {head: dict(all=metric(estimate[keep], truth[keep]),
                            matched=score_pairs(estimate, truth, matched))
                 for head, estimate in prediction["heads"].items()}
        gene_rows = {}
        for i, gene in enumerate(validation_names):
            val = validation_residual[:, i]
            gene_rows[gene] = {}
            for head, estimate in prediction["heads"].items():
                allspots = metric(estimate[keep], val[keep])
                matched_metrics = score_pairs(estimate, val, matched)
                gene_estimate = estimate * validation_shift[i]
                gene_rows[gene][head] = dict(pearson=allspots["pearson"], direction=matched_metrics["direction"],
                                             pair_pearson=matched_metrics["pearson"],
                                             all_rate_rmse=metric(gene_estimate[keep], val[keep])["rmse"],
                                             pair_rate_rmse=score_pairs(gene_estimate, val, matched)["rmse"])
        metrics = dict(spots=int(rows.sum()), deployed=int(any_kept.sum()), evaluated=int(keep.sum()),
                       coverage=float(any_kept.sum() / rows.sum()), validation_pairs=len(matched),
                       library=distribution(depth[rows]), metrics=heads, per_validation_gene=gene_rows)
        if keep.any():
            ids = np.flatnonzero(keep)
            error = np.abs(prediction["heads"][P3][ids] - truth[ids])
            worst = ids[np.argmax(error)]
            metrics["largest_error"] = dict(slide=str(slide[worst]), row=int(worst),
                                             error=float(error.max()), truth=float(truth[worst]),
                                             prediction=float(prediction["heads"][P3][worst]),
                                             library=int(depth[worst]))
            metrics["composition_proxy_mae"] = np.abs(prediction["predicted_composition"][keep] -
                                                       composition[keep]).mean(axis=0).tolist()
        output[str(p)] = metrics
    return output


def spatial_summary(patients):
    rows = list(patients.values())
    return dict(patients=len(rows), spots=sum(r["spots"] for r in rows),
                coverage=sum(r["deployed"] for r in rows) / sum(r["spots"] for r in rows),
                patient_macro_coverage=float(np.mean([r["coverage"] for r in rows])),
                evaluated=sum(r["evaluated"] for r in rows),
                matched_pairs=sum(r["validation_pairs"] for r in rows),
                paired_patients=sum(r["validation_pairs"] > 0 for r in rows),
                patient_median_library=distribution([r["library"]["median"] for r in rows]),
                heads={name: {m: macro([row["metrics"][name][m] for row in rows])
                              for m in ("all", "matched")} for name in rows[0]["metrics"]})


def pair_gains(patients):
    results = {}
    for head in (COMPOSITION, DIRECT, MATCHED):
        rows = np.array([[r["metrics"][key]["matched"]["rmse"] for key in (head, P3)]
                         for r in patients.values() if r["validation_pairs"] > 0])
        if not len(rows) or rows[:, 0].mean() == 0:
            continue
        draws = np.random.default_rng(SEED).integers(len(rows), size=(10_000, len(rows)))
        resampled = rows[draws].mean(axis=1)
        gains = 1 - resampled[:, 1] / np.maximum(resampled[:, 0], 1e-12)
        results[head] = dict(relative_rmse_gain=float(1 - rows[:, 1].mean() / rows[:, 0].mean()),
                             patient_bootstrap_95ci=np.quantile(gains, [.025, .975]).tolist(),
                             patients_improved=int((rows[:, 1] < rows[:, 0]).sum()))
    return results


def prepare_spatial(meta, mapping, design):
    rna = spatial_training_rna(meta, mapping, design)
    x, depth = rna.panel()
    plan = []
    for f, (train, test) in enumerate(grouped_folds(rna.patient, 5, SEED), 1):
        take = lambda group: np.flatnonzero(np.isin(rna.patient, group))
        inner = [(take(b), fit_spatial_reference(rna, x, depth, take(a)))
                 for a, b in grouped_folds(train, 3, SEED + f)]
        reference = fit_spatial_reference(rna, x, depth, take(train))
        progress(f"Part B: molecular certificate fold {f}, rank {reference.diagnostics['rank']}/"
                 f"{reference.diagnostics['constraints']}, c SNR "
                 f"{reference.diagnostics['variance_unit_target_snr']['c']:.4g}; H&E unopened")
        plan.append((f, train, test, take(test), reference, inner))
    return rna, plan


def combine_external(predictions):
    count = np.sum([p["covered"] for p in predictions], axis=0)
    covered = count >= 3
    def avg(values):
        return np.sum([np.where(p["covered"], v, 0) for p, v in zip(predictions, values)], axis=0) / np.maximum(count, 1)
    heads = {h: avg([p["heads"][h] for p in predictions]) for h in predictions[0]["heads"]}
    composition = np.column_stack([avg([p["predicted_composition"][:, k] for p in predictions])
                                   for k in range(3)])
    return dict(heads=heads, covered=covered, predicted_composition=composition,
                mass=avg([p["mass"] for p in predictions]),
                denominator=avg([p["denominator"] for p in predictions]))


def run_spatial(meta, mapping, design, validation):
    from numpy.random import default_rng

    rna, plan = prepare_spatial(meta, mapping, design)
    stnet = load_stnet()
    her_full = load_her2st()
    her = [s for s in her_full if s.name in {"A1", "B1", "C1", "D1"}]
    require([s.name for s in her] == ["A1", "B1", "C1", "D1"]
            and all(not s.audit["stnet_same_donor_images"] and not s.audit["stnet_identical_image"] for s in her)
            and not {s.patient for s in her} & {s.patient.removeprefix("BC") for s in stnet},
            "Frozen HER2ST specimens are not disjoint from STNet")
    encoder, = {s.audit["encoder_weight_sha256"] for s in stnet + her}
    require([(s.name, s.patient, s.spot_ids.tolist()) for s in stnet] ==
            [(r["section"], r["patient"], r["retained_spot_ids"]) for _, r in meta],
            "RNA and vision inventory mismatch")
    projection = default_rng(SEED).standard_normal((768, 64)).astype(np.float32) / 8
    features = np.concatenate([visual_features(s.embeddings, s.xy, projection) for s in stnet])
    ext_features = np.concatenate([s.paired_rows(visual_features(s.embeddings, s.xy, projection)) for s in her])
    frozen = []
    for f, train, test, rows, ref, inner in plan:
        selected, ridge, trace, ridge_trace = tune_spatial(features, rna, inner)
        bank = features[ref.train]
        patients = rna.patient[ref.train]
        test_pred = spatial_predict(bank, features[rows], patients, ref, selected, ridge)
        her_pred = spatial_predict(bank, ext_features, patients, ref, selected, ridge)
        audit = dict(fold=f, train_patients=list(train), test_patients=list(test),
                     pre_H_and_E_molecular=ref.diagnostics, selected_kernel=selected,
                     ridge_penalty=ridge, nested_candidate_scores=trace, ridge_tuning=ridge_trace,
                     nested_patient_folds=[
                         dict(train_patients=np.unique(rna.patient[r.train]).tolist(),
                              validation_patients=np.unique(rna.patient[v]).tolist(),
                              training_molecular=r.diagnostics)
                         for v, r in inner],
                     sealed_test=summarize_prediction(test_pred),
                     sealed_HER2ST=summarize_prediction(her_pred))
        frozen.append((rows, ref, test_pred, her_pred, audit))
        progress(f"Part B: froze predictions for fold {f}; {audit['sealed_test']['covered']}/{len(rows)} gated in")
    her_pred = combine_external([p for _, _, _, p, _ in frozen])
    her_seal = summarize_prediction(her_pred)
    progress("Part B: all STNet and HER2ST predictions sealed; reading independent validation columns")

    val_names = validation + VALID_CONTROLS
    st_val_raw = slide_gene_counts(stnet, val_names, mapping)
    st_valid = st_val_raw.sum(axis=1) > 0
    st_value = unit_rows(st_val_raw)[:, :len(validation)]
    st_library = np.concatenate([s.library for s in stnet])
    her_val_raw = slide_gene_counts(her, val_names, mapping, external=True)
    her_valid = her_val_raw.sum(axis=1) > 0
    her_value = unit_rows(her_val_raw)[:, :len(validation)]
    her_markers = marker_totals(slide_gene_counts(her, sum(MARKERS, []), mapping, external=True))
    her_patient = np.concatenate([np.repeat(s.patient, len(s.library)) for s in her])
    her_section = np.concatenate([np.repeat(s.name, len(s.library)) for s in her])
    her_library = np.concatenate([s.library for s in her])
    measured, external_ref, external_shifts, fold_records = {}, [], [], []
    for rows, ref, pred, _, audit in frozen:
        base, shift = validation_reference(st_value, st_valid, rna.patient, ref)
        comp, subtype, known = marker_proxy(rna.markers[rows], ref.marker_scale)
        residual = (st_value[rows] - comp @ base) / np.maximum(comp[:, [0]], .10)
        signed_shift = float(shift.sum())
        audit["validation_calibration"] = dict(positive_shift=signed_shift > 0,
                                                epithelial_program_shift=signed_shift,
                                                per_gene_shift=dict(zip(validation, shift.tolist())))
        if signed_shift <= 0:
            known[:] = False
        truth = residual.sum(axis=1) / signed_shift if signed_shift > 0 else np.zeros(len(rows))
        measured.update(score_spatial_groups(pred, truth, residual, validation, shift,
                                             known & st_valid[rows], comp, subtype,
                                             rna.markers[rows, 3:].sum(axis=1) > 0, rna.patient[rows],
                                             rna.slide[rows], st_library[rows]))
        fold_records.append(audit)
        hcomp, hsub, hknown = marker_proxy(her_markers, ref.marker_scale)
        hdelta = (her_value - hcomp @ base) / np.maximum(hcomp[:, [0]], .10)
        if signed_shift > 0:
            external_ref.append((hcomp, hsub, hknown, hdelta, hdelta.sum(axis=1) / signed_shift))
            external_shifts.append(shift)
    require(len(measured) == 23, "STNet patient score inventory")
    require(bool(external_ref), "No positively oriented external validation calibration")
    comp, subtype, known, residual, truth = [np.mean(x, axis=0) for x in zip(*external_ref)]
    external = score_spatial_groups(her_pred, truth, residual, validation,
                                    np.mean(external_shifts, axis=0), (known == 1) & her_valid,
                                    comp, subtype, her_markers[:, 3:].sum(axis=1) > 0,
                                    her_patient, her_section, her_library)
    raw_zero = sum(s.counts.size - np.count_nonzero(s.counts) for s in stnet)
    library_digest = dict(native_zero_fraction=raw_zero / sum(s.counts.size for s in stnet),
                          library=distribution(st_library), slides=len(stnet),
                          zero_native_libraries=int((st_library == 0).sum()),
                          validation_zero_total=int((~st_valid).sum()),
                          design_zero_total=int((rna.panel()[1] == 0).sum()))
    return dict(design_genes=design, validation_genes=validation, zero_overlap=True,
                markers=dict(zip((*LINEAGES, "basal_proxy", "luminal_proxy"), MARKERS)),
                design_controls=DESIGN_CONTROLS, validation_controls=VALID_CONTROLS,
                manifest_native_common_genes=len(set.intersection(*(set(s.genes) for s in stnet))),
                unobserved_or_unmapped_hallmark_symbols=sorted(set(G2M) - set(design) - set(validation)),
                encoder_weight_sha256=encoder, audit=library_digest, folds=fold_records,
                stnet=dict(summary=spatial_summary(measured), patients=measured,
                           pair_gains=pair_gains(measured)),
                her2st=dict(summary=spatial_summary(external), patients=external,
                           pair_gains=pair_gains(external), sealed_ensemble=her_seal,
                           section_donor_crosswalk=[
                               {k: s.audit[k] for k in ("local_donor_code", "source_image", "image_sha256",
                                                       "stnet_same_donor_images", "stnet_identical_image")}
                               | dict(section=s.name, paired_spots=len(s.counts)) for s in her],
                           disallowed_overlaps=[s.name for s in her_full if s.audit["stnet_same_donor_images"]],
                           positive_orientation_training_folds=len(external_ref)))

ASSUMPTIONS = [
    ("Execution", "NumPy/SciPy on CPU with 32 configured threads, fixed seed 42, frozen local Kaiko and native count caches. No downloads or intermediate files."),
    ("Exact solver", "Whiten with the chosen covariance and solve the equality constraints by SVD at relative rank tolerance 1e-11. No penalty or slack relaxes either constraint system."),
    ("GSE96583 units", "Batch 2 Cell Ranger UMI counts, declared barcode crosswalk, eight donors, eight annotated singlet lineages and both conditions. CD14+ monocytes are the target; remove doublets, ambiguous assignments and unlabelled singlets."),
    ("GSE96583 panels", "Intersect native Ensembl IDs with the STNet all-section intersection, subtract the fixed validation genes and controls, and use all remaining genes or the top 250 by mean raw UMI across cells of the seven training donors. Use each panel's library to express RNA shares. Equal-donor ctrl profiles form A and the paired shifts of the seven other lineages form U."),
    ("GSE96583 covariance", "Diagonal donor-by-lineage/condition proportion variance, averaged across strata, plus mean count-shot variance at 2,500 panel molecules and a fixed 1e-12 floor. Report exact minimum variance for this covariance."),
    ("GSE96583 mixture", "Within each held donor, 32 factorial blocks with four conditions and eight equal-weight spots per region. Each spot bootstraps 16 cells per target condition and four per other lineage-condition, then pools their real counts into profiles. Target design-panel share is uniform in 0.08–0.18 or 0.55–0.80, crossed with target stim share 0.15 or 0.85. Background shares are Dirichlet(0.7) with independently varied stimulation (0.05–0.95). Multipliers yield weighted pseudobulk UMI profiles. Regional ratio uses the sums of the two contrasts and gates d at 0.025 after averaging. Both controls are affine-calibrated on condition fractions from training-donor reference mixtures."),
    ("GSE96583 native integer check", "In a second held-donor benchmark, sum native counts of exactly 64 sampled cells per spot. Choose six or 40 target cells, with 15% or 85% stimulated after integer rounding. Draw remaining lineage-condition shares from Dirichlet(0.7). Use the same eight-spot aggregation and record the resulting RNA shares and UMI depths. The exact matched-pair claims apply to the weighted factorial only."),
    ("GSE96583 independent state", "Target-only IFN sentinels divided by the sum of sentinel and independent constitutive control counts and calibrated with the seven training donors' target ctrl/stim endpoints. No clipping. Assigned stim share is a secondary reference. Contrasts and control fits exclude every validation gene. Coefficient cosine uses the union coordinate space and zero for unselected genes."),
    ("STNet split and G2/M", "Five outer patient folds, three inner patient folds, seed 42 and inner seed 42 + outer fold. Use human MSigDB M5901, exact unique local Ensembl–symbol mapping, and alternating SHA-256 order for the disjoint G2/M split, with RPA2/RPS6KA5 reserved to design because they are absent from at least one external section. Marker and technical control panels are prespecified and disjoint from validation."),
    ("STNet molecular reference", "Within training patients, marker rate scales are the mean of patient 90th percentiles. A uses low-cycle archetypes from each lineage proxy ≥0.65 with ≥5 lineage-marker and ≥2 design-control UMIs, using patients with ≥6 such spots. The initial 4-control-UMI and 8-spot rule supported as few as three stromal and two immune patients in a training partition. The change retained the purity cutoff and was based on training anchor availability before opening H&E or validation outcomes. Per-patient bottom/top quartiles of log1p(design G2/M / design controls), rounded up, define low/high anchors. U contains stromal and immune high-low directions and a basal-versus-luminal proxy difference in low-cycle epithelial spots with measured subtype markers. A, b and U comprise design G2/M counts divided by total G2/M design, marker and design-control UMI counts. Covariance is the patient-balanced composition residual covariance with 20% diagonal shrinkage and 2e-9 final diagonal floor. Reference SNR is mean epithelial proxy share divided by contrast SD for a unit state shift or for its abundance readout."),
    ("STNet H&E", "The frozen 768-dimensional Kaiko vectors are projected to 64 dimensions with a fixed seed-42 Gaussian projection, separately unit-normalized for center and mean of six same-slide neighbors, and combined with equal squared-distance weight. Exact RBF sums use equal total prior mass per reference patient. Inner tuning uses four bandwidths and three denominator floors on independent patients and design-side targets. For each bandwidth, the inner OOF fifth percentile of kernel mass is the support cutoff. Prefer ≥80% inner patient-macro coverage, then least design-proxy RMSE. Below 80%, maximize observed coverage before minimizing RMSE."),
    ("STNet heads", "Composition only predicts three marker-based fractions with the same kernel and outputs state zero. Direct fits a patient-balanced Ridge head on raw design G2/M and tunes its penalty by raw-program RMSE. Matched uses the identical RBF weights on the same raw program. Both raw heads use the same fixed affine conversion from the training epithelial endpoints. The ratio head aggregates c and d before dividing. Coverage and scoring masks are shared."),
    ("STNet/HER2ST scoring", "After predictions were sealed, a separate validation-only normalizer and the STNet training-side anchor strata define held-out G2/M proxy units. Use held-out G2/M proportion minus the marker-composition-weighted validation archetype baseline, divided by the epithelial proxy (floor 0.10) and the independent training epithelial high-low shift. The outcome is unavailable for zero validation-library or marker-empty regions. Same-slide disjoint pairs require epithelial proxy ≥0.20, total lineage L1 gap ≤0.12, epithelial gap ≤0.05 and measured basal/luminal proxy gap ≤0.20. Direction gives half credit for tied predictions and excludes tied truth. Average metrics over patients; paired intervals bootstrap patients (10,000 seed-42 draws)."),
    ("HER2ST transfer", "Apply the five frozen outer STNet models to A1–D1. Average supporting folds, requiring at least three. Use STNet validation calibrations and no external refit. Confirm specimen codes and native H&E identities against STNet."),
    ("Decision gates", "For PBMC molecular feasibility, require coverage ≥80%, ≥10% lower matched-abundance macro RMSE than the best unorthogonalized control, and matched-state RMSE no worse than the best control. The STNet screening gate requires ≥10% lower patient-macro matched-pair RMSE and improved direction over the strongest matched control on common coverage. Paired cell-level biological validation is a separate requirement."),
]


def render_report(result):
    a, b = result["GSE96583"], result["spatial"]
    s, h = b["stnet"], b["her2st"]
    lines = ["# Paradigm III minimal discriminative pilot", "",
             f'**{result["verdict"]["overall"]}**', "",
             "The pilot asks whether an exact abundance-orthogonal contrast can recover within-lineage state "
             "from held-donor PBMC mixtures, and whether that contrast improves a held-patient spatial G2/M proxy.", "",
             "Both objectives minimize `vᵀΣv`. For `M = [A, U, b]` and `Σ = LLᵀ`, the solver obtains the "
             "minimum-norm `z` satisfying `(L⁻¹M)ᵀz = r` and takes `v = L⁻ᵀz`. The right-hand sides are "
             "`[0, 0, 1]` for c and `[eₜ, 0, 0]` for d. The deployed ratio divides "
             "`Σᵢ wᵢ(cᵀxᵢ)` by `Σᵢ wᵢ(dᵀxᵢ)` after both sums.", "",
             "## Assumptions & Choices", "", "| Choice | Protocol |", "|---|---|"]
    lines.extend(f"| {label} | {value} |" for label, value in ASSUMPTIONS)
    lines += ["", "## A. GSE96583 held-donor molecular benchmark", "",
              f'Batch 2 contains {a["audit"]["native_shape"][0]:,} native cells × {a["audit"]["native_shape"][1]:,} genes. '
              f'{a["audit"]["filtered_shape"][0]:,} annotated singlets remain, with '
              f'{100*a["audit"]["zero_fraction"]:.3f}% matrix zeros and median library '
              f'{a["audit"]["library"]["median"]:.0f} UMI. The {a["stnet_common_genes"]:,}-gene STNet common panel '
              f'intersects GSE96583 at {a["strict_ensembl_intersection"]:,} exact Ensembl IDs. '
              f'Withholding {a["excluded_validation_from_intersection"]} intersecting validation genes leaves '
              f'{len(a["full_design_ids"]):,} full-panel design genes. The complete independent panel includes '
              f'{len(a["validation_symbols"])} genes. All eight donors supplied both conditions and all eight lineages. '
              f'[GEO {a["target"]} source]({GEO}).', "",
              "| Panel | Feasible folds | Max residual | Condition range | c VIF range | d VIF range | c cosine median | d cosine median | Covered regions |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, panel in a["panels"].items():
        folds = panel["folds"]
        diag = [r["contrast"] for r in folds]
        residual = max(v for d in diag for group in d["feasibility_residual"].values() for v in group.values())
        spread = lambda x: f"{min(x):.4f}–{max(x):.4f}"
        condition = spread([d["condition_number"] for d in diag])
        cv, dv = (spread([d["variance_inflation"][key] for d in diag]) for key in ("c", "d"))
        c, d = (panel["stability"][key]["median"] for key in ("c", "d"))
        n, total = sum(r["covered"] for r in folds), sum(r["regions"] for r in folds)
        lines.append(f"| {name} | {sum(x['feasible'] for x in diag)}/{len(diag)} | {residual:.3e} | "
                     f"{condition} | {cv} | {dv} | {c:.6f} | {d:.6f} | {n}/{total} ({100*n/total:.2f}%) |")
    lines += ["", "Feasibility is the largest absolute constraint residual. Condition numbers are for the "
              "column-standardized, covariance-whitened constraint matrix. VIF compares each objective variance "
              "with its own one-constraint solution. Cosine stability uses all 28 held-donor-fit pairs.", "",
              "| Panel | Head | All RMSE | All Pearson r | Same abundance Δ RMSE | Direction | Same state Δ RMSE |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, panel in a["panels"].items():
        for head, score in panel["macro"].items():
            lines.append(f"| {name} | {head} | {score['all']['rmse']:.6f} | {score['all']['pearson']:.6f} | "
                         f"{score['matched_abundance']['rmse']:.6f} | {score['matched_abundance']['direction']:.4f} | "
                         f"{score['matched_state']['rmse']:.6f} |")
    lines += ["", "Regions are recombined from held-donor single cells with observed counts. The two perturbation "
              "conditions are biologically observed, and the abundance contrast is imposed by weighting. "
              "Matched-state comparisons measure unwanted sensitivity to changing RNA share. "
              "The full JSON records every donor, validation-gene error, strongly confounded diagonals, target-share "
              "error and residual constraint drift on held-donor reference profiles.", "",
              "| 64-cell native integer mixtures | Covered regions | Ratio RMSE | Naive RMSE | Unorthogonalized RMSE |",
              "|---|---:|---:|---:|---:|"]
    for name, panel in a["panels"].items():
        n = sum(row["native_integer_spots"]["covered"] for row in panel["folds"])
        total = sum(row["native_integer_spots"]["regions"] for row in panel["folds"])
        scores = panel["native_macro"]
        lines.append(f"| {name} | {n}/{total} ({n/total:.2%}) | {scores[P3]['rmse']:.6f} | "
                     f"{scores[NAIVE]['rmse']:.6f} | {scores[UNORTH]['rmse']:.6f} |")
    lines += ["",
              "## B. STNet held-patient spatial proxy and frozen HER2ST direction", "",
              f'STNet contains {s["summary"]["patients"]} patients, {b["audit"]["slides"]} slides and '
              f'{s["summary"]["spots"]:,} spots. Native zeros are {100*b["audit"]["native_zero_fraction"]:.3f}% '
              f'and the median native library is {b["audit"]["library"]["median"]:.0f} UMI. '
              f'{len(b["design_genes"])} design and {len(b["validation_genes"])} independent validation genes '
              f'are present under the fixed crosswalk, with zero overlap. '
              f'Of the 200 canonical members, {len(b["unobserved_or_unmapped_hallmark_symbols"])} were absent '
              f'from the STNet common panel or unresolved by the exact local symbol crosswalk. [MSigDB M5901]({MSIGDB}).', "",
              "| Outer fold | Train/Test patients | Exact rank | Max residual | Condition | c/d VIF | c/d SNR | h | d floor | Deployed |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in b["folds"]:
        d, k, seal = f["pre_H_and_E_molecular"], f["selected_kernel"], f["sealed_test"]
        residual = max(v for mx in d["feasibility_residual"].values() for v in mx.values())
        c, e = (d["variance_inflation"][key] for key in ("c", "d"))
        cs, ds = (d["variance_unit_target_snr"][key] for key in ("c", "d"))
        lines.append(f"| {f['fold']} | {len(f['train_patients'])}/{len(f['test_patients'])} | "
                     f"{d['rank']}/{d['constraints']} | {residual:.3e} | {d['condition_number']:.4f} | "
                     f"{c:.4f}/{e:.4f} | {cs:.4f}/{ds:.4f} | {k['bandwidth']:.2f} | {k['pi_floor']:.2f} | "
                     f"{seal['covered']:,}/{seal['spots']:,} |")
    shift = [f["validation_calibration"]["epithelial_program_shift"] for f in b["folds"]]
    library = s["summary"]["patient_median_library"]
    lines += ["", f'Patient median libraries ranged from {library["min"]:,.0f} to {library["max"]:,.0f} UMI '
              f'({library["fold_range"]:.2f}-fold). The separate training-side validation epithelial '
              f'high–low shifts ranged from {min(shift):.6f} to {max(shift):.6f} in held-gene panel fractions. '
              "These shifts set the unit of the reported coarse RMSE. Dividing spot-level residuals by the "
              "validation shift and an epithelial share can amplify sampling and composition errors."]
    lines += ["", "| Cohort | Head | Covered-spot RMSE | Covered-spot Pearson r | Matched-pair Δ RMSE | Matched direction |",
              "|---|---|---:|---:|---:|---:|"]
    fmt = lambda v: f"{v:.6f}" if v is not None else "—"
    for label, cohort in (("STNet", s), ("HER2ST A1–D1", h)):
        summary = cohort["summary"]
        for name, score in summary["heads"].items():
            spot, pair = score["all"], score["matched"]
            lines.append(f"| {label} | {name} | {fmt(spot.get('rmse'))} | {fmt(spot.get('pearson'))} | "
                         f"{fmt(pair.get('rmse'))} | {fmt(pair.get('direction'))} |")
    for label, cohort in (("STNet", s), ("HER2ST A1–D1", h)):
        k = cohort["summary"]
        lines += ["", f'{label} deployed on {k["coverage"]:.2%} of {k["spots"]:,} spots '
                  f'({k["patient_macro_coverage"]:.2%} patient macro). '
                  f'{k["evaluated"]:,} covered spots had a scorable proxy. The matched analysis includes '
                  f'{k["matched_pairs"]:,} pairs in {k["paired_patients"]}/{k["patients"]} patients.']
    gate = result["verdict"]["spatial"]
    if gate["best_control"] is not None:
        gain = s["pair_gains"][gate["best_control"]]
        lo, hi = gain["patient_bootstrap_95ci"]
        lines += ["", f'The STNet relative pair-RMSE gain versus {gate["best_control"]} is '
                  f'{gain["relative_rmse_gain"]:+.4%} (95% patient bootstrap interval {lo:+.4%} to {hi:+.4%}). '
                  f'The ratio improves pair RMSE in {gain["patients_improved"]}/{s["summary"]["paired_patients"]} matched patients.']
    lines += ["", "## Interpretation and go/no-go", ""]
    for name, decision in result["verdict"]["GSE96583"].items():
        stability = "met" if decision["matched_state_no_worse"] else "missed"
        lines.append(f'- PBMC `{name}` scored **{decision["decision"]}**, with '
                     f'{decision["pair_rmse_gain"]:+.2%} relative matched-abundance RMSE gain. '
                     f'It {stability} the matched-state abundance-sensitivity criterion.')
    lines += [f'- STNet coarse screening scored **{gate["decision"]}**.', "",
              "STNet tests whether frozen H&E predicts a held-gene coarse G2/M signal beyond marker-derived "
              "composition and the matched direct heads. Marker-enriched spots still contain mixed lineages. "
              "Stromal and immune proliferation, residual epithelial subtype mixture, coarse capture and count "
              "noise can change the validation signal. The paired endpoint controls the measured proxy only.", "",
              "A paired multi-patient H&E–Xenium study can measure lineage and subtype counts and G2/M transcripts "
              "within epithelial cells. It would enable blinded within-type pseudobulk truth, same-composition "
              "pairing from measured cells, and the prespecified ≥10% held-patient RMSE improvement with improved "
              "direction at matched coverage. HER2ST provides an independent coarse directional check only.", "",
              "The JSON contains the exact fold certificates, input identities, held-donor and held-patient "
              "errors, per-validation-gene diagnostics, tuning traces, coverage and hashes of frozen predictions."]
    blas_threads = sorted({p["num_threads"] for p in result["cpu"]["thread_pools"] if p["user_api"] == "blas"})
    blas_display = ", ".join(map(str, blas_threads))
    mmio_threads = next(p["num_threads"] for p in result["cpu"]["thread_pools"]
                        if p["internal_api"] == "scipy_mmio")
    mmio_display = f"{mmio_threads} threads" if mmio_threads else "its automatic CPU-count setting"
    lines += ["", f'The end-to-end run took {result["runtime_seconds"]:.1f} seconds on CPU. The program requested '
              f'{result["cpu"]["requested_threads"]} threads. The observed OpenBLAS pools reported '
              f'{blas_display} threads. SciPy Matrix Market used {mmio_display}.']
    return "\n".join(lines) + "\n"


def verdict(a, b):
    molecular = {}
    for name, panel in a["panels"].items():
        score = panel["macro"]
        covered = sum(f["covered"] for f in panel["folds"]) / sum(f["regions"] for f in panel["folds"])
        controls = (NAIVE, UNORTH)
        improvement = 1 - score[P3]["matched_abundance"]["rmse"] / min(
            score[x]["matched_abundance"]["rmse"] for x in controls)
        same_state = score[P3]["matched_state"]["rmse"] <= min(
            score[x]["matched_state"]["rmse"] for x in controls)
        passed = covered >= .80 and improvement >= .10 and same_state
        molecular[name] = dict(decision="Go" if passed else "No-Go", coverage=covered,
                              pair_rmse_gain=improvement, matched_state_no_worse=same_state)
    spatial = b["stnet"]["summary"]["heads"]
    comparators = [key for key in (COMPOSITION, DIRECT, MATCHED) if spatial[key]["matched"].get("rmse") is not None]
    control = min(comparators, key=lambda k: spatial[k]["matched"]["rmse"]) if comparators else None
    pair = spatial[P3]["matched"]
    gain = b["stnet"]["pair_gains"].get(control, {}).get("relative_rmse_gain")
    direction = pair.get("direction")
    other = spatial[control]["matched"].get("direction") if control else None
    passed = gain is not None and gain >= .10 and direction is not None and other is not None and direction > other
    return dict(overall="Go for cell-resolved confirmation" if passed else "No-Go on the local spatial screening gate",
                GSE96583=molecular, spatial=dict(decision="Go" if passed else "No-Go", best_control=control,
                                                rmse_gain=gain,
                                                direction_gain=direction - other if direction is not None and other is not None else None))


def main():
    start = perf_counter()
    datasets = read_json(ROOT / "DATA_MANIFEST.json")["datasets"]
    source = ROOT / datasets["STNet"]["counts_dir"]
    meta = [(p, read_json(p)) for p in sorted(source.glob("*/counts.json"))]
    common = set.intersection(*(set(r["gene_ids"]) for _, r in meta))
    require(len(meta) == datasets["STNet"]["slides_expected"] and len(common) == 11790,
            "STNet common-panel or section inventory drift")
    pbmc = ROOT / datasets["molecular_reference"]["geo_gse96583_batch2"]
    gene_map, cells, donors, types, groups, audit = load_pbmc(pbmc)
    count = Counter(s for g, s in gene_map)
    mapping = {s: g for g, s in gene_map if count[s] == 1}
    a = run_pbmc(gene_map, cells, donors, types, groups, audit, common, mapping)
    del cells
    available = [s for s in G2M if mapping.get(s) in common]
    design, validation = split_program(available, ST_ONLY_G2M)
    disjoint(design + sum(MARKERS, []) + DESIGN_CONTROLS, validation + VALID_CONTROLS)
    result = dict(GSE96583=a, spatial=run_spatial(meta, mapping, design, validation),
                  assumptions_and_choices=dict(ASSUMPTIONS), seed=SEED,
                  sources=dict(manifest="DATA_MANIFEST.json", geo=GEO, hallmark=MSIGDB),
                  cpu=cpu_receipt())
    result["verdict"] = verdict(a, result["spatial"])
    result["runtime_seconds"] = perf_counter() - start
    report = render_report(result)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=json_scalar)
    OUT.with_suffix(".json").write_text(payload + "\n", encoding="utf-8")
    OUT.with_suffix(".md").write_text(report, encoding="utf-8")
    progress(f"Finished in {result['runtime_seconds']:.1f} seconds. {result['verdict']['overall']}")


def cpu_receipt():
    pools = [{key: row[key] for key in ("user_api", "internal_api", "num_threads")}
             for row in threadpool_info()]
    return dict(logical_processors=os.cpu_count(), requested_threads=32, thread_pools=pools,
                cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value type: {type(value)}")


if __name__ == "__main__":
    with threadpool_limits(limits=32):
        main()
