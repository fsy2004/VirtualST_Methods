"""Run the frozen-input Paradigm v2.4 benchmark on AutoDL or a local fixture."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module, metadata as importlib_metadata
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile

# Running the benchmark must not create bytecode beside protected inputs.
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

STAGES = ("spot_pareto", "e3_cross_organ", "highres_p1")
COHORTS = ("STNet", "P08", "HER2ST", "Meylan")
EXTERNAL = {
    "P08": tuple(f"P{i:02d}_Vis" for i in range(1, 9)),
    "HER2ST": ("A1", "B1", "C1", "D1"),
    "Meylan": ("INT1", "INT2", "INT3", "INT20"),
}
HD = ("oliveira_p1", "oliveira_p2", "visium_hd_crc", "visium_hd_11mm_tma")
XENIUM = ("xenium_breast_rep1", "xenium_breast_rep2", "xenium_lung")
ENCODERS = ("midnight", "phikon")
WIDTHS = (1536, 1024)
ATLASES = ("wu2021", "crc", "ccrcc")
REFERENCES = ("S0_SingleFM_Midnight_Ridge", "S1_DualFM_MultiScale_Ridge", "S2_PaperMIST_MSE_PCC",
              "S3_Bilateral_UStat", "S4_TabPFN_InContext_Slope_BoundaryFix", "S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner",
              "TRIPLEX_DualFM", "DeepSpot_DualFM", "PaperMIST_MSE_PCC")
RIDGE_GRID = (1., 10., 100., 1000.)
DUAL_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
SMOKE_DUAL_GRID = (1e-3, 1e-2)
BETA_GRID = ((0., 0.), (.5, 0.), (1., 0.), (.5, .5), (1., .5), (1., 1.), (2., .5))
SMOKE_BETA_GRID = ((0., 0.), (.5, .5))
RETENTIONS = (0., .5, 1.)
FEATURE_CHUNK = 4096
SPOT_FIELD = "Paradigm_v2.4_MultiScaleRKHS"
E3_FIELD = "Paradigm_v2.4_MultiScaleE3"
E3_LINEAR = "LinearRidgeGenePrior"
E3_SHUFFLED = "ShuffledDescriptor_Control"
DESCRIPTOR_RIDGE = 2.
ALLOCATION_FIELD = "Alpha_v2.3_Unified"
TRAIN_RELAXATION = .25
E3_PAIRED_METRICS = ("total_mse", "top250_hvg_pcc", "graph_ssim", "signed_edge_r")
SPOT_PAIRED_METRICS = ("total_mse", "top50_hvg_pcc", "top250_hvg_pcc", "graph_ssim", "signed_edge_r", "ARI", "NMI")
HIGHRES_PAIRED_METRICS = ("Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM")
PARENT_MACRO_SIDE = 4
ASSUMPTIONS = {
    "Spot splits and score scale": "Job 2 seed 42, five patient folds and all-STNet external refit. "
        "Frozen ordered HVG250 and nested HVG50, native log1p(CP10k), score only measured genes "
        "and positive native libraries. Slide then donor macro. MSE and PCC columns follow Job 3A.",
    "Optical inputs": "Concatenate CLS, the mean of 16 spatial tokens and the cached token SD "
        "for every spot view, layer and encoder (46,080 FP16 CPU features). Center within each slide "
        "and scale by source donor-weighted within-slide SD floored at .01. Use centered Midnight terminal "
        "CLS from the smallest FOV for the bilateral graph. The spot MLP and Alpha v1 allocation arms use seeded "
        "source-only randomized PCA up to 512 components with source-weighted component scaling. "
        "HD and Xenium concatenate cached terminal CLS and spatial token means and SDs for both encoders (2,816 features).",
    "Spot fitting": "Patient-equal then section-equal then spot-equal weights sum to one for dual ridge. "
        "Use channel-averaged full-width Gram matrices (FP64 for slide means and FP32 from FP16 spot rows) "
        "and two inner source-donor folds. A shared slide-level "
        "ridge on H&E means uses donor-macro slide-mean MSE for selection. Fit the spot MLP on within-slide "
        "targets and add the shared level estimate. The physical kernel uses sigma 250 µm, radius 450 µm, "
        "max k 18, min k 6 and self weight 1. One ridge solves against the spot Gram plus weighted low and high Grams. "
        f"Beta pairs are {BETA_GRID} (smoke {SMOKE_BETA_GRID}). Alpha is .0001, .001, .01 or .1 (smoke .001 and .01). "
        "Shift retention is 0, .5 or 1. Selection minimizes donor-macro range-scaled MSE plus .25 times "
        "each deficit in PCC, graph SSIM and signed edge r. Eligible settings keep donor-macro MSE within "
        "5% and PCC within .01 of the tuned ridge with full shift retention. Zero betas use the same ridge "
        "prediction at matched alpha and shift retention. Fold Gram work uses CPU when CUDA memory is insufficient.",
    "Spot metrics": "Job 3A 6-NN graph and source quantile range for SSIM and signed edge r. "
        "SVR is the predicted to observed within-section spatial variance ratio, summarized over "
        "variable genes. BGR is the predicted to observed boundary-gradient RMS ratio. "
        "KMeans uses up to four domains on the scored expression matrices, with frozen seed.",
    "E3 exposure": "A 30% seeded mask on the top 250 atlas-variable genes in the "
        "atlas and STNet measurement-ID intersection, "
        "before reading expression for fitting. Source training normalization uses the seen panel "
        "only. Held-slide evaluation also uses the measured seen-panel denominator. Independent "
        "donor-state atlas pseudobulk log1p(CP10k) and shared SVD coordinates. "
        "Meylan is atlas-guided transfer with independent ccRCC profiles. All arms share descriptors.",
    "E3 calibration and shift": "Project within-slide seen-gene targets and the donor-weighted global gene "
        "mean with descriptor ridge 2. Tune the matched full-width ridge and multiscale kernel by seen-gene "
        "donor-macro MSE on the spot alpha and beta grids. Alpha v1 allocation arms retain their PCA ridge 10 "
        "initialization and allocation base. The negative control uses the fitted multiscale model with the "
        "unseen descriptor rows permuted once using the run seed. "
        "Audit informative-table variance at null odds on source H&E-neighbor pairs and test cross-ratios "
        "on the first eight disjoint sibling pairs per query slide. Shift multiplies "
        "gene efficiencies and spot exposures over 20-fold and ten-fold ranges, then removes entries to at least 84% zeros.",
    "High-resolution support": "HD counts use contiguous 4x4 native 16 µm children. Oliveira "
        "16 µm targets sum complete 2x2 native 8 µm bins. Regime A learns allocation from "
        "four-by-four groups of 64 µm pooled children and transfers to 16 µm. Regime B uses "
        "Oliveira P1's native child labels. Entire 256 µm neighborhoods are assigned to one "
        "source partition. Fit a shared 64 µm parent root from H&E in both regimes.",
    "High-resolution fitting": "Top 32 source-variable genes on the reference atlas and source "
        "assay intersection. Select parent ridge over 1, 10, 100 and 1,000 by source-validation log1p count MSE "
        "(smoke 10 and 100). Use AdamW at .003 with weight decay .01 for every learned arm. Use unit "
        "child areas and training row relaxation .25. Only Regime A uses optical logits and budget KL weight .005. "
        "Minimize pooled source-validation multinomial NLL over temperature 0, .25, .5, .75 and 1 and "
        "relaxation 0, .25, .5 and 1 (smoke 0, .5 and 1 for both). Scale total logits and effective area together.",
    "High-resolution scoring": "All allocation arms share predicted parent mass. Within PCC, "
        "polarity, SSIM and SVR use within-parent gene fractions on positive native totals. "
        "Multinomial NLL uses fixed native margins. Parent MSE and PCC use log1p panel counts. "
        "Visium HD scores complete blocks, Xenium scores occupied 55 µm footprint children "
        "with native cells assigned by fixed-affine centroid. Report biopsy aliases explicitly.",
    "Paired inference": "P2/P3 use donor pairs. P1 pools each metric over scored parents in fixed 4x4 "
        "parent-lattice blocks aligned to the grid origin, including partially occupied blocks. P1 inference "
        "is within each cohort and regime at block level. Use percentile bootstrap with 10,000 resamples "
        "(smoke 200) and run seed, unadjusted two-sided Wilcoxon signed-rank p-values and win/tie/loss counts. "
        "Deltas are candidate minus baseline. Absolute deltas up to 1e-12 are ties for wins and ranks.",
    "Training budgets": "Real spot MLP trains 30 epochs, the E3 nonlinear comparison trains 12 steps "
        "with 16 spots from one sampled source slide per donor, and each HD/Xenium learned arm trains six source epochs. "
        "Synthetic runs use reduced feature widths, gene panels and optimization schedules.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".tmp",
                            prefix=path.stem + ".", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        try:
            temp.write(value)
            temp.close()
            temporary.replace(path)
        finally:
            temp.close()
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def imports():
    global np, torch, ad, h5py, sparse, cKDTree, F, assay_io, metrics, pg, obs, slide_weights
    import anndata as ad
    import h5py
    import numpy as np
    from scipy import sparse
    from scipy.spatial import cKDTree
    import torch
    from torch.nn import functional as F
    from virtualst.baselines.dualfm_ridge import slide_weights
    from virtualst.data import dualfm_assays as assay_io
    from virtualst.eval import v4_metrics as metrics
    from virtualst import paradigm as pg
    from virtualst.paradigm import observation_and_geometry as obs


@contextmanager
def open_mmap(path):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        yield arr
    finally:
        handle = getattr(arr, "_mmap", None)
        if handle is not None:
            handle.close()


@dataclass(frozen=True)
class Spot:
    cohort: str
    name: str
    patient: str
    ids: object
    xy: object
    mpp: float
    native_tsv: Path | None = None

    @property
    def physical(self):
        return self.xy * self.mpp


def sparse_shape(path):
    with ZipFile(path) as z:
        for name in ("indices.npy", "indptr.npy", "data.npy", "format.npy"):
            z.getinfo(name)
        with z.open("shape.npy") as entry:
            return tuple(map(int, np.load(entry, allow_pickle=False)))


def spot_slide(work, cohort, name, smoke):
    path = work / "features" / cohort / name
    assay = work / "assays" / cohort / name
    receipt = read_json(path / "receipt.json")
    ids = np.load(path / "ids.npy", allow_pickle=False)
    xy = np.load(path / "xy.npy", allow_pickle=False)
    n = len(ids)
    if (receipt["cohort"] != cohort or receipt["slide"] != name or receipt["spots"] != n
            or receipt["fov_um"] != [112, 336, 560] or xy.shape != (n, 2)
            or n < 2 or len(set(ids)) != n or not np.isfinite(xy).all()
            or not np.isfinite(receipt["mpp"]) or receipt["mpp"] <= 0):
        raise ValueError(f"{path}: invalid spot feature receipt or identities")
    geom = {"STNet": work / "alignment" / f"{name}.npz",
            "HER2ST": work / "her2st" / name / "geometry.npz"}.get(cohort)
    native_tsv = None
    if geom is not None:
        with np.load(geom, allow_pickle=False) as align:
            if (not np.array_equal(ids, align["ids"]) or not np.array_equal(xy, align["xy"])
                    or receipt["patient"] != str(align["patient"].item())
                    or align["grid"].shape != (n, 2)):
                raise ValueError(f"{geom}: geometry does not match the feature row order")
            if cohort == "HER2ST":
                native_tsv = geom.parent / str(align["count"].item())
    shapes = {}
    for encoder, width in zip(ENCODERS, WIDTHS):
        with open_mmap(path / f"{encoder}.npy") as data:
            if (data.dtype != np.float16 or data.ndim != 5 or data.shape[:4] != (n, 3, 2, 18)
                    or (not smoke and data.shape[-1] != width) or data.shape[-1] == 0):
                raise ValueError(f"{path}: invalid {encoder} spot features {data.shape}/{data.dtype}")
            shapes[encoder] = data.shape
    # Job 3A scores HER2ST directly from its registered native TSV if Job 2 did not materialize it.
    if cohort == "HER2ST" and not assay.exists():
        import pandas as pd
        header = pd.read_csv(native_tsv, sep="\t", nrows=0).columns
        known = pd.read_csv(native_tsv, sep="\t", usecols=[0], dtype=str).iloc[:, 0]
        if len(header) < 2 or not known.is_unique or not known.isin(ids).all():
            raise ValueError(f"{native_tsv}: inconsistent native HER2ST barcode or feature header")
        shapes["assay"] = (n, len(header) - 1)
        shapes["assay_source"] = str(native_tsv)
    else:
        with np.load(assay / "meta.npz", allow_pickle=False) as meta:
            if (not np.array_equal(ids, meta["ids"]) or meta["depth"].shape != (n,)
                    or meta["genes"].ndim != 1 or len(set(meta["genes"])) != len(meta["genes"])
                    or not np.isfinite(meta["depth"]).all() or (meta["depth"] < 0).any()
                    or sparse_shape(assay / "counts.npz") != (n, len(meta["genes"]))):
                raise ValueError(f"{assay}: inconsistent assay shape, depth or barcode order")
            shapes["assay"] = (n, len(meta["genes"]))
        native_tsv = None
    return Spot(cohort, name, receipt["patient"], ids, xy, receipt["mpp"], native_tsv), shapes


def partition_spots(slides, rows, *, first_fold=1):
    """Validate frozen fold identities against Job 2 and hold out each donor once."""
    from virtualst.baselines.models import grouped_folds

    expected = grouped_folds([s.patient for s in slides], 5, 42)
    if len(rows) != len(expected):
        raise ValueError("Expected five STNet fold records")
    parts = []
    for index, (row, (train, held)) in enumerate(zip(rows, expected), first_fold):
        if (row["fold"] != index or set(row["train_patients"]) != set(train)
                or set(row["held_patients"]) != set(held)
                or len(row["train_patients"]) != len(train) or len(row["held_patients"]) != len(held)):
            raise ValueError(f"fold{index}: frozen patient split differs from Job 2 seed 42")
        parts.append(([s for s in slides if s.patient in train],
                      [s for s in slides if s.patient in held]))
    return parts


def assert_disjoint(fit, query):
    overlap = set(fit) & set(query)
    if overlap:
        raise ValueError(f"Patient leakage: {sorted(overlap)}")


def spot_plan(args, slides):
    work = args.work_root / "dualfm_multiscale"
    rows = [read_json(work / "benchmark" / f"fold{i}.json") for i in range(1, 6)]
    external = read_json(work / "benchmark/external.json")["result"]
    train = slides["STNet"]
    parts = partition_spots(train, rows)
    plans = [(f"fold{i}", fit, {"STNet": held}, row["panel"], row.get("inner_panel"))
             for i, ((fit, held), row) in enumerate(zip(parts, rows), 1)]
    plans.append(("external", train, {k: v for k, v in slides.items() if k != "STNet"},
                  external["panel"], None))
    for name, fit, queries, panel, _ in plans:
        if len(set(panel)) != len(panel) or not panel or (not args.smoke_synthetic and len(panel) != 250):
            raise ValueError(f"{name}: invalid frozen gene panel")
        for query in queries.values():
            assert_disjoint((s.patient for s in fit), (s.patient for s in query))
    archived_scores = defaultdict(dict)
    if not args.smoke_synthetic:
        for filename, first_fold in (("server_dualfm_multiscale_v1.json", 1), ("server_copir_dualfm_v2.json", 0)):
            path = REPO / "results" / filename
            if not path.is_file():
                continue
            archive = read_json(path)
            partition_spots(train, archive["folds"], first_fold=first_fold)
            panels = [row["panel"] for row in archive["folds"]] + [archive["external_refit"]["panel"]]
            if any(panel != plan[3] for panel, plan in zip(panels, plans)):
                raise ValueError(f"{path}: archived panels differ from the server partitions")
            for cohort, record in archive["scores"].items():
                archived_scores[cohort].update(record["macro"])
    return plans, dict(archived_scores)


def data_path(args, recorded):
    value = Path(recorded)
    # Rebase recorded POSIX paths even when this runner is launched on Windows.
    for prefix in ("/root/autodl-tmp/VirtualST_Methods/work/tmp/", "work/tmp/"):
        if recorded.startswith(prefix):
            return args.work_root / recorded.removeprefix(prefix)
    if recorded.startswith("/root/autodl-tmp/"):
        return args.data_root / recorded.removeprefix("/root/autodl-tmp/")
    return value if value.is_absolute() else args.data_root / value


def check_10x(path):
    with h5py.File(path) as file:
        matrix = file["matrix"]
        shape = tuple(map(int, matrix["shape"][:]))
        n_genes, n_rows = shape
        features = matrix["features"]
        if (matrix["barcodes"].shape != (n_rows,) or matrix["indptr"].shape != (n_rows + 1,)
                or matrix["indices"].shape != matrix["data"].shape
                or any(features[k].shape != (n_genes,) for k in ("id", "name", "feature_type"))):
            raise ValueError(f"{path}: invalid 10x matrix dimensions")
    return shape


def highres_slide(args, name, inventory, ledger):
    from virtualst.server.geometry_warp import GEOMETRY_VERSION, transform_points
    import pyarrow.parquet as pq

    path = args.work_root / "job3/highres" / name
    info = read_json(path / "receipt.json")
    specimen = ledger["slides"][name]
    if (info != inventory["slides"][name] or info["geometry"] != GEOMETRY_VERSION
            or info["name"] != name or not all(specimen.get(k) for k in ("donor", "tissue", "accession"))):
        raise ValueError(f"{path}: mismatched high-resolution cache receipt")
    grid, xy, affine = (np.load(path / f"{key}.npy", allow_pickle=False) for key in ("grid", "xy", "patch_to_he"))
    n = info["spots"]
    if (n < 2 or grid.shape != (n, 2) or grid.dtype.kind not in "iu"
            or np.unique(grid, axis=0).shape != grid.shape or xy.shape != (n, 2)
            or affine.shape != (n, 3, 3)
            or not np.allclose(transform_points(affine, [[.5, .5]])[:, 0], xy, rtol=0, atol=.01)):
        raise ValueError(f"{path}: inconsistent high-resolution row identities")
    features = {}
    for encoder, width, size in zip(ENCODERS, WIDTHS, (16, 14)):
        for suffix, expected in (("cls", (n, width)), ("tokens", (n, size, size, 64))):
            key = f"{encoder}_{suffix}"
            with open_mmap(path / f"{key}.npy") as data:
                if (list(data.shape) != info["shapes"][key] or data.dtype != np.float16
                        or data.shape[0] != n or (not args.smoke_synthetic and data.shape != expected)
                        or data.ndim != len(expected) or min(data.shape) == 0):
                    raise ValueError(f"{path}: invalid {key} shape {data.shape}/{data.dtype}")
                features[key] = data.shape
    family = "xenium" if name in XENIUM else "hd"
    width_um = float(info["footprint_um"])
    if family == "hd":
        if width_um != 16 or info["native_input_bin_um"] != (8 if name.startswith("oliveira") else 16):
            raise ValueError(f"{path}: unexpected native HD resolution")
        expected = transform_points(info["parent_colrow_to_he"], grid[:, ::-1])
        if not np.allclose(expected, xy, rtol=0, atol=1e-7):
            raise ValueError(f"{path}: HD lattice does not reproduce H&E coordinates")
        raw = tuple(data_path(args, info[k]) for k in ("matrix", "positions"))
        features["raw_matrix"] = check_10x(raw[0])
        if raw[1].suffix == ".gz":
            import gzip
            with gzip.open(raw[1], "rb") as file:
                schema = pq.read_schema(file)
        else:
            schema = pq.read_schema(raw[1])
        columns = {"barcode", "array_row", "array_col", "pxl_col_in_fullres", "pxl_row_in_fullres", "in_tissue"}
        if not columns <= set(schema.names):
            raise ValueError(f"{raw[1]}: missing native HD position columns")
    else:
        if width_um != 55:
            raise ValueError(f"{path}: unexpected Xenium footprint width")
        he_to_um = np.diag([info["xenium_pixel_um"], info["xenium_pixel_um"], 1.])
        he_to_um = he_to_um @ np.asarray(info["he_to_xenium_px"])
        expected = np.asarray(info["origin_xy_um"]) + width_um * (grid[:, ::-1] + .5)
        if not np.allclose(transform_points(he_to_um, xy), expected, rtol=0, atol=1e-7):
            raise ValueError(f"{path}: fixed Xenium affine does not reproduce assay coordinates")
        catalog = read_json(REPO / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]
        raw = args.data_root / catalog["xenium"][name]
        features["raw_matrix"] = check_10x(raw / "cell_feature_matrix.h5")
        for file, fields in (
            ("cells.parquet", {"cell_id", "x_centroid", "y_centroid"}),
            ("cell_boundaries.parquet", {"cell_id", "vertex_x", "vertex_y"}),
        ):
            if not fields <= set(pq.read_schema(raw / file).names):
                raise ValueError(f"{raw / file}: missing Xenium parquet columns")
    return SimpleNamespace(name=name, donor=str(specimen["donor"]), family=family, raw=raw,
                           grid=grid, info=info, path=path), features


def preflight(args, stages):
    issues, assets = [], {}
    state = SimpleNamespace(spots={}, highres={})
    versions = {}
    dependencies = ("numpy", "torch", "scipy", "shapely", "h5py", "anndata", "pandas", "sklearn",
                    "pyarrow", "tifffile")
    for name in dependencies:
        try:
            package = import_module(name)
            if name == "shapely" and "highres_p1" in stages and not hasattr(package, "linearrings"):
                raise ImportError("Shapely must provide vectorized linearrings for Xenium boundaries")
            dist_name = {"sklearn": "scikit-learn"}.get(name, name)
            try:
                versions[name] = importlib_metadata.version(dist_name)
            except importlib_metadata.PackageNotFoundError:
                versions[name] = getattr(package, "__version__", "available")
        except Exception as exc:
            issues.append({"asset": name, "optional": False, "error": str(exc)})
    report = {"dependencies": versions, "assets": assets, "issues": issues}
    if issues:
        return report, state
    try:
        imports()
        if any(stage in stages for stage in ("spot_pareto", "e3_cross_organ")):
            from virtualst.paradigm import build_physical_bilateral_kernel

            if not callable(build_physical_bilateral_kernel):
                raise ImportError("Expected the physical bilateral kernel builder")
    except Exception as exc:
        issues.append({"asset": "Paradigm v2.4 imports", "optional": False,
                       "error": f"{type(exc).__name__}: {exc}"})
        return report, state
    cuda = torch.cuda.is_available()
    report["cuda_available"] = cuda
    if cuda:
        report["gpu"] = torch.cuda.get_device_name(0)
    if args.device == "cuda" and not cuda:
        issues.append({"asset": "cuda:0", "optional": False, "error": "CUDA was requested and is unavailable"})
    state.device = torch.device("cuda:0" if cuda and args.device != "cpu" else "cpu")
    report["device"] = str(state.device)

    def check(label, load, optional=False):
        try:
            return load()
        except Exception as exc:
            issues.append({"asset": str(label), "optional": optional,
                           "error": f"{type(exc).__name__}: {exc}"})
            return None

    job4 = args.work_root / "job4"
    if "spot_pareto" in stages or "e3_cross_organ" in stages:
        work = args.work_root / "dualfm_multiscale"
        for cohort in COHORTS:
            def load_cohort():
                names = EXTERNAL.get(cohort)
                if names is None:
                    names = sorted(p.stem for p in (work / "alignment").glob("*.npz"))
                    if len(names) != (5 if args.smoke_synthetic else 67):
                        raise ValueError(f"{work / 'alignment'}: unexpected STNet slide inventory ({len(names)})")
                loaded = [spot_slide(work, cohort, name, args.smoke_synthetic) for name in names]
                cohort_slides, shapes = zip(*loaded)
                counts = (len({s.patient for s in cohort_slides}), sum(len(s.ids) for s in cohort_slides))
                if cohort == "STNet" and not args.smoke_synthetic and counts != (23, 30187):
                    raise ValueError(f"STNet patient/spot inventory differs from Job 2: {counts}")
                assets[cohort] = {"donors": counts[0], "spots": counts[1], "slides": dict(zip(names, shapes))}
                state.spots[cohort] = cohort_slides
            check(work / "features" / cohort, load_cohort)
        if "STNet" in state.spots:
            state.plans = check(work / "benchmark", lambda: spot_plan(args, state.spots))
        state.hgnc = check(args.work_root / "job3/hgnc.tsv", lambda: hgnc_map(args))
    if "e3_cross_organ" in stages or "highres_p1" in stages:
        state.ledger = check(job4 / "cohort_manifest.json", lambda: read_json(job4 / "cohort_manifest.json"))
        state.guided = check(job4 / "cohort_manifest_atlas_guided.json",
                             lambda: read_json(job4 / "cohort_manifest_atlas_guided.json"))
        state.crosswalk = check(job4 / "symbol_to_ensembl.json",
                                lambda: read_json(job4 / "symbol_to_ensembl.json"))
        state.atlases = {}
        if state.guided is not None:
            expected_atlases = set()
            if "e3_cross_organ" in stages:
                expected_atlases.update(("wu2021", "ccrcc"))
            if "highres_p1" in stages:
                expected_atlases.update(("wu2021", "crc"))
            for atlas in sorted(expected_atlases):
                path = job4 / f"atlas_{atlas}.h5ad"
                shape = check(path, lambda: atlas_header(path, state.guided))
                if shape is not None:
                    assets[path.name] = shape
                    state.atlases[atlas] = path
    if "highres_p1" in stages:
        base = args.work_root / "job3/highres"
        inventory = check(base / "inventory.json", lambda: read_json(base / "inventory.json"))
        geometry = check(base / "geometry.json", lambda: read_json(base / "geometry.json"))
        if inventory is not None and geometry is not None and state.ledger is not None:
            if (inventory.get("status") != "complete" or geometry.get("status") != "complete"
                    or set(inventory.get("slides", {})) != set(HD + XENIUM)
                    or set(geometry.get("slides", {})) != set(HD + XENIUM)):
                issues.append({"asset": str(base), "optional": False, "error": "Expected seven geometry receipts"})
            for name in HD + XENIUM:
                out = check(base / name, lambda: highres_slide(args, name, inventory, state.ledger),
                            optional=(name == "visium_hd_11mm_tma"))
                if out is not None:
                    state.highres[name], assets[name] = out
            donors = {name: item.donor for name, item in state.highres.items()}
            for left, right in (("oliveira_p2", "visium_hd_crc"), XENIUM[:2]):
                if left in donors and right in donors and donors[left] != donors[right]:
                    issues.append({"asset": str(base), "optional": False,
                                   "error": f"{left} and {right} must share their recorded donor"})
    return report, state


def hgnc_map(args):
    import pandas as pd

    path = args.work_root / "job3/hgnc.tsv"
    table = pd.read_csv(path, sep="\t", dtype=str, usecols=["symbol", "ensembl_gene_id", "status"])
    table = table.loc[table.status.eq("Approved")].dropna()
    if not args.smoke_synthetic and len(table) < 19000:
        raise ValueError(f"{path}: incomplete HGNC table")
    table = table[~table.symbol.duplicated(keep=False) & ~table.ensembl_gene_id.duplicated(keep=False)]
    return dict(zip(table.symbol, table.ensembl_gene_id))


def atlas_entry(path, ledger):
    return next(row for row in ledger["atlases"] if Path(row["path"]).name == path.name)


def atlas_header(path, ledger):
    info = atlas_entry(path, ledger)
    table = ad.read_h5ad(path, backed="r")
    try:
        if not {info["donor_column"], info["state_column"], info["n_cells_column"]} <= set(table.obs):
            raise ValueError(f"{path}: donor/state/count metadata missing")
        if info["gene_id_column"] not in table.var or not min(table.shape):
            raise ValueError(f"{path}: invalid Ensembl inventory")
        if info["counts_layer"] != "X" and info["counts_layer"] not in table.layers:
            raise ValueError(f"{path}: registered counts layer missing")
        if set(table.obs[info["donor_column"]].astype(str)) != set(info["source_donors"]):
            raise ValueError(f"{path}: atlas donor inventory differs from manifest")
        return table.shape
    finally:
        table.file.close()


def spot_features(slide, args):
    path = args.work_root / "dualfm_multiscale/features" / slide.cohort / slide.name
    with (open_mmap(path / "midnight.npy") as midnight, open_mmap(path / "phikon.npy") as phikon):
        values = np.empty((len(midnight), 18 * (midnight.shape[-1] + phikon.shape[-1])), dtype=np.float16)
        morphology = np.asarray(midnight[:, 0, 1, 0], dtype=np.float32)
        offset = 0
        for cache in (midnight, phikon):
            width = 6 * cache.shape[-1]
            for start in range(0, len(cache), 64):
                rows = cache[start:start + 64]
                end = start + len(rows)
                values[start:end, offset:offset + width] = rows[:, :, :, 0, :].reshape(len(rows), width)
                values[start:end, offset + width:offset + 2 * width] = (
                    rows[:, :, :, 1:17, :].mean(axis=3, dtype=np.float32).reshape(len(rows), width))
                values[start:end, offset + 2 * width:offset + 3 * width] = rows[:, :, :, 17, :].reshape(len(rows), width)
                if not np.isfinite(values[start:end, offset:offset + 3 * width]).all():
                    raise ValueError(f"{path}: nonfinite optical features")
            offset += 3 * width
    return torch.from_numpy(values), morphology


def spot_assay(args, state, slide):
    if slide.native_tsv is None:
        assay = assay_io.load_assay(slide, args.work_root / "dualfm_multiscale/assays")
    else:
        raw = SimpleNamespace(**vars(slide), assay=slide.native_tsv)
        assay = assay_io.read_native(raw)
    if slide.cohort == "HER2ST":
        genes = np.asarray([state.hgnc.get(g, g) for g in assay.genes])
        if len(set(genes)) != len(genes):
            raise ValueError(f"{slide.name}: ambiguous HGNC mapping")
        assay = replace(assay, genes=genes)
    return assay


def row_weights(slides, values, device):
    per_donor = Counter(s.patient for s in slides)
    weights = [torch.full((len(values[s.name]), 1), 1 / (len(values[s.name]) * per_donor[s.patient]),
                          dtype=torch.float32, device=device) for s in slides]
    joined = torch.cat(weights)
    return joined * (len(joined) / joined.sum())


def standardizer(x, weights):
    mean = (x * weights).sum(0) / weights.sum()
    scale = (((x - mean).square() * weights).sum(0) / weights.sum()).sqrt().clamp_min(1e-5)
    return mean, scale


def ridge_fit(x, y, weights, penalty=10.):
    return next(ridge_path(x, y, weights, (penalty,)))[1]


def ridge_path(x, y, weights, penalties):
    x, y, weights = x.double(), y.double(), weights.double()
    mean_x = (x * weights).sum(0) / weights.sum()
    mean_y = (y * weights).sum(0) / weights.sum()
    sqrt_weight = weights.sqrt()
    weighted = (x - mean_x).mul_(sqrt_weight)
    gram = weighted.T @ weighted
    rhs = weighted.T @ ((y - mean_y) * sqrt_weight)
    del x, y, weighted
    for penalty in penalties:
        system = gram.clone()
        system.diagonal().add_(penalty)
        slopes = torch.cholesky_solve(rhs, torch.linalg.cholesky(system))
        yield penalty, ((mean_y - mean_x @ slopes).float(), slopes.float())


def ridge_predict(model, x):
    intercept, slopes = model
    return x @ slopes + intercept


def knn(xy, k):
    # Match the archived stable coordinate ties while bounding the distance workspace.
    xy = np.asarray(xy, dtype=np.float64)
    neighbors = np.empty((len(xy), min(k, max(0, len(xy) - 1))), dtype=np.intp)
    for start in range(0, len(xy), 256):
        diff = xy[start:start + 256, None] - xy[None]
        distances = np.einsum("ijk,ijk->ij", diff, diff)
        local = np.arange(len(diff))
        distances[local, start + local] = np.inf
        order = np.argsort(distances, axis=1, kind="stable")
        neighbors[start:start + len(diff)] = order[:, :neighbors.shape[1]]
    return neighbors


def feature_slices(width):
    for start in range(0, width, FEATURE_CHUNK):
        yield slice(start, min(start + FEATURE_CHUNK, width))


def spot_feature_means(slides, optical, device):
    means = {}
    for s in slides:
        x = optical[s.name][0]
        means[s.name] = torch.cat([x[:, cols].to(device, torch.float32).mean(0)
                                   for cols in feature_slices(x.shape[1])])
    return means


@dataclass
class DestainedSpots:
    optical: dict
    means: dict
    scale: torch.Tensor
    kernels: dict

    def blocks(self, name, component):
        x = self.optical[name][0]
        for cols in feature_slices(x.shape[1]):
            z = x[:, cols].to(self.scale, copy=True).sub_(self.means[name][cols]).div_(self.scale[cols])
            if component != "within":
                low = torch.sparse.mm(self.kernels[name], z)
                z = low if component == "low" else z.sub_(low)
            yield cols, z


def source_graphs(fit, queries, optical, means):
    assert_disjoint((s.patient for s in fit), (s.patient for s in queries))
    scale = torch.empty_like(means[fit[0].name])
    weights = slide_weights(fit)
    for cols in feature_slices(len(scale)):
        variance = torch.zeros_like(scale[cols])
        for s, mass in zip(fit, weights):
            rows = optical[s.name][0][:, cols].to(scale, copy=True).sub_(means[s.name][cols])
            variance.add_(rows.square_().mean(0), alpha=mass)
        scale[cols] = variance.sqrt_().clamp_min_(.01)
    kernels = {}
    for s in (*fit, *queries):
        morphology = torch.as_tensor(optical[s.name][1], device=scale.device)
        morph_centered = morphology - morphology.mean(0)
        kernels[s.name], _ = pg.multiscale_bilateral_field.build_physical_bilateral_kernel(
            torch.as_tensor(s.physical), morph_centered, sigma_phys=250.0, max_radius=450.0,
            max_k=18, min_k=6, self_weight=1.0)
    return DestainedSpots(optical, means, scale, kernels)


def spot_pca(fit, queries, data, *, seed, max_dim=512):
    weights = row_weights(fit, {s.name: data.optical[s.name][0] for s in fit}, data.scale.device)
    n, width = len(weights), len(data.scale)
    axes = None
    if width > max_dim:
        dim = min(max_dim, n - 1)
        device = data.scale.device
        if device.type == "cuda":
            # The dense source matrix and randomized-SVD workspaces are temporary.
            required = 4 * (n * width + 6 * (n + width) * dim)
            if required > torch.cuda.mem_get_info(device)[0]:
                device = torch.device("cpu")
        weighted = torch.empty((n, width), device=device, dtype=torch.float32)
        offset = 0
        for s in fit:
            end = offset + len(data.optical[s.name][0])
            w = weights[offset:end].sqrt()
            for cols, block in data.blocks(s.name, "within"):
                weighted[offset:end, cols].copy_(block.mul_(w))
            offset = end
        torch.manual_seed(seed)
        _, _, basis = torch.pca_lowrank(weighted, q=dim, center=False, niter=2)
        del weighted
        axes = basis.to(data.scale.device)
    projected = {}
    for s in (*fit, *queries):
        if axes is None:
            projected[s.name] = torch.cat([z for _, z in data.blocks(s.name, "within")], dim=1)
        else:
            x = data.scale.new_zeros((len(data.optical[s.name][0]), axes.shape[1]))
            for cols, z in data.blocks(s.name, "within"):
                x.addmm_(z, axes[cols])
            projected[s.name] = x
    center, spread = standardizer(torch.cat([projected[s.name] for s in fit]), weights)
    for x in projected.values():
        x.sub_(center).div_(spread)
    return projected, weights


def channel_average_gram(rows, query=None):
    n, width = rows.shape
    if rows.dtype == torch.float64:
        return (rows @ rows.T) / width
    # Column-major storage lets Cholesky use the Gram without a layout copy.
    gram = rows.new_zeros((n, n if query is None else len(query)), dtype=torch.float32).T
    # Narrow fixtures can use the same FP32 GEMM path on CPU and older CUDA builds.
    half_gemm = rows.is_cuda and width > FEATURE_CHUNK
    for cols in feature_slices(width):
        dtype = rows.dtype if half_gemm else torch.float32
        source = rows[:, cols].to(dtype).contiguous()
        other = source if query is None else query[:, cols].to(dtype).contiguous()
        for start in range(0, len(gram), 1024):
            stop = min(start + 1024, len(gram))
            end = stop if query is None else n
            left = other[start:stop]
            right = source[:end]
            if half_gemm:
                cross = torch.mm(left, right.T, out_dtype=torch.float32)
            else:
                cross = left @ right.T
            gram[start:stop, :end].add_(cross, alpha=1 / width)
            if query is None:
                gram[:start, start:stop].copy_(gram[start:stop, :start].T)
    return gram


def dual_coefficients(rows, rhs, penalties):
    """Solve the exact dual and collapse each readout to a full-width coefficient."""
    gram = channel_average_gram(rows)
    diagonal = gram.diagonal().clone()
    coefficients = {}
    for penalty in penalties:
        gram.diagonal().copy_(diagonal + penalty)
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info):
            raise FloatingPointError(f"Dual ridge Cholesky failed at penalty {penalty}")
        dual = torch.cholesky_solve(rhs.to(gram.dtype), factor)
        del factor
        coef = dual.new_empty((rows.shape[1], rhs.shape[1]))
        for cols in feature_slices(len(coef)):
            coef[cols] = (rows[:, cols].T.to(dual.dtype) @ dual) / len(coef)
        coefficients[penalty] = coef
    del gram
    if rows.device.type == "cuda":
        torch.cuda.empty_cache()
    return coefficients


def rkhs_rows(slides, data, component, weights):
    sizes = [len(data.optical[s.name][0]) for s in slides]
    rows = data.scale.new_empty((sum(sizes), len(data.scale)), dtype=torch.float16)
    offset = 0
    for s, size, weight in zip(slides, sizes, weights):
        end = offset + size
        for cols, z in data.blocks(s.name, component):
            rows[offset:end, cols].copy_(z.mul_(weight))
        offset = end
    return rows


def rkhs_sum(grams, betas):
    system = grams["within"].clone()
    for component, beta in zip(("low", "high"), betas):
        if beta:
            system.add_(grams[component], alpha=beta)
    return system


def multiscale_path(fit, query, data, targets, settings):
    """Fit all (alpha, beta_low, beta_high) settings against one set of fold Grams."""
    groups = defaultdict(list)
    for alpha, low, high in dict.fromkeys(settings):
        groups[low, high].append(alpha)
    components = ["within"] + [component for index, component in enumerate(("low", "high"))
                               if any(beta[index] for beta in groups)]
    n = sum(len(targets[s.name]) for s in fit)
    output_width = targets[fit[0].name].shape[1]
    device = data.scale.device
    qmax = max(len(data.optical[s.name][0]) for s in query)
    if device.type == "cuda":
        count = sum(map(len, groups.values()))
        # Include source packing, Cholesky workspaces, dual paths and query GEMM buffers.
        required = (2 * len(data.scale) * (n * len(components) + qmax)
                    + 4 * ((len(components) + 4) * n * n + (len(components) + 2) * n * qmax
                           + 2 * count * n * output_width + 4 * (n + qmax) * FEATURE_CHUNK))
        if required > .85 * torch.cuda.mem_get_info(device)[0]:
            data = replace(data, scale=data.scale.cpu(),
                           means={s.name: data.means[s.name].cpu() for s in (*fit, *query)},
                           kernels={s.name: data.kernels[s.name].cpu() for s in (*fit, *query)})
    weights = [(mass / len(targets[s.name])) ** .5 for s, mass in zip(fit, slide_weights(fit))]
    rows = {component: rkhs_rows(fit, data, component, weights) for component in components}
    grams = {component: channel_average_gram(x) for component, x in rows.items()}
    rhs = torch.cat([targets[s.name].to(data.scale).mul(weight) for s, weight in zip(fit, weights)])
    duals = {}
    for betas, penalties in groups.items():
        system = rkhs_sum(grams, betas)
        diagonal = system.diagonal().clone()
        path = []
        for alpha in penalties:
            system.diagonal().copy_(diagonal + alpha)
            factor, info = torch.linalg.cholesky_ex(system)
            if int(info):
                raise FloatingPointError(f"Multiscale ridge Cholesky failed at alpha={alpha}, betas={betas}")
            path.append(torch.cholesky_solve(rhs, factor))
            del factor
        duals[betas] = torch.cat(path, dim=1) if len(path) > 1 else path[0]
        del system, path
    del grams
    estimates = {(alpha, *betas): {} for betas, penalties in groups.items() for alpha in penalties}
    for s in query:
        cross = {component: channel_average_gram(x, rkhs_rows((s,), data, component, (1.,)))
                 for component, x in rows.items()}
        for betas, penalties in groups.items():
            kernel = rkhs_sum(cross, betas) if any(betas) else cross["within"]
            predictions = (kernel @ duals[betas]).to(device)
            for alpha, pred in zip(penalties, predictions.split(output_width, dim=1)):
                estimates[alpha, *betas][s.name] = pred.contiguous()
            del kernel
        del cross
    return estimates, str(data.scale.device)


def spot_level_path(fit, query, means, y, penalties):
    x = torch.stack([means[s.name] for s in fit]).double()
    targets = torch.stack([y[s.name].mean(0) for s in fit]).double()
    weights = x.new_tensor(slide_weights(fit))
    x_bar, y_bar = weights @ x, weights @ targets
    x.sub_(x_bar)
    scale = (weights @ x.square()).sqrt_().clamp_min_(.01)
    sqrt_w = weights.sqrt()[:, None]
    rows = x.div_(scale).mul_(sqrt_w)
    coefs = dual_coefficients(rows, (targets - y_bar) * sqrt_w, penalties)
    query_x = (torch.stack([means[s.name] for s in query]).double() - x_bar) / scale
    return y_bar.float(), {p: dict(zip((s.name for s in query), (query_x @ coef).float()))
                           for p, coef in coefs.items()}


def within_targets(fit, y):
    return {s.name: y[s.name] - y[s.name].mean(0) for s in fit}


def target_reference(fit, y, weights):
    joined = torch.cat([y[s.name] for s in fit])
    mean = (joined * weights).sum(0) / weights.sum()
    bounds = torch.quantile(joined, joined.new_tensor([.01, .99]), dim=0)
    return mean.cpu().numpy(), (bounds[1] - bounds[0]).clamp_min(1).cpu().numpy()


def variance_ratio(pred, truth, axis=0):
    var = np.var(truth, axis=axis)
    valid = var > 1e-15
    if not valid.any():
        return None
    return float((np.var(pred, axis=axis)[valid] / var[valid]).mean())


def spot_scores(pred, truth, graph, mean, ranges, top50, seed, *, domains=True):
    scores, by_gene = metrics.slide_metrics(pred, truth, graph, mean, ranges, top50)
    scores["SVR"] = variance_ratio(pred, truth)
    i, j = graph.boundary.T
    denominator = np.square(truth[i] - truth[j]).mean()
    scores["BGR"] = float(np.sqrt(np.square(pred[i] - pred[j]).mean() / denominator)) if denominator > 0 else None
    if domains:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        from threadpoolctl import threadpool_limits

        clusters = min(4, len(truth), len(np.unique(truth, axis=0)))
        with threadpool_limits(limits=1):
            prototype = KMeans(n_clusters=clusters, n_init=5, random_state=seed)
            true_domain = prototype.fit_predict(truth)
            distinct = min(clusters, len(np.unique(pred, axis=0)))
            pred_domain = KMeans(n_clusters=distinct, n_init=5, random_state=seed).fit_predict(pred)
        scores.update(ARI=float(adjusted_rand_score(true_domain, pred_domain)),
                      NMI=float(normalized_mutual_info_score(true_domain, pred_domain)))
    return scores, by_gene


def train_spot_mlp(x, y, weights, epochs, seed):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.GELU(),
                                torch.nn.Linear(128, y.shape[1])).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(epochs):
        for ix in torch.randperm(len(x), generator=generator, device=x.device).split(1024):
            error = (model(x[ix]) - y[ix]).square()
            optimizer.zero_grad(set_to_none=True)
            (error * weights[ix]).mean().backward()
            optimizer.step()
    return model.eval()


def tuning_score(pred, y, graph, ranges):
    valid = np.ptp(y, axis=0) > 0
    pcc = metrics.corr(pred, y)[valid].mean() if valid.any() else 0.
    i, j = graph.boundary.T
    dy = y[i] - y[j]
    edge_valid = np.any(dy != 0, axis=0)
    edge = metrics.corr(pred[i] - pred[j], dy, centered=False)[edge_valid].mean() if edge_valid.any() else 0.
    ssim = metrics.graph_ssim(pred, y, graph.windows, ranges).mean()
    mse = np.square(pred - y).mean()
    objective = mse / np.square(ranges).mean() + .25 * (3 - pcc - ssim - edge)
    return objective, mse, pcc


def inner_spot_splits(fit, seed):
    from virtualst.baselines.models import grouped_folds

    for inner, val in grouped_folds([s.patient for s in fit], 2, seed):
        assert_disjoint(inner, val)
        yield [s for s in fit if s.patient in inner], [s for s in fit if s.patient in val]


def tune_field(args, fit, source, optical, means, final_panel, device):
    penalties = SMOKE_DUAL_GRID if args.smoke_synthetic else DUAL_GRID
    betas = SMOKE_BETA_GRID if args.smoke_synthetic else BETA_GRID
    settings = [(alpha, *pair) for pair, alpha in product(betas, penalties)]
    level_scores, field_scores = defaultdict(list), defaultdict(list)
    folds = []
    for train, valid in inner_spot_splits(fit, args.seed):
        panel = final_panel if args.smoke_synthetic else assay_io.rank_hvg([source[s.name] for s in train])
        y = spot_targets([*train, *valid], source, panel, device)
        y_bar, offsets = spot_level_path(train, valid, means, y, penalties)
        for penalty, offset in offsets.items():
            donors = defaultdict(list)
            for s in valid:
                error = y_bar + offset[s.name] - y[s.name].mean(0)
                donors[s.patient].append(float(error.square().mean()))
            level_scores[penalty].extend(float(np.mean(values)) for values in donors.values())
        folds.append((train, valid, y, y_bar, offsets))
    level_trace = [{"level_ridge_penalty": p, "slide_mean_mse": float(np.mean(values))}
                   for p, values in level_scores.items()]
    level_penalty = min(level_trace, key=lambda row: row["slide_mean_mse"])["level_ridge_penalty"]
    for train, valid, y, y_bar, offsets in folds:
        data = source_graphs(train, valid, optical, means)
        path, _ = multiscale_path(train, valid, data, within_targets(train, y), settings)
        weights = row_weights(train, y, device)
        _, ranges = target_reference(train, y, weights)
        valid_data = {s.name: (y[s.name].cpu().numpy().astype(np.float64),
                               metrics.physical_edges(knn(s.xy, 6), optical[s.name][1])) for s in valid}
        y_bar = y_bar.cpu().numpy()
        offset = {n: x.cpu().numpy() for n, x in offsets[level_penalty].items()}
        for setting, predictions in path.items():
            within = {n: x.cpu().numpy() for n, x in predictions.items()}
            for retention in RETENTIONS:
                donors = defaultdict(list)
                for s in valid:
                    name = s.name
                    truth, graph = valid_data[name]
                    pred = y_bar + retention * offset[name] + within[name]
                    donors[s.patient].append(tuning_score(pred.astype(np.float64), truth, graph, ranges))
                field_scores[(*setting, retention)].extend(np.mean(scores, axis=0) for scores in donors.values())
        del path
    fields = []
    for (alpha, low, high, retention), scores in field_scores.items():
        objective, mse, pcc = map(float, np.mean(scores, axis=0))
        fields.append({"alpha": alpha, "beta_low": low, "beta_high": high, "shift_retention": retention,
                       "level_ridge_penalty": level_penalty, "objective": objective, "mse": mse, "pcc": pcc})
    ridges = [{**row, "ridge_penalty": row["alpha"]} for row in fields
              if row["beta_low"] == row["beta_high"] == 0. and row["shift_retention"] == 1.]
    ridge = min(ridges, key=lambda row: row["objective"])
    for row in fields:
        row["eligible"] = row["mse"] <= 1.05 * ridge["mse"] and row["pcc"] >= ridge["pcc"] - .01
    field = min((row for row in fields if row["eligible"]), key=lambda row: row["objective"])
    trace = {"slide_level": level_trace, "DualFM_Ridge": ridges, SPOT_FIELD: fields}
    best = {"DualFM_Ridge": ridge, SPOT_FIELD: field}
    return best, trace


def spot_targets(slides, source, panel, device):
    values = {}
    for slide in slides:
        y, available = assay_io.target(source[slide.name], panel)
        if not available.all():
            raise ValueError(f"{slide.name}: missing training-panel genes")
        values[slide.name] = torch.as_tensor(y, device=device)
    return values


def smooth_spot(x, xy):
    indices = torch.as_tensor(knn(xy, 6), device=x.device)
    return (x + x[indices].sum(1)) / (indices.shape[1] + 1)


def score_spot_partition(args, state, query, panel, predictions, reference, optical):
    rows = []
    for slide in query:
        assay = spot_assay(args, state, slide)
        y, measured = assay_io.target(assay, panel)
        good = assay.depth > 0
        if not measured.any() or good.sum() < 2:
            raise ValueError(f"{slide.name}: insufficient assayed support")
        graph = metrics.physical_edges(knn(slide.xy[good], 6), optical[slide.name][1][good])
        scores, genes = {}, {}
        for arm, pred in predictions[slide.name].items():
            scores[arm], genes[arm] = spot_scores(pred[good][:, measured], y[good], graph,
                                                  reference[0][measured], reference[1][measured],
                                                  (np.arange(len(panel)) < 50)[measured], args.seed)
        rows.append({"slide": slide.name, "patient": slide.patient, "scores": scores, "by_gene": genes,
                     "audit": assay_io.assay_audit(assay), "genes": np.asarray(panel)[measured].tolist()})
    return rows


def macro(rows):
    by_donor = metrics.average_records(rows)
    return {"donors": len(by_donor), "macro": metrics.macro_scores(by_donor), "patients": by_donor}


def paired_comparison(patients_dict, arm, baseline, metrics_keys, lower_is_better, seed, n_resamples=10_000):
    """Compare arms on the same finite donor or spatial-block observations."""
    import numpy as np
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    result = {}
    for key in metrics_keys:
        pairs = [(row.get(arm, {}).get(key), row.get(baseline, {}).get(key))
                 for _, row in sorted(patients_dict.items())]
        deltas = np.asarray([a - b for a, b in pairs
                             if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)], dtype=float)
        n = len(deltas)
        mean_delta, ci95, p_value = None, None, None
        ranks = np.where(np.abs(deltas) <= 1e-12, 0., deltas)
        favorable = -ranks if key in lower_is_better else ranks
        if n:
            mean_delta = float(deltas.mean())
            resampled = np.empty(n_resamples)
            batch = max(1, 1_000_000 // n)
            for start in range(0, n_resamples, batch):
                size = min(batch, n_resamples - start)
                resampled[start:start + size] = deltas[rng.integers(n, size=(size, n))].mean(1)
            ci95 = np.quantile(resampled, [.025, .975]).tolist()
            if n >= 2 and np.any(ranks):
                p_value = float(wilcoxon(ranks, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)
        result[key] = {"mean_delta": mean_delta, "ci95": ci95, "p_value": p_value, "n": n,
                       "wins": int((favorable > 0).sum()), "ties": int((favorable == 0).sum()),
                       "losses": int((favorable < 0).sum())}
    return result


def paired_tables(args, pairs, arm, baselines, keys, lower_is_better):
    resamples = 200 if args.smoke_synthetic else 10_000
    return {baseline: paired_comparison(pairs, arm, baseline, keys, lower_is_better, args.seed, resamples)
            for baseline in baselines}


def non_dominated(scores):
    directions = {"total_mse": -1, "top250_hvg_pcc": 1, "graph_ssim": 1, "signed_edge_r": 1,
                  "ARI": 1, "NMI": 1, "SVR": -1, "BGR": -1}
    def metric_vector(row):
        return [directions[k] * (abs(row[k] - 1.) if k in ("SVR", "BGR") else row[k])
                for k in directions]
    points = {arm: np.asarray(metric_vector(row)) for arm, row in scores.items()
              if all(row.get(k) is not None for k in directions)}
    return [arm for arm, point in points.items()
            if not any((other >= point).all() and (other > point).any() for other in points.values())]


def spot_pareto(args, state, optical):
    plans, archive = state.plans
    source = {s.name: spot_assay(args, state, s) for s in state.spots["STNet"]}
    result = {"partitions": {}, "errors": {}}
    scored = defaultdict(list)
    means = spot_feature_means([s for group in state.spots.values() for s in group], optical, state.device)
    for idx, (name, fit, groups, panel, _) in enumerate(plans):
        print(f"spot_pareto {name}", flush=True)
        query = [s for group in groups.values() for s in group]
        best, tuning = tune_field(args, fit, source, optical, means, panel, state.device)
        data = source_graphs(fit, query, optical, means)
        y = spot_targets(fit, source, panel, state.device)
        within = within_targets(fit, y)
        ridge = best["DualFM_Ridge"]
        field = best[SPOT_FIELD]
        ridge_key = (ridge["alpha"], 0., 0.)
        field_key = (field["alpha"], field["beta_low"], field["beta_high"])
        path, gram_device = multiscale_path(fit, query, data, within, (ridge_key, field_key))
        level_penalty = ridge["level_ridge_penalty"]
        y_bar, level = spot_level_path(fit, query, means, y, (level_penalty,))
        offsets = level[level_penalty]
        xs, weights = spot_pca(fit, query, data, seed=args.seed)
        stacked_x = torch.cat([xs[s.name] for s in fit])
        stacked_y = torch.cat([within[s.name] for s in fit])
        neural = train_spot_mlp(stacked_x, stacked_y, weights, 1 if args.smoke_synthetic else 30, args.seed + idx)
        reference = target_reference(fit, y, weights)
        predictions = {}
        with torch.no_grad():
            for s in query:
                n = s.name
                level = y_bar + offsets[n]
                pred = level + path[ridge_key][n]
                estimates = {"DualFM_Ridge": pred, "DualFM_RidgeSmooth": smooth_spot(pred, s.physical),
                             "DualFM_MLP": level + neural(xs[n]), SPOT_FIELD:
                             y_bar + field["shift_retention"] * offsets[n] + path[field_key][n]}
                predictions[n] = {key: value.cpu().numpy() for key, value in estimates.items()}
        rows = {}
        for cohort, group in groups.items():
            try:
                rows[cohort] = score_spot_partition(args, state, group, panel, predictions, reference, optical)
                scored[cohort].extend(rows[cohort])
            except Exception as exc:
                result["errors"][f"{name}/{cohort}"] = f"{type(exc).__name__}: {exc}"
        result["partitions"][name] = {"fit_patients": sorted({s.patient for s in fit}),
                                       "query_patients": sorted({s.patient for s in query}),
                                       "panel": panel, "selected": best, "inner_cv": tuning, "scores": rows,
                                       "feature_width": len(data.scale), "gram_device": gram_device}
    result["cohorts"] = {name: macro(rows) for name, rows in scored.items()}
    for name, record in result["cohorts"].items():
        record["pareto_front"] = non_dominated(record["macro"])
        previous = archive.get(name, {})
        record["same_split_archive"] = {arm: previous[arm] for arm in REFERENCES if arm in previous}
        record["paired_stats"] = paired_tables(args, record["patients"], SPOT_FIELD,
                                               ("DualFM_Ridge", "DualFM_RidgeSmooth", "DualFM_MLP"),
                                               SPOT_PAIRED_METRICS, {"total_mse"})
    return result


def atlas_pseudobulk(path, ledger, donors):
    from virtualst.data.dualfm_assays import _ensembl

    info = atlas_entry(path, ledger)
    assert_disjoint(info["source_donors"], donors)
    table = ad.read_h5ad(path, backed="r")
    try:
        genes = _ensembl(table.var[info["gene_id_column"]].astype(str))
        if len(set(genes)) != len(genes):
            raise ValueError(f"{path}: ambiguous atlas genes")
        labels = zip(table.obs[info["donor_column"]].astype(str),
                     table.obs[info["state_column"]].astype(str))
        groups = {}
        inverse = np.array([groups.setdefault(key, len(groups)) for key in labels])
        summary = np.zeros((len(groups), len(genes)), dtype=np.float64)
        data = table.X if info["counts_layer"] == "X" else table.layers[info["counts_layer"]]
        for start in range(0, len(inverse), 2048):
            end = min(start + 2048, len(inverse))
            group = sparse.csr_matrix((np.ones(end - start), (inverse[start:end], np.arange(end - start))),
                                      shape=(len(groups), end - start))
            aggregate = group @ data[start:end]
            summary += aggregate.toarray() if sparse.issparse(aggregate) else aggregate
        if (summary < 0).any() or not np.isfinite(summary).all():
            raise ValueError(f"{path}: expected finite nonnegative atlas counts")
        summary = np.log1p(summary * (1e4 / summary.sum(1, keepdims=True).clip(1)))
        return genes, summary, {"file": str(path), "accession": info["accession"],
                                "donors": sorted(info["source_donors"]), "pseudobulks": len(groups)}
    finally:
        table.file.close()


def atlas_programs(atlases, panel, seed, device):
    from sklearn.utils.extmath import randomized_svd

    profiles = []
    for genes, values, _ in atlases:
        lookup = {name: i for i, name in enumerate(genes)}
        part = values[:, [lookup[g] for g in panel]].copy()
        # Remove state-average offsets within each reference. Each atlas contributes equal energy scale.
        profiles.append((part - part.mean(0)) / np.sqrt(len(part)))
    joined = np.concatenate(profiles).T
    size = min(12, *joined.shape)
    coordinates, singular, _ = randomized_svd(joined, size, random_state=seed, n_iter=5)
    scores = coordinates * singular
    scores /= scores.std(0).clip(1e-6) * np.sqrt(size)
    scores = np.column_stack((np.ones(len(panel)), np.clip(scores, -4, 4)))
    return torch.as_tensor(scores, dtype=torch.float32, device=device), joined.var(1)


def panel_counts(assay, panel):
    columns, available = assay_io.gene_positions(assay, panel)
    matrix = assay.counts[:, columns].toarray()
    return matrix, available


def panel_logcp(counts):
    return np.log1p(counts * (1e4 / counts.sum(-1, keepdims=True).clip(1)))


def opt_pairs(xy):
    near = knn(xy, 6)
    visited = np.zeros(len(xy), dtype=bool)
    pairs = []
    for i in np.lexsort((xy[:, 0], xy[:, 1])):
        if not visited[i]:
            j = next((j for j in near[i] if not visited[j]), None)
            if j is not None:
                pairs.append((i, j))
                visited[[i, j]] = True
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def odds_variances(counts, pairs):
    """Finite-population variance of two unbiased estimators of the same loss sum."""
    all_pairs = torch.triu_indices(counts.shape[1], counts.shape[1], 1).T
    variances = np.zeros(2)
    informative = 0
    for a, b in pairs[:8]:
        live, _ = obs.sample_informative_odds_tables(counts[a], counts[b],
                                                     max_tables=len(all_pairs))
        if not len(live):
            continue
        tables = counts[[a, b]][:, live].permute(1, 0, 2)
        # This audit enumerates exact NLLs at the fixed null odds, including zeros for degenerate tables.
        loss = obs.UnifiedObservationLoss.conditional_odds(tables, log_odds=torch.zeros(len(live))).nll
        informative += len(live)
        budget = min(12, len(all_pairs))
        size = len(all_pairs)
        mean = loss.sum() / size
        var = ((loss - mean).square().sum() + (size - len(live)) * mean.square()) / max(1, size - 1)
        variances[0] += float(size**2 * (1 - budget / size) * var / budget)
        if len(live) > budget:
            variances[1] += float(len(live)**2 * (1 - budget / len(live)) * loss.var() / budget)
    return variances, informative


def e3_common_panel(args, state):
    from threadpoolctl import threadpool_limits

    atlases = [atlas_pseudobulk(state.atlases[key], state.guided,
                               {s.patient for group in state.spots.values() for s in group})
               for key in ("wu2021", "ccrcc")]
    work = args.work_root / "dualfm_multiscale/assays/STNet"
    eligible = set.intersection(*(set(atlas[0]) for atlas in atlases))
    for slide in state.spots["STNet"]:
        with np.load(work / slide.name / "meta.npz", allow_pickle=False) as meta:
            eligible.intersection_update(meta["genes"].tolist())
    common = sorted(eligible)
    if len(common) < 6:
        raise ValueError("Insufficient common atlas and native STNet gene identifiers")
    # Rank using atlas expression only. The spatial caches supply only measured-feature identifiers.
    score = np.zeros(len(common))
    for genes, values, _ in atlases:
        lookup = {gene: i for i, gene in enumerate(genes)}
        score += values[:, [lookup[g] for g in common]].var(0)
    ranked = np.argsort(-score, kind="stable")[:250]
    panel = [common[i] for i in ranked]
    mask = np.ones(len(panel), dtype=bool)
    mask[np.random.default_rng(args.seed).choice(len(panel), round(.30 * len(panel)), replace=False)] = False
    with threadpool_limits(limits=1 if args.smoke_synthetic else 4):
        descriptors, _ = atlas_programs(atlases, panel, args.seed, state.device)
    return panel, mask, descriptors, {"atlases": [item[2] for item in atlases], "overlap": len(common)}


def e3_targets(slides, counts_seen, descriptor):
    return {s.name: descriptor.new_tensor(panel_logcp(counts_seen[s.name])) for s in slides}


def e3_rkhs_paths(fit, query, data, targets, descriptor, settings):
    projection = torch.linalg.solve(descriptor.T @ descriptor
                                    + DESCRIPTOR_RIDGE * torch.eye(descriptor.shape[1], device=descriptor.device,
                                                                   dtype=descriptor.dtype), descriptor.T)
    y_bar = descriptor.new_tensor(slide_weights(fit)) @ torch.stack([targets[s.name].mean(0) for s in fit])
    programs = {name: y @ projection.T for name, y in within_targets(fit, targets).items()}
    path, device = multiscale_path(fit, query, data, programs, settings)
    return y_bar @ projection.T, path, projection, device


def query_e3_program(within, intercept, descriptor):
    # Fixed-width contractions preserve existing columns even when descriptors are appended.
    score = pg.alpha_balanced_field._gene_scores
    return score(within, descriptor) + score(intercept, descriptor)


def shuffled_e3_descriptors(descriptor, seen, seed):
    held = np.flatnonzero(~seen)
    order = np.random.default_rng(seed).permutation(held)
    shuffled = descriptor.clone()
    shuffled[held] = descriptor[order]
    return shuffled, order.tolist()


def tune_e3_rkhs(args, fit, counts_seen, optical, means, descriptor):
    penalties = SMOKE_DUAL_GRID if args.smoke_synthetic else DUAL_GRID
    betas = SMOKE_BETA_GRID if args.smoke_synthetic else BETA_GRID
    settings = [(alpha, *pair) for pair, alpha in product(betas, penalties)]
    scores = defaultdict(list)
    for train, valid in inner_spot_splits(fit, args.seed):
        data = source_graphs(train, valid, optical, means)
        targets = e3_targets([*train, *valid], counts_seen, descriptor)
        intercept, path, _, _ = e3_rkhs_paths(train, valid, data, targets, descriptor, settings)
        for setting, predictions in path.items():
            donors = defaultdict(list)
            for s in valid:
                pred = query_e3_program(predictions[s.name], intercept, descriptor)
                donors[s.patient].append(float((pred - targets[s.name]).square().mean()))
            scores[setting].extend(float(np.mean(values)) for values in donors.values())
    field = [{"alpha": alpha, "beta_low": low, "beta_high": high, "descriptor_ridge": DESCRIPTOR_RIDGE,
              "seen_mse": float(np.mean(values))} for (alpha, low, high), values in scores.items()]
    trace = {E3_LINEAR: [row for row in field if row["beta_low"] == row["beta_high"] == 0.], E3_FIELD: field}
    return {arm: min(rows, key=lambda row: row["seen_mse"]) for arm, rows in trace.items()}, trace


def e3_fit(args, fit, xs, weights, u, targets, projection):
    x = torch.cat([xs[s.name] for s in fit])
    device = x.device
    y = torch.cat([targets[s.name] for s in fit])
    linear = ridge_fit(x, y @ projection.T, weights)
    dim = u.shape[1]
    alpha = pg.alpha_balanced_field
    fixed = alpha.ConservativeGeneAllocationField(x.shape[1], x.shape[1], dim).to(device)
    nonlinear = alpha.ConservativeGeneAllocationField(x.shape[1], x.shape[1], dim,
                                                      query_scorer=pg.NonlinearGeneQueryScorer(dim, 16)).to(device)
    with torch.no_grad():
        fixed.child_program.weight.copy_(linear[1].T)
        nonlinear.child_program.weight.copy_(linear[1].T)
    optimizer = torch.optim.AdamW(nonlinear.parameters(), lr=.003)
    rng = np.random.default_rng(args.seed)
    by_donor = defaultdict(list)
    for s in fit:
        by_donor[s.patient].append(s.name)
    steps = 1 if args.smoke_synthetic else 12
    for _ in range(steps):
        selected = [rng.choice(by_donor[d]) for d in sorted(by_donor)]
        sampled = [(n, rng.integers(len(xs[n]), size=16)) for n in selected]
        batch = torch.cat([xs[n][idx] for n, idx in sampled])
        truth = torch.cat([targets[n][idx] for n, idx in sampled])
        learned = nonlinear.query_scorer(nonlinear.child_program(batch), u)
        optimizer.zero_grad(set_to_none=True)
        (learned - truth).square().mean().backward()
        optimizer.step()
    return SimpleNamespace(linear=linear, fixed=fixed.eval(), nonlinear=nonlinear.eval())


def e3_sampling_audit(fit, counts_seen):
    for s in fit:
        counts = torch.as_tensor(counts_seen[s.name], dtype=torch.int64)
        variances, table_count = odds_variances(counts, opt_pairs(s.physical))
        if table_count:
            uniform, informative = map(float, variances)
            if informative > uniform + 1e-12:
                raise FloatingPointError("E3 informative-table variance exceeds uniform variance")
            return {"arm": E3_FIELD, "informative_population": table_count,
                    "uniform_estimator_variance": uniform, "informative_estimator_variance": informative,
                    "variance_reduction_factor": uniform / informative if informative else None,
                    "informative_estimator_zero_variance": informative == 0.}
    raise ValueError("No informative source E3 odds tables")


def e3_allocate(field, base, x, pairs, u, anchors):
    masses = base.clamp(-8, 10).double().exp()
    result = masses.clone()
    for rows in np.array_split(pairs, max(1, (len(pairs) + 63) // 64)):
        if not len(rows):
            continue
        children = x[rows]
        root = masses[rows].sum(1)
        area = root.new_ones((len(rows), 2))
        support = torch.ones(len(rows), dtype=torch.bool, device=x.device)
        predicted = field.allocate_children(root, children, area, u, anchors, support)
        result[rows] = predicted
    return result.log()


def e3_predict(fitted, s, x, ridge, field, intercept, u, shuffled, seen):
    alpha = pg.alpha_balanced_field
    device = x.device
    anchors = torch.as_tensor(seen, device=device, dtype=torch.bool)
    pairs = opt_pairs(s.physical)
    with torch.no_grad():
        allocation_base = alpha._gene_scores(ridge_predict(fitted.linear, x), u)
        original = query_e3_program(field, intercept, u)
        scores = {E3_LINEAR: query_e3_program(ridge, intercept, u), "Alpha_v1_Bilinear":
                  e3_allocate(fitted.fixed, allocation_base, x, pairs, u, anchors),
                  "Alpha_v1_Nonlinear": e3_allocate(fitted.nonlinear, allocation_base, x, pairs, u, anchors),
                  E3_FIELD: original, E3_SHUFFLED: query_e3_program(field, intercept, shuffled)}
        extra = torch.sin(torch.arange(50 * u.shape[1], dtype=u.dtype, device=device)).reshape(50, -1)
        inserted = query_e3_program(field, intercept, torch.cat((u, extra)))
        insertion = float((inserted[:, :len(u)] - original).abs().max())
        if not len(pairs):
            raise ValueError(f"{s.name}: insertion and cross-ratio audit needs siblings")
        matrix = original[pairs[:8]].double().exp()
        probe = torch.logspace(0, np.log10(20.), len(u), device=device, dtype=torch.float64)
        depth = matrix.new_tensor([1., 10.])[None, :, None]
        ratio = alpha.sibling_cross_ratio(matrix)
        probe_delta, depth_delta, delta = (float((ratio - alpha.sibling_cross_ratio(shifted)).abs().max())
                                           for shifted in (matrix * probe, matrix * depth, matrix * probe * depth))
        if insertion != 0. or max(delta, probe_delta, depth_delta) >= 1e-12:
            raise FloatingPointError(f"E3 invariance failure: insertion={insertion}, cross-ratio={delta}, "
                                     f"probe={probe_delta}, depth={depth_delta}")
        certificate = {"arm": E3_FIELD, "e3_insertion_max_delta": insertion, "cross_ratio_max_delta": delta,
                       "probe_cross_ratio_max_delta": probe_delta, "depth_cross_ratio_max_delta": depth_delta,
                       "insertion_genes": 50, "probe_fold": 20., "depth_fold": 10.}
    return {arm: value.cpu().numpy() for arm, value in scores.items()}, certificate


def shifted_counts(counts, seed):
    rng = np.random.default_rng(seed)
    p = np.geomspace(1., 20., counts.shape[1])[rng.permutation(counts.shape[1])]
    d = np.geomspace(1., 10., len(counts))[rng.permutation(len(counts))]
    result = rng.poisson(counts * p * d[:, None])
    nonzero = np.flatnonzero(result)
    keep = min(len(nonzero), int(.16 * result.size))
    result.ravel()[rng.permutation(nonzero)[keep:]] = 0
    return result


def e3_score(args, state, s, panel, seen, raw, optical, rng_seed):
    assay = spot_assay(args, state, s)
    counts, available = panel_counts(assay, panel)
    held = ~seen[available]
    if not held.any():
        raise ValueError(f"{s.name}: no measured held E3 genes")
    rows = {}
    for label, target in (("native", counts), ("shifted", shifted_counts(counts, rng_seed))):
        anchor_depth = target[:, ~held].sum(1)
        valid = anchor_depth > 0
        if valid.sum() < 2:
            raise ValueError(f"{s.name}: fewer than two scored libraries for {label}")
        graph = metrics.physical_edges(knn(s.xy[valid], 6), optical[s.name][1][valid])
        truth = np.log1p(target[valid][:, held] * (1e4 / anchor_depth[valid, None]))
        selected = np.asarray(panel)[available][held]
        predictions, gene_metrics = {}, {}
        for arm, values in raw.items():
            predictions[arm], gene_metrics[arm] = spot_scores(
                values[valid][:, available][:, held], truth, graph,
                np.zeros(len(selected)), np.full(len(selected), np.log1p(1e4)),
                np.ones(len(selected), dtype=bool), args.seed, domains=False)
        rows[label] = {"slide": s.name, "patient": s.patient, "scores": predictions,
                       "genes": selected.tolist(), "by_gene": gene_metrics,
                       "zero_fraction": float(np.mean(target == 0)),
                       "scored_spots": int(valid.sum()),
                       "target_anchor_library_quantiles": np.quantile(anchor_depth, [0, .5, .99, 1]).tolist()}
    return rows


def e3_cross_organ(args, state, optical):
    panel, seen, descriptor, reference = e3_common_panel(args, state)
    shuffled, descriptor_order = shuffled_e3_descriptors(descriptor, seen, args.seed)
    result = {"panel": panel, "seen_genes": np.asarray(panel)[seen].tolist(),
              "held_genes": np.asarray(panel)[~seen].tolist(), "reference": reference,
              "descriptor_control": {"arm": E3_SHUFFLED, "seed": args.seed,
                                     "source_panel_indices": descriptor_order},
              "partitions": {}, "errors": {}}
    pooled = defaultdict(list)
    seen_panel = np.asarray(panel)[seen]
    seen_cache = {}
    means = spot_feature_means([s for group in state.spots.values() for s in group], optical, state.device)
    for idx, (name, fit, groups, _, _) in enumerate(state.plans[0]):
        print(f"e3_cross_organ {name}", flush=True)
        query = [s for group in groups.values() for s in group]
        for s in fit:
            if s.name not in seen_cache:
                values, available = panel_counts(spot_assay(args, state, s), seen_panel)
                if not available.all():
                    raise ValueError(f"{s.name}: missing source E3 anchor")
                seen_cache[s.name] = values
        source_seen = {s.name: seen_cache[s.name] for s in fit}
        u_seen = descriptor[seen]
        best, tuning = tune_e3_rkhs(args, fit, source_seen, optical, means, u_seen)
        data = source_graphs(fit, query, optical, means)
        targets = e3_targets(fit, source_seen, u_seen)
        ridge, field = best[E3_LINEAR], best[E3_FIELD]
        ridge_key = (ridge["alpha"], 0., 0.)
        field_key = (field["alpha"], field["beta_low"], field["beta_high"])
        intercept, path, projection, gram_device = e3_rkhs_paths(
            fit, query, data, targets, u_seen, (ridge_key, field_key))
        audit = e3_sampling_audit(fit, source_seen)
        xs, weights = spot_pca(fit, query, data, seed=args.seed)
        model = e3_fit(args, fit, xs, weights, u_seen, targets, projection)
        partition = {"sampling": audit, "fit_patients": sorted({s.patient for s in fit}),
                     "selected": best, "inner_cv": tuning, "cohorts": {},
                     "feature_width": len(data.scale), "gram_device": gram_device}
        for cohort, slides in groups.items():
            try:
                estimates, certificates = {}, []
                for s in slides:
                    estimates[s.name], invariant = e3_predict(
                        model, s, xs[s.name], path[ridge_key][s.name], path[field_key][s.name],
                        intercept, descriptor, shuffled, seen)
                    certificates.append(invariant)
                certificate = {**certificates[0], "audited_slides": len(certificates)}
                for key in ("e3_insertion_max_delta", "cross_ratio_max_delta",
                            "probe_cross_ratio_max_delta", "depth_cross_ratio_max_delta"):
                    certificate[key] = max(row[key] for row in certificates)
                rows = defaultdict(list)
                for i, s in enumerate(slides):
                    for condition, row in e3_score(args, state, s, panel, seen, estimates[s.name],
                                                    optical, args.seed + 100 * idx + i).items():
                        rows[condition].append(row)
                for condition, values in rows.items():
                    pooled[cohort, condition].extend(values)
                partition["cohorts"][cohort] = {"invariants": certificate, "conditions": dict(rows),
                                                "query_patients": sorted({s.patient for s in slides})}
            except Exception as exc:
                result["errors"][f"{name}/{cohort}"] = f"{type(exc).__name__}: {exc}"
        result["partitions"][name] = partition
    result["cohorts"] = {}
    for (cohort, condition), values in pooled.items():
        summary = macro(values)
        summary["paired_stats"] = paired_tables(args, summary["patients"], E3_FIELD,
                                                (E3_LINEAR, "Alpha_v1_Nonlinear", E3_SHUFFLED),
                                                E3_PAIRED_METRICS, {"total_mse"})
        result["cohorts"].setdefault(cohort, {})[condition] = summary
    return result


def grid_key(grid):
    grid = np.asarray(grid, dtype=np.int64)
    if grid.size and ((grid < 0).any() or (grid >= 2**31).any()):
        raise ValueError("Assay row/column values must be nonnegative 31-bit integers")
    return (grid[:, 0] << 32) | grid[:, 1]


def grid_join(haystack, needles):
    keys = grid_key(haystack)
    order = np.argsort(keys)
    padded = np.r_[keys[order], np.iinfo(np.int64).max]
    wanted = grid_key(needles)
    index = np.searchsorted(padded, wanted)
    return np.where(padded[index] == wanted, np.r_[order, -1][index], -1)


def native_index(item, crosswalk):
    """Native barcode order and physical footprint for each raw matrix row."""
    if item.family == "hd":
        from virtualst.data.dualfm_highres import read_hd

        matrix, positions = item.raw
        pitch = item.info["native_input_bin_um"]
        native, _ = read_hd(matrix, positions, pitch)
        indices = grid_join(item.grid, native // (16 // pitch))
        visits = np.bincount(indices[indices >= 0], minlength=len(item.grid))
        if not (visits == (16 // pitch) ** 2).all():
            raise ValueError(f"{item.name}: incomplete or duplicate raw HD bins in a cached footprint")
    else:
        import pandas as pd
        import shapely

        matrix = item.raw / "cell_feature_matrix.h5"
        with h5py.File(matrix) as handle:
            barcodes = handle["matrix/barcodes"][:].astype(str)
        cells = pd.read_parquet(item.raw / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
        cells["cell_id"] = cells["cell_id"].astype(str)
        if not cells["cell_id"].is_unique:
            raise ValueError(f"{item.name}: duplicate Xenium cell_id values")
        xy = cells.set_index("cell_id").loc[barcodes].to_numpy()
        origin = np.asarray(item.info["origin_xy_um"])
        native = np.floor((xy - origin) / item.info["footprint_um"]).astype(np.int64)[:, ::-1]
        indices = grid_join(item.grid, native)
        vertices = pd.read_parquet(item.raw / "cell_boundaries.parquet",
                                   columns=["cell_id", "vertex_x", "vertex_y"])
        eligible = np.where(indices >= 0)[0]
        as_barcode = pd.Series(eligible, index=barcodes[eligible])
        joined = vertices["cell_id"].astype(str).map(as_barcode)
        usable = joined.notna().to_numpy()
        row = joined[usable].to_numpy(dtype=np.int64)
        _, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        good = counts[inverse] >= 3
        row = row[good]
        unique, inv = np.unique(row, return_inverse=True)
        if not len(unique):
            raise ValueError(f"{item.name}: no matched Xenium polygons")
        order = np.argsort(inv, kind="stable")
        points = vertices.loc[usable, ["vertex_x", "vertex_y"]].to_numpy()[good][order]
        polygons = shapely.polygons(shapely.linearrings(points, indices=inv[order]))
        good = shapely.is_valid(polygons) & (shapely.area(polygons) > 0)
        keep = np.zeros(len(indices), dtype=bool)
        keep[unique[good]] = True
        indices[~keep] = -1
    with h5py.File(matrix) as handle:
        features = handle["matrix/features"]
        ids, labels = (features[key][:].astype(str) for key in ("id", "name"))
        genes = np.asarray([g.split(".")[0] if g.startswith("ENSG") else crosswalk.get(label, "")
                            for g, label in zip(ids, labels)])
        genes[features["feature_type"][:].astype(str) != "Gene Expression"] = ""
    measured = genes[genes != ""]
    if len(set(measured)) != len(measured):
        raise ValueError(f"{matrix}: ambiguous stable Ensembl columns")
    return SimpleNamespace(matrix=matrix, indices=indices, genes=genes)


def native_panel_counts(native, panel, footprint_to_output, n_output):
    """Stream 10x CSC barcode ranges. Accumulate only selected genes and output rows."""
    lookup = {gene: i for i, gene in enumerate(panel)}
    to_column = np.asarray([lookup.get(gene, -1) for gene in native.genes])
    available = np.isin(panel, native.genes)
    counts = np.zeros((n_output, len(panel)), dtype=np.int64)
    mapped = np.full(len(native.indices), -1, dtype=np.int64)
    valid = native.indices >= 0
    mapped[valid] = footprint_to_output[native.indices[valid]]
    with h5py.File(native.matrix) as handle:
        mat = handle["matrix"]
        indptr = mat["indptr"][:].astype(np.int64)
        for start in range(0, len(mapped), 4096):
            end = min(start + 4096, len(mapped))
            if not (mapped[start:end] >= 0).any():
                continue
            first, last = indptr[start], indptr[end]
            gene = to_column[mat["indices"][first:last]]
            row = np.repeat(mapped[start:end], np.diff(indptr[start:end + 1]))
            include = (gene >= 0) & (row >= 0)
            values = mat["data"][first:last][include]
            if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
                raise ValueError(f"{native.matrix}: native counts must be finite nonnegative integers")
            # Multiple raw bins and/or cells can contribute to the same optical child.
            np.add.at(counts, (row[include], gene[include]), values.astype(np.int64))
    return counts, available


def groups_on_grid(grid, side=4, *, complete):
    """Return parents bucketed by occupied child count, ordered by lattice coordinates."""
    roots, inverse, sizes = np.unique(grid // side, axis=0, return_inverse=True, return_counts=True)
    ordered = np.lexsort((grid[:, 1], grid[:, 0], inverse))
    offsets = np.r_[0, np.cumsum(sizes)]
    buckets = {}
    for n in sorted(set(sizes)):
        if (complete and n != side**2) or (not complete and n < 2):
            continue
        live = np.flatnonzero(sizes == n)
        buckets[int(n)] = (roots[live], ordered[offsets[live, None] + np.arange(n)])
    if not buckets:
        raise ValueError(f"No admissible {side}x{side} parent blocks")
    return buckets


def highres_features(item, device):
    with (open_mmap(item.path / "midnight_cls.npy") as midnight_cls,
          open_mmap(item.path / "midnight_tokens.npy") as midnight_tokens,
          open_mmap(item.path / "phikon_cls.npy") as phikon_cls,
          open_mmap(item.path / "phikon_tokens.npy") as phikon_tokens):
        caches = ((midnight_cls, midnight_tokens), (phikon_cls, phikon_tokens))
        width = sum(cls.shape[-1] + 2 * tokens.shape[-1] for cls, tokens in caches)
        joined = torch.empty((len(midnight_cls), width), dtype=torch.float32, device=device)
        offset = 0
        for cls, tokens in caches:
            end_col = offset + cls.shape[-1] + 2 * tokens.shape[-1]
            for start in range(0, len(cls), 256):
                end = min(len(cls), start + 256)
                patch = np.asarray(tokens[start:end], dtype=np.float32).reshape(end - start, -1, tokens.shape[-1])
                features = np.column_stack((cls[start:end], patch.mean(1), patch.std(1)))
                if not np.isfinite(features).all():
                    raise ValueError(f"{item.name}: nonfinite high-resolution optical features")
                joined[start:end, offset:end_col].copy_(torch.from_numpy(features))
            offset = end_col
    return joined


def fit_validation_masks(roots, rng, *, spatial_blocks):
    outer = roots // 4 if spatial_blocks else roots
    blocks, indices = np.unique(outer, axis=0, return_inverse=True)
    if len(blocks) < 2:
        raise ValueError("Source section has fewer than two eligible spatial validation blocks")
    val = rng.choice(len(blocks), max(1, len(blocks) // 5), replace=False)
    return ~np.isin(indices, val)


def highres_panel(args, atlas, native, mapping, n_outputs, eligible_rows):
    genes, profiles, _ = atlas
    eligible = np.where(np.isin(genes, native.genes))[0]
    if len(eligible) < 4:
        raise ValueError("Insufficient source assay and atlas gene overlap")
    order = eligible[np.argsort(-profiles[:, eligible].var(0), kind="stable")[:96]]
    candidates = genes[order].tolist()
    counts, _ = native_panel_counts(native, candidates, mapping, n_outputs)
    source = counts[eligible_rows]
    quality = np.log1p(source).var(0)
    supported = np.argsort(-quality, kind="stable")
    selected = supported[quality[supported] > 0][:32]
    if len(selected) < 4:
        raise ValueError("Fewer than four source-variable high-resolution genes")
    return [candidates[j] for j in selected], counts[:, selected]


def capped(rows, limit, rng):
    if 0 < limit < len(rows):
        return np.sort(rng.choice(rows, limit, replace=False))
    return rows


def allocation_models(width, genes, descriptor, device, *, xenium):
    alpha = pg.alpha_balanced_field
    d = descriptor.shape[1]
    candidate = pg.BalancedAllocationField(width, width, d, hidden_dim=64, learn_budgets=True,
                                           seen_genes=genes, row_relaxation=TRAIN_RELAXATION,
                                           query_scorer=pg.ResidualGeneQueryScorer(d, 16, canonicalize=True))
    models = {ALLOCATION_FIELD: candidate.to(device),
              ("Alpha_v1" if xenium else "Alpha_v1_FixedBudget"):
              alpha.ConservativeGeneAllocationField(width, width, d).to(device)}
    for name in ("DirectChildMLP", "UnbalancedDirectSoftmax"):
        models[name] = torch.nn.Sequential(torch.nn.Linear(width, 64), torch.nn.GELU(),
                                           torch.nn.Linear(64, genes)).to(device)
    return models


def root_mass(root, x):
    return torch.expm1(ridge_predict(root, x.mean(1)).double().clamp(.0001, 14.))


def optical_prior(root, x):
    raw = ridge_predict(root, x).double()
    return (raw - raw.mean(dim=1, keepdim=True)).clamp(-2., 2.)


def highres_inputs(root, x, u, use_optical_prior):
    area = x.new_ones(x.shape[:2], dtype=torch.float64)
    mass = root_mass(root, x)
    anchors = torch.ones(len(u), dtype=torch.bool, device=x.device)
    supported = torch.ones(len(x), dtype=torch.bool, device=x.device)
    local = optical_prior(root, x) if use_optical_prior else None
    seen_index = torch.arange(len(u), device=x.device)
    return mass, area, anchors, supported, local, seen_index


def highres_predictions(models, root, x, u, temperature=1., row_relaxation=None, *, use_optical_prior=False):
    mass, area, anchors, supported, local, seen_index = highres_inputs(root, x, u, use_optical_prior)
    estimates = {"Uniform_Split": mass[:, None].expand(-1, x.shape[1], -1) / x.shape[1]}
    for name, model in models.items():
        if name == ALLOCATION_FIELD:
            estimates[name] = model(mass, x, area, u, anchors, supported, local_prior_logits=local,
                                    row_relaxation=row_relaxation, temperature=temperature,
                                    seen_gene_index=seen_index)
        elif name.startswith("Alpha_v1"):
            estimates[name] = model.allocate_children(mass, x, area, u, anchors, supported)
        else:
            raw = model(x).double()
            logits = (torch.expm1(raw.clamp(0., 14.)) + .0001).log() if name == "DirectChildMLP" else raw
            estimates[name] = mass[:, None] * logits.softmax(dim=1)
    return estimates, mass, local


def allocation_fit(args, root, u, groups, mean, scale, *, xenium, use_optical_prior=False):
    """Train on source groups and calibrate on spatially separate source parents."""
    x0 = groups[0][0]
    models = allocation_models(x0.shape[-1], len(u), u, x0.device, xenium=xenium)
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
                  for name, model in models.items()}
    epochs = 1 if args.smoke_synthetic else 6
    rng = np.random.default_rng(args.seed)
    for _ in range(epochs):
        for x, children, y, fit in groups:
            for ids in np.array_split(rng.permutation(np.flatnonzero(fit)), max(1, (fit.sum() + 63) // 64)):
                if not len(ids):
                    continue
                bx, counts = (x[children[ids]] - mean) / scale, y[ids]
                predictions, _, prior = highres_predictions(models, root, bx, u,
                                                            use_optical_prior=use_optical_prior)
                for name, model in models.items():
                    if name == "DirectChildMLP":
                        loss = (model(bx) - counts.log1p()).square().mean()
                    else:
                        probability = predictions[name] / predictions[name].sum(dim=1, keepdim=True)
                        loss = -(counts * probability.log()).sum() / counts.sum().clamp_min(1)
                    if name == ALLOCATION_FIELD and prior is not None:
                        loss = loss + .005 * pg.budget_kl_penalty(
                            model.budget_head(bx).squeeze(-1), pg.prior_child_area_from_logits(prior))
                    optimizer = optimizers[name]
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
    candidate = models[ALLOCATION_FIELD]
    temperatures = (0., .5, 1.) if args.smoke_synthetic else (0., .25, .5, .75, 1.)
    relaxations = (0., .5, 1.) if args.smoke_synthetic else (0., .25, .5, 1.)
    temperature, relaxation, nll, n_val = calibrate_highres(
        candidate, root, u, groups, mean, scale, use_optical_prior, temperatures, relaxations)
    return models, {"temperature": temperature, "row_relaxation": relaxation, "source_validation_nll": nll,
                    "source_validation_parents": n_val, "training_epochs": epochs,
                    "uses_optical_prior": use_optical_prior}


def calibrate_highres(candidate, root, u, groups, mean, scale, use_optical_prior, temperatures, relaxations):
    # The validation set needs only counts, fitted logits, budgets and parent masses.
    # Pool variable-size Xenium sibling sets using the calibrator's child support mask.
    max_children = max(children.shape[1] for _, children, _, _ in groups)
    batches = []
    with torch.no_grad():
        for x, children, y, fit in groups:
            for rows in np.array_split(np.flatnonzero(~fit), max(1, ((~fit).sum() + 63) // 64)):
                if not len(rows):
                    continue
                bx = (x[children[rows]] - mean) / scale
                mass, area, anchors, _, local, seen_index = highres_inputs(root, bx, u, use_optical_prior)
                logits = candidate.compute_raw_logits(bx, u, anchors, local_prior_logits=local,
                                                      seen_gene_index=seen_index)
                area = area * candidate.budget_head(bx).squeeze(-1).double().exp()
                pad = max_children - bx.shape[1]
                active = torch.arange(max_children, device=u.device) < bx.shape[1]
                batches.append((F.pad(y[rows], (0, 0, 0, pad)), mass, F.pad(logits, (0, 0, 0, pad)),
                                F.pad(area, (0, pad), value=1.), active[None, :, None].expand(len(rows), -1, -1)))
    if not batches:
        raise ValueError("No independent source child targets for allocation calibration")
    counts, masses, logits, areas, support = (torch.cat(parts) for parts in zip(*batches))
    del batches
    temperature, relaxation, nll = pg.alpha_balanced_field.calibrate_allocation_hyperparams(
        counts, masses, logits, areas, anchors, temp_grid=temperatures, relaxation_grid=relaxations,
        active_mask=None if bool(support.all()) else support, scale_area_with_temp=True)
    return temperature, relaxation, nll, len(counts)


def pool_highres(optical, children):
    pooled = optical.new_empty((len(children), optical.shape[1]))
    for start in range(0, len(children), 256):
        rows = children[start:start + 256]
        pooled[start:start + len(rows)] = optical[rows].mean(1)
    return pooled


def fit_parent_ridge(args, pixels, counts, fit_ids, val_ids):
    x = pixels[fit_ids]
    mean, scale = x.mean(0), x.std(0, correction=0).clamp_min_(1e-5)
    x.sub_(mean).div_(scale)
    valid = (pixels[val_ids] - mean) / scale
    targets = counts.log1p()
    weights = x.new_ones((len(fit_ids), 1))
    grid = (10., 100.) if args.smoke_synthetic else RIDGE_GRID
    candidates = [(float((ridge_predict(model, valid) - targets[val_ids]).square().mean()), penalty, model)
                  for penalty, model in ridge_path(x, targets[fit_ids], weights, grid)]
    mse, penalty, root = min(candidates, key=lambda row: row[0])
    return root, mean, scale, {"ridge_penalty": penalty, "ridge_source_validation_mse": mse}


def hd_source(args, state, source, optical, atlas):
    rng = np.random.default_rng(args.seed)
    roots, children = groups_on_grid(source.grid, complete=True)[16]
    mega, coarse_children = groups_on_grid(roots, complete=True)[16]
    # Split source 256 µm lattice blocks before gene ranking, normalization or calibration.
    use_mega = fit_validation_masks(mega, rng, spatial_blocks=False)
    mpi = grid_join(mega, roots // 4)
    fitting = np.zeros(len(roots), dtype=bool)
    fitting[mpi >= 0] = use_mega[mpi[mpi >= 0]]
    # Incomplete macro-block neighborhoods can train the root without entering clean validation blocks.
    fitting[mpi < 0] = True
    mapping = np.full(len(source.grid), -1)
    mapping[children] = np.arange(len(roots))[:, None]
    native = native_index(source, state.crosswalk)
    panel, coarse_counts = highres_panel(args, atlas, native, mapping, len(roots), fitting)
    parent_pixels = pool_highres(optical, children)
    fit_ids = capped(np.flatnonzero(fitting), args.max_hd_parents, rng)
    val_ids = capped(np.flatnonzero(~fitting), args.max_hd_parents, rng)
    device = optical.device
    coarse_counts = torch.as_tensor(coarse_counts, device=device, dtype=torch.float32)
    root, mean, scale, root_record = fit_parent_ridge(args, parent_pixels, coarse_counts, fit_ids, val_ids)
    u, _ = atlas_programs([atlas], panel, args.seed, device)
    mega_ids = np.r_[capped(np.flatnonzero(use_mega), args.max_hd_parents, rng),
                     capped(np.flatnonzero(~use_mega), args.max_hd_parents, rng)]
    coarse = coarse_children[mega_ids]
    print("highres_p1 fitting HD Regime A from aggregated 64 µm labels", flush=True)
    models_a, record_a = allocation_fit(
        args, root, u, [(parent_pixels, coarse, coarse_counts[coarse], use_mega[mega_ids])],
        mean, scale, xenium=False, use_optical_prior=True)

    # Open the 16 µm output array after the Regime A models and calibration are frozen.
    adopted = np.r_[fit_ids, val_ids]
    fine_mapping = np.full(len(source.grid), -1)
    fine_mapping[children[adopted].flatten()] = np.arange(children[adopted].size)
    fine_counts, _ = native_panel_counts(native, panel, fine_mapping, children[adopted].size)
    y = torch.as_tensor(fine_counts.reshape(len(adopted), 16, -1), device=device, dtype=torch.float32)
    print("highres_p1 fitting HD Regime B from Oliveira P1 16 µm labels", flush=True)
    models_b, record_b = allocation_fit(args, root, u,
        [(optical, children[adopted], y, fitting[adopted])], mean, scale, xenium=False)
    return (panel, root, u, mean, scale), {"Regime_A": (models_a, record_a), "Regime_B": (models_b, record_b)}, {
        "source": source.name, "fit_donor": source.donor, "fit_donors": 1, "atlas": atlas[2],
        **root_record,
        "coarse_fit_parents": int(use_mega[mega_ids].sum()), "fine_fit_parents": len(fit_ids),
        "source_16um_counts": {"shape": y.shape, "zero_fraction": float((y == 0).float().mean()),
                                "library_quantiles": np.quantile(fine_counts.sum(1), [0, .5, .99, 1]).tolist()},
        "Regime_A": record_a, "Regime_B": record_b,
    }


def xenium_source(args, state, source, optical, atlas):
    buckets = groups_on_grid(source.grid, complete=False)
    roots = np.concatenate([parent for parent, _ in buckets.values()])
    fitting = fit_validation_masks(roots, np.random.default_rng(args.seed), spatial_blocks=True)
    mapping = np.full(len(source.grid), -1)
    fitting_tiles = np.zeros(len(source.grid), dtype=bool)
    offset = 0
    for root_grid, child in buckets.values():
        mapping[child] = np.arange(offset, offset + len(root_grid))[:, None]
        fitting_tiles[child[fitting[offset:offset + len(root_grid)]]] = True
        offset += len(root_grid)
    native = native_index(source, state.crosswalk)
    panel, parent_y = highres_panel(args, atlas, native, mapping, len(roots), fitting)
    device = optical.device
    features = torch.cat([pool_highres(optical, child) for _, child in buckets.values()])
    parent_y = torch.as_tensor(parent_y, device=device, dtype=torch.float32)
    root, mean, scale, root_record = fit_parent_ridge(
        args, features, parent_y, np.flatnonzero(fitting), np.flatnonzero(~fitting))
    del features
    fine_y, _ = native_panel_counts(native, panel, np.arange(len(source.grid)), len(source.grid))
    u, _ = atlas_programs([atlas], panel, args.seed, device)
    groups, offset = [], 0
    for _, child in buckets.values():
        groups.append((optical, child, torch.as_tensor(fine_y[child], device=device, dtype=torch.float32),
                       fitting[offset:offset + len(child)]))
        offset += len(child)
    models, calibration = allocation_fit(args, root, u, groups, mean, scale, xenium=True)
    record = {**calibration, **root_record}
    record.update(source=source.name, fit_donor=source.donor, fit_donors=1, atlas=atlas[2],
                  fit_parents=int(fitting.sum()), source_assayed_tiles=int(fitting_tiles.sum()),
                  source_zero_fraction=float(np.mean(fine_y[fitting_tiles] == 0)))
    return (panel, root, u, mean, scale), {"Xenium": (models, calibration)}, record


class ParentScores:
    def __init__(self, n_blocks):
        self.sums = defaultdict(float)
        self.weights = defaultdict(int)
        self.block_sums = {name: np.zeros(n_blocks) for name in HIGHRES_PAIRED_METRICS}
        self.block_weights = {name: np.zeros(n_blocks, dtype=np.int64) for name in HIGHRES_PAIRED_METRICS}
        self.conservation = 0.
        self.parent_pred, self.parent_target = [], []

    def add(self, name, values, mask, blocks):
        self.sums[name] += float(values[mask].sum())
        self.weights[name] += int(np.count_nonzero(mask))
        if name in self.block_sums:
            axes = tuple(range(1, mask.ndim))
            np.add.at(self.block_sums[name], blocks, np.where(mask, values, 0).sum(axis=axes))
            np.add.at(self.block_weights[name], blocks, mask.sum(axis=axes))

    def update(self, pred, truth, root, available, coords, blocks):
        self.conservation = max(self.conservation, float(np.abs(pred.sum(1) - root).max()))
        pred, truth, root = pred[:, :, available], truth[:, :, available], root[:, available]
        totals = truth.sum(1)
        valid = totals > 0
        p = pred / root[:, None, :]
        q = truth / totals[:, None, :].clip(1)
        shape = p.shape
        variable = valid & (q.var(1) > 1e-15)
        self.add("Within_PCC", metrics.corr(p, q, axis=1), variable, blocks)
        self.add("SVR", np.divide(p.var(1), q.var(1), out=np.zeros_like(totals, dtype=float), where=variable),
                 variable, blocks)
        real_direction = np.sign(q - 1 / shape[1])
        self.add("Polarity", (np.sign(p - 1 / shape[1]) == real_direction),
                 valid[:, None, :] & (real_direction != 0), blocks)
        from scipy.special import gammaln
        nll = -(truth * np.log(p.clip(np.finfo(float).tiny))).sum(1)
        nll += gammaln(truth + 1).sum(1) - gammaln(totals + 1)
        self.add("Multinomial_NLL", nll, valid, blocks)
        # Two-hop physical 6-NN windows within each complete or occupied neighborhood.
        d2 = np.square(coords[:, :, None] - coords[:, None, :]).sum(-1)
        adj = np.zeros(d2.shape, dtype=bool)
        np.put_along_axis(adj, np.argsort(d2, axis=-1, kind="stable")[:, :, :min(7, shape[1])], True, axis=-1)
        adj |= adj.transpose(0, 2, 1)
        windows = (adj.astype(np.uint8) @ adj.astype(np.uint8)) > 0
        windows = windows / windows.sum(2, keepdims=True)
        mx, my = windows @ p, windows @ q
        vx = np.maximum(windows @ p**2 - mx**2, 0)
        vy = np.maximum(windows @ q**2 - my**2, 0)
        covariance = windows @ (p * q) - mx * my
        ssim = ((2 * mx * my + .0001) / (mx**2 + my**2 + .0001)
                * (2 * covariance + .0009) / (vx + vy + .0009)).mean(1)
        self.add("Graph_SSIM", ssim, valid, blocks)
        self.parent_pred.append(np.log1p(root))
        self.parent_target.append(np.log1p(totals))

    def summarize(self):
        pred, truth = np.concatenate(self.parent_pred), np.concatenate(self.parent_target)
        variable = truth.var(0) > 1e-15
        r = metrics.corr(pred, truth)
        scores = {name: self.sums[name] / count if count else None for name, count in self.weights.items()}
        scores.update(Parent_MSE=float(np.mean((pred - truth)**2)),
                      Parent_PCC=float(r[variable].mean()) if variable.any() else None,
                      Max_Conservation_Err=self.conservation)
        if self.conservation >= 1e-5:
            raise FloatingPointError(f"Parent mass conservation failed: {self.conservation}")
        return scores, {"parent_pcc": [float(v) if ok else None for v, ok in zip(r, variable)],
                        "parent_mse": np.mean((pred - truth)**2, axis=0).tolist()}

    def block_summary(self, block):
        return {name: float(sums[block] / self.block_weights[name][block])
                if self.block_weights[name][block] else None for name, sums in self.block_sums.items()}


def physical_warp(item, log_contrast):
    """Profile a within-neighborhood optical contrast against six local affine warp modes."""
    keys = np.flatnonzero(np.isfinite(log_contrast))
    grid = item.grid[keys]
    xy = grid[:, ::-1].astype(float) * item.info["footprint_um"]
    indices = cKDTree(xy).query(xy, k=min(7, len(xy)))[1]
    step = xy[indices[:, 1:]] - xy[:, None]
    values = log_contrast[keys]
    delta = values[indices[:, 1:]] - values[:, None]
    grad = (np.linalg.pinv(step, rcond=1e-8) @ delta[..., None])[..., 0]
    rel = xy - xy.mean(0)
    gx, gy = grad.T
    design = np.column_stack((gx, gy, gx * rel[:, 0], gx * rel[:, 1], gy * rel[:, 0], gy * rel[:, 1]))
    target = values[:, None]
    info = obs.schur_profiled_fisher(torch.from_numpy(target), torch.from_numpy(design),
                                    torch.ones(len(xy), dtype=torch.float64), dense_weight=False)
    return info, {"observations": len(xy), "profiled_information": info.tolist(),
                  "affine_nuisance_rank": int(np.linalg.matrix_rank(design)),
                  "unprofiled_information": float((target**2).sum()),
                  "he_to_xenium_px": item.info["he_to_xenium_px"]}


def score_highres(args, item, optical, context, models, crosswalk):
    panel, root, u, mean, scale = context
    groups = groups_on_grid(item.grid, complete=item.family == "hd")
    rng = np.random.default_rng(args.seed)
    indices = {}
    for n, (_, children) in groups.items():
        selected = capped(np.arange(len(children)), args.max_hd_parents if item.family == "hd" else 0, rng)
        indices[n] = children[selected]
    used = np.unique(np.concatenate([rows.ravel() for rows in indices.values()]))
    output = np.full(len(item.grid), -1)
    output[used] = np.arange(len(used))
    block_grid, block_ids = np.unique(item.grid[used] // (4 * PARENT_MACRO_SIDE), axis=0, return_inverse=True)
    block_ids = block_ids.ravel()
    native = native_index(item, crosswalk)
    counts, available = native_panel_counts(native, panel, output, len(used))
    if not available.any() or not counts[:, available].any():
        raise ValueError(f"{item.name}: no positive measured panel counts")
    coverage = np.bincount(native.indices[native.indices >= 0], minlength=len(item.grid)) > 0
    # Keep every optical child in a prediction. Scores require a native assay observation.
    audit_contrast = np.full(len(item.grid), np.nan)
    report = {}
    for regime, (arms, calibration) in models.items():
        score = defaultdict(lambda: ParentScores(len(block_grid)))
        scored_by_block = np.zeros(len(block_grid), dtype=np.int64)
        scored_parents, predicted_parents = 0, 0
        with torch.no_grad():
            for children in indices.values():
                for rows in np.array_split(children, max(1, (len(children) + 95) // 96)):
                    x = (optical[rows] - mean) / scale
                    raw_pred, masses, _ = highres_predictions(
                        arms, root, x, u, calibration["temperature"], calibration["row_relaxation"],
                        use_optical_prior=calibration["uses_optical_prior"])
                    if regime == "Xenium":
                        ratio = (raw_pred[ALLOCATION_FIELD] / raw_pred["Uniform_Split"]).log()
                        audit_contrast[rows] = (ratio[..., 0] - ratio[..., 1]).cpu().numpy()
                    covered = coverage[rows].all(1)
                    predicted_parents += len(rows)
                    scored_parents += int(covered.sum())
                    root_array = masses.cpu().numpy()
                    lr = rows[covered]
                    blocks = block_ids[output[lr[:, 0]]]
                    np.add.at(scored_by_block, blocks, 1)
                    for arm, mass in raw_pred.items():
                        pred = mass.cpu().numpy()
                        accumulator = score[arm]
                        accumulator.conservation = max(accumulator.conservation,
                                                       float(np.abs(pred.sum(1) - root_array).max()))
                        if covered.any():
                            accumulator.update(pred[covered], counts[output[lr]], root_array[covered],
                                               available, item.grid[lr], blocks)
        if not scored_parents:
            raise ValueError(f"{item.name}: no parents have complete native scoring support")
        scores, per_gene = {}, {}
        for arm, accumulator in score.items():
            scores[arm], per_gene[arm] = accumulator.summarize()
        block_stats = {}
        for index in np.flatnonzero(scored_by_block):
            block = ",".join(map(str, block_grid[index]))
            block_stats[block] = {"scored_parents": int(scored_by_block[index]),
                                  "scores": {arm: acc.block_summary(index) for arm, acc in score.items()}}
        fixed = "Alpha_v1" if regime == "Xenium" else "Alpha_v1_FixedBudget"
        paired = paired_tables(args, {key: row["scores"] for key, row in block_stats.items()}, ALLOCATION_FIELD,
                               ("UnbalancedDirectSoftmax", "DirectChildMLP", fixed), HIGHRES_PAIRED_METRICS,
                               {"Multinomial_NLL"})
        report[regime] = {"predicted_parents": predicted_parents, "scored_parents": scored_parents,
                          "scores": scores, "per_gene": per_gene, "spatial_blocks": block_stats,
                          "paired_stats": paired}
    truth = counts[:, available]
    result = {"donor": item.donor, "measured_genes": np.asarray(panel)[available].tolist(),
              "native_targets": {"shape": truth.shape, "zero_fraction": float(np.mean(truth == 0)),
                                 "library_quantiles": np.quantile(truth.sum(1), [0, .5, .99, 1]).tolist()},
              "regimes": report}
    information = None
    if item.family == "xenium":
        information, result["registration"] = physical_warp(item, audit_contrast)
    return result, information


def highres_p1(args, state):
    donors = {item.donor for item in state.highres.values()}
    result = {"sources": {}, "cohorts": {}, "errors": {}}
    grams = defaultdict(list)
    for family, names, name_atlas, fit_source in (
        ("HD", HD, "crc", hd_source), ("Xenium", XENIUM, "wu2021", xenium_source),
    ):
        try:
            source = state.highres[names[0]]
            independent = [state.highres[k].donor for k in names[1:] if k in state.highres
                           and k != "xenium_breast_rep2"]
            assert_disjoint([source.donor], independent)
            atlas = atlas_pseudobulk(state.atlases[name_atlas], state.guided, donors)
            context, models, source_report = fit_source(
                args, state, source, highres_features(source, state.device), atlas)
            result["sources"][family] = source_report
        except Exception as exc:
            result["errors"][names[0]] = f"{type(exc).__name__}: {exc}"
            continue
        for name in names[1:]:
            if name not in state.highres:
                continue
            try:
                print(f"highres_p1 scoring {name}", flush=True)
                item = state.highres[name]
                score, gram = score_highres(args, item, highres_features(item, state.device), context, models,
                                            state.crosswalk)
                score["source_relationship"] = ("technical_replicate" if item.donor == source.donor else
                                                 "unresolved_array" if name == HD[-1] else "held_donor")
                result["cohorts"][name] = score
                if gram is not None:
                    grams[item.donor].append(gram)
            except Exception as exc:
                result["errors"][name] = f"{type(exc).__name__}: {exc}"
    if grams:
        averaged = torch.stack([torch.stack(grams[donor]).mean(0) for donor in sorted(grams)])
        basis = torch.eye(averaged.shape[-1], dtype=averaged.dtype)
        result["joint_registration"] = {"donors": sorted(grams), "profiled_fisher_by_donor": averaged.tolist(),
            "min_information": .1, "min_donors": 2, "identified": obs.joint_subspace_identifiability(
                averaged, basis, min_info=.1, min_donors=2)}
    result["held_donor_macro"] = {}
    for regime in ("Regime_A", "Regime_B", "Xenium"):
        rows = [{"patient": cohort["donor"], "scores": cohort["regimes"][regime]["scores"]}
                for cohort in result["cohorts"].values()
                if cohort["source_relationship"] == "held_donor" and regime in cohort["regimes"]]
        if rows:
            result["held_donor_macro"][regime] = macro(rows)
    return result


def write_tenx(path, ids, genes, counts):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = sparse.csr_matrix(counts, dtype=np.int32)
    with h5py.File(path, "w") as handle:
        matrix = handle.create_group("matrix")
        for name, data in (("data", x.data), ("indices", x.indices), ("indptr", x.indptr),
                           ("shape", x.shape[::-1]), ("barcodes", np.asarray(ids, dtype="S"))):
            matrix.create_dataset(name, data=data)
        features = matrix.create_group("features")
        features.create_dataset("id", data=np.asarray(genes, dtype="S"))
        features.create_dataset("name", data=np.asarray(genes, dtype="S"))
        features.create_dataset("feature_type", data=np.asarray(["Gene Expression"] * len(genes), dtype="S"))


def synthetic_signal(grid, rng, effects):
    y, x = np.asarray(grid).T
    latent = np.column_stack((np.sin(x / 2.5), np.cos(y / 3.2), np.sin((x + y) / 5.3)))
    rates = np.exp((latent @ effects).clip(-2, 2)) * rng.uniform(.6, 1.5, size=(len(x), 1))
    counts = rng.poisson(2 * rates)
    counts[rng.random(counts.shape) < .45] = 0
    return latent, counts


def synthetic_spots(args, genes, rng, effects):
    from virtualst.baselines.models import grouped_folds

    work = args.work_root / "dualfm_multiscale"
    names = tuple(f"STfixture{i}" for i in range(5))
    donors = tuple(f"STpatient{i}" for i in range(5))
    grid = np.indices((6, 6)).reshape(2, -1).T
    for cohort, roster in {"STNet": names, **EXTERNAL}.items():
        for i, name in enumerate(roster):
            patient = donors[i] if cohort == "STNet" else name.split("_")[0]
            ids = np.asarray([f"{name}_{j}" for j in range(len(grid))])
            xy = grid[:, ::-1].astype(float) * 100 + i
            latent, counts = synthetic_signal(grid + i, rng, effects)
            misses = [ids[0]] if cohort == "HER2ST" else []
            if misses:
                counts[0] = 0
            assay = work / "assays" / cohort / name
            assay.mkdir(parents=True)
            assay_ids = [f"gene{i}" for i in range(len(genes))] if cohort == "HER2ST" else genes
            np.savez(assay / "meta.npz", ids=ids, genes=assay_ids, depth=counts.sum(1),
                     missing_spots=np.asarray(misses, dtype=str))
            sparse.save_npz(assay / "counts.npz", sparse.csr_matrix(counts), compressed=False)
            feature = work / "features" / cohort / name
            feature.mkdir(parents=True)
            np.save(feature / "ids.npy", ids)
            np.save(feature / "xy.npy", xy.astype(np.int64) if cohort in ("P08", "Meylan") else xy)
            for encoder in ENCODERS:
                values = (latent[:, None, None, None, :] +
                          rng.normal(0, .1, (len(ids), 3, 2, 18, 3))).astype(np.float16)
                np.save(feature / f"{encoder}.npy", values)
            receipt = {"cohort": cohort, "slide": name, "patient": patient, "spots": len(ids),
                       "mpp": .8, "calibration": {}, "fov_um": [112, 336, 560],
                       "revisions": dict.fromkeys(ENCODERS, "fixture")}
            write_json(feature / "receipt.json", receipt)
            geometry = {"STNet": work / "alignment" / f"{name}.npz",
                        "HER2ST": work / "her2st" / name / "geometry.npz"}.get(cohort)
            if geometry is not None:
                geometry.parent.mkdir(parents=True, exist_ok=True)
                np.savez(geometry, ids=ids, xy=xy, grid=grid, patient=patient,
                         image=f"{name}.jpg", count=f"{name}.tsv", coords=f"{name}.csv")
    for i, (fit, held) in enumerate(grouped_folds(donors, 5, 42), 1):
        write_json(work / "benchmark" / f"fold{i}.json", {"fold": i, "train_patients": fit,
                   "held_patients": held, "panel": genes, "inner_panel": genes, "slides": []})
    write_json(work / "benchmark/external.json", {"result": {"panel": genes, "slides": {}}, "audits": {}})
    path = args.work_root / "job3/hgnc.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("symbol\tensembl_gene_id\tstatus\n" +
                    "".join(f"gene{i}\t{g}\tApproved\n" for i, g in enumerate(genes)), encoding="utf-8")


def synthetic_highres(args, genes, rng, effects):
    import gzip
    import pandas as pd
    from virtualst.server.geometry_warp import GEOMETRY_VERSION, patch_transforms

    highres = args.work_root / "job3/highres"
    catalog = read_json(REPO / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]
    sections, provenance, geometry = {}, {}, {}
    for i, name in enumerate(HD + XENIUM):
        xeno = name in XENIUM
        side = 16 if name == "oliveira_p1" else 8
        grid = np.indices((side, side)).reshape(2, -1).T
        if name == "oliveira_p1":
            grid = np.concatenate((grid, grid + 16))
        if name == XENIUM[0]:
            grid = np.concatenate((grid, grid + 16))
        width = 55 if xeno else 16
        origin = np.array([10., 20.]) if xeno else np.zeros(2)
        donor = ("CRC_fixture_p2" if name in (HD[1], HD[2]) else
                 "Breast_fixture" if name in XENIUM[:2] else name)
        provenance[name] = {"donor": donor, "tissue": "breast" if xeno else "crc", "accession": name}
        latent, counts = synthetic_signal(grid + i, rng, effects)
        basis = np.eye(2) * (width / .2125 if xeno else width)
        intercept = ((origin + width / 2) / .2125 if xeno else origin)
        xy = grid[:, ::-1] @ basis.T + intercept
        affine = patch_transforms(xy, basis)
        path = highres / name
        path.mkdir(parents=True)
        for key, data in (("grid", grid), ("xy", xy), ("patch_to_he", affine)):
            np.save(path / f"{key}.npy", data)
        record = {"name": name, "geometry": GEOMETRY_VERSION, "spots": len(grid), "footprint_um": width,
                  "shapes": {}, "feature_dtype": "float16", "token_sketch_width": 4, "token_sketch_seed": 42,
                  "revisions": dict.fromkeys(ENCODERS, "fixture")}
        for encoder in ENCODERS:
            cls = (latent + rng.normal(0, .09, latent.shape)).astype(np.float16)
            tokens = (latent[:, None, None, :] + rng.normal(0, .1, (len(grid), 3, 3, 3))).astype(np.float16)
            for key, value in ((f"{encoder}_cls", cls), (f"{encoder}_tokens", tokens)):
                np.save(path / f"{key}.npy", value)
                record["shapes"][key] = list(value.shape)
        if xeno:
            raw = args.data_root / catalog["xenium"][name]
            ids = [f"cell_{k}" for k in range(2 * len(grid))]
            cell_xy = np.repeat(origin + (grid[:, ::-1] + .5) * width, 2, axis=0)
            cell_xy[1::2] += 3.
            write_tenx(raw / "cell_feature_matrix.h5", ids, genes, np.repeat(counts, 2, axis=0))
            pd.DataFrame({"cell_id": ids, "x_centroid": cell_xy[:, 0],
                          "y_centroid": cell_xy[:, 1]}).to_parquet(raw / "cells.parquet", index=False)
            vertices = cell_xy[:, None] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            pd.DataFrame({"cell_id": np.repeat(ids, 4), "vertex_x": vertices[..., 0].ravel(),
                          "vertex_y": vertices[..., 1].ravel()}).to_parquet(raw / "cell_boundaries.parquet", index=False)
            record.update(he_to_xenium_px=np.eye(3).tolist(), origin_xy_um=origin.tolist(),
                          xenium_pixel_um=.2125, cell_count=len(ids), minimum_cells=2)
        else:
            pitch = 8 if name.startswith("oliveira") else 16
            if pitch == 8:
                relative = catalog[name]
                stem = "GSM8594567_P1CRC" if name == HD[0] else "GSM8594568_P2CRC"
                matrix_name = f"/root/autodl-tmp/{relative}/{stem}_filtered_feature_bc_matrix.h5"
                positions_name = f"/root/autodl-tmp/{relative}/{stem}_tissue_positions.parquet.gz"
                raw_grid = (2 * grid[:, None] + np.indices((2, 2)).reshape(2, -1).T).reshape(-1, 2)
                counts = np.repeat(counts, 4, axis=0)
            else:
                relative = ("work/tmp/job3/hd_inputs/tma" if name == HD[-1]
                            else "/root/autodl-tmp/" + catalog["native_crc"])
                base = f"{relative}/binned_outputs/square_016um"
                matrix_name = f"{base}/filtered_feature_bc_matrix.h5"
                positions_name = f"{base}/spatial/tissue_positions.parquet"
                raw_grid = grid
            ids = [f"s_{pitch:03d}um_{r:05d}_{c:05d}-1" for r, c in raw_grid]
            matrix, positions = (data_path(args, f) for f in (matrix_name, positions_name))
            write_tenx(matrix, ids, genes, counts)
            positions.parent.mkdir(parents=True, exist_ok=True)
            table = pd.DataFrame({"barcode": ids, "array_row": raw_grid[:, 0], "array_col": raw_grid[:, 1],
                                  "pxl_col_in_fullres": raw_grid[:, 1] * pitch,
                                  "pxl_row_in_fullres": raw_grid[:, 0] * pitch, "in_tissue": 1})
            if pitch == 8:
                with gzip.open(positions, "wb") as file:
                    file.write(table.to_parquet(index=False))
            else:
                table.to_parquet(positions, index=False)
            transform = np.diag([16., 16., 1.])
            record.update(native_input_bin_um=pitch, matrix=matrix_name, positions=positions_name,
                          parent_colrow_to_he=transform.tolist(), orientation="fixture")
        write_json(path / "receipt.json", record)
        sections[name] = record
        geometry[name] = {key: value for key, value in record.items() if key != "shapes"}
    for file, data in (("geometry.json", geometry), ("inventory.json", sections)):
        write_json(highres / file, {"status": "complete", "slides": data, "errors": {}})
    return provenance


def synthetic_atlases(args, genes, rng, sections):
    import pandas as pd

    work = args.work_root / "job4"
    work.mkdir(parents=True, exist_ok=True)
    entries = []
    for key, tissue in zip(ATLASES, ("breast", "crc", "ccrcc")):
        donors = [f"{key}_atlas_{i}" for i in range(4)]
        states = [f"state_{j}" for j in range(6)]
        metadata = pd.DataFrame([(d, s, 20) for d in donors for s in states],
                                columns=["donor", "state", "n_cells"])
        metadata.index = metadata.index.astype(str)
        rates = rng.lognormal(2., 1., size=(len(states), len(genes)))
        counts = rng.poisson(np.tile(rates, (len(donors), 1)))
        table = ad.AnnData(X=sparse.csr_matrix(counts), obs=metadata,
                           var=pd.DataFrame({"ensembl": genes}, index=genes))
        path = work / f"atlas_{key}.h5ad"
        table.write_h5ad(path)
        entries.append({"path": f"/root/autodl-tmp/VirtualST_Methods/work/tmp/job4/{path.name}",
                        "tissue": tissue, "accession": f"fixture_{key}", "source_donors": donors,
                        "counts_layer": "X", "gene_id_column": "ensembl", "donor_column": "donor",
                        "n_cells_column": "n_cells", "state_column": "state"})
    write_json(work / "symbol_to_ensembl.json", {f"gene{i}": name for i, name in enumerate(genes)})
    write_json(work / "cohort_manifest.json", {"atlases": entries[:2], "slides": sections,
                                               "reference_scope": "strict_zero_shot"})
    write_json(work / "cohort_manifest_atlas_guided.json", {"atlases": entries, "slides": sections,
                                                            "reference_scope": "atlas_guided"})


def make_synthetic(args, stages):
    rng = np.random.default_rng(args.seed)
    genes = [f"ENSG{i:011d}" for i in range(1, 19)]
    effects = rng.normal(0, .65, (3, len(genes)))
    if "spot_pareto" in stages or "e3_cross_organ" in stages:
        synthetic_spots(args, genes, rng, effects)
    sections = synthetic_highres(args, genes, rng, effects) if "highres_p1" in stages else {}
    if "e3_cross_organ" in stages or "highres_p1" in stages:
        synthetic_atlases(args, genes, rng, sections)


def stage_hardware(device):
    details = {"device": str(device), "pytorch": torch.__version__, "cuda_runtime": torch.version.cuda}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        details.update(gpu=torch.cuda.get_device_name(device), total_bytes=total, free_bytes=free,
                       allocated_bytes=torch.cuda.memory_allocated(device),
                       reserved_bytes=torch.cuda.memory_reserved(device),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return details


class DriverTelemetry:
    """Optional node-level driver samples alongside the PyTorch process counters."""

    def __init__(self, enabled):
        import shutil
        import threading

        self.binary = shutil.which("nvidia-smi") if enabled else None
        self.samples = []
        self.messages = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.start = monotonic()

    def __enter__(self):
        if self.binary:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.binary:
            self.thread.join(timeout=4)

    def collect(self):
        while not self.stop.is_set():
            try:
                fields = "index,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu"
                report = subprocess.run([self.binary, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, check=True, timeout=3)
                self.samples.append({"elapsed_s": monotonic() - self.start,
                                     "devices": [line.split(", ") for line in report.stdout.strip().splitlines()]})
            except (OSError, subprocess.SubprocessError) as exc:
                self.messages.append(type(exc).__name__)
                return
            self.stop.wait(3)

    def receipt(self):
        return {"columns": ["index", "driver_version", "used_mib", "total_mib", "utilization_pct", "temperature_c"],
                "samples": self.samples, "errors": self.messages}


def markdown_table(rows, metrics_to_print):
    columns = ["Arm", *[label for label, _ in metrics_to_print]]
    head = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for name, values in rows.items():
        numbers = [values.get(key) for _, key in metrics_to_print]
        cells = ["—" if value is None else f"{value:.5g}" for value in numbers]
        head.append("| " + " | ".join([name, *cells]) + " |")
    return head


def paired_markdown(stats, arm, unit):
    if not stats:
        return []

    def number(value):
        return "—" if value is None else f"{value:.5g}"

    lines = [f"Paired comparisons for `{arm}` · {unit}", "",
             "| Baseline | Metric | Mean Δ | 95% CI | Wilcoxon p | Wins/N | Ties | Losses |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for baseline, metrics in stats.items():
        for metric, row in metrics.items():
            ci = "—" if row["ci95"] is None else "[" + ", ".join(map(number, row["ci95"])) + "]"
            lines.append(f"| {baseline} | {metric} | {number(row['mean_delta'])} | {ci} | "
                         f"{number(row['p_value'])} | {row['wins']}/{row['n']} | {row['ties']} | {row['losses']} |")
    return lines + [""]


def render_report(report):
    lines = ["# Paradigm v2.4 cloud benchmark", "",
             f"**{report['status']}** · {report['provenance']['commit']} · "
             f"seed {report['provenance']['seed']} · {report['elapsed_s']:.2f} seconds", ""]
    if report["provenance"]["synthetic"]:
        lines += ["Synthetic cache exercise. Results describe the fixture.", ""]
    lines += ["## Assumptions & Choices", "", "| Item | Choice |", "| --- | --- |"]
    lines += [f"| {key} | {value} |" for key, value in ASSUMPTIONS.items()]
    spot_columns = [("MSE", "total_mse"), ("HVG50 PCC", "top50_hvg_pcc"), ("PCC", "top250_hvg_pcc"),
                    ("Graph SSIM", "graph_ssim"), ("SVR", "SVR"), ("BGR", "BGR"),
                    ("Signed EdgeR", "signed_edge_r"), ("ARI", "ARI"), ("NMI", "NMI")]
    fine_columns = [(name, name) for name in ("Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM",
                    "SVR", "Parent_MSE", "Parent_PCC", "Max_Conservation_Err")]
    for name, result in report["stages"].items():
        lines += ["", f"## {name}", "", f"Wall time {result['elapsed_s']:.2f} seconds.", ""]
        if name == "spot_pareto":
            for cohort, record in result.get("cohorts", {}).items():
                lines += [f"### {cohort} · {record['donors']} donors", ""]
                rows = {**record["macro"], **record["same_split_archive"]}
                lines += markdown_table(rows, spot_columns)
                lines += ["", "Pareto front (live arms) · " + ", ".join(record["pareto_front"]), ""]
                lines += paired_markdown(record.get("paired_stats"), SPOT_FIELD, "donors")
        elif name == "e3_cross_organ":
            for cohort, conditions in result.get("cohorts", {}).items():
                for condition, summary in conditions.items():
                    lines += [f"### {cohort} · {condition} · {summary['donors']} donors", ""]
                    lines += markdown_table(summary["macro"], spot_columns[:-2]) + [""]
                    lines += paired_markdown(summary.get("paired_stats"), E3_FIELD, "donors")
            audit_rows = {}
            for part, row in result.get("partitions", {}).items():
                for cohort, sub in row["cohorts"].items():
                    audit_rows[f"{part}/{cohort}"] = {**sub["invariants"], **row["sampling"]}
            if audit_rows:
                lines += ["### E3 audits", ""] + markdown_table(audit_rows, [
                    ("50-gene insertion Δ", "e3_insertion_max_delta"), ("Cross-ratio Δ", "cross_ratio_max_delta"),
                    ("Probe Δ", "probe_cross_ratio_max_delta"), ("Depth Δ", "depth_cross_ratio_max_delta"),
                    ("Informative variance", "informative_estimator_variance"),
                    ("Variance reduction", "variance_reduction_factor")]) + [""]
                lines += ["Variance uses exact source-table NLL at null odds. A zero informative "
                          "variance with positive uniform variance gives an infinite reduction.", ""]
        else:
            calibrations = {}
            for family, source in result.get("sources", {}).items():
                records = {regime: source[regime] for regime in ("Regime_A", "Regime_B")} if family == "HD" else {
                    "Xenium": source}
                for regime, calibration in records.items():
                    calibrations[f"{source['source']}/{regime}"] = {**calibration, "ridge_penalty": source["ridge_penalty"]}
            if calibrations:
                lines += ["### Source validation calibration", ""] + markdown_table(calibrations, [
                    ("Parent ridge penalty", "ridge_penalty"), ("Temperature", "temperature"),
                    ("Row relaxation", "row_relaxation"), ("Multinomial NLL", "source_validation_nll")]) + [""]
            for cohort, record in result.get("cohorts", {}).items():
                for regime, group in record["regimes"].items():
                    lines += [f"### {cohort} · {regime} · {record['source_relationship']}", "",
                              f"Native support for {group['scored_parents']:,} of {group['predicted_parents']:,} parents.", ""]
                    lines += markdown_table(group["scores"], fine_columns) + [""]
                    lines += paired_markdown(group.get("paired_stats"), ALLOCATION_FIELD, "4×4 parent-lattice blocks")
            if "joint_registration" in result:
                joint = result["joint_registration"]
                lines += ["### Fixed-affine registration audit", "",
                          f"Joint subspace identified across {len(joint['donors'])} donor groups · {joint['identified']}.", ""]
        if name in ("spot_pareto", "e3_cross_organ"):
            selected = {f"{partition}/{arm}": row for partition, entry in result.get("partitions", {}).items()
                        for arm, row in entry["selected"].items()}
            if selected:
                columns = [("Alpha", "alpha"), ("Beta low", "beta_low"), ("Beta high", "beta_high")]
                columns += ([("Shift retention", "shift_retention"), ("Level ridge", "level_ridge_penalty")]
                            if name == "spot_pareto" else [("Descriptor ridge", "descriptor_ridge")])
                lines += ["### Inner source-donor selections", ""] + markdown_table(selected, columns) + [""]
        lines += [f"- {label} · {str(error).replace(chr(10), ' ')}"
                  for label, error in result.get("errors", {}).items()]
    if report["preflight"]["issues"]:
        lines += ["", "## Preflight findings", ""]
        lines += [f"- {'Optional' if issue['optional'] else 'Required'} · {issue['asset']} · {issue['error']}"
                  for issue in report["preflight"]["issues"]]
    return "\n".join(lines) + "\n"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", *STAGES, "all"), default="preflight")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--work-root", type=Path, default=REPO / "work/tmp",
                        help="Directory containing dualfm_multiscale, job3 and job4")
    parser.add_argument("--data-root", type=Path, default=REPO.parent,
                        help="Directory containing helix_s0 and helix_s1")
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/paradigm_v2_server")
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-hd-parents", type=int, default=0,
                        help="Cap eligible HD groups for a quick run; zero uses all")
    args = parser.parse_args(argv)
    if args.max_hd_parents < 0 or not 0 <= args.seed < 2**32:
        parser.error("Expected a nonnegative HD cap and a seed in [0, 2**32)")
    return args


def commit_hash():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def run(args, stages, started, original):
    probe, state = preflight(args, stages)
    failed = any(not issue["optional"] for issue in probe["issues"])
    probe["status"] = "failed" if failed else "complete"
    write_json(args.output_dir / "preflight.json", probe)
    report = {"status": probe["status"], "provenance": {"commit": commit_hash(), "seed": args.seed,
              "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "synthetic": args.smoke_synthetic, "arguments": original, "work_root": str(args.work_root),
              "data_root": str(args.data_root)}, "assumptions": ASSUMPTIONS, "preflight": probe,
              "stages": {}}

    def publish(status):
        report["status"] = status
        report["elapsed_s"] = monotonic() - started
        write_json(args.output_dir / "benchmark.json", report)
        atomic_text(args.output_dir / "REPORT.md", render_report(report))

    if failed:
        for issue in probe["issues"]:
            print(f"{issue['asset']}: {issue['error']}", file=sys.stderr)
        publish("failed")
        return 1
    if args.stage == "preflight":
        publish("complete")
        return 0

    torch.manual_seed(args.seed)
    if args.smoke_synthetic:
        torch.set_num_threads(1)
    optical = {}
    has_failures = False
    with DriverTelemetry(state.device.type == "cuda" and not args.smoke_synthetic) as telemetry:
        for name in stages:
            stage_time = monotonic()
            if state.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(state.device)
            before = stage_hardware(state.device)
            try:
                if name in ("spot_pareto", "e3_cross_organ"):
                    if not optical:
                        optical = {slide.name: spot_features(slide, args)
                                   for group in state.spots.values() for slide in group}
                    result = {"spot_pareto": spot_pareto, "e3_cross_organ": e3_cross_organ}[name](args, state, optical)
                else:
                    optical.clear()
                    result = highres_p1(args, state)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                result = {"errors": {name: f"{type(exc).__name__}: {exc}"}}
            errors = result.get("errors", {})
            optional_only = bool(errors) and set(errors) == {HD[-1]}
            result["status"] = "partial" if errors else "complete"
            for key, error in errors.items():
                print(f"{name}/{key}: {error}", file=sys.stderr)
            has_failures |= bool(errors) and not optional_only
            if state.device.type == "cuda":
                torch.cuda.synchronize(state.device)
            result["hardware"] = {"start": before, "end": stage_hardware(state.device)}
            result["elapsed_s"] = monotonic() - stage_time
            report["stages"][name] = result
            write_json(args.output_dir / (name + ".json"), result)
            publish("running")
    report["driver_telemetry"] = telemetry.receipt()
    partial = has_failures or bool(probe["issues"]) or any(row.get("errors") for row in report["stages"].values())
    publish("partial" if partial else "complete")
    return int(has_failures)


def main(argv=None):
    started = monotonic()
    args = arguments(argv)
    original = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    stages = STAGES if args.stage in ("all", "preflight") else (args.stage,)
    if not args.smoke_synthetic:
        return run(args, stages, started, original)
    # Keep fixture caches independent of both the repository and externally supplied real inputs.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        imports()
    except ImportError:
        return run(args, stages, started, original)
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="paradigm-v2-fixture-") as temp:
        args.work_root, args.data_root = Path(temp) / "work/tmp", Path(temp)
        make_synthetic(args, stages)
        return run(args, stages, started, original)


if __name__ == "__main__":
    raise SystemExit(main())
