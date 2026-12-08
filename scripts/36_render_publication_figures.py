#!/usr/bin/env python3
"""Render the five VirtualST main figures from the measured results exports.

Run with Python 3.10+, NumPy and Matplotlib. Paths are relative to this file,
so the command works from any directory. No model code or assay files are read.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator

VERSION = "1.0.0"
RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "publication_figures"
DPI = 300
SEEDS = (2026, 2027, 2028)
FRONTIER = "paradigm_v3_frontier_s{}"
WAVE3 = "paradigm_v3_1_wave3_s{}"
EXT = "paradigm_v3_1_wave3_ext_fixed_s2026"
E3 = "paradigm_v3_1_wave3_e3_s2026"
SPOT_CELL = "paradigm_v3_1_wave3_spot_cell"

GT = "ground_truth"
UNIFORM = "Uniform_Split"
DIRECT = "DirectSoftmax"
PIXNET = "PixNetStyleDenseHead"
NO_HALO = "Paradigm_v3_NoHalo"
AFFINE = "Paradigm_v3_Full"
FULL = "Paradigm_v3.1_Full"
HYBRID = "Paradigm_v3.1_HybridRouter"
CALIBRATED = "Paradigm_v3_CalibratedRouter"
RIDGE_QUERY = "LinearRidgeQuery_E3"
SHARED = "SharedBudgetOnly"
SHUFFLED = "StratifiedShuffled_E3"
ALPHA = "Alpha_v2.4_E3"
SPOT = "Paradigm_v3.1_Spot"
RIDGE_SPOT = "DualFM_Ridge"
NICHE = "Paradigm_v3.1_CellNiche"

A, B, XENIUM = "Regime_A", "Regime_B", "Xenium"
REGIMES = {A: "Regime A", B: "Regime B", XENIUM: "Xenium"}
HD_TASKS = ("visium_hd_crc", "oliveira_p2", "visium_hd_11mm_tma")
XENIUM_TASKS = ("xenium_breast_rep2", "xenium_lung")
TASKS = dict(zip((*HD_TASKS, *XENIUM_TASKS),
                 ("HD CRC", "Oliveira P2", "HD TMA", "Breast rep. 2", "Lung")))
COHORTS = ("STNet", "P08", "HER2ST", "Meylan")
NATIVE_ARMS = (FULL, AFFINE, NO_HALO, PIXNET, DIRECT, UNIFORM)
EXT_ARMS = (FULL, PIXNET, "iStarStyle", "DeepSpotStyle", "TRIPLEXStyle", "BLEEPStyle", DIRECT)
E3_ARMS = (HYBRID, CALIBRATED, RIDGE_QUERY, SHARED, SHUFFLED, ALPHA)
SPOT_ARMS = (SPOT, RIDGE_SPOT, "DeepSpotStyle", "BLEEPStyle", "TRIPLEXStyle", "HisToGeneStyle")
CELL_ARMS = (NICHE, "IntrinsicOnly", "StratifiedPermuted", "GHISTStyle", "DeepSpot2CellStyle")
ROI_ARMS = (GT, UNIFORM, DIRECT, PIXNET, AFFINE)
SPOT_METRICS = ("HVG250_PCC", "HVG50_PCC")
PCC = "Within_PCC"
NLL = "Multinomial_NLL"
COND = "Conditional_NLL"
LOG_RATIO = "Log_Cross_Ratio_PCC"
GRAPH = "Graph_SSIM"
GRAD = "signed_gradient_PCC"
SIGN = "sign_agreement"
CRC_NPZ = "oliveira_p2_256um_16um.npz"
CRC8_NPZ = "oliveira_p2_256um_8um.npz"
LUNG_NPZ = "xenium_lung_256um_13.75um.npz"
ROI_SUMMARY = "fig_roi_summary.csv"

BLACK = "#20252B"
GRAY = "#656C73"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
RUST = "#D55E00"
YELLOW = "#F0E442"
NEUTRAL = "#A2A9B0"
STYLE = {
    GT: ("Ground truth", BLACK, "o"),
    FULL: ("AllocST", BLUE, "o"),
    AFFINE: ("AllocST (affine)", RUST, "D"),
    NO_HALO: ("AllocST (no halo)", PURPLE, "P"),
    UNIFORM: ("Uniform split", NEUTRAL, "x"),
    DIRECT: ("DirectSoftmax", GREEN, "^"),
    PIXNET: ("PixNet style", ORANGE, "s"),
    "iStarStyle": ("iStar style", PURPLE, "D"),
    "DeepSpotStyle": ("DeepSpot style", SKY, "v"),
    "TRIPLEXStyle": ("TRIPLEX style", RUST, "P"),
    "BLEEPStyle": ("BLEEP style", YELLOW, "X"),
    "HisToGeneStyle": ("HisToGene style", PURPLE, "D"),
    HYBRID: ("AllocST router", BLUE, "o"),
    CALIBRATED: ("Calibrated router", RUST, "D"),
    RIDGE_QUERY: ("Linear ridge", GREEN, "^"),
    SHARED: ("Shared budget", NEUTRAL, "x"),
    SHUFFLED: ("Stratified shuffle", PURPLE, "P"),
    ALPHA: ("Legacy set head", ORANGE, "s"),
    SPOT: ("AllocST spot", BLUE, "o"),
    RIDGE_SPOT: ("Dual FM ridge", NEUTRAL, "s"),
    NICHE: ("AllocST niche", BLUE, "o"),
    "IntrinsicOnly": ("Intrinsic only", NEUTRAL, "s"),
    "StratifiedPermuted": ("Stratified permuted", GREEN, "^"),
    "GHISTStyle": ("GHIST style", RUST, "D"),
    "DeepSpot2CellStyle": ("DeepSpot2Cell style", PURPLE, "P"),
}
METRIC = {
    PCC: "Within-parent PCC", NLL: "Multinomial NLL", COND: "Conditional NLL",
    LOG_RATIO: "Log cross-ratio PCC", GRAPH: "Graph SSIM", GRAD: "Signed-gradient PCC",
    SIGN: "Sign agreement (%)", "HVG250_PCC": "HVG250 PCC", "HVG50_PCC": "HVG50 PCC",
}
ASSUMPTIONS = {
    "Seeds": "Complete seed-matched comparisons. Means and sample SD use ddof=1. "
             "Seeds repeat the same evaluation cohort and are not biological replicates.",
    "ROI geometry": "Coordinates are relative to the stored physical bounds. Native pitch sets "
                    "pixel size; the last Xenium grid cell is clipped at the ROI edge.",
    "ROI display": "Masked native support, no interpolation or smoothing. Shared per-marker "
                   "log1p mass scale includes all displayed arms; no quantile clipping.",
    "ROI summary": "Equal-weight mean over the four exported markers within one 256 µm ROI, "
                   "then equal-weight mean over available requested runs for that task. "
                   "CRC 16 µm and lung use Wave 2 seeds 2026 and 2028. "
                   "CRC 8 µm uses Wave 3 seed 2027 and the common exported arms.",
    "External baselines": "Head adaptations fit on the matched optical setup; names ending "
                          "in ‘style’ identify the implementations in the source tables.",
    "High-res Wilcoxon": "Reported two-sided paired spatial macro-block tests versus v3.1 "
                         "within each section. Stars reflect nominal source p-values.",
    "Spot Wilcoxon": "Reported two-sided paired-donor tests versus v3.1. Section metrics "
                     "are averaged within donor before averaging donors within cohort.",
    "E3 audits": "Insertion and parent-mass rows use both Wave 2 seeds. "
                 "RNA opens use the separate Wave 3 E3 prediction-worker ledger.",
    "E3 scaling": "Conditional NLL is compared within matched Visium HD tasks and query "
                  "sizes. The CRC/P2 sections share a recorded donor and are plotted separately.",
    "Octave gain": "The 8–16 µm fold comparison uses the highest-scoring comparator in "
                   "the displayed set at that wavelength.",
}


def table(run, filename):
    return f"{run}/tables/{filename}.csv"


def roi_file(run, filename):
    return f"{run}/fig_exports/{filename}"


def seed_tables(pattern, filename, seeds=SEEDS):
    return tuple(table(pattern.format(seed), filename) for seed in seeds)


FR26 = FRONTIER.format(2026)
NATIVE_FILES = seed_tables(WAVE3, "table_v3_native_8um")
OCTAVE_FILES = seed_tables(WAVE3, "table_v3_8um_octave")
P1_FILES = tuple(table(run, "table_v3_p1_highres") for run in
                 ("paradigm_v3_server", "paradigm_v3_server_s2027", "paradigm_v3_server_s2028"))
E3_FILES = seed_tables(FRONTIER, "table_v3_highres_e3", (2026, 2028))
EXT_FILE = table(EXT, "external_sota_highres")
XENIUM_E3_FILE = table(E3, "v31_highres_e3")
LEAKAGE_FILE = f"{E3}/zero_rna_leakage_audit.json"
SPOT_FILE = table(SPOT_CELL, "external_sota_spot")
SPOT_P_FILE = table(SPOT_CELL, "external_sota_spot_donor_wilcoxon")
CELL_FILE = table(SPOT_CELL, "external_sota_cell")
CRC_ROI = roi_file(FR26, CRC_NPZ)
LUNG_ROI = roi_file(FR26, LUNG_NPZ)
ROI_FILES = tuple(roi_file(run, ROI_SUMMARY) for run in
                  (FR26, FRONTIER.format(2028), WAVE3.format(2027)))
FIGURE_INPUTS = (
    (CRC_ROI, *NATIVE_FILES),
    (EXT_FILE, *P1_FILES, *OCTAVE_FILES),
    (XENIUM_E3_FILE, *E3_FILES, LEAKAGE_FILE),
    (SPOT_FILE, SPOT_P_FILE, CELL_FILE),
    (CRC_ROI, LUNG_ROI, *ROI_FILES),
)


def set_style():
    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "virtualst-publication",
        "pdf.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 7,
        "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .5, "axes.labelpad": 2, "axes.titlepad": 3,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "text.color": BLACK, "axes.labelcolor": BLACK,
        "xtick.color": BLACK, "ytick.color": BLACK,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": None,
    })


class ResultFiles:
    """Read only named exports and record the digest of the bytes actually used."""

    def __init__(self):
        self.digests = {}
        self.cache = {}

    @staticmethod
    def path(name):
        root = RESULTS.resolve()
        path = (root / name).resolve(strict=True)
        if root not in path.parents or OUTPUT.resolve() in path.parents or not path.is_file():
            raise ValueError(f"Expected a source file under {RESULTS}: {path}")
        return path

    def preflight(self, names):
        errors = []
        for name in sorted(set(names)):
            try:
                with self.path(name).open("rb") as stream:
                    if not stream.read(1):
                        raise ValueError("Empty input")
            except (OSError, ValueError) as exc:
                errors.append(f"  {name}: {exc}")
        if errors:
            raise ValueError("Required results files could not be opened:\n" + "\n".join(errors))

    def read(self, name):
        if name not in self.cache:
            raw = self.path(name).read_bytes()
            suffix = Path(name).suffix
            if suffix == ".csv":
                parsed = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
                if not parsed or any(None in row or None in row.values() for row in parsed):
                    raise ValueError(f"Unexpected CSV structure: {name}")
                for row in parsed:
                    row["arm"] = {"UnbalancedDirectSoftmax": DIRECT}.get(row["arm"], row["arm"])
                    row["_source"] = name
            elif suffix == ".npz":
                with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                    parsed = {key: archive[key] for key in archive.files}
            else:
                parsed = json.loads(raw)
            self.digests[name] = hashlib.sha256(raw).hexdigest()
            self.cache[name] = parsed
        return self.cache[name]


def number(row, key):
    try:
        value = float(row[key])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Missing or invalid {key} in {row}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {key} in {row}")
    return value


def exact_count(value, label):
    if value < 0 or value != int(value):
        raise ValueError(f"Expected a nonnegative integer for {label}, got {value}")
    return int(value)


def index_rows(rows, fields, source):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate {fields} in {source}: {key}")
        result[key] = row
    if not result:
        raise ValueError(f"No matching rows in {source}")
    return result


def record(index, key):
    try:
        return index[key]
    except KeyError as exc:
        raise ValueError(f"Required result row {key} missing from {next(iter(index.values()))['_source']}") from exc


def seed_index(files, names, fields, select):
    return [index_rows((row for row in files.read(name) if select(row)), fields, name) for name in names]


def scores(tables, keys, metric):
    values = np.asarray([[number(record(tbl, key), metric) for key in keys] for tbl in tables])
    return values.mean(axis=0), values.std(axis=0, ddof=1) if len(tables) > 1 else None


def p_entry(row, key, n_key):
    p = number(row, key)
    n = exact_count(number(row, n_key), n_key)
    if not 0 <= p <= 1 or n < 2:
        raise ValueError(f"Invalid paired Wilcoxon result: {row}")
    return {"p": row[key], "n": n, "source": row["_source"]}


def significance(p):
    if p < .001:
        return "***"
    if p < .01:
        return "**"
    return "*" if p < .05 else "ns"


class Plate:
    """Use millimetres from the top-left, with fixed gutters and no tight cropping."""

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(180 / 25.4, height / 25.4), dpi=DPI)
        self.results = {}

    def axis(self, x, top, width, height):
        return self.fig.add_axes((x / 180, 1 - (top + height) / self.height,
                                  width / 180, height / self.height))

    def text(self, x, top, label, size=6, **kwargs):
        return self.fig.text(x / 180, 1 - top / self.height, label,
                             va="top", fontsize=size, **kwargs)

    def heading(self, letter, top, title, x=4):
        self.text(x, top, letter, 8, weight="bold")
        self.text(x + 6, top + .4, title, 7, weight="bold")

    def key(self, arms, x, top, columns, kind="point"):
        handles = []
        for arm in arms:
            label, color, marker = STYLE[arm]
            if kind == "bar":
                handle = Patch(label=label, facecolor=color, edgecolor=BLACK, linewidth=.25)
            else:
                handle = Line2D([], [], label=label, color=color, marker=marker, markersize=3,
                                linewidth=.75, linestyle="-" if kind == "line" else "None")
            handles.append(handle)
        self.fig.legend(handles=handles, loc="upper left",
                        bbox_to_anchor=(x / 180, 1 - top / self.height), ncol=columns,
                        frameon=False, borderaxespad=0, borderpad=0, handlelength=1.15,
                        handletextpad=.4, columnspacing=.95, labelspacing=.45)


def y_ticks(ax, count=4):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=count))


def grouped(ax, groups, arms, means, sd=None, kind="bar", stars=None):
    x = np.arange(len(groups))
    width = .83 / len(arms)
    if stars is not None:
        low = min(0, float(np.min(means)))
        high = max(0, float(np.max(means)))
        span = max(high - low, .01)
    for i, arm in enumerate(arms):
        _, color, marker = STYLE[arm]
        pos = x + (i - (len(arms) - 1) / 2) * width
        error = None if sd is None else sd[i]
        if kind == "bar":
            ax.bar(pos, means[i], width * .91, yerr=error, color=color,
                   edgecolor=BLACK, linewidth=.26, zorder=3,
                   error_kw={"elinewidth": .65, "capthick": .6, "capsize": 1.3})
        else:
            ax.errorbar(pos, means[i], yerr=error, fmt=marker, color=color,
                        markersize=3, elinewidth=.75, capsize=1.3, zorder=3)
        if stars is not None and arm in stars:
            for xpos, value, label in zip(pos, means[i], stars[arm]):
                ax.text(xpos, max(value, 0) + span * (.07 if label == "ns" else .023),
                        label, size=5, ha="center", va="bottom",
                        rotation=90 if label == "ns" else 0)
    if kind == "bar":
        ax.axhline(0, color=BLACK, linewidth=.5, zorder=2)
    if stars is not None:
        ax.set_ylim(low - (.10 * span if low < 0 else 0), high + .18 * span)
    ax.set_xticks(x, groups)
    ax.set_xlim(-.53, len(groups) - .47)
    y_ticks(ax)


def read_roi(files, name, arms, pitch):
    roi = files.read(name)
    pixel = float(roi["pixel_um"].item())
    bounds = np.asarray(roi["bounds_um"], dtype=float)
    if bounds.shape != (2, 2) or not np.allclose(bounds[1] - bounds[0], 256) or pixel != pitch:
        raise ValueError(f"Unexpected physical ROI bounds or pitch: {name}")
    side = int(np.ceil(256 / pixel))
    mask = roi["observed_support"]
    genes = roi["gene_symbols"].tolist()
    xy = roi["xy_um"]
    if (mask.dtype != np.bool_ or mask.shape != (side, side) or not mask.any()
            or len(genes) != len(set(genes)) or xy.shape != (side, side, 2)):
        raise ValueError(f"Unexpected ROI support or marker metadata: {name}")
    row, col = np.nonzero(mask)
    occupied = np.floor((xy[mask] - bounds[0]) / pixel + 1e-9)
    if not np.array_equal(occupied, np.column_stack((col, row))):
        raise ValueError(f"Stored world coordinates disagree with the ROI raster: {name}")
    for arm in arms:
        values = roi[arm]
        if (values.shape != (*mask.shape, len(genes)) or not np.isfinite(values[mask]).all()
                or (values[mask] < 0).any()):
            raise ValueError(f"Invalid measured-support values for {arm}: {name}")
    return roi


def roi_maps(roi, gene, arms):
    marker = roi["gene_symbols"].tolist().index(gene)
    data = np.ma.array(np.stack([roi[arm][..., marker] for arm in arms]),
                       mask=np.broadcast_to(~roi["observed_support"], (len(arms), *roi["observed_support"].shape)))
    return np.log1p(data)


def draw_map(ax, image, pitch, norm, axes=False):
    edges = np.arange(image.shape[0] + 1) * pitch
    mesh = ax.pcolormesh(edges, edges, image, cmap="cividis", norm=norm,
                         shading="flat", antialiased=False)
    ax.set_facecolor("#ECEFF1")
    ax.set(xlim=(0, 256), ylim=(256, 0), aspect="equal")
    if axes:
        ax.set_xticks((0, 128, 256))
        ax.set_yticks((0, 128, 256))
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
    return mesh


def scale_bar(ax):
    # A 50-unit segment in data coordinates, independent of the native pixel pitch.
    ax.add_patch(Rectangle((8, 214), 72, 36, color="#20252B", lw=0))
    ax.plot((19, 69), (243, 243), color="white", lw=1.2, solid_capstyle="butt")
    ax.text(44, 230, "50 µm", color="white", fontsize=5, ha="center", va="center")


def colorbar(plate, mesh, x, top, height, label=None):
    bar = plate.fig.colorbar(mesh, cax=plate.axis(x, top, 2, height))
    bar.locator = MaxNLocator(nbins=3)
    bar.update_ticks()
    bar.outline.set_linewidth(.4)
    if label:
        bar.set_label(label)


def matching_parents(roi):
    """Locate the 64 µm grid using uniform allocation as a tile footprint."""
    width = int(64 / roi["pixel_um"].item())
    uniform, full = roi[UNIFORM], roi[AFFINE]
    support = roi["observed_support"]
    candidates = []
    for row0 in range(width):
        for col0 in range(width):
            boxes = []
            errors = []
            for row in range(row0, support.shape[0] - width + 1, width):
                for col in range(col0, support.shape[1] - width + 1, width):
                    cell = np.s_[row:row + width, col:col + width]
                    if not support[cell].all():
                        continue
                    u, f = uniform[cell], full[cell]
                    if not np.allclose(u, u[0, 0], rtol=0, atol=1e-12):
                        break
                    total = u.sum(axis=(0, 1))
                    error = np.max(np.abs(total - f.sum(axis=(0, 1))) / np.maximum(1., total))
                    boxes.append((row, col))
                    errors.append(error)
                else:
                    continue
                break
            else:
                if boxes and max(errors) <= 1e-12:
                    candidates.append((boxes, float(max(errors))))
    if len(candidates) != 1:
        raise ValueError("Could not uniquely verify matching 64 µm prediction-parent totals")
    return candidates[0]


def schematic(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, width, height, title, label, fill="#F1F5F7", size=5.5):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.007,rounding_size=.017",
                                   facecolor=fill, edgecolor="#8495A3", linewidth=.5))
        ax.text(x + width / 2, y + height * .72, title, ha="center", va="center",
                weight="bold", fontsize=6)
        ax.text(x + width / 2, y + height * .34, label, ha="center", va="center", fontsize=size)

    def arrow(a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", linewidth=.65, color=GRAY,
                                    linestyle="--" if dashed else "-", mutation_scale=5,
                                    shrinkA=0, shrinkB=0))

    box(.009, .75, .197, .21, "Training only", "Source counts + independent atlas", "#F9F2E7", 5)
    box(.009, .46, .197, .21, "Inference", "H&E only · 0 target RNA files", "#E6F2F8", 5)
    box(.246, .51, .205, .45, "Dual-FM token pyramid", "Midnight 16×16\nPhikon-v2 14×14")
    box(.485, .51, .237, .45, "Scale-decoupled halo",
        "Multi-tile HD · coarse_bias\nSingle-tile Xenium · affine")
    box(.757, .51, .233, .45, "FP64 finite-volume projection",
        "Conserve parent mass\nRelative error ≤ 10⁻¹⁵")
    for a, b, dashed in ((.213, .235, True), (.213, .235, False),
                         (.459, .476, False), (.730, .748, False)):
        y = .485 if a == .213 and not dashed else .855 if dashed else .735
        arrow((a, y), (b, .575 if y == .485 else y), dashed)
    ax.plot((.875, .875, .124), (.498, .389, .389), color=GRAY, linewidth=.65)
    heads = (("Super-resolution", "8 / 13.75 / 16 µm"), ("Open-vocabulary E3", "Insertion Δ = 0"),
             ("Protected spot level", "Δbias = 0"), ("Cell-mask niche", "Xenium cell polygons"))
    for i, (title, label) in enumerate(heads):
        x = .009 + i * .256
        box(x, .017, .23 if i < 3 else .213, .26, title, label, "#E6F2F8")
        mid = x + (.115 if i < 3 else .1065)
        ax.plot((mid, mid), (.389, .335), color=GRAY, linewidth=.65)
        arrow((mid, .335), (mid, .288))


def figure1(files):
    p = Plate(135)
    data = read_roi(files, CRC_ROI, (UNIFORM, AFFINE, GT), 16)
    parents, error = matching_parents(data)
    pitch = float(data["pixel_um"])
    p.heading("a", 3, "Same predicted 64 µm totals, different EPCAM maps")
    arms = (UNIFORM, AFFINE, GT)
    images = roi_maps(data, "EPCAM", arms)
    norm = Normalize(0, float(images.max()))
    for i, (arm, image) in enumerate(zip(arms, images)):
        ax = p.axis((21, 74, 127)[i], 14, 28, 28)
        mesh = draw_map(ax, image, pitch, norm, axes=True)
        ax.set_title(STYLE[arm][0])
        ax.set_xlabel("x (µm)")
        if i == 0:
            ax.set_ylabel("y (µm)")
        else:
            ax.set_yticklabels([])
        for row, col in parents:
            ax.add_patch(Rectangle((col * pitch, row * pitch), 64, 64,
                                   facecolor="none", edgecolor="white", linewidth=.30, alpha=.56))
    colorbar(p, mesh, 161, 14, 28, "log1p mass")
    p.text(12, 51, f"Oliveira P2 CRC · 16 µm bins · {len(parents)} complete parents · "
                    f"maximum predicted relative mass difference {error:.2g}", 5.5)

    p.heading("b", 57, "AllocST architecture")
    schematic(p.axis(10, 64, 160, 30))

    native = seed_index(files, NATIVE_FILES, ("regime", "arm"),
                        lambda r: r["slide"] == "oliveira_p2"
                        and number(r, "parent_um") == 64 and number(r, "child_um") == 8)
    keys = [(regime, arm) for arm in NATIVE_ARMS for regime in (A, B)]
    selected = [record(t, key) for t in native for key in keys]
    n_bins, = {exact_count(number(r, "parents") * number(r, "children_per_parent"), "native bins")
               for r in selected}
    p.heading("c", 99, f"Native 64→8 µm allocation across {n_bins:,} bins")
    means = {}
    wins = 0
    for i, metric in enumerate((PCC, NLL)):
        mean, sd = scores(native, keys, metric)
        mean, sd = (value.reshape(len(NATIVE_ARMS), 2) for value in (mean, sd))
        means[metric] = mean
        wins += int(np.sum(np.argmin(mean, axis=0) == 0 if metric == NLL else np.argmax(mean, axis=0) == 0))
        ax = p.axis((16, 99)[i], 106, 69, 16)
        grouped(ax, ("Regime A", "Regime B"), NATIVE_ARMS, mean, sd, kind="point")
        ax.set_ylabel(METRIC[metric])
        y_ticks(ax, 3)
    before, after = means[NLL][1, 1], means[NLL][0, 1]
    p.text(179 - 5, 99.4, f"Regime B NLL {before:.2f} → {after:.2f} · "
                           f"AllocST ranks first {wins}/4", 5.5, ha="right")
    p.key(NATIVE_ARMS, 12, 129, 6)
    p.text(174, 132.5, "Mean ± SD · 3 seeds", 5, ha="right")
    p.results.update(roi_complete_parents=len(parents), roi_max_parent_mass_relative_difference=error,
                     native_bins=n_bins, regime_b_nll_affine=float(before), regime_b_nll_v31=float(after),
                     v31_first_rank_count=wins)
    return p


def task_label(slide, regime, newline=False):
    sep = "\n" if newline else " · "
    if regime == XENIUM:
        return f"Xenium{sep}{TASKS[slide].lower()}"
    return f"{TASKS[slide]}{sep}{REGIMES[regime]}"


def lines(ax, x, arms, means, sd, shade=False):
    for arm, values, spread in zip(arms, means, sd):
        _, color, marker = STYLE[arm]
        ax.plot(x, values, color=color, marker=marker, ms=2.9, lw=.92, zorder=4)
        if shade:
            ax.fill_between(x, values - spread, values + spread, color=color, alpha=.14, linewidth=0)
        else:
            ax.errorbar(x, values, yerr=spread, fmt="none", color=color, elinewidth=.5, capsize=1)
    y_ticks(ax, 4)


def figure2(files):
    p = Plate(140)
    p.heading("a", 3, "External high-resolution heads on a matched Dual-FM backbone")
    external = index_rows(files.read(EXT_FILE), ("slide", "regime", "arm"), EXT_FILE)
    tasks = [*((slide, A) for slide in HD_TASKS), *((slide, XENIUM) for slide in XENIUM_TASKS)]
    keys = [(*task, arm) for arm in EXT_ARMS for task in tasks]
    mean, _ = scores([external], keys, PCC)
    ext_p = {arm: [p_entry(record(external, (*task, arm)), "Within_PCC_full_vs_arm_Wilcoxon_p",
                           "Within_PCC_paired_macro_blocks") for task in tasks] for arm in EXT_ARMS[1:]}
    stars = {arm: [significance(float(item["p"])) for item in entries] for arm, entries in ext_p.items()}
    ax = p.axis(15, 13, 156, 26)
    grouped(ax, [task_label(*task, newline=True) for task in tasks], EXT_ARMS,
            mean.reshape(len(EXT_ARMS), len(tasks)), stars=stars)
    ax.set_ylabel(METRIC[PCC])
    p.key(EXT_ARMS, 12, 48, 7, kind="bar")
    p.text(12, 54, "Paired spatial-block Wilcoxon vs AllocST · nominal p · "
                   "* < 0.05, ** < 0.01, *** < 0.001 · ns, p ≥ 0.05", 5.5)

    arms = (AFFINE, PIXNET, DIRECT)
    wave1 = seed_index(files, P1_FILES, ("slide", "regime", "arm"), lambda row: row["block"] == "all")
    tasks8 = [*((slide, regime) for slide in HD_TASKS for regime in (A, B)), *tasks[-2:]]
    keys = [(*task, arm) for arm in arms for task in tasks8]
    mean, sd = scores(wave1, keys, PCC)
    mean, sd = (value.reshape(len(arms), len(tasks8)) for value in (mean, sd))
    wins = int(np.sum(np.all(mean[0] > mean[1:], axis=0)))
    nll_tasks = []
    for task in tasks8:
        nll, _ = scores(wave1, [(*task, arm) for arm in (AFFINE, UNIFORM)], NLL)
        if nll[0] < nll[1]:
            nll_tasks.append(task_label(*task))
    p.heading("b", 63, f"Multi-seed benchmark · AllocST leads {wins}/{len(tasks8)} tasks")
    ax = p.axis(38, 72, 45, 46)
    y = np.arange(len(tasks8))
    for j, arm in enumerate(arms):
        _, color, marker = STYLE[arm]
        ax.errorbar(mean[j], y + (j - 1) * .22, xerr=sd[j], fmt=marker, color=color,
                    ms=3.1, linewidth=.65, capsize=1.3)
    ax.hlines(y, mean.min(axis=0), mean.max(axis=0), color="#CDD2D6", lw=.6, zorder=0)
    ax.set_yticks(y, [task_label(*task).replace(" · Regime ", " · ") for task in tasks8])
    ax.invert_yaxis()
    ax.set_xlabel(METRIC[PCC])
    ax.xaxis.set_major_locator(MaxNLocator(4))
    p.key(arms, 8, 128, 3)
    p.text(8, 133, "AllocST NLL below uniform: " + (", ".join(nll_tasks) or "no task")
           if len(nll_tasks) <= 2 else f"AllocST NLL below uniform: {len(nll_tasks)}/{len(tasks8)} tasks",
           5.5)

    p.heading("c", 63, "Native 8 µm octave spectrum", x=91)
    octave = seed_index(files, OCTAVE_FILES, ("band", "arm"),
                        lambda row: row["slide"] == "oliveira_p2" and row["regime"] == A)
    bands = ("8-16", "16-32", "32-64", "64-128", "128-256")
    octave_arms = (FULL, PIXNET, NO_HALO, DIRECT, UNIFORM)
    keys = [(band + "um", arm) for arm in octave_arms for band in bands]
    mean, sd = scores(octave, keys, "PCC")
    mean, sd = (value.reshape(len(octave_arms), len(bands)) for value in (mean, sd))
    ax = p.axis(106, 72, 67, 46)
    x = np.arange(len(bands))
    lines(ax, x, octave_arms, mean, sd, shade=True)
    ax.set_xticks(x, [band.replace("-", "–") for band in bands])
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Band PCC")
    best = 1 + int(np.argmax(mean[1:, 0]))
    ratio = float(mean[0, 0] / mean[best, 0]) if mean[best, 0] > 0 else None
    if ratio is not None:
        p.text(106, 68, f"8–16 µm · {ratio:.1f}× {STYLE[octave_arms[best]][0]}", 5.5)
    p.key(octave_arms, 92, 128, 3, kind="line")
    p.text(174, 136, "Regime A · mean ± SD · 3 seeds", 5, ha="right")
    p.results.update(external_wilcoxon={task_label(*task): {arm: ext_p[arm][i] for arm in ext_p}
                                      for i, task in enumerate(tasks)},
                     wave1_pcc_tasks_led=wins, wave1_tasks_below_uniform_nll=nll_tasks,
                     octave_8_16um_ratio=ratio, octave_8_16um_comparator=octave_arms[best])
    return p


def e3_audit(files, seed_tables_by_key):
    rows = [row for tbl in seed_tables_by_key for row in tbl.values()]
    passed = {"true": True, "false": False}
    n_equal = sum(passed[row["insertion_torch_equal"].strip().lower()] for row in rows)
    delta = max(abs(number(row, "insertion_delta")) for row in rows)
    mass = max(number(row, "matched_parent_mass_relative_error") for row in rows)
    events = files.read(LEAKAGE_FILE)
    if not isinstance(events, list) or not events:
        raise ValueError(f"No prediction-worker audit entries in {LEAKAGE_FILE}")
    opens = sum(exact_count(number(event, "rna_files_opened_in_predict"), "RNA opens") for event in events)
    return n_equal, len(rows), delta, mass, opens, len(events)


def figure3(files):
    p = Plate(120)
    p.heading("a", 3, "Open-vocabulary E3 in Xenium breast and cross-organ lung")
    xenium = index_rows((r for r in files.read(XENIUM_E3_FILE) if r["regime"] == XENIUM),
                        ("slide", "arm"), XENIUM_E3_FILE)
    keys = [(slide, arm) for arm in E3_ARMS for slide in XENIUM_TASKS]
    measured = []
    for slide in XENIUM_TASKS:
        n, = {exact_count(number(record(xenium, (slide, arm)), "measured_held_genes"), "unseen genes")
              for arm in E3_ARMS}
        measured.append(n)
    for i, metric in enumerate((PCC, COND, LOG_RATIO)):
        mean, _ = scores([xenium], keys, metric)
        ax = p.axis((14, 70, 126)[i], 12, 43, 21)
        grouped(ax, [f"{label}\n{n} genes" for label, n in zip(("Breast", "Lung"), measured)],
                E3_ARMS, mean.reshape(len(E3_ARMS), 2), kind="point")
        ax.set_ylabel(METRIC[metric])
        y_ticks(ax, 3)
    p.key(E3_ARMS, 12, 42, 6)

    p.heading("b", 49, "Visium HD E3 scaling · Regime A")
    e3 = seed_index(files, E3_FILES, ("slide", "regime", "query_size", "arm"), lambda row: True)
    query = (50, 150, 300)
    e3_arms = (CALIBRATED, RIDGE_QUERY, SHARED, SHUFFLED, ALPHA)
    scaling = {}
    for i, metric in enumerate((PCC, COND)):
        for j, slide in enumerate(("oliveira_p2", "visium_hd_crc")):
            keys = [(slide, A, str(size), arm) for arm in e3_arms for size in query]
            mean, sd = scores(e3, keys, metric)
            scaling[metric, j] = [value.reshape(len(e3_arms), len(query)) for value in (mean, sd)]
        lower = min(float((m - s).min()) for m, s in (scaling[metric, j] for j in range(2)))
        upper = max(float((m + s).max()) for m, s in (scaling[metric, j] for j in range(2)))
        padding = max((upper - lower) * .10, .001)
        for j, slide in enumerate(("oliveira_p2", "visium_hd_crc")):
            ax = p.axis((14, 55, 103, 144)[i * 2 + j], 61, 29, 20)
            mean, sd = scaling[metric, j]
            lines(ax, query, e3_arms, mean, sd)
            ax.set_ylim(lower - padding, upper + padding)
            ax.set_title(TASKS[slide], fontsize=6)
            ax.set_xticks(query)
            if j == 0:
                ax.set_ylabel(METRIC[metric])
            else:
                ax.tick_params(labelleft=False)
    p.key(e3_arms, 10, 86, 5, kind="line")
    p.text(173, 86, "Query size (genes) · mean ± SD · 2 seeds", 5.5, ha="right")

    p.heading("c", 95, "Insertion invariance, prediction I/O and parent mass")
    n_equal, n_rows, delta, mass, opens, n_workers = e3_audit(files, e3)
    cards = (
        ("Bitwise insertion", f"{n_equal / n_rows:.0%} ({n_equal}/{n_rows})", "Scaling probe rows"),
        ("Maximum insertion |Δ|", f"{delta:#.2g}" if delta else f"{delta:.1f}", "Two-seed query audit"),
        ("Prediction RNA files", str(opens), f"{n_workers} isolated E3 workers"),
        ("Maximum relative mass error", f"{mass:.2e}", "Shared parent mass"),
    )
    ax = p.axis(8, 102, 164, 14)
    ax.axis("off")
    for i, (title, value, subtitle) in enumerate(cards):
        x = .25 * i
        ax.add_patch(Rectangle((x + .004, .02), .242, .95,
                               facecolor="#F1F5F7", edgecolor="#A9B5BC", lw=.45))
        for y, label, size in ((.77, title, 5.5), (.49, value, 7), (.19, subtitle, 5)):
            ax.text(x + .125, y, label, ha="center", va="center", fontsize=size,
                    weight="bold" if y == .49 else "normal")
    p.results.update(measured_unseen_genes=dict(zip(XENIUM_TASKS, measured)),
                     e3_audit=dict(insertion_torch_equal_rows=n_equal, audited_rows=n_rows,
                                   max_absolute_insertion_delta=delta, rna_files_opened_in_predict=opens,
                                   prediction_worker_audits=n_workers,
                                   max_parent_mass_relative_error=mass))
    return p


def donor_spot_rows(rows):
    donors = defaultdict(list)
    for row in rows:
        donors[row["cohort"], row["donor"], row["arm"]].append(row)
    return donors


def donor_scores(donors, cohort, ids, arms, metric):
    return np.asarray([[np.mean([number(row, metric) for row in donors[cohort, donor, arm]])
                        for donor in ids] for arm in arms])


def p_label(entry):
    val = float(entry["p"])
    return f"{val:.1e}" if val < 1e-3 else f"{val:.3f}"


def p_grid(plate, x, top, donors_per_cohort, entries):
    row_step = 3.2
    comparator_abbr = ("Ridge", "DeepSpot", "BLEEP", "TRIPLEX", "HisToGene")
    for j, title in enumerate(comparator_abbr):
        plate.text(x + 17 + 12.5 * j, top, title, 5, ha="center", weight="bold")
    for i, (cohort, n) in enumerate(donors_per_cohort.items()):
        row_top = top + (i + 1) * row_step
        plate.text(x, row_top, f"{cohort} ({n})", 5)
        for j, arm in enumerate(SPOT_ARMS[1:]):
            plate.text(x + 17 + 12.5 * j, row_top, p_label(entries[cohort][arm]), 5, ha="center")


def figure4(files):
    p = Plate(130)
    rows = [row for row in files.read(SPOT_FILE) if row["arm"] in SPOT_ARMS and row["cohort"] in COHORTS]
    index_rows(rows, ("cohort", "donor", "slide", "arm"), SPOT_FILE)
    donors = donor_spot_rows(rows)
    ids = {cohort: sorted({donor for group, donor, _ in donors if group == cohort}) for cohort in COHORTS}
    n = {cohort: len(donor_ids) for cohort, donor_ids in ids.items()}
    n_slides = len({(r["cohort"], r["slide"]) for r in rows})
    n_donors = len({r["donor"] for r in rows})
    tests = index_rows(files.read(SPOT_P_FILE), ("cohort", "metric", "arm"), SPOT_P_FILE)
    p.heading("a", 3, f"Matched spot benchmark · {n_slides} slides · {n_donors} donors · {len(COHORTS)} cohorts")
    spot_p = {}
    for i, metric in enumerate(SPOT_METRICS):
        means = np.stack([donor_scores(donors, cohort, ids[cohort], SPOT_ARMS, metric).mean(axis=1)
                          for cohort in COHORTS], axis=1)
        ax = p.axis((14, 102)[i], 11, 69, 23)
        grouped(ax, COHORTS, SPOT_ARMS, means)
        ax.set_ylabel(METRIC[metric])
        entries = {}
        for k, cohort in enumerate(COHORTS):
            entries[cohort] = {}
            for j, arm in enumerate(SPOT_ARMS[1:]):
                row = record(tests, (cohort, metric, arm))
                entry = p_entry(row, "Wilcoxon_p", "paired_donors")
                reported = (number(row, "paradigm_mean"), number(row, "comparator_mean"))
                if entry["n"] != n[cohort] or not np.allclose(reported, means[[0, j + 1], k], atol=1e-11):
                    raise ValueError(f"Donor summaries disagree with the paired Wilcoxon export: {row}")
                entries[cohort][arm] = entry
        spot_p[metric] = entries
        p_grid(p, (8, 96)[i], 48, n, entries)
    p.key(SPOT_ARMS, 12, 40, 6, kind="bar")
    p.text(8, 65, "Two-sided paired-donor Wilcoxon p versus AllocST · n in parentheses", 5)

    p.heading("b", 72, f"P08 spot-level protection · {n['P08']} donors")
    selected = [row for row in rows if row["cohort"] == "P08" and row["arm"] == SPOT]
    bias = max(abs(number(row, "delta_bias_mse")) for row in selected)
    p.text(11, 77, f"Maximum |Δ bias MSE| = {bias:.1f} on full optical support", 5.5)
    paired = {}
    for i, metric in enumerate((GRAPH, SPOT_METRICS[0])):
        left, right = donor_scores(donors, "P08", ids["P08"], (RIDGE_SPOT, SPOT), metric)
        ax = p.axis((15, 54)[i], 92, 28, 23)
        ax.plot([0, 1], np.stack((left, right)), color="#A7B0B8", lw=.6, zorder=1)
        ax.scatter(np.zeros_like(left), left, s=7, color=NEUTRAL, edgecolor=BLACK, lw=.25, zorder=3)
        ax.scatter(np.ones_like(right), right, s=9, color=BLUE, edgecolor=BLACK, lw=.25, zorder=3)
        ax.set_xlim(-.27, 1.27)
        ax.set_xticks((0, 1), ("Ridge", "AllocST"))
        ax.set_title(METRIC[metric], fontsize=6)
        y_ticks(ax, 3)
        entry = p_entry(record(tests, ("P08", metric, RIDGE_SPOT)), "Wilcoxon_p", "paired_donors")
        wins = int(np.count_nonzero(right > left))
        p.text((29, 68)[i], 122, f"{wins}/{entry['n']} wins · p = {p_label(entry)}", 5.5, ha="center")
        paired[metric] = dict(wins=wins, **entry)

    cells = index_rows((row for row in files.read(CELL_FILE) if row["slide"] == "xenium_lung"),
                       ("arm",), CELL_FILE)
    n_cells, = {exact_count(number(record(cells, (arm,)), "cells"), "cells") for arm in CELL_ARMS}
    p.heading("c", 72, f"Xenium lung niche · {n_cells:,} cells", x=92)
    x, g, gene = (np.asarray([number(record(cells, (arm,)), key) for arm in CELL_ARMS])
                  for key in ("Log_MSE", GRAPH, "Gene_PCC"))
    ax = p.axis(107, 84, 37, 27)
    for i, arm in enumerate(CELL_ARMS):
        _, color, marker = STYLE[arm]
        ax.scatter(x[i], g[i], color=color, marker=marker, edgecolor=BLACK, linewidth=.25, s=15, zorder=3)
    dominated = (x[:, None] >= x) & (g[:, None] <= g) & ((x[:, None] > x) | (g[:, None] < g))
    frontier = [i for i in np.argsort(x) if not dominated[i].any()]
    if len(frontier) > 1:
        ax.plot(x[frontier], g[frontier], color=GRAY, lw=.55, linestyle="--")
    ax.set(xlabel="Log MSE", ylabel=METRIC[GRAPH])
    ax.xaxis.set_major_locator(MaxNLocator(3))
    y_ticks(ax, 3)
    inset = p.axis(153, 86, 20, 23)
    for i, arm in enumerate(CELL_ARMS):
        inset.bar(i, gene[i], color=STYLE[arm][1], edgecolor=BLACK, lw=.25)
    inset.set_xticks([])
    inset.set_title("Gene PCC", fontsize=6)
    y_ticks(inset, 3)
    p.text(97, 119, f"AllocST niche · Log MSE {x[0]:.3f} · Graph SSIM {g[0]:.3f}", 5.5)
    p.key(CELL_ARMS, 94, 123, 3)
    p.results.update(spot_slides=n_slides, spot_donors=n_donors, spot_cohort_donors=n,
                     spot_wilcoxon=spot_p, p08_max_abs_delta_bias_mse=bias, p08_vs_ridge=paired,
                     lung_cells=n_cells, cell_pareto_arms=[CELL_ARMS[i] for i in frontier])
    return p


def boundary_table(files, source, archive):
    return index_rows((row for row in files.read(source) if row["archive"] == archive),
                      ("arm", "marker"), f"{source}, {archive}")


def map_grid(plate, roi, markers, arms, stats, top):
    pitch = float(roi["pixel_um"].item())
    size = 18.5
    for i, gene in enumerate(markers):
        y = top + 23.8 * i
        images = roi_maps(roi, gene, arms)
        norm = Normalize(0, float(images.max()))
        plate.text(5, y + 8, gene, 6, style="italic", weight="bold")
        for j, (arm, image) in enumerate(zip(arms, images)):
            x = 25 + j * (29 if len(arms) == 5 else 38.7)
            ax = plate.axis(x, y, size, size)
            mesh = draw_map(ax, image, pitch, norm)
            if i == j == 0:
                scale_bar(ax)
            r = number(record(stats, (arm, gene)), GRAD)
            label = f"r = {r:.4f}"
            if i == 0:
                label = f"{STYLE[arm][0]}  ·  {label}"
            ax.set_title(label, fontsize=5.5, pad=2)
        colorbar(plate, mesh, 160, y, size, "log1p mass")


def figure5(files):
    p = Plate(153)
    crc = read_roi(files, CRC_ROI, ROI_ARMS, 16)
    lung_arms = (GT, UNIFORM, PIXNET, AFFINE)
    lung = read_roi(files, LUNG_ROI, lung_arms, 13.75)
    p.heading("a", 3, "CRC tumor–stroma boundary · 256 × 256 µm · 16 µm bins")
    p.heading("b", 60, "Cross-organ Xenium lung · 256 × 256 µm · 13.75 µm bins")
    crc_stats = boundary_table(files, ROI_FILES[0], CRC_NPZ)
    lung_stats = boundary_table(files, ROI_FILES[0], LUNG_NPZ)
    map_grid(p, crc, ("EPCAM", "COL1A1"), ROI_ARMS, crc_stats, 13)
    map_grid(p, lung, ("EPCAM", "IL7R"), lung_arms, lung_stats, 70)

    common = (AFFINE, NO_HALO, PIXNET, DIRECT, UNIFORM)
    p.heading("c", 117, "Boundary concordance across all prespecified markers")
    panels = [
        ([crc_stats, boundary_table(files, ROI_FILES[1], CRC_NPZ)], crc["gene_symbols"].tolist()),
        ([boundary_table(files, ROI_FILES[2], CRC8_NPZ)], crc["gene_symbols"].tolist()),
        ([lung_stats, boundary_table(files, ROI_FILES[1], LUNG_NPZ)], lung["gene_symbols"].tolist()),
    ]
    labels = ("CRC 16 µm", "CRC 8 µm", "Lung 13.75 µm")
    for i, metric in enumerate((GRAD, SIGN)):
        values = []
        for stats, markers in panels:
            keys = [(arm, marker) for arm in common for marker in markers]
            means, _ = scores(stats, keys, metric)
            values.append(means.reshape(len(common), len(markers)).mean(axis=1))
        means = np.stack(values, axis=1) * (100 if metric == SIGN else 1)
        ax = p.axis((15, 103)[i], 125, 70, 16)
        grouped(ax, labels, common, means)
        ax.set_ylabel(METRIC[metric])
        y_ticks(ax, 3)
    p.key(common, 10, 147, 5, kind="bar")
    p.text(174, 147, "ROI titles report signed-gradient r", 5.5, ha="right")
    p.results.update(roi_markers=dict(zip(labels, [markers for _, markers in panels])),
                     figure5_rois_per_task=[len(stats) for stats, _ in panels])
    return p


FIGURES = (
    ("fig1_architecture_and_identifiability", figure1),
    ("fig2_highres_sota_benchmark", figure2),
    ("fig3_open_vocabulary_e3", figure3),
    ("fig4_multicohort_spot_and_cell_niche", figure4),
    ("fig5_pathology_roi_boundaries", figure5),
)
PANEL_MAP = (
    ("CRC EPCAM identifiability", "AllocST architecture", "Native 8 µm seed comparison"),
    ("Matched external high-resolution heads", "Multi-seed full-HVG results", "Native 8 µm octave spectrum"),
    ("Xenium unseen genes", "Visium HD query scaling", "Insertion, prediction I/O and mass"),
    ("Four-cohort donor-macro spot benchmark", "P08 paired donor results", "Lung cell-mask niche"),
    ("CRC 16 µm ROI", "Lung 13.75 µm ROI", "Marker-macro boundary metrics"),
)


def visible_text(fig):
    yield from fig.texts
    legends = list(fig.legends)
    for ax in fig.axes:
        yield ax.title
        yield from ax.texts
        if not ax.axison:
            continue
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
        for axis, bounds in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            if not axis.get_visible():
                continue
            yield axis.label
            yield axis.get_offset_text()
            low, high = sorted(bounds)
            # Tick objects can be visible even when the renderer discards them outside the view.
            for tick in axis.get_major_ticks():
                if low - 1e-10 <= tick.get_loc() <= high + 1e-10:
                    yield tick.label1
                    yield tick.label2
    for legend in legends:
        yield from legend.get_texts()


def validate_layout(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tolerance = .8 * fig.dpi / 72
    seen = []
    for artist in visible_text(fig):
        label = artist.get_text()
        if not artist.get_visible() or not label.strip():
            continue
        box = artist.get_window_extent(renderer)
        if (box.x0 < -tolerance or box.y0 < -tolerance
                or box.x1 > fig.bbox.x1 + tolerance or box.y1 > fig.bbox.y1 + tolerance):
            raise ValueError(f"{name}: text extends past the canvas: {label!r}")
        for other, prior in seen:
            overlap_x = min(box.x1, prior.x1) - max(box.x0, prior.x0)
            overlap_y = min(box.y1, prior.y1) - max(box.y0, prior.y0)
            if min(overlap_x, overlap_y) > tolerance:
                raise ValueError(f"{name}: overlapping text {other!r} and {label!r}")
        seen.append((label, box))


def render(plate, name):
    validate_layout(plate.fig, name)
    outputs = {}
    for suffix in ("svg", "png"):
        buffer = io.BytesIO()
        metadata = {"Creator": f"VirtualST figure generator {VERSION}", "Date": None} if suffix == "svg" else {}
        plate.fig.savefig(buffer, format=suffix, dpi=DPI, metadata=metadata)
        outputs[f"{name}.{suffix}"] = buffer.getvalue()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="check that every input exists and can be read")
    args = parser.parse_args()
    files = ResultFiles()
    try:
        files.preflight(name for names in FIGURE_INPUTS for name in names)
        if args.check_inputs:
            print("All required results files are readable.")
            return
        set_style()
        manifest = {
            "script": "scripts/36_render_publication_figures.py",
            "script_version": VERSION,
            "backend": "Matplotlib Agg",
            "preview_dpi": DPI,
            "assumptions_and_choices": ASSUMPTIONS,
            "figures": [],
        }
        outputs = {}
        for (name, make_figure), input_names, panels in zip(FIGURES, FIGURE_INPUTS, PANEL_MAP):
            plate = make_figure(files)
            try:
                rendered = render(plate, name)
            finally:
                plt.close(plate.fig)
            outputs.update(rendered)
            png = rendered[f"{name}.png"]
            manifest["figures"].append({
                "name": name,
                "files": list(rendered),
                "dimensions_mm": [180, plate.height],
                "png_dimensions_px": [int.from_bytes(png[i:i + 4], "big") for i in (16, 20)],
                "panels": dict(zip("abc", panels)),
                "inputs": [{"path": f"results/{path}", "sha256": files.digests[path]} for path in input_names],
                "annotations_from_data": plate.results,
            })
        bundle = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        OUTPUT.mkdir(exist_ok=True)
        for name, data in outputs.items():
            (OUTPUT / name).write_bytes(data)
        (OUTPUT / "manifest.json").write_text(bundle, encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {len(outputs)} figures and manifest.json to {OUTPUT}")


if __name__ == "__main__":
    main()



