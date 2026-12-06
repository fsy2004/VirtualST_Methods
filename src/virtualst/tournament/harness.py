"""Job 5 resident feature bank, prediction boundary and tournament evaluation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, fields
from importlib import import_module
from itertools import chain, combinations
import json
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4

import numpy as np
import torch
from sklearn import __version__ as sklearn_version
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from virtualst.eval import v4_metrics as metrics


SEED = 6342
RESAMPLES = 10_000
TOL = 1e-8
S1 = "S1_DualFM_MultiScale_Ridge"
S3 = "S3_Bilateral_UStat"
SUPER = "SuperRidge++"
SMOOTH = "Baseline_TRIPLEXMean_S3Within"
EXPRESSION = "expression_domain_ari"
PATHOLOGY = "pathology_domain_ari"
COHORTS = ("STNet", "P08", "HER2ST", "Meylan")
OBJECTIVES = ("top50_hvg_pcc", "top250_hvg_pcc", "total_mse", "bias_mse", "within_mse",
              "graph_ssim", "signed_edge_r", "residual_spot_pcc", "moran_abs_err")
CHANNELS = (("midnight", 1536), ("phikon", 1024))
WIDTH = 3 * 2 * 18 * sum(width for _, width in CHANNELS)
MIB = 2**20
PANEL_ONLY = "HVG panel supervision"
NONPANEL = "HVG panel and S3 nonpanel teacher"
ASSUMPTIONS = {
    "Geometry and features": "Native row order, 112/336/560 µm FP16 Dual-FM, 18 pixel-space stable nearest neighbors, 6 for scoring.",
    "Split and panel": "Five saved seed-42 donor folds and one all-STNet external refit. Ordered Job 2 HVG250, first 50 nested.",
    "Targets and support": "Native whole-assay log1p(CP10k), positive depth and measured columns for scoring only.",
    "Anchor fit": "Saved Job 2 ridge penalties and Job 3A bilateral settings. S3 restores the S1 mean in FP64. Fold-local preprocessing.",
    "Expression domains": "Fit-only K-means++ K=6, weighted equally by donor, slide and spot within their group. SD floor .1, seed 6342, five starts, 100 Lloyd steps, tol 1e-4.",
    "Pathology domains": "Independent labels require an explicitly registered source. Unannotated slides have null ARI.",
    "Inference": "Fit views omit in-fit S1/S3 anchors. Query views carry H&E features and frozen H&E predictions.",
    "Paired inference": "Equal slides per donor, 10,000 patient resamples, seed 6342 plus metric index. Raw arm minus baseline.",
    "Ranking": "Nine objectives and a common-support expression ARI front. HVG250 PCC Elo, 32 simultaneous sweeps, initial 1500, K=32, scale=400.",
    "Runtime": "Serial arms, CUDA-resident bank for the real runner, 256-row loading blocks, warm target ≤180 s.",
}


@dataclass(frozen=True, slots=True)
class HESlide:
    """Read-only tensor views in registered order. The query has no identity or assay."""

    xy_um: torch.Tensor
    neighbors: torch.Tensor
    midnight: torch.Tensor
    phikon: torch.Tensor
    z: torch.Tensor
    s1: torch.Tensor | None
    s3: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class FitSlide:
    donor: str
    he: HESlide
    y: torch.Tensor


@dataclass(frozen=True, slots=True)
class FoldBundle:
    """One fit scope. Only the driver has access to held slide identities and labels."""

    panel: tuple[str, ...]
    fit_donors: frozenset[str]
    slides: tuple[FitSlide, ...]
    seed: int

    def __post_init__(self):
        if not self.slides or {s.donor for s in self.slides} != self.fit_donors:
            raise ValueError("Fit slides disagree with the declared donor set")
        if not self.panel or len(set(self.panel)) != len(self.panel):
            raise ValueError("Expected a unique ordered output panel")
        for slide in self.slides:
            if slide.y.shape != (len(slide.he.xy_um), len(self.panel)):
                raise ValueError("Training targets disagree with H&E rows or panel")
            if slide.he.s1 is not None or slide.he.s3 is not None:
                raise ValueError("Fit views cannot contain in-fit anchors")


class CandidateArm(ABC):
    """Trusted plugin. State lives for one fit and inference must be slide-local.

    Clone shared inputs before mutation. Return a floating [spots, panel] tensor
    in the provided row and gene order. Use fit-only donor splits for selection.
    """

    @abstractmethod
    def fit_fold(self, fit: FoldBundle) -> None:
        ...

    @abstractmethod
    def predict_slide(self, he: HESlide) -> torch.Tensor:
        ...


@dataclass(frozen=True, slots=True)
class ArmSpec:
    factory: Callable[[], CandidateArm]
    version: str
    stratum: str
    recipe: str
    workspace_mib: int

    def receipt(self):
        return dict(version=self.version, stratum=self.stratum, recipe=self.recipe,
                    workspace_mib=self.workspace_mib,
                    factory=f"{self.factory.__module__}:{self.factory.__qualname__}")


ARM_REGISTRY: dict[str, ArmSpec] = {}


def register_arm(name, *, version, stratum, recipe, workspace_mib=0):
    """Decorator for named, versioned arms imported via the CLI's --arm-module."""
    def register(factory):
        if not name or name in ARM_REGISTRY or "," in name:
            raise ValueError(f"Invalid or duplicate arm name: {name!r}")
        if not version or not stratum or not recipe or workspace_mib < 0:
            raise ValueError(f"{name}: a version, stratum, recipe and valid workspace are required")
        ARM_REGISTRY[name] = ArmSpec(factory, version, stratum, recipe, workspace_mib)
        return factory
    return register


def load_plugins(modules):
    for module in modules:
        import_module(module)


class FrozenAnchor(CandidateArm):
    def fit_fold(self, fit):
        pass


@register_arm(S1, version="job3a", stratum=PANEL_ONLY, recipe="Frozen S1 prediction replay.")
class RidgeReplay(FrozenAnchor):
    def predict_slide(self, he):
        return he.s1


@register_arm(S3, version="job3a", stratum=NONPANEL, recipe="Frozen FP64 mean-aligned Job 3A S3 replay.")
class BilateralReplay(FrozenAnchor):
    def predict_slide(self, he):
        return he.s3


@register_arm(SMOOTH, version="smooth-placeholder-1", stratum=NONPANEL,
              recipe="Placeholder. S1 mean plus recentered S3 field with .25 uniform 6-NN smoothing, clamped at zero.")
class SmoothReplay(FrozenAnchor):
    def predict_slide(self, he):
        field = he.s3 - he.s3.mean(0)
        smooth = .75 * field + .25 * field[he.neighbors[:, :6]].mean(1)
        return (he.s1.double().mean(0) + smooth - smooth.mean(0)).clamp_min(0)


class MemoryBudget:
    def __init__(self, device, cap_mib=97887, reserve_mib=4096):
        self.device = torch.device(device)
        self.cap = cap_mib * MIB
        self.reserve = reserve_mib * MIB

    def snapshot(self):
        if self.device.type == "cpu":
            return {"cache_device": "cpu"}
        free, total = torch.cuda.mem_get_info(self.device)
        return dict(cache_device=str(self.device), gpu=torch.cuda.get_device_name(self.device),
                    total_bytes=total, free_bytes=free, cap_bytes=min(self.cap, total),
                    reserve_bytes=self.reserve, allocated_bytes=torch.cuda.memory_allocated(self.device),
                    reserved_bytes=torch.cuda.memory_reserved(self.device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))

    def admit(self, additional_bytes, label):
        if self.device.type == "cpu":
            return
        stat = self.snapshot()
        other = max(0, stat["total_bytes"] - stat["free_bytes"] - stat["reserved_bytes"])
        projected = max(stat["reserved_bytes"], stat["allocated_bytes"] + additional_bytes)
        if other + projected + self.reserve > stat["cap_bytes"]:
            raise MemoryError(f"{label}: projected device use {(other + projected + self.reserve) / MIB:.0f} MiB "
                              f"exceeds the {stat['cap_bytes'] / MIB:.0f} MiB cap")
        fraction = (stat["cap_bytes"] - other - self.reserve) / stat["total_bytes"]
        torch.cuda.set_per_process_memory_fraction(fraction, self.device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def artifact_identity(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def stable_neighbors(xy, count, block=256):
    """Tile the legacy float64 sort while preserving the exact distance tie order."""
    xy = np.asarray(xy, dtype=np.float64)
    count = min(count, len(xy) - 1)
    ordered = np.empty((len(xy), count), dtype=np.int64)
    for start in range(0, len(xy), block):
        stop = min(start + block, len(xy))
        diff = xy[start:stop, None] - xy[None]
        distance = np.einsum("ijk,ijk->ij", diff, diff)
        distance[np.arange(stop - start), np.arange(start, stop)] = np.inf
        ordered[start:stop] = np.argsort(distance, axis=1, kind="stable")[:, :count]
    return ordered


class ResidentFeatureBank:
    """One C-order FP16 slab per slide, compatible with the legacy bank API."""

    def __init__(self, slides, root, ledger, budget, block=256):
        self.vectors, self.neighbors, self.morphology, self.graphs, self.xy_um = {}, {}, {}, {}, {}
        self.sources = {}
        self.disk_bytes = self.h2d_bytes = self.tensor_bytes = self.files_opened = 0
        indexed = {(r["cohort"], r["slide"]): r for r in ledger["slides"]}
        if len(indexed) != len(slides) or len(indexed) != len(ledger["slides"]):
            raise ValueError("Feature ledger and geometry slide inventory disagree")
        if len({s.name for s in slides}) != len(slides):
            raise ValueError("Legacy bank requires globally unique slide keys")
        budget.admit(sum(len(s.ids) for s in slides) * WIDTH * 2 + 256 * MIB, "resident features")
        device = budget.device
        pinned = []
        if device.type == "cuda":
            pinned = [(torch.empty((block, 3 * 2 * 18 * CHANNELS[0][1]), dtype=torch.float16,
                                   pin_memory=True), torch.cuda.Event()) for _ in range(2)]
        pending = [False] * len(pinned)
        for slide in slides:
            name = slide.name
            path = root / slide.cohort / name
            files = [path / f for f in ("receipt.json", "ids.npy", "xy.npy", "midnight.npy", "phikon.npy")]
            receipt = read_json(files[0])
            registered = indexed[slide.cohort, name]
            keys = ("cohort", "slide", "patient", "spots", "revisions", "fov_um", "bytes")
            if (any(receipt[k] != registered[k] for k in keys) or receipt["patient"] != slide.patient
                    or receipt["spots"] != len(slide.ids) or receipt["fov_um"] != [112, 336, 560]
                    or not np.isclose(receipt["mpp"], slide.mpp, rtol=1e-12, atol=0)
                    or not np.isclose(receipt["mpp"], registered["mpp"], rtol=1e-12, atol=0)):
                raise ValueError(f"{name}: feature receipt differs from geometry or Job 2")
            for file, values in zip(files[1:3], (slide.ids, slide.xy)):
                if not np.array_equal(np.load(file, allow_pickle=False), values):
                    raise ValueError(f"{name}: mismatched feature row order in {file.name}")
            source = [artifact_identity(file) for file in files]
            if sum(r["bytes"] for r in source[3:]) != receipt["bytes"]:
                raise ValueError(f"{name}: encoder file sizes differ from Job 2")
            self.sources[name] = source
            self.files_opened += len(files)
            self.disk_bytes += receipt["bytes"]
            flat = self.vectors[name] = torch.empty((len(slide.ids), WIDTH), device=device, dtype=torch.float16)
            size = flat.numel() * flat.element_size()
            self.tensor_bytes += size
            self.h2d_bytes += size if pinned else 0
            offset = 0
            for file, (_, width) in zip(files[3:], CHANNELS):
                mapped = np.load(file, mmap_mode="r", allow_pickle=False)
                try:
                    if mapped.shape != (len(flat), 3, 2, 18, width) or mapped.dtype != np.float16:
                        raise ValueError(f"{file}: invalid encoder shape or dtype")
                    if not mapped.flags.c_contiguous:
                        raise ValueError(f"{file}: expected C-order features")
                    vectors = mapped.reshape(len(flat), -1)
                    columns = vectors.shape[1]
                    for index, start in enumerate(range(0, len(flat), block)):
                        values = vectors[start:start + block]
                        dest = flat[start:start + len(values), offset:offset + columns]
                        if pinned:
                            slot = index % len(pinned)
                            buf, event = pinned[slot]
                            if pending[slot]:
                                event.synchronize()
                            staging = buf[:len(values), :columns]
                            np.copyto(staging.numpy(), values)
                            dest.copy_(staging, non_blocking=True)
                            event.record(torch.cuda.current_stream(device))
                            pending[slot] = True
                        else:
                            np.copyto(dest.numpy(), values)
                    offset += columns
                finally:
                    mapped._mmap.close()
            nn = stable_neighbors(slide.xy, 18)
            self.neighbors[name] = torch.as_tensor(nn, device=device)
            self.xy_um[name] = torch.as_tensor(np.asarray(slide.xy, dtype=np.float64) * slide.mpp, device=device)
            midnight, _ = self.encoder_views(name)
            cls = self.morphology[name] = midnight[:, 0, 1, 0].float().cpu().numpy()
            self.graphs[name] = metrics.physical_edges(nn[:, :6], cls)
        budget.sync()
        if self.disk_bytes != ledger["bytes"]:
            raise ValueError("Resident feature bytes disagree with Job 2")

    def dual(self, name):
        return self.vectors[name]

    def encoder_views(self, name):
        flat = self.vectors[name]
        m = 3 * 2 * 18 * CHANNELS[0][1]
        return (flat[:, :m].view(len(flat), 3, 2, 18, CHANNELS[0][1]),
                flat[:, m:].view(len(flat), 3, 2, 18, CHANNELS[1][1]))

    def he(self, name, z, s1=None, s3=None):
        return HESlide(self.xy_um[name], self.neighbors[name], *self.encoder_views(name), z, s1, s3)


@dataclass(frozen=True, slots=True)
class DomainCodebook:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray

    @classmethod
    def fit(cls, bundle):
        multiplicity = Counter(s.donor for s in bundle.slides)
        x = np.concatenate([s.y.detach().cpu().numpy() for s in bundle.slides], dtype=np.float64)
        w = np.concatenate([np.full(len(s.y), 1 / (len(multiplicity) * multiplicity[s.donor] * len(s.y)))
                            for s in bundle.slides])
        mean = np.average(x, axis=0, weights=w)
        x -= mean
        scale = np.sqrt(np.average(np.square(x), axis=0, weights=w)).clip(min=.1)
        x /= scale
        model = KMeans(n_clusters=6, init="k-means++", random_state=SEED, n_init=5,
                       max_iter=100, algorithm="lloyd", tol=1e-4)
        model.fit(np.ascontiguousarray(x), sample_weight=w)
        return cls(mean, scale, model.cluster_centers_)

    def assign(self, values, available):
        x = (np.asarray(values, dtype=np.float64) - self.mean[available]) / self.scale[available]
        centers = self.centers[:, available]
        distances = np.square(x[:, None, :] - centers[None, :, :]).sum(2)
        return distances.argmin(1)


@dataclass(frozen=True, slots=True)
class PathologyLabels:
    source: str
    version: str
    by_spot: dict[str, str]


@dataclass(frozen=True, slots=True)
class ScorePlan:
    """Private truth and native assay support, inaccessible through CandidateArm."""

    eligible: np.ndarray
    available: np.ndarray
    truth: np.ndarray
    graph: metrics.TissueGraph
    mean: np.ndarray
    ranges: np.ndarray
    top50: np.ndarray
    codebook: DomainCodebook
    truth_domains: np.ndarray
    row: dict
    pathology_mask: np.ndarray | None = None
    pathology_truth: np.ndarray | None = None

    @classmethod
    def build(cls, slide, assay, panel, reference, bank, codebook, pathology=None):
        from virtualst.data.dualfm_assays import target

        truth, available = target(assay, panel)
        eligible = assay.depth > 0
        if not available.any() or eligible.sum() < 2:
            raise ValueError(f"{slide.name}: insufficient measured genes or positive-depth rows")
        name = slide.name
        graph = bank.graphs[name]
        if not eligible.all():
            graph = metrics.physical_edges(stable_neighbors(slide.xy[eligible], 6),
                                           bank.morphology[name][eligible])
        truth = truth[eligible]
        domain = codebook.assign(truth, available)
        row = dict(slide=name, patient=slide.patient, spots=int(eligible.sum()), predicted_spots=len(eligible),
                   zero_library_excluded_from_scoring=int((~eligible).sum()) - len(assay.missing_spots),
                   missing_native_assay_spots=list(assay.missing_spots),
                   assayed_hvgs=np.asarray(panel)[available].tolist(), assayed_hvg50=int(available[:50].sum()))
        lab_mask = labs = None
        if pathology is not None:
            all_ids = list(map(str, slide.ids))
            if not pathology.source or not pathology.version or not set(pathology.by_spot) <= set(all_ids):
                raise ValueError(f"{name}: invalid pathology source or spot alignment")
            # Independent pathology may annotate any registered H&E row, including unscored RNA rows.
            lab_mask = np.array([s in pathology.by_spot for s in all_ids])
            labs = np.array([pathology.by_spot[s] for s, keep in zip(all_ids, lab_mask) if keep])
            row["pathology"] = dict(source=pathology.source, version=pathology.version,
                                    labeled_spots=int(lab_mask.sum()), registered_spots=len(all_ids))
        mean, ranges = reference
        return cls(eligible, available, truth, graph, mean[available], ranges[available],
                   (np.arange(len(panel)) < 50)[available], codebook, domain, row, lab_mask, labs)

    def score(self, prediction):
        pred = prediction[self.eligible][:, self.available]
        stats, by_gene = metrics.slide_metrics(pred, self.truth, self.graph, self.mean, self.ranges, self.top50)
        if not np.isclose(stats["total_mse"], stats["bias_mse"] + stats["within_mse"], rtol=1e-10):
            raise FloatingPointError(f"{self.row['slide']}: MSE decomposition failed")
        expr, expr_info = domain_ari(self.truth_domains, self.codebook.assign(pred, self.available))
        path, path_info = None, {"reason": "no_registered_pathology"}
        if self.pathology_mask is not None:
            labeled = prediction[self.pathology_mask][:, self.available]
            path, path_info = domain_ari(self.pathology_truth, self.codebook.assign(labeled, self.available))
        stats.update({EXPRESSION: expr, PATHOLOGY: path})
        return stats, by_gene, {EXPRESSION: expr_info, PATHOLOGY: path_info}


def domain_ari(truth, prediction):
    classes = len(np.unique(truth))
    info = dict(spots=len(truth), observed_classes=classes, predicted_classes=len(np.unique(prediction)))
    if len(truth) < 2 or classes < 2:
        return None, {**info, "reason": "fewer_than_two_spots_or_observed_classes"}
    return float(adjusted_rand_score(truth, prediction)), info


@dataclass(frozen=True, slots=True)
class Query:
    he: HESlide
    cohort: str
    score: ScorePlan


@dataclass(frozen=True, slots=True)
class Partition:
    name: str
    fit: FoldBundle
    query: tuple[Query, ...]
    receipt: dict

    def __post_init__(self):
        if not self.query or self.fit.fit_donors & {q.score.row["patient"] for q in self.query}:
            raise ValueError(f"{self.name}: missing queries or overlapping fit and held donors")


def _same_keys(actual, expected, label):
    if set(actual) != set(expected) or len(actual) != len(expected):
        raise ValueError(f"{label}: unexpected membership")


def job3_rows(job3):
    return {"STNet": [row for fold in job3["folds"] for row in fold["slides"]],
            **job3["external_refit"]["slides"]}


def check_ledgers(job2, job3):
    """Validate the saved fit/held and panel contract without accessing raw caches."""
    if job2["status"] != "complete" or job3["status"] != "complete":
        raise ValueError("Completed Job 2 and Job 3A reports are required")
    if [r["fold"] for r in job2["folds"]] != list(range(1, 6)) or [
            r["fold"] for r in job3["folds"]] != list(range(5)):
        raise ValueError("Expected five ordered saved donor folds")
    all_donors = set(chain.from_iterable(r["held_patients"] for r in job2["folds"]))
    if len(all_donors) != 23 or sum(len(r["held_patients"]) for r in job2["folds"]) != 23:
        raise ValueError("Expected exactly one held fold per STNet donor")
    pairs = [*zip(job2["folds"], job3["folds"]), (job2["external_refit"], job3["external_refit"])]
    for left, right in pairs:
        if left["panel"] != right["panel"] or len(set(left["panel"])) != 250:
            raise ValueError("Ordered Job 2 and Job 3A panels differ")
        for key in ("train_patients", "held_patients"):
            if left.get(key) != right.get(key):
                raise ValueError(f"Job 2 and Job 3A disagree on {key}")
        if "fold" in left:
            fit, held = set(left["train_patients"]), set(left["held_patients"])
            inner_val = set(left["inner_validation_patients"])
            if fit != all_donors - held or len(inner_val) != 3 or not inner_val <= fit:
                raise ValueError("Invalid saved outer/inner donor scope")
            if len(set(left["inner_panel"])) != 250:
                raise ValueError("Invalid saved inner panel")
            if [r["slide"] for r in left["slides"]] != [r["slide"] for r in right["slides"]]:
                raise ValueError("Job 2 and Job 3A disagree on held slide order")
    rows = job3_rows(job3)
    _same_keys(rows, COHORTS, "Job 3A external cohorts")
    for cohort, saved in job2["external_refit"]["slides"].items():
        if [r["slide"] for r in saved] != [r["slide"] for r in rows[cohort]]:
            raise ValueError(f"{cohort}: Job 2 and Job 3A held slide order differs")
    ledger = job2["feature_extraction"]
    indexed = {(r["cohort"], r["slide"]): r for r in ledger["slides"]}
    if len(ledger["slides"]) != 83 or len(indexed) != 83 or ledger["bytes"] != 44_343_542_528:
        raise ValueError("Feature inventory must be the full 83-slide Job 2 extraction")
    _same_keys([(c, r["slide"]) for c, group in rows.items() for r in group], indexed,
               "Job 3A vs Job 2 feature inventory")
    for c, group in rows.items():
        for row in group:
            r = indexed[c, row["slide"]]
            if r["spots"] != row["predicted_spots"] or r["patient"] != row["patient"]:
                raise ValueError(f"{row['slide']}: Job 2 and Job 3A spot or patient identity differs")
    return rows


def validate_membership(fit, held, inner, val, row, published):
    if not fit or not held or {s.patient for s in fit} & {s.patient for s in held}:
        raise ValueError("Empty partition or fit/held donor overlap")
    if [s.name for s in held] != [s["slide"] for s in published]:
        raise ValueError("Loaded held slide order differs from Job 3A")
    if "fold" in row:
        for slides, key in ((fit, "train_patients"), (held, "held_patients"),
                            (val, "inner_validation_patients")):
            if sorted({s.patient for s in slides}) != row[key]:
                raise ValueError(f"Loaded partition disagrees with {key}")
        if {s.patient for s in inner} & {s.patient for s in val}:
            raise ValueError("Inner fit contains validation donors")


def atomic_write(path, write, *, binary=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    options = {} if binary else dict(encoding="utf-8")
    try:
        with temp.open("wb" if binary else "w", **options) as handle:
            write(handle)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda stream: json.dump(payload, stream, ensure_ascii=False, allow_nan=False))


def _check_tensor_bank(values, slides, columns, label, dtype):
    _same_keys(values, [s.name for s in slides], label)
    for s in slides:
        x = values[s.name]
        if (not isinstance(x, torch.Tensor) or x.shape != (len(s.ids), columns)
                or x.dtype != dtype or not bool(torch.isfinite(x).all())):
            raise ValueError(f"{s.name}: invalid {label} values")


def _ridge_anchors(path, bank, fit, held, panel, y, penalty, cache, budget):
    from virtualst.baselines.dualfm_ridge import fit_full_ridge

    expected = dict(panel=list(panel), fit=[s.name for s in fit], held=[s.name for s in held])
    slides = [*fit, *held]
    lineage = dict(spot_ids={s.name: s.ids.tolist() for s in slides}, penalties=penalty,
                   feature_sources={s.name: bank.sources[s.name] for s in slides})
    existing = path if path.is_file() else cache
    if existing.is_file():
        data = torch.load(existing, map_location="cpu", weights_only=True)
        identity = expected if existing == path else {**expected, **lineage}
        if any(data.get(k) != v for k, v in identity.items()):
            raise ValueError(f"{existing}: ordered S1 membership, panel or ancestry differs")
        anchors = data["anchors"]
        source = artifact_identity(existing)
        if existing == cache:
            source["regenerated"] = True
    else:
        budget.admit(32_768 * MIB, "S1 refit workspace")
        model, _ = fit_full_ridge(bank.dual, y, fit, fixed=penalty)
        with torch.no_grad():
            anchors = {s.name: model(bank.dual(s.name)).cpu() for s in slides}
        data = dict(**expected, **lineage, anchors=anchors)
        atomic_write(cache, lambda handle: torch.save(data, handle), binary=True)
        source = {**artifact_identity(cache), "regenerated": True}
    _check_tensor_bank(anchors, slides, len(panel), "S1", torch.float32)
    return {k: v.to(budget.device) for k, v in anchors.items()}, source


def _embedding(path, cache, bank, fit, held, budget):
    from virtualst.data.dualfm_spectral import morphology_basis

    slides = [*fit, *held]
    lineage = dict(fit=[s.name for s in fit], held=[s.name for s in held],
                   spot_ids={s.name: s.ids.tolist() for s in slides},
                   feature_sources={s.name: bank.sources[s.name] for s in slides})
    if path.is_file():
        z, e = torch.load(path, map_location="cpu", weights_only=True)
        source = artifact_identity(path)
    elif cache.is_file():
        data = torch.load(cache, map_location="cpu", weights_only=True)
        if data["lineage"] != lineage:
            raise ValueError(f"{cache}: embedding ancestry differs")
        z, e = data["embedding"], data["eigenvalues"]
        source = {**artifact_identity(cache), "regenerated": True}
    else:
        budget.admit(26_624 * MIB, "morphology projection workspace")
        z, e = morphology_basis(bank.dual, fit, held)
        values = dict(lineage=lineage, embedding={k: v.cpu() for k, v in z.items()},
                      eigenvalues=e.cpu())
        atomic_write(cache, lambda handle: torch.save(values, handle), binary=True)
        source = {**artifact_identity(cache), "regenerated": True}
    _check_tensor_bank(z, slides, 256, "morphology embedding", torch.float32)
    if e.shape != (256,) or e.dtype != torch.float32 or not bool(torch.isfinite(e).all() & (e > 0).all()):
        raise ValueError(f"{path}: invalid morphology eigenvalues")
    return {k: v.to(budget.device) for k, v in z.items()}, e.cpu(), source


def prepare_real(args, legacy, budget, scratch):
    """Resolve the exact Job 2/3A lineage and materialize six H&E fit/query views."""
    from virtualst.baselines.dualfm_bilateral import BilateralSpec, fit_bilateral, spatial_design
    from virtualst.data.dualfm_assays import assay_audit, load_assay
    from virtualst.data.dualfm_spectral import transcriptome_basis
    from virtualst.eval.dualfm_job3 import gene_bridge, her2st_assay
    from virtualst.models.dualfm_copir import align_mean

    tick = time.monotonic()
    job2, job3 = read_json(args.job2_report), read_json(args.job3_report)
    published = check_ledgers(job2, job3)
    training, external, queries, assays = legacy["inputs"](args)
    all_slides = [*training, *queries]
    _same_keys([s.name for s in all_slides], [r["slide"] for g in published.values() for r in g],
               "loaded score geometry")
    bench = legacy["bench"]
    ridge_and_embed = list(legacy["partitions"](job2, training, queries))
    for idx, (name, row, fit, held, inner, val, _) in enumerate(ridge_and_embed):
        order = [r for c in COHORTS[1:] for r in published[c]] if name == "external" else job3["folds"][idx]["slides"]
        validate_membership(fit, held, inner, val, row, order)

    mapping = gene_bridge(args.job3a / "hgnc.tsv")
    external_assays = {
        s.name: her2st_assay(s, mapping) if s.cohort == "HER2ST" else load_assay(s, args.work / "assays")
        for s in queries
    }
    measured = {**assays, **external_assays}
    audits = {c: [assay_audit(measured[s.name])
                  for s in (training if c == "STNet" else external[c])] for c in COHORTS}
    for cohort, rows in audits.items():
        saved = {r["slide"]: r for r in job3["native_assay_audit"][cohort]}
        _same_keys([r["slide"] for r in rows], saved, f"{cohort} native assay audit")
        for row in rows:
            prior = saved[row["slide"]]
            for key in ("patient", "shape", "max_count", "zero_library_spots", "missing_native_assay_spots"):
                if row[key] != prior[key]:
                    raise ValueError(f"{cohort}/{row['slide']}: native assay audit differs on {key}")
            for key in ("zero_fraction", "library_size_quantiles"):
                if not np.allclose(row[key], prior[key], rtol=0, atol=1e-9):
                    raise ValueError(f"{cohort}/{row['slide']}: native assay audit differs on {key}")
    # Preserve original sample/assay lineage for resume using paths, sizes and mtimes.
    source_files = [args.job2_report, args.job3_report, args.job3a / "hgnc.tsv"]
    labels = {}
    if args.pathology_labels is not None:
        source_files.append(args.pathology_labels)
        data = read_json(args.pathology_labels)
        registered = {(s.cohort, s.name) for s in all_slides}
        for cohort, sections in data.items():
            for name, label in sections.items():
                if (cohort, name) not in registered:
                    raise ValueError(f"Pathology labels reference unknown slide {cohort}/{name}")
                labels[cohort, name] = PathologyLabels(**label)
    for s in all_slides:
        if s.cohort == "HER2ST":
            source_files.append(s.assay)
        else:
            cache = args.work / "assays" / s.cohort / s.name
            source_files.extend([cache / "meta.npz", cache / "counts.npz"])
    bank = ResidentFeatureBank(all_slides, args.work / "features", job2["feature_extraction"], budget)
    cold = time.monotonic() - tick
    tick = time.monotonic()
    partitions = []
    for idx, (name, row, fit, held, inner, val, penalty) in enumerate(ridge_and_embed):
        panel = tuple(row["panel"])
        y = bench.train_targets(fit, assays, panel)
        ridge_path = args.job3a / f"{name}_ridge.pt"
        embed_path = (args.job3a / "external_all_cohorts.pt" if name == "external"
                      else args.work / "benchmark" / f"outer{row['fold']}.pt")
        s1, ridge_source = _ridge_anchors(ridge_path, bank, fit, held, panel, y, penalty,
                                          scratch / f"{name}_ridge.pt", budget)
        z, e, embed_source = _embedding(embed_path, scratch / f"{name}_embedding.pt", bank,
                                        fit, held, budget)
        budget.admit(2_048 * MIB, "S3 construction")
        meta = row["context_arms"] if name == "external" else row["context_arms"]["outer"]
        teacher, genes, _ = transcriptome_basis(fit, assays, panel)
        if genes != meta["transcriptome_genes"]:
            raise ValueError(f"{name}: reconstructed S3 teacher gene order differs from producer")
        design = spatial_design([*fit, *held], z, bank.neighbors)
        predictions, _, _ = fit_bilateral(design, y, teacher, fit, fixed=BilateralSpec(**meta["bilateral"]))
        s3 = {k: align_mean(v, s1[k].double().mean(0)) for k, v in predictions.items()}
        del teacher, design, predictions
        _check_tensor_bank(s3, [*fit, *held], len(panel), "S3", torch.float64)
        bundle = FoldBundle(panel, frozenset(s.patient for s in fit),
                            tuple(FitSlide(s.patient, bank.he(s.name, z[s.name]), y[s.name]) for s in fit),
                            SEED + idx)
        reference = bench.patient_training_reference(fit, y)
        codebook = DomainCodebook.fit(bundle)
        scoring = external_assays if name == "external" else assays
        query = tuple(Query(bank.he(s.name, z[s.name], s1[s.name], s3[s.name]), s.cohort,
                            ScorePlan.build(s, scoring[s.name], panel, reference, bank, codebook,
                                            labels.get((s.cohort, s.name))))
                      for s in held)
        receipt = dict(name=name, panel=list(panel), seed=bundle.seed, fit=[s.name for s in fit],
                       held=[s.name for s in held], fit_donors=sorted(bundle.fit_donors),
                       held_donors=sorted({s.patient for s in held}),
                       inner_fit=[s.name for s in inner], inner_validation=[s.name for s in val],
                       inner_panel=row.get("inner_panel"), inner_seed=42 + row["fold"] if inner else None,
                       ordered_ids={s.name: s.ids.tolist() for s in [*fit, *held]},
                       ridge_source=ridge_source, ridge_penalties=penalty,
                       embedding_source=embed_source, embedding_eigenvalues=e.tolist(),
                       bilateral=meta["bilateral"], s3_teacher_genes=genes,
                       domain_codebook=dict(mean=codebook.mean.tolist(), scale=codebook.scale.tolist(),
                                            centers=codebook.centers.tolist(), sklearn=sklearn_version))
        partitions.append(Partition(name, bundle, query, receipt))
    budget.sync()
    inventory = dict(slides=len(all_slides), predicted_spots=sum(len(s.ids) for s in all_slides),
                     scored_spots=sum(r["spots"] for group in published.values() for r in group),
                     feature_bytes=bank.tensor_bytes, feature_disk_bytes=bank.disk_bytes,
                     feature_files_opened=bank.files_opened, initial_h2d_bytes=bank.h2d_bytes,
                     features=bank.sources, native_assays=audits, sources=[artifact_identity(p) for p in source_files],
                     paths=dict(root=str(args.root), work=str(args.work), job3a=str(args.job3a)))
    if (inventory["predicted_spots"], inventory["scored_spots"], bank.tensor_bytes) != (
            80_193, 80_178, 44_343_521_280):
        raise ValueError("Unexpected tournament coverage or resident FP16 payload")
    return partitions, inventory, published, dict(cold_load_seconds=cold, anchor_seconds=time.monotonic() - tick)


def check_score_parity(records, published, arm, atol=1e-6):
    """Validate support, undefinedness, all 11 scalar metrics and gene diagnostics."""
    support = ("patient", "spots", "predicted_spots", "zero_library_excluded_from_scoring",
               "missing_native_assay_spots", "assayed_hvgs", "assayed_hvg50")
    largest = 0.0
    for cohort, expected in published.items():
        observed = records[cohort]
        if [r["slide"] for r in observed] != [r["slide"] for r in expected]:
            raise ValueError(f"{arm}/{cohort}: score slide order differs from Job 3A")
        for actual, saved in zip(observed, expected):
            if any(actual.get(k, []) != saved.get(k, []) for k in support):
                raise ValueError(f"{arm}/{actual['slide']}: score support differs from Job 3A")
            stats, ref = actual["scores"][arm], saved["scores"][arm]
            by_gene = "by_gene_ordered_as_assayed_hvgs"
            for key in metrics.METRICS:
                error = _parity_error(stats[key], ref[key], atol, f"{arm}/{actual['slide']}/{key}")
                largest = max(largest, error)
            for key in ("pcc", "mse"):
                values, reference = actual[by_gene][arm][key], saved[by_gene][arm][key]
                if len(values) != len(reference):
                    raise ValueError(f"{arm}/{actual['slide']}: gene diagnostic length differs")
                for a, b in zip(values, reference):
                    _parity_error(a, b, atol + 1e-12, f"{arm}/{actual['slide']}/gene_{key}")
    return dict(status="passed", max_abs_metric_difference=largest)


def _parity_error(a, b, atol, label):
    if a is None and b is None:
        return 0.0
    if a is None or b is None or not abs(a - b) <= atol:
        raise ValueError(f"{label}: metric parity failed ({a!r} vs {b!r})")
    return abs(a - b)


def patient_tables(records):
    patients = {cohort: metrics.average_records(rows) for cohort, rows in records.items() if rows}
    return patients, {cohort: metrics.macro_scores(rows) for cohort, rows in patients.items()}


def replay_job3(job3):
    """Recompute published patient/macros and S3–S1 bootstrap from saved slide scores."""
    rows = job3_rows(job3)
    patients, macro = patient_tables(rows)
    paired = {c: metrics.paired_bootstrap(p, S3, S1, SEED, n_resamples=RESAMPLES)
              for c, p in patients.items()}
    return patients, macro, paired


def paired_comparison(patients, arm, baseline):
    if not patients or any(arm not in p or baseline not in p for p in patients.values()):
        return {"status": "pending", "reason": "baseline_or_paired_coverage_unavailable"}
    result = metrics.paired_bootstrap(patients, arm, baseline, SEED, n_resamples=RESAMPLES)
    for offset, endpoint in enumerate((EXPRESSION, PATHOLOGY), start=len(metrics.METRICS)):
        pairs = [(row[arm].get(endpoint), row[baseline].get(endpoint)) for row in patients.values()]
        delta = np.array([a - b for a, b in pairs if a is not None and b is not None])
        if len(delta):
            rng = np.random.default_rng(SEED + offset)
            draws = delta[rng.integers(len(delta), size=(RESAMPLES, len(delta)))].mean(1)
            result[endpoint] = dict(delta=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                                    wins=int((delta > TOL).sum()), ties=int((np.abs(delta) <= TOL).sum()),
                                    n=len(delta))
    for endpoint in (*metrics.METRICS, EXPRESSION, PATHOLOGY):
        ids = [donor for donor, row in patients.items()
               if row[arm].get(endpoint) is not None and row[baseline].get(endpoint) is not None]
        result.setdefault(endpoint, {"reason": "no_paired_defined_metric", "n": 0})["donors"] = ids
    return {"status": "complete", "metrics": result}


def pareto_front(values, objectives=OBJECTIVES):
    vectors = {arm: {k: scores.get(k) for k in objectives} for arm, scores in values.items()}
    eligible = {a: np.array([(-1 if k in metrics.LOWER else 1) * row[k] for k in objectives])
                for a, row in vectors.items() if all(v is not None and np.isfinite(v) for v in row.values())}
    dominators = {a: [b for b, y in eligible.items() if b != a and
                      np.all(y >= x - TOL) and np.any(y > x + TOL)] for a, x in eligible.items()}
    return dict(objectives=list(objectives), vectors=vectors, dominators=dominators,
                front=[a for a in eligible if not dominators[a]],
                ineligible=[a for a in vectors if a not in eligible])


def batch_elo(patients_by_cohort, arms):
    """One balanced outcome per pair, followed by 32 simultaneous rating sweeps."""
    endpoint = "top250_hvg_pcc"
    arms = sorted(arms)
    eligible = [a for a in arms if all(rows and all(
        row.get(a, {}).get(endpoint) is not None and np.isfinite(row[a][endpoint])
        for row in rows.values()) for rows in patients_by_cohort.values())]
    games = []
    for a, b in combinations(eligible, 2):
        cohorts = {}
        for cohort, rows in patients_by_cohort.items():
            delta = np.array([r[a][endpoint] - r[b][endpoint] for r in rows.values()])
            cohorts[cohort] = dict(outcome=float(np.where(np.abs(delta) <= TOL, .5, delta > 0).mean()),
                                   donors=len(delta))
        games.append(dict(a=a, b=b, cohorts=cohorts,
                          outcome=float(np.mean([row["outcome"] for row in cohorts.values()]))))
    ratings = dict.fromkeys(eligible, 1500.0)
    for _ in range(32):
        step = dict.fromkeys(eligible, 0.0)
        for game in games:
            a, b = game["a"], game["b"]
            expected = 1 / (1 + 10**((ratings[b] - ratings[a]) / 400))
            change = 32 * (game["outcome"] - expected) / (len(eligible) - 1)
            step[a] += change
            step[b] -= change
        ratings = {a: rating + step[a] for a, rating in ratings.items()}
    table = []
    for i, arm in enumerate(sorted(eligible, key=lambda a: (-ratings[a], a)), start=1):
        rank = table[-1]["rank"] if table and abs(table[-1]["rating"] - ratings[arm]) <= TOL else i
        table.append(dict(arm=arm, rank=rank, rating=ratings[arm]))
    return dict(arm_order=eligible, ineligible=[a for a in arms if a not in eligible],
                games=games, ratings=table, initial=1500, scale=400, k=32, sweeps=32)


def _ranking(patients, macro, arms, records):
    def scope(cohorts):
        scores = {a: {k: None if any(macro[c][a].get(k) is None for c in cohorts) else
                      float(np.mean([macro[c][a][k] for c in cohorts]))
                      for k in (*OBJECTIVES, EXPRESSION)} for a in arms}
        supporting = {a: {(c, row["slide"]) for c in cohorts for row in records[c]
                          if row["scores"][a].get(EXPRESSION) is not None} for a in arms}
        common = len({frozenset(v) for v in supporting.values()}) == 1
        domain = pareto_front(scores, (*OBJECTIVES, EXPRESSION)) if common else None
        return dict(native=pareto_front(scores), with_expression_domain=domain), batch_elo(
            {c: patients[c] for c in cohorts}, arms)

    pairs = {c: scope((c,)) for c in macro}
    pairs["cross_cohort"] = scope(tuple(macro))
    return ({k: v[0] for k, v in pairs.items()}, {k: v[1] for k, v in pairs.items()})


def ranking_tables(patients, macro, completed, records):
    pareto, elo = {}, {}
    for stratum in sorted({ARM_REGISTRY[a].stratum for a in completed}):
        arms = [a for a in completed if ARM_REGISTRY[a].stratum == stratum]
        pareto[stratum], elo[stratum] = _ranking(patients, macro, arms, records)
    return pareto, elo


def _versions(tensors):
    return tuple(x._version for x in tensors)


def _he_tensors(he):
    return (x for field in fields(HESlide) if (x := getattr(he, field.name)) is not None)


class SharedInputMutation(RuntimeError):
    pass


def seal_arm(partitions, name, budget):
    """Run all fits and seal owning CPU copies before any held-label scoring."""
    spec = ARM_REGISTRY[name]
    full = {}
    timings = dict(fit_seconds=0.0, predict_seconds=0.0, copy_seconds=0.0, warm_feature_disk_bytes=0)
    shared = tuple(chain.from_iterable(chain(
        (chain(_he_tensors(s.he), (s.y,)) for p in partitions for s in p.fit.slides),
        (_he_tensors(q.he) for p in partitions for q in p.query),
    )))
    versions = _versions(shared)
    if budget.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(budget.device)
    try:
        for part in partitions:
            budget.admit(spec.workspace_mib * MIB, f"{name}/{part.name} workspace")
            arm = spec.factory()
            if not isinstance(arm, CandidateArm):
                raise TypeError(f"{name}: factory must return a CandidateArm")
            tick = time.monotonic()
            arm.fit_fold(part.fit)
            budget.sync()
            timings["fit_seconds"] += time.monotonic() - tick
            for q in part.query:
                key = q.score.row["slide"]
                tick = time.monotonic()
                x = arm.predict_slide(q.he)
                budget.sync()
                timings["predict_seconds"] += time.monotonic() - tick
                tick = time.monotonic()
                if (not isinstance(x, torch.Tensor) or not x.is_floating_point() or
                        x.shape != (len(q.he.xy_um), len(part.fit.panel)) or key in full):
                    raise ValueError(f"{name}/{key}: expected one floating [spots, genes] prediction")
                dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
                prediction = x.detach().to(device="cpu", dtype=dtype, copy=True).numpy()
                if not np.isfinite(prediction).all():
                    raise ValueError(f"{name}/{key}: nonfinite prediction")
                prediction.setflags(write=False)
                full[key] = prediction
                del x
                timings["copy_seconds"] += time.monotonic() - tick
            del arm
            budget.admit(0, f"{name}/{part.name} measured memory")
    finally:
        if _versions(shared) != versions:
            raise SharedInputMutation(f"{name} modified shared inputs; restart from pristine sources")
    timings["device"] = budget.snapshot()
    return full, timings


def score_arm(partitions, name, sealed):
    rows = {}
    _same_keys(sealed, [q.score.row["slide"] for p in partitions for q in p.query], name)
    for part in partitions:
        for query in part.query:
            plan = query.score
            stats, diagnostics, domains = plan.score(sealed[plan.row["slide"]])
            rows.setdefault(query.cohort, []).append({
                **plan.row, "partition": part.name, "scores": {name: stats},
                "by_gene_ordered_as_assayed_hvgs": {name: diagnostics}, "domains": {name: domains},
            })
    return rows


def _merge_arm(records, rows):
    if not records:
        records.update(rows)
        return
    _same_keys(records, rows, "arm cohorts")
    compare_keys = ("scores", "by_gene_ordered_as_assayed_hvgs", "domains")
    for cohort, new in rows.items():
        existing = records[cohort]
        if len(existing) != len(new):
            raise ValueError(f"{cohort}: arm score coverage differs")
        for a, b in zip(existing, new):
            if any(a[k] != v for k, v in b.items() if k not in compare_keys):
                raise ValueError(f"{cohort}: arm scoring support differs")
    for cohort, new in rows.items():
        for a, b in zip(records[cohort], new):
            for key in compare_keys:
                a[key].update(b[key])


def _update_tables(result):
    tick = time.monotonic()
    patients, macro = patient_tables(result["slides"])
    result["patients"], result["macro"] = patients, macro
    completed = result["completed_arms"]
    for baseline, key in ((S1, "paired_vs_s1"), (SUPER, "paired_vs_superridge")):
        for c, p in patients.items():
            prior = result[key].setdefault(c, {})
            for a in completed:
                if prior.get(a, {}).get("status") != "complete":
                    prior[a] = paired_comparison(p, a, baseline)
    bootstrap = time.monotonic() - tick
    tick = time.monotonic()
    result["pareto"], result["elo"] = ranking_tables(patients, macro, completed, result["slides"])
    return bootstrap, time.monotonic() - tick


def _markdown(result):
    def fmt(value):
        return "—" if value is None else f"{value:.6f}"

    text = ["# Job 5 Dual-FM tournament", "",
            f"Run `{result['run_id']}` · **{result['status']}** · {result['mode']}", "",
            "## Assumptions & Choices", "", "| Item | Choice |", "| --- | --- |"]
    text += [f"| {k} | {v} |" for k, v in result["assumptions"].items()]
    inventory = result["inventory"]
    text += ["", "## Coverage", "",
             f"{inventory['slides']} slides, {inventory['predicted_spots']:,} registered positions, "
             f"{inventory['scored_spots']:,} scored positions.", "",
             f"Resident feature payload {inventory['feature_bytes'] / 2**30:.2f} GiB."]
    for cohort, arms in result["macro"].items():
        keys = (*OBJECTIVES, EXPRESSION, PATHOLOGY)
        text += ["", f"## {cohort}", "", "| Arm | Donors | " + " | ".join(keys) + " |",
                 "| --- | ---: |" + " ---: |" * len(keys)]
        for arm, stats in arms.items():
            text.append("| " + " | ".join([arm, str(len(result["patients"][cohort])),
                                           *(fmt(stats.get(k)) for k in keys)]) + " |")
        text += ["", "| Arm | Δ PCC250 vs S1 [95% CI] | Δ PCC250 vs SuperRidge++ [95% CI] |",
                 "| --- | --- | --- |"]
        for arm in arms:
            cells = []
            for key in ("paired_vs_s1", "paired_vs_superridge"):
                delta = result[key][cohort][arm].get("metrics", {}).get("top250_hvg_pcc", {})
                interval = delta.get("ci95")
                cells.append("pending" if interval is None else
                             f"{fmt(delta['delta'])} [{fmt(interval[0])}, {fmt(interval[1])}]")
            text.append("| " + " | ".join((arm, *cells)) + " |")
    for stratum, scopes in result["pareto"].items():
        text += ["", f"## {stratum}", "",
                 "| Scope | Pareto front | With expression ARI | HVG250 PCC Elo |",
                 "| --- | --- | --- | --- |"]
        for scope, fronts in scopes.items():
            ranked = result["elo"][stratum][scope]["ratings"]
            elo = ", ".join(f"{r['rank']}. {r['arm']} ({r['rating']:.1f})" for r in ranked)
            domain = fronts["with_expression_domain"]
            text.append("| " + " | ".join((scope, ", ".join(fronts["native"]["front"]) or "—",
                                           ", ".join(domain["front"]) if domain and domain["front"] else "—",
                                           elo or "—")) + " |")
    text += ["", "## Warm timing", "", "| Arm | Seconds | Over 180 s |", "| --- | ---: | --- |"]
    for arm, timing in result["timings"]["arms"].items():
        text.append(f"| {arm} | {fmt(timing.get('warm_seconds'))} | {timing.get('over_target', '—')} |")
    if result["failures"]:
        text += ["", "## Pending or failed arms", ""]
        text += [f"- {a} · {v['status']} · {v['reason']}" for a, v in result["failures"].items()]
    return "\n".join(text) + "\n"


def write_reports(prefix, result):
    write_json(prefix.with_suffix(".json"), result)
    atomic_write(prefix.with_suffix(".md"), lambda handle: handle.write(_markdown(result)))


def run_tournament(partitions, inventory, requested, budget, prefix, *, published=None, scratch=None,
                   cold_timings=None, resume=False, mode="real_donor_holdout"):
    schedule = list(dict.fromkeys([S1, S3, SUPER, *requested]))
    registry = {a: ARM_REGISTRY[a].receipt() if a in ARM_REGISTRY else {"status": "unregistered"}
                for a in schedule}
    part_receipts = [p.receipt for p in partitions]
    failures = {a: {"status": "unregistered", "reason": "no named plugin"}
                for a in schedule if a not in ARM_REGISTRY}
    signature = dict(inventory=inventory, partitions=part_receipts, arm_registry=registry,
                     mode=mode, seed=SEED, resamples=RESAMPLES, schema_version=1)
    if scratch is not None:
        signature_path = scratch / "run.json"
        if resume and (not signature_path.is_file() or read_json(signature_path) != signature):
            raise ValueError("Resume lineage or registered recipes differ from the saved run")
        if not resume:
            write_json(signature_path, signature)
    result = dict(**signature, run_id=scratch.name if scratch else uuid4().hex, status="partial",
                  assumptions={**ASSUMPTIONS, **inventory.get("fixture_choices", {})},
                  hardware=budget.snapshot(), parity={}, timings={**(cold_timings or {}), "arms": {}},
                  slides={}, patients={}, macro={}, paired_vs_s1={}, paired_vs_superridge={},
                  pareto={}, elo={}, failures=failures, completed_arms=[])
    if published is not None:
        result["parity"] = {a: {"status": "pending"} for a in (S1, S3)}
    write_reports(prefix, result)
    cumulative = sum((cold_timings or {}).values())
    for name in schedule:
        if name in failures:
            continue
        start = time.monotonic()
        try:
            # Numeric directory names keep plugin names out of filesystem paths.
            slot = f"arm{schedule.index(name):02d}"
            receipt = scratch / f"{slot}.json" if scratch is not None else None
            file = scratch / f"{slot}.npz" if scratch is not None else None
            restored = resume and receipt is not None and receipt.is_file()
            if restored:
                completed = read_json(receipt)
                if completed["name"] != name or completed["prediction_source"] != artifact_identity(file):
                    raise ValueError(f"{name}: inconsistent sealed prediction receipt")
                with np.load(file, allow_pickle=False) as data:
                    sealed = {k: data[k] for k in data.files}
                timing = completed["timing"]
            else:
                sealed, timing = seal_arm(partitions, name, budget)
            tick = time.monotonic()
            rows = score_arm(partitions, name, sealed)
            if published is not None and name in (S1, S3):
                result["parity"][name] = check_score_parity(rows, published, name)
            if not restored:
                timing["score_seconds"] = time.monotonic() - tick
            tick = time.monotonic()
            if receipt is not None and not restored:
                atomic_write(file, lambda handle: np.savez(handle, **sealed), binary=True)
                timing["seal_write_seconds"] = time.monotonic() - tick
                write_json(receipt, dict(name=name, timing=timing, prediction_source=artifact_identity(file)))
            del sealed
            _merge_arm(result["slides"], rows)
        except (Exception, KeyboardInterrupt) as exc:
            failures[name] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}",
                                  device=budget.snapshot())
            stop = name in (S1, S3) or isinstance(
                exc, (SharedInputMutation, torch.cuda.OutOfMemoryError, KeyboardInterrupt))
            write_reports(prefix, result)
            if stop:
                break
            continue
        result["completed_arms"].append(name)
        bootstrap, ranking = _update_tables(result)
        if not restored:
            timing.update(bootstrap_seconds=bootstrap, ranking_seconds=ranking)
            result["timings"]["arms"][name] = timing
            tick = time.monotonic()
            write_reports(prefix, result)
            timing["report_seconds"] = time.monotonic() - tick
            timing["warm_seconds"] = time.monotonic() - start
            timing["over_target"] = timing["warm_seconds"] > 180
            if receipt is not None:
                write_json(receipt, dict(name=name, timing=timing, prediction_source=artifact_identity(file)))
        cumulative += timing.get("warm_seconds", 0)
        result["timings"]["arms"][name] = {**timing, "restored": restored,
                                          "cumulative_seconds": cumulative}
        print(f"{name}: scored {inventory['slides']} slides", flush=True)
    if set(result["completed_arms"]) == set(schedule) and not failures:
        result["status"] = "complete"
    write_reports(prefix, result)
    return result
