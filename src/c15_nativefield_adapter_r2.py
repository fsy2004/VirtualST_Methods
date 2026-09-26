"""Source-bound R0 fold-0 native-field adapter; no execution on import.

Deployment construction reads frozen image features, coordinates, prediction,
and metadata only. Measured counts are opened exclusively by ``load_truth``.
The registered binding is a metadata-only copy from the hash-bound R0 fold;
checking the fold hash does not deserialize its outcome-bearing JSON fields.
This module defines interfaces and operators, not C15 endpoints or a run.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np


POINT_ARMS = (
    "local_plus_section_mean",
    "local_plus_section_mean_smoothed",
    "local_only",
    "local_only_smoothed",
    "mean_control",
)
SUPERVISED_ROLES = ("residual", "evaluation")


@dataclass(frozen=True)
class Fold0Binding:
    """Immutable fold metadata copied from, and checked against, R0 artifacts."""

    config_sha256: str
    qc_sha256: str
    prefit_sha256: str
    fold_sha256: str
    predictions_sha256: str
    panel: tuple[str, ...]
    target_sd: tuple[float, ...]
    fold: int = 0


REGISTERED_FOLD0 = Fold0Binding(
    config_sha256="d8e33a97c115c5dba87f3302fcfc41f2a694e85066017325366163bd1571d512",
    qc_sha256="e76403abffc05bab4f408bb82c0effaa6b280240fcfac91f3834c3104e3f5085",
    prefit_sha256="9cc090412eb1335d13aa84c79a848e8c4fa70c50cfb568944a8b4a6a47670fc9",
    fold_sha256="7d2cc7797300525549e4e1e323d8d975d8c4460464a25cc10e8868e5fe2ba137",
    predictions_sha256="f9506751f6904a4517a17c633848d1652b2635963be3a0df481b2eb31b3bf78a",
    panel=(
        "ENSG00000255823", "ENSG00000269028", "ENSG00000204287", "ENSG00000164692",
        "ENSG00000100097", "ENSG00000182871", "ENSG00000125995", "ENSG00000103363",
    ),
    target_sd=(
        1.1598059883828546, 1.1613876213731136, 1.142048081505061,
        1.1484885967528227, 1.0191838595749454, 0.9749202642704848,
        0.9568770092332772, 0.9928502629957212,
    ),
)


def _sha(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_hash(path: Path, expected: str) -> None:
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise ValueError("invalid expected SHA-256")
    if _sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def _json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return value


def _readonly(value: np.ndarray, *, dtype=None) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _unique_ids(value: Sequence[str], label: str) -> tuple[str, ...]:
    ids = tuple(value)
    if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid or duplicate {label}")
    return ids


def _canonical_id_sha(ids: Sequence[str]) -> str:
    """R0's compact ordered-ID digest, distinct from QC's file-byte digest."""
    return sha256(json.dumps(list(ids), separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8")).hexdigest()


def require_count_prefit_lineage(
    count_meta: Mapping, prefit_section: Mapping, *, section_id: str,
    patient_id: str, catalog_sha256: str,
) -> None:
    """Bind count-cache canonical IDs to the exact frozen pre-fit section."""
    if (count_meta.get("schema") != "virtualst.r0_count_cache.v1" or
            count_meta.get("section") != section_id or
            prefit_section.get("section") != section_id or
            count_meta.get("patient") != patient_id or
            prefit_section.get("patient") != patient_id or
            count_meta.get("catalog_manifest_sha256") != catalog_sha256):
        raise ValueError("count-cache/pre-fit section or catalog lineage mismatch")
    genes = _unique_ids(count_meta.get("gene_ids", ()), "count gene IDs")
    spots = _unique_ids(count_meta.get("retained_spot_ids", ()), "count spot IDs")
    if (tuple(prefit_section.get("retained_spot_ids", ())) != spots or
            prefit_section.get("gene_header_count") != len(genes) or
            count_meta.get("gene_header_sha256") != _canonical_id_sha(genes) or
            prefit_section.get("gene_header_sha256") != _canonical_id_sha(genes) or
            count_meta.get("retained_spot_id_sha256") != _canonical_id_sha(spots) or
            prefit_section.get("retained_spot_id_sha256") != _canonical_id_sha(spots)):
        raise ValueError("count-cache/pre-fit canonical ID lineage mismatch")


def require_role(roles: Mapping, patient_id: str, role: str) -> None:
    """Reject aliases and patients outside their exact frozen fold-0 role."""
    if role not in SUPERVISED_ROLES:
        raise ValueError("C15A permits only exact residual/evaluation roles")
    if not isinstance(patient_id, str) or not patient_id:
        raise ValueError("source patient ID required")
    if patient_id not in roles.get(role, ()):
        raise ValueError("patient does not belong to requested fold-0 role")
    if sum(patient_id in roles.get(r, ()) for r in
           ("mean_fit", "tuning", "residual", "evaluation")) != 1:
        raise ValueError("patient has ambiguous fold-0 role")


def bind_native_support(
    *, section_id: str, patient_id: str, panel: Sequence[str],
    count_meta: Mapping, qc_section: Mapping, image: Mapping,
) -> tuple[str, ...]:
    """Validate the identical ordered support across counts, QC and image X."""
    if (count_meta.get("section") != section_id or qc_section.get("section") != section_id or
            str(image.get("section_id")) != section_id):
        raise ValueError("section identity mismatch")
    if (count_meta.get("patient") != patient_id or qc_section.get("patient") != patient_id or
            str(image.get("patient_id")) != patient_id):
        raise ValueError("source patient identity mismatch")
    ids = _unique_ids(count_meta.get("retained_spot_ids", ()), "count spot IDs")
    if ids != tuple(qc_section.get("retained_spot_ids", ())) or ids != tuple(
            str(x) for x in image.get("spot_ids", ())):
        raise ValueError("count, QC and image spot order mismatch")
    genes = _unique_ids(count_meta.get("gene_ids", ()), "source gene IDs")
    selected = _unique_ids(panel, "panel IDs")
    if not set(selected).issubset(genes):
        raise ValueError("fold panel absent from count header")
    if tuple(count_meta.get("shape", ())) != (len(ids), len(genes)):
        raise ValueError("count shape differs from source IDs")
    if qc_section.get("retained_spot_count") != len(ids):
        raise ValueError("QC spot count mismatch")
    return ids


def four_regions(xy: np.ndarray, *, min_spots: int = 8) -> np.ndarray:
    """The exact frozen R0 coordinate-only bounding-midpoint partition."""
    points = np.asarray(xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("XY must be finite N x 2")
    if type(min_spots) is not int or min_spots < 1 or len(points) < 4 * min_spots:
        raise ValueError("insufficient region support")
    mid = (points.min(axis=0) + points.max(axis=0)) / 2
    region = (points[:, 0] >= mid[0]).astype(np.int8) + 2 * (points[:, 1] >= mid[1]).astype(np.int8)
    if np.any(np.bincount(region, minlength=4) < min_spots):
        raise ValueError("a frozen rectangle has insufficient spots")
    return region


def directed_four_neighbors(xy: np.ndarray, spot_ids: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Four nearest native indices per spot, distance then exact ID."""
    points = np.asarray(xy, dtype=np.float64)
    ids = _unique_ids(spot_ids, "graph spot IDs")
    if points.shape != (len(ids), 2) or len(ids) < 5 or not np.isfinite(points).all():
        raise ValueError("graph requires finite aligned native XY and at least five spots")
    id_order = np.argsort(np.asarray(ids, dtype=np.str_), kind="stable")
    rows = []
    for i in range(len(ids)):
        squared = np.sum((points - points[i]) ** 2, axis=1)
        squared[i] = np.inf
        ordered = id_order[np.argsort(squared[id_order], kind="stable")]
        rows.append(tuple(int(j) for j in ordered[:4]))
    return tuple(rows)


def symmetric_four_neighbor_edges(xy: np.ndarray, spot_ids: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """Undirected union of per-spot four-nearest Euclidean links; ties by ID."""
    edges: set[tuple[int, int]] = set()
    for i, neighbors in enumerate(directed_four_neighbors(xy, spot_ids)):
        for j in neighbors:
            a, b = sorted((i, int(j)))
            edges.add((a, b))
    return tuple(sorted(edges))


def _field_and_regions(field: np.ndarray, region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(field, dtype=np.float64)
    r = np.asarray(region)
    if y.ndim != 2 or r.shape != (y.shape[0],) or y.shape[0] == 0 or y.shape[1] == 0:
        raise ValueError("field/region shape mismatch")
    if not np.isin(r, (0, 1, 2, 3)).all():
        raise ValueError("region IDs must be 0..3")
    return y, r


def _spot_weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("spot weights must be finite nonnegative N-vector")
    return w


def native_region_means(field: np.ndarray, region: np.ndarray,
                        *, spot_weights: np.ndarray | None = None) -> np.ndarray:
    """Native field -> four region means; incomplete truth remains NaN."""
    y, r = _field_and_regions(field, region)
    w = _spot_weights(spot_weights, len(r))
    out = np.full((4, y.shape[1]), np.nan, dtype=np.float64)
    for k in range(4):
        take = (r == k) & (w > 0)
        if not take.any():
            continue
        complete = np.isfinite(y[take]).all(axis=0)
        if complete.any():
            out[k, complete] = np.average(y[take][:, complete], axis=0, weights=w[take])
    return out


def within_region_variance(field: np.ndarray, region: np.ndarray,
                           *, spot_weights: np.ndarray | None = None) -> np.ndarray:
    """Population spot variance within each original region, per gene.

    Default weights are equal native capture spots. RNA-derived weights cannot
    be used at deployment; any alternate supplied weights need their own card.
    """
    y, r = _field_and_regions(field, region)
    w = _spot_weights(spot_weights, len(r))
    out = np.full((4, y.shape[1]), np.nan, dtype=np.float64)
    for k in range(4):
        take = (r == k) & (w > 0)
        if not take.any():
            continue
        complete = np.isfinite(y[take]).all(axis=0)
        if complete.any():
            sub = y[take][:, complete]
            mean = np.average(sub, axis=0, weights=w[take])
            out[k, complete] = np.average((sub - mean) ** 2, axis=0, weights=w[take])
    return out


def linear_region_contrasts(region_means: np.ndarray, coefficients: np.ndarray,
                            *, denominators_pixels: np.ndarray | None = None) -> np.ndarray:
    """User-declared linear region operator, optionally per-pixel gradient."""
    means = np.asarray(region_means, dtype=np.float64)
    coeff = np.asarray(coefficients, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] != 4 or coeff.ndim != 2 or coeff.shape[1] != 4:
        raise ValueError("expected 4 x G means and K x 4 coefficients")
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite contrast coefficients")
    denom = np.ones(coeff.shape[0]) if denominators_pixels is None else np.asarray(
        denominators_pixels, dtype=np.float64)
    if denom.shape != (coeff.shape[0],) or not np.isfinite(denom).all() or np.any(denom <= 0):
        raise ValueError("gradient denominators must be positive pixel distances")
    out = np.full((coeff.shape[0], means.shape[1]), np.nan)
    for row, vector in enumerate(coeff):
        active = vector != 0
        if not active.any():
            out[row] = 0
            continue
        complete = np.isfinite(means[active]).all(axis=0)
        out[row, complete] = (vector[active] @ means[active][:, complete]) / denom[row]
    return out


def region_centroids(xy: np.ndarray, region: np.ndarray) -> np.ndarray:
    points = np.asarray(xy, dtype=np.float64)
    r = np.asarray(region)
    if points.ndim != 2 or points.shape[1] != 2 or r.shape != (len(points),):
        raise ValueError("centroid shape mismatch")
    if not np.isfinite(points).all():
        raise ValueError("nonfinite XY")
    out = np.full((4, 2), np.nan)
    for k in range(4):
        if np.any(r == k):
            out[k] = points[r == k].mean(axis=0)
    return out


def centroid_distances_pixels(centroids: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    centers = np.asarray(centroids, dtype=np.float64)
    if centers.shape != (4, 2):
        raise ValueError("centroids must be 4 x 2")
    out = []
    for a, b in pairs:
        if a not in range(4) or b not in range(4) or a == b:
            raise ValueError("distinct original-region pair required")
        distance = float(np.linalg.norm(centers[a] - centers[b]))
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("undefined centroid pixel distance")
        out.append(distance)
    return np.asarray(out, dtype=np.float64)


def between_region_variance(region_means: np.ndarray, region_weights: np.ndarray) -> np.ndarray:
    """Population variance of four region means; never variance of residuals."""
    means = np.asarray(region_means, dtype=np.float64)
    weights = np.asarray(region_weights, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] != 4 or weights.shape != (4,):
        raise ValueError("expected 4 x G means and four region weights")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("region weights must be finite nonnegative with positive total")
    active = weights > 0
    result = np.full(means.shape[1], np.nan)
    complete = np.isfinite(means[active]).all(axis=0)
    if complete.any():
        sub = means[active][:, complete]
        w = weights[active]
        center = np.average(sub, axis=0, weights=w)
        result[complete] = np.average((sub - center) ** 2, axis=0, weights=w)
    return result


def normalize_native_counts(counts: np.ndarray, source_gene_ids: Sequence[str],
                            panel: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact R0 all-assayed-library denominator, then select panel, then log1p."""
    raw = np.asarray(counts)
    genes = _unique_ids(source_gene_ids, "source gene IDs")
    selected = _unique_ids(panel, "panel IDs")
    if raw.ndim != 2 or raw.shape[1] != len(genes) or raw.dtype.kind not in "iu":
        raise ValueError("counts must be N x all-assayed-gene integer matrix")
    if raw.dtype.kind == "i" and np.any(raw < 0):
        raise ValueError("negative counts")
    positions = {gene: i for i, gene in enumerate(genes)}
    try:
        columns = [positions[gene] for gene in selected]
    except KeyError as exc:
        raise ValueError("panel gene absent from source header") from exc
    # Bound resident input to a small row slab even for a memory-mapped cache.
    library = np.empty(raw.shape[0], dtype=np.float64)
    for start in range(0, raw.shape[0], 64):
        stop = min(start + 64, raw.shape[0])
        library[start:stop] = np.sum(raw[start:stop], axis=1, dtype=np.float64)
    valid = library > 0
    factors = np.zeros(len(valid), dtype=np.float64)
    factors[valid] = 10_000.0 / library[valid]
    y = np.asarray(raw[:, columns], dtype=np.float64)
    y *= factors[:, None]
    np.log1p(y, out=y)
    y[~valid] = np.nan
    return y, valid


@dataclass(frozen=True)
class DeploymentSection:
    fold: int
    patient_id: str
    role: Literal["residual", "evaluation"]
    section_id: str
    point_arm: str
    spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    xy_pixels: np.ndarray
    image_embeddings: np.ndarray
    mu: np.ndarray
    region_index: np.ndarray
    region_centroids_pixels: np.ndarray
    region_feature_means: np.ndarray
    graph_edges: tuple[tuple[int, int], ...]
    region_spot_counts: tuple[int, int, int, int]
    mask_union_area_pixels2: tuple[float, ...]
    mask_union_area_nominal_um2: tuple[float, ...]
    nominal_estimated_mpp: float
    target_sd_meanfit: tuple[float, ...]
    predictor_sha256: str


@dataclass(frozen=True)
class SupervisedTruth:
    fold: int
    patient_id: str
    role: Literal["residual", "evaluation"]
    section_id: str
    spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    y: np.ndarray
    available: np.ndarray


class R0Fold0Adapter:
    """One frozen R0 predictor/panel; outcomes are a separate role-gated call."""

    def __init__(self, repository_root: str | Path, *, binding: Fold0Binding = REGISTERED_FOLD0):
        self.root = Path(repository_root).resolve(strict=True)
        self.binding = binding
        if binding.fold != 0 or len(binding.panel) != len(binding.target_sd):
            raise ValueError("only a complete fold-0 binding is supported")
        _unique_ids(binding.panel, "fold panel")
        if any(not math.isfinite(x) or x <= 0 for x in binding.target_sd):
            raise ValueError("invalid fold target scales")
        paths = {
            "config": self._inside("manifests/r0_run_config.json"),
            "qc": self._inside("manifests/r0_cohort_qc.json"),
            "prefit": self._inside("data/derived/R0_STNET/run01/frozen_pre_fit.json"),
            "fold": self._inside("data/derived/R0_STNET/run01/fold_0.json"),
            "predictions": self._inside("data/derived/R0_STNET/run01/fold_0_spot_predictions.npz"),
        }
        for key, path in paths.items():
            _check_hash(path, getattr(binding, f"{key}_sha256"))
        self.config = _json(paths["config"])
        self.qc = _json(paths["qc"])
        self.prefit = _json(paths["prefit"])
        if (self.config.get("output_dir") != "data/derived/R0_STNET/run01" or
                self.prefit.get("config_sha256") != binding.config_sha256 or
                self.prefit.get("cohort_qc_sha256") != binding.qc_sha256 or
                self.config.get("cohort_qc_sha256") != binding.qc_sha256):
            raise ValueError("registered R0 metadata binding mismatch")
        roles = [x for x in self.prefit.get("patient_roles", ()) if x.get("fold") == 0]
        if len(roles) != 1:
            raise ValueError("missing or duplicated fold-0 patient roles")
        self.roles = roles[0]
        self.sections = {x["section"]: x for x in self.qc.get("sections", ())
                         if isinstance(x, dict) and x.get("section")}
        self.prefit_sections = {x["section"]: x for x in self.prefit.get("eligible_sections", ())
                                if isinstance(x, dict) and x.get("section")}
        self.encoder_artifacts = {x["section"]: x for x in self.config.get("encoder_artifacts", ())
                                  if isinstance(x, dict) and x.get("section")}
        if (len(self.sections) != len(self.qc.get("sections", ())) or
                len(self.prefit_sections) != len(self.prefit.get("eligible_sections", ())) or
                len(self.encoder_artifacts) != len(self.config.get("encoder_artifacts", ()))):
            raise ValueError("duplicated section metadata")
        self.prediction_path = paths["predictions"]
        # Per-call accounting; a mapped file's size is distinct from bytes
        # logically traversed and from unobservable physical disk I/O.
        self.input_io_events: list[dict] = []

    def _inside(self, relative: str) -> Path:
        path = (self.root / relative.replace("\\", "/")).resolve(strict=True)
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("artifact path escapes repository") from exc
        return path

    def load_deployment(self, *, patient_id: str, section_id: str, role: str,
                        point_arm: str = "local_plus_section_mean") -> DeploymentSection:
        require_role(self.roles, patient_id, role)
        if point_arm not in POINT_ARMS:
            raise ValueError("unknown or aliased frozen point arm")
        qc = self.sections.get(section_id)
        artifact = self.encoder_artifacts.get(section_id)
        if qc is None or artifact is None or qc.get("review_status") != "pass_coarse_structural_plausibility":
            raise ValueError("section missing or structurally ineligible")
        if qc.get("patient") != patient_id:
            raise ValueError("section/patient mismatch")
        meta_path = self._inside(f"data/derived/R0_counts/{section_id}/counts.json")
        count_meta = _json(meta_path)  # schema/IDs/hashes only; never counts.npy here
        require_count_prefit_lineage(
            count_meta, self.prefit_sections.get(section_id, {}),
            section_id=section_id, patient_id=patient_id,
            catalog_sha256=self.prefit["catalog_manifest_sha256"])
        image_path = self._inside(artifact["embedding_path"])
        _check_hash(image_path, artifact["embedding_sha256"])
        with np.load(image_path, allow_pickle=False) as file:
            required = {"schema", "section_id", "patient_id", "spot_ids", "xy", "center_xy",
                        "grid_row_col", "embeddings", "provenance_json"}
            if set(file.files) != required:
                raise ValueError("encoder NPZ schema mismatch")
            image = {name: file[name].copy() for name in required}
        if str(image["schema"]) != "virtualst.frozen_kaiko_embeddings.v1":
            raise ValueError("unexpected frozen encoder schema")
        provenance = json.loads(str(image["provenance_json"]))
        if (provenance.get("catalog_manifest_sha256") != self.prefit.get("catalog_manifest_sha256") or
                provenance.get("section") != section_id or
                provenance.get("source_patient_label") != patient_id):
            raise ValueError("encoder provenance mismatch")
        ids = bind_native_support(section_id=section_id, patient_id=patient_id,
                                  panel=self.binding.panel, count_meta=count_meta,
                                  qc_section=qc, image=image)
        xy = np.asarray(image["xy"])
        embedding = np.asarray(image["embeddings"])
        if (xy.shape != (len(ids), 2) or xy.dtype != np.float64 or
                embedding.shape != (len(ids), 768) or embedding.dtype != np.float32 or
                not np.isfinite(xy).all() or not np.isfinite(embedding).all() or
                not np.array_equal(image["center_xy"], np.rint(xy).astype(np.int64))):
            raise ValueError("encoder XY/features shape or orientation mismatch")
        mu = self._point_array(section_id, point_arm)
        if mu.shape != (len(ids), len(self.binding.panel)) or not np.isfinite(mu).all():
            raise ValueError("prediction/panel/native spot mismatch")
        region = four_regions(xy)
        counts = tuple(int(x) for x in np.bincount(region, minlength=4))
        if counts != tuple(qc.get("region_spot_counts", ())):
            raise ValueError("QC frozen region counts mismatch")
        mask_counts = tuple(qc.get("region_mask_spot_counts", ()))
        if len(mask_counts) != 16 or any(
                mask_counts[mask] != sum(counts[k] for k in range(4) if mask & (1 << k))
                for mask in range(16)):
            raise ValueError("QC union-mask spot counts mismatch")
        area_px = tuple(float(x) for x in qc.get("region_mask_area_px2", ()))
        area_nominal = tuple(float(x) for x in qc.get("region_mask_nominal_area_um2", ()))
        mpp = float(qc.get("estimated_mpp", float("nan")))
        if (len(area_px) != 16 or len(area_nominal) != 16 or
                not all(math.isfinite(v) and v >= 0 for v in (*area_px, *area_nominal)) or
                not math.isfinite(mpp) or mpp <= 0 or
                qc.get("support_area_method") !=
                "Exact union of nonoverlapping equal disks under the explicitly nominal isotropic support model"):
            raise ValueError("unsupported nominal physical-area metadata")
        centroids = region_centroids(xy, region)
        feature_means = native_region_means(embedding, region)
        return DeploymentSection(
            fold=0, patient_id=patient_id, role=role, section_id=section_id,
            point_arm=point_arm, spot_ids=ids, gene_ids=self.binding.panel,
            xy_pixels=_readonly(xy), image_embeddings=_readonly(embedding),
            mu=_readonly(mu), region_index=_readonly(region),
            region_centroids_pixels=_readonly(centroids),
            region_feature_means=_readonly(feature_means),
            graph_edges=symmetric_four_neighbor_edges(xy, ids),
            region_spot_counts=counts, mask_union_area_pixels2=area_px,
            mask_union_area_nominal_um2=area_nominal, nominal_estimated_mpp=mpp,
            target_sd_meanfit=self.binding.target_sd,
            predictor_sha256=self.binding.predictions_sha256,
        )

    def _point_array(self, section_id: str, point_arm: str) -> np.ndarray:
        with np.load(self.prediction_path, allow_pickle=False) as file:
            key = f"{point_arm}__{section_id}"
            if key not in file.files:
                raise ValueError("frozen point arm/section prediction absent")
            return file[key].copy()

    def load_frozen_prediction(self, deployment: DeploymentSection, point_arm: str) -> np.ndarray:
        """Retrieve another registered arm on this exact deployment support."""
        require_role(self.roles, deployment.patient_id, deployment.role)
        if (point_arm not in POINT_ARMS or deployment.fold != 0 or
                deployment.point_arm != "local_plus_section_mean" or
                deployment.gene_ids != self.binding.panel or
                deployment.predictor_sha256 != self.binding.predictions_sha256 or
                self.sections.get(deployment.section_id, {}).get("patient") != deployment.patient_id):
            raise ValueError("foreign deployment or frozen point arm")
        values = self._point_array(deployment.section_id, point_arm)
        if values.shape != deployment.mu.shape or not np.isfinite(values).all():
            raise ValueError("frozen point field/support mismatch")
        return _readonly(values)

    def load_truth(self, deployment: DeploymentSection, *, purpose: Literal["fit", "evaluation"]) -> SupervisedTruth:
        """Only this method opens the source-bound count matrix."""
        if purpose not in ("fit", "evaluation") or (
            purpose == "fit" and deployment.role != "residual"
        ) or (purpose == "evaluation" and deployment.role != "evaluation"):
            raise ValueError("truth purpose/role mismatch")
        require_role(self.roles, deployment.patient_id, deployment.role)
        if (deployment.fold != 0 or deployment.gene_ids != self.binding.panel or
                deployment.point_arm != "local_plus_section_mean" or
                deployment.predictor_sha256 != self.binding.predictions_sha256):
            raise ValueError("foreign fold or panel")
        qc = self.sections.get(deployment.section_id)
        if qc is None or qc.get("patient") != deployment.patient_id:
            raise ValueError("foreign patient/section")
        folder = f"data/derived/R0_counts/{deployment.section_id}"
        meta = _json(self._inside(f"{folder}/counts.json"))
        require_count_prefit_lineage(
            meta, self.prefit_sections.get(deployment.section_id, {}),
            section_id=deployment.section_id, patient_id=deployment.patient_id,
            catalog_sha256=self.prefit["catalog_manifest_sha256"])
        if (tuple(meta.get("retained_spot_ids", ())) != deployment.spot_ids or
                tuple(meta.get("shape", ())) != (len(deployment.spot_ids), len(meta.get("gene_ids", ())))):
            raise ValueError("truth native support differs from deployment")
        count_path = self._inside(f"{folder}/counts.npy")
        if count_path.stat().st_size != meta.get("npy_bytes"):
            raise ValueError("count-cache byte length mismatch")
        _check_hash(count_path, meta["npy_sha256"])
        counts = np.load(count_path, mmap_mode="r", allow_pickle=False)
        if counts.shape != tuple(meta["shape"]) or counts.dtype.str != meta["dtype"]:
            raise ValueError("count-cache array schema mismatch")
        y, available = normalize_native_counts(counts, meta["gene_ids"], self.binding.panel)
        self.input_io_events.append({
            "patient_id": deployment.patient_id,
            "section_id": deployment.section_id,
            "role": deployment.role,
            "mapped_count_file_bytes": int(count_path.stat().st_size),
            "truth_load_hash_pass_bytes": int(count_path.stat().st_size),
            "all_assay_normalization_logical_bytes": int(counts.nbytes),
            "panel_gather_logical_bytes": int(len(counts) * len(self.binding.panel) * counts.dtype.itemsize),
        })
        return SupervisedTruth(
            fold=0, patient_id=deployment.patient_id, role=deployment.role,
            section_id=deployment.section_id, spot_ids=deployment.spot_ids,
            gene_ids=deployment.gene_ids, y=_readonly(y), available=_readonly(available),
        )


def deployment_has_no_truth() -> bool:
    """Static contract check useful to source reviewers and fixture tests."""
    forbidden = {"y", "truth", "counts", "library_totals", "region_observed_mean", "available"}
    return forbidden.isdisjoint(field.name for field in fields(DeploymentSection))
