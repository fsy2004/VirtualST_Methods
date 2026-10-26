"""Lawful, explicit image-microdomain input contracts; no acquisition or encoder.

Tensor payloads are detached and copied on entry. Frozen dataclasses freeze field
identity and immutable metadata, not PyTorch storage: validate again at use time.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _ids(values: tuple[str, ...], size: int, name: str) -> None:
    _require(isinstance(values, tuple) and len(values) == size and
             all(isinstance(x, str) and x for x in values) and
             len(set(values)) == size, f"{name}: require unique ordered nonempty IDs")


@dataclass(frozen=True)
class SceneMetadata:
    scene_id: str
    source_id: str
    assay_id: str
    coordinate_id: str
    coordinate_transform_id: str
    atom_recipe_id: str
    mask_recipe_id: str
    feature_recipe_id: str
    extractor_id: str
    pretraining_id: str
    capture_convention_id: str
    sensitivity_id: str
    reference_area_px2: float
    provenance: tuple[str, ...]
    unverified_flags: tuple[str, ...]
    patient_id: str | None = None
    scaler_id: str = "identity"
    feature_unit: str = "microdomain"
    capture_kind: str = "dimensionless_weight"
    native_bins_disjoint: bool = True
    capture_diameter_um: float | None = None
    jpeg_microns_per_pixel: float | None = None
    registration_verified: bool = False

    def validate(self) -> None:
        for name in ("scene_id", "source_id", "assay_id", "coordinate_id", "coordinate_transform_id",
                     "atom_recipe_id", "mask_recipe_id", "feature_recipe_id",
                     "extractor_id", "pretraining_id", "capture_convention_id",
                     "sensitivity_id", "scaler_id"):
            _require(isinstance(getattr(self, name), str) and bool(getattr(self, name)),
                     f"metadata.{name} must be explicitly identified")
        _require(self.patient_id is None or isinstance(self.patient_id, str) and bool(self.patient_id),
                 "unknown patient must be None, not inferred from scene")
        _require(self.feature_unit == "microdomain", "spot descriptors cannot substitute for atom features")
        _require(self.capture_kind in ("probability", "dimensionless_weight"), "unknown capture kind")
        _require(self.native_bins_disjoint is True, "native count law requires disjoint bins; use shared-event summaries separately")
        _require(math.isfinite(self.reference_area_px2) and self.reference_area_px2 > 0,
                 "reference area must be positive and fixed")
        for name in ("provenance", "unverified_flags"):
            value = getattr(self, name)
            _require(isinstance(value, tuple) and all(isinstance(x, str) and x for x in value),
                     f"{name} must be an immutable string tuple")
        _require(bool(self.provenance), "explicit input provenance required")
        for name in ("capture_diameter_um", "jpeg_microns_per_pixel"):
            value = getattr(self, name)
            _require(value is None or math.isfinite(value) and value > 0, f"{name} must be positive or None")
        _require(isinstance(self.registration_verified, bool), "registration flag must be boolean")


def _sparse(matrix: Tensor, shape: tuple[int, int], name: str) -> None:
    _require(matrix.layout == torch.sparse_coo and matrix.shape == shape,
             f"{name} must be sparse COO {shape}")
    _require(matrix.is_coalesced(), f"{name} must be coalesced")
    _require(not matrix.requires_grad, f"{name} geometry must be fixed")
    _require(bool(torch.isfinite(matrix.values()).all()) and bool((matrix.values() >= 0).all()),
             f"{name} weights must be finite nonnegative")


@dataclass(frozen=True)
class QueryInputs:
    features: Tensor
    areas: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    contact: Tensor
    capture: Tensor
    atom_ids: tuple[str, ...]
    bin_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    metadata: SceneMetadata

    def __post_init__(self) -> None:
        for name in ("features", "areas", "edge_index", "edge_weight", "contact", "capture"):
            value = getattr(self, name)
            _require(isinstance(value, Tensor), f"{name}: actual supplied atom tensors required")
            _require(not value.requires_grad, f"{name}: input tensors must be fixed")
            object.__setattr__(self, name, value.detach().clone())
        self.validate()

    def validate(self) -> None:
        self.metadata.validate()
        h, area, edges, weights = self.features, self.areas, self.edge_index, self.edge_weight
        _require(h.ndim == 2 and h.shape[0] > 0 and h.shape[1] > 0 and h.is_floating_point(),
                 "features must be nonempty floating [atoms, descriptors]")
        a = h.shape[0]
        _require(h.dtype in (torch.float32, torch.float64), "use float32 or float64")
        _require(area.shape == (a,) and bool(torch.isfinite(area).all()) and bool((area > 0).all()),
                 "areas must be finite positive relative atom areas")
        _require(bool(torch.isfinite(h).all()), "features must be finite; missing atom features cannot be imputed from spot cache")
        _ids(self.atom_ids, a, "atoms")
        _ids(self.bin_ids, self.capture.shape[0], "bins")
        _ids(self.gene_ids, len(self.gene_ids), "genes")
        _require(bool(self.bin_ids) and bool(self.gene_ids), "bins and genes cannot be empty")
        _require(edges.ndim == 2 and edges.shape[0] == 2 and edges.dtype == torch.long,
                 "edge_index must be int64 [2,E]")
        _require(weights.shape == (edges.shape[1],) and bool(torch.isfinite(weights).all()) and
                 bool((weights >= 0).all()), "edge weights must be finite nonnegative")
        _require(bool((edges >= 0).all()) and bool((edges < a).all()) and
                 bool((edges[0] < edges[1]).all()), "edges must be in-range undirected pairs i<j")
        _require(torch.unique(edges[0] * a + edges[1]).numel() == edges.shape[1], "duplicate edges")
        _sparse(self.contact, (a, a), "contact")
        _sparse(self.capture, (len(self.bin_ids), a), "capture")
        for name in ("areas", "edge_weight", "contact", "capture"):
            x = getattr(self, name)
            _require(x.dtype == h.dtype and x.device == h.device, f"{name} dtype/device mismatch")
            _require(not x.requires_grad, f"{name} must be fixed")
        _require(edges.device == h.device and not h.requires_grad, "fixed inputs must share device")
        ci, cv = self.contact.indices(), self.contact.values()
        _require(bool((ci[0] != ci[1]).all()), "contact must have zero diagonal")
        rows = torch.zeros(a, dtype=h.dtype, device=h.device).index_add_(0, ci[0], cv)
        _require(bool(((rows == 0) | torch.isclose(rows, torch.ones_like(rows), atol=1e-6, rtol=1e-6)).all()),
                 "contact rows must average to one, or zero for isolated atoms")
        cap_i, cap_v = self.capture.indices(), self.capture.values()
        bin_mass = torch.zeros(len(self.bin_ids), dtype=h.dtype, device=h.device).index_add_(0, cap_i[0], cap_v)
        _require(bool((bin_mass > 0).all()), "each native bin needs positive capture support")
        if self.metadata.capture_kind == "probability":
            mass = torch.zeros(a, dtype=h.dtype, device=h.device).index_add_(0, cap_i[1], cap_v)
            _require(bool((mass <= 1 + 1e-6).all()), "probability capture columns must sum <=1")

    def core_kwargs(self) -> dict[str, Tensor]:
        self.validate()
        return {name: getattr(self, name) for name in
                ("features", "areas", "edge_index", "edge_weight", "contact", "capture")}


@dataclass(frozen=True)
class TrainingScene:
    query: QueryInputs
    counts: Tensor
    mask: Tensor
    group_id: str

    def __post_init__(self) -> None:
        _require(isinstance(self.counts, Tensor) and isinstance(self.mask, Tensor), "counts/mask must be tensors")
        _require(not self.counts.requires_grad, "training counts must be fixed")
        object.__setattr__(self, "counts", self.counts.detach().clone())
        object.__setattr__(self, "mask", self.mask.detach().clone())
        self.validate()

    def validate(self) -> None:
        self.query.validate()
        shape = (len(self.query.bin_ids), len(self.query.gene_ids))
        _require(self.counts.shape == shape and self.mask.shape == shape and self.mask.dtype == torch.bool,
                 "counts/mask must be native [bins,genes], mask boolean")
        _require(self.counts.device == self.mask.device == self.query.features.device,
                 "training input device mismatch")
        _require(isinstance(self.group_id, str) and bool(self.group_id), "explicit patient/source weighting group required")
        observed = self.counts[self.mask]
        _require(bool(self.mask.any()), "training scene has no observed entries")
        _require(not self.counts.requires_grad and bool(torch.isfinite(observed).all()) and
                 bool((observed >= 0).all()) and bool((observed == observed.round()).all()),
                 "observed counts must be finite nonnegative integers; normalized targets forbidden")
        _require(bool((self.counts[~self.mask] == 0).all()),
                 "unobserved storage must be zero with mask=False; these are not observed zeros")


@dataclass(frozen=True)
class FeatureScaler:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    fit_scene_ids: tuple[str, ...]
    recipe_id: str
    scaler_id: str

    def __post_init__(self) -> None:
        _require(isinstance(self.mean, tuple) and isinstance(self.scale, tuple) and
                 len(self.mean) == len(self.scale) > 0, "scaler moments must be immutable tuples")
        _ids(self.fit_scene_ids, len(self.fit_scene_ids), "scaler fitting scenes")
        _require(bool(self.fit_scene_ids) and bool(self.recipe_id) and bool(self.scaler_id),
                 "scaler fitting identities required")
        _require(all(math.isfinite(x) for x in self.mean) and
                 all(math.isfinite(x) and x > 0 for x in self.scale), "invalid scaler moments")

    def transform(self, features: Tensor) -> Tensor:
        _require(len(self.mean) == len(self.scale) == features.shape[-1], "scaler feature width mismatch")
        _require(all(math.isfinite(x) for x in self.mean) and
                 all(math.isfinite(x) and x > 0 for x in self.scale), "invalid scaler")
        return (features - features.new_tensor(self.mean)) / features.new_tensor(self.scale)


def fit_feature_scaler(scenes: Sequence[TrainingScene], *, scaler_id: str,
                       min_scale: float = 1e-8) -> FeatureScaler:
    """Fit atom-weighted population moments exclusively on supplied fitting scenes."""
    _require(bool(scenes) and bool(scaler_id) and math.isfinite(min_scale) and min_scale > 0,
             "explicit nonempty fitting set, identity and positive scale floor required")
    for scene in scenes:
        scene.validate()
    ids = tuple(s.query.metadata.scene_id for s in scenes)
    _ids(ids, len(ids), "scaler fitting scenes")
    recipe = scenes[0].query.metadata.feature_recipe_id
    _require(all(s.query.metadata.feature_recipe_id == recipe and s.query.metadata.scaler_id == "identity"
                 for s in scenes), "fit scaler on same-recipe raw fitting descriptors only")
    n, mean, m2 = 0, None, None
    for scene in scenes:
        x = scene.query.features.detach().to(device="cpu", dtype=torch.float64)
        batch_n = x.shape[0]
        batch_mean = x.mean(0)
        batch_m2 = ((x - batch_mean) ** 2).sum(0)
        if mean is None:
            mean, m2, n = batch_mean, batch_m2, batch_n
        else:
            _require(mean.shape == batch_mean.shape, "descriptor widths differ")
            delta = batch_mean - mean
            m2 = m2 + batch_m2 + delta.square() * n * batch_n / (n + batch_n)
            mean = mean + delta * batch_n / (n + batch_n)
            n += batch_n
    scale = (m2 / n).sqrt().clamp_min(min_scale)
    return FeatureScaler(tuple(mean.tolist()), tuple(scale.tolist()), ids, recipe, scaler_id)


@dataclass(frozen=True)
class GridGeometry:
    atom_ids: tuple[str, ...]
    boxes_xyxy: Tensor
    areas: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    contact: Tensor
    coordinate_id: str
    recipe_id: str
    reference_area_px2: float


@dataclass(frozen=True)
class CaptureGeometry:
    capture: Tensor
    bin_ids: tuple[str, ...]
    coordinate_id: str
    convention_id: str
    sensitivity_id: str
    capture_kind: str
    bucket_visits: int
    candidate_intersections: int


def rectangular_capture(geometry: GridGeometry, *, boxes_xyxy: Sequence[tuple[float, float, float, float]],
                        bin_ids: tuple[str, ...], efficiencies: Sequence[float],
                        coordinate_id: str, convention_id: str, sensitivity_id: str,
                        capture_kind: str, max_work: int) -> CaptureGeometry:
    """Integrate explicitly supplied piecewise-constant rectangle collection weights.

    Uniform atom footprints give C_ia=e_i*area(rect_i intersect atom_a)/area(atom_a).
    Coordinates must already be in the SAME image frame; this function estimates
    no transform. Probability mode conservatively requires disjoint rectangles.
    Work cap counts bucket visits and candidate intersection tests, including
    footprint-overlap tests. No dense native-by-atom matrix is allocated.
    """
    _require(coordinate_id == geometry.coordinate_id and bool(convention_id) and bool(sensitivity_id),
             "explicit matching coordinate frame and convention/sensitivity IDs required")
    _require(capture_kind in ("probability", "dimensionless_weight"), "unknown capture kind")
    _require(isinstance(max_work, int) and max_work > 0, "positive explicit capture work cap required")
    _ids(bin_ids, len(boxes_xyxy), "capture bins")
    _require(bool(bin_ids) and len(efficiencies) == len(bin_ids), "one explicit efficiency per bin required")
    boxes = tuple(tuple(float(v) for v in box) for box in boxes_xyxy)
    _require(all(len(b) == 4 and all(math.isfinite(v) for v in b) and b[2] > b[0] and b[3] > b[1]
                 for b in boxes), "capture rectangles must have finite positive extent")
    _require(all(math.isfinite(e) and e > 0 for e in efficiencies), "positive finite collection weights required")
    if capture_kind == "probability":
        _require(all(e <= 1 for e in efficiencies), "probability efficiency must be <=1")
    atom_boxes = geometry.boxes_xyxy.detach().cpu().tolist()
    _require(bool(atom_boxes) and all(len(b) == 4 and all(math.isfinite(v) for v in b) and
                                    b[2] > b[0] and b[3] > b[1] for b in atom_boxes),
             "positive finite atom rectangles required")
    # This routine consumes the deterministic GridGeometry builder, not arbitrary
    # overlapping segmented shapes. Bucket size only affects search work, not C.
    bw = max(b[2] - b[0] for b in atom_boxes)
    bh = max(b[3] - b[1] for b in atom_boxes)
    visits = tests = 0

    def charge(*, visit: bool = False) -> None:
        nonlocal visits, tests
        if visit:
            visits += 1
        else:
            tests += 1
        _require(visits + tests <= max_work, "capture construction exceeded declared work cap; no result returned")

    def keys(b):
        for y in range(math.floor(b[1] / bh), math.ceil(b[3] / bh)):
            for x in range(math.floor(b[0] / bw), math.ceil(b[2] / bw)):
                charge(visit=True)
                yield (y, x)

    def overlap(left, right):
        charge()
        return max(0., min(left[2], right[2]) - max(left[0], right[0])) * max(
            0., min(left[3], right[3]) - max(left[1], right[1]))

    atoms_by_bucket: dict[tuple[int, int], list[int]] = {}
    for a, b in enumerate(atom_boxes):
        for key in keys(b):
            atoms_by_bucket.setdefault(key, []).append(a)
    bins_by_bucket: dict[tuple[int, int], list[int]] = {}
    rows, cols, values = [], [], []
    for i, b in enumerate(boxes):
        candidates: set[int] = set()
        previous: set[int] = set()
        for key in keys(b):
            candidates.update(atoms_by_bucket.get(key, ()))
            if capture_kind == "probability":
                previous.update(bins_by_bucket.get(key, ()))
                bins_by_bucket.setdefault(key, []).append(i)
        if capture_kind == "probability":
            previous.discard(i)
            _require(all(overlap(b, boxes[j]) == 0 for j in sorted(previous)),
                     "probability rectangle convention requires nonoverlapping capture footprints")
        count_before = len(values)
        for a in sorted(candidates):
            area = overlap(b, atom_boxes[a])
            if area > 0:
                ab = atom_boxes[a]
                values.append(float(efficiencies[i]) * area / ((ab[2] - ab[0]) * (ab[3] - ab[1])))
                rows.append(i)
                cols.append(a)
        _require(len(values) > count_before, "capture bin has no overlap with retained atoms")
    capture = torch.sparse_coo_tensor(torch.tensor([rows, cols], dtype=torch.long,
                                                   device=geometry.areas.device),
                                     torch.tensor(values, dtype=geometry.areas.dtype, device=geometry.areas.device),
                                     (len(bin_ids), len(atom_boxes))).coalesce()
    return CaptureGeometry(capture, bin_ids, coordinate_id, convention_id, sensitivity_id,
                           capture_kind, visits, tests)


def rectangular_microdomains(*, width_px: int, height_px: int, tile_width_px: int,
                            tile_height_px: int, reference_area_px2: float,
                            coordinate_id: str, recipe_id: str,
                            retained_cells: tuple[tuple[int, int], ...] | None = None,
                            dtype: torch.dtype = torch.float64) -> GridGeometry:
    """Half-open row-major rectangles, optionally retaining declared whole cells.

    No pixel reads or tissue detection. The external mask recipe selects whole
    (row,column) tiles; partial pixel masks require a separately supplied geometry.
    Conductance = shared-face length / center distance in image pixels. Contact
    averages adjacent source densities using the same fixed base weights.
    """
    _require(all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in
                 (width_px, height_px, tile_width_px, tile_height_px)), "positive integer dimensions required")
    _require(dtype in (torch.float32, torch.float64), "floating geometry dtype required")
    _require(bool(coordinate_id) and bool(recipe_id) and math.isfinite(reference_area_px2)
             and reference_area_px2 > 0, "explicit coordinate/recipe/reference area required")
    nr, nc = math.ceil(height_px / tile_height_px), math.ceil(width_px / tile_width_px)
    cells = tuple((r, c) for r in range(nr) for c in range(nc)) if retained_cells is None else tuple(sorted(retained_cells))
    _require(bool(cells) and len(set(cells)) == len(cells) and
             all(isinstance(r, int) and isinstance(c, int) and 0 <= r < nr and 0 <= c < nc for r, c in cells),
             "retained cells must be unique valid grid coordinates")
    boxes = [(c * tile_width_px, r * tile_height_px, min((c + 1) * tile_width_px, width_px),
              min((r + 1) * tile_height_px, height_px)) for r, c in cells]
    lookup = {cell: i for i, cell in enumerate(cells)}
    pairs, values = [], []
    for (r, c), i in lookup.items():
        x0, y0, x1, y1 = boxes[i]
        for neighbor in ((r, c + 1), (r + 1, c)):
            if neighbor not in lookup:
                continue
            j = lookup[neighbor]
            q0, p0, q1, p1 = boxes[j]
            horizontal = neighbor[0] == r
            face = min(y1, p1) - max(y0, p0) if horizontal else min(x1, q1) - max(x0, q0)
            distance = (q0 + q1 - x0 - x1) / 2 if horizontal else (p0 + p1 - y0 - y1) / 2
            pairs.append((i, j))
            values.append(face / distance)
    edges = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
    weight = torch.tensor(values, dtype=dtype)
    directed = torch.cat((edges, edges.flip(0)), dim=1)
    dv = torch.cat((weight, weight))
    degree = torch.zeros(len(cells), dtype=dtype).index_add_(0, directed[0], dv)
    contact = torch.sparse_coo_tensor(directed, dv / degree[directed[0]],
                                      (len(cells), len(cells))).coalesce()
    b = torch.tensor(boxes, dtype=dtype)
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / reference_area_px2
    return GridGeometry(tuple(f"{recipe_id}:r{r}:c{c}" for r, c in cells), b, areas,
                        edges, weight, contact, coordinate_id, recipe_id, reference_area_px2)
