"""Public Stage S0/S1 dataset loaders (10x Visium HD, paired H&E-Xenium, HEST-1k, scRNA priors).

All loaders enforce:
- Strict coarse-only supervision contracts for super-resolution (Visium HD 64->16 um, Xenium 55 um -> cells)
- Exact capture quadrature W_child_to_token matching the encoder's GxG spatial token grid
- Strict (study_id, patient_id) deduplication and patient-disjoint CV splits for HEST-1k
- Zero fine-label or test-patient leakage
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse

from ..models.helix_b import fixed_groups
from .geometry_warp import (
    HDLatticeOrientation, aligned_in_bounds, as_affine, patch_transforms,
    polygon_token_areas, transform_points, verify_hd_lattice_orientation,
)


@dataclass
class SuperResSlide:
    slide_id: str
    modality: str  # "visium_hd" | "xenium_paired"
    genes: tuple[str, ...]
    coarse_counts: np.ndarray        # [N_coarse, G] int64
    coarse_xy: np.ndarray            # [N_coarse, 2] float64
    coarse_grid: np.ndarray          # [N_coarse, 2] int64
    super_groups: np.ndarray         # [N_super, 4] int64 (disjoint 2x2 coarse blocks)
    coarse_quadrature: np.ndarray    # [N_coarse, T] float64, row sums = 1.0
    fine_counts: np.ndarray          # [N_fine, G] int64 (EVALUATION ONLY)
    fine_xy: np.ndarray              # [N_fine, 2] float64
    fine_parent: np.ndarray          # [N_fine] int64 in [0, N_coarse)
    fine_capture_w: np.ndarray       # [N_fine, T] float64, sum_{c in p} W_c == coarse_quadrature[p]
    fine_area: np.ndarray            # [N_fine] float64 > 0
    coarse_tokens: np.ndarray | None = None   # [N_coarse, T, 64] float16
    coarse_cls: np.ndarray | None = None      # [N_coarse, D_cls] float32
    coarse_xy_px: np.ndarray | None = None    # [N_coarse, 2] H&E WSI pixel coords (if distinct from coarse_xy)
    wsi_path: str | None = None
    crop_px: float = 224.0
    fine_domain_labels: np.ndarray | None = None  # optional [N_fine] int64 for E2 boundary eval
    donor_id: str | None = None               # optional donor grouping (e.g. Xenium Rep1/Rep2 share donor)
    patch_to_he: np.ndarray | None = None    # [N_coarse, 3, 3], unit window -> level-0 WSI XY
    footprint_um: float | None = None
    lattice_orientation: HDLatticeOrientation | None = None
    polygon_exclusions: dict[str, int] = field(default_factory=dict)

    def validate_capture_nesting(self, tol: float = 1e-12) -> float:
        """Verify sum_{c in p} fine_capture_w[c] == coarse_quadrature[p] for every active parent."""
        parents = np.unique(self.fine_parent)
        summed = np.zeros_like(self.coarse_quadrature, dtype=np.float64)
        np.add.at(summed, self.fine_parent, self.fine_capture_w.astype(np.float64))
        diff = np.abs(summed[parents] - self.coarse_quadrature[parents])
        max_err = float(diff.max()) if len(parents) else 0.0
        if not np.isfinite(max_err) or max_err > tol:
            raise ValueError(f"{self.slide_id}: capture quadrature nesting error {max_err:.3e} > {tol}")
        return max_err


@dataclass
class HestSlide:
    slide_id: str
    study_id: str
    patient_id: str
    organ: str
    genes: tuple[str, ...]
    counts: np.ndarray                # [N_spots, G] int64
    xy: np.ndarray                    # [N_spots, 2] float64
    tokens: np.ndarray | None = None  # [N_spots, T, 64] float16
    cls: np.ndarray | None = None     # [N_spots, D_cls] float32
    wsi_path: str | None = None
    crop_px: float = 224.0

    @property
    def unique_patient_key(self) -> str:
        return f"{self.study_id}::{self.patient_id}"


@dataclass(frozen=True)
class CohortSplit:
    fold_name: str
    train_slides: tuple[HestSlide, ...]
    held_slides: tuple[HestSlide, ...]

    def __post_init__(self) -> None:
        tr = {s.unique_patient_key for s in self.train_slides}
        he = {s.unique_patient_key for s in self.held_slides}
        if not tr or not he or not tr.isdisjoint(he):
            raise ValueError(f"{self.fold_name}: empty or patient-leaked split")


@dataclass
class TissuePrior:
    source: str
    genes: tuple[str, ...]
    embeddings: np.ndarray  # [G, D_prior] float32, L2-normalized rows


def _read_10x_h5(h5_path: Path) -> tuple[np.ndarray, tuple[str, ...], sparse.csr_matrix]:
    """Read 10x filtered_feature_bc_matrix.h5 -> (barcodes, gene_symbols, CSR [spots, genes])."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        if "matrix" not in f:
            raise ValueError(f"{h5_path}: missing 'matrix' group in 10x H5 file")
        g = f["matrix"]
        barcodes = np.array([b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]])
        feats = g["features"]
        raw_names = feats["name"][:] if "name" in feats else feats["id"][:]
        genes = tuple(n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names)
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(v) for v in g["shape"][:])
        # 10x stores CSC [n_genes, n_barcodes]; transpose gives CSR [n_barcodes, n_genes].
        mat = sparse.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()
    return barcodes, genes, mat


def _read_positions_table(spatial_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read Visium HD tissue_positions.parquet or .csv -> (barcodes, grid_rc [N,2], xy_px [N,2])."""
    import pandas as pd

    pq = spatial_dir / "tissue_positions.parquet"
    csv_hdr = spatial_dir / "tissue_positions.csv"
    csv_nohdr = spatial_dir / "tissue_positions_list.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
    elif csv_hdr.exists():
        df = pd.read_csv(csv_hdr)
    elif csv_nohdr.exists():
        df = pd.read_csv(
            csv_nohdr,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        )
    else:
        raise FileNotFoundError(f"No tissue_positions file found in {spatial_dir}")

    if "in_tissue" in df.columns:
        df = df[df["in_tissue"].astype(int) == 1].reset_index(drop=True)
    barcodes = df["barcode"].astype(str).to_numpy()
    grid = df[["array_row", "array_col"]].to_numpy(dtype=np.int64)
    xy = df[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
    return barcodes, grid, xy


def _square_subbin_capture_weights(
    fine_offsets_rc: np.ndarray,
    ratio: int,
    grid_size: int,
) -> np.ndarray:
    """Exact token quadrature for integer sub-bins inside a parent square bin.

    fine_offsets_rc: [N_fine, 2] integer (dr, dc) in [0, ratio - 1]
    grid_size: spatial token grid side G (e.g. 16 for UNI2-h/Virchow2, 14 for Kaiko)
    Returns [N_fine, G*G] float64 where summing all ratio^2 sub-bins equals uniform 1/(G*G).
    """
    token = np.arange(grid_size)[None, :] * ratio
    child = np.arange(ratio)[:, None] * grid_size
    overlap = (np.minimum(token + ratio, child + grid_size) - np.maximum(token, child)).clip(0)
    areas = (overlap[:, None, :, None] * overlap[None, :, None, :]) / (ratio * grid_size) ** 2
    return areas.reshape(ratio, ratio, grid_size**2)[tuple(fine_offsets_rc.T)]


def _wsi_dimensions(wsi_path: str | Path) -> tuple[int, int] | None:
    """Return (width, height) from image header without decoding full pixel buffers."""
    p = Path(wsi_path)
    if not p.exists():
        return None
    try:
        import openslide

        with openslide.OpenSlide(str(p)) as slide:
            return int(slide.dimensions[0]), int(slide.dimensions[1])
    except Exception:
        pass
    if p.suffix.lower() in (".tif", ".tiff", ".btf", ".svs"):
        try:
            import tifffile

            with tifffile.TiffFile(str(p)) as tif:
                shape = tif.series[0].shape
                if len(shape) == 3 and shape[2] in (3, 4):
                    return int(shape[1]), int(shape[0])
                if len(shape) == 3 and shape[0] in (3, 4):
                    return int(shape[2]), int(shape[1])
                if len(shape) == 2:
                    return int(shape[1]), int(shape[0])
        except Exception:
            pass
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(p) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        return None


def _visium_hd_crop_px(spatial_dir: Path, c_xy: np.ndarray, c_grid: np.ndarray) -> float:
    """Infer exact full-res pixel width of one coarse Visium HD bin from scalefactors or lattice pitch."""
    sf_path = spatial_dir / "scalefactors_json.json"
    if sf_path.exists():
        try:
            sf = json.loads(sf_path.read_text(encoding="utf-8"))
            for key in ("spot_diameter_fullres", "bin_size_fullres"):
                val = sf.get(key)
                if val is not None and float(val) > 1.0:
                    return float(val)
        except Exception:
            pass
    # Fallback: median Euclidean distance between lattice-adjacent coarse bins.
    lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(c_grid)}
    dists = []
    for i, (r, c) in enumerate(c_grid):
        for nr, nc in ((int(r), int(c) + 1), (int(r) + 1, int(c))):
            j = lookup.get((nr, nc))
            if j is not None:
                dists.append(float(np.linalg.norm(c_xy[j] - c_xy[i])))
            if len(dists) >= 2000:
                break
        if len(dists) >= 2000:
            break
    return float(np.median(dists)) if dists else 224.0


def _hd_center_transform(matrix, ratio, origin=(0., 0.)):
    bin_center = np.diag([ratio, ratio, 1.])
    bin_center[:2, 2] = np.asarray(origin) + (ratio - 1) / 2
    return as_affine(matrix) @ bin_center


def _hd_feature_slice_transform(root, feature_slice_h5, fine_um, origin):
    import h5py

    path = Path(feature_slice_h5) if feature_slice_h5 is not None else next(
        (directory / name for directory in (root, root / "outs")
         for name in ("hd_feature_slice.h5", "feature_slice.h5") if (directory / name).is_file()), None
    )
    if path is None:
        return None
    with h5py.File(path, "r") as h5:
        metadata = json.loads(h5.attrs["metadata_json"])
    transform = metadata["transform_matrices"]["spot_colrow_to_microscope_colrow"]
    if transform is None:
        return None
    ratio = fine_um / float(metadata["spot_pitch"])
    if ratio < 1 or not ratio.is_integer():
        raise ValueError("HD fine bins must span an integer number of feature-slice spots")
    return _hd_center_transform(transform, ratio, origin)


def load_visium_hd_slide(
    root_dir: str | Path,
    *,
    slide_id: str | None = None,
    coarse_um: int = 16,
    fine_um: int = 8,
    gene_panel: Sequence[str] | None = None,
    top_n_genes: int = 250,
    grid_size: int = 16,
    wsi_path: str | Path | None = None,
    crop_px: float | None = None,
    donor_id: str | None = None,
    feature_slice_h5: str | Path | None = None,
    feature_slice_origin_colrow: tuple[float, float] = (0., 0.),
) -> SuperResSlide:
    """Load nested Visium HD bins, synthesizing complete parents when only fine bins are available."""
    root = Path(root_dir)
    if fine_um <= 0 or coarse_um < fine_um or coarse_um % fine_um != 0:
        raise ValueError(f"coarse_um={coarse_um} must be an integer multiple of fine_um={fine_um}")
    ratio = coarse_um // fine_um

    binned = root / "binned_outputs" if (root / "binned_outputs").exists() else root
    c_dir = binned / f"square_{coarse_um:03d}um"
    f_dir = binned / f"square_{fine_um:03d}um"

    def read_bins(directory: Path):
        barcodes, genes, matrix = _read_10x_h5(directory / "filtered_feature_bc_matrix.h5")
        pos_barcodes, grid, xy = _read_positions_table(directory / "spatial")
        row_lookup = {b: i for i, b in enumerate(barcodes)}
        keep = [i for i, b in enumerate(pos_barcodes) if b in row_lookup]
        rows = [row_lookup[pos_barcodes[i]] for i in keep]
        return genes, grid[keep], xy[keep], matrix[rows]

    f_genes, f_grid, f_xy, f_mat = read_bins(f_dir)
    if c_dir.is_dir():
        c_genes, c_grid, c_xy, c_mat = read_bins(c_dir)
        if crop_px is None:
            crop_px = _visium_hd_crop_px(c_dir / "spatial", c_xy, c_grid)
    else:
        c_genes = f_genes
        n_children = ratio**2
        # Sorting each block by child offset also checks that no offset is missing or duplicated.
        r, c = f_grid.T
        offset = (r % ratio) * ratio + c % ratio
        order = np.lexsort((offset, c // ratio, r // ratio))
        parents = f_grid[order] // ratio
        c_grid, starts, sizes = np.unique(parents, axis=0, return_index=True, return_counts=True)
        complete = np.flatnonzero(sizes == n_children)
        children = order[starts[complete, None] + np.arange(n_children)]
        distinct = np.all(offset[children] == np.arange(n_children), axis=1)
        children = children[distinct]
        c_grid = c_grid[complete[distinct]]
        if len(children) == 0:
            raise ValueError(f"{slide_id or root.name}: no complete {coarse_um} um parents in {f_dir}")
        child_xy = f_xy[children]
        c_xy = child_xy.mean(axis=1)
        if crop_px is None:
            steps = child_xy[:1000, [1, ratio]] - child_xy[:1000, :1]
            crop_px = ratio * float(np.median(np.linalg.norm(steps, axis=-1)))
        aggregate = sparse.csr_matrix(
            (np.ones(children.size, dtype=np.int64), children.ravel(), np.arange(len(children) + 1) * n_children),
            shape=(len(children), len(f_grid)),
        )
        c_mat = aggregate @ f_mat

    fine_transform = _hd_feature_slice_transform(root, feature_slice_h5, fine_um, feature_slice_origin_colrow)
    fine_orientation = verify_hd_lattice_orientation(f_grid, f_xy, fine_transform)
    coarse_transform = _hd_center_transform(fine_orientation.colrow_to_he, ratio)
    coarse_orientation = verify_hd_lattice_orientation(
        c_grid, c_xy, coarse_transform, p95_tolerance_bins=.25 / ratio, max_tolerance_bins=.5 / ratio,
    )
    aligned_centers = transform_points(coarse_transform, c_grid[:, ::-1])
    patch_to_he = patch_transforms(aligned_centers, coarse_orientation.basis_xy)
    resolved_crop_px = float(crop_px)
    # Filter coarse bins whose full H&E crop falls outside the WSI bounds.
    if wsi_path is not None:
        wh = _wsi_dimensions(wsi_path)
        if wh is not None:
            in_bounds = aligned_in_bounds(patch_to_he, wh)
            if not np.all(in_bounds):
                c_grid = c_grid[in_bounds]
                c_xy = c_xy[in_bounds]
                c_mat = c_mat[in_bounds]
                patch_to_he = patch_to_he[in_bounds]
                aligned_centers = aligned_centers[in_bounds]

    # Select shared unique genes strictly from coarse training totals (zero fine peeking!).
    c_gene_idx = {}
    for i, g in enumerate(c_genes):
        if g not in c_gene_idx:
            c_gene_idx[g] = i
    f_gene_idx = {}
    for i, g in enumerate(f_genes):
        if g not in f_gene_idx:
            f_gene_idx[g] = i
    shared = [g for g in c_gene_idx if g in f_gene_idx]

    if gene_panel is not None:
        selected_genes = tuple(g for g in gene_panel if g in c_gene_idx and g in f_gene_idx)
    else:
        c_totals = np.asarray(c_mat[:, [c_gene_idx[g] for g in shared]].sum(axis=0)).ravel()
        order = np.argsort(-c_totals, kind="stable")[:top_n_genes]
        selected_genes = tuple(shared[i] for i in order if c_totals[i] > 0)

    c_counts = np.asarray(c_mat[:, [c_gene_idx[g] for g in selected_genes]].toarray(), dtype=np.int64)

    # Exact geometric parent-child nesting by integer lattice quotient.
    parent_lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(c_grid)}
    parent_indices = []
    offsets_rc = []
    fine_valid = []
    for idx, (fr, fc) in enumerate(f_grid):
        pr, pc = int(fr) // ratio, int(fc) // ratio
        p_idx = parent_lookup.get((pr, pc))
        if p_idx is not None:
            fine_valid.append(idx)
            parent_indices.append(p_idx)
            offsets_rc.append((int(fr) % ratio, int(fc) % ratio))

    fine_valid_arr = np.asarray(fine_valid, dtype=np.int64)
    fine_parent = np.asarray(parent_indices, dtype=np.int64)
    offsets_arr = np.asarray(offsets_rc, dtype=np.int64).reshape(-1, 2)

    # Only retain parents that have complete ratio^2 fine children for exact mass conservation checks.
    child_counts = np.bincount(fine_parent, minlength=len(c_counts))
    flat_offset = offsets_arr[:, 0] * ratio + offsets_arr[:, 1]
    distinct = np.unique(fine_parent * ratio**2 + flat_offset) // ratio**2
    distinct_counts = np.bincount(distinct, minlength=len(c_counts))
    complete_parents = (child_counts == ratio**2) & (distinct_counts == ratio**2)
    if not np.any(complete_parents):
        raise ValueError(f"{slide_id or root.name}: no complete {coarse_um} um parents inside the image")
    keep_fine = complete_parents[fine_parent]
    fine_parent = fine_parent[keep_fine]
    offsets_arr = offsets_arr[keep_fine]
    fine_rows = fine_valid_arr[keep_fine]
    f_counts = f_mat[fine_rows][:, [f_gene_idx[g] for g in selected_genes]].toarray().astype(np.int64)
    f_xy = f_xy[fine_rows]

    t_count = grid_size * grid_size
    coarse_quad = np.full((len(c_counts), t_count), 1.0 / t_count, dtype=np.float64)
    fine_w = _square_subbin_capture_weights(offsets_arr, ratio=ratio, grid_size=grid_size)
    fine_area = fine_w.sum(axis=1)

    super_groups = fixed_groups(c_grid, hexagonal=False)
    slide = SuperResSlide(
        slide_id=slide_id or root.name,
        modality="visium_hd",
        genes=selected_genes,
        coarse_counts=c_counts,
        coarse_xy=c_xy,
        coarse_grid=c_grid,
        super_groups=super_groups,
        coarse_quadrature=coarse_quad,
        fine_counts=f_counts,
        fine_xy=f_xy,
        fine_parent=fine_parent,
        fine_capture_w=fine_w,
        fine_area=fine_area,
        coarse_xy_px=aligned_centers,
        wsi_path=str(wsi_path) if wsi_path else None,
        crop_px=resolved_crop_px,
        donor_id=donor_id,
        patch_to_he=patch_to_he,
        footprint_um=float(coarse_um),
        lattice_orientation=fine_orientation,
    )
    slide.validate_capture_nesting()
    return slide


def _cell_token_areas(polygons, centers, parent, width, grid_size, *, exclude_invalid=False):
    frame = patch_transforms(centers, np.eye(2) * width)
    areas = np.zeros((len(polygons), grid_size**2), dtype=np.float64)
    exclusions = {"missing": 0, "invalid": 0, "outside_parent": 0}
    for i, polygon in enumerate(polygons):
        if polygon is None and exclude_invalid:
            exclusions["missing"] += 1
            continue
        try:
            areas[i] = polygon_token_areas(polygon, frame[parent[i]], grid_size)
        except ValueError:
            if not exclude_invalid:
                raise
            exclusions["invalid"] += 1
            continue
        exclusions["outside_parent"] += int(not areas[i].any())
    return areas, exclusions


def _normalize_cell_areas(areas, parent, n_parents):
    total = np.bincount(parent, weights=areas.sum(1), minlength=n_parents)
    if np.any(total[parent] <= 0):
        raise ValueError("At least one parent has zero cell polygon overlap")
    weights = areas / total[parent, None]
    quad = np.zeros((n_parents, areas.shape[1]), dtype=np.float64)
    np.add.at(quad, parent, weights)
    quad[total == 0] = 1 / areas.shape[1]
    return weights, quad


def build_cell_polygon_capture(
    cell_polygons: Sequence[np.ndarray],
    parent_centers_xy: np.ndarray,
    cell_parent: np.ndarray,
    *,
    spot_width_um: float = 55.0,
    grid_size: int = 16,
    sub_samples: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect cell polygons with assay-frame tokens and normalize within parents.

    The historical sub_samples keyword is accepted. Area integration is exact.
    """
    parent = np.asarray(cell_parent, dtype=np.int64)
    if (parent.shape != (len(cell_polygons),) or np.any((parent < 0) | (parent >= len(parent_centers_xy)))
            or grid_size < 1 or spot_width_um <= 0):
        raise ValueError("Invalid cell parent indices, capture width or token grid")
    areas, _ = _cell_token_areas(cell_polygons, parent_centers_xy, parent, spot_width_um, grid_size)
    if np.any(areas.sum(1) == 0):
        raise ValueError("Cell polygon does not intersect its assigned parent")
    return _normalize_cell_areas(areas, parent, len(parent_centers_xy))


def map_xenium_um_to_he_pixels(
    xy_um: np.ndarray,
    alignment_matrix: np.ndarray,
    *,
    xenium_um_per_px: float = 0.2125,
    virtual_spot_um: float = 55.0,
) -> tuple[np.ndarray, float]:
    """Map Xenium physical um coordinates to H&E WSI pixels using 10x's 3x3 alignment matrix.

    10x Xenium *_he_imagealignment.csv stores A (3x3) mapping H&E pixel -> Xenium morphology pixel:
        [x_morph, y_morph, 1]^T = A @ [x_he, y_he, 1]^T
    where x_morph = x_um / xenium_um_per_px. Thus [x_he, y_he, 1]^T = A^{-1} @ [x_morph, y_morph, 1]^T.
    Returns (xy_he_px [N, 2], crop_px_for_virtual_spot).
    """
    um_to_he = _xenium_um_to_he(alignment_matrix, xenium_um_per_px)
    crop_px = virtual_spot_um * np.sqrt(abs(np.linalg.det(um_to_he[:2, :2])))
    return transform_points(um_to_he, xy_um), float(crop_px)


def _xenium_um_to_he(alignment_matrix, um_per_px):
    if not np.isfinite(um_per_px) or um_per_px <= 0:
        raise ValueError("Xenium microscope pixel size must be positive and finite")
    return np.linalg.solve(as_affine(alignment_matrix), np.diag([1 / um_per_px, 1 / um_per_px, 1.]))


def load_xenium_paired_slide(
    root_dir: str | Path,
    *,
    slide_id: str | None = None,
    donor_id: str | None = None,
    virtual_spot_um: float = 55.0,
    min_cells_per_spot: int = 2,
    gene_panel: Sequence[str] | None = None,
    grid_size: int = 16,
    wsi_path: str | Path | None = None,
    alignment_csv: str | Path | None = None,
    xenium_um_per_px: float = 0.2125,
) -> SuperResSlide:
    """Load 10x paired H&E-Xenium bundle, aggregating cells into disjoint 55 um virtual spots."""
    import pandas as pd

    root = Path(root_dir)
    if not np.isfinite(virtual_spot_um) or virtual_spot_um <= 0 or grid_size < 1 or min_cells_per_spot < 1:
        raise ValueError("Xenium requires a positive capture width, grid size and cell threshold")
    cell_ids, genes, mat = _read_10x_h5(root / "cell_feature_matrix.h5")
    cells_pq = root / "cells.parquet"
    cells_csv = root / "cells.csv.gz"
    if cells_pq.exists():
        cells_df = pd.read_parquet(cells_pq)
    elif cells_csv.exists():
        cells_df = pd.read_csv(cells_csv)
    else:
        raise FileNotFoundError(f"Missing cells.parquet / cells.csv.gz in {root}")

    b_pq = root / "cell_boundaries.parquet"
    b_csv = root / "cell_boundaries.csv.gz"
    if b_pq.exists():
        bnd_df = pd.read_parquet(b_pq)
    elif b_csv.exists():
        bnd_df = pd.read_csv(b_csv)
    else:
        raise FileNotFoundError(f"Missing cell_boundaries.parquet / .csv.gz in {root}")

    cid_map = {c: i for i, c in enumerate(cell_ids)}
    cells_df["cell_id"] = cells_df["cell_id"].astype(str)
    cells_df = cells_df[cells_df["cell_id"].isin(cid_map)].reset_index(drop=True)
    rows = [cid_map[c] for c in cells_df["cell_id"]]
    mat = mat[rows]

    gene_idx = {g: i for i, g in enumerate(genes)}
    if gene_panel is not None:
        selected_genes = tuple(g for g in gene_panel if g in gene_idx)
    else:
        selected_genes = tuple(dict.fromkeys(genes))
    cell_counts = np.asarray(mat[:, [gene_idx[g] for g in selected_genes]].toarray(), dtype=np.int64)
    cell_xy = cells_df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)

    # Disjoint virtual_spot_um lattice assignment.
    origin = cell_xy.min(axis=0)
    grid_rc = np.floor((cell_xy - origin[None, :]) / virtual_spot_um).astype(np.int64)
    # Flip (x, y) -> (row, col)
    grid_rc = grid_rc[:, ::-1]
    unique_rc, inv, counts_per_spot = np.unique(grid_rc, axis=0, return_inverse=True, return_counts=True)
    valid_spots = counts_per_spot >= min_cells_per_spot
    spot_remap = np.full(len(unique_rc), -1, dtype=np.int64)
    spot_remap[valid_spots] = np.arange(int(valid_spots.sum()), dtype=np.int64)
    cell_parent = spot_remap[inv]
    keep_cells = cell_parent >= 0

    kept_cell_ids = cells_df["cell_id"].to_numpy()[keep_cells]
    cell_counts = cell_counts[keep_cells]
    cell_xy = cell_xy[keep_cells]
    cell_parent = cell_parent[keep_cells]
    coarse_grid = unique_rc[valid_spots]
    coarse_xy = origin[None, :] + (coarse_grid[:, ::-1] + 0.5) * virtual_spot_um

    # H&E alignment CSV takes precedence over optional auxiliary-image alignments.
    align_path = Path(alignment_csv) if alignment_csv else next(
        iter(sorted(root.glob("*he_imagealignment.csv")) or sorted(root.glob("*alignment*.csv"))), None
    )
    coarse_xy_px: np.ndarray | None = None
    patch_to_he: np.ndarray | None = None
    crop_px = 224.0
    if align_path is not None and align_path.exists():
        # Read optional experiment.xenium pixel_size if present.
        exp_json = root / "experiment.xenium"
        um_per_px = float(xenium_um_per_px)
        if exp_json.exists():
            try:
                um_per_px = float(json.loads(exp_json.read_text(encoding="utf-8")).get("pixel_size", um_per_px))
            except Exception:
                pass
        a_mat = np.loadtxt(align_path, delimiter=",", dtype=np.float64)
        um_to_he = _xenium_um_to_he(a_mat, um_per_px)
        coarse_xy_px = transform_points(um_to_he, coarse_xy)
        patch_to_he = um_to_he @ patch_transforms(coarse_xy, np.eye(2) * virtual_spot_um)
        crop_px = virtual_spot_um * np.sqrt(abs(np.linalg.det(um_to_he[:2, :2])))
    elif wsi_path is not None or alignment_csv is not None:
        raise FileNotFoundError(
            f"{root}: wsi_path was provided for Xenium slide, but no 3x3 *_alignment*.csv matrix was found. "
            "Pass alignment_csv explicitly so H&E crops align accurately with Xenium um coordinates."
        )

    # Filter virtual spots (and their child cells) whose full H&E crop falls outside WSI bounds.
    if wsi_path is not None and patch_to_he is not None:
        wh = _wsi_dimensions(wsi_path)
        if wh is not None:
            in_bounds = aligned_in_bounds(patch_to_he, wh)
            if not np.all(in_bounds):
                remap = np.full(len(coarse_grid), -1, dtype=np.int64)
                remap[in_bounds] = np.arange(int(in_bounds.sum()), dtype=np.int64)
                new_parent = remap[cell_parent]
                keep_c = new_parent >= 0
                kept_cell_ids = kept_cell_ids[keep_c]
                cell_counts = cell_counts[keep_c]
                cell_xy = cell_xy[keep_c]
                cell_parent = new_parent[keep_c]
                coarse_grid = coarse_grid[in_bounds]
                coarse_xy = coarse_xy[in_bounds]
                coarse_xy_px = coarse_xy_px[in_bounds]
                patch_to_he = patch_to_he[in_bounds]

    # Group polygon vertices per kept cell.
    bnd_df["cell_id"] = bnd_df["cell_id"].astype(str)
    bnd_df = bnd_df[bnd_df["cell_id"].isin(set(kept_cell_ids))]
    poly_map = {
        cid: grp[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64)
        for cid, grp in bnd_df.groupby("cell_id", sort=False)
    }
    areas, exclusions = _cell_token_areas(
        [poly_map.get(cid) for cid in kept_cell_ids], coarse_xy, cell_parent,
        virtual_spot_um, grid_size, exclude_invalid=True,
    )
    valid_cells = areas.sum(1) > 0
    parents = np.bincount(cell_parent[valid_cells], minlength=len(coarse_grid)) >= min_cells_per_spot
    keep = valid_cells & parents[cell_parent]
    if not parents.any():
        raise ValueError(f"{slide_id or root.name}: no Xenium parent has enough registered cell polygons")
    exclusions["below_parent_cell_threshold"] = int(valid_cells.sum() - keep.sum())
    cell_parent = (np.cumsum(parents) - 1)[cell_parent[keep]]
    cell_counts, cell_xy = cell_counts[keep], cell_xy[keep]
    coarse_xy, coarse_grid = coarse_xy[parents], coarse_grid[parents]
    if patch_to_he is not None:
        patch_to_he, coarse_xy_px = patch_to_he[parents], coarse_xy_px[parents]
    coarse_counts = np.zeros((len(coarse_grid), len(selected_genes)), dtype=np.int64)
    np.add.at(coarse_counts, cell_parent, cell_counts)
    fine_w, coarse_quad = _normalize_cell_areas(areas[keep], cell_parent, len(coarse_grid))
    super_groups = fixed_groups(coarse_grid, hexagonal=False)
    slide = SuperResSlide(
        slide_id=slide_id or root.name,
        modality="xenium_paired",
        genes=selected_genes,
        coarse_counts=coarse_counts,
        coarse_xy=coarse_xy,
        coarse_grid=coarse_grid,
        super_groups=super_groups,
        coarse_quadrature=coarse_quad,
        fine_counts=cell_counts,
        fine_xy=cell_xy,
        fine_parent=cell_parent,
        fine_capture_w=fine_w,
        fine_area=fine_w.sum(axis=1),
        coarse_xy_px=coarse_xy_px,
        wsi_path=str(wsi_path) if wsi_path else None,
        crop_px=crop_px,
        donor_id=donor_id,
        patch_to_he=patch_to_he,
        footprint_um=virtual_spot_um,
        polygon_exclusions=exclusions,
    )
    slide.validate_capture_nesting()
    return slide


def load_hest1k_cohort(
    hest_dir: str | Path,
    *,
    organ: str,
    max_patients: int = 40,
    n_folds: int = 5,
    seed: int = 42,
    st_tech: str | None = None,
) -> tuple[list[HestSlide], list[CohortSplit]]:
    """Load HEST-1k or standardized ST cohort slides with strict (study_id, patient_id) deduplication."""
    import pandas as pd

    root = Path(hest_dir)
    meta_candidates = sorted(root.glob("HEST_v*.csv")) + [root / "meta.csv"]
    meta_path = next((p for p in meta_candidates if p.exists()), None)
    if meta_path is None:
        raise FileNotFoundError(f"No HEST metadata CSV found in {root}")

    df = pd.read_csv(meta_path)
    organ_col = next((c for c in ("organ", "oncotree_code", "tissue") if c in df.columns), None)
    if organ_col is None:
        raise ValueError(f"{meta_path}: missing organ column")
    sub = df[df[organ_col].astype(str).str.lower().str.contains(organ.lower(), na=False)].copy()
    if "st_technology" in sub.columns and st_tech:
        sub = sub[sub["st_technology"].astype(str).str.lower() == st_tech.lower()]

    # Strictly deduplicate by (study_id, patient_id); avoid leading underscores (itertuples renames them!).
    study_col = next((c for c in ("study_id", "study", "source") if c in sub.columns), None)
    pat_col = next((c for c in ("patient", "patient_id", "donor_id") if c in sub.columns), None)
    id_col = next((c for c in ("id", "slide_id") if c in sub.columns), None)
    if id_col is None:
        raise ValueError(f"{meta_path}: missing slide id column")

    sub["study_key"] = sub[study_col].astype(str) if study_col else "hest"
    sub["patient_key"] = sub[pat_col].astype(str) if pat_col else sub[id_col].astype(str)
    sub["patient_uid"] = sub["study_key"] + "::" + sub["patient_key"]
    sub = sub.sort_values([id_col]).reset_index(drop=True)

    unique_pkeys = sorted(sub["patient_uid"].unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_pkeys)
    kept_pkeys = set(unique_pkeys[:max_patients])
    sub = sub[sub["patient_uid"].isin(kept_pkeys)].reset_index(drop=True)

    import anndata as ad

    slides: list[HestSlide] = []
    wsi_exts = (".tif", ".tiff", ".ome.tif", ".btf", ".svs", ".jpg", ".jpeg", ".png")
    for row in sub.itertuples(index=False):
        sid = str(getattr(row, id_col))
        st_path = root / "st" / f"{sid}.h5ad"
        if not st_path.exists():
            continue
        adata = ad.read_h5ad(st_path)
        x = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
        counts = np.rint(np.clip(x, 0, None)).astype(np.int64)
        xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
        wsi_candidates = [root / "wsis" / f"{sid}{ext}" for ext in wsi_exts]
        wsi = next((str(p) for p in wsi_candidates if p.exists()), None)
        slides.append(
            HestSlide(
                slide_id=sid,
                study_id=str(row.study_key),
                patient_id=str(row.patient_key),
                organ=organ,
                genes=tuple(str(g) for g in adata.var_names),
                counts=counts,
                xy=xy,
                wsi_path=wsi,
            )
        )

    splits = build_patient_disjoint_splits(slides, n_folds=n_folds, seed=seed)
    return slides, splits


def build_patient_disjoint_splits(
    slides: Sequence[HestSlide],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> list[CohortSplit]:
    """Build deterministic patient-disjoint K-fold CV splits."""
    patients = sorted({s.unique_patient_key for s in slides})
    if len(patients) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique patients, got {len(patients)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(patients)
    groups = np.array_split(perm, n_folds)
    splits: list[CohortSplit] = []
    for idx, held_pats in enumerate(groups, 1):
        held_set = set(held_pats.tolist())
        train = tuple(s for s in slides if s.unique_patient_key not in held_set)
        held = tuple(s for s in slides if s.unique_patient_key in held_set)
        splits.append(CohortSplit(f"Fold-{idx}", train, held))
    return splits


def build_tissue_matched_prior(
    gene_by_cell_or_h5ad: str | Path | tuple[Sequence[str], np.ndarray],
    target_genes: Sequence[str],
    *,
    n_components: int = 64,
    source_name: str = "tissue_matched_scrna",
) -> TissuePrior:
    """Compute tissue-matched gene co-expression prior embeddings [G, D] strictly from public scRNA."""
    if isinstance(gene_by_cell_or_h5ad, (str, Path)):
        import anndata as ad

        adata = ad.read_h5ad(Path(gene_by_cell_or_h5ad))
        ref_genes = [str(g) for g in adata.var_names]
        x = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    else:
        ref_genes, x = gene_by_cell_or_h5ad
        ref_genes = [str(g) for g in ref_genes]
        x = np.asarray(x, dtype=np.float32)

    ref_map = {g: i for i, g in enumerate(ref_genes)}
    target_tuple = tuple(str(g) for g in target_genes)
    present_idx = [ref_map[g] for g in target_tuple if g in ref_map]
    if len(present_idx) < 4:
        raise ValueError("Tissue-matched scRNA prior overlaps fewer than 4 target genes")

    # Log-normalize cells, then take compact SVD of gene profiles [G_present, N_cells].
    lib = np.maximum(x.sum(axis=1, keepdims=True), 1.0)
    log_expr = np.log1p(1e4 * (x[:, present_idx] / lib))
    centered = log_expr - log_expr.mean(axis=0, keepdims=True)
    # Gene matrix [G_present, N_cells]
    g_mat = centered.T
    u, s, _ = np.linalg.svd(g_mat, full_matrices=False)
    k = min(n_components, u.shape[1])
    emb_present = (u[:, :k] * np.sqrt(np.maximum(s[:k], 1e-12))[None, :]).astype(np.float32)

    full = np.zeros((len(target_tuple), n_components), dtype=np.float32)
    p_cursor = 0
    for i, g in enumerate(target_tuple):
        if g in ref_map:
            full[i, :k] = emb_present[p_cursor]
            p_cursor += 1
    norms = np.linalg.norm(full, axis=1, keepdims=True)
    full = np.divide(full, norms, out=np.zeros_like(full), where=norms > 1e-12)
    return TissuePrior(source=source_name, genes=target_tuple, embeddings=full)


def make_synthetic_s0_suite(
    *,
    seed: int = 42,
    grid_size: int = 16,
    cls_dim: int = 1536,
    sketch_width: int = 64,
    n_genes_sr: int = 24,
    n_patients_hest: int = 10,
    n_seen_hest: int = 32,
    n_unseen_hest: int = 12,
) -> dict[str, object]:
    """Generate a physically exact UNI2-h-shaped synthetic S0 test suite for local verification."""
    rng = np.random.default_rng(seed)
    t_count = grid_size * grid_size
    n_factors = 4

    # Shared biological gene programs across morphology & tissue-matched scRNA prior.
    gene_loadings_sr = np.exp(rng.normal(0.0, 0.7, size=(n_factors, n_genes_sr)))
    gene_loadings_sr /= gene_loadings_sr.sum(axis=1, keepdims=True)
    tok_basis = rng.standard_normal((n_factors, sketch_width)).astype(np.float32)
    cls_basis = rng.standard_normal((n_factors, cls_dim)).astype(np.float32)

    def _make_visium_hd(slide_id: str, side: int = 8) -> SuperResSlide:
        # side x side 64 um coarse bins -> (4*side) x (4*side) 16 um fine bins.
        rc = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2)
        n_c = len(rc)
        coarse_xy = rc[:, ::-1].astype(np.float64) * 64.0 + 32.0
        # Two sharp tissue compartments separated by a curved boundary + sub-spot gradient!
        tok_r = np.linspace(0.0, 1.0, grid_size)
        tok_c = np.linspace(0.0, 1.0, grid_size)
        tr, tc = np.meshgrid(tok_r, tok_c, indexing="ij")
        tr_flat, tc_flat = tr.reshape(-1), tc.reshape(-1)

        tokens = np.zeros((n_c, t_count, sketch_width), dtype=np.float32)
        cls_arr = np.zeros((n_c, cls_dim), dtype=np.float32)
        token_rates = np.zeros((n_c, t_count, n_genes_sr), dtype=np.float64)

        for idx, (r, c) in enumerate(rc):
            # True physical coordinates of each token inside the coarse bin.
            yr = r + tr_flat
            xc = c + tc_flat
            # Sharp tumor-stroma boundary at x = side/2 + 0.35*sin(y)
            boundary = side / 2.0 + 0.35 * np.sin(yr)
            tumor_prob = 1.0 / (1.0 + np.exp(-6.0 * (xc - boundary)))
            # Sub-spot spatially varying biological program weights [T, n_factors]
            w = np.stack(
                [
                    tumor_prob,
                    1.0 - tumor_prob,
                    0.5 + 0.4 * np.sin(0.9 * yr + 0.5 * xc),
                    0.5 + 0.4 * np.cos(0.7 * xc - 0.6 * yr),
                ],
                axis=-1,
            )
            w = np.clip(w, 0.05, None)
            w /= w.sum(axis=-1, keepdims=True)
            t_feat = w @ tok_basis + 0.15 * rng.standard_normal((t_count, sketch_width)).astype(np.float32)
            rms = np.sqrt(np.mean(t_feat ** 2, axis=-1, keepdims=True))
            tokens[idx] = t_feat / np.maximum(rms, 1e-6)
            cls_arr[idx] = w.mean(axis=0) @ cls_basis + 0.08 * rng.standard_normal(cls_dim).astype(np.float32)
            token_rates[idx] = 180.0 * (w @ gene_loadings_sr)

        # Build exact 4x4 fine children per coarse bin.
        fine_parent = np.repeat(np.arange(n_c, dtype=np.int64), 16)
        offsets = np.tile(np.indices((4, 4)).reshape(2, -1).T, (n_c, 1))
        fine_w = _square_subbin_capture_weights(offsets, ratio=4, grid_size=grid_size)
        coarse_quad = np.full((n_c, t_count), 1.0 / t_count, dtype=np.float64)
        fine_xy = coarse_xy[fine_parent] + (offsets[:, ::-1] - 1.5) * 16.0

        # Sample true fine integer UMI counts, then sum strictly to coarse counts!
        fine_means = np.einsum("ft,ftg->fg", fine_w, token_rates[fine_parent])
        fine_counts = rng.poisson(np.clip(fine_means, 1e-6, None)).astype(np.int64)
        coarse_counts = np.zeros((n_c, n_genes_sr), dtype=np.int64)
        np.add.at(coarse_counts, fine_parent, fine_counts)

        slide = SuperResSlide(
            slide_id=slide_id,
            modality="visium_hd",
            genes=tuple(f"SR_G{i:03d}" for i in range(n_genes_sr)),
            coarse_counts=coarse_counts,
            coarse_xy=coarse_xy,
            coarse_grid=rc.astype(np.int64),
            super_groups=fixed_groups(rc.astype(np.int64), hexagonal=False),
            coarse_quadrature=coarse_quad,
            fine_counts=fine_counts,
            fine_xy=fine_xy,
            fine_parent=fine_parent,
            fine_capture_w=fine_w,
            fine_area=fine_w.sum(axis=1),
            coarse_tokens=tokens.astype(np.float16),
            coarse_cls=cls_arr,
        )
        slide.validate_capture_nesting()
        return slide

    def _make_xenium(slide_id: str, side: int = 6) -> SuperResSlide:
        rc = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2)
        n_c = len(rc)
        spot_um = 55.0
        coarse_xy = rc[:, ::-1].astype(np.float64) * spot_um + spot_um / 2.0

        tok_u = (np.arange(grid_size) + 0.5) / grid_size - 0.5
        ty, tx = np.meshgrid(tok_u, tok_u, indexing="ij")
        tx_flat, ty_flat = tx.reshape(-1) * spot_um, ty.reshape(-1) * spot_um

        tokens = np.zeros((n_c, t_count, sketch_width), dtype=np.float32)
        cls_arr = np.zeros((n_c, cls_dim), dtype=np.float32)
        token_rates = np.zeros((n_c, t_count, n_genes_sr), dtype=np.float64)
        polygons: list[np.ndarray] = []
        cell_parents: list[int] = []
        cell_xy_list: list[np.ndarray] = []
        cell_domains: list[int] = []

        for p_idx, (cx, cy) in enumerate(coarse_xy):
            gx_abs = cx + tx_flat
            gy_abs = cy + ty_flat
            boundary_x = (side * spot_um) / 2.0
            tumor = 1.0 / (1.0 + np.exp(-0.18 * (gx_abs - boundary_x)))
            w = np.stack([tumor, 1.0 - tumor, 0.4 + 0.3 * np.sin(gy_abs / 40.0), 0.4 + 0.3 * np.cos(gx_abs / 40.0)], -1)
            w = np.clip(w, 0.05, None)
            w /= w.sum(axis=-1, keepdims=True)
            t_feat = w @ tok_basis + 0.15 * rng.standard_normal((t_count, sketch_width)).astype(np.float32)
            tokens[p_idx] = t_feat / np.maximum(np.sqrt(np.mean(t_feat ** 2, axis=-1, keepdims=True)), 1e-6)
            cls_arr[p_idx] = w.mean(axis=0) @ cls_basis + 0.08 * rng.standard_normal(cls_dim).astype(np.float32)
            token_rates[p_idx] = 220.0 * (w @ gene_loadings_sr)

            # Variable number of cells per 55 um spot (3 to 6 cells) with polygonal boundaries!
            n_cells_spot = int(rng.integers(3, 7))
            for _ in range(n_cells_spot):
                ox, oy = rng.uniform(-18.0, 18.0, size=2)
                rad = float(rng.uniform(7.0, 12.0))
                ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
                poly = np.column_stack((cx + ox + rad * np.cos(ang), cy + oy + rad * np.sin(ang)))
                polygons.append(poly)
                cell_parents.append(p_idx)
                cell_xy_list.append(np.array([cx + ox, cy + oy], dtype=np.float64))
                cell_domains.append(int((cx + ox) >= boundary_x))

        fine_parent = np.asarray(cell_parents, dtype=np.int64)
        fine_xy = np.stack(cell_xy_list, axis=0)
        fine_w, coarse_quad = build_cell_polygon_capture(
            polygons, coarse_xy, fine_parent, spot_width_um=spot_um, grid_size=grid_size
        )
        fine_means = np.einsum("ft,ftg->fg", fine_w, token_rates[fine_parent])
        fine_counts = rng.poisson(np.clip(fine_means, 1e-6, None)).astype(np.int64)
        coarse_counts = np.zeros((n_c, n_genes_sr), dtype=np.int64)
        np.add.at(coarse_counts, fine_parent, fine_counts)

        slide = SuperResSlide(
            slide_id=slide_id,
            modality="xenium_paired",
            genes=tuple(f"SR_G{i:03d}" for i in range(n_genes_sr)),
            coarse_counts=coarse_counts,
            coarse_xy=coarse_xy,
            coarse_grid=rc.astype(np.int64),
            super_groups=fixed_groups(rc.astype(np.int64), hexagonal=False),
            coarse_quadrature=coarse_quad,
            fine_counts=fine_counts,
            fine_xy=fine_xy,
            fine_parent=fine_parent,
            fine_capture_w=fine_w,
            fine_area=fine_w.sum(axis=1),
            coarse_tokens=tokens.astype(np.float16),
            coarse_cls=cls_arr,
            fine_domain_labels=np.asarray(cell_domains, dtype=np.int64),
        )
        slide.validate_capture_nesting()
        return slide

    # Synthetic HEST-1k multi-patient cohort + tissue-matched scRNA prior.
    n_total_hest = n_seen_hest + n_unseen_hest
    hest_genes = tuple(f"HEST_G{i:03d}" for i in range(n_total_hest))
    k_prog = 6
    gene_prog = rng.normal(0.0, 1.0, size=(k_prog, n_total_hest)).astype(np.float32)
    tok_prog = rng.standard_normal((k_prog, sketch_width)).astype(np.float32)
    cls_prog = rng.standard_normal((k_prog, cls_dim)).astype(np.float32)

    hest_slides: list[HestSlide] = []
    for p_i in range(n_patients_hest):
        side = 6
        rc = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2)
        n_s = len(rc)
        xy = rc[:, ::-1].astype(np.float64) * 100.0
        # Patient-specific sharp boundary orientation so SO(8) directional transport matters!
        angle = (p_i / max(1, n_patients_hest)) * np.pi
        proj = (rc[:, 1] - side / 2.0) * np.cos(angle) + (rc[:, 0] - side / 2.0) * np.sin(angle)
        comp = (proj >= 0.0).astype(np.float32)
        z_spot = np.zeros((n_s, k_prog), dtype=np.float32)
        z_spot[:, 0] = 2.0 * comp - 1.0
        z_spot[:, 1] = np.sin(rc[:, 0] * 0.7 + p_i)
        z_spot[:, 2] = np.cos(rc[:, 1] * 0.7 - p_i)
        z_spot[:, 3:] = 0.5 * rng.standard_normal((n_s, k_prog - 3)).astype(np.float32)

        # Directional tokens reflecting boundary face.
        tokens = (z_spot[:, None, :] @ tok_prog[None, :, :]).repeat(t_count, axis=1)
        tokens += 0.25 * rng.standard_normal(tokens.shape).astype(np.float32)
        tokens /= np.maximum(np.sqrt(np.mean(tokens ** 2, axis=-1, keepdims=True)), 1e-6)
        cls_arr = z_spot @ cls_prog + 0.15 * rng.standard_normal((n_s, cls_dim)).astype(np.float32)

        # Patient baseline shift + sharp compartment jump.
        log_rate = 1.6 + 0.7 * (z_spot @ gene_prog) + 0.25 * rng.standard_normal((1, n_total_hest))
        counts = rng.poisson(np.exp(np.clip(log_rate, -2.0, 5.0))).astype(np.int64)
        hest_slides.append(
            HestSlide(
                slide_id=f"HEST_S{p_i:02d}",
                study_id=f"STUDY_{p_i % 3}",
                patient_id=f"PAT_{p_i:02d}",
                organ="breast_synthetic",
                genes=hest_genes,
                counts=counts,
                xy=xy,
                tokens=tokens.astype(np.float16),
                cls=cls_arr,
            )
        )

    # Tissue-matched scRNA reference generated from the SAME underlying gene programs (zero ST leakage!).
    n_cells_ref = 300
    cell_states = rng.standard_normal((n_cells_ref, k_prog)).astype(np.float32)
    sc_rates = np.exp(np.clip(1.2 + 0.9 * (cell_states @ gene_prog), -3.0, 5.0))
    sc_counts = rng.poisson(sc_rates).astype(np.float32)
    prior = build_tissue_matched_prior((hest_genes, sc_counts), hest_genes, n_components=32, source_name="synthetic_tissue_scrna")

    return {
        "visium_hd": [_make_visium_hd("VHD_SYN_01", side=8), _make_visium_hd("VHD_SYN_02", side=8)],
        "xenium": [_make_xenium("XEN_SYN_01", side=6), _make_xenium("XEN_SYN_02", side=6)],
        "hest_slides": hest_slides,
        "hest_splits": build_patient_disjoint_splits(hest_slides, n_folds=5, seed=seed),
        "hest_seen_count": n_seen_hest,
        "tissue_prior": prior,
    }
