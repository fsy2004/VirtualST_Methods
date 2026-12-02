"""Geometry-only assay support for aligned Xenium and Visium HD features."""
from dataclasses import dataclass
from functools import lru_cache
import gzip

import h5py
import numpy as np
import pandas as pd
import tifffile

from virtualst.server.encoders import WSIPatchDataset
from virtualst.server.geometry_warp import (
    aligned_in_bounds, as_affine, patch_transforms, transform_points, verify_hd_lattice_orientation,
)


@dataclass
class Footprints:
    name: str
    image: object
    grid: np.ndarray
    xy: np.ndarray
    to_he: np.ndarray
    measure_um: float
    source: dict


class AlignedTileDataset(WSIPatchDataset):
    """Retain nearby decompressed TIFF blocks within each extraction worker."""
    block_size = 512

    @lru_cache(maxsize=24)
    def _rgb_block(self, x, y):
        return super()._read_zarr_rgb_window(x, y, self.block_size, self.block_size)

    def _read_zarr_rgb_window(self, x, y, width, height):
        size = self.block_size
        output = np.empty((height, width, 3), dtype=np.uint8)
        for top in range(y // size * size, y + height, size):
            y0, y1 = max(y, top), min(y + height, top + size)
            for left in range(x // size * size, x + width, size):
                x0, x1 = max(x, left), min(x + width, left + size)
                block = self._rgb_block(left, top)
                output[y0-y:y1-y, x0-x:x1-x] = block[y0-top:y1-top, x0-left:x1-left]
        return output


def tif_size(path):
    with tifffile.TiffFile(path) as f:
        s = f.series[0]
        return tuple(s.shape[s.axes.index(a)] for a in "XY")


def bounded(name, image, grid, coords, transforms, um, meta):
    wh = tif_size(image)
    keep = aligned_in_bounds(transforms, wh)
    order = np.flatnonzero(keep)
    blocks = coords[order] // 512
    order = order[np.lexsort((coords[order, 0], coords[order, 1], blocks[:, 0], blocks[:, 1]))]
    if not len(order):
        raise ValueError(f"{name}: no full image support")
    return Footprints(name, image, grid[order], coords[order], transforms[order], um,
                      {**meta, "width_height_px": wh, "excluded_outside_image": int((~keep).sum())})


def xenium(path, width=55., minimum_cells=2, pixel_um=.2125):
    image, = path.glob("*he_image.ome.tif")
    affine, = path.glob("*he_imagealignment.csv")
    matrix = as_affine(np.loadtxt(affine, delimiter=","))
    um_to_he = np.linalg.solve(matrix, np.diag([1 / pixel_um, 1 / pixel_um, 1.]))
    cells = pd.read_parquet(path / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    with h5py.File(path / "cell_feature_matrix.h5") as f:
        barcode = [b.decode() for b in f["matrix/barcodes"][:]]
    sel = cells.cell_id.astype(str).isin(barcode)
    if int(sel.sum()) != len(barcode) or not cells.cell_id.is_unique:
        raise ValueError(f"{path}: Xenium cell coordinate identity mismatch")
    xy = cells.loc[sel, ["x_centroid", "y_centroid"]].to_numpy()
    origin = xy.min(0)
    rc = np.floor((xy - origin) / width).astype(np.int64)[:, ::-1]
    grid, counts = np.unique(rc, axis=0, return_counts=True)
    grid = grid[counts >= minimum_cells]
    centers = origin + (grid[:, ::-1] + .5) * width
    patches = um_to_he @ patch_transforms(centers, np.eye(2) * width)
    he = transform_points(um_to_he, centers)
    witness = np.array([[.25, .25], [.75, .25], [.25, .75], [.75, .75]])
    projected = transform_points(patches, witness)
    reprojection = transform_points(np.linalg.inv(um_to_he), projected)
    expected = centers[:, None] + (witness - .5) * width
    error = float(np.abs(reprojection - expected).max())
    if error > 1e-8:
        raise ValueError(f"{path}: inverse-affine witness error {error}")
    return bounded(path.name, image, grid, he, patches, width,
                   {"cell_count": len(xy), "minimum_cells": minimum_cells, "origin_xy_um": origin.tolist(),
                    "xenium_pixel_um": pixel_um, "he_to_xenium_px": matrix.tolist(),
                    "child_quadrant_roundtrip_max_um": error, "H&E": str(image), "alignment": str(affine)})


def read_hd(matrix_path, positions_path, pitch):
    with h5py.File(matrix_path) as f:
        barcode = pd.Index(f["matrix/barcodes"][:].astype(str))
    columns = ["barcode", "array_row", "array_col", "pxl_col_in_fullres", "pxl_row_in_fullres",
               "in_tissue"]
    if positions_path.suffix == ".gz":
        with gzip.open(positions_path, "rb") as f:
            positions = pd.read_parquet(f, columns=columns)
    else:
        positions = pd.read_parquet(positions_path, columns=columns)
    positions = positions.set_index("barcode").loc[barcode]
    if not barcode.is_unique or not positions.index.is_unique or not positions.in_tissue.eq(1).all():
        raise ValueError(f"{positions_path}: unexpected filtered barcode/in-tissue join")
    if not barcode.str.startswith(f"s_{pitch:03d}um_").all():
        raise ValueError(f"{positions_path}: requested {pitch} µm lattice differs from barcode labels")
    return positions[columns[1:3]].to_numpy(), positions[columns[3:5]].to_numpy()


def hd(name, image, matrix_path, positions_path, pitch):
    rc, observed = read_hd(matrix_path, positions_path, pitch)
    orient = verify_hd_lattice_orientation(rc, observed)
    transform = orient.colrow_to_he.copy()
    if pitch == 8:
        # Complete 2×2 observed native bins determine an 16 µm parent.
        rc, n = np.unique(rc // 2, axis=0, return_counts=True)
        rc = rc[n == 4]
        transform[:2, 2] += transform[:2, :2] @ np.array([.5, .5])
        transform[:2, :2] *= 2
    centers = transform_points(transform, rc[:, ::-1])
    matrices = patch_transforms(centers, transform[:2, :2])
    return bounded(name, image, rc, centers, matrices, 16.,
                   {"native_input_bin_um": pitch, "H&E": str(image), "matrix": str(matrix_path),
                    "positions": str(positions_path), "orientation": orient.method,
                    "p95_orientation_error_px": orient.p95_error_px,
                    "max_orientation_error_px": orient.max_error_px,
                    "parent_colrow_to_he": transform.tolist()})
