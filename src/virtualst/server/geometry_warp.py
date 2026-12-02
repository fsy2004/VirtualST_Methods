"""Level-0 H&E inverse sampling in an assay-aligned, unit-square frame.

Coordinates are (x, y) at integer source pixel centers. Output tokens and
pixels are row-major samples of the same unit square.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


GEOMETRY_VERSION = "assay_frame_v1"
UNIT_CORNERS = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])


def as_affine(matrix):
    """Normalize a finite, invertible homogeneous affine matrix or batch."""
    a = np.asarray(matrix, dtype=np.float64)
    if (a.shape[-2:] != (3, 3) or not np.isfinite(a).all()
            or np.any(a[..., 2, :2] != 0) or np.any(a[..., 2, 2] == 0)):
        raise ValueError("Expected a finite affine matrix with last row proportional to (0, 0, 1)")
    a = a / a[..., 2:3, 2:3]
    if not np.isfinite(a).all() or np.any(np.linalg.slogdet(a[..., :2, :2])[0] == 0):
        raise ValueError("Singular or non-finite affine transform")
    return a


def transform_points(matrix, xy):
    """Apply an affine to point rows, broadcasting over leading matrix axes."""
    a = as_affine(matrix)
    return np.asarray(xy, dtype=np.float64) @ a[..., :2, :2].swapaxes(-1, -2) + a[..., None, :2, 2]


def patch_transforms(centers_xy, basis_xy):
    """Build output-unit-square to source transforms from centers and column/row steps."""
    centers = np.asarray(centers_xy, dtype=np.float64)
    basis = np.asarray(basis_xy, dtype=np.float64)
    a = np.broadcast_to(np.eye(3), (len(centers), 3, 3)).copy()
    a[:, :2, :2] = basis
    a[:, :2, 2] = centers - basis.sum(axis=1) / 2
    return as_affine(a)


def aligned_roi(matrix):
    """Return the integer level-0 rectangle (x, y, width, height) for bilinear sampling."""
    corners = transform_points(matrix, UNIT_CORNERS)
    lo = np.floor(corners.min(0)).astype(np.int64)
    hi = np.ceil(corners.max(0)).astype(np.int64) + 1
    return (*map(int, lo), *map(int, hi - lo))


def aligned_in_bounds(matrices, image_wh):
    corners = transform_points(matrices, UNIT_CORNERS)
    return ((corners >= 0) & (corners <= np.asarray(image_wh) - 1)).all(axis=(-2, -1))


def warp_aligned_patch(image, unit_to_he, out_size=224, *, origin_xy=(0, 0),
                       image_wh=None, return_valid=False):
    """Bilinearly sample a level-0 image/ROI using the full output-to-H&E affine.

    `origin_xy` is the level-0 position of image[0, 0]. An integer input yields
    rounded integer output. The optional mask identifies full interpolation support.
    """
    pixels = np.asarray(image)
    if pixels.ndim not in (2, 3) or not pixels.size:
        raise ValueError("Expected a nonempty HW or HWC image")
    height, width = (out_size, out_size) if np.isscalar(out_size) else out_size
    if min(height, width) < 1:
        raise ValueError("Output dimensions must be positive")
    xx, yy = np.meshgrid((np.arange(width) + .5) / width, (np.arange(height) + .5) / height)
    xy = transform_points(unit_to_he, np.column_stack((xx.ravel(), yy.ravel())))
    local = xy - origin_xy
    yx = local[:, ::-1].T.reshape(2, height, width)
    fill = 255 if not np.issubdtype(pixels.dtype, np.integer) else np.iinfo(pixels.dtype).max
    channels = pixels[..., None] if pixels.ndim == 2 else pixels
    result = np.stack([
        map_coordinates(channel, yx, order=1, mode="grid-constant", cval=fill, prefilter=False)
        for channel in np.moveaxis(channels, -1, 0)
    ], axis=-1)
    if pixels.ndim == 2:
        result = result[..., 0]
    if return_valid:
        valid = ((local >= 0) & (local <= np.asarray(pixels.shape[:2][::-1]) - 1)).all(1)
        if image_wh is not None:
            valid &= ((xy >= 0) & (xy <= np.asarray(image_wh) - 1)).all(1)
        return result, valid.reshape(height, width)
    return result


@dataclass(frozen=True)
class HDLatticeOrientation:
    colrow_to_he: np.ndarray
    median_error_px: float
    p95_error_px: float
    max_error_px: float
    verified_centers: int
    method: str

    @property
    def basis_xy(self):
        """Columns are the measured positive column and row image steps."""
        return self.colrow_to_he[:2, :2]


def verify_hd_lattice_orientation(grid_rc, fullres_xy, colrow_to_he=None, *,
                                  p95_tolerance_bins=.25, max_tolerance_bins=.5):
    """Check the ordered (col, row) affine against measured full-res XY centers.

    With metadata, every measured center checks the declared transform. Otherwise,
    verify spatially held-out centers along both axes and fit the final basis to
    all centers only after verification passes. Reflection is preserved.
    """
    rc = np.asarray(grid_rc)
    xy = np.asarray(fullres_xy, dtype=np.float64)
    if (rc.ndim != 2 or rc.shape[1] != 2 or rc.shape != xy.shape
            or len(rc) < (3 if colrow_to_he is None else 1)
            or not np.isfinite(rc).all() or not np.isfinite(xy).all()
            or len(np.unique(rc, axis=0)) != len(rc)):
        raise ValueError("HD verification needs unique, finite (row, col) and XY pairs with sufficient support")
    cr = rc[:, ::-1].astype(np.float64)

    def fit(x, y):
        center = x.mean(0)
        basis, _, rank, _ = np.linalg.lstsq(x - center, y - y.mean(0), rcond=None)
        if rank != 2:
            raise ValueError("HD data do not identify both lattice directions")
        matrix = np.eye(3)
        matrix[:2, :2] = basis.T
        matrix[:2, 2] = y.mean(0) - center @ basis
        return as_affine(matrix)

    if colrow_to_he is not None:
        matrix = as_affine(colrow_to_he)
        errors = np.linalg.norm(transform_points(matrix, cr) - xy, axis=1)
        verified_centers = len(xy)
        method = "metadata"
    else:
        holdout_errors = np.full(len(cr), -np.inf)
        for axis in cr.T:
            # A coordinate cut prevents adjacent rows on both sides of a random split.
            lower = axis < np.median(axis)
            for holdout in (lower, ~lower):
                train = ~holdout
                if holdout.any() and train.sum() >= 3:
                    try:
                        partial = fit(cr[train], xy[train])
                    except ValueError:
                        continue
                    error = np.linalg.norm(transform_points(partial, cr[holdout]) - xy[holdout], axis=1)
                    holdout_errors[holdout] = np.maximum(holdout_errors[holdout], error)
        # Small fixtures may have only two lattice rows/columns. Test independent
        # centers by leave-one-out in that case.
        missing = np.flatnonzero(~np.isfinite(holdout_errors))
        for i in missing if len(cr) <= 64 else ():
            train = np.arange(len(cr)) != i
            if train.sum() >= 3:
                try:
                    partial = fit(cr[train], xy[train])
                except ValueError:
                    continue
                holdout_errors[i] = np.linalg.norm(transform_points(partial, cr[i:i+1])[0] - xy[i])
        if not np.isfinite(holdout_errors).all():
            raise ValueError("HD orientation needs metadata or independent spatial support for both axes")
        errors = holdout_errors
        verified_centers = len(xy)
        matrix = fit(cr, xy)
        method = "held_out_centers"
    pitch = np.linalg.svd(matrix[:2, :2], compute_uv=False)[-1]
    median, p95 = np.quantile(errors, [.5, .95])
    maximum = errors.max()
    if p95 > p95_tolerance_bins * pitch or maximum > max_tolerance_bins * pitch:
        raise ValueError(f"HD lattice center mismatch: p95={p95:.6g}px, max={maximum:.6g}px, pitch={pitch:.6g}px")
    return HDLatticeOrientation(matrix, float(median), float(p95), float(maximum), verified_centers, method)


def polygon_token_areas(polygon, unit_to_polygon, grid_size):
    """Exact intersections, in the polygon's squared units, with unit-square tokens.

    Arrays describe one exterior ring. Shapely Polygon/MultiPolygon inputs
    preserve holes and disconnected components.
    """
    from shapely import area, box, intersection
    from shapely.affinity import affine_transform
    from shapely.geometry import Polygon

    if grid_size < 1:
        raise ValueError("Token grid size must be positive")
    a = as_affine(unit_to_polygon)
    inv = np.linalg.inv(a)
    poly = polygon if hasattr(polygon, "geom_type") else Polygon(polygon)
    if poly.geom_type not in ("Polygon", "MultiPolygon") or not poly.is_valid or poly.is_empty:
        raise ValueError("Invalid cell polygon")
    local = affine_transform(poly, (*inv[:2, :2].ravel(), *inv[:2, 2]))
    bounds = np.asarray(local.bounds).reshape(2, 2)
    lo, hi = np.clip(bounds, 0, 1) * grid_size
    xs = np.arange(int(np.floor(lo[0])), int(np.ceil(hi[0])))
    ys = np.arange(int(np.floor(lo[1])), int(np.ceil(hi[1])))
    x, y = (axis.ravel() for axis in np.meshgrid(xs, ys))
    result = np.zeros(grid_size**2)
    result[y * grid_size + x] = area(intersection(
        local, box(x / grid_size, y / grid_size, (x + 1) / grid_size, (y + 1) / grid_size)
    )) * abs(np.linalg.det(a[:2, :2]))
    return result
