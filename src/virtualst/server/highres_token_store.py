"""Windowed dual-FM optics in the cache's assay-aligned coordinate frame."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .geometry_warp import GEOMETRY_VERSION, as_affine, patch_transforms, transform_points


_CACHE_FEATURES = {
    "midnight_tokens": (16, 16, 64), "phikon_tokens": (14, 14, 64),
    "midnight_cls": (1536,), "phikon_cls": (1024,),
}


@dataclass(frozen=True)
class OpticalTokenBatch:
    """Packed optical tiles in row-major tissue order, with dense window masks.

    Rows in all packed arrays correspond to ``parent_index_grid[tissue_mask]``.
    The grid holds global (row, col) indices. Coordinates are physical (x, y)
    in µm. Each affine takes (column, row) in the native unit square to µm.
    """

    midnight_spatial: np.ndarray
    phikon_spatial: np.ndarray
    midnight_cls: np.ndarray
    phikon_cls: np.ndarray
    grid_rc: np.ndarray
    parent_index_grid: np.ndarray
    tissue_mask: np.ndarray
    core_mask: np.ndarray
    xy_um: np.ndarray
    unit_to_um: np.ndarray
    provenance: dict


@dataclass(frozen=True)
class HighResTokenStore:
    """One slide's optical cache. Feature pages are read only for selected windows."""

    midnight_spatial: np.ndarray
    phikon_spatial: np.ndarray
    midnight_cls: np.ndarray
    phikon_cls: np.ndarray
    grid: np.ndarray
    unit_to_um: np.ndarray
    tissue_mask: np.ndarray
    provenance: dict
    _order: np.ndarray
    _row_ptr: np.ndarray
    _row_values: np.ndarray

    @classmethod
    def from_manifest(cls, manifest, slide_id, *, cache_root=None):
        """Open the producer's allowlisted NPYs with read-only mmap.

        Legacy cache occupancy was selected using assay metadata. It remains
        explicitly marked as such even though this reader opens only optics.
        Supply independently defined optical support through `from_arrays`.
        """
        manifest = Path(manifest)
        if manifest.suffix.lower() != ".json":
            raise ValueError("Expected a JSON optical cache manifest")
        info = json.loads(manifest.read_text(encoding="utf-8"))
        slide = info["slides"][slide_id]
        if (Path(slide_id).name != slide_id or slide.get("name") != slide_id
                or slide["geometry"] != GEOMETRY_VERSION or slide["feature_dtype"] != "float16"):
            raise ValueError("Expected an assay_frame_v1 FP16 cache for the requested slide")
        path = Path(info["server_feature_root"] if cache_root is None else cache_root) / slide_id

        def read(name):
            return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)

        features = {key: read(key) for key in _CACHE_FEATURES}
        for key, tail in _CACHE_FEATURES.items():
            expected = (slide["spots"], *tail)
            if features[key].shape != expected or tuple(slide["shapes"][key]) != expected:
                raise ValueError(f"{slide_id}: invalid {key} shape")
        grid, xy_he, to_he = (read(key) for key in ("grid", "xy", "patch_to_he"))
        if (grid.shape != xy_he.shape or xy_he.shape != (slide["spots"], 2)
                or to_he.shape != (slide["spots"], 3, 3)
                or not np.allclose(transform_points(to_he, [[.5, .5]])[:, 0], xy_he,
                                   atol=.01, rtol=0)):
            raise ValueError(f"{slide_id}: cache coordinates and sampling affine disagree")
        width = float(slide["footprint_um"])
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f"{slide_id}: expected a positive physical footprint width")
        if "he_to_xenium_px" in slide:
            he_to_um = np.diag([slide["xenium_pixel_um"]] * 2 + [1.]) @ as_affine(slide["he_to_xenium_px"])
            origin = np.asarray(slide["origin_xy_um"], dtype=np.float64)
        else:
            colrow_to_he = as_affine(slide["parent_colrow_to_he"])
            he_to_um = np.diag([width, width, 1.]) @ np.linalg.inv(colrow_to_he)
            origin = np.full(2, -width / 2)
        unit_to_um = patch_transforms(origin + (grid[:, ::-1] + .5) * width, np.eye(2) * width)
        if not np.allclose(he_to_um @ to_he, unit_to_um, rtol=0, atol=1e-7):
            raise ValueError(f"{slide_id}: native token axes are inconsistent with the manifest lattice")
        return cls.from_arrays(
            features["midnight_tokens"], features["phikon_tokens"],
            features["midnight_cls"], features["phikon_cls"], grid, unit_to_um=unit_to_um,
            provenance={"slide_id": slide_id, "geometry": GEOMETRY_VERSION, "mmap": True,
                        "support_source": "legacy_assay_selected_cache",
                        "revisions": dict(slide["revisions"]),
                        "token_sketch_seed": slide["token_sketch_seed"]},
        )

    @classmethod
    def from_arrays(cls, midnight_spatial, phikon_spatial, midnight_cls, phikon_cls,
                    grid, *, unit_to_um=None, footprint_um=None, origin_xy_um=(0., 0.),
                    tissue_mask=None, provenance=None):
        """Use the same packed window interface for in-memory or optical-only support.

        A caller-supplied affine permits rotated/reflected sampling. Otherwise
        `origin_xy_um` locates the upper-left corner of lattice cell (0, 0).
        Test fixtures may use smaller CLS vectors with a matching backbone.
        """
        grid = np.asarray(grid)
        if grid.ndim != 2 or grid.shape[1] != 2 or not len(grid) or grid.dtype.kind not in "iu":
            raise ValueError("Expected nonempty integer (row, col) parent grid")
        grid = grid.astype(np.int64, copy=False)
        n = len(grid)
        arrays = tuple(np.asanyarray(a) for a in (midnight_spatial, phikon_spatial, midnight_cls, phikon_cls))
        if (arrays[0].shape != (n, 16, 16, 64) or arrays[1].shape != (n, 14, 14, 64)
                or any(a.ndim != 2 or a.shape[0] != n or not a.shape[1] for a in arrays[2:])
                or any(a.dtype != np.float16 or not a.flags.c_contiguous for a in arrays)):
            raise ValueError("Expected row-major FP16 native token maps and CLS vectors")
        if unit_to_um is None:
            if footprint_um is None or not np.isfinite(footprint_um) or footprint_um <= 0:
                raise ValueError("Supply a physical affine or positive footprint_um")
            centers = np.asarray(origin_xy_um) + (grid[:, ::-1] + .5) * footprint_um
            unit_to_um = patch_transforms(centers, np.eye(2) * footprint_um)
        unit_to_um = as_affine(unit_to_um)
        if unit_to_um.shape != (n, 3, 3):
            raise ValueError("Expected one physical affine per parent")
        tissue = np.ones(n, dtype=bool) if tissue_mask is None else np.asarray(tissue_mask, dtype=bool)
        if tissue.shape != (n,):
            raise ValueError("Expected one tissue flag per parent")
        order = np.lexsort((grid[:, 1], grid[:, 0]))
        ordered = grid[order]
        if (ordered[1:] == ordered[:-1]).all(axis=1).any():
            raise ValueError("Duplicate coordinates in the parent grid")
        rows, starts = np.unique(ordered[:, 0], return_index=True)
        audit = {"support_source": "caller_supplied", "mmap": False, **(provenance or {}), "rna_opened": False}
        return cls(*arrays, grid, unit_to_um, tissue, audit, order, np.r_[starts, n], rows)

    def read_window(self, parent_indices, halo_parents=1) -> OpticalTokenBatch:
        """Read a rectangular core bounding box with full padding and an exterior halo.

        `core_mask` marks the requested rows only. Unrequested holes in the core
        rectangle may provide context. Missing or masked parents have index -1.
        Use one spatially local set of parent IDs per window.
        """
        ids = np.asarray(parent_indices)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
                or (ids < 0).any() or (ids >= len(self.grid)).any() or not self.tissue_mask[ids].all()):
            raise ValueError("Core IDs must refer to available tissue parents")
        if not isinstance(halo_parents, (int, np.integer)) or halo_parents < 0:
            raise ValueError("Expected a nonnegative integer halo")
        core = self.grid[ids]
        lo, hi = core.min(0) - halo_parents, core.max(0) + halo_parents + 1
        index = np.full(tuple(hi - lo), -1, dtype=np.int64)
        start, stop = np.searchsorted(self._row_values, [lo[0], hi[0]])
        for row in range(start, stop):
            candidates = self._order[self._row_ptr[row]:self._row_ptr[row + 1]]
            cols = self.grid[candidates, 1]
            left, right = np.searchsorted(cols, [lo[1], hi[1]])
            take = candidates[left:right]
            take = take[self.tissue_mask[take]]
            index[self._row_values[row] - lo[0], self.grid[take, 1] - lo[1]] = take
        tissue = index >= 0
        packed = index[tissue]
        core_mask = np.zeros_like(tissue)
        core_mask[tuple((core - lo).T)] = True
        grid_rc = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1)
        affine = self.unit_to_um[packed]
        order = np.argsort(packed)

        def gather(array):
            # Sorted disk addresses exploit producer locality. In-place scatter
            # writes one contiguous output without retaining a second window.
            out = np.empty((len(packed), *array.shape[1:]), dtype=array.dtype)
            for start in range(0, len(packed), 64):
                rows = order[start:start + 64]
                out[rows] = array[packed[rows]]
            return out

        tokens = tuple(gather(array) for array in
                       (self.midnight_spatial, self.phikon_spatial, self.midnight_cls, self.phikon_cls))
        return OpticalTokenBatch(*tokens, grid_rc, index, tissue, core_mask,
                                 transform_points(affine, [[.5, .5]])[:, 0], affine, dict(self.provenance))

    read = read_window
