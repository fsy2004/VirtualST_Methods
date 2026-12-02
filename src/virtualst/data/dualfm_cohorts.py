"""Physical slide geometry for the AutoDL dual-foundation-model study."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HistologySlide:
    cohort: str
    name: str
    patient: str
    image: Path
    assay: Path
    ids: np.ndarray
    xy: np.ndarray
    mpp: float
    calibration: dict


def lattice_calibration(grid, xy, pitch_um, hexagonal=False):
    grid = np.asarray(grid, dtype=np.float64)
    if hexagonal:
        # Visium's array columns count half-steps; array rows are staggered.
        grid = grid[:, ::-1] * (.5, np.sqrt(3) / 2)
    design = np.column_stack((grid, np.ones(len(grid))))
    affine = np.linalg.lstsq(design, xy, rcond=None)[0]
    scale = np.linalg.svd(affine[:2], compute_uv=False)
    residual = np.linalg.norm(design @ affine - xy, axis=1)
    if scale.min() <= 0 or not np.isfinite(scale).all():
        raise ValueError("Degenerate slide registration")
    return {
        "pitch_um": pitch_um,
        "lattice_mpp": float(pitch_um / np.sqrt(np.prod(scale))),
        "anisotropy": float(scale.max() / scale.min()),
        "registration_residual_p95_px": float(np.quantile(residual, .95)),
    }


def legacy_slide(cohort, geometry, root):
    with np.load(geometry, allow_pickle=False) as g:
        ids, xy, grid = g["ids"], g["xy"], g["grid"]
        patient = str(g["patient"].item())
        image, assay = (root / str(g[k].item()) for k in ("image", "count"))
        if cohort == "STNet":
            coords = pd.read_csv(root / str(g["coords"].item()), index_col=0)
            if not np.allclose(coords.loc[ids, ["X", "Y"]], xy, rtol=0, atol=1e-6):
                raise ValueError(f"{geometry.stem}: source and stored coordinates disagree")
    if len(set(ids)) != len(ids) or not image.is_file() or not assay.is_file():
        raise ValueError(f"{geometry}: repeated spots or missing original input")
    cal = lattice_calibration(grid, xy, 200)
    cal["source"] = "200 um legacy ST lattice mapped into the supplied histology pixels"
    name = geometry.stem if cohort == "STNet" else geometry.parent.name
    return HistologySlide(cohort, name, patient, image, assay, ids, xy, cal["lattice_mpp"], cal)


def p08_slide(path):
    import h5py
    import tifffile

    assay, = path.glob("*filtered_feature_bc_matrix.h5")
    coordinates, = path.glob("*tissue_positions.csv.gz")
    image, = path.glob("*.ome.tif")
    with h5py.File(assay, "r") as file:
        ids = file["matrix/barcodes"][:].astype(str)
    pos = pd.read_csv(coordinates).set_index("barcode").loc[ids]
    if not np.all(pos.in_tissue.to_numpy() == 1) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: tissue/barcode mismatch")
    xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
    cal = lattice_calibration(pos[["array_row", "array_col"]], xy, 100, hexagonal=True)
    with tifffile.TiffFile(image) as file:
        mpp = [float(re.search(rf'PhysicalSize{axis}="([^"]+)"', file.ome_metadata)[1]) for axis in "XY"]
        if any(f'PhysicalSize{axis}Unit="µm"' not in file.ome_metadata for axis in "XY"):
            raise ValueError(f"{image}: unrecognized OME physical units")
    if not np.isclose(*mpp) or not np.isclose(mpp[0], cal["lattice_mpp"], rtol=.03):
        raise ValueError(f"{image}: OME calibration differs from the Visium lattice")
    cal["source"] = "OME physical size cross-checked with the 100 um Visium lattice"
    return HistologySlide("P08", path.name, path.name.split("_")[0], image, assay, ids, xy, mpp[0], cal)


def meylan_slide(path):
    import struct
    import anndata as ad
    import pyarrow.parquet as pq
    import zarr

    assay = path / "tables/table"
    table = zarr.open_group(str(assay), mode="r")
    obs = table["obs"]
    read = ad.io.read_elem
    ids = np.asarray(read(obs[obs.attrs["_index"]]), dtype=str)
    if len(set(ids)) != len(ids) or not np.array_equal(ids, read(obs["instance_id"])):
        raise ValueError(f"{path}: assay spot index or instance ID mismatch")
    xy = np.asarray(read(table["obsm/spatial"]))
    shapes, = (path / "shapes").rglob("*.parquet")
    shape = pq.read_table(shapes).to_pandas().loc[ids]
    shape_xy = np.array([struct.unpack("<BIdd", blob)[2:] for blob in shape.geometry])
    if not np.allclose(xy, shape_xy, rtol=0, atol=.005):
        raise ValueError(f"{path}: assay vs. H&E spatial geometry")
    grid = np.column_stack((read(obs["array_row"]), read(obs["array_col"])))
    cal = lattice_calibration(grid, xy, 100, hexagonal=True)
    image, = (path / "images").glob("*/s0")
    cal["source"] = "100 um Visium lattice mapped into level-zero H&E coordinates"
    cal["spot_diameter_px_metadata"] = float(2 * shape.radius.median())
    return HistologySlide("Meylan", path.stem, path.stem, image, assay, ids, xy, cal["lattice_mpp"], cal)


def load_histology_cohort(root, inputs, cohort):
    if cohort == "STNet":
        raw = root / "helix_s0/raw/stnet"
        slides = [legacy_slide(cohort, path, raw) for path in sorted((inputs / "alignment").glob("*.npz"))]
        if (len(slides), len({s.patient for s in slides}), sum(len(s.ids) for s in slides)) != (67, 23, 30187):
            raise ValueError("STNet inventory must be exactly 67 slides, 23 patients and 30,187 aligned spots")
    elif cohort == "HER2ST":
        slides = [legacy_slide(cohort, inputs / "her2st" / name / "geometry.npz", inputs / "her2st" / name)
                  for name in ("A1", "B1", "C1", "D1")]
    elif cohort == "P08":
        slides = [p08_slide(root / f"helix_s1/breast_visium_p08/P{p:02d}_Vis") for p in range(1, 9)]
    elif cohort == "Meylan":
        parent = root / "helix_s1/ccrcc_meylan"
        slides = [meylan_slide(parent / f"{name}.zarr") for name in ("INT1", "INT2", "INT3", "INT20")]
    else:
        raise ValueError(cohort)
    return slides
