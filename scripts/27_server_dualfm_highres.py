"""Stream assay-aligned Xenium and Visium HD features on the cloud GPU."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.data.dualfm_features import DualEncoder, ENCODERS
from virtualst.data.dualfm_highres import AlignedTileDataset, hd, read_hd, xenium
from virtualst.server.encoders import OrthonormalSketcher
from virtualst.server.geometry_warp import GEOMETRY_VERSION


def dump(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def native_hd(name, image, bins):
    return hd(name, image, bins / "filtered_feature_bc_matrix.h5",
              bins / "spatial/tissue_positions.parquet", 16)


def oliveira(path):
    matrix, = path.glob("*_filtered_feature_bc_matrix.h5")
    positions, = path.glob("*_tissue_positions.parquet.gz")
    return matrix, positions


def verify_alias(native, p2, prep):
    bins = native / "binned_outputs/square_008um"
    rc, xy = read_hd(bins / "filtered_feature_bc_matrix.h5", bins / "spatial/tissue_positions.parquet", 8)
    other_rc, other_xy = read_hd(*oliveira(p2), 8)
    a, b = [np.lexsort((v[:, 1], v[:, 0])) for v in (rc, other_rc)]
    if not np.array_equal(rc[a], other_rc[b]):
        raise ValueError("P2 HD8 lattice identities differ from the native CRC release")
    if not (prep / "p2_image_identity.txt").is_file():
        raise ValueError("P2 versus native CRC H&E byte comparison is pending or mismatched")
    error = np.linalg.norm(xy[a] - other_xy[b], axis=1)
    return {"same_tissue_source_as": "visium_hd_crc", "native_hd8_grid_matches": len(rc),
            "he_byte_equal": True, "native_p2_coordinate_delta_px": np.quantile(
                error, [0, .5, .95, 1]).tolist(), "coordinate_delta_quantiles": [0, .5, .95, 1],
            "accession": "GSM8594568"}


def oliveira_p2(native, source, prep):
    provenance = verify_alias(native, source, prep)
    item = hd("oliveira_p2", next(native.glob("*_tissue_image.btf")), *oliveira(source), 8)
    item.source.update(provenance)
    return item


def extract(encoder, sample, out, batch, workers):
    out.mkdir(parents=True, exist_ok=True)
    versions = {k: v[-1] for k, v in encoder.models.items()}
    receipt = out / "receipt.json"
    shapes = {}
    for key, (_, _, _, grid, d, _, _) in ENCODERS.items():
        shapes[f"{key}_cls"] = (len(sample.xy), d)
        shapes[f"{key}_tokens"] = (len(sample.xy), grid, grid, 64)
    info = {**sample.source, "name": sample.name, "geometry": GEOMETRY_VERSION,
            "footprint_um": sample.measure_um, "spots": len(sample.xy), "revisions": versions,
            "feature_dtype": "float16", "token_sketch_width": 64, "token_sketch_seed": 42,
            "shapes": {k: list(v) for k, v in shapes.items()}}
    info = json.loads(json.dumps(info, allow_nan=False))
    progress = out / "progress.json"
    geometry = (("grid", sample.grid), ("xy", sample.xy), ("patch_to_he", sample.to_he))
    confirmed = receipt if receipt.is_file() else progress
    seen = 0
    if confirmed.is_file():
        saved = json.loads(confirmed.read_text())
        for k, v in info.items():
            if saved[k] != v:
                raise ValueError(f"{sample.name}: cache differs in {k}")
        for k, expected in geometry:
            if not np.array_equal(expected, np.load(out / f"{k}.npy", allow_pickle=False)):
                raise ValueError(f"{sample.name}: saved {k} does not match source")
        for k, shape in shapes.items():
            value = np.load(out / f"{k}.npy", mmap_mode="r", allow_pickle=False)
            if value.shape != shape or value.dtype != np.float16:
                raise ValueError(f"{sample.name}: invalid {k} cache")
        if confirmed == receipt:
            return saved
        seen = int(saved["completed_spots"])
        if not 0 <= seen <= len(sample.xy):
            raise ValueError(f"{sample.name}: invalid resumable row count")

    start = time.monotonic()
    ds = AlignedTileDataset(sample.image, sample.xy, patch_to_he=sample.to_he)
    timer = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    mode = "r+" if progress.is_file() else "w+"
    matrices = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode=mode, dtype=np.float16, shape=v)
                for k, v in shapes.items()}
    if mode == "w+":
        for k, values in geometry:
            np.save(out / f"{k}.npy", values, allow_pickle=False)
        dump(progress, {**info, "completed_spots": 0})
    axes = {k: torch.as_tensor(OrthonormalSketcher(spec[4], 64, 42).axes, device="cuda")
            for k, spec in ENCODERS.items()}
    resume = seen
    remaining = Subset(ds, range(seen, len(ds)))
    loader = DataLoader(remaining, batch_size=batch, num_workers=workers, pin_memory=True, prefetch_factor=2)
    with torch.inference_mode():
        for tile in loader:
            rgb = tile.to("cuda", non_blocking=True).permute(0, 3, 1, 2).float() / 255
            for k, (model, _, grid, _, mean, std, _) in encoder.models.items():
                v = model(pixel_values=((rgb - mean) / std).bfloat16()).last_hidden_state.float()
                if v.shape[1] != 1 + grid * grid:
                    raise ValueError(f"{sample.name}: {k} has {v.shape[1]} tokens")
                spatial = v[:, 1:] @ axes[k]
                spatial = spatial.reshape(len(v), grid, grid, 64)
                cls_arr, spatial_arr = v[:, 0].half().cpu().numpy(), spatial.half().cpu().numpy()
                if not np.isfinite(cls_arr).all() or not np.isfinite(spatial_arr).all():
                    raise FloatingPointError(f"{sample.name}: {k} nonfinite features")
                matrices[f"{k}_cls"][seen:seen + len(tile)] = cls_arr
                matrices[f"{k}_tokens"][seen:seen + len(tile)] = spatial_arr
            seen += len(tile)
            if time.monotonic() - timer > 30 or seen == len(ds):
                for values in matrices.values():
                    values.flush()
                dump(progress, {**info, "completed_spots": seen})
                rate = (seen - resume) / (time.monotonic() - start)
                print(f"{sample.name}: {seen}/{len(ds)} footprints, {rate:.1f} per s",
                      flush=True)
                timer = time.monotonic()
    if seen != len(ds):
        raise RuntimeError("Incomplete extraction")
    for v in matrices.values():
        v.flush()
    info.update(peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                wall_seconds=time.monotonic() - start)
    dump(receipt, info)
    progress.unlink()
    return info


def main():
    p = ArgumentParser(description=__doc__)
    for path in ("root", "prep", "out"):
        p.add_argument(f"--{path}", type=Path, required=True)
    p.add_argument("--batch", type=int, default=768)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--geometry-only", action="store_true")
    args = p.parse_args()
    catalog = json.loads((ROOT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    spec = catalog["autodl_job3_high_resolution"]
    native = args.root / spec["native_crc"]
    p1 = args.root / spec["oliveira_p1"]
    p2 = args.root / spec["oliveira_p2"]
    tma = args.root / spec["tma"]
    geometries = [(name, lambda location=location: xenium(args.root / location))
                  for name, location in spec["xenium"].items()]
    geometries.extend([
        ("visium_hd_crc", lambda: native_hd("visium_hd_crc", next(native.glob("*_tissue_image.btf")),
                                            native / "binned_outputs/square_016um")),
        ("oliveira_p1", lambda: hd("oliveira_p1", args.prep / "p1.btf", *oliveira(p1), 8)),
        ("oliveira_p2", lambda: oliveira_p2(native, p2, args.prep)),
        ("visium_hd_11mm_tma", lambda: native_hd("visium_hd_11mm_tma", next(tma.glob("*.btf")),
                   next((args.prep / "tma").rglob("square_016um")))),
    ])
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "assumptions": {
        "Xenium": "55 µm assay-frame footprints, ≥2 native assay cells. Invert the full 3×3 "
        "H&E-to-Xenium map with native 0.2125 µm/px and verify child quadrant reprojection. "
        "Breast Rep1 and Rep2 are technical sections from the same donor.",
        "Visium HD": "16 µm native bins on CRC and TMA. Oliveira P1/P2 use exact complete 2×2 "
        "parents from their supplied native 8 µm lattices. P2 and CRC share byte-identical H&E "
        "and the same tissue source, with separate features because their registrations differ.",
        "Features": "224×224 inverse-bilinear level-zero H&E sampling in the assay frame. "
        "Keep full terminal CLS and seed-42 orthogonal 64-channel spatial sketches at native "
        "16×16 Midnight and 14×14 Phikon grids; BF16 inference, FP16 storage.",
    }, "slides": {}, "errors": {}}
    filename = args.out / ("geometry.json" if args.geometry_only else "inventory.json")
    encoder = None if args.geometry_only else DualEncoder(args.root / "hf_cache", capture_middle=False)
    for name, build in geometries:
        try:
            item = build()
            print(f"{name}: {len(item.xy)} in-bounds registered {item.measure_um:g} µm footprints", flush=True)
            result = ({"spots": len(item.xy), **item.source} if args.geometry_only
                      else extract(encoder, item, args.out / name, args.batch, args.workers))
            manifest["slides"][name] = result
        except Exception as exc:
            print(f"{name}: {type(exc).__name__}: {exc}", flush=True)
            manifest["errors"][name] = str(exc)
        dump(filename, manifest)
    manifest["status"] = "partial" if manifest["errors"] else "complete"
    dump(filename, manifest)
    if manifest["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
