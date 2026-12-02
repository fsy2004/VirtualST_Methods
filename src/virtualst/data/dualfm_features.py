"""Streaming BF16 inference with physical-area pooling at native channel width."""
from __future__ import annotations

from collections import defaultdict
import json
from math import ceil, floor
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


FOV_UM = (112, 336, 560)
ENCODERS = {
    "midnight": ("kaiko-ai--midnight", 20, 40, 16, 1536, (.5, .5, .5), (.5, .5, .5)),
    "phikon": ("owkin--phikon-v2", 12, 24, 14, 1024, (.485, .456, .406), (.229, .224, .225)),
}


class SlideViews(Dataset):
    def __init__(self, slides, fov_um=FOV_UM):
        self.slides = slides
        self.fov_um = fov_um

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, index):
        slide = self.slides[index]
        Image.MAX_IMAGE_PIXELS = None
        if slide.cohort == "P08":
            import tifffile

            with tifffile.TiffFile(slide.image) as source:
                image = Image.fromarray(source.series[0].asarray(maxworkers=2))
        elif slide.cohort == "Meylan":
            import zarr

            raster = zarr.open_array(slide.image, mode="r")
            image = Image.fromarray(np.moveaxis(raster[:], 0, -1))
        else:
            with Image.open(slide.image) as source:
                image = source.convert("RGB")
        if image.mode != "RGB":
            raise ValueError(f"{slide.name}: expected RGB image, got {image.mode}")
        xy = np.asarray(slide.xy, dtype=float)
        extent = np.asarray(image.size)
        if not np.all(np.isfinite(xy) & (xy >= 0) & (xy < extent)):
            raise ValueError(f"{slide.name}: spot centers outside full-resolution H&E")

        # Pad once so that even subpixel centers at the image edge retain their FOV.
        margin = ceil(max(self.fov_um) / (2 * slide.mpp)) + 3
        needs_pad = np.any(xy < margin) or np.any(xy >= extent - margin)
        if needs_pad:
            padded = Image.new("RGB", tuple(extent + 2 * margin), "white")
            padded.paste(image, (margin, margin))
            image = padded
            xy = xy + margin
        patches = np.empty((len(xy), len(self.fov_um), 224, 224, 3), dtype=np.uint8)
        for view, fov in enumerate(self.fov_um):
            r = fov / (2 * slide.mpp)
            for i, (x, y) in enumerate(xy):
                left, top = floor(x - r) - 2, floor(y - r) - 2
                tile = image.crop((left, top, ceil(x + r) + 2, ceil(y + r) + 2))
                box = (x - r - left, y - r - top, x + r - left, y + r - top)
                patches[i, view] = tile.resize((224, 224), Image.Resampling.BICUBIC, box=box)
        return index, torch.from_numpy(patches.reshape(-1, 224, 224, 3))


def physical_pool(grid):
    cell = torch.arange(grid, dtype=torch.float64) / grid
    region = torch.arange(4, dtype=torch.float64) / 4
    overlap = (torch.minimum(region[:, None] + .25, cell + 1 / grid)
               - torch.maximum(region[:, None], cell)).clamp_min(0)
    return (16 * torch.einsum("ai,bj->abij", overlap, overlap)).reshape(16, grid * grid).float()


class DualEncoder:
    def __init__(self, cache, *, capture_middle=True):
        from transformers import Dinov2Model

        self.models = {}
        for name, (repository, middle, final, grid, width, mean, std) in ENCODERS.items():
            home = cache / f"models--{repository}"
            revision = (home / "refs/main").read_text().strip()
            snapshot = home / "snapshots" / revision
            model = Dinov2Model.from_pretrained(
                snapshot, local_files_only=True, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).eval().cuda()
            if len(model.encoder.layer) != final or model.config.hidden_size != width:
                raise ValueError(f"{name}: unexpected architecture")
            stash = {}
            def capture(_module, _inputs, outputs, stash=stash):
                stash["middle"] = outputs[0]

            if capture_middle:
                model.encoder.layer[middle - 1].register_forward_hook(capture)
            weights = physical_pool(grid).cuda()
            to_rgb = lambda x: torch.tensor(x, device="cuda")[None, :, None, None]
            self.models[name] = (model, stash, grid, weights, to_rgb(mean), to_rgb(std), revision)
            print(f"loaded {name}, layers {middle}/{final}, width {width}, grid {grid}", flush=True)

    @torch.inference_mode()
    def __call__(self, patches):
        rgb = patches.to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
        result = {}
        for name, (model, stash, grid, weights, mean, std, _) in self.models.items():
            rgb_norm = ((rgb - mean) / std).to(torch.bfloat16)
            final = model(pixel_values=rgb_norm).last_hidden_state
            layers = (stash.pop("middle"), final)
            reduced = []
            for sequence in layers:
                if sequence.shape[1] != grid * grid + 1:
                    raise ValueError(f"{name}: unexpected number of spatial tokens")
                tokens = sequence[:, 1:].float()
                # One std per channel over the local field, plus the sixteen area means.
                row = torch.cat((sequence[:, :1].float(), weights @ tokens,
                                 tokens.std(dim=1, correction=0, keepdim=True)), dim=1)
                reduced.append(row)
            result[name] = torch.stack(reduced, dim=1).to(torch.float16).cpu().numpy()
        return result


def completed_slide(output, slide, revisions):
    if not (output / "receipt.json").exists():
        return None
    record = json.loads((output / "receipt.json").read_text())
    if (record["revisions"] != revisions or record["fov_um"] != list(FOV_UM)
            or not np.array_equal(np.load(output / "ids.npy", allow_pickle=False), slide.ids)
            or not np.array_equal(np.load(output / "xy.npy", allow_pickle=False), slide.xy)
            or record["mpp"] != slide.mpp):
        raise ValueError(f"{output}: existing result disagrees with source geometry or checkpoint")
    for name, spec in ENCODERS.items():
        arr = np.load(output / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if arr.shape != (len(slide.ids), len(FOV_UM), 2, 18, spec[4]) or arr.dtype != np.float16:
            raise ValueError(f"{output}: invalid saved {name} shape or dtype")
    return record


def extract(slides, cache, output, batch, workers):
    start = time.monotonic()
    print(f"physical extraction inventory: {len(slides)} slides, {sum(len(s.ids) for s in slides)} spots", flush=True)
    encoder = DualEncoder(cache)
    revisions = {k: x[-1] for k, x in encoder.models.items()}
    pending, records = [], []
    for slide in slides:
        path = output / slide.cohort / slide.name
        record = completed_slide(path, slide, revisions)
        if record is None:
            pending.append(slide)
        else:
            records.append(record)
    loader = DataLoader(SlideViews(pending), batch_size=None, num_workers=workers,
                        pin_memory=True, prefetch_factor=1)
    run_spots = 0
    for i, patches in loader:
        tick = time.monotonic()
        slide = pending[i]
        path = output / slide.cohort / slide.name
        path.mkdir(parents=True, exist_ok=True)
        arrays = {
            name: np.lib.format.open_memmap(
                path / f"{name}.npy", mode="w+", dtype=np.float16,
                shape=(len(slide.ids), len(FOV_UM), 2, 18, spec[4]),
            )
            for name, spec in ENCODERS.items()
        }
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(patches), batch):
            encoded = encoder(patches[offset:offset + batch])
            for name, values in encoded.items():
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"{slide.name}: {name} non-finite features")
                arrays[name].reshape(-1, *values.shape[1:])[offset:offset + len(values)] = values
        for arr in arrays.values():
            arr.flush()
        del arr
        arrays.clear()
            # Rewrite just the header by shaping the mapping at creation time.
        np.save(path / "ids.npy", slide.ids, allow_pickle=False)
        np.save(path / "xy.npy", slide.xy, allow_pickle=False)
        seconds = time.monotonic() - tick
        record = {
            "cohort": slide.cohort, "slide": slide.name, "patient": slide.patient, "spots": len(slide.ids),
            "mpp": slide.mpp, "calibration": slide.calibration, "fov_um": list(FOV_UM),
            "revisions": revisions, "batch": batch, "workers": workers, "seconds": seconds,
            "vram_peak_mib": round(torch.cuda.max_memory_reserved() / 2**20),
            "bytes": sum((path / f"{name}.npy").stat().st_size for name in ENCODERS),
        }
        temp = path / "receipt.tmp"
        temp.write_text(json.dumps(record, indent=2))
        temp.replace(path / "receipt.json")
        run_spots += len(slide.ids)
        records.append(record)
        print(f"{len(records)}/{len(slides)} {slide.cohort}/{slide.name} {len(slide.ids)} spots "
              f"{seconds:.1f}s {record['vram_peak_mib']} MiB peak", flush=True)
    cohorts = defaultdict(list)
    for row in records:
        cohorts[row["cohort"]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"cohorts": {k: {"slides": len(v), "patients": len({r["patient"] for r in v}),
                                "spots": sum(r["spots"] for r in v)} for k, v in cohorts.items()},
               "slides": records, "elapsed_seconds": time.monotonic() - start, "run_spots": run_spots}
    (output / "extraction.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "slides"}), flush=True)
