"""Frozen H&E-only Kaiko extraction at one array-pitch square context.

RNA is never read here. Pitch relates the selected grid to this JPEG; it is
not scanner calibration or a capture-diameter claim. Full extraction requires
a root-frozen resource card. Raw arrays and image crops remain in work/.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import warnings

import numpy as np
from PIL import Image
import torch

from src.frozen_kaiko_encoder import load_local_model

ROOT = Path(__file__).resolve().parents[1]
PIN = "85df7411b987a7dec3feff9718b869a7a82091ec"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sources():
    access = json.loads((ROOT / "manifests/her2st_cohort_access_20260930_v001.json").read_text())
    inputs = json.loads((ROOT / "manifests/her2st_cohort_inputs_20260930_v001.json").read_text())
    images = {x["section"]: ROOT / x["local_path"] for x in inputs["acquired_files"] if x["kind"] == "native_H_E"}
    images["B1"] = ROOT / f"data/HER2ST/{PIN}/B1/BT10737_C1_HE.jpg"
    out = {}
    for item in access["candidate_cohort"]:
        s = item["morphology_label_section"]
        selection = (ROOT / item["selection"]["local_path"] if s != "B1"
                     else ROOT / f"data/HER2ST/{PIN}/B1/B1_selection.tsv")
        rows = list(csv.DictReader(selection.open(encoding="utf-8"), delimiter="\t"))
        xy = np.array([[float(r["pixel_x"]), float(r["pixel_y"])] for r in rows])
        grid = np.array([[int(float(r["x"])), int(float(r["y"]))] for r in rows])
        lookup = {tuple(g): i for i, g in enumerate(grid)}
        lengths = []
        for i, g in enumerate(grid):
            for d in ((1, 0), (0, 1)):
                j = lookup.get((g[0] + d[0], g[1] + d[1]))
                if j is not None:
                    lengths.append(np.linalg.norm(xy[j] - xy[i]))
        if not lengths:
            raise ValueError("no nearest lattice pairs")
        pitch = float(np.median(lengths))
        out[s] = dict(image=images[s], selection=selection,
                      ids=[f"{g[0]}x{g[1]}" for g in grid], xy=xy, grid=grid,
                      pitch_pixels=pitch)
    return out


def run(args):
    start, cpu = time.perf_counter(), time.process_time()
    card = json.loads(Path(args.card).read_text())
    if card["mode"] != args.mode:
        raise ValueError("mode differs from frozen card")
    target = ROOT / card["output_dir"]
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / "receipt.json"
    if receipt.exists():
        raise FileExistsError("immutable completed/attempt receipt exists")
    if args.mode == "full" and not card.get("geometry_verified"):
        raise ValueError("full extraction requires inspected geometry")
    sections = sources()
    device = card["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("registered CUDA unavailable")
    torch.set_num_threads(card["torch_threads"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    weight = ROOT / "data/encoders/kaiko-vitb16/0.0.1/vitb16.pth"
    if digest(weight) != card["weight_sha256"]:
        raise ValueError("weight hash mismatch")
    model = load_local_model(weight, ROOT / "data/runtime/b13_pkgs", device)
    records = []
    with torch.inference_mode():
        for s in card["sections"]:
            spec = sections[s]
            if args.mode == "pilot":
                selected = list(range(min(card["pilot_sites"], len(spec["ids"]))))
            else:
                selected = list(range(len(spec["ids"])))
            arrays = []
            st = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                im = Image.open(spec["image"])
            with im:
                if im.mode != "RGB" or im.getexif().get(274, 1) != 1:
                    raise ValueError("unregistered image orientation/mode")
                if im.width * im.height > 100_000_000:
                    raise ValueError("image exceeds explicit100M pixel bound")
                im.load()
                width = int(round(spec["pitch_pixels"]))
                pending = []
                for z, i in enumerate(selected):
                    if time.perf_counter() - start > card["wall_ceiling_seconds"]:
                        raise TimeoutError("resource ceiling reached")
                    x, y = np.rint(spec["xy"][i]).astype(int)
                    left, top = x - width // 2, y - width // 2
                    box = (left, top, left + width, top + width)
                    if left < 0 or top < 0 or box[2] > im.width or box[3] > im.height:
                        raise ValueError(f"unsupported crop: {s} {spec['ids'][i]}")
                    crop = im.crop(box).resize((224, 224), Image.Resampling.BICUBIC)
                    pixels = np.asarray(crop).copy()
                    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255).sub(.5).div(.5)
                    pending.append(tensor)
                    if len(pending) == card["batch_size"] or z == len(selected) - 1:
                        embedding = model(torch.stack(pending).to(device))
                        arrays.append(embedding.cpu().numpy().astype(np.float32))
                        pending = []
            array = np.concatenate(arrays)
            if array.shape != (len(selected), 768) or not np.all(np.isfinite(array)):
                raise ValueError("invalid embedding output")
            dest = target / f"{s}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            np.savez_compressed(dest, embeddings=array,
                                spot_ids=np.array([spec["ids"][i] for i in selected]),
                                pixel_xy=spec["xy"][selected], grid_xy=spec["grid"][selected])
            records.append(dict(section=s, sites=len(selected), image_sha256=digest(spec["image"]),
                                selection_sha256=digest(spec["selection"]), pitch_pixels=spec["pitch_pixels"],
                                crop_side_pixels=width, array_path=dest.relative_to(ROOT).as_posix(),
                                array_sha256=digest(dest), wall_seconds=time.perf_counter()-st))
            print(json.dumps(records[-1]), flush=True)
    result = dict(schema="virtualst.m1_encoder_receipt.v1", mode=args.mode,
                  card_sha256=digest(args.card), code_sha256=digest(__file__),
                  weight_sha256=card["weight_sha256"], preprocessing="one native lattice pitch square, bicubic224, RGB .5/.5",
                  microscope_mpp_verified=False, capture_diameter_verified=False,
                  RNA_read=False, sections=records, cpu_seconds=time.process_time()-cpu,
                  wall_seconds=time.perf_counter()-start,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    receipt.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="sections"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--card", required=True)
    run(parser.parse_args())
