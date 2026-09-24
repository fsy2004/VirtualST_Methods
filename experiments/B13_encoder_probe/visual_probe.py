"""RNA-blind coordinate overlay and deterministic image-crop inspection panel."""
from pathlib import Path
import hashlib
import json
import sys
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.stnet_input import load_section, audit_grid_scale, iter_crops

start = time.perf_counter()
section = load_section(ROOT / 'manifests/public_probe_b12.json', 'BC23287_C1',
                       repository_root=ROOT, catalog_manifest_path=ROOT / 'manifests/public_data_b11.json')
xy = np.array([(s.x, s.y) for s in section.spots])
lo, hi = xy.min(0), xy.max(0)
mid = (lo + hi) / 2
region = (xy[:, 0] >= mid[0]).astype(int) + 2 * (xy[:, 1] >= mid[1]).astype(int)
targets = [xy.mean(0)] + [lo + (hi - lo) * np.array([fx, fy])
                         for fy in (.25, .75) for fx in (.25, .75)]
indices = [int(np.argmin(((xy - t) ** 2).sum(1))) for t in targets]
picked = {section.spots[i].source_id for i in indices}
patches = {}
for crop in iter_crops(section, 224):
    if crop.source_id in picked:
        patches[crop.source_id] = crop.image.copy()
colors = ['#00bfff', '#ff7600', '#e400ff', '#00c52b']
with warnings.catch_warnings():
    warnings.simplefilter('ignore', Image.DecompressionBombWarning)
    with Image.open(section.image_path) as source:
        source.thumbnail((690, 750))
        thumb = source.copy()
scale = thumb.width / section.image_width
draw = ImageDraw.Draw(thumb)
for point, label in zip(xy, region):
    x, y = point * scale
    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=colors[label])
canvas = Image.new('RGB', (1450, 820), 'white')
canvas.paste(thumb, (10, 45))
draw = ImageDraw.Draw(canvas)
draw.text((10, 10), f'{section.section}: source XY on raw orientation; coarse plausibility only', fill='black')
for k, index in enumerate(indices):
    spot = section.spots[index]
    left, top = 720 + (k % 3) * 240, 50 + (k // 3) * 320
    canvas.paste(patches[spot.source_id], (left, top))
    draw.text((left, top + 230), f'{k}: {spot.source_id} R{region[index]}', fill='black')
    draw.text((left, top + 250), f'XY {spot.x:.1f}, {spot.y:.1f}', fill='black')
out = ROOT / 'data/derived/B13_encoder_probe'
out.mkdir(parents=True, exist_ok=True)
panel = out / 'BC23287_C1_structural_panel.png'
canvas.save(panel)
receipt = {'section': section.section, 'source_patient': section.source_patient_label,
           'purpose': 'RNA-blind image/coordinate structural review; no expression outcome readout',
           'region_counts': np.bincount(region, minlength=4).tolist(),
           'selected_crop_ids': [section.spots[i].source_id for i in indices],
           'crop_rule': 'nearest to coordinate centroid, then quadrant centers; source-order tie',
           'scale': audit_grid_scale(section), 'panel': str(panel.relative_to(ROOT)),
           'panel_sha256': hashlib.sha256(panel.read_bytes()).hexdigest(),
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'adapter_sha256': hashlib.sha256((ROOT / 'src/stnet_input.py').read_bytes()).hexdigest(),
           'wall_seconds': time.perf_counter() - start, 'review_status': 'awaiting_visual_review'}
(ROOT / 'experiments/B13_encoder_probe/visual_probe.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt), flush=True)
