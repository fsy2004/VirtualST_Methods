"""RNA-blind ST-Net file/header/coordinate inventory and deterministic panels."""
from pathlib import Path
import csv
import datetime
import gzip
import hashlib
import json
import math
import struct
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
MAX_PIXELS = 100_000_000
COLORS = ['#00bfff', '#ff7600', '#e400ff', '#00c52b']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def jpeg_dimensions(path):
    """Read the JPEG SOF dimensions without decoding or changing PIL guards."""
    with path.open('rb') as f:
        if f.read(2) != b'\xff\xd8':
            raise ValueError('Missing JPEG signature')
        while True:
            c = f.read(1)
            if not c:
                raise ValueError('No JPEG frame header')
            if c != b'\xff':
                continue
            while c == b'\xff':
                c = f.read(1)
            marker = c[0]
            if marker in (0xd8, 0xd9) or 0xd0 <= marker <= 0xd7:
                continue
            n = struct.unpack('>H', f.read(2))[0]
            if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
                body = f.read(n - 2)
                height, width = struct.unpack('>HH', body[1:5])
                return width, height
            f.seek(n - 2, 1)


def prepare(items, folder):
    by_role = {item['role']: item for item in items}
    item = items[0]
    out = {'section': item['section'], 'patient': item['source_patient_label'],
           'review_status': 'not_reviewed', 'source_files': items}
    for descriptor in items:
        path = ROOT / descriptor['destination']
        if not path.exists():
            out.update(structural_status='unavailable', reason='missing registered file')
            return out
        if path.stat().st_size != descriptor['bytes'] or digest(path) != descriptor['sha256']:
            raise ValueError('Source publisher identity mismatch')
    image_path = ROOT / by_role['histology_image']['destination']
    width, height = jpeg_dimensions(image_path)
    out.update(image_width=width, image_height=height, image_pixels=width * height,
               minimum_rgb_decode_bytes=width * height * 3)
    coord_path = ROOT / by_role['spot_coordinates']['destination']
    with gzip.open(coord_path, 'rt', encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[1:] != ['X', 'Y']:
            raise ValueError('Coordinate schema differs')
        rows = list(reader)
    ids = [row[0] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty/duplicate coordinate IDs')
    xy = np.array([[float(row[1]), float(row[2])] for row in rows])
    if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy[:, 0] >= width) or np.any(xy[:, 1] >= height):
        raise ValueError('Invalid source XY')
    centers = np.rint(xy).astype(np.int64)
    kept = np.all(centers >= 112, axis=1) & (centers[:, 0] + 112 <= width) & (centers[:, 1] + 112 <= height)
    out['border_excluded_ids'] = [s for s, ok in zip(ids, kept) if not ok]
    xy = xy[kept]
    ids = [s for s, ok in zip(ids, kept) if ok]
    out['retained_spot_ids'] = ids
    out['retained_spot_count'] = len(ids)
    count_path = ROOT / by_role['count_matrix']['destination']
    with gzip.open(count_path, 'rt', encoding='utf-8-sig') as f:
        genes = f.readline().rstrip('\n\r').split('\t')[1:]
        count_ids = [line.split('\t', 1)[0] for line in f]
    if len(set(genes)) != len(genes) or len(set(count_ids)) != len(count_ids):
        raise ValueError('Count header/source ID mismatch')
    count_id_set = set(count_ids)
    matched = np.array([sid in count_id_set for sid in ids], dtype=bool)
    out['excluded_coordinate_ids'] = [row[0] for row in rows if row[0] not in count_id_set]
    xy = xy[matched]
    ids = [sid for sid, keep in zip(ids, matched) if keep]
    out['retained_spot_ids'] = ids
    out['retained_spot_count'] = len(ids)
    gene_path = folder / (out['section'] + '.genes.json')
    gene_path.write_text(json.dumps(genes) + '\n', encoding='utf-8')
    out.update(gene_header_path=str(gene_path.relative_to(ROOT)), gene_header_sha256=digest(gene_path), assay_gene_count=len(genes), count_rows=len(count_ids),
               count_rows_without_source_coordinates=len(set(count_ids) - set(row[0] for row in rows)))
    if not ids:
        out.update(structural_status='unsupported', reason='no valid crop centers')
        return out
    lo, hi = xy.min(0), xy.max(0)
    midpoint = (lo + hi) / 2
    region = (xy[:, 0] >= midpoint[0]).astype(int) + 2 * (xy[:, 1] >= midpoint[1]).astype(int)
    counts = np.bincount(region, minlength=4)
    out['region_spot_counts'] = counts.tolist()
    out['region_midpoint_xy'] = midpoint.tolist()
    grid = np.array([[1, *[int(v) for v in sid.split('x')]] for sid in ids], dtype=float)
    coef, _, rank, _ = np.linalg.lstsq(grid, xy, rcond=None)
    if rank != 3:
        raise ValueError('Grid scale not identifiable')
    pitches = np.linalg.norm(coef[1:], axis=1)
    mpp = 200.0 / math.sqrt(float(np.prod(pitches)))
    radius = 50.0 / mpp
    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    out.update(estimated_mpp=mpp, nominal_capture_diameter_um=100.0,
               capture_radius_px=radius, minimum_spot_center_distance_px=float(nearest.min()),
               affine_grid_fit_rms_px=float(np.sqrt(np.mean(np.sum((xy - grid @ coef)**2, axis=1)))))
    if nearest.min() >= 2 * radius:
        out['regionmask_area_px2'] = [float(sum(counts[i] for i in range(4) if mask & (1 << i)) * math.pi * radius**2) for mask in range(16)]
        out['regionmask_nominal_area_um2'] = [float(sum(counts[i] for i in range(4) if mask & (1 << i)) * math.pi * 50**2) for mask in range(16)]
        out['support_area_method'] = 'Exact union of nonoverlapping equal disks under the explicitly nominal isotropic support model'
    else:
        out['support_area_method'] = 'Overlap detected; exact union calculation required before readout'
    if width * height > MAX_PIXELS:
        out.update(structural_status='decode_resource_gate', reason='JPEG header exceeds registered 100M-pixel decode ceiling; no decode attempted')
        return out
    targets = [xy.mean(0)] + [lo + (hi - lo) * np.array([fx, fy]) for fy in (.25, .75) for fx in (.25, .75)]
    indices = [int(np.argmin(((xy - target)**2).sum(1))) for target in targets]
    crop_paths = []
    crop_hashes = []
    panel = Image.new('RGB', (750, 490), 'white')
    draw = ImageDraw.Draw(panel)
    draw.text((8, 5), f"{out['section']} n={len(ids)} regions={counts.tolist()}", fill='black')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', Image.DecompressionBombWarning)
        with Image.open(image_path) as image:
            if image.mode != 'RGB' or image.getexif().get(274, 1) != 1:
                raise ValueError('Image mode/orientation requires explicit registration review')
            for k, index in enumerate(indices):
                x, y = np.rint(xy[index]).astype(int)
                crop = image.crop((x - 112, y - 112, x + 112, y + 112))
                crop_path = folder / (out['section'] + f'.crop{k}.png')
                crop.save(crop_path)
                crop_paths.append(str(crop_path.relative_to(ROOT)))
                crop_hashes.append(digest(crop_path))
                crop.thumbnail((112, 112))
                left, top = 390 + (k % 3) * 118, 55 + (k // 3) * 165
                panel.paste(crop, (left, top))
                draw.text((left, top + 114), ids[index], fill='black')
            image.thumbnail((365, 445))
            thumb = image.copy()
    scale = thumb.width / width
    d = ImageDraw.Draw(thumb)
    for point, label in zip(xy, region):
        x, y = point * scale
        d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=COLORS[label])
    panel.paste(thumb, (8, 35))
    panel_path = folder / (out['section'] + '.png')
    panel.save(panel_path)
    out.update(panel=str(panel_path.relative_to(ROOT)), panel_sha256=digest(panel_path),
               overlay_path=str(panel_path.relative_to(ROOT)), review_crop_paths=crop_paths, review_crop_sha256=crop_hashes,
               deterministic_crop_ids=[ids[i] for i in indices],
               structural_status='eligible_pending_visual_review' if np.all(counts >= 8) else 'unsupported_region_counts')
    return out


def main():
    start = time.monotonic()
    catalog = ROOT / 'manifests/public_data_b11.json'
    files = json.loads(catalog.read_bytes())['core_files']
    sections = list(dict.fromkeys(item['section'] for item in files))
    folder = ROOT / 'data/derived/R0_structural_qc_v2'
    folder.mkdir(parents=True, exist_ok=True)
    receipt = ROOT / 'experiments/R0_STNET/structural_inventory_v2.json'
    if receipt.exists():
        raise FileExistsError('Preserve previous structural inventory')
    result = {'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'catalog_sha256': digest(catalog), 'script_sha256': digest(Path(__file__)),
              'maximum_decode_pixels': MAX_PIXELS, 'status': 'running', 'sections': [],
              'limits': 'RNA-blind coarse correspondence and nominal physical support only; no true registration/scanner/biological validation'}
    for section in sections:
        if time.monotonic() - start > 585:
            raise TimeoutError('Registered structural-preparation wall budget exceeded')
        try:
            item = prepare([f for f in files if f['section'] == section], folder)
        except Exception as exc:
            item = {'section': section, 'structural_status': 'error_preserved', 'error': f'{type(exc).__name__}: {exc}'}
        result['sections'].append(item)
        receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'section': section, 'status': item['structural_status'], 'pixels': item.get('image_pixels')}), flush=True)
    result.update(status='inventory_complete_not_visual_approval', wall_seconds=time.monotonic() - start)
    receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
