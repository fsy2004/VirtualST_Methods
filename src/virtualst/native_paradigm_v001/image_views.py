"""Real UInt8 RGB -> support-centered H-only views with explicit image geometry.

Sampling math is credited to he_st_native_learner_v001.render: nominal-box CPU32
bilinear sampling, white at every tap, then (rgb/255-.5)/.5. The NEW per-support
layout is not the old globally aligned atom/window representation.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .contracts import NativeHOnlyBatch, canonical, identity, checked_ids, deadline_check

RECIPE = 'native_support_centered_patch14_clipped_average_bilinear_v001'
GEOMETRY_FEATURE_NAMES = ('log_native_mass', 'valid_fraction')


class NativeViewRecipe:
    """One closed image-only algorithm; its actual backend version is bound."""
    def __init__(self, side_pixels: int):
        if type(side_pixels) is not int or not 1 <= side_pixels <= 2**31 - 1:
            raise ValueError('Positive integer side_pixels required')
        self._side_pixels = side_pixels
    @property
    def side_pixels(self): return self._side_pixels
    def metadata(self):
        return dict(schema='virtualst.native_paradigm.image_view_recipe.v001', recipe=RECIPE,
            side_pixels=self.side_pixels, rgb_encoding='RGB_UINT8_0_255', grid_hw=[14, 14],
            output_hw=[224, 224], context_scale=2, backend='torch.nn.functional.grid_sample',
            backend_version=str(torch.__version__), device='cpu', dtype='float32',
            source_pixel_centers='(x+0.5,y+0.5)',
            output_centers='box_min+(index+0.5)*(box_max-box_min)/224',
            coordinate_rule='grid=(2*x/image_width-1,2*y/image_height-1)',
            interpolation='bilinear', align_corners=False, outside_rgb=[255, 255, 255],
            white_padding_rule='sample(rgb/255-1,zeros)+1 BEFORE normalization',
            normalization='(uint8/255-0.5)/0.5',
            box_rule='nominal local and context boxes; no crop-then-resize',
            view_order=['local', 'context'], support_kind='PITCH_SQUARE_CLIPPED_IMAGE_BAG',
            capture_kernel_status='UNKNOWN',
            weight_recipe='cell_intersection_clipped_bag_divided_by_clipped_bag_area_no_post_normalization',
            token_positions='local_patch_centers_2*(index+0.5)/14-1_xy',
            token_order='row_major_y_then_x', geometry_feature_names=list(GEOMETRY_FEATURE_NAMES),
            row_sum_tolerance=1e-12)
    def to_jsonable(self): return self.metadata()
    @property
    def identity(self): return identity(self.metadata())


class NativeViewResult:
    """Genuine accepted H-only image and an owned JSON-safe receipt."""
    def __init__(self, image, receipt):
        self._image = image; self._json = canonical(receipt).decode()
    @property
    def image(self): return self._image
    @property
    def receipt(self): return json.loads(self._json)


def _array_record(value):
    raw = np.asarray(value)
    owned = raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)
    return dict(shape=list(owned.shape), dtype=str(owned.dtype),
        sha256=sha256(memoryview(owned).cast('B')).hexdigest())


def _plain_source(value):
    if type(value) not in (str, dict): raise ValueError('Plain explicit source identity required')
    raw = canonical(value)
    if len(raw) > 16384 or value in ('', {}): raise ValueError('Bounded nonempty source identity required')
    def check(item):
        if type(item) is dict:
            if any(type(key) is not str or key.casefold() in ('rgb', 'image', 'pixels', 'counts', 'targets', 'rna', 'weights') for key in item):
                raise ValueError('Source identity must contain only plain identity metadata, no payload')
            for child in item.values(): check(child)
        elif type(item) is list:
            for child in item: check(child)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError('Plain source identity values required')
    check(value)
    return json.loads(raw)


def _label(value, name):
    if type(value) is not str or not value or len(value) > 512:
        raise ValueError('Explicit bounded ' + name + ' required')
    return value


def _roi_bounds(boxes, width, height):
    extents = []
    for box in boxes:
        x0, y0, x1, y1 = map(float, box)
        dx, dy = (x1-x0)/224., (y1-y0)/224.
        extents.append((math.floor(x0+.5*dx-.5), math.floor(y0+.5*dy-.5),
            math.floor(x1-.5*dx-.5)+2, math.floor(y1-.5*dy-.5)+2))
    return (max(0, min(width, min(b[0] for b in extents))),
        max(0, min(height, min(b[1] for b in extents))),
        max(0, min(width, max(b[2] for b in extents))),
        max(0, min(height, max(b[3] for b in extents))))


def _grid(box, width, height, origin):
    x0, y0, x1, y1 = map(float, box)
    centers = torch.arange(224, dtype=torch.float32) + .5
    x = ((x0-origin[0]) + centers*((x1-x0)/224.))*(2./width)-1.
    y = ((y0-origin[1]) + centers*((y1-y0)/224.))*(2./height)-1.
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), dim=-1)


def _workspace(roi):
    x0, y0, x1, y1 = roi
    # Same conservative RGB/grid/output accounting as the credited renderer.
    return (x1-x0)*(y1-y0)*3*4*4 + 2*3*224*224*4*4 + 4*224*224*2*4


def _render(rgb, boxes, roi):
    x0, y0, x1, y1 = roi
    if x1 <= x0 or y1 <= y0: return torch.ones((2, 3, 224, 224), dtype=torch.float32)
    pixels = torch.from_numpy(np.array(rgb[y0:y1, x0:x1], copy=True)).permute(2, 0, 1).to(torch.float32)/255.
    grid = torch.stack([_grid(box, x1-x0, y1-y0, (x0, y0)) for box in boxes])
    sampled = F.grid_sample((pixels-1.)[None].expand(2, -1, -1, -1), grid,
        mode='bilinear', padding_mode='zeros', align_corners=False)+1.
    return ((sampled-.5)/.5).contiguous()


def make_h_only_views(rgb, *, case_id, patient_id, support_ids, centers_xy, recipe,
                      source_identity, coordinate_transform_id, max_work_bytes,
                      deadline=math.inf):
    """Build actual count-free views; incompatible capture/global layouts reject.

    max_work_bytes conservatively includes complete returned views/geometry,
    center/weight work and the largest live rendering workspace. Caller-owned
    contiguous RGB is borrowed and hashed via memoryview, never copied whole.
    This cooperative budget does not measure allocator/process RSS.
    """
    started = time.monotonic(); deadline_check(deadline)
    if type(recipe) is not NativeViewRecipe:
        raise TypeError('Exact NativeViewRecipe pitch-square recipe required; KNOWN_CAPTURE_KERNEL and legacy-global layouts are unsupported')
    recipe_metadata = recipe.metadata(); recipe_identity = identity(recipe_metadata)
    if hasattr(centers_xy, 'convention') or hasattr(centers_xy, 'support_operator'):
        raise ValueError('UNSUPPORTED_LEGACY_GLOBAL_LAYOUT; original centers required, no rebinning')
    if (type(rgb) is not np.ndarray or rgb.dtype != np.dtype('uint8') or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1 or not rgb.flags.c_contiguous):
        raise ValueError('C-contiguous RGB_UINT8_0_255 HxWx3 only; no implicit copy, float scaling, rotation or normalization')
    if type(max_work_bytes) is not int or max_work_bytes <= 0:
        raise ValueError('Explicit positive integer max_work_bytes required')
    case_id, patient_id = _label(case_id, 'case ID'), _label(patient_id, 'model patient ID')
    transform = _label(coordinate_transform_id, 'H-only coordinate transform identity')
    source = _plain_source(source_identity)
    supports = checked_ids(support_ids, 'original support')
    width, height, n = rgb.shape[1], rgb.shape[0], len(supports)
    if max(width, height) > 2**31-1: raise ValueError('Bounded image dimensions required')
    # Bound even the center conversion before allocating it.
    persistent = 2*n*3*224*224*4 + n*(196+196*2+2)*8 + n*2*8
    if persistent > max_work_bytes: raise ValueError('IMAGE_VIEW_LIMIT before view allocation')
    if isinstance(centers_xy, np.ndarray):
        if centers_xy.shape != (n, 2): raise ValueError('Original center axes must be [N,2] before conversion')
    elif type(centers_xy) in (tuple, list):
        if (len(centers_xy) != n or any(type(row) not in (tuple, list, np.ndarray)
                or len(row) != 2 for row in centers_xy)):
            raise ValueError('Original center axes must be [N,2] before conversion')
    else:
        raise ValueError('Original center array required; capture/global geometry objects are unsupported')
    centers = np.asarray(centers_xy, dtype=np.float64)
    if centers.shape != (n, 2) or not np.isfinite(centers).all():
        raise ValueError('Finite original support centers[N,2] required')
    if np.any(centers < 0) or np.any(centers[:, 0] >= width) or np.any(centers[:, 1] >= height):
        raise ValueError('Centers must be inside source image; no coordinate guessing')
    centers = np.array(centers, order='C', copy=True)
    side = recipe_metadata['side_pixels']; half = side/2.
    boxes, rois, clipped, areas = [], [], [], []
    maximum_workspace = 0
    for x, y in centers:
        deadline_check(deadline)
        local = (x-half, y-half, x+half, y+half)
        context = (x-side, y-side, x+side, y+side)
        bag = (max(0., local[0]), max(0., local[1]), min(float(width), local[2]), min(float(height), local[3]))
        area = (bag[2]-bag[0])*(bag[3]-bag[1])
        if not math.isfinite(area) or area <= 0: raise ValueError('Positive finite clipped image-bag area required')
        roi = _roi_bounds((local, context), width, height)
        maximum_workspace = max(maximum_workspace, _workspace(roi))
        boxes.append((local, context)); rois.append(roi); clipped.append(bag); areas.append(area)
    peak = persistent + maximum_workspace
    if peak > max_work_bytes: raise ValueError('IMAGE_VIEW_LIMIT before RGB copy/render/allocation')
    image_record = _array_record(rgb); center_record = _array_record(centers)
    deadline_check(deadline)
    local_views = torch.empty((n, 3, 224, 224), dtype=torch.float32)
    context_views = torch.empty_like(local_views)
    weights = np.zeros((n, 196), dtype=np.float64)
    geometry = np.empty((n, 2), dtype=np.float64)
    xy = (2*(np.arange(14, dtype=np.float64)+.5)/14)-1.
    yy, xx = np.meshgrid(xy, xy, indexing='ij')
    positions = np.broadcast_to(np.stack((xx, yy), axis=-1).reshape(1, 196, 2), (n, 196, 2)).copy()
    roi_pixels = 0
    for row, ((local, context), bag, area, roi) in enumerate(zip(boxes, clipped, areas, rois)):
        deadline_check(deadline)
        rendered = _render(rgb, (local, context), roi)
        local_views[row].copy_(rendered[0]); context_views[row].copy_(rendered[1])
        del rendered
        for iy in range(14):
            y0, y1 = local[1]+side*iy/14., local[1]+side*(iy+1)/14.
            oy = max(0., min(y1, bag[3])-max(y0, bag[1]))
            for ix in range(14):
                x0, x1 = local[0]+side*ix/14., local[0]+side*(ix+1)/14.
                ox = max(0., min(x1, bag[2])-max(x0, bag[0]))
                weights[row, iy*14+ix] = ox*oy/area
        mass = math.fsum(weights[row].tolist())
        if abs(mass-1.) > 1e-12 or mass <= 0 or not math.isfinite(mass):
            raise ValueError('Image-bag row sum failed; no post-normalization allowed')
        # H.validate checks torch's actual sum, so use exactly that sum here.
        actual_sum = float(torch.from_numpy(weights[row]).sum())
        geometry[row] = (math.log(actual_sum), area/(side*side))
        roi_pixels += (roi[2]-roi[0])*(roi[3]-roi[1])
    image = NativeHOnlyBatch(case_id, patient_id, supports, local_views, context_views,
        torch.from_numpy(weights), torch.from_numpy(positions), torch.from_numpy(geometry),
        recipe_identity, GEOMETRY_FEATURE_NAMES)
    arrays = {name: _array_record(getattr(image, name).detach().cpu().numpy()) for name in
        ('local_views', 'context_views', 'native_weights', 'token_positions', 'geometry')}
    deadline_check(deadline)
    if _array_record(rgb) != image_record:
        raise ValueError('Source RGB changed during H-only rendering')
    if recipe.metadata() != recipe_metadata: raise ValueError('Image recipe changed during rendering')
    deadline_check(deadline)
    receipt = dict(schema='virtualst.native_paradigm.image_views.v001', case_id=case_id,
        model_patient_id=patient_id, support_ids=list(supports), source_identity=source,
        coordinate_transform_id=transform, image=image_record, centers_xy=center_record,
        input_recipe_id=recipe_identity, recipe=recipe_metadata, arrays=arrays,
        clipped_bags=_array_record(np.asarray(clipped, dtype=np.float64)),
        capture_kernel_status='UNKNOWN', physical_capture_claim=False,
        legacy_global_equivalence_claim=False, molecular_additivity_claim=False,
        costs=dict(render_calls=n, local_views=n, context_views=n, ROI_pixels=roi_pixels,
            ROI_bytes=roi_pixels*3, output_array_bytes=sum(getattr(image, name).numel()*getattr(image, name).element_size()
                for name in arrays), borrowed_rgb_bytes=rgb.nbytes,
            identity_hash_bytes=2*rgb.nbytes+centers.nbytes+sum(getattr(image, name).numel()*getattr(image, name).element_size()
                for name in arrays)+n*4*8, maximum_render_workspace_bytes=maximum_workspace,
            known_peak_work_bytes=peak, host_seconds=time.monotonic()-started))
    # Stable input ancestry excludes measured work/timing. The complete receipt
    # hash below additionally binds its actual measured work record.
    receipt['input_identity'] = identity({key: value for key, value in receipt.items() if key != 'costs'})
    receipt['identity'] = identity(receipt)
    return NativeViewResult(image, receipt)
