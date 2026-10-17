"""Deterministic nominal-box H&E sampling for the NEW native learner."""
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .contracts import ImageInput, charge


def transform_metadata():
    """All numerical sampling choices are deployment identity-bearing."""
    return {
        'schema': 'virtualst.native_learner.transform.v001',
        'backend': 'torch.nn.functional.grid_sample',
        'backend_version': torch.__version__,
        'device': 'cpu', 'dtype': 'float32', 'output_hw': [224, 224],
        'source_pixel_centers': '(x+0.5,y+0.5)',
        'output_centers': 'box_min+(index+0.5)*(box_max-box_min)/224',
        'coordinate_rule': 'grid=(2*x/image_width-1,2*y/image_height-1)',
        'interpolation': 'bilinear', 'align_corners': False,
        'outside_rgb': [255, 255, 255],
        'white_padding_rule': 'sample(rgb/255-1,zeros)+1 BEFORE normalization',
        'normalization': '(uint8/255-0.5)/0.5',
        'box_rule': 'nominal local and context boxes; no crop-then-resize',
        'view_order': ['local', 'context'],
        'roi_rule': 'clipped bounding union of source bilinear taps for both nominal-box sample-center grids',
        'roi_coordinate_rule': 'subtract integer ROI origin before align_corners=False grid normalization',
    }


def _box(box):
    if len(box) != 4 or any(not math.isfinite(float(x)) for x in box):
        raise ValueError('Finite nominal box required')
    x0, y0, x1, y1 = map(float, box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Positive nominal box extent required')
    return x0, y0, x1, y1


def _roi_bounds(image, window):
    extents = []
    for box in (window.nominal_box, window.context_box):
        x0, y0, x1, y1 = _box(box)
        dx, dy = (x1-x0)/224., (y1-y0)/224.
        extents.append((math.floor(x0+.5*dx-.5), math.floor(y0+.5*dy-.5),
                        math.floor(x1-.5*dx-.5)+2, math.floor(y1-.5*dy-.5)+2))
    width, height = image.geometry.image_width, image.geometry.image_height
    return (max(0, min(width, min(b[0] for b in extents))),
            max(0, min(height, min(b[1] for b in extents))),
            max(0, min(width, max(b[2] for b in extents))),
            max(0, min(height, max(b[3] for b in extents))))


def render_workspace_bytes(image, window):
    """Conservative live RGB/grid/output workspace; never whole-image FP32."""
    x0, y0, x1, y1 = _roi_bounds(image, window)
    return (x1-x0)*(y1-y0)*3*4*4 + 2*3*224*224*4*4 + 4*224*224*2*4


def _grid(box, width, height, origin=(0, 0)):
    x0, y0, x1, y1 = _box(box)
    centers = torch.arange(224, dtype=torch.float32) + 0.5
    x = ((x0-origin[0]) + centers * ((x1-x0)/224.)) * (2./width) - 1.
    y = ((y0-origin[1]) + centers * ((y1-y0)/224.)) * (2./height) - 1.
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), dim=-1)


def render_window(image, window, *, ledger=None):
    """Return CPU32 [local,context] x RGB x 224 x 224, white outside H&E."""
    if type(image) is not ImageInput:
        raise TypeError('ImageInput required')
    if tuple(window.feature_padding_rgb) != (255, 255, 255):
        raise ValueError('White feature padding required')
    started = time.perf_counter()
    # Copy immutable numpy bytes into owned tensor memory.  Subtracting white
    # before zero-padded interpolation implements white at EVERY bilinear tap.
    x0, y0, x1, y1 = _roi_bounds(image, window)
    roi_bytes = (x1-x0)*(y1-y0)*3
    if x1 <= x0 or y1 <= y0:
        result = torch.ones((2, 3, 224, 224), dtype=torch.float32)
    else:
        rgb = torch.from_numpy(np.array(image.rgb[y0:y1, x0:x1], copy=True)).permute(2, 0, 1).to(torch.float32) / 255.
        grid = torch.stack([_grid(box, x1-x0, y1-y0, (x0, y0))
                            for box in (window.nominal_box, window.context_box)])
        sampled = F.grid_sample((rgb-1.)[None].expand(2, -1, -1, -1), grid,
                                mode='bilinear', padding_mode='zeros', align_corners=False) + 1.
        result = ((sampled-0.5)/0.5).contiguous()
    charge(ledger, 'source_rgb_reads')
    charge(ledger, 'source_rgb_read_bytes', roi_bytes)
    charge(ledger, 'render_roi_pixels', roi_bytes//3)
    charge(ledger, 'render_workspace_bytes_accounted', render_workspace_bytes(image, window))
    charge(ledger, 'render_window_calls')
    charge(ledger, 'local_views_rendered')
    charge(ledger, 'context_views_rendered')
    charge(ledger, 'rendered_rgb_values', result.numel())
    charge(ledger, 'render_output_bytes', result.numel()*result.element_size())
    charge(ledger, 'render_host_seconds', time.perf_counter()-started)
    return result
