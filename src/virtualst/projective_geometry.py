"""Declared integer-grid quadtrees for retained canonical finest atoms.

This is a geometry adapter, not a count/H5 reader or a verification of physical
registration. Empty grid locations are omitted, never synthesized as measured
zeros. A node denotes the union of its retained descendant atoms; its nominal
bounding square may contain holes and is not a claim of full-tile observation.
"""
from hashlib import sha256
import json
import math

import torch

from .observation import ImageCase
from .projective_field import CanonicalTree


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def grid_node_id(row, col, span):
    """Source-neutral canonical block identity in declared finest-grid units."""
    if any(type(value) is not int for value in (row, col, span)) or span < 1:
        raise ValueError('integer grid row/column and positive span required')
    return f'grid:row={row}:col={col}:span={span}'


def canonical_quadtree(image, row_col, *, roi_origin, roi_width,
                       bin_size_um, geometry_source):
    """Build a deterministic physical-level contract from DECLARED coordinates.

``row_col`` is a CPU int64 [N,2] tensor in the exact ImageCase native row order.
``roi_origin`` is the inclusive integer (row,column) origin of a fixed square;
``roi_width`` is its power-of-two side in finest bins. Coordinates must be unique
and lie in the half-open square. Children follow low-row/low-col, low-row/high-col,
high-row/low-col, high-row/high-col order. All nonempty unary paths are retained,
so every finest leaf remains at depth log2(roi_width), including sparse ROIs.

``bin_size_um`` and ``geometry_source`` are explicit provenance declarations.
The factory checks integer geometry only; actual source identity, bin size,
microns-per-pixel and H&E/count registration remain unverified. A width-one ROI
has one root/leaf and one explicit nonempty ``no_split`` band definition, needed
by the estimator's contract; that band has no trainable split supported by data.
"""
    if not isinstance(image, ImageCase):
        raise ValueError('existing ImageCase required')
    image.validate()
    if any(not isinstance(ident, str) or not ident for ident in image.support_ids):
        raise ValueError('nonempty string native support IDs required')
    if (not isinstance(row_col, torch.Tensor) or row_col.device.type != 'cpu'
            or row_col.dtype != torch.long or row_col.shape != (len(image.support_ids), 2)):
        raise ValueError('CPU int64 native-row-aligned [N,2] grid coordinates required')
    if (not isinstance(roi_origin, (tuple, list)) or len(roi_origin) != 2
            or any(type(value) is not int for value in roi_origin)):
        raise ValueError('explicit integer ROI row/column origin required')
    if type(roi_width) is not int or roi_width < 1 or roi_width & (roi_width-1):
        raise ValueError('positive power-of-two ROI width required')
    lower, upper = -2**63, 2**63
    if any(origin < lower or origin >= upper or origin+roi_width > upper for origin in roi_origin):
        raise ValueError('ROI must fit signed int64 grid coordinates')
    if (isinstance(bin_size_um, bool) or not isinstance(bin_size_um, (int, float))
            or not math.isfinite(bin_size_um) or bin_size_um <= 0
            or not math.isfinite(bin_size_um*roi_width)):
        raise ValueError('finite positive declared finest-bin micrometer size required')
    if not isinstance(geometry_source, str) or not geometry_source.strip():
        raise ValueError('explicit declared geometry provenance required')
    coordinates = [tuple(values) for values in row_col.tolist()]
    if len(set(coordinates)) != len(coordinates):
        raise ValueError('duplicate finest grid coordinates')
    origin_row, origin_col = roi_origin
    if any(not (origin_row <= row < origin_row+roi_width
                and origin_col <= col < origin_col+roi_width) for row, col in coordinates):
        raise ValueError('native coordinate outside declared half-open ROI')
    depth_count = roi_width.bit_length()-1
    bin_um = float(bin_size_um)
    if depth_count:
        band_definitions = tuple(_json(dict(schema='virtualst.declared_grid_band.v1',
            band=depth, parent_span_bins=roi_width >> depth,
            child_span_bins=roi_width >> (depth+1), declared_finest_bin_size_um=bin_um,
            parent_span_um=bin_um*(roi_width >> depth),
            child_span_um=bin_um*(roi_width >> (depth+1)))) for depth in range(depth_count))
    else:
        band_definitions = (_json(dict(schema='virtualst.declared_grid_band.v1',
            kind='no_split', parent_span_bins=1, declared_finest_bin_size_um=bin_um)),)
    coordinate_hash = sha256(_json(sorted(coordinates)).encode()).hexdigest()
    provenance = _json(dict(schema='virtualst.declared_grid_geometry.v1',
        declared_geometry_source=geometry_source, case_id=image.case_id,
        source_group=image.source_group, coordinate_sha256=coordinate_hash,
        coordinate_convention='integer finest-bin row,column; half-open ROI',
        roi_origin=list(roi_origin), roi_width_bins=roi_width,
        declared_finest_bin_size_um=bin_um, finest_support=image.support,
        child_order=['low_row_low_col', 'low_row_high_col', 'high_row_low_col', 'high_row_high_col'],
        node_scope='union of retained finest atoms; holes are unobserved, not measured zeros',
        validation='declared integer geometry only; source identity, bin size, mpp and registration unverified'))
    parents, nodes, bands = [], [], []
    leaves = [-1]*len(coordinates)

    def build(row, col, span, parent, depth, native_rows):
        node = len(parents)
        parents.append(parent)
        nodes.append(grid_node_id(row, col, span))
        bands.append(depth if span > 1 else -1)
        if span == 1:
            if len(native_rows) != 1:
                raise ValueError('finest atom/grid uniqueness invariant failed')
            leaves[native_rows[0]] = node
            return
        half = span//2
        for row_half, col_half in ((0, 0), (0, 1), (1, 0), (1, 1)):
            child_row, child_col = row+row_half*half, col+col_half*half
            child_members = [native for native in native_rows
                if child_row <= coordinates[native][0] < child_row+half
                and child_col <= coordinates[native][1] < child_col+half]
            if child_members:
                build(child_row, child_col, half, node, depth+1, child_members)

    build(origin_row, origin_col, roi_width, -1, 0, list(range(len(coordinates))))
    tree = CanonicalTree(torch.tensor(parents, dtype=torch.long),
        torch.tensor(leaves, dtype=torch.long), tuple(nodes), image.support_ids,
        tuple(bands), band_definitions, provenance)
    tree.compile(image)
    return tree
