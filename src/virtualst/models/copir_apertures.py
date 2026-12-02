"""Gaussian mass over exact oriented aperture boundaries in tissue micrometers."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, pi

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.checkpoint import checkpoint


@lru_cache
def _gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def _rule(start, end, length, order, max_step):
    n = max(1, ceil(length / max_step))
    x, w = _gauss(order)
    return start + (end - start) * (np.arange(n)[:, None] + x).ravel() / n, np.tile(
        w * ((end - start) / n), n
    )


@dataclass(frozen=True)
class Aperture:
    # Lines and circular arcs have positive orientation around the captured set.
    lines: np.ndarray
    arcs: tuple
    bounds: np.ndarray

    def quadrature(self, order, max_step):
        points, weights = [], []
        for start, end in self.lines:
            delta = end - start
            u, w = _rule(0, 1, np.linalg.norm(delta), order, max_step)
            points.append(start + u[:, None] * delta)
            weights.append(w[:, None] * delta)
        for center, radius, start, end in self.arcs:
            theta, w = _rule(start, end, radius * (end - start), order, max_step)
            unit = np.stack((np.cos(theta), np.sin(theta)), axis=1)
            points.append(center + radius * unit)
            weights.append(radius * w[:, None] * np.stack((-unit[:, 1], unit[:, 0]), axis=1))
        if not points:
            return np.empty((0, 2)), np.empty((0, 2))
        return np.concatenate(points), np.concatenate(weights)


def _polygon_parts(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from _polygon_parts(part)


def _lines(geom):
    from shapely.geometry.polygon import orient

    lines = []
    for part in _polygon_parts(geom):
        poly = orient(part, sign=1)
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)
            lines.extend(zip(xy[:-1], xy[1:]))
    return np.asarray(lines, dtype=np.float64).reshape(-1, 2, 2)


def polygon(exterior, holes=(), *, tissue=None):
    """A true polygon or multipolygon, optionally intersected with H&E tissue."""
    from shapely.geometry import Polygon

    p = exterior if hasattr(exterior, "geom_type") else Polygon(exterior, holes)
    if p.geom_type not in ("Polygon", "MultiPolygon") or not p.is_valid or p.is_empty:
        raise ValueError("Expected a valid nonempty polygon or multipolygon")
    if tissue is not None:
        p = p.intersection(tissue)
    return Aperture(_lines(p), (), np.zeros((2, 2)) if p.is_empty else np.reshape(p.bounds, (2, 2)))


def square(center, width, *, basis=None, tissue=None):
    """An HD footprint. Optional basis columns are oriented unit XY axes."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Square width must be finite and positive")
    vertices = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * width
    if basis is not None:
        vertices = vertices @ np.asarray(basis).T
    return polygon(np.asarray(center) + vertices, tissue=tissue)


def disk(center, diameter, *, tissue=None):
    """True circular arcs, including when clipped by a polygonal H&E mask."""
    center, radius = np.asarray(center, dtype=np.float64), diameter / 2
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected finite disk center and positive diameter")
    bounds = np.array([center - radius, center + radius])
    if tissue is None:
        return Aperture(np.empty((0, 2, 2)), ((center, radius, 0., 2 * pi),), bounds)

    from shapely.geometry import Point
    from shapely.prepared import prep

    # Select only the nearby tissue boundary before solving line/circle intersections.
    from shapely.geometry import box

    mask = prep(tissue)
    lines, angles = [], [0., 2 * pi]
    clipped = tissue.intersection(box(*(bounds + np.array([[-1.], [1.]])).ravel()))
    for start, end in _lines(clipped):
        delta = end - start
        length = np.linalg.norm(delta)
        if length == 0:
            continue
        direction = delta / length
        relative = start - center
        signed_dist = relative[0] * direction[1] - relative[1] * direction[0]
        if abs(signed_dist) >= radius:
            continue
        along = -relative @ direction
        half_chord = np.sqrt((radius - signed_dist) * (radius + signed_dist))
        lo, hi = along - half_chord, along + half_chord
        for value in (lo, hi):
            if 0 <= value <= length:
                x, y = relative + value * direction
                angles.append(float(np.arctan2(y, x) % (2 * pi)))
        first, last = max(0., lo), min(length, hi)
        if last > first:
            lines.append((start + first * direction, start + last * direction))
    angles = np.unique(angles)
    arcs = []
    for a, b in zip(angles[:-1], angles[1:]):
        mid = (a + b) / 2
        if mask.covers(Point(center + radius * np.array([np.cos(mid), np.sin(mid)]))):
            arcs.append((center, radius, a, b))
    return Aperture(np.asarray(lines).reshape(-1, 2, 2), tuple(arcs), bounds)


def disjoint_union(apertures):
    """Combine supports with disjoint interiors. The caller supplies the partition."""
    apertures = tuple(apertures)
    if not apertures:
        raise ValueError("A union requires at least one aperture")
    limits = np.stack([a.bounds for a in apertures])
    return Aperture(np.concatenate([a.lines for a in apertures]),
                    tuple(arc for a in apertures for arc in a.arcs),
                    np.stack((limits[:, 0].min(0), limits[:, 1].max(0))))


def _boundary_mass(mean, whitening, points, tangent):
    axes = whitening.transpose(-1, -2)
    z = (points - mean[:, None, :]) @ axes
    dz = tangent @ axes
    r2 = z.square().sum(dim=-1)
    small = r2 < 1e-5
    safe = torch.where(small, 1., r2)
    series = .5 + r2 * (-.125 + r2 * (1 / 48 - r2 / 384))
    kernel = torch.where(small, series, -torch.expm1(-safe / 2) / safe)
    cross = z[..., 0] * dz[..., 1] - z[..., 1] * dz[..., 0]
    return ((kernel * cross).sum(dim=-1) / (2 * pi)).clamp(0, 1)


def gaussian_stencil(mean, whitening, apertures, *, sigma_max=None, order=16, max_step_um=8.,
                     halo_sigmas=9., max_pair_nodes=262_144, recompute=False, dtype=torch.float64):
    """Sparse aperture × atom weights, with optional per-atom conservative Gaussian halo.

    Whitening maps physical offsets to unit covariance and has positive determinant.
    The caller supplies the true maximum SD per atom when pruning. A 9 SD halo
    omits at most exp(-81/2) of any one atom's unit mass outside that halo.
    """
    if order < 1 or max_step_um <= 0 or max_pair_nodes < 1 or (sigma_max is not None and halo_sigmas <= 0):
        raise ValueError("Invalid boundary quadrature parameters")
    apertures = tuple(apertures)
    center = mean.detach().cpu().numpy()
    sd = None if sigma_max is None else sigma_max.detach().cpu().numpy()
    tree = cKDTree(center) if sd is not None and len(center) else None
    buffer, sizes, rows, cols, values = {}, {}, [], [], []
    mean, whitening = mean.to(dtype), whitening.to(dtype)

    def flush(nodes):
        ids, indices, xy, delta = zip(*buffer.pop(nodes))
        row = torch.as_tensor(np.concatenate(ids), device=mean.device)
        col = torch.as_tensor(np.concatenate(indices), device=mean.device)
        pair_to_aperture = torch.as_tensor(
            np.repeat(np.arange(len(ids)), [len(i) for i in indices]), device=mean.device
        )
        points = mean.new_tensor(np.stack(xy))
        weights = mean.new_tensor(np.stack(delta))
        if len(ids) == 1:
            points, weights = points[0], weights[0]
        else:
            points, weights = points[pair_to_aperture], weights[pair_to_aperture]
        args = mean[col], whitening[col], points, weights
        mass = checkpoint(_boundary_mass, *args, use_reentrant=False) if recompute else _boundary_mass(*args)
        rows.append(row)
        cols.append(col)
        values.append(mass.flatten())
        sizes.pop(nodes)

    for row, aperture in enumerate(apertures):
        lo, hi = aperture.bounds
        if tree is None:
            indices = np.arange(len(center), dtype=np.int64)
        else:
            radius = np.linalg.norm(hi - lo) / 2 + halo_sigmas * sd.max()
            indices = np.asarray(tree.query_ball_point((lo + hi) / 2, radius, return_sorted=True), dtype=np.int64)
            distance = np.maximum(np.maximum(lo - center[indices], center[indices] - hi), 0)
            indices = indices[np.linalg.norm(distance, axis=1) <= halo_sigmas * sd[indices]]
        if not len(indices):
            continue
        points, delta = aperture.quadrature(order, max_step_um)
        n = len(points)
        if n == 0:
            continue
        cap = max(1, max_pair_nodes // n)
        for offset in range(0, len(indices), cap):
            chunk = indices[offset:offset + cap]
            if sizes.get(n, 0) + len(chunk) > cap:
                flush(n)
            buffer.setdefault(n, []).append((np.full(len(chunk), row), chunk, points, delta))
            sizes[n] = sizes.get(n, 0) + len(chunk)
    for n in tuple(buffer):
        flush(n)
    indices = torch.stack((torch.cat(rows), torch.cat(cols))) if rows else torch.empty(
        (2, 0), dtype=torch.long, device=mean.device
    )
    mass = torch.cat(values) if values else mean.flatten()[:0]
    return torch.sparse_coo_tensor(indices, mass, (len(apertures), len(mean))).coalesce()
