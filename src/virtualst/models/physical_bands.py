"""MOSAIC physical bands, protected slide levels, and H&E cell niches.

Assumptions & Choices
---------------------
| Item | Choice |
| --- | --- |
| Mesh | Areas in µm². Explicit undirected contacts or symmetric union of 4-NN. |
| Conductance | Shared boundary / distance, or geometric mean area / distance². Apply an optical Gaussian with caller-specified sigma in feature units. |
| Diffusion | FP64; exact through 4,000 nodes in auto mode, otherwise sparse Chebyshev with a 1e-13 spectral tail tolerance. |
| P3 fit | Caller fixes the panel, filtering, normalization, and target transform (log1p(CP10k) for P3). No internal rescaling. Equal spots by default, as in v4_metrics. |
| Ridge CV | Hold out whole source patients. Equal patient and slide weights, weighted within-slide MSE, a shared positive L2 penalty over the band heads, and no intercept. |
| Masks | Unit-square-to-µm affine and row-major [H,W,D] tokens. Area intersections; circles use 128-segment polygons and a lone radius uses a 1.5x outer radius. |
| Niche | Fixed origin geometry and state under fragmentation. FP64 weighted SVD, with an intercept in the assembled nuisance design. |
| Controls | Caller fixes distance bins and discrete strata. Seed 2026. Rewire preserves directed degree and replaces original edges at most once. Default weight exp(-distance / outer bin edge). |
| Evaluation | Area-weighted PCC and amplitude ratio on a single slide. Default octave cutoffs 32/64/128/256/512 µm. Domain means use truth only in the offline oracle. |
"""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.special import ive
import torch
from torch import Tensor

from ..server.geometry_warp import as_affine, polygon_token_areas


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)


def _fp64(value, device):
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def _matrix(value, rows, device):
    value = _fp64(value, device)
    if value.ndim != 2 or value.shape[0] != rows or not value.shape[1] or not value.isfinite().all():
        raise ValueError("Expected a finite [nodes, channels] matrix")
    return value


def _weights(value, rows, device, *, strict=False):
    weight = torch.ones(rows, dtype=torch.float64, device=device) if value is None else _fp64(value, device)
    if (weight.shape != (rows,) or not weight.isfinite().all() or (weight < 0).any()
            or not weight.sum().isfinite() or weight.sum() <= 0 or (strict and (weight == 0).any())):
        raise ValueError("Expected one finite nonnegative weight per node and positive total weight")
    return weight


def _center(values, weights):
    normalized = weights / weights.sum()
    centered = values - (normalized[:, None] * values).sum(0)
    return centered - (normalized[:, None] * centered).sum(0)


def _widths(widths_um, minimum=1):
    widths = tuple(float(width) for width in widths_um)
    if (len(widths) < minimum or not all(math.isfinite(x) and x >= 0 for x in widths)
            or any(a >= b for a, b in zip(widths, widths[1:]))):
        raise ValueError("Widths must be finite, nonnegative and strictly increasing")
    return widths


class PhysicalBandOperator:
    """Fixed undirected mesh and heat semigroup on FP64 node densities.

    The sparse matrices expose L (physical coordinates), L_sym (Euclidean
    coordinates), and C (conductance). Gradients can flow through input fields.
    """

    def __init__(self, coords_um, areas, optical_features=None, *, sigma_opt=None,
                 edges=None, shared_boundary_um=None, k=4, max_radius_um=None,
                 method="auto", exact_max_nodes=4000):
        points = np.asarray(_numpy(coords_um), dtype=np.float64)
        if points.ndim != 2 or not len(points) or not points.shape[1] or not np.isfinite(points).all():
            raise ValueError("Expected finite, nonempty [nodes, coordinates] in µm")
        self.n = len(points)
        device = next((value.device for value in (areas, coords_um, optical_features)
                       if isinstance(value, Tensor)), torch.device("cpu"))
        self.areas = _weights(areas, self.n, device, strict=True).detach().clone()
        if method not in ("auto", "exact", "chebyshev") or exact_max_nodes < 1:
            raise ValueError("Choose auto, exact, or chebyshev and a positive exact cutoff")
        self.method = ("exact" if self.n <= exact_max_nodes else "chebyshev") if method == "auto" else method
        if max_radius_um is not None and (not math.isfinite(max_radius_um) or max_radius_um <= 0):
            raise ValueError("max_radius_um must be finite and positive")

        if edges is None:
            if not isinstance(k, int) or k < 1 or shared_boundary_um is not None:
                raise ValueError("Use positive k or supply explicit contacts with shared boundaries")
            _, neighbors = cKDTree(points).query(points, k=min(k + 1, self.n))
            endpoints = np.column_stack((np.repeat(np.arange(self.n), min(k + 1, self.n)), neighbors.ravel()))
            endpoints = endpoints[endpoints[:, 0] != endpoints[:, 1]]
            endpoints = np.unique(np.sort(endpoints, axis=1), axis=0)
        else:
            endpoints = _numpy(edges)
            if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in "iu"
                    or np.any(endpoints < 0) or np.any(endpoints >= self.n)):
                raise ValueError("edges must be integer [edge, 2] indices into the mesh")
            endpoints = np.sort(endpoints, axis=1)
            if len(np.unique(endpoints, axis=0)) != len(endpoints) or np.any(endpoints[:, 0] == endpoints[:, 1]):
                raise ValueError("Supply unique undirected edges between distinct nodes")
        i, j = endpoints.T
        distance = np.linalg.norm(points[i] - points[j], axis=1)
        keep = np.ones(len(i), dtype=bool) if max_radius_um is None else distance <= max_radius_um
        if (distance[keep] <= 0).any():
            raise ValueError("Adjacent mesh centers must have positive separation")
        area = _numpy(self.areas)
        i, j, distance = i[keep], j[keep], distance[keep]
        scale = np.sqrt(area[i]) * np.sqrt(area[j])
        if shared_boundary_um is None:
            conductance = scale / np.square(distance)
        else:
            boundary = np.asarray(_numpy(shared_boundary_um), dtype=np.float64)
            if boundary.shape != keep.shape or not np.isfinite(boundary).all() or (boundary < 0).any():
                raise ValueError("Supply one finite nonnegative boundary length per edge")
            conductance = boundary[keep] / distance
        if optical_features is not None:
            optical = _matrix(optical_features, self.n, "cpu").detach().numpy()
            if sigma_opt is None or not math.isfinite(sigma_opt) or sigma_opt <= 0:
                raise ValueError("Optical features require a positive finite sigma_opt")
            chunk_size = max(1, 2**20 // max(1, optical.shape[1]))
            for start in range(0, len(i), chunk_size):
                block = slice(start, start + chunk_size)
                diff = (optical[i[block]] - optical[j[block]]) / sigma_opt
                conductance[block] *= np.exp(-0.5 * np.einsum("ij,ij->i", diff, diff))
        if not np.isfinite(conductance).all():
            raise ValueError("Mesh conductances must be finite")

        self._i, self._j, self._c = i, j, conductance
        self._degree = (np.bincount(i, conductance, minlength=self.n)
                        + np.bincount(j, conductance, minlength=self.n)) / area
        self._bound = 2.0 * self._degree.max()  # Similarity preserves the Gershgorin bound on L.
        if not np.isfinite(self._bound):
            raise ValueError("Mesh Laplacian must have finite spectral radius")
        self._symmetric = self._csr(-conductance / scale, -conductance / scale, self._degree)
        components, labels = connected_components(self._symmetric, directed=False)
        self._components = None
        if components > 1:
            index = torch.as_tensor(labels, dtype=torch.long, device=device)
            totals = _fp64(np.bincount(labels, area, minlength=components), device)
            self._components = index, totals
        self._sqrt_area = self.areas.sqrt()[:, None]
        self._spectrum = None
        self._sparse = None

    def _csr(self, forward, reverse, diagonal=None):
        row, col = np.r_[self._i, self._j], np.r_[self._j, self._i]
        data = np.r_[forward, reverse]
        if diagonal is not None:
            row, col, data = np.r_[row, np.arange(self.n)], np.r_[col, np.arange(self.n)], np.r_[data, diagonal]
        result = csr_matrix((data, (row, col)), shape=(self.n, self.n))
        result.eliminate_zeros()
        return result

    def _torch_csr(self, matrix):
        device = self.areas.device
        return torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr, device=device),
                                       torch.as_tensor(matrix.indices, device=device),
                                       torch.as_tensor(matrix.data, device=device), size=matrix.shape)

    @property
    def C(self):
        return self._torch_csr(self._csr(self._c, self._c))

    @property
    def L(self):
        area = _numpy(self.areas)
        return self._torch_csr(self._csr(-self._c / area[self._i], -self._c / area[self._j], self._degree))

    @property
    def L_sym(self):
        return self._torch_csr(self._symmetric)

    def _chebyshev_coefficients(self, widths):
        # For X = I - 2 L_sym / bound, exp(-t L_sym) = exp(-a) exp(a X).
        a = 0.25 * self._bound * np.square(widths)
        if not np.isfinite(a).all():
            raise ValueError("Diffusion times must be finite")

        def degree(scale):
            if scale == 0:
                return 0
            # The Bessel tail is the two-sided Skellam tail. Bound it by
            # exp(a*(cosh(t)-1) - m*t) per side, at t = asinh(m/a).
            m = max(1, math.ceil(8 * math.sqrt(scale) + 32))
            while True:
                magnitude = math.hypot(scale, m)
                log_bound = m * (m / (magnitude + scale) - math.asinh(m / scale))
                if log_bound < math.log(0.5e-13):
                    return m - 1
                m *= 2

        coefficients = [ive(np.arange(degree(scale) + 1), scale) for scale in a]
        table = np.zeros((max(map(len, coefficients)), len(widths)))
        for column, series in enumerate(coefficients):
            table[:len(series), column] = series
        table[1:] *= 2
        return table

    def _center_components(self, values):
        if self._components is None:
            return _center(values, self.areas)
        index, totals = self._components
        weights = (self.areas / totals[index])[:, None]
        for _ in range(2):
            means = values.new_zeros((len(totals), values.shape[1])).index_add(0, index, weights * values)
            values = values - means[index]
        return values

    def _heat_fields(self, values, widths, *, restore_dc=True):
        device = self.areas.device
        if self._bound == 0 or widths[-1] == 0:
            return [values if restore_dc else values * 0] * len(widths)
        centered = self._center_components(values)
        fields = [[] for _ in widths]
        if self.method == "exact":
            if self._spectrum is None:
                self._spectrum = torch.linalg.eigh(_fp64(self._symmetric.toarray(), device))
            eigenvalues, basis = self._spectrum
            times = 0.5 * _fp64(widths, device).square()
            if not times.isfinite().all():
                raise ValueError("Diffusion times must be finite")
            factors = (-times[:, None] * eigenvalues.clamp_min(0)).exp()
        else:
            coefficients = self._chebyshev_coefficients(widths)
            if self._sparse is None and (device.type != "cpu" or values.requires_grad):
                self._sparse = self.L_sym

        for block in centered.split(32, dim=1):
            initial = block * self._sqrt_area
            if self.method == "exact":
                spectral = basis.T @ initial
                smoothed = [basis @ (factor[:, None] * spectral) for factor in factors]
            else:
                smoothed = self._chebyshev(initial, coefficients)
            for output, current in zip(fields, smoothed):
                output.append(current / self._sqrt_area)
        dc = values - centered if restore_dc else 0.0
        identity = values if restore_dc else centered
        return [identity if width == 0 else self._center_components(torch.cat(blocks, dim=1)) + dc
                for width, blocks in zip(widths, fields)]

    def _chebyshev(self, initial, coefficients):
        def scaled(field):
            if field.device.type == "cpu" and not field.requires_grad:
                laplacian = torch.from_numpy(self._symmetric @ field.detach().numpy())
            else:
                laplacian = torch.sparse.mm(self._sparse, field)
            return field - (2.0 / self._bound) * laplacian

        previous = initial
        outputs = [float(coefficient) * initial for coefficient in coefficients[0]]
        if len(coefficients) == 1:
            return outputs
        current = scaled(initial)
        for order, row in enumerate(coefficients[1:], 1):
            outputs = [value.add(current, alpha=float(coefficient)) if coefficient else value
                       for value, coefficient in zip(outputs, row)]
            if order < len(coefficients) - 1:
                previous, current = current, 2 * scaled(current) - previous
        return outputs

    def _values(self, values):
        values = _fp64(values, self.areas.device)
        vector = values.ndim == 1
        return _matrix(values[:, None] if vector else values, self.n, self.areas.device), vector

    def smooth(self, values, width_um):
        """Apply exp(-width_um² L / 2) to [nodes] or [nodes, channels]."""
        values, vector = self._values(values)
        result, = self._heat_fields(values, _widths((width_um,)))
        return result[:, 0] if vector else result

    def apply(self, values, widths_um):
        """Return [band, node, channel] (or [band, node]) heat differences."""
        values, vector = self._values(values)
        smoothed = self._heat_fields(values, _widths(widths_um, 2), restore_dc=False)
        bands = torch.stack([self._center_components(a - b) for a, b in zip(smoothed, smoothed[1:])])
        return bands[..., 0] if vector else bands


class ProtectedSpotLevel:
    """Keep the frozen slide level outside the graph and residual fit."""

    def __init__(self, evaluation_weights=None):
        self.evaluation_weights = evaluation_weights

    def project(self, field):
        field = torch.as_tensor(field, dtype=torch.float64)
        field = _matrix(field, len(field), field.device)
        weights = _weights(self.evaluation_weights, len(field), field.device)
        return _center(field, weights)

    def predict(self, level, band_fields):
        """Combine a frozen [genes] level and [bands, spots, genes] fields."""
        band_fields = (torch.stack(band_fields) if isinstance(band_fields, (tuple, list))
                       else torch.as_tensor(band_fields))
        bands = band_fields.double()
        level = _fp64(level, bands.device).detach()
        if bands.ndim != 3 or level.shape != (bands.shape[2],) or not level.isfinite().all():
            raise ValueError("Expected a [genes] level and [bands, spots, genes] fields")
        return level + self.project(bands.sum(0))


@dataclass(frozen=True)
class SpotResidualSlide:
    """Source-only record with H&E features and a fixed-scale RNA target."""

    patient: str
    operator: PhysicalBandOperator
    features: Tensor
    target: Tensor
    evaluation_weights: Tensor | None = None


@dataclass(frozen=True)
class MultibandSpotResidual:
    widths_um: tuple[float, ...]
    coefficients: Tensor  # [bands, H&E channels, genes]
    penalty: float
    cv_mse: dict[float, float]

    def predict(self, operator, features, level, evaluation_weights=None):
        """Inference reads only the frozen level and lawful H&E inputs."""
        features = _matrix(features, operator.n, operator.areas.device)
        coefficients = self.coefficients.to(features.device)
        fields = [operator.apply(features @ coef, (a, b))[0]
                  for coef, a, b in zip(coefficients, self.widths_um, self.widths_um[1:])]
        return ProtectedSpotLevel(evaluation_weights).predict(level, fields)


def _ridge_solver(design, target):
    # The dual system handles full-width optical features without a D × D Gram.
    dual = design.shape[1] > design.shape[0]
    gram = design @ design.T if dual else design.T @ design
    eigenvalues, basis = torch.linalg.eigh(gram)
    rhs = target if dual else design.T @ target
    projected = basis.T @ rhs
    eigenvalues = eigenvalues.clamp_min(0)

    def solve(penalty):
        solution = basis @ (projected / (eigenvalues[:, None] + penalty))
        return design.T @ solution if dual else solution

    return solve


def fit_multiband_spot_residual(source_slides, widths_um, *, penalties=(0.01, 0.1, 1.0)):
    """Fit joint band-specific ridge heads using leave-one-source-patient-out CV.

    The same evaluation projector is used for the design and target. It
    annihilates every frozen constant level, so its values are immaterial to
    the training objective. Fit-side inputs share a feature and gene schema.
    """
    widths = _widths(widths_um, 2)
    penalties = tuple(sorted(set(float(p) for p in penalties)))
    if not penalties or not all(math.isfinite(p) and p > 0 for p in penalties):
        raise ValueError("Supply positive finite ridge penalties")
    slides = tuple(source_slides)
    groups = defaultdict(list)
    if len({slide.patient for slide in slides}) < 2 or any(not slide.patient for slide in slides):
        raise ValueError("CV requires at least two identified source patients")
    device = slides[0].operator.areas.device
    with torch.no_grad():
        for slide in slides:
            graph = slide.operator
            features = _matrix(slide.features, graph.n, graph.areas.device)
            target = _matrix(slide.target, graph.n, graph.areas.device)
            weight = _weights(slide.evaluation_weights, graph.n, graph.areas.device)
            bands = graph.apply(features, widths)
            design = _center(bands.transpose(0, 1).reshape(graph.n, -1), weight)
            root = (weight / weight.sum()).sqrt()[:, None]
            groups[slide.patient].append(((design * root).to(device), (_center(target, weight) * root).to(device)))

        patients = [(torch.cat([entry[0] for entry in group]) / math.sqrt(len(group)),
                     torch.cat([entry[1] for entry in group]) / math.sqrt(len(group)))
                    for group in groups.values()]

        def fit(train):
            scale = math.sqrt(len(train))
            return _ridge_solver(torch.cat([part[0] for part in train]) / scale,
                                 torch.cat([part[1] for part in train]) / scale)

        errors = dict.fromkeys(penalties, 0.0)
        for index, (x_val, y_val) in enumerate(patients):
            solve = fit(patients[:index] + patients[index + 1:])
            for penalty in penalties:
                errors[penalty] += float((x_val @ solve(penalty) - y_val).square().sum()) / (
                    len(patients) * y_val.shape[1])
        penalty = min(errors, key=errors.get)
        coefficients = fit(patients)(penalty).reshape(len(widths) - 1, -1, target.shape[1])
    return MultibandSpotResidual(widths, coefficients, penalty, errors)


def _cell_regions(centers, radii_or_masks):
    from shapely.geometry import Point, Polygon

    # A pair of nested polygons can include holes via Shapely geometries.
    for center, cell in zip(centers, radii_or_masks, strict=True):
        if np.isscalar(cell) or (isinstance(cell, Tensor) and cell.ndim == 0):
            radius = float(cell)
            cell = (radius, 1.5 * radius)
        inner, outer = cell
        if np.isscalar(inner) or (isinstance(inner, Tensor) and inner.ndim == 0):
            inner, outer = float(inner), float(outer)
            if not (math.isfinite(outer) and 0 < inner < outer):
                raise ValueError("Each cell needs positive increasing inner and outer radii")
            point = Point(center)
            inner, outer = point.buffer(inner, quad_segs=32), point.buffer(outer, quad_segs=32)
        else:
            inner, outer = [p if hasattr(p, "geom_type") else Polygon(_numpy(p)) for p in cell]
        if not (inner.is_valid and outer.is_valid and inner.area > 0 and outer.area > inner.area
                and outer.covers(inner)):
            raise ValueError("Supply valid nested nuclear and outer cell masks")
        yield inner, outer


def pool_native_tokens_to_cell_masks(token_map_2d, tile_affine_um, cell_centroids_um, cell_radii_or_masks_um):
    """Pool [H,W,D] tokens over nuclear and perinuclear regions, in physical µm.

    Pass one nucleus radius, a pair of radii, or two nested physical polygons
    (vertex arrays or Shapely masks) per cell. The affine maps the unit tile
    to µm and may rotate, reflect, or shear it. Return [cells, 2D+4] with
    nuclear and ring features, nuclear/outer area and nuclear/outer compactness.
    Optical channels are divided by the full region area. For masks crossing
    tiles, sum the optical contributions from the nonoverlapping tiles.
    """
    tokens = torch.as_tensor(token_map_2d)
    if tokens.ndim == 2:
        tokens = tokens[..., None]
    if tokens.ndim != 3 or tokens.shape[0] != tokens.shape[1] or not tokens.isfinite().all():
        raise ValueError("Expected a finite square [H,W,D] native token map")
    affine = _numpy(tile_affine_um)
    if affine.shape == (2, 3):
        affine = np.vstack((affine, [0, 0, 1]))
    affine = as_affine(affine)
    centers = _numpy(cell_centroids_um)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Expected cell centroids [cells, 2] in µm")
    overlaps, geometry = [], []
    cells = _numpy(cell_radii_or_masks_um) if isinstance(cell_radii_or_masks_um, Tensor) else cell_radii_or_masks_um
    for nucleus, outer in _cell_regions(centers, cells):
        core = polygon_token_areas(nucleus, affine, tokens.shape[0])
        ring_geometry = outer.difference(nucleus)
        ring = polygon_token_areas(ring_geometry, affine, tokens.shape[0])
        overlaps.append(np.stack((core / nucleus.area, ring / ring_geometry.area)))
        geometry.append([nucleus.area, outer.area, 4 * math.pi * nucleus.area / nucleus.length**2,
                         4 * math.pi * outer.area / outer.length**2])
    stencil = _fp64(np.asarray(overlaps).reshape(len(centers), 2, tokens.shape[0]**2), tokens.device)
    optical = stencil @ tokens.double().flatten(0, 1)
    return torch.cat((optical.flatten(1), _fp64(geometry, tokens.device).reshape(-1, 4)), dim=1)


def _origins(origin_id, rows, device):
    origins = torch.arange(rows, device=device) if origin_id is None else torch.as_tensor(origin_id, device=device)
    if origins.shape != (rows,) or (origins.is_floating_point() and not origins.isfinite().all()):
        raise ValueError("Expected one finite origin ID per cell")
    return origins


def _edge_data(edges, rows, device):
    src, dst, kernel = (torch.as_tensor(item, device=device) for item in edges)
    if (src.ndim != 1 or src.shape != dst.shape or src.shape != kernel.shape
            or src.dtype not in (torch.int32, torch.int64) or dst.dtype not in (torch.int32, torch.int64)
            or ((src < 0) | (src >= rows) | (dst < 0) | (dst >= rows)).any()
            or not kernel.isfinite().all() or (kernel < 0).any()):
        raise ValueError("Expected aligned sender, receiver and nonnegative kernel edge vectors")
    return src.long(), dst.long(), kernel.double()


def _strata(rows, *labels):
    columns = [_numpy(label) for label in labels if label is not None]
    if any(label.shape != (rows,) for label in columns):
        raise ValueError("Supply one discrete stratum label per cell")
    return list(zip(*(column.tolist() for column in columns))) if columns else [()] * rows


def local_constrained_rewire(coords_um, edges, sender_states, areas, *, distance_bins_um,
                             origin_id=None, compartment=None, degree_strata=None,
                             decay_length_um=None, weight_function=None, seed=2026):
    """Return rewired (sender, receiver, K) COO vectors and control diagnostics.

    Distance bins have implicit lower edge zero and inclusive upper edges.
    Each receiver slot retains its physical bin and sender stratum. Swapped
    slots also share receiver strata, so sender-side mixing counts are fixed.
    The optional weight function accepts (sender, receiver, distance_um) tensors
    and must use the same kernel as the input graph. Exposure RMS is relative
    to the original area-weighted exposure RMS. Acceptance is the fraction of
    inspected slots for which a feasible swap partner was found.
    """
    states = torch.as_tensor(sender_states, dtype=torch.float64)
    n, device = len(states), states.device
    states = _matrix(states, n, device)
    area = _weights(areas, n, device, strict=True)
    src, dst, old_weight = _edge_data(edges, n, device)
    origin = _numpy(_origins(origin_id, n, device))
    points = np.asarray(_numpy(coords_um), dtype=np.float64)
    bins = np.asarray(_widths(distance_bins_um))
    if points.shape != (n, 2) or not np.isfinite(points).all() or bins[0] <= 0:
        raise ValueError("Expected [cells, 2] coordinates and positive distance cutoffs in µm")
    decay = bins[-1] if decay_length_um is None else decay_length_um
    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("decay_length_um must be finite and positive")
    strata = _strata(n, compartment, degree_strata)
    senders, receivers = src.cpu().tolist(), dst.cpu().tolist()
    original = set(zip(senders, receivers))
    if len(original) != len(src) or any(origin[s] == origin[d] for s, d in original):
        raise ValueError("The input rewire graph must contain unique edges across origins")

    replaced, attempts, swaps = _swap_local_edges(points, senders, receivers, original, origin, strata, bins, seed)
    new_src = src.new_tensor(senders)
    new_weight = old_weight.clone()
    if swaps:
        changed = torch.as_tensor(replaced, device=device)
        s, d = new_src[changed], dst[changed]
        new_dist = _fp64(_edge_distance(points, s.cpu().tolist(), d.cpu().tolist()), device)
        new_weight[changed] = ((-new_dist / decay).exp() if weight_function is None
                               else _fp64(weight_function(s, d, new_dist), device))
    result = new_src, dst, new_weight
    old = CellMaskNiche.exposure(states, area, (src, dst, old_weight), origin_id=origin_id)
    new = CellMaskNiche.exposure(states, area, result, origin_id=origin_id)
    receiver_root = area.sqrt()[:, None]
    original_rms = torch.linalg.vector_norm(receiver_root * old)
    change = torch.linalg.vector_norm(receiver_root * (new - old))
    relative = float(change / original_rms) if original_rms > 0 else (math.inf if change > 0 else 0.0)
    drift = int((torch.bincount(src, minlength=n) - torch.bincount(new_src, minlength=n)).abs().sum())
    return result, dict(rewire_changed_fraction=2 * swaps / max(len(src), 1),
                        acceptance_rate=swaps / max(attempts, 1), delta_exposure_rms=relative,
                        degree_l1_drift=drift)


def _edge_distance(points, source, destination):
    return np.linalg.norm(points[source] - points[destination], axis=1)


def _swap_local_edges(points, senders, receivers, original, origin, strata, bins, seed):
    slot_buckets = np.searchsorted(bins, _edge_distance(points, senders, receivers)).tolist()
    if any(bucket == len(bins) for bucket in slot_buckets):
        raise ValueError("Distance bins must cover the original edges")

    # Index feasible alternate senders by receiver, physical bin and stratum.
    # Original edges are excluded so replacements cannot undo earlier swaps.
    candidates = defaultdict(set)
    a, b = cKDTree(points).query_pairs(bins[-1], output_type="ndarray").T
    buckets = np.searchsorted(bins, _edge_distance(points, a, b))
    for s, d, bucket in zip(a.tolist(), b.tolist(), buckets.tolist()):
        if origin[s] == origin[d] or bucket >= len(bins):
            continue
        if (s, d) not in original:
            candidates[d, bucket, strata[s]].add(s)
        if (d, s) not in original:
            candidates[s, bucket, strata[d]].add(d)
    outgoing = defaultdict(set)
    for slot, (s, d) in enumerate(zip(senders, receivers)):
        outgoing[s, strata[d]].add(slot)

    rng = np.random.default_rng(seed)
    occupied = set()
    replaced = np.zeros(len(senders), dtype=bool)
    attempts = swaps = 0
    for slot in rng.permutation(len(senders)).tolist():
        if replaced[slot]:
            continue
        s, d, bucket = senders[slot], receivers[slot], slot_buckets[slot]
        attempts += 1
        feasible = []
        for sender in candidates.get((d, bucket, strata[s]), ()):
            if (sender, d) in occupied:
                continue
            for partner in outgoing.get((sender, strata[d]), ()):
                receiver = receivers[partner]
                partner_bucket = slot_buckets[partner]
                if ((s, receiver) not in occupied
                        and s in candidates.get((receiver, partner_bucket, strata[sender]), ())):
                    feasible.append(partner)
        if not feasible:
            continue
        partner = feasible[int(rng.integers(len(feasible)))]
        sender, receiver = senders[partner], receivers[partner]
        occupied.update(((sender, d), (s, receiver)))
        outgoing[s, strata[d]].remove(slot)
        outgoing[sender, strata[receiver]].remove(partner)
        senders[slot], senders[partner] = sender, s
        replaced[[slot, partner]] = True
        swaps += 1
    return replaced, attempts, swaps


def stratified_sender_permutation(sender_states, area_strata, density_strata, compartment=None, *,
                                  origin_id=None, seed=2026):
    """Shuffle sender states within fixed strata while the receiver graph stays fixed.

    With fragments, exchange whole origin states and require a common state and
    stratum for each origin. Supply H&E-derived discrete strata before shuffling.
    """
    states = torch.as_tensor(sender_states)
    strata = _strata(len(states), area_strata, density_strata, compartment)
    origins = _numpy(_origins(origin_id, len(states), states.device)).tolist()
    representatives, groups = {}, defaultdict(list)
    for index, (origin, stratum) in enumerate(zip(origins, strata)):
        if origin not in representatives:
            representatives[origin] = index
            groups[stratum].append(index)
        elif stratum != strata[representatives[origin]]:
            raise ValueError("Fragments must inherit their origin stratum")
    row = torch.as_tensor([representatives[origin] for origin in origins], dtype=torch.long, device=states.device)
    if len(representatives) != len(states) and not torch.equal(states, states[row]):
        raise ValueError("Fragments must inherit their origin sender state")
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(states))
    for group in groups.values():
        permutation[group] = rng.permutation(group)
    return states[torch.as_tensor(permutation, device=states.device)[row]]


class CellMaskNiche:
    """Origin-aware intensive exposures and exact H&E nuisance projection."""

    pool_native_tokens_to_cell_masks = staticmethod(pool_native_tokens_to_cell_masks)

    local_constrained_rewire = staticmethod(local_constrained_rewire)
    stratified_sender_permutation = staticmethod(stratified_sender_permutation)

    @staticmethod
    def exposure(sender_states, areas, edges, *, origin_id=None, sender_projection=None):
        """Integrate K[receiver,sender] * sender area * projected sender state.

        Sender fragments share their origin's state and edge kernel. Receiver
        fragments inherit the same incoming origin kernel and readout, so their
        area-integrated exposure equals that of the unsplit receiver.
        """
        states = torch.as_tensor(sender_states, dtype=torch.float64)
        states = _matrix(states, len(states), states.device)
        area = _weights(areas, len(states), states.device, strict=True)
        origins = _origins(origin_id, len(states), states.device)
        src, dst, kernel = _edge_data(edges, len(states), states.device)
        live = origins[src] != origins[dst]
        src, dst, kernel = src[live], dst[live], kernel[live]
        if sender_projection is not None:
            states = states @ _matrix(sender_projection, states.shape[1], states.device)
        messages = (kernel * area[src])[:, None] * states[src]
        return torch.zeros_like(states).index_add(0, dst, messages)

    @staticmethod
    def orthogonalize(exposure, confounders, areas):
        """Apply I - N(Nᵀ W N)^+ Nᵀ W via a column-scaled FP64 SVD."""
        exposure = torch.as_tensor(exposure, dtype=torch.float64)
        exposure = _matrix(exposure, len(exposure), exposure.device)
        nuisances = _matrix(confounders, len(exposure), exposure.device)
        root = _weights(areas, len(exposure), exposure.device, strict=True).sqrt()[:, None]
        weighted = root * nuisances
        norms = torch.linalg.vector_norm(weighted, dim=0)
        weighted = weighted / torch.where(norms > 0, norms, 1.0)
        basis, singular, _ = torch.linalg.svd(weighted, full_matrices=False)
        if not singular.numel():
            return exposure
        basis = basis[:, singular > singular[0] * max(weighted.shape) * torch.finfo(torch.float64).eps]
        residual = root * exposure
        for _ in range(2):
            residual = residual - basis @ (basis.T @ residual)
        return residual / root

    @classmethod
    def encode(cls, optical_features, areas, edges, *, nuclear_density, compartment=None,
               origin_id=None, sender_projection=None):
        """Residualize exposure on own optics, origin area, density, compartment and degree."""
        optical = torch.as_tensor(optical_features, dtype=torch.float64)
        area = _weights(areas, len(optical), optical.device, strict=True)
        _, label = torch.unique(_origins(origin_id, len(optical), optical.device), return_inverse=True)
        origin_area = torch.zeros_like(area).index_add(0, label, area)[label]
        density = _fp64(nuclear_density, optical.device)
        if density.shape != area.shape:
            raise ValueError("Expected one H&E nuclear density per cell")
        states = optical if sender_projection is None else optical @ _fp64(sender_projection, optical.device)
        ones = torch.ones_like(area[:, None])
        joint = cls.exposure(torch.cat((states, ones), dim=1), area, edges, origin_id=label)
        columns = [ones, optical, origin_area[:, None], density[:, None], joint[:, -1:]]
        if compartment is not None:
            _, labels = torch.unique(_origins(compartment, len(optical), optical.device), return_inverse=True)
            columns.append(torch.nn.functional.one_hot(labels).double())
        return cls.orthogonalize(joint[:, :-1], torch.cat(columns, dim=1), area)


class OctaveScaleEvaluator:
    """Octave-inspired evaluation with physical graph heat bands on one section.

    `global` measures the full spatial field. `global_dc` gives slide means
    and per-gene squared bias. A constant DC field has no spatial correlation.
    Band names mark smoothing widths in µm. Their responses overlap.
    """

    def __init__(self, coords_um, areas, optical_features=None, *,
                 cutoffs_um=(32., 64., 128., 256., 512.), **graph_options):
        self.operator = PhysicalBandOperator(coords_um, areas, optical_features, **graph_options)
        self.cutoffs_um = _widths(cutoffs_um)
        if self.cutoffs_um[0] <= 0:
            raise ValueError("Evaluation cutoffs must be positive")

    def _decompose(self, matrix):
        graph = self.operator
        widths = (0., *self.cutoffs_um)
        heat = graph._heat_fields(matrix, widths)
        parts = {f"{a:g}-{b:g}um": _center(lo - hi, graph.areas)
                 for a, b, lo, hi in zip(widths, widths[1:], heat, heat[1:])}
        parts[f"{widths[-1]:g}+um"] = _center(heat[-1], graph.areas)
        return parts

    def domain_oracle(self, truth, domains):
        """Assign each node its domain's area-weighted measured mean, offline."""
        graph = self.operator
        truth = _matrix(truth, graph.n, graph.areas.device)
        domain_ids = _origins(domains, graph.n, truth.device)
        ids, index = torch.unique(domain_ids, return_inverse=True)
        mass = graph.areas.new_zeros(len(ids)).index_add(0, index, graph.areas)
        total = truth.new_zeros((len(ids), truth.shape[1])).index_add(0, index, graph.areas[:, None] * truth)
        return (total / mass[:, None])[index]

    def evaluate(self, prediction, truth, *, domains=None):
        """Score corresponding [nodes, genes] matrices on the same fixed graph.

        Returns `prediction` and, with domain labels, `domain_oracle`. Band
        PCC follows v4_metrics' zero convention for constant fields (including
        numerical zeros). Undefined amplitude ratios are NaN.
        """
        graph = self.operator
        truth = _matrix(truth, graph.n, graph.areas.device)
        prediction = _matrix(prediction, graph.n, graph.areas.device)
        if prediction.shape != truth.shape:
            raise ValueError("Prediction and truth must share the same gene panel")
        arms = {"prediction": prediction}
        if domains is not None:
            arms["domain_oracle"] = self.domain_oracle(truth, domains)
        weight = (graph.areas / graph.areas.sum())[:, None]

        def mean(field):
            return (weight * field).sum(0)

        def spread(field):
            return mean(field.square()).sqrt()

        def compare(pred, target, pred_floor, truth_floor):
            pred, target = _center(pred, graph.areas), _center(target, graph.areas)
            px, py = spread(pred), spread(target)
            valid = (px > pred_floor) & (py > truth_floor)
            denom = torch.where(valid, px * py, 1)
            pcc = torch.where(valid, (mean(pred * target) / denom).clamp(-1, 1), 0)
            measured = py > truth_floor
            amplitude = torch.where(measured, px / torch.where(measured, py, 1), torch.nan)
            return dict(pcc=pcc, amplitude_ratio=amplitude)

        output = {arm: defaultdict(lambda: defaultdict(list)) for arm in arms}
        # Keep the working set bounded by the gene block, including all bands.
        for start in range(0, truth.shape[1], 32):
            block = slice(start, start + 32)
            target = truth[:, block]
            target_parts = self._decompose(target)
            target_parts["global"] = target
            truth_floor = 1e-12 * spread(target)
            for arm, prediction in arms.items():
                pred = prediction[:, block]
                pred_parts = self._decompose(pred)
                pred_parts["global"] = pred
                pred_floor = 1e-12 * spread(pred)
                for band, values in target_parts.items():
                    for key, stat in compare(pred_parts[band], values, pred_floor, truth_floor).items():
                        output[arm][band][key].append(stat)
                pred_mean, true_mean = mean(pred), mean(target)
                output[arm]["global_dc"]["prediction_mean"].append(pred_mean)
                output[arm]["global_dc"]["truth_mean"].append(true_mean)
                output[arm]["global_dc"]["bias_mse"].append((pred_mean - true_mean).square())
        return {arm: {band: {key: torch.cat(blocks) for key, blocks in score.items()}
                      for band, score in bands.items()} for arm, bands in output.items()}
