"""H&E-only bilateral spatial fields with separate macro and detail readouts.

Assumptions & Choices
---------------------
Item                  | Choice
----------------------|-------------------------------------------------------
Graph                 | Per-slide Euclidean kNN, optional physical cutoff.
Morphology bandwidth  | Median neighbor feature distance by default, with a
                      | narrow band for mostly identical neighbors.
                      | Default diagonal affinity is 0.5.
Fit boundary          | Caller supplies source slides, graph features, panels
                      | and target transform. Feature scaling uses source
                      | spot statistics and is saved with the fitted weights.
Fit weighting         | Equal per spot by default. Optional slide weights
                      | fix each slide's total share; donor IDs split each
                      | donor's equal share across its slides. All spot weights
                      | sum to the source spot count for the ridge penalties.
Macro centering       | Within-slide H&E centering by default; the intercept
                      | learns the source expression baseline.
Regularization        | L2 per scale, with additional low-scale shrinkage
                      | inversely proportional to standardized feature energy.
E3 support            | Caller passes external descriptors and explicit
                      | seen-panel indices (-1 for unseen) for calibration.
Protected root        | Total and composition corrections are calibrated on
                      | source slides; fixed anchors can normalize E3 queries.
"""

import math
from collections import Counter
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .alpha_balanced_field import _anchor_indices, _gene_scores


def build_bilateral_morphology_kernel(
    coords: Tensor, features: Tensor, k: int = 6, max_radius: float | None = None,
    sigma_feat: float | None = None, self_weight: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Return sparse COO operators K and K² for one slide, on features.device.

    The spatial tree is discrete. Gaussian affinities and both operators'
    stored values remain differentiable with respect to morphology features.
    """
    from scipy.spatial import cKDTree

    if (coords.ndim != 2 or features.ndim != 2 or coords.size(0) != features.size(0)
            or min(coords.shape) == 0 or features.size(1) == 0 or k < 0):
        raise ValueError("Expected nonempty coords [N,S], features [N,D] and k >= 0")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("Morphology features must be finite floating-point values")
    if not math.isfinite(self_weight) or self_weight <= 0:
        raise ValueError("self_weight must be finite and positive")
    if max_radius is not None and (not math.isfinite(max_radius) or max_radius < 0):
        raise ValueError("max_radius must be finite and nonnegative")
    if sigma_feat is not None and (not math.isfinite(sigma_feat) or sigma_feat <= 0):
        raise ValueError("sigma_feat must be finite and positive")

    n = features.size(0)
    k = min(k, n - 1)
    rows = torch.arange(n, device=features.device)
    if k == 0:
        identity = torch.sparse_coo_tensor(
            torch.stack((rows, rows)), features.new_ones(n), (n, n), is_coalesced=True,
        )
        return identity, identity

    points = coords.detach().to(device="cpu", dtype=torch.float64).numpy()
    distances, neighbors = cKDTree(points).query(points, k=k + 1)
    # Use a common CPU ranking when spatial distances tie at the kNN cutoff.
    neighbors = torch.from_numpy(neighbors)
    tree_rows = torch.arange(n, device="cpu")
    distances = torch.from_numpy(distances).masked_fill(neighbors == tree_rows[:, None], torch.inf)
    distances, slots = distances.topk(k, dim=1, largest=False)
    neighbors = neighbors.gather(1, slots).to(device=features.device, dtype=torch.long)
    keep = (torch.ones_like(neighbors, dtype=torch.bool) if max_radius is None
            else (distances <= max_radius).to(features.device))

    # Bound feature gathering even for slides with wide optical embeddings.
    chunk_size = max(1, 2**20 // (k * features.size(1)))
    metric = features if features.dtype in (torch.float32, torch.float64) else features.float()
    distance2 = torch.cat([
        (metric[neighbor] - metric[row, None]).square().sum(-1)
        for row, neighbor in zip(rows.split(chunk_size), neighbors.split(chunk_size))
    ])
    if sigma_feat is None:
        retained = distance2.detach()[keep]
        positive = retained[retained > 0]
        if not positive.numel():
            sigma2 = distance2.new_tensor(1.)
        else:
            sigma2 = torch.where((retained == 0).sum() * 2 >= retained.numel(),
                                 0.01 * positive.median(), retained.median())
    else:
        sigma2 = distance2.new_tensor(sigma_feat).square()
    scaled_distance = distance2 / sigma2.clamp_min(torch.finfo(distance2.dtype).tiny)
    affinity = (-0.5 * scaled_distance).exp().masked_fill(~keep, 0.)
    values = torch.cat((affinity.new_full((n, 1), self_weight), affinity), dim=1)
    values = values / values.sum(1, keepdim=True)
    neighbors = torch.cat((rows[:, None], neighbors), dim=1)

    def operator(columns, weight):
        row = rows[:, None].expand_as(columns)
        live = weight != 0
        return torch.sparse_coo_tensor(
            torch.stack((row[live], columns[live])), weight[live].to(features.dtype), (n, n),
        ).coalesce()

    kernel = operator(neighbors, values)
    # Compose the sparse rows through their intermediate destinations.
    # COO coalescing sums duplicate paths and preserves derivatives of values.
    destinations = neighbors[neighbors].flatten(1)
    two_hop = (values[..., None] * values[neighbors]).flatten(1)
    return kernel, operator(destinations, two_hop)


def build_physical_bilateral_kernel(
    coords: Tensor,
    features: Tensor,
    *,
    sigma_phys: float = 250.0,
    max_radius: float = 450.0,
    max_k: int = 18,
    min_k: int = 6,
    sigma_feat: float | None = None,
    self_weight: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Return row-stochastic sparse COO operators K and K^2 for one slide.

    Assumptions & Choices
    ---------------------
    Item                  | Choice
    ----------------------|---------------------------------------------------
    Coordinate scale      | Micrometers for median spacing of 20 to 500.
                          | Zero median spacing uses the configured scale.
    Spatial ties          | Keep the CPU tree's order among returned ties.
    Morphology bandwidth  | Detached median over retained squared distances.
                          | Use 1% of the positive median when at least half
                          | are zero, and 1 when all retained distances are zero.
    """
    from scipy.spatial import cKDTree

    if (coords.ndim != 2 or features.ndim != 2 or coords.size(0) != features.size(0)
            or min(coords.shape) == 0 or features.size(1) == 0 or max_k < 0 or min_k < 0):
        raise ValueError("Expected nonempty coords [N,S], features [N,D] and nonnegative neighbor counts")
    if not torch.isfinite(coords).all():
        raise ValueError("Coordinates must be finite")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("Morphology features must be finite floating-point values")
    if not math.isfinite(sigma_phys) or sigma_phys <= 0:
        raise ValueError("sigma_phys must be finite and positive")
    if not math.isfinite(max_radius) or max_radius < 0:
        raise ValueError("max_radius must be finite and nonnegative")
    if not math.isfinite(self_weight) or self_weight <= 0:
        raise ValueError("self_weight must be finite and positive")
    if sigma_feat is not None and (not math.isfinite(sigma_feat) or sigma_feat <= 0):
        raise ValueError("sigma_feat must be finite and positive")

    n = features.size(0)
    k = min(max_k, n - 1)
    rows = torch.arange(n, device=features.device)
    if k == 0:
        identity = torch.sparse_coo_tensor(
            torch.stack((rows, rows)), features.new_ones(n), (n, n), is_coalesced=True,
        )
        return identity, identity

    points = coords.detach().to(device="cpu", dtype=torch.float64).numpy()
    distances, neighbors = cKDTree(points).query(points, k=k + 1)
    neighbors = torch.from_numpy(neighbors)
    tree_rows = torch.arange(n, device="cpu")
    distances = torch.from_numpy(distances).masked_fill(neighbors == tree_rows[:, None], torch.inf)
    slots = distances.argsort(dim=1, stable=True)[:, :k]
    distances = distances.gather(1, slots)
    neighbors = neighbors.gather(1, slots).to(device=features.device, dtype=torch.long)

    d_nn = float(distances[:, 0].median())
    eff_sigma, eff_radius = sigma_phys, max_radius
    if d_nn > 0 and not 20.0 <= d_nn <= 500.0:
        eff_sigma, eff_radius = 1.25 * d_nn, 2.25 * d_nn
    keep = distances <= eff_radius
    nearest = torch.arange(k, device="cpu") < min(min_k, k)
    keep = keep | (~keep.any(dim=1, keepdim=True) & nearest)
    w_spatial = (-0.5 * (distances / eff_sigma).square()).exp().masked_fill(~keep, 0.)
    keep = keep.to(features.device)

    # Bound feature gathering even for slides with wide optical embeddings.
    chunk_size = max(1, 2**20 // (k * features.size(1)))
    metric = features if features.dtype in (torch.float32, torch.float64) else features.float()
    metric = metric - metric.mean(0, keepdim=True)
    distance2 = torch.cat([
        (metric[neighbor] - metric[row, None]).square().sum(-1)
        for row, neighbor in zip(rows.split(chunk_size), neighbors.split(chunk_size))
    ])
    if sigma_feat is None:
        retained = distance2.detach()[keep]
        positive = retained[retained > 0]
        if not positive.numel():
            sigma2 = distance2.new_tensor(1.)
        else:
            sigma2 = torch.where((retained == 0).sum() * 2 >= retained.numel(),
                                 0.01 * positive.median(), retained.median())
    else:
        sigma2 = distance2.new_tensor(sigma_feat).square()
    scaled_distance = distance2 / sigma2.clamp_min(torch.finfo(distance2.dtype).tiny)
    w_morph = (-0.5 * scaled_distance).exp()
    w_nb = (w_spatial.to(w_morph) * w_morph).masked_fill(~keep, 0.)
    values = torch.cat((w_nb.new_full((n, 1), self_weight), w_nb), dim=1)
    values = values / values.sum(1, keepdim=True)
    neighbors = torch.cat((rows[:, None], neighbors), dim=1)

    def operator(columns, weight):
        row = rows[:, None].expand_as(columns)
        live = weight != 0
        return torch.sparse_coo_tensor(
            torch.stack((row[live], columns[live])), weight[live].to(features.dtype), (n, n),
        ).coalesce()

    # Compose all two-hop paths with COO coalescing to preserve value gradients.
    kernel = operator(neighbors, values)
    destinations = neighbors[neighbors].flatten(1)
    two_hop = (values[..., None] * values[neighbors]).flatten(1)
    return kernel, operator(destinations, two_hop)


def _smooth(kernel: Tensor, values: Tensor) -> Tensor:
    return torch.mm(kernel.to(device=values.device, dtype=values.dtype), values)


def _ridge(x: Tensor, y: Tensor, penalty: float | Tensor, descriptors: Tensor | None,
           descriptor_penalty: float | None = None) -> Tensor:
    """Fit XW or XWU^T; supports Kronecker or separable dual-factor bilinear ridge."""
    gram = x.mT @ x
    cross = x.mT @ y
    if descriptors is None:
        gram.diagonal().add_(penalty)
        return torch.linalg.solve(gram, cross)
    if descriptor_penalty is not None:
        gram.diagonal().add_(penalty)
        u_gram = descriptors.mT @ descriptors
        u_gram.diagonal().add_(descriptor_penalty)
        # Separable (X^T X + lam_x I)^{-1} X^T Y U (U^T U + lam_u I)^{-1} preserves subtle gene programs.
        left = torch.linalg.solve(gram, cross @ descriptors)
        return torch.linalg.solve(u_gram, left.mT).mT
    x_values, x_vectors = torch.linalg.eigh(gram)
    g_values, g_vectors = torch.linalg.eigh(descriptors.mT @ descriptors)
    scale = x_values.clamp_min(0)[:, None] * g_values.clamp_min(0)[None, :] + penalty
    modes = x_vectors.mT @ cross @ descriptors @ g_vectors
    return x_vectors @ (modes / scale) @ g_vectors.mT


class BilateralMultiscaleGeneField(nn.Module):
    """Separate low/detail maps with either fixed panels or descriptor queries."""

    def __init__(self, feature_dim: int, n_genes: int | None = None, *,
                 descriptor_dim: int | None = None, beta_detail: float = 1.0,
                 slide_center_low: bool = True, adaptive_low_shrinkage: float = 1.0,
                 seen_residual: bool = False):
        super().__init__()
        output_dim = n_genes if descriptor_dim is None else descriptor_dim
        if (output_dim is None or output_dim <= 0 or feature_dim <= 0
                or (seen_residual and (n_genes is None or n_genes <= 0 or descriptor_dim is None))
                or not math.isfinite(beta_detail) or not math.isfinite(adaptive_low_shrinkage)
                or adaptive_low_shrinkage < 0):
            raise ValueError("Expected valid feature and output dimensions and finite scale coefficients")
        self.descriptor_dim = descriptor_dim
        self.beta_detail = beta_detail
        self.slide_center_low = slide_center_low
        self.adaptive_low_shrinkage = adaptive_low_shrinkage
        self.low = nn.Linear(feature_dim, output_dim)
        self.high = nn.Linear(feature_dim, output_dim, bias=False)
        self.low_residual = nn.Linear(feature_dim, n_genes) if seen_residual else None
        self.high_residual = nn.Linear(feature_dim, n_genes, bias=False) if seen_residual else None
        if seen_residual:
            nn.init.zeros_(self.low_residual.weight)
            nn.init.zeros_(self.low_residual.bias)
            nn.init.zeros_(self.high_residual.weight)
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_scale", torch.ones(feature_dim))

    def _split(self, features: Tensor, kernel2: Tensor, mean: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
        standardized = (features - mean) / scale
        macro = _smooth(kernel2, standardized)
        detail = standardized - macro
        if self.slide_center_low:
            macro = macro - macro.mean(0, keepdim=True)
        return macro, detail

    def forward(self, features: Tensor, kernel2: Tensor, gene_descriptors: Tensor | None = None,
                *, seen_gene_index: Tensor | None = None) -> Tensor:
        """Predict one slide; residual panel indices map queries to fitted columns."""
        if (self.descriptor_dim is None) != (gene_descriptors is None):
            raise ValueError("Supply gene_descriptors for a descriptor-coupled field")
        macro, detail = self._split(features, kernel2, self.feature_mean, self.feature_scale)
        low, high = self.low(macro), self.high(detail)
        if gene_descriptors is not None:
            gene_descriptors = gene_descriptors.to(low.device)
            low, high = _gene_scores(low, gene_descriptors), _gene_scores(high, gene_descriptors)
        if seen_gene_index is not None:
            if (self.low_residual is None or seen_gene_index.shape != (low.size(-1),)
                    or seen_gene_index.dtype != torch.long or (seen_gene_index < -1).any()
                    or (seen_gene_index >= self.low_residual.out_features).any()):
                raise ValueError("seen_gene_index must map each query to a fitted residual or -1")
            seen_gene_index = seen_gene_index.to(low.device)
            columns = seen_gene_index.clamp_min(0)
            low = low + torch.where(seen_gene_index >= 0, self.low_residual(macro)[:, columns], 0.)
            high = high + torch.where(seen_gene_index >= 0, self.high_residual(detail)[:, columns], 0.)
        return low + self.beta_detail * high

    @torch.no_grad()
    def fit_ridge(self, slides, *, gene_descriptors: Tensor | None = None,
                  ridge_low: float = 1.0, ridge_high: float = 1.0,
                  ridge_residual: float = 10.0,
                  descriptor_ridge: float | None = None,
                  slide_weights: Sequence[float] | None = None,
                  slide_donors: Sequence[object] | None = None):
        """Fit source (features, targets, K²) slide triples in place and return self.

        Slide weights are relative slide totals. Alternatively, supply one
        hashable donor ID per slide to give each donor the same total weight.
        """
        if (self.descriptor_dim is None) != (gene_descriptors is None):
            raise ValueError("Supply source gene_descriptors for a descriptor-coupled fit")
        if any(not math.isfinite(value) or value <= 0 for value in (ridge_low, ridge_high, ridge_residual)):
            raise ValueError("Ridge penalties must be finite and positive")
        if descriptor_ridge is not None and (not math.isfinite(descriptor_ridge) or descriptor_ridge <= 0):
            raise ValueError("descriptor_ridge must be finite and positive")
        slides = tuple(slides)
        if not slides:
            raise ValueError("At least one source slide is required")
        if slide_weights is not None and slide_donors is not None:
            raise ValueError("Supply either slide_weights or slide_donors")
        device = slides[0][0].device
        descriptors = None if gene_descriptors is None else gene_descriptors.to(device=device, dtype=torch.float64)
        if descriptors is not None and (descriptors.ndim != 2 or descriptors.size(1) != self.descriptor_dim
                                        or descriptors.size(0) == 0 or not torch.isfinite(descriptors).all()):
            raise ValueError("Expected finite source descriptors [G, descriptor_dim]")
        target_dim = self.low.out_features if descriptors is None else descriptors.size(0)
        if self.low_residual is not None and target_dim != self.low_residual.out_features:
            raise ValueError("Source panel must match the calibrated residual panel")
        for x, y, kernel2 in slides:
            if (x.ndim != 2 or x.size(0) == 0 or x.size(1) != self.low.in_features
                    or y.shape != (x.size(0), target_dim) or kernel2.shape != (x.size(0), x.size(0))
                    or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
                raise ValueError("Expected aligned finite source features, targets and a square slide operator")
        features = torch.cat([x.double() for x, _, _ in slides])
        if slide_donors is not None:
            if len(slide_donors) != len(slides):
                raise ValueError("Supply one donor ID per source slide")
            slides_by_donor = Counter(slide_donors)
            slide_weights = [1 / slides_by_donor[donor] for donor in slide_donors]
        spot_weight = None
        if slide_weights is not None:
            totals = torch.as_tensor(slide_weights, dtype=features.dtype, device=features.device)
            if totals.shape != (len(slides),) or not (totals.isfinite() & (totals > 0)).all():
                raise ValueError("Supply one finite positive weight per source slide")
            sizes = torch.tensor([x.size(0) for x, _, _ in slides], device=features.device)
            relative = totals / totals.max()
            per_spot = relative / relative.sum() * features.size(0) / sizes
            spot_weight = per_spot.repeat_interleave(sizes, output_size=features.size(0))[:, None]
            if (spot_weight == 0).any():
                raise ValueError("Normalized spot weights must be positive in FP64")
            weight_sum = spot_weight.sum()
            sqrt_weight = spot_weight.sqrt()

        def mean_over_spots(values):
            if spot_weight is None:
                return values.mean(0)
            return (spot_weight * values).sum(0) / weight_sum

        if spot_weight is None:
            mean, scale = features.mean(0), features.std(0, correction=0)
        else:
            # Subtract a reference so a constant feature has exactly zero variance.
            deviation = features - features[0]
            mean_offset = mean_over_spots(deviation)
            mean = features[0] + mean_offset
            scale = mean_over_spots(deviation.sub_(mean_offset).square_()).sqrt()
            del deviation
        scale = torch.where(scale > 0, scale, 1.)
        macro, detail, y_low, y_high = [], [], [], []
        for x, y, kernel2 in slides:
            low, high = self._split(x.double(), kernel2, mean, scale)
            y = y.to(device=device, dtype=torch.float64)
            smooth_y = _smooth(kernel2, y)
            macro.append(low)
            detail.append(high)
            y_low.append(smooth_y)
            y_high.append(y - smooth_y)
        macro, detail, y_low, y_high = map(torch.cat, (macro, detail, y_low, y_high))
        variance = (macro.var(0, correction=0) if spot_weight is None
                    else mean_over_spots((macro - mean_over_spots(macro)).square()))
        energy = variance.mean()
        low_penalty = ridge_low * (1 + self.adaptive_low_shrinkage / energy.clamp_min(1e-6))

        def fit_scale(x, y, layer, penalty, u=None, u_penalty=None):
            x_center = mean_over_spots(x) if layer.bias is not None else x.new_zeros(x.size(1))
            y_center = mean_over_spots(y) if layer.bias is not None else y.new_zeros(y.size(1))
            x_centered, y_centered = x - x_center, y - y_center
            x_fit, y_fit = (x_centered, y_centered) if spot_weight is None else (
                x_centered * sqrt_weight, y_centered * sqrt_weight,
            )
            weight = _ridge(x_fit, y_fit, penalty, u, descriptor_penalty=u_penalty)
            prediction = x_centered @ weight
            bias = None
            if layer.bias is not None:
                if u is None:
                    offset = y_center
                elif u_penalty is not None:
                    u_gram = u.mT @ u
                    u_gram.diagonal().add_(u_penalty)
                    offset = torch.linalg.solve(u_gram, u.mT @ y_center)
                else:
                    offset = _ridge(x.new_ones((1, 1)), y_center[None], penalty / x.size(0), u).squeeze(0)
                bias = offset - x_center @ weight
                prediction = prediction + offset
            if u is not None:
                prediction = prediction @ u.mT
            return weight.mT, bias, y - prediction

        low = fit_scale(macro, y_low, self.low, low_penalty, descriptors, descriptor_ridge)
        high = fit_scale(detail, y_high, self.high, ridge_high, descriptors, descriptor_ridge)
        fitted = [(self.low, low), (self.high, high)]
        if self.low_residual is not None:
            fitted.extend([
                (self.low_residual, fit_scale(macro, low[2], self.low_residual, ridge_residual)),
                (self.high_residual, fit_scale(detail, high[2], self.high_residual, ridge_residual)),
            ])
        for layer, (weight, bias, _) in fitted:
            layer.weight.copy_(weight)
            if bias is not None:
                layer.bias.copy_(bias)
        self.feature_mean.copy_(mean)
        self.feature_scale.copy_(scale)
        return self


class ProtectedFineToCoarseRoot(nn.Module):
    """Correct a protected coarse root using an area-weighted fine summary."""

    def __init__(self, parent_dim: int, fine_dim: int, gene_dim: int, *, hidden_dim: int = 32):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(parent_dim + fine_dim, hidden_dim), nn.SiLU())
        self.amount = nn.Linear(hidden_dim, 1)
        self.composition = nn.Linear(hidden_dim, gene_dim)

    @staticmethod
    def aggregate_fine(phi: Tensor, child_area: Tensor, parent_id: Tensor, n_parents: int) -> Tensor:
        """Summarize packed optical phi(H_child,H_parent) with physical areas."""
        area = child_area.to(phi)
        mass = phi.new_zeros(n_parents).index_add(0, parent_id, area)
        if (not torch.isfinite(area).all() or (area <= 0).any() or (mass <= 0).any()):
            raise ValueError("Each parent must have positive finite child areas")
        return phi.new_zeros((n_parents, phi.size(1))).index_add(
            0, parent_id, phi * area[:, None],
        ) / mass[:, None]

    def forward(self, m0: Tensor, H_parent: Tensor, v_parent: Tensor,
                lambda_gate: float | Tensor = 0.0, *, anchor_mask: Tensor | None = None,
                gene_descriptors: Tensor | None = None) -> Tensor:
        """Correct total and composition, using fixed anchors when available.

        With descriptors, gene_dim is the molecular program dimension.
        Without descriptors, gene_dim is the size of the fixed output panel.
        """
        if lambda_gate == 0.0:
            return m0
        context = self.context(torch.cat((H_parent, v_parent), dim=-1))
        composition = self.composition(context)
        if gene_descriptors is not None:
            composition = _gene_scores(composition, gene_descriptors)
        if composition.shape != m0.shape:
            raise ValueError("Composition scores must match the protected root [P,G]")
        anchors = (slice(None) if anchor_mask is None
                   else _anchor_indices(anchor_mask, m0.size(1)))
        positive = m0 > 0
        log_base = torch.where(positive, m0.double(), 1.).log().masked_fill(~positive, -torch.inf)
        log_total = log_base[:, anchors].logsumexp(-1, keepdim=True)
        if not torch.isfinite(log_total).all() or (m0 < 0).any() or not torch.isfinite(m0).all():
            raise ValueError("The protected root must have finite nonnegative masses and positive anchor total")
        tilted = log_base + lambda_gate * composition.double()
        log_fraction = tilted - tilted[:, anchors].logsumexp(-1, keepdim=True)
        return (log_total + lambda_gate * self.amount(context).double() + log_fraction).exp().to(m0.dtype)
