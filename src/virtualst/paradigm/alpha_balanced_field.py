"""Conservative allocation on a fixed H&E partition (blueprint A1–A3).

Assumptions & Choices
---------------------
Item                 | Choice
---------------------|-------------------------------------------------------
Panel and support    | Caller supplies fixed anchor roles and Boolean support.
Parameterization     | Softplus root total; optional residual query and H&E prior.
Child budgets        | Area prior by default. Enable learned budgets only
                     | where source fine observations support their scale.
Seen-gene residual   | Caller maps query columns to a frozen learned panel.
                     | An omitted mapping implies panel order at full width.
Precision and gauge  | FP64 prices, budget-whitened contrasts, zero-sum prices,
                     | per-child relative residual tolerance 2e-12 for hard OT.
Row relaxation       | Hard OT by default. Interior gamma uses the KL dual
                     | gauge and a 2e-12 per-child relative residual tolerance.
Child program        | Keep the bias-free linear projection by default.
Adjoint              | Spectral tolerance relative to the unit categorical
                     | curvature bound and the observed whitened spectrum.
Local prior          | Caller supplies calibrated, scale-compatible H&E scores.
                     | Fixed unit weight by default; learned gate is opt-in.
Density prior        | Exponentiate the child gene mean clipped to +/-2 by default.
Temperature          | Source validation only. Mean full multinomial NLL per
                     | parent, summed across genes. First grid pair wins ties,
                     | iterating over temperatures before relaxations.
                     | v2.3 scales scores and effective area together. At
                     | zero each active sibling gets the same mass fraction.
Calibration masks    | Existing parent/gene support shapes take precedence.
                     | [P,C,1] explicitly identifies a child mask.
Root log-mass bounds | [-40, 40] in BalancedAllocationField. The historical
                     | ConservativeGeneAllocationField retains an FP32-safe
                     | upper limit of 88 for existing high-mass queries.
Protected roots      | Freeze the root heads. The caller freezes any shared
                     | feature encoder and reuses the protected partition.
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _whitened_contrasts(budget: Tensor) -> Tensor:
    """Return D^-1/2 times a Householder basis orthogonal to sqrt(q)."""
    children = budget.size(1)
    sqrt_budget = budget.sqrt()
    reflector = sqrt_budget.clone()
    reflector[:, -1] += 1
    eye = torch.eye(children, dtype=budget.dtype, device=budget.device)
    basis = eye[:, :-1] - (
        2 * reflector[..., None] * reflector[:, None, :-1]
        / reflector.square().sum(1)[:, None, None]
    )
    return basis / sqrt_budget[..., None]


def _row_covariance(probability: Tensor, mass: Tensor) -> Tensor:
    # The diagonal of diag(E[P]) - E[PP^T] equals the negative sum of
    # off-diagonals. Use that identity to retain rare edges in saturated rows.
    weighted = probability * mass[:, None].sqrt()
    hessian = -torch.bmm(weighted, weighted.mT)
    hessian.diagonal(dim1=-2, dim2=-1).zero_()
    return hessian - torch.diag_embed(hessian.sum(-1))


def _contrast_projected(probability: Tensor, mass: Tensor, contrasts: Tensor) -> Tensor:
    hessian = _row_covariance(probability, mass)
    projected = contrasts.mT @ hessian @ contrasts
    return (projected + projected.mT) * 0.5


def _contrast_spectrum(probability: Tensor, mass: Tensor, contrasts: Tensor) -> tuple[Tensor, Tensor]:
    return torch.linalg.eigh(_contrast_projected(probability, mass, contrasts))


def _solve_contrast_newton(probability: Tensor, mass: Tensor, contrasts: Tensor, rhs: Tensor, eps: float) -> Tensor:
    """Solve reduced whitened SPD system via fast batched Cholesky, falling back to eigh if singular."""
    sym = _contrast_projected(probability, mass, contrasts)
    rhs_proj = contrasts.mT @ rhs[..., None]
    chol, info = torch.linalg.cholesky_ex(sym)
    bad = info != 0
    if not bad.any():
        solved = torch.cholesky_solve(rhs_proj, chol)
        if torch.isfinite(solved).all():
            return _zero_sum((contrasts @ solved).squeeze(-1))
        bad = ~torch.isfinite(solved).all(dim=(-2, -1))
    # Fallback to exact spectral regularization only for singular / near-disconnected parents.
    out = contrasts.new_empty(rhs.shape)
    good = ~bad
    if good.any():
        solved_good = torch.cholesky_solve(rhs_proj[good], chol[good])
        out[good] = _zero_sum((contrasts[good] @ solved_good).squeeze(-1))
    eigenvalues, modes = torch.linalg.eigh(sym[bad])
    floor = eps * eigenvalues[:, -1:].clamp_min(1)
    inverse = eigenvalues.clamp_min(floor).reciprocal()
    out[bad] = _contrast_direction(contrasts[bad], modes, inverse, rhs[bad])
    return out


def _zero_sum(value: Tensor) -> Tensor:
    if value.size(1) == 2:
        half_difference = 0.5 * (value[:, :1] - value[:, 1:])
        return torch.cat((half_difference, -half_difference), dim=1)
    return value - value.mean(1, keepdim=True)


def _contrast_direction(contrasts: Tensor, eigenvectors: Tensor, inverse: Tensor, rhs: Tensor) -> Tensor:
    modes = contrasts @ eigenvectors
    scaled = (modes.mT @ rhs[..., None]).squeeze(-1) * inverse
    return _zero_sum((modes @ scaled[..., None]).squeeze(-1))


def _check_row_relaxation(row_relaxation: float) -> float:
    gamma = float(row_relaxation)
    if not 0 <= gamma <= 1:
        raise ValueError("row_relaxation must be in [0, 1]")
    return gamma


def _relaxed_direction(probability: Tensor, mass: Tensor, target: Tensor, penalty: float,
                       rhs: Tensor) -> tuple[Tensor, Tensor]:
    """Solve the SPD Hessian, retaining the constant mode analytically."""
    target_total = target.sum(1, keepdim=True)
    target_share = target / target_total
    mean_rhs = rhs.sum(1, keepdim=True) / target_total
    rhs = rhs - target * mean_rhs
    hessian = _row_covariance(probability, mass) + torch.diag_embed(target / penalty)
    # The centered solution is target-orthogonal. This rank-one term is zero
    # there and lifts the constant mode as gamma approaches one.
    hessian = hessian + target[..., None] * target_share[:, None]
    chol, info = torch.linalg.cholesky_ex(hessian)
    good = info == 0
    result = torch.empty_like(rhs)
    if good.any():
        result[good] = torch.cholesky_solve(rhs[good, :, None], chol[good]).squeeze(-1)
    if not good.all():
        eigenvalues, modes = torch.linalg.eigh(hessian[~good])
        floor = torch.finfo(hessian.dtype).eps * eigenvalues[:, -1:]
        rotated = modes.mT @ rhs[~good, :, None]
        result[~good] = (modes @ (rotated / eigenvalues.clamp_min(floor)[..., None])).squeeze(-1)
    result = result - (result * target_share).sum(1, keepdim=True)
    return result, penalty * mean_rhs


def _relative_row_error(row: Tensor, target: Tensor) -> Tensor:
    scale = torch.maximum(row, target).clamp_min(torch.finfo(row.dtype).tiny)
    return ((row - target).abs() / scale).amax(1)


def _solve_kl_prices(
    logits: Tensor, budget: Tensor, mass: Tensor, penalty: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Minimize the exact KL dual in units of the total anchor mass."""
    log_budget = budget.log()
    scores = logits - logits.amax(1, keepdim=True) + log_budget[..., None]
    score_partition = scores.logsumexp(1)
    initial_log_row = (scores - score_partition[:, None] + mass[:, None].log()).logsumexp(-1)
    price = -(penalty / (1 + penalty)) * (initial_log_row - log_budget)
    price = price + penalty * (log_budget - price / penalty).logsumexp(1, keepdim=True)
    safe = price.isfinite().all(1, keepdim=True) & ((-price / penalty).amax(1, keepdim=True) <= 60)
    price = torch.where(safe, price, 0.)
    tolerance = 2e-12

    for _ in range(128):
        log_probability = (scores + price[..., None]).log_softmax(1)
        probability = log_probability.exp()
        target = (log_budget - price / penalty).exp()
        row = (probability * mass[:, None]).sum(-1)
        residual = row - target
        error = _relative_row_error(row, target)
        done = error <= tolerance
        if done.all():
            return price, probability, target

        contrast, constant = _relaxed_direction(probability, mass, target, penalty, -residual)
        direction = contrast + constant
        slope = (residual * direction).sum(1)
        step = (~done).to(logits.dtype)
        for _ in range(64):
            delta = step[:, None] * direction
            trial_price = price + delta
            exponent = -trial_price / penalty
            safe = exponent.isfinite().all(1) & (exponent.amax(1) <= 60)
            exponent = torch.where(safe[:, None], exponent, 0.)
            trial_target = (log_budget + exponent).exp()
            shifted = log_probability + delta[..., None]
            trial_probability = shifted.softmax(1)
            trial_row = (trial_probability * mass[:, None]).sum(-1)
            trial_error = _relative_row_error(trial_row, trial_target)
            phi = ((scores + trial_price[..., None]).logsumexp(1) * mass).sum(1)
            phi = phi + penalty * (budget * exponent.expm1()).sum(1)

            # Evaluate Phi(trial) - Phi(current) without subtracting two nearly
            # equal potentials. Use local expm1 identities for small changes.
            small = delta.abs().amax(1) <= 0.5
            local_delta = torch.where(small[:, None], delta, 0.)
            local_partition = (probability * local_delta[..., None].expm1()).sum(1).log1p()
            partition_change = torch.where(small[:, None], local_partition, shifted.logsumexp(1))
            delta_exponent = -delta / penalty
            local = delta_exponent.abs() <= 0.5
            local_exponent = torch.where(local, delta_exponent, 0.)
            target_change = torch.where(local, target * local_exponent.expm1(), trial_target - target)
            change = (partition_change * mass).sum(1) + penalty * target_change.sum(1)
            improving = (residual.abs().amax(1) < 1e-9) & (trial_error < error)
            armijo = change <= 1e-4 * step * slope
            accepted = done | (safe & phi.isfinite() & (armijo | improving | (trial_error <= tolerance)))
            if accepted.all():
                price = trial_price
                break
            step = torch.where(accepted, step, step * 0.5)
        else:
            raise RuntimeError(f"KL price line search stalled; max row-relative residual {error.max().item():.3g}")
    raise RuntimeError(f"KL price solve did not converge; max row-relative residual {error.max().item():.3g}")


class BalancedChildPriceSolver(torch.autograd.Function):
    """Solve from raw logits [P,C,R], budgets [P,C], and masses [P,R].

    At gamma=1, prices use the original zero-sum gauge and are added to raw
    logits. At gamma<1, add both log normalized budgets and the returned prices.
    """

    @staticmethod
    def solve(logits_anchor: Tensor, tau: Tensor, m_anchor: Tensor, row_relaxation: float = 1.0) -> Tensor:
        """Return FP64 prices from raw anchor scores, child budgets and anchor masses."""
        return BalancedChildPriceSolver.apply(logits_anchor, tau, m_anchor, row_relaxation)

    @staticmethod
    def forward_packed(logits: Tensor, anchor_mass: Tensor, child_budget: Tensor,
                       parent_id: Tensor, child_ptr: Tensor | None = None,
                       row_relaxation: float = 1.0) -> Tensor:
        return solve_balanced_prices_packed(logits, anchor_mass, child_budget, parent_id, child_ptr,
                                           row_relaxation=row_relaxation)

    @staticmethod
    def forward(ctx, logits_anchor: Tensor, tau: Tensor, m_anchor: Tensor,
                row_relaxation: float = 1.0) -> Tensor:
        gamma = _check_row_relaxation(row_relaxation)
        if logits_anchor.ndim != 3 or min(logits_anchor.shape) == 0:
            raise ValueError("logits_anchor must have nonempty shape [P, C, R]")
        parents, children, anchors = logits_anchor.shape
        if tau.shape != (parents, children) or m_anchor.shape != (parents, anchors):
            raise ValueError("tau and m_anchor must match the parent, child and anchor axes")
        if any(not x.is_floating_point() for x in (logits_anchor, tau, m_anchor)):
            raise TypeError("Logits, budgets and masses must be floating point")
        if tau.device != logits_anchor.device or m_anchor.device != logits_anchor.device:
            raise ValueError("Logits, budgets and masses must share a device")

        logits, budget, mass = (x.to(torch.float64) for x in (logits_anchor, tau, m_anchor))
        if not all(torch.isfinite(x).all() for x in (logits, budget, mass)):
            raise ValueError("Logits, budgets and masses must be finite")
        if (budget <= 0).any() or (mass <= 0).any():
            raise ValueError("Budgets and anchor masses must be positive")
        total = mass.sum(-1, keepdim=True)
        budget_total = budget.sum(-1, keepdim=True)
        slack = max(1e-5, *(4 * torch.finfo(t.dtype).eps for t in (tau, m_anchor)))
        if (not torch.isfinite(total).all() or not torch.isfinite(budget_total).all()
                or ((budget_total - total).abs() > slack * total).any()):
            raise ValueError("Anchor and requested budget totals must be finite and agree")
        mass = mass / total
        budget = budget / budget_total
        if (budget == 0).any():
            raise ValueError("Normalized child budget underflows in FP64")

        ctx.input_dtypes = (logits_anchor.dtype, tau.dtype, m_anchor.dtype)
        ctx.gamma = gamma
        if gamma == 0 or (gamma < 1 and children == 1):
            ctx.save_for_backward(mass, budget)
            return logits.new_zeros(budget.shape)
        if gamma < 1:
            ctx.penalty = gamma / (1 - gamma)
            price, probability, target = _solve_kl_prices(logits, budget, mass, ctx.penalty)
            ctx.save_for_backward(probability, mass, budget, target, price, total, budget_total)
            return price

        if children == 1 or anchors == 1:
            ctx.save_for_backward(mass, budget, budget_total)
            # The one-anchor problem can be inverted exactly in log space.
            return (logits.new_zeros((parents, 1)) if children == 1
                    else _zero_sum(budget.log() - logits.squeeze(-1)))

        contrasts = _whitened_contrasts(budget)
        logits = logits - logits.amax(dim=1, keepdim=True)
        log_mass, log_budget = mass[:, None].log(), budget.log()
        start = log_budget - (logits + log_mass).logsumexp(dim=-1)
        price = _zero_sum(start)
        # The step cap and curvature floor keep the Newton direction usable
        # even when the initial softmax probabilities underflow.
        step_limit = 1.0 + (logits.amin(dim=(1, 2)).abs() + start.abs().amax(1))
        eps = torch.finfo(logits.dtype).eps
        tolerance = 2e-12

        for _ in range(128):
            log_probability = (logits + price[..., None]).log_softmax(dim=1)
            probability = log_probability.exp()
            row_log_ratio = (log_probability + log_mass).logsumexp(-1) - log_budget
            error = row_log_ratio.expm1().abs().amax(1)
            residual = (probability * mass[:, None]).sum(-1) - budget
            done = error <= tolerance
            if done.all():
                break

            # Finish tiny rows in log space once relative error dominates.
            # A projected absolute Newton residual can then amplify rounding
            # from the large rows along the tiny row's low-curvature direction.
            absolute_error = residual.abs().amax(1)
            local = (absolute_error < 1e-9) & (error > 128 * absolute_error) & ~done
            price = price - torch.where(local[:, None], _zero_sum(row_log_ratio), 0.)
            done = done | local
            if done.all():
                continue

            # Keep tiny-row residuals accurate when subtracting near-equal margins.
            residual = torch.where(row_log_ratio.abs() < 0.5, budget * row_log_ratio.expm1(), residual)
            displacement = _solve_contrast_newton(probability, mass, contrasts, -_zero_sum(residual), eps)
            divisor = (displacement.abs().amax(1) / step_limit).clamp_min(1)
            displacement = displacement / divisor[:, None]
            slope = (residual * displacement).sum(-1)
            step = torch.where(done, 0.0, 1.0).to(logits.dtype)

            for _ in range(64):
                delta = step[:, None] * displacement
                shifted = log_probability + delta[..., None]
                log_ratio = shifted.logsumexp(dim=1)
                # expm1/log1p retain the objective change for small steps.
                small = delta.abs().amax(1) <= 0.5
                small_delta = torch.where(small[:, None], delta, 0.0)
                small_ratio = (probability * small_delta[..., None].expm1()).sum(1).log1p()
                log_ratio = torch.where(small[:, None], small_ratio, log_ratio)
                change = (log_ratio * mass).sum(-1) - (budget * delta).sum(-1)
                trial_log_ratio = (shifted.log_softmax(1) + log_mass).logsumexp(-1) - log_budget
                trial_error = trial_log_ratio.expm1().abs().amax(1)
                # Near the optimum, dual changes can round to zero before
                # the row residual reaches the requested relative accuracy.
                improving = (absolute_error < 1e-9) & (trial_error < error)
                accepted = done | (trial_error <= tolerance) | improving | (change <= 1e-4 * step * slope)
                if accepted.all():
                    price = _zero_sum(price + step[:, None] * displacement)
                    break
                step = torch.where(accepted, step, step * 0.5)
            else:
                raise RuntimeError(f"A2 price line search stalled; max row-relative residual {error.max().item():.3g}")
        else:
            raise RuntimeError(f"A2 price solve did not converge; max row-relative residual {error.max().item():.3g}")

        ctx.save_for_backward(probability, mass, contrasts, budget, total, budget_total)
        return price

    @staticmethod
    def backward(ctx, grad_price: Tensor) -> tuple[Tensor | None, ...]:
        if len(ctx.saved_tensors) == 2:
            mass, budget = ctx.saved_tensors
            gradients = (torch.zeros_like(budget[..., None] * mass[:, None]),
                         torch.zeros_like(budget), torch.zeros_like(mass))
        elif ctx.gamma < 1:
            probability, mass, budget, target, price, total, budget_total = ctx.saved_tensors
            adjoint, constant = _relaxed_direction(probability, mass, target, ctx.penalty, grad_price)
            reference = adjoint.gather(1, probability.argmax(1))
            difference = adjoint[..., None] - reference[:, None]
            mean_difference = (probability * difference).sum(1)
            mean_adjoint = reference + mean_difference
            grad_logits = -mass[:, None] * probability * (difference - mean_difference[:, None])
            # log(b) enters the scores and the exponential row target. Apply
            # the prior normalization Jacobian to both contributions.
            grad_log_budget = grad_logits.sum(-1) + target * adjoint
            centered_budget = grad_log_budget - budget * grad_log_budget.sum(1, keepdim=True)
            target_delta = budget * (-price / ctx.penalty).expm1()
            centered_target = target_delta - budget * target_delta.sum(1, keepdim=True)
            grad_budget = (centered_budget + constant * centered_target) / (budget * budget_total)
            grad_mass = ((mean_adjoint * mass).sum(1, keepdim=True) - mean_adjoint) / total
            gradients = grad_logits, grad_budget, grad_mass
        elif len(ctx.saved_tensors) == 3:
            mass, budget, budget_total = ctx.saved_tensors
            if budget.size(1) == 1:
                gradients = (torch.zeros_like(budget[..., None] * mass[:, None]),
                             torch.zeros_like(budget), torch.zeros_like(mass))
            else:
                cotangent = _zero_sum(grad_price)
                gradients = (-cotangent[..., None], cotangent / (budget * budget_total), torch.zeros_like(mass))
        else:
            probability, mass, contrasts, budget, total, budget_total = ctx.saved_tensors
            eigenvalues, modes = _contrast_spectrum(probability, mass, contrasts)
            # At the target margins the whitened covariance is bounded by I.
            # Keep that reference for numerically disconnected components.
            floor = torch.finfo(mass.dtype).eps ** 0.5 * eigenvalues[:, -1:].clamp_min(1)
            inverse = (eigenvalues > floor) / eigenvalues.clamp_min(floor)
            adjoint = _contrast_direction(contrasts, modes, inverse, _zero_sum(grad_price))
            reference = adjoint.gather(1, probability.argmax(1))
            difference = adjoint[..., None] - reference[:, None]
            mean_difference = (probability * difference).sum(1)
            mean_adjoint = reference + mean_difference
            grad_logits = -mass[:, None] * probability * (difference - mean_difference[:, None])
            center = (adjoint * budget).sum(-1, keepdim=True)
            gradients = (grad_logits, (adjoint - center) / budget_total, (center - mean_adjoint) / total)
        result = tuple(value.to(dtype) for value, dtype in zip(gradients, ctx.input_dtypes))
        return (*result, None) if len(ctx.needs_input_grad) == 4 else result


def _packed_buckets(parent_id: Tensor, child_ptr: Tensor | None, parents: int, children: int):
    """Yield parent rows and child indices for each populated cardinality."""
    if parent_id.shape != (children,) or parent_id.dtype not in (torch.int32, torch.int64):
        raise ValueError("parent_id must be an integer vector of length N")
    if parents == 0 or (parent_id < 0).any() or (parent_id >= parents).any():
        raise ValueError("parent_id must index the P parent rows")
    counts = torch.bincount(parent_id, minlength=parents)
    if (counts == 0).any():
        raise ValueError("Each packed parent must contain at least one child")
    ptr = F.pad(counts.cumsum(0), (1, 0))
    if child_ptr is None:
        order = parent_id.argsort(stable=True)
    else:
        if (child_ptr.dtype not in (torch.int32, torch.int64)
                or not torch.equal(ptr, child_ptr)
                or (parent_id[1:] < parent_id[:-1]).any()):
            raise ValueError("child_ptr must index contiguous parent bags in parent order")
        order = torch.arange(children, device=parent_id.device)
    for count in counts.unique().tolist():
        rows = (counts == count).nonzero(as_tuple=True)[0]
        offsets = torch.arange(count, device=parent_id.device)
        yield rows, order[ptr[rows, None] + offsets]


def solve_balanced_prices_packed(logits: Tensor, anchor_mass: Tensor, child_budget: Tensor,
                                 parent_id: Tensor, child_ptr: Tensor | None = None,
                                 row_relaxation: float = 1.0) -> Tensor:
    """Solve packed [N,R] logits, [P,R] masses and [N] budgets into FP64 [N] prices.

    Child indices may be interleaved. Providing CSR child_ptr requires groups
    contiguous in parent order. Index metadata is moved to the logits device.
    The price gauge follows BalancedChildPriceSolver.solve.
    """
    if (logits.ndim != 2 or anchor_mass.ndim != 2 or anchor_mass.size(1) != logits.size(1)
            or child_budget.shape != (logits.size(0),)):
        raise ValueError("Expected logits [N,R], anchor_mass [P,R] and child_budget [N]")
    if anchor_mass.device != logits.device or child_budget.device != logits.device:
        raise ValueError("Logits, budgets and masses must share a device")
    parent_id = parent_id.to(logits.device)
    child_ptr = None if child_ptr is None else child_ptr.to(logits.device)
    packed_indices, prices = [], []
    for rows, indices in _packed_buckets(parent_id, child_ptr, anchor_mass.size(0), logits.size(0)):
        result = BalancedChildPriceSolver.solve(
            logits[indices], child_budget[indices], anchor_mass[rows], row_relaxation,
        )
        packed_indices.append(indices.flatten())
        prices.append(result.flatten())
    packed = torch.cat(prices)
    return torch.zeros_like(packed).index_copy(0, torch.cat(packed_indices), packed)


def _gene_scores(region: Tensor, descriptors: Tensor) -> Tensor:
    # Fixed-width contractions keep existing gene scores numerically stable
    # when the query expands, including across a matrix kernel's tile boundary.
    block_size = 64
    scores = []
    for block in descriptors.split(block_size):
        padded = F.pad(block, (0, 0, 0, block_size - block.size(0)))
        scores.append(F.linear(region, padded)[..., :block.size(0)])
    return torch.cat(scores, dim=-1)


class NonlinearGeneQueryScorer(nn.Module):
    """Joint SiLU score of optical and gene projections, evaluated gene by gene."""

    def __init__(self, program_dim: int, hidden_dim: int):
        super().__init__()
        self.region = nn.Linear(program_dim, hidden_dim)
        self.gene = nn.Linear(program_dim, hidden_dim, bias=False)
        self.readout = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, region: Tensor, descriptors: Tensor) -> Tensor:
        context = self.region(region).unsqueeze(-2)
        scores = []
        # Match the bilinear path's fixed-width query tiling across appends.
        for block in descriptors.split(64):
            genes = self.gene(F.pad(block, (0, 0, 0, 64 - block.size(0))))
            score = self.readout(F.silu(context + genes)).squeeze(-1)
            scores.append(score[..., :block.size(0)])
        return torch.cat(scores, dim=-1)


class ResidualGeneQueryScorer(nn.Module):
    """Unit bilinear skip plus a learned, initially 0.2-weighted Hadamard MLP."""

    def __init__(self, program_dim: int, hidden_dim: int, *, alpha_nl: float = 0.2,
                 canonicalize: bool = False):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3 * program_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.alpha_nl = nn.Parameter(torch.tensor(float(alpha_nl)))
        self.canonicalize = canonicalize

    def forward(self, region: Tensor, descriptors: Tensor, anchor_mask: Tensor | None = None) -> Tensor:
        """Score [*,C,D] optical programs against [G,D] gene descriptors.

        A supplied frozen anchor mask enables double-centering: first remove
        each gene's mean across siblings, then each child's mean over anchors.
        """
        if anchor_mask is None and self.canonicalize:
            raise ValueError("Canonicalization requires the frozen anchor_mask")
        anchors = None if anchor_mask is None else _anchor_indices(anchor_mask, descriptors.size(0))
        scores = []
        for block in descriptors.split(64):
            genes = F.pad(block, (0, 0, 0, 64 - block.size(0)))
            optical = region.unsqueeze(-2).expand(*region.shape[:-1], 64, region.size(-1))
            genes_expanded = genes.expand_as(optical)
            interactions = torch.cat((optical, genes_expanded, optical * genes_expanded), dim=-1)
            score = F.linear(region, genes) + self.alpha_nl * self.mlp(interactions).squeeze(-1)
            if anchors is not None:
                score = score - score.mT.contiguous().mean(-1).unsqueeze(-2)
            scores.append(score[..., :block.size(0)])
        result = torch.cat(scores, dim=-1)
        if anchors is not None:
            result = result - result.index_select(-1, anchors).mean(-1, keepdim=True)
        return result


def budget_kl_penalty(child_logits: Tensor, child_area: Tensor) -> Tensor:
    """Mean KL(area share || learned share), using the last axis for children."""
    if (child_logits.shape != child_area.shape or child_area.ndim == 0 or child_area.size(-1) == 0
            or not torch.isfinite(child_area).all() or (child_area <= 0).any()):
        raise ValueError("Child logits and positive finite areas must have matching nonempty child axes")
    log_area = child_area.double().log()
    log_partition = log_area.logsumexp(dim=-1, keepdim=True)
    prior = (log_area - log_partition).exp()
    offset = child_logits.double() - child_logits[..., :1].double()
    log_ratio = (log_area + offset).logsumexp(dim=-1, keepdim=True) - log_partition
    return (log_ratio - (prior * offset).sum(-1, keepdim=True)).mean().clamp_min(0)


def prior_child_area_from_logits(local_prior_logits: Tensor, *, clamp_range: float = 2.0) -> Tensor:
    """Convert coarse-trained optical logits [..., C, G] to child budget weights."""
    if (local_prior_logits.ndim < 2 or min(local_prior_logits.shape[-2:]) == 0
            or not local_prior_logits.is_floating_point() or not local_prior_logits.isfinite().all()):
        raise ValueError("Expected finite floating-point local prior logits with nonempty child and gene axes")
    if not math.isfinite(clamp_range) or clamp_range < 0:
        raise ValueError("clamp_range must be finite and nonnegative")
    limit = min(clamp_range, torch.finfo(local_prior_logits.dtype).max)
    area = local_prior_logits.mean(-1).clamp(-limit, limit).exp()
    if not (area.isfinite() & (area > 0)).all():
        raise ValueError("Child weights must be finite and positive in the input dtype")
    return area


def _anchor_indices(anchor_mask: Tensor, gene_count: int) -> Tensor:
    if anchor_mask.dtype != torch.bool or anchor_mask.shape != (gene_count,):
        raise ValueError("anchor_mask must be Boolean with shape [G]")
    anchors = anchor_mask.nonzero(as_tuple=True)[0]
    if anchors.numel() == 0:
        raise ValueError("At least one anchor gene is required")
    return anchors


def _anchor_prices(logits: Tensor, root_mass: Tensor, share: Tensor, anchors: Tensor,
                   support: Tensor, row_relaxation: float) -> tuple[Tensor, Tensor]:
    anchor_support = support.index_select(1, anchors)
    prices = logits.new_zeros(logits.shape[:2])
    priced = support & anchor_support.any(1, keepdim=True)
    if row_relaxation == 0:
        return prices, priced

    anchor_mass = root_mass.index_select(1, anchors).double()
    anchor_logits = logits.index_select(2, anchors)

    # Unsupported anchors consume their common shares first. The residual
    # budget is the common share times the sum of the supported anchor masses.
    patterns, groups = anchor_support.unique(dim=0, return_inverse=True)
    for group, pattern in enumerate(patterns):
        active = pattern.nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            continue
        rows = (groups == group).nonzero(as_tuple=True)[0]
        mass = anchor_mass.index_select(0, rows).index_select(1, active)
        scores = anchor_logits.index_select(0, rows).index_select(2, active)
        budget = share.index_select(0, rows) * mass.sum(1, keepdim=True)
        prices = prices.index_copy(0, rows, BalancedChildPriceSolver.solve(scores, budget, mass, row_relaxation))
    return prices, priced


def _scale_allocation_inputs(logits: Tensor, log_area: Tensor, temperature: float) -> tuple[Tensor, Tensor]:
    # Work in log space to apply clamp_min(1e-30).pow(temperature) to the area.
    return temperature * logits, temperature * log_area.clamp_min(math.log(1e-30))


@torch.no_grad()
def calibrate_allocation_temperature(
    counts: Tensor, root_mass: Tensor, logits: Tensor, child_area: Tensor, anchor_mask: Tensor, *,
    grid: Sequence[float] | None = None, parent_supported: Tensor | None = None,
) -> tuple[float, float]:
    """Select an inverse temperature using source-validation child counts only.

    Counts and logits are [P, C, G], root masses [P, G], and areas [P, C].
    Support [P], [P, 1], or [P, G] follows the allocation field: unsupported
    genes use the area share. The score is full multinomial NLL, summed over
    genes and averaged over parents. Grid order breaks ties. The legacy grid
    scales logits only and holds the child area fixed.
    """
    scales = (0., .1, .2, .3, .4, .5, .65, .8, 1., 1.25) if grid is None else grid
    alpha, _, nll = calibrate_allocation_hyperparams(
        counts, root_mass, logits, child_area, anchor_mask, scales, (1.,), parent_supported,
        scale_area_with_temp=False,
    )
    return alpha, nll


@torch.no_grad()
def calibrate_allocation_hyperparams(
    child_counts: Tensor, parent_mass: Tensor, raw_logits: Tensor, child_area: Tensor, anchor_mask: Tensor,
    temp_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.8, 1.0),
    relaxation_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    active_mask: Tensor | None = None,
    scale_area_with_temp: bool = True,
) -> tuple[float, float, float]:
    """Select (inverse temperature, row relaxation, NLL) on source-validation counts.

    Pass effective area including any learned density. Boolean active_mask
    accepts parent/gene support [P], [P, 1], [P, G], or child support [P, C, 1].
    [P, C] also selects child support when it differs from the legacy shapes.
    Inactive children have zero probability and must have zero counts.
    """
    counts, root_mass, logits = child_counts, parent_mass, raw_logits
    if logits.ndim != 3 or min(logits.shape) == 0 or not logits.is_floating_point():
        raise ValueError("Expected nonempty floating-point logits [P, C, G]")
    parents, children, genes = logits.shape
    if (counts.shape != logits.shape or root_mass.shape != (parents, genes)
            or child_area.shape != (parents, children)):
        raise ValueError("Counts, root masses and child areas must match the logits axes")
    if any(x.is_complex() for x in (counts, root_mass, child_area)):
        raise ValueError("Counts, root masses and child areas must be real")
    counts, root_mass, logits, child_area = (
        x.to(device=logits.device, dtype=torch.float64) for x in (counts, root_mass, logits, child_area)
    )
    anchors = _anchor_indices(anchor_mask.to(logits.device), genes)
    support = torch.ones_like(root_mass, dtype=torch.bool)
    child_mask = None
    if active_mask is not None:
        if active_mask.dtype != torch.bool:
            raise ValueError("active_mask must be Boolean")
        active = active_mask.to(logits.device)
        if active.shape in ((parents,), (parents, 1), (parents, genes)):
            support = active.reshape(parents, -1).expand(parents, genes)
        elif active.shape in ((parents, children), (parents, children, 1)):
            child_mask = active.reshape(parents, children)
        else:
            raise ValueError("active_mask must have shape [P], [P, 1], [P, G], [P, C] or [P, C, 1]")
    active_area = child_area if child_mask is None else child_area[child_mask]
    if (not all(x.isfinite().all() for x in (counts, root_mass, logits, active_area))
            or (counts < 0).any() or (root_mass <= 0).any() or (active_area <= 0).any()):
        raise ValueError("Expected finite logits, nonnegative counts and positive root masses and active areas")
    scales = tuple(float(alpha) for alpha in temp_grid)
    if not scales or any(not math.isfinite(alpha) or alpha < 0 for alpha in scales):
        raise ValueError("grid must contain finite nonnegative inverse temperatures")
    relaxations = tuple(_check_row_relaxation(gamma) for gamma in relaxation_grid)
    if not relaxations:
        raise ValueError("relaxation_grid must be nonempty")

    if child_mask is None:
        rows = torch.arange(parents, device=logits.device)
        blocks = [(rows, counts, root_mass, logits, child_area.log(), support)]
    else:
        if not child_mask.any(1).all() or (counts[~child_mask] > 0).any():
            raise ValueError("Each parent needs active children and zero counts on inactive children")
        # Solve only over positive-area siblings, grouped by their support.
        blocks = []
        patterns, groups = child_mask.unique(dim=0, return_inverse=True)
        for group, pattern in enumerate(patterns):
            rows = (groups == group).nonzero(as_tuple=True)[0]
            cols = pattern.nonzero(as_tuple=True)[0]
            ij = rows[:, None], cols
            blocks.append((rows, counts[ij], root_mass[rows], logits[ij], child_area[ij].log(), support[rows]))

    count_offset = ((counts + 1).lgamma().sum(1) - (counts.sum(1) + 1).lgamma()).sum(1)
    results = []
    for alpha in scales:
        if scale_area_with_temp and alpha == 0:
            # Uniform scores and budgets solve every relaxation with zero prices.
            log_children = math.log(children) if child_mask is None else child_mask.sum(1).double().log()
            nll = (count_offset + counts.sum(dim=(1, 2)) * log_children).mean().item()
            results.append((alpha, relaxations[0], nll))
            continue

        nll = count_offset.expand(len(relaxations), -1).clone()
        for rows, block_counts, mass, raw, log_area, block_support in blocks:
            if scale_area_with_temp:
                scaled, log_budget = _scale_allocation_inputs(raw, log_area, alpha)
            else:
                scaled, log_budget = alpha * raw, log_area
            log_share = log_budget.log_softmax(1)
            share = log_share.exp()
            for i, gamma in enumerate(relaxations):
                budget_share = log_budget.softmax(1) if scale_area_with_temp and gamma == 1 else share
                prices, priced = _anchor_prices(scaled, mass, budget_share, anchors, block_support, gamma)
                scores = scaled if gamma == 1 else scaled + log_share[..., None]
                log_prob = (scores + prices[..., None]).mT.contiguous().log_softmax(-1).mT
                log_prob = torch.where(priced[:, None], log_prob, log_share[..., None])
                log_prob = log_prob.masked_fill(block_counts == 0, 0.)
                nll[i, rows] -= (block_counts * log_prob).sum(dim=(1, 2))
        results.extend((alpha, gamma, score) for gamma, score in zip(relaxations, nll.mean(1).tolist()))
    return min(results, key=lambda result: result[2])


def sibling_cross_ratio(m_child: Tensor, left: int = 0, right: int = 1) -> Tensor:
    """Return A3 log ratios [P,G,G] for a selected pair of positive siblings.

    Entry [p,g,h] uses gene g on the left and gene h on the right in the
    numerator. The A3 interaction identity applies where both genes use A2.
    """
    log_side_odds = m_child[:, left].log() - m_child[:, right].log()
    return log_side_odds[:, :, None] - log_side_odds[:, None, :]


class ConservativeGeneAllocationField(nn.Module):
    """A1 root predictor and A2 refinement on caller-supplied H&E features."""

    _root_log_mass_max = 88.0
    _scale_area_by_default = False
    row_relaxation = 1.0
    seen_genes = 0

    def __init__(self, parent_dim: int, child_dim: int, gene_dim: int, *,
                 program_dim: int | None = None, learn_budgets: bool = False,
                 query_scorer: NonlinearGeneQueryScorer | ResidualGeneQueryScorer | None = None,
                 prior_weight: float = 1.0, learn_prior_weight: bool = False):
        super().__init__()
        self.root_total = nn.Linear(parent_dim, 1)
        self.root_program = nn.Linear(parent_dim, gene_dim)
        self.child_program = nn.Linear(child_dim, gene_dim if program_dim is None else program_dim, bias=False)
        self.query_scorer = query_scorer
        self.budget_head = nn.Linear(child_dim, 1, bias=False) if learn_budgets else None
        if self.budget_head is not None:
            nn.init.zeros_(self.budget_head.weight)
        self.prior_weight = (nn.Parameter(torch.tensor(float(prior_weight))) if learn_prior_weight
                             else float(prior_weight))
        self.register_buffer("_root_frozen", torch.tensor(False))
        self.register_load_state_dict_post_hook(self._after_load)

    def freeze_root(self) -> None:
        """Freeze A1 heads and stop gradients through their root features."""
        self._root_frozen.fill_(True)
        self._sync_root_freeze()

    def _sync_root_freeze(self) -> None:
        frozen = bool(self._root_frozen)
        for head in (self.root_total, self.root_program):
            head.requires_grad_(not frozen)
            if frozen:
                head.zero_grad(set_to_none=True)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Legacy checkpoints predate the freeze marker.
        state_dict.setdefault(prefix + "_root_frozen", torch.zeros_like(self._root_frozen))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _after_load(self, module, incompatible_keys):
        self._sync_root_freeze()

    def predict_root(self, H_parent: Tensor, e_genes: Tensor, anchor_mask: Tensor) -> Tensor:
        """Return A1 masses [P,G] from root features [P,Dp] and descriptors [G,De]."""
        anchors = _anchor_indices(anchor_mask, e_genes.size(0))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._root_frozen):
            score = _gene_scores(self.root_program(H_parent), e_genes)
            log_normalizer = score.index_select(1, anchors).double().logsumexp(1, keepdim=True)
            raw_total = self.root_total(H_parent).double()
            log_total = torch.where(raw_total < -35, raw_total, F.softplus(raw_total.clamp_min(-35)).log())
            dtype = torch.promote_types(score.dtype, torch.float32)
            log_mass = log_total + (score.double() - log_normalizer)
            return log_mass.clamp(-40.0, self._root_log_mass_max).exp().to(dtype)

    def compute_raw_logits(self, H_child: Tensor, gene_descriptors: Tensor, anchor_mask: Tensor,
                           local_prior_logits: Tensor | None = None,
                           seen_gene_index: Tensor | None = None) -> Tensor:
        """Compute unscaled descriptor, local prior and mapped panel logits."""
        program = self.child_program(H_child)
        if isinstance(self.query_scorer, ResidualGeneQueryScorer) and self.query_scorer.canonicalize:
            logits = self.query_scorer(program, gene_descriptors, anchor_mask).double()
        else:
            scorer = _gene_scores if self.query_scorer is None else self.query_scorer
            logits = scorer(program, gene_descriptors).double()
        if local_prior_logits is not None:
            logits = logits + self.prior_weight * local_prior_logits.double()
        if self.seen_genes <= 0:
            return logits
        if seen_gene_index is None:
            if logits.size(-1) != self.seen_genes:
                return logits
            seen_gene_index = torch.arange(self.seen_genes, device=H_child.device)
        if seen_gene_index.shape != logits.shape[-1:] or seen_gene_index.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
        ):
            raise ValueError("seen_gene_index must be an integer tensor with shape [G]")
        seen_gene_index = seen_gene_index.to(device=H_child.device, dtype=torch.long)
        columns = (seen_gene_index >= 0).nonzero(as_tuple=True)[0]
        if columns.numel() == 0:
            return logits
        mapped = seen_gene_index.index_select(0, columns)
        if (mapped >= self.seen_genes).any():
            raise ValueError("seen_gene_index entries must be below seen_genes")
        residual = self.seen_residual_head(H_child).index_select(-1, mapped)
        updated = logits.index_select(-1, columns) + residual.to(logits.dtype)
        return logits.index_copy(-1, columns, updated)

    def allocate_children(self, m_parent: Tensor, H_child: Tensor, areas_child: Tensor,
                          u_genes: Tensor, anchor_mask: Tensor, support_mask: Tensor, *,
                          return_prices: bool = False,
                          local_prior_logits: Tensor | None = None,
                          row_relaxation: float | None = None,
                          seen_gene_index: Tensor | None = None,
                          temperature: float = 1.0) -> Tensor | tuple[Tensor, Tensor]:
        """Return child masses [P,C,G] and optionally prices [P,C].

        H_child is [P,C,Dc], areas_child is positive [P,C], and u_genes is
        [G,Du]. Support is Boolean [P], [P,1] (parent), or [P,G] (gene).
        Optional local_prior_logits [P,C,G] are optical logits on the same scale.
        A parent without supported anchors uses the common share for every gene.
        Returned prices are zero on bypassed parents and for singleton splits.
        row_relaxation overrides the field's constructor setting for this call.
        seen_gene_index [G] maps query columns to the optional learned panel.
        temperature scales the total logits and the log effective area.
        """
        gamma = self.row_relaxation if row_relaxation is None else _check_row_relaxation(row_relaxation)
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        parents, genes = m_parent.shape
        children = H_child.size(1)
        anchors = _anchor_indices(anchor_mask, genes)
        if support_mask.dtype != torch.bool or support_mask.shape not in (
            (parents,), (parents, 1), (parents, genes)
        ):
            raise ValueError("support_mask must be Boolean with shape [P], [P, 1] or [P, G]")
        if support_mask.ndim == 1:
            support_mask = support_mask[:, None]
        support = support_mask.expand(parents, genes)
        if areas_child.shape != (parents, children) or children == 0:
            raise ValueError("areas_child must have nonempty shape [P, C]")
        if local_prior_logits is not None and local_prior_logits.shape != (parents, children, genes):
            raise ValueError("local_prior_logits must have shape [P, C, G]")
        if not torch.isfinite(areas_child).all() or (areas_child <= 0).any():
            raise ValueError("Child areas must be finite and positive")
        if children == 1:
            inherited = m_parent[:, None]
            return (inherited, m_parent.new_zeros((parents, 1))) if return_prices else inherited

        dtype = torch.promote_types(m_parent.dtype, torch.float32)
        if temperature == 0:
            uniform = (m_parent.double() / children).to(dtype)
            uniform = uniform[:, None].expand(-1, children, -1).contiguous()
            if return_prices:
                return uniform, uniform.new_zeros((parents, children), dtype=torch.float64)
            return uniform

        log_budget = areas_child.to(torch.float64).log()
        if self.budget_head is not None:
            log_budget = log_budget + self.budget_head(H_child).squeeze(-1)
        logits = self.compute_raw_logits(H_child, u_genes, anchor_mask, local_prior_logits, seen_gene_index)
        if self._scale_area_by_default or temperature != 1.0:
            logits, log_budget = _scale_allocation_inputs(logits, log_budget, temperature)
        log_share = None if gamma == 1 else log_budget.log_softmax(dim=1)
        share = log_budget.softmax(dim=1) if log_share is None else log_share.exp()
        prices, priced = _anchor_prices(logits, m_parent, share, anchors, support, gamma)
        scores = logits if log_share is None else logits + log_share[..., None]
        adjusted = (scores + prices[..., None]).transpose(1, 2).contiguous()
        priced_share = adjusted.softmax(dim=-1).transpose(1, 2)
        fractions = torch.where(priced[:, None], priced_share, share[..., None])
        child_mass = (m_parent[:, None] * fractions).to(dtype)
        return (child_mass, prices) if return_prices else child_mass

    def forward_packed(self, m_parent: Tensor, H_child: Tensor, areas_child: Tensor,
                       u_genes: Tensor, anchor_mask: Tensor, support_mask: Tensor, parent_id: Tensor,
                       child_ptr: Tensor | None = None, *, return_prices: bool = False,
                       local_prior_logits: Tensor | None = None,
                       row_relaxation: float | None = None,
                       seen_gene_index: Tensor | None = None,
                       temperature: float = 1.0) -> Tensor | tuple[Tensor, Tensor]:
        """Allocate [N,G] child masses (and optional [N] prices) from packed H&E."""
        if H_child.ndim != 2 or areas_child.shape != (H_child.size(0),):
            raise ValueError("Expected H_child [N,D] and areas_child [N]")
        if local_prior_logits is not None and local_prior_logits.shape != (H_child.size(0), m_parent.size(1)):
            raise ValueError("local_prior_logits must have shape [N, G]")
        packed_indices, allocations, price_blocks = [], [], []
        for rows, indices in _packed_buckets(parent_id, child_ptr, m_parent.size(0), H_child.size(0)):
            prior = None if local_prior_logits is None else local_prior_logits[indices]
            result = self.allocate_children(
                m_parent[rows], H_child[indices], areas_child[indices], u_genes,
                anchor_mask, support_mask[rows], return_prices=return_prices, local_prior_logits=prior,
                row_relaxation=row_relaxation, seen_gene_index=seen_gene_index, temperature=temperature,
            )
            packed_indices.append(indices.flatten())
            if return_prices:
                result, prices = result
                price_blocks.append(prices.flatten())
            allocations.append(result.flatten(0, 1))
        indices = torch.cat(packed_indices)
        allocated = torch.cat(allocations)
        allocated = torch.zeros_like(allocated).index_copy(0, indices, allocated)
        if return_prices:
            prices = torch.cat(price_blocks)
            return allocated, torch.zeros_like(prices).index_copy(0, indices, prices)
        return allocated

    sibling_cross_ratio = staticmethod(sibling_cross_ratio)


class BalancedAllocationField(ConservativeGeneAllocationField):
    """Conservative hard or KL-semi-relaxed refinement with bounded root masses."""

    _root_log_mass_max = 40.0
    _scale_area_by_default = True

    def __init__(self, parent_dim: int, child_dim: int, gene_dim: int, *,
                 program_dim: int | None = None, learn_budgets: bool = False,
                 query_scorer: NonlinearGeneQueryScorer | ResidualGeneQueryScorer | None = None,
                 prior_weight: float = 1.0, learn_prior_weight: bool = False,
                 hidden_dim: int | None = None, row_relaxation: float = 1.0, seen_genes: int = 0):
        super().__init__(parent_dim, child_dim, gene_dim, program_dim=program_dim, learn_budgets=learn_budgets,
                         query_scorer=query_scorer, prior_weight=prior_weight, learn_prior_weight=learn_prior_weight)
        self.row_relaxation = _check_row_relaxation(row_relaxation)
        self.seen_genes = seen_genes
        if hidden_dim is not None:
            if hidden_dim <= 0:
                raise ValueError("hidden_dim must be positive")
            self.child_program = self._child_mlp(child_dim, hidden_dim, self.child_program.out_features)
            if learn_budgets:
                self.budget_head = self._child_mlp(child_dim, hidden_dim, 1)
                nn.init.zeros_(self.budget_head[-1].weight)
                nn.init.zeros_(self.budget_head[-1].bias)
        if seen_genes > 0:
            if hidden_dim is None:
                self.seen_residual_head = readout = nn.Linear(child_dim, seen_genes)
            else:
                self.seen_residual_head = self._child_mlp(child_dim, hidden_dim, seen_genes)
                readout = self.seen_residual_head[-1]
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)

    @staticmethod
    def _child_mlp(child_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(child_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    forward = ConservativeGeneAllocationField.allocate_children
