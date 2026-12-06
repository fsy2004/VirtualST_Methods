"""Conservative allocation on a fixed H&E partition (blueprint A1–A3).

Assumptions & Choices
---------------------
Item                 | Choice
---------------------|-------------------------------------------------------
Panel and support    | Caller supplies fixed anchor roles and Boolean support.
Parameterization     | Softplus root total and linear optical projections.
Child budgets        | Area prior by default. Enable learned budgets only
                     | where source fine observations support their scale.
Precision and gauge  | FP64 solve, orthonormal zero-sum coordinates, absolute
                     | row residual. Prices return in the input logits dtype.
Protected roots      | Freeze the root heads. The caller freezes any shared
                     | feature encoder and reuses the protected partition.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _gauge_basis(size: int, like: Tensor) -> Tensor:
    """Orthonormal Helmert contrasts, spanning the zero-sum price space."""
    row = torch.arange(size, device=like.device)[:, None]
    col = row[:-1].T
    width = (col + 1).to(like.dtype)
    entries = (row <= col).to(like.dtype) - (row == col + 1) * width
    return entries / (width * (width + 1)).sqrt()


def _projected_hessian(probability: Tensor, mass: Tensor, basis: Tensor) -> Tensor:
    # Write the categorical covariance as a sum over sibling pairs. This
    # avoids subtracting nearly equal numbers when a child probability is near 1.
    left, right = torch.triu_indices(basis.size(0), basis.size(0), offset=1, device=mass.device)
    edge_weight = ((probability[:, left] * probability[:, right]) * mass[:, None]).sum(-1)
    edge_contrast = basis[left] - basis[right]
    return edge_contrast.T @ (edge_weight[..., None] * edge_contrast)


class BalancedChildPriceSolver(torch.autograd.Function):
    """Solve A2 from logits [P,C,R], budgets [P,C], and masses [P,R].

    Away from equal totals the zero-sum objective sees the budgets plus a
    uniform correction to match the anchor mass. This defines independent
    derivatives of all three inputs when the corrected budgets remain positive.
    """

    @staticmethod
    def forward(ctx, logits_anchor: Tensor, tau: Tensor, m_anchor: Tensor) -> Tensor:
        if logits_anchor.ndim != 3 or min(logits_anchor.shape) == 0:
            raise ValueError("logits_anchor must have nonempty shape [P, C, R]")
        parents, children, anchors = logits_anchor.shape
        if tau.shape != (parents, children) or m_anchor.shape != (parents, anchors):
            raise ValueError("tau and m_anchor must match the parent, child and anchor axes")
        if any(not x.is_floating_point() for x in (logits_anchor, tau, m_anchor)):
            raise TypeError("Logits, budgets and masses must be floating point")

        logits, budget, mass = (x.to(torch.float64) for x in (logits_anchor, tau, m_anchor))
        if not all(torch.isfinite(x).all() for x in (logits, budget, mass)):
            raise ValueError("Logits, budgets and masses must be finite")
        if (budget <= 0).any() or (mass <= 0).any():
            raise ValueError("Budgets and anchor masses must be positive")
        total = mass.sum(-1, keepdim=True)
        budget = budget + (total - budget.sum(-1, keepdim=True)) / children
        if (budget <= 0).any():
            raise ValueError("Gauge-adjusted budgets must be positive")

        ctx.input_dtypes = (logits_anchor.dtype, tau.dtype, m_anchor.dtype)
        basis = _gauge_basis(children, logits)
        if children == 1:
            ctx.save_for_backward(torch.ones_like(logits), mass, basis)
            return logits_anchor.new_zeros((parents, 1))

        logits = logits - logits.amax(dim=1, keepdim=True)
        start = budget.log() - (logits + mass[:, None].log()).logsumexp(dim=-1)
        coordinates = start @ basis
        # The step cap and curvature floor keep the Newton direction usable
        # even when the initial softmax probabilities underflow.
        step_limit = 1.0 + (logits.amin(dim=(1, 2)).abs() + start.abs().amax(1))
        identity = torch.eye(children - 1, dtype=logits.dtype, device=logits.device)
        curvature_floor = torch.finfo(logits.dtype).eps * total[:, :, None] * identity

        for _ in range(128):
            price = coordinates @ basis.T
            log_probability = (logits + price[..., None]).log_softmax(dim=1)
            probability = log_probability.exp()
            residual = (probability * mass[:, None]).sum(-1) - budget
            error = residual.abs().amax(1)
            done = error < 5e-13
            if done.all():
                break

            gradient = residual @ basis
            hessian = _projected_hessian(probability, mass, basis)
            direction = torch.linalg.solve(hessian + curvature_floor, -gradient[..., None]).squeeze(-1)
            displacement = direction @ basis.T
            divisor = (displacement.abs().amax(1) / step_limit).clamp_min(1)
            direction = direction / divisor[:, None]
            displacement = displacement / divisor[:, None]
            slope = (gradient * direction).sum(-1)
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
                trial_residual = (shifted.softmax(1) * mass[:, None]).sum(-1) - budget
                reached = trial_residual.abs().amax(1) < 5e-13
                accepted = done | reached | (change <= 1e-4 * step * slope)
                if accepted.all():
                    coordinates = coordinates + step[:, None] * direction
                    break
                step = torch.where(accepted, step, step * 0.5)
            else:
                raise RuntimeError("A2 price line search did not converge")
        else:
            raise RuntimeError(f"A2 price solve did not converge; max row residual {error.max().item():.3g}")

        ctx.save_for_backward(probability, mass, basis)
        return price.to(logits_anchor.dtype)

    @staticmethod
    def backward(ctx, grad_price: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        probability, mass, basis = ctx.saved_tensors
        if basis.size(1) == 0:
            gradients = (torch.zeros_like(probability), torch.zeros_like(grad_price), torch.zeros_like(mass))
        else:
            hessian = _projected_hessian(probability, mass, basis)
            tangent_gradient = grad_price.to(mass.dtype) @ basis
            adjoint = torch.linalg.solve(hessian, tangent_gradient[..., None]).squeeze(-1) @ basis.T
            mean_adjoint = (probability * adjoint[..., None]).sum(1)
            grad_logits = -mass[:, None] * probability * (adjoint[..., None] - mean_adjoint[:, None])
            gradients = (grad_logits, adjoint, -mean_adjoint)
        return tuple(value.to(dtype) for value, dtype in zip(gradients, ctx.input_dtypes))


def _gene_scores(region: Tensor, descriptors: Tensor) -> Tensor:
    # Fixed-width contractions keep existing gene scores numerically stable
    # when the query expands, including across a matrix kernel's tile boundary.
    block_size = 64
    scores = []
    for block in descriptors.split(block_size):
        padded = F.pad(block, (0, 0, 0, block_size - block.size(0)))
        scores.append(F.linear(region, padded)[..., :block.size(0)])
    return torch.cat(scores, dim=-1)


def _anchor_indices(anchor_mask: Tensor, gene_count: int) -> Tensor:
    if anchor_mask.dtype != torch.bool or anchor_mask.shape != (gene_count,):
        raise ValueError("anchor_mask must be Boolean with shape [G]")
    anchors = anchor_mask.nonzero(as_tuple=True)[0]
    if anchors.numel() == 0:
        raise ValueError("At least one anchor gene is required")
    return anchors


def sibling_cross_ratio(m_child: Tensor, left: int = 0, right: int = 1) -> Tensor:
    """Return A3 log ratios [P,G,G] for a selected pair of positive siblings.

    Entry [p,g,h] uses gene g on the left and gene h on the right in the
    numerator. The A3 interaction identity applies where both genes use A2.
    """
    log_side_odds = m_child[:, left].log() - m_child[:, right].log()
    return log_side_odds[:, :, None] - log_side_odds[:, None, :]


class ConservativeGeneAllocationField(nn.Module):
    """A1 root predictor and A2 refinement on caller-supplied H&E features."""

    def __init__(self, parent_dim: int, child_dim: int, gene_dim: int, *,
                 program_dim: int | None = None, learn_budgets: bool = False):
        super().__init__()
        self.root_total = nn.Linear(parent_dim, 1)
        self.root_program = nn.Linear(parent_dim, gene_dim)
        self.child_program = nn.Linear(child_dim, gene_dim if program_dim is None else program_dim, bias=False)
        self.budget_head = nn.Linear(child_dim, 1, bias=False) if learn_budgets else None
        if self.budget_head is not None:
            nn.init.zeros_(self.budget_head.weight)
        self._root_frozen = False

    def freeze_root(self) -> None:
        """Freeze A1 heads and stop gradients through their root features."""
        for head in (self.root_total, self.root_program):
            head.requires_grad_(False)
            head.zero_grad(set_to_none=True)
        self._root_frozen = True

    def predict_root(self, H_parent: Tensor, e_genes: Tensor, anchor_mask: Tensor) -> Tensor:
        """Return A1 masses [P,G] from root features [P,Dp] and descriptors [G,De]."""
        anchors = _anchor_indices(anchor_mask, e_genes.size(0))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._root_frozen):
            score = _gene_scores(self.root_program(H_parent), e_genes)
            log_normalizer = score.index_select(1, anchors).logsumexp(1, keepdim=True)
            total = F.softplus(self.root_total(H_parent))
            return total * (score - log_normalizer).exp()

    def allocate_children(self, m_parent: Tensor, H_child: Tensor, areas_child: Tensor,
                          u_genes: Tensor, anchor_mask: Tensor, support_mask: Tensor, *,
                          return_prices: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Return child masses [P,C,G] and optionally prices [P,C].

        H_child is [P,C,Dc], areas_child is positive [P,C], and u_genes is
        [G,Du]. Support is Boolean [P], [P,1] (parent), or [P,G] (gene).
        A parent without supported anchors uses the common share for every gene.
        Returned prices are zero on bypassed parents and for singleton splits.
        """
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
        if not torch.isfinite(areas_child).all() or (areas_child <= 0).any():
            raise ValueError("Child areas must be finite and positive")
        if children == 1:
            inherited = m_parent[:, None]
            return (inherited, m_parent.new_zeros((parents, 1))) if return_prices else inherited

        log_budget = areas_child.to(torch.float64).log()
        if self.budget_head is not None:
            log_budget = log_budget + self.budget_head(H_child).squeeze(-1)
        share = log_budget.softmax(dim=1)
        logits = _gene_scores(self.child_program(H_child), u_genes).to(torch.float64)
        anchor_mass = m_parent.index_select(1, anchors).to(torch.float64)
        anchor_logits = logits.index_select(2, anchors)
        anchor_support = support.index_select(1, anchors)
        supported_parent = anchor_support.any(1)
        prices = logits.new_zeros((parents, children))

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
            prices = prices.index_copy(0, rows, BalancedChildPriceSolver.apply(scores, budget, mass))

        adjusted = (logits + prices[..., None]).transpose(1, 2).contiguous()
        priced_share = adjusted.softmax(dim=-1).transpose(1, 2)
        fractions = torch.where((support & supported_parent[:, None])[:, None], priced_share, share[..., None])
        child_mass = (m_parent[:, None] * fractions).to(m_parent.dtype)
        return (child_mass, prices) if return_prices else child_mass

    sibling_cross_ratio = staticmethod(sibling_cross_ratio)
