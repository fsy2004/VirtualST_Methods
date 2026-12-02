"""Bounded receiver equilibria and blockwise physical RNA capture."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .geometry import as_coo


class SignedSparseWeight(nn.Module):
    """Learn only on fixed signed support, with optional per-column anchors.

    family_ids, if supplied, are nonnegative IDs in the same matrix shape.
    Columns with nonzero support anchor their first edge unless an explicit
    boolean anchor mask is supplied. V and W can set anchor_columns=False.
    """

    def __init__(self, w0: Tensor, family_ids: Tensor | None = None, *,
                 anchor_columns: bool = True, anchor_mask: Tensor | None = None):
        super().__init__()
        base = as_coo(w0.detach())
        nonzero = base.values() != 0
        indices, values = base.indices()[:, nonzero], base.values()[nonzero]
        row, col = indices
        self.shape = base.shape
        self.register_buffer("indices", indices)
        self.register_buffer("base_values", values)
        if not torch.isfinite(values).all():
            raise ValueError("Prior weights must be finite")
        if family_ids is None:
            family = torch.zeros_like(row)
        else:
            family = family_ids.to(device=row.device)[row, col]
            if family.is_floating_point() or (family < 0).any():
                raise ValueError("Families require nonnegative integer IDs")
        _, family = torch.unique(family, return_inverse=True)
        if anchor_mask is not None:
            anchors = anchor_mask.to(dtype=torch.bool, device=row.device)
            anchor_edges = anchors[row, col]
            if anchors.sum() != anchor_edges.sum():
                raise ValueError("Anchors must lie on supported edges")
        elif anchor_columns:
            first = torch.full((base.shape[1],), base.shape[0], device=row.device)
            first.scatter_reduce_(0, col, row, reduce="amin")
            anchor_edges = row == first[col]
        else:
            anchor_edges = torch.zeros_like(row, dtype=torch.bool)
        if anchor_columns or anchor_mask is not None:
            anchored = torch.bincount(col[anchor_edges], minlength=base.shape[1])
            occupied = torch.bincount(col, minlength=base.shape[1]) > 0
            if not torch.equal(anchored, occupied.long()):
                raise ValueError("Every supported column needs exactly one reference edge")
        free = (~anchor_edges).nonzero().flatten()
        self.register_buffer("free", free)
        used_families, free_family = torch.unique(family[free], return_inverse=True)
        self.register_buffer("free_family", free_family)
        self.beta_family = nn.Parameter(values.new_zeros(used_families.numel()))
        self.xi_e = nn.Parameter(values.new_zeros(free.numel()))

    def forward(self, *, sparse: bool = False) -> Tensor:
        log_scale = (self.beta_family[self.free_family] + self.xi_e).clamp(
            -math.log(2), math.log(2),
        )
        values = self.base_values.index_copy(
            0, self.free, self.base_values[self.free] * log_scale.exp(),
        )
        matrix = torch.sparse_coo_tensor(self.indices, values, self.shape, is_coalesced=True)
        return matrix if sparse else matrix.to_dense()


def _diagonal(gate: Tensor, matrix: Tensor) -> Tensor:
    if gate.ndim == matrix.ndim:
        d = gate.diagonal(dim1=-2, dim2=-1)
        if not torch.equal(gate, torch.diag_embed(d)):
            raise ValueError("The TF capability gate must be diagonal")
        return d
    return gate


def project_dual_norm_budget(D_t, A_t, V_t, B_t, W_t):
    """Retract onto both budgets by input-row and uniform feedback scaling.

    Returns (A, V, B, W), retaining fixed zeros and signs and leaving feasible
    inputs unchanged. Supports a leading lineage axis or one lineage.
    """
    d = _diagonal(D_t, W_t)[..., :, None]
    joined = torch.cat((A_t, V_t, B_t), dim=-1)
    row_budget = (d * joined).abs().sum(dim=-1, keepdim=True)
    feedback = (d * W_t).abs()
    dual = torch.maximum(feedback.sum(-1).amax(-1), feedback.sum(-2).amax(-1))
    safe = 1.0 - 4.0 * torch.finfo(joined.dtype).eps
    input_scale = torch.where(row_budget > 1., safe / row_budget.clamp_min(1.), 1.)
    feedback_scale = torch.where(dual > 0.5, (0.5 * safe) / dual.clamp_min(0.5), 1.)
    blocks = (joined * input_scale).split((A_t.shape[-1], V_t.shape[-1], B_t.shape[-1]), dim=-1)
    return *blocks, W_t * feedback_scale[..., None, None]


class DualNormEquilibriumFn(torch.autograd.Function):
    """One lineage and any number of receiver states with a shared slide z_s."""

    @staticmethod
    def forward(ctx, D_t, A_t, V_t, B_t, W_t, m_tilde, E_tilde, z_s, tol=None):
        d = _diagonal(D_t, W_t)
        fp_eps = torch.finfo(W_t.dtype).eps
        tol = (1e-12 if W_t.dtype == torch.float64 else 1e-7) if tol is None else tol
        feedback = d[:, None] * W_t
        input_budget = (d[:, None] * torch.cat((A_t, V_t, B_t), -1)).abs().sum(-1).max()
        dual = torch.maximum(feedback.abs().sum(-1).max(), feedback.abs().sum(-2).max())
        if not (input_budget <= 1. + 4 * fp_eps and dual <= 0.5 + 4 * fp_eps and tol > 0):
            raise ValueError("Equilibrium parameters exceed the dual-norm budget")
        if any(not (value.abs() <= 1.).all() for value in (m_tilde, E_tilde, z_s)):
            raise ValueError("Equilibrium requires bounded finite input coordinates")
        inputs = m_tilde @ A_t.T + E_tilde @ V_t.T + z_s @ B_t.T
        h = torch.zeros_like(inputs)
        for _ in range(256):
            raw = inputs + h @ W_t.T
            activation = d * raw
            next_h = activation.tanh()
            residual = (next_h - h).abs().amax(dim=-1)
            if (residual < tol).all():
                # Use the derivative of F at the returned iterate h.
                derivative = 1. - next_h.square()
                if derivative.min() < 1. / math.cosh(1.5)**2 - 8 * fp_eps:
                    raise RuntimeError("TF activation derivative fell below its budget bound")
                ctx.save_for_backward(D_t, d, A_t, V_t, B_t, W_t, m_tilde,
                                      E_tilde, z_s, h, raw, derivative)
                ctx.tol = tol
                ctx.mark_non_differentiable(residual)
                return h, residual
            h = next_h
        raise RuntimeError("Equilibrium failed its true forward residual tolerance")

    @staticmethod
    def backward(ctx, grad_h, grad_residual):
        D_t, d, A, V, B, W, m, E, z, h, raw, derivative = ctx.saved_tensors
        if grad_h is None:
            return (None,) * len(ctx.needs_input_grad)
        # FP64 accumulation lets FP32 callers meet an absolute adjoint tolerance.
        g = grad_h.double()
        slope = (derivative * d).double()
        feedback = W.double()
        adjoint = torch.zeros_like(g)
        for _ in range(256):
            correction = (adjoint * slope) @ feedback
            residual = (adjoint - correction - g).abs().sum(dim=-1)
            if (residual < ctx.tol).all():
                break
            adjoint = g + correction
        else:
            raise RuntimeError("Equilibrium failed its true transpose residual tolerance")
        preactivation_grad = (adjoint * derivative.double()).to(h)
        linear_grad = preactivation_grad * d
        d_grad = (preactivation_grad * raw).reshape(-1, h.shape[-1]).sum(0)
        if D_t.ndim == W.ndim:
            d_grad = torch.diag_embed(d_grad)
        flat = linear_grad.reshape(-1, h.shape[-1])
        result = (
            d_grad,
            flat.T @ m.expand(*h.shape[:-1], m.shape[-1]).reshape(flat.shape[0], m.shape[-1]),
            flat.T @ E.expand(*h.shape[:-1], E.shape[-1]).reshape(flat.shape[0], E.shape[-1]),
            flat.T @ z.expand(*h.shape[:-1], z.shape[-1]).reshape(flat.shape[0], z.shape[-1]),
            flat.T @ h.reshape_as(flat),
            (linear_grad @ A).sum_to_size(m.shape),
            (linear_grad @ V).sum_to_size(E.shape),
            (linear_grad @ B).sum_to_size(z.shape),
        )
        return (*result, None) if len(ctx.needs_input_grad) == 9 else result


class EquilibriumState(NamedTuple):
    h: Tensor
    u: Tensor
    gamma: Tensor
    residual: Tensor


class BioMechEquilibriumCore(nn.Module):
    """Block 2 with lineage-first matrices and per-atom, per-lineage inputs.

    Pass trainable values as nn.Parameter or nn.Module providers. Plain tensors
    are buffers. D_t can be a diagonal vector per lineage or a diagonal matrix.
    T_t, V_t and W_t can use signed support providers returning stacked matrices.
    Scales may be scalar, per channel, or broadcastable across atom and lineage.
    """

    def __init__(self, D_t, A_t, V_t, B_t, W_t, T_t, R_t, U_m, U_e, b_tg,
                 w_gamma, s_m, s_E):
        super().__init__()
        for key, value in dict(D_t=D_t, A_t=A_t, V_t=V_t, B_t=B_t, W_t=W_t, T_t=T_t,
                               R_t=R_t, U_m=U_m, U_e=U_e, b_tg=b_tg, w_gamma=w_gamma).items():
            if isinstance(value, (nn.Parameter, nn.Module)):
                setattr(self, key, value)
            else:
                self.register_buffer(key, value)
        for name, scale in (("s_m", s_m), ("s_E", s_E)):
            scale = torch.as_tensor(scale, dtype=b_tg.dtype, device=b_tg.device).detach()
            if not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Morphology and exposure scales must be positive")
            self.register_buffer(name, scale)

    def _matrix(self, name):
        value = getattr(self, name)
        if isinstance(value, nn.ModuleList):
            return torch.stack([matrix() for matrix in value])
        return value() if isinstance(value, nn.Module) else value

    def encode(self, m: Tensor, exposures, z_s: Tensor) -> EquilibriumState:
        m_scaled = (m / self.s_m).tanh()
        channels = exposures.concatenated()
        e_scaled = channels / (self.s_E + channels)
        e_ecm = e_scaled[..., -exposures.ecm.shape[-1]:]
        D, A, V, B, W = (self._matrix(key) for key in ("D_t", "A_t", "V_t", "B_t", "W_t"))
        A, V, B, W = project_dual_norm_budget(D, A, V, B, W)
        states = [DualNormEquilibriumFn.apply(
            D[t], A[t], V[t], B[t], W[t], m_scaled[:, t], e_scaled[:, t], z_s,
        ) for t in range(m.shape[1])]
        h, residual = (torch.stack(group, dim=1) for group in zip(*states, strict=True))
        u = torch.tanh(torch.einsum("atp,tup->atu", m_scaled, self.U_m)
                       + torch.einsum("atr,tur->atu", e_ecm, self.U_e))
        return EquilibriumState(h, u, (self.w_gamma @ z_s).tanh(), residual)

    def prepare_readout(self, m: Tensor, exposures, z_s: Tensor):
        """Encode once and return the atom/gene-slice decoder for capture."""
        state = self.encode(m, exposures, z_s)
        T, R = self._matrix("T_t"), self._matrix("R_t")

        def decode(atoms, genes):
            return (self.b_tg[:, genes] + state.gamma
                    + torch.einsum("ath,tgh->atg", state.h[atoms], T[:, genes])
                    + torch.einsum("atu,tgu->atg", state.u[atoms], R[:, genes]))

        decode.num_genes = self.b_tg.shape[-1]
        return decode

    def forward(self, m: Tensor, exposures, z_s: Tensor) -> Tensor:
        return self.prepare_readout(m, exposures, z_s)(slice(None), slice(None))


def _positive_log(weight):
    return torch.where(weight > 0, torch.where(weight > 0, weight, 1.).log(), -torch.inf)


def _merge_logmass(previous, current):
    empty = previous.isneginf() & current.isneginf()
    return torch.where(
        empty, -torch.inf,
        torch.logaddexp(previous.masked_fill(empty, 0.), current.masked_fill(empty, 0.)),
    )


def chunked_physical_mixture(A_cap, n, q, log_lambda_fn, B_a, B_g, *,
                             num_genes=None, d_g=None, localization=None):
    """Evaluate exact raw capture in sparse edges and differentiable log space.

    log_lambda_fn(atom_slice, gene_slice) returns [block atom, lineage, block
    gene]. Provide num_genes, d_g, or a decoder with a num_genes attribute.
    For class-specific A_cap pass one localization key per gene. Geometry and
    assay are fixed; positive n and q support exact gradients. The decoder
    must be deterministic because training replays its bounded tiles.
    """
    if num_genes is None:
        num_genes = d_g.numel() if d_g is not None else log_lambda_fn.num_genes
    if B_a <= 0 or B_g <= 0 or num_genes <= 0:
        raise ValueError("Chunk sizes and gene count must be positive")
    if d_g is not None and d_g.shape != (num_genes,):
        raise ValueError("Assay efficiencies must match the gene axis")
    if isinstance(A_cap, dict):
        if localization is None or len(localization) != num_genes:
            raise ValueError("Specify one capture class for every gene")
        captures = A_cap
    else:
        localization, captures = ("",) * num_genes, {"": A_cap}
    if (not captures or any(matrix.ndim != 2 or matrix.shape[1] != n.numel()
                            for matrix in captures.values())
            or len({matrix.shape[0] for matrix in captures.values()}) != 1):
        raise ValueError("Capture classes must share window and atom axes")
    windows = next(iter(captures.values())).shape[0]
    # Order by atom so each block visits only its own capture edges.
    capture = {}
    bounds = torch.arange(0, n.numel() + B_a, B_a, device=n.device)
    for key, matrix in captures.items():
        matrix = as_coo(matrix.detach().to(n))
        rows, atoms = matrix.indices()
        values = matrix.values()
        keep = values > 0
        rows, atoms, values = rows[keep], atoms[keep], values[keep]
        order = atoms.argsort()
        atoms = atoms[order]
        offsets = torch.searchsorted(atoms, bounds).tolist()
        capture[key] = rows[order], atoms, values[order].log(), offsets

    log_lineage = _positive_log(q)
    log_n = _positive_log(n)
    result = []
    for g0 in range(0, num_genes, B_g):
        g1 = min(g0 + B_g, num_genes)
        genes = slice(g0, g1)
        groups = {}
        for index, key in enumerate(localization[genes]):
            groups.setdefault(key, []).append(index)
        groups = [(capture[key], torch.as_tensor(indices, device=n.device))
                  for key, indices in groups.items()]
        log_mass = n.new_full((windows, g1-g0), -torch.inf)

        def tile(atom_slice, block_index, genes, groups, width):
            logits = log_lambda_fn(atom_slice, genes)
            lineage = log_lineage[atom_slice, :, None] + logits
            empty = lineage.isneginf().all(dim=1)
            atom_mass = (torch.logsumexp(lineage.masked_fill(empty[:, None, :], 0.), dim=1)
                         .masked_fill(empty, -torch.inf) + log_n[atom_slice, None])
            output = atom_mass.new_full((windows, width), -torch.inf)
            for (rows, atoms, weights, offsets), columns in groups:
                edges = slice(offsets[block_index], offsets[block_index+1])
                indices = rows[edges, None].expand(-1, columns.numel())
                edge_mass = (weights[edges, None]
                             + atom_mass[atoms[edges]-atom_slice.start][:, columns])
                maximum = output.new_full((windows, columns.numel()), -torch.inf)
                maximum.scatter_reduce_(0, indices, edge_mass.detach(), reduce="amax")
                center = maximum.masked_fill(maximum.isneginf(), 0.)
                scaled = (edge_mass - center.gather(0, indices)).exp()
                total = torch.zeros_like(center).scatter_add(0, indices, scaled)
                part = _positive_log(total) + center
                output = output.index_copy(1, columns, part)
            return output

        for block, a0 in enumerate(range(0, n.numel(), B_a)):
            atoms = slice(a0, min(a0 + B_a, n.numel()))
            partial = checkpoint(tile, atoms, block, genes, groups, g1-g0,
                                 use_reentrant=False, preserve_rng_state=False)
            log_mass = _merge_logmass(log_mass, partial)
        if d_g is not None:
            log_mass = log_mass + _positive_log(d_g[genes])
        result.append(log_mass.exp())
    return torch.cat(result, dim=-1)

