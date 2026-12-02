"""Fixed-barrier sparse transport and receptor-gated physical exposures."""

from collections.abc import Sequence
import math
from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import torch
from torch import Tensor

from .geometry import TissueGeometry, as_coo


def _scipy_coo(matrix: Tensor) -> sparse.coo_matrix:
    matrix = as_coo(matrix.detach()).cpu()
    indices = matrix.indices().numpy()
    return sparse.coo_matrix((matrix.values().double().numpy(), indices), shape=matrix.shape)


class _FixedSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rhs, solver, scale, method):
        ctx.solve = solver, scale, method
        return solver._solve(rhs, scale, method)

    @staticmethod
    def backward(ctx, grad_output):
        solver, scale, method = ctx.solve
        return solver._solve(grad_output, scale, method), None, None, None


class BarrierTransportSolver:
    """One fixed slide. LU factors and torch PCG systems are cached per scale.

    Scale arguments are indices into ell_m. A 1-D or column-major logical
    batch [grid node, RHS] can be solved on CPU or on the RHS torch device.
    """

    def __init__(self, geom: TissueGeometry, ell_m: Sequence[float] = (50., 150., 300.),
                 *, backend: str = "direct", self_block: int = 128):
        self.ell_m = tuple(float(ell) for ell in ell_m)
        if not self.ell_m or any(not math.isfinite(ell) or ell <= 0 for ell in self.ell_m):
            raise ValueError("Screening lengths must be finite and positive")
        if backend not in {"direct", "pcg"} or self_block < 1:
            raise ValueError("Choose the direct or PCG backend and a positive self-block size")
        self.geom, self.backend, self.self_block = geom, backend, self_block
        self._P = _scipy_coo(geom.P).tocsc()
        self._area = geom.M_A.detach().cpu().double().numpy().copy()
        incidence = _scipy_coo(geom.D_e).tocsr()
        conductance = geom.B_e.detach().cpu().double().numpy()
        self.K_B = (incidence.T @ sparse.diags(conductance, shape=(conductance.size,) * 2)
                    @ incidence).tocsc()
        self.K_B = ((self.K_B + self.K_B.T) * 0.5).tocsc()
        area = sparse.diags(self._area, format="csc")
        inv_sqrt = sparse.diags(self._area ** -0.5, format="csc")
        identity = sparse.eye(self._area.size, format="csc")
        scaled = inv_sqrt @ self.K_B @ inv_sqrt
        scaled = (scaled + scaled.T) * 0.5
        self.F_m = tuple((area + ell**2 * self.K_B).tocsc() for ell in self.ell_m)
        self.H_m = tuple((identity + ell**2 * scaled).tocsc() for ell in self.ell_m)
        self._factors = {}
        self._torch_systems = {}
        self._diagonals = {}

    def _factor(self, scale: int):
        if scale not in self._factors:
            self._factors[scale] = splu(self.F_m[scale])
        return self._factors[scale]

    def solve(self, rhs: Tensor, scale: int, *, method: str | None = None) -> Tensor:
        """Solve F_m X = rhs with a symmetric linear VJP."""
        return _FixedSolve.apply(rhs, self, scale, method or self.backend)

    def _solve(self, rhs: Tensor, scale: int, method: str) -> Tensor:
        if method == "pcg":
            return self.pcg_solve(rhs, scale)
        if method != "direct":
            raise ValueError("Unknown transport backend")
        solution = self._factor(scale).solve(rhs.detach().cpu().double().numpy())
        return torch.as_tensor(solution, dtype=rhs.dtype, device=rhs.device)

    def _pcg_system(self, scale, rhs):
        key = (scale, rhs.device, rhs.dtype)
        if key not in self._torch_systems:
            def convert(matrix):
                coo = matrix.tocoo()
                indices = torch.as_tensor(np.stack((coo.row, coo.col)), device=rhs.device)
                return torch.sparse_coo_tensor(
                    indices, rhs.new_tensor(coo.data), coo.shape,
                ).coalesce()

            sym = self.H_m[scale]
            self._torch_systems[key] = (
                convert(self.F_m[scale]), convert(sym), rhs.new_tensor(self._area ** -0.5)[:, None],
                rhs.new_tensor(1 / sym.diagonal())[:, None],
            )
        return self._torch_systems[key]

    @torch.no_grad()
    def pcg_solve(self, rhs: Tensor, scale: int, *, rtol: float | None = None,
                  atol: float = 0., max_iter: int | None = None) -> Tensor:
        """Jacobi PCG on H_m with independently stopped RHS and true F_m residuals."""
        if rhs.dtype not in (torch.float64, torch.float32):
            raise TypeError("PCG supports FP64 and FP32")
        vector = rhs.ndim == 1
        original = rhs[:, None] if vector else rhs
        system, sym, inv_sqrt, jacobi = self._pcg_system(scale, rhs)
        rtol = (1e-11 if rhs.dtype == torch.float64 else 1e-5) if rtol is None else rtol
        limit = atol + rtol * original.abs().amax(dim=0)
        max_iter = max(32, 4 * original.shape[0]) if max_iter is None else max_iter
        b = inv_sqrt * original
        x = torch.zeros_like(b)
        residual = b.clone()
        direction = jacobi * residual
        rho = (residual * direction).sum(dim=0)
        active = original.abs().amax(dim=0) > limit
        for _ in range(max_iter):
            if not active.any():
                return (inv_sqrt * x).reshape_as(rhs)
            product = torch.sparse.mm(sym, direction)
            curvature = (direction * product).sum(dim=0)
            if ((curvature <= 0) & active).any():
                raise RuntimeError("PCG lost positive curvature before true residual convergence")
            step = torch.where(active, rho / curvature, 0.)
            x = x + direction * step
            residual = residual - product * step
            true_residual = original - torch.sparse.mm(system, inv_sqrt * x)
            active = true_residual.abs().amax(dim=0) > limit
            recursive_small = (residual / inv_sqrt).abs().amax(dim=0) <= limit
            restart = active & recursive_small
            residual = torch.where(restart, inv_sqrt * true_residual, residual)
            preconditioned = jacobi * residual
            next_rho = (residual * preconditioned).sum(dim=0)
            beta = torch.where(active & ~restart, next_rho / rho, 0.)
            direction = torch.where(active, preconditioned + direction * beta, 0.)
            rho = next_rho
        if active.any():
            raise RuntimeError("PCG did not reach the requested true F_m residual")
        return (inv_sqrt * x).reshape_as(rhs)

    def projected_self_kernel(self, A_0: float = 1., *, like: Tensor | None = None) -> Tensor:
        """Return d[a,m] from blocked footprint solves, reusing fixed LU factors."""
        like = self.geom.n if like is None else like
        if A_0 <= 0 or not math.isfinite(A_0):
            raise ValueError("Reference area must be finite and positive")
        device = like.device if self.backend == "pcg" else torch.device("cpu")
        if device not in self._diagonals:
            atoms = self._P.shape[1]
            diagonal = np.empty((atoms, len(self.ell_m)))
            for scale in range(len(self.ell_m)):
                for start in range(0, atoms, self.self_block):
                    block = slice(start, start + self.self_block)
                    footprint = self._P[:, block].toarray()
                    if self.backend == "direct":
                        solution = self._factor(scale).solve(footprint)
                    else:
                        rhs = torch.as_tensor(footprint, device=device)
                        solution = self.pcg_solve(rhs, scale).cpu().numpy()
                    diagonal[block, scale] = np.einsum("ja,ja->a", footprint, solution)
            self._diagonals[device] = diagonal
        return like.new_tensor(self._diagonals[device]) * A_0


def assemble_complex_capacity(c_sub: Tensor, subunit_indices, stoichiometry) -> Tensor:
    """Take the limiting subunit within each cell/state, retaining leading axes.

    A flat index sequence describes one receptor. Parallel nested sequences
    describe several receptors, returned on a new last axis.
    """
    if len(subunit_indices) == 0:
        raise ValueError("A complex must have at least one subunit")
    if np.ndim(subunit_indices[0]):
        if len(subunit_indices) != len(stoichiometry):
            raise ValueError("Each receptor needs its own stoichiometry")
        return torch.stack([
            assemble_complex_capacity(c_sub, indices, units)
            for indices, units in zip(subunit_indices, stoichiometry, strict=True)
        ], dim=-1)
    indices = torch.as_tensor(subunit_indices, dtype=torch.long, device=c_sub.device)
    units = torch.as_tensor(stoichiometry, dtype=c_sub.dtype, device=c_sub.device)
    if units.shape != indices.shape or not torch.isfinite(units).all() or (units <= 0).any():
        raise ValueError("Each required subunit needs a positive stoichiometric count")
    return (c_sub.index_select(-1, indices) / units).amin(dim=-1)


class Exposures(NamedTuple):
    contact: Tensor
    secreted: Tensor
    ecm: Tensor

    def concatenated(self) -> Tensor:
        return torch.cat(self, dim=-1)


def compute_exposures(geom: TissueGeometry, transport_cache: BarrierTransportSolver,
                      C_bar: Tensor, S_bar: Tensor, C_S_joint: Tensor, A_c: Tensor, A_p: Tensor,
                      delta_autocrine: Tensor, omega_lm: Tensor, w_ecm: Tensor,
                      ell_0: float, A_0: float, *, contact_source: Tensor | None = None) -> Exposures:
    """Compute [atom, lineage, receptor] channels.

    S_bar [atom, ligand] includes sending mass. Contact uses unit sender
    ability, obtained by dividing by n unless supplied as contact_source.
    C_S_joint is [atom, lineage, ligand, receptor]. Routes and gates are
    [ligand, receptor], lengths [ligand, scale], and w_ecm [receptor, 2].
    """
    if geom is not transport_cache.geom:
        raise ValueError("The solve cache must belong to the supplied slide geometry")
    if not math.isfinite(ell_0) or ell_0 <= 0:
        raise ValueError("Contact length must be finite and positive")
    if contact_source is None:
        mass = geom.n.to(S_bar)[:, None]
        positive = mass > 0
        contact_source = torch.where(positive, S_bar / torch.where(positive, mass, 1.), 0.)
    contact_field = torch.sparse.mm(geom.J_c.detach().to(S_bar), contact_source) / ell_0
    contact = C_bar * (contact_field @ A_c)[:, None, :]

    footprint = geom.P.detach().to(S_bar)
    grid_sources = torch.sparse.mm(footprint, S_bar)
    self_kernel = transport_cache.projected_self_kernel(A_0, like=S_bar)
    secreted = torch.zeros_like(C_bar)
    source_support = S_bar != 0
    sole_source = source_support & (source_support.sum(dim=0) == 1)
    for scale in range(len(transport_cache.ell_m)):
        field = transport_cache.solve(grid_sources, scale)
        projected = A_0 * torch.sparse.mm(footprint.transpose(0, 1).coalesce(), field)
        diagonal = self_kernel[:, scale, None]
        remote = projected - diagonal * S_bar
        # In a single-source column the receiver on that source has no remote
        # term. Remove cancellation roundoff while retaining the linear VJP.
        remote = torch.where(sole_source, remote - remote.detach(), remote)
        route = A_p * omega_lm[:, scale, None]
        secreted = secreted + C_bar * (remote @ route)[:, None, :]
        joint = torch.einsum("atlr,lr->atr", C_S_joint, route * delta_autocrine)
        secreted = secreted + diagonal[:, None, :] * joint

    ecm = C_bar * (geom.m_ecm.detach().to(C_bar) @ w_ecm.T)[:, None, :]
    return Exposures(contact, secreted, ecm)

