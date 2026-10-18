"""Detached compact native second moments and the exact adapter cotangent.

The head sees a common ``C[N,p,p]`` and optional ``t[N,G,p], u[N,G]``.
Neither compilation nor differentiation retains a ``G*N*k*k`` statistic or
an atom-by-gene-by-feature autograd graph.  ``validate`` is a controlled
boundary operation; repeated head products only check their argument contract.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from virtualst.fused_native_v001.contracts import AtomicCase


_FLOAT_DTYPES = (torch.float32, torch.float64)


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _float_tensor(value: object, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must be a float32 or float64 Torch tensor")
    return value


class NativeMoments:
    """Owned, detached compact symmetric operator for immutable native rows.

    Public C/t/u tensors are read-only by convention. Construction takes owned
    clones; callers validate again only at controlled head/deployment boundaries
    if exposing these tensors to code that could mutate them. A reference-capable
    off view keeps its final coordinate, with exactly zero t and u.
    """

    def __init__(self, C, t=None, u=None, *, gene_count, reference_enabled=False):
        _positive_integer(gene_count, "gene_count")
        if type(reference_enabled) is not bool:
            raise TypeError("reference_enabled must be bool")
        C = _float_tensor(C, "C")
        if C.ndim != 3 or C.shape[0] < 1 or C.shape[1] < 1 or C.shape[1] != C.shape[2]:
            raise ValueError("C must have nonempty shape [N,p,p]")
        self.C = C.detach().clone()
        self.gene_count = gene_count
        self.reference_enabled = reference_enabled
        if reference_enabled:
            if (t is None) != (u is None):
                raise ValueError("t and u must be jointly supplied or absent")
            if t is None:
                self.t = C.new_zeros((C.shape[0], gene_count, C.shape[1]))
                self.u = C.new_zeros((C.shape[0], gene_count))
            else:
                self.t = _float_tensor(t, "t").detach().clone()
                self.u = _float_tensor(u, "u").detach().clone()
        else:
            if t is not None or u is not None:
                raise ValueError("reference-disabled moments cannot contain t/u")
            self.t = self.u = None
        self.validate()

    @property
    def shape(self):
        n, p, _ = self.C.shape
        k = p + int(self.reference_enabled)
        return (self.gene_count, n, k, k)

    @property
    def dtype(self):
        return self.C.dtype

    @property
    def device(self):
        return self.C.device

    def validate(self):
        """Check the owned state once at construction or an explicit boundary."""
        C = _float_tensor(self.C, "C")
        _positive_integer(self.gene_count, "gene_count")
        if type(self.reference_enabled) is not bool:
            raise TypeError("reference_enabled must be bool")
        if C.ndim != 3 or C.shape[0] < 1 or C.shape[1] < 1 or C.shape[1] != C.shape[2]:
            raise ValueError("C must have nonempty shape [N,p,p]")
        tolerance = 1e-6 if C.dtype == torch.float32 else 1e-11
        if C.requires_grad or not bool(torch.isfinite(C).all()):
            raise ValueError("C must be detached and finite")
        if not torch.allclose(C, C.transpose(-1, -2), atol=tolerance, rtol=tolerance):
            raise ValueError("C must be symmetric")
        if self.reference_enabled:
            for name, value, shape in (
                ("t", self.t, (C.shape[0], self.gene_count, C.shape[1])),
                ("u", self.u, (C.shape[0], self.gene_count)),
            ):
                value = _float_tensor(value, name)
                if value.shape != shape or value.dtype != C.dtype or value.device != C.device:
                    raise ValueError(f"{name} shape/dtype/device must match C and gene_count")
                if value.requires_grad or not bool(torch.isfinite(value).all()):
                    raise ValueError(f"{name} must be detached and finite")
            if bool((self.u < 0).any()):
                raise ValueError("u must be nonnegative")
        elif self.t is not None or self.u is not None:
            raise ValueError("reference-disabled moments cannot contain t/u")
        return self

    def _argument(self, value, shape, name):
        value = _float_tensor(value, name)
        if value.shape != shape or value.dtype != self.dtype or value.device != self.device:
            raise ValueError(f"{name} shape/dtype/device does not match native moments")
        return value

    def predict(self, Q):
        """Return <S_ig,Q_g> as [G,N], without the caller's epsilon offset."""
        G, _, k, _ = self.shape
        Q = self._argument(Q, (G, k, k), "Q")
        p = self.C.shape[-1]
        result = torch.einsum("nab,gab->gn", self.C, Q[:, :p, :p])
        if self.reference_enabled:
            # This also defines the exact linear map for nonsymmetric arguments.
            cross = Q[:, :p, p] + Q[:, p, :p]
            result = result + torch.einsum("ngp,gp->gn", self.t, cross)
            result = result + self.u.T * Q[:, p, p, None]
        return result

    def adjoint(self, R):
        """Return sum_i R_gi*S_ig as [G,k,k]."""
        G, N, k, _ = self.shape
        R = self._argument(R, (G, N), "R")
        p = self.C.shape[-1]
        common = torch.einsum("gn,nab->gab", R, self.C)
        if not self.reference_enabled:
            return common
        result = self.C.new_zeros((G, k, k))
        result[:, :p, :p] = common
        cross = torch.einsum("gn,ngp->gp", R, self.t)
        result[:, :p, p] = cross
        result[:, p, :p] = cross
        result[:, p, p] = (R * self.u.T).sum(-1)
        return result

    def frobenius_squared(self):
        """Exact ||S_ig||_F^2 as [G,N]; no gene-native Gram expansion."""
        common = self.C.square().sum((-2, -1))
        if not self.reference_enabled:
            return common.unsqueeze(0).expand(self.gene_count, -1)
        return common.unsqueeze(0) + 2 * self.t.square().sum(-1).T + self.u.square().T


def concatenate_moments(sequence: Sequence[NativeMoments]) -> NativeMoments:
    """Concatenate native rows/modes while preserving panel and dimensions."""
    sequence = tuple(sequence)
    if not sequence or not all(isinstance(item, NativeMoments) for item in sequence):
        raise ValueError("a nonempty sequence of NativeMoments is required")
    first = sequence[0]
    for item in sequence[1:]:
        if (item.shape[0] != first.shape[0] or item.shape[2:] != first.shape[2:]
                or item.reference_enabled != first.reference_enabled
                or item.dtype != first.dtype or item.device != first.device):
            raise ValueError("moments must share panel, dimensions, reference mode and dtype/device")
    return NativeMoments(
        torch.cat([item.C for item in sequence], dim=0),
        None if not first.reference_enabled else torch.cat([item.t for item in sequence], dim=0),
        None if not first.reference_enabled else torch.cat([item.u for item in sequence], dim=0),
        gene_count=first.gene_count, reference_enabled=first.reference_enabled,
    )


def _compile_inputs(case: AtomicCase, phi, gene_count, gene_chunk, edge_chunk):
    # A deployment H-only proxy may expose precisely these lawful fields while
    # denying target access. Canonical AtomicCase construction owns W validation.
    _positive_integer(gene_count, "gene_count")
    _positive_integer(gene_chunk, "gene_chunk")
    _positive_integer(edge_chunk, "edge_chunk")
    phi = _float_tensor(phi, "phi")
    if phi.ndim != 2 or phi.shape[0] != case.features.shape[0] or phi.shape[1] < 1:
        raise ValueError("phi must have shape [J,p] matching case atoms")
    if phi.device != case.features.device or not bool(torch.isfinite(phi).all()):
        raise ValueError("phi must be finite and share the case device")
    return phi.detach()


def _reference(v, phi, gene_count):
    if v is None:
        return None
    v = _float_tensor(v, "v")
    if v.shape != (phi.shape[0], gene_count) or v.dtype != phi.dtype or v.device != phi.device:
        raise ValueError("v must have shape [J,G] and the phi dtype/device")
    if not bool(torch.isfinite(v).all()) or bool(((v < 0) | (v > 1)).any()):
        raise ValueError("v must be finite and bounded in [0,1]")
    return v.detach()


@torch.no_grad()
def compile_moments(case, phi, v=None, *, gene_count, reference_enabled=False,
                    gene_chunk=32, edge_chunk=256):
    """Compile detached C/t/u with bounded sparse-edge and gene temporaries."""
    if type(reference_enabled) is not bool:
        raise TypeError("reference_enabled must be bool")
    phi = _compile_inputs(case, phi, gene_count, gene_chunk, edge_chunk)
    # The disabled path deliberately does not inspect or touch v.
    v = _reference(v, phi, gene_count) if reference_enabled else None
    N, p = case.n_supports, phi.shape[1]
    C = phi.new_zeros((N, p, p))
    t = phi.new_zeros((N, gene_count, p)) if reference_enabled else None
    u = phi.new_zeros((N, gene_count)) if reference_enabled else None
    for elo in range(0, case.weight.numel(), edge_chunk):
        ehi = elo + edge_chunk
        rows, cols = case.row[elo:ehi], case.col[elo:ehi]
        weights = case.weight[elo:ehi].to(dtype=phi.dtype)
        atoms = phi.index_select(0, cols)
        C.index_add_(0, rows, weights[:, None, None] * atoms[:, :, None] * atoms[:, None, :])
        if v is None:
            continue
        for glo in range(0, gene_count, gene_chunk):
            ghi = min(gene_count, glo + gene_chunk)
            values = v[:, glo:ghi].index_select(0, cols)
            t[:, glo:ghi].index_add_(0, rows,
                (weights[:, None] * values)[:, :, None] * atoms[:, None, :])
            u[:, glo:ghi].index_add_(0, rows, weights[:, None] * values.square())
    return NativeMoments(C, t, u, gene_count=gene_count, reference_enabled=reference_enabled)


@torch.no_grad()
def native_cotangent(case, phi, v, Q, coefficients, *, gene_chunk=32, edge_chunk=256):
    """d/dphi sum_ig coefficients_ig*mu_ig, with Q and coefficients fixed.

    coefficients are already a*error/G; this function adds no normalization.
    Q's final width declares whether a reference coordinate is present. An
    absent v makes its complete derivative contribution exactly zero.
    """
    Q = _float_tensor(Q, "Q")
    if Q.ndim != 3 or Q.shape[0] < 1 or Q.shape[1] != Q.shape[2]:
        raise ValueError("Q must have shape [G,k,k]")
    G = Q.shape[0]
    phi = _compile_inputs(case, phi, G, gene_chunk, edge_chunk)
    p = phi.shape[1]
    if Q.shape[1] not in (p, p + 1) or Q.dtype != phi.dtype or Q.device != phi.device:
        raise ValueError("Q dimensions/dtype/device must match phi and optional reference")
    coefficients = _float_tensor(coefficients, "coefficients")
    if (coefficients.shape != (case.n_supports, G) or coefficients.dtype != phi.dtype
            or coefficients.device != phi.device):
        raise ValueError("coefficients must have shape [N,G] and the phi dtype/device")
    if not bool(torch.isfinite(Q).all()) or not bool(torch.isfinite(coefficients).all()):
        raise ValueError("Q and coefficients must be finite")
    coefficients = coefficients.detach()
    v = _reference(v, phi, G) if Q.shape[1] == p + 1 else None
    B = phi.new_zeros((case.n_supports, p, p))
    for glo in range(0, G, gene_chunk):
        ghi = min(G, glo + gene_chunk)
        A = Q[glo:ghi, :p, :p]
        B.add_(torch.einsum("ng,gab->nab", coefficients[:, glo:ghi], A + A.transpose(-1, -2)))
    result = torch.zeros_like(phi)
    for elo in range(0, case.weight.numel(), edge_chunk):
        ehi = elo + edge_chunk
        rows, cols = case.row[elo:ehi], case.col[elo:ehi]
        weights = case.weight[elo:ehi].to(dtype=phi.dtype)
        atoms = phi.index_select(0, cols)
        edge_gradient = torch.bmm(B.index_select(0, rows), atoms.unsqueeze(-1)).squeeze(-1)
        if v is not None:
            for glo in range(0, G, gene_chunk):
                ghi = min(G, glo + gene_chunk)
                cross = Q[glo:ghi, :p, p] + Q[glo:ghi, p, :p]
                scaled = (coefficients[:, glo:ghi].index_select(0, rows)
                          * v[:, glo:ghi].index_select(0, cols))
                edge_gradient.add_(scaled @ cross)
        result.index_add_(0, cols, weights[:, None] * edge_gradient)
    return result
