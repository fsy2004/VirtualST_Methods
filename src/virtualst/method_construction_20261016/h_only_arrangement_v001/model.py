"""Float64 CPU fields and raw product-profile scores for H-only arrangement.

Only the conditional second-moment ratio is released.  The field's ``a`` is
not a calibrated captured-count mean.  Loss weights are supplied by the fitting
owner; this module neither selects quartets nor normalizes their count mass.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _positive_int(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} must be an exact {"nonnegative" if zero else "positive"} integer')
    return value


def _float_tensor(value, name, *, ndim=None):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
            or value.device.type != 'cpu' or (ndim is not None and value.ndim != ndim)
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f'{name} must be a finite float64 CPU tensor')
    return value


def _field(a, u):
    _float_tensor(a, 'a', ndim=2); _float_tensor(u, 'u', ndim=3)
    if a.shape[0] < 1 or a.shape[1] < 2 or u.shape[:2] != a.shape:
        raise ValueError('Shared support/gene field shapes [n,G] and [n,G,r], G>=2, required')


def _queries(indices, k, n, n_genes):
    if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64
            or indices.device.type != 'cpu' or indices.ndim != 2 or indices.shape[1] != 4):
        raise ValueError('Quartet indices must be an int64 CPU tensor [Q,4] in i,j,g,h order')
    _float_tensor(k, 'kernel entries', ndim=1)
    if k.shape != (indices.shape[0],):
        raise ValueError('One fixed kernel entry per quartet required')
    i, j, g, h = indices.unbind(dim=1)
    if (bool((indices < 0).any()) or bool((i >= n).any()) or bool((j >= n).any())
            or bool((g >= n_genes).any()) or bool((h >= n_genes).any())
            or bool((i == j).any()) or bool((g == h).any())):
        raise ValueError('In-range distinct support and distinct gene indices required')
    # Kernel provenance/PSD and the local query domain are the contract owner's
    # responsibility.  These functions consume only its aligned finite entries.
    return i, j, g, h


def quartet_scores(a, u, indices, k):
    """Exact log moment contrast and sigmoid, with no latent-state sampling."""
    _field(a, u)
    i, j, g, h = _queries(indices, k, a.shape[0], a.shape[1])
    T = (a[i, g] + a[j, h] - a[i, h] - a[j, g]
         + k * ((u[i, g] * u[j, h]).sum(dim=-1)
                - (u[i, h] * u[j, g]).sum(dim=-1)))
    if not bool(torch.isfinite(T).all()):
        raise FloatingPointError('Arrangement contrast exceeds finite numeric representation')
    return T, torch.sigmoid(T)


def _profile_inputs(T, A, B, weights):
    for name, value in (('T', T), ('A', A), ('B', B)):
        _float_tensor(value, name, ndim=1)
    if A.shape != T.shape or B.shape != T.shape or bool((A < 0).any()) or bool((B < 0).any()):
        raise ValueError('Aligned nonnegative raw product channels required')
    if weights is not None:
        _float_tensor(weights, 'weights', ndim=1)
        if weights.shape != T.shape or bool((weights < 0).any()):
            raise ValueError('Aligned nonnegative predeclared weights required')


def product_profile_loss(T, A, B, weights=None):
    """Raw sum of A*softplus(-T)+B*softplus(T), optionally weighted.

    Zero/zero rows remain present with exactly zero contribution.  There is no
    division by A+B, label conversion, pseudo-count, or weight normalization.
    """
    _profile_inputs(T, A, B, weights)
    terms = A * F.softplus(-T) + B * F.softplus(T)
    result = (terms if weights is None else weights * terms).sum()
    if not bool(torch.isfinite(result)):
        raise FloatingPointError('Raw product-profile loss exceeds finite numeric representation')
    return result


def product_profile_derivative(T, A, B, weights=None):
    """Explicit d loss/dT; stable form of (A+B)*sigmoid(T)-A."""
    _profile_inputs(T, A, B, weights)
    result = B * torch.sigmoid(T) - A * torch.sigmoid(-T)
    if weights is not None:
        result = result * weights
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('Product-profile derivative exceeds finite numeric representation')
    return result


def quartet_output_gradients(a, u, indices, k, dT):
    """Explicit scatter-add chain rule into a/u, including repeated quartets.

    dT is the caller's loss derivative, including its fixed risk coefficients.
    Returned gradients are numerical tensors detached from autograd.
    """
    _field(a, u)
    i, j, g, h = _queries(indices, k, a.shape[0], a.shape[1])
    _float_tensor(dT, 'dT', ndim=1)
    if dT.shape != k.shape:
        raise ValueError('One finite derivative per quartet required')
    with torch.no_grad():
        da, du = torch.zeros_like(a), torch.zeros_like(u)
        for row, gene, sign in ((i, g, 1), (j, h, 1), (i, h, -1), (j, g, -1)):
            da.index_put_((row, gene), sign * dT, accumulate=True)
        if u.shape[2]:
            w = (k * dT)[:, None]
            for row, gene, partner_row, partner_gene, sign in (
                    (i, g, j, h, 1), (j, h, i, g, 1),
                    (i, h, j, g, -1), (j, g, i, h, -1)):
                du.index_put_((row, gene), sign * w * u[partner_row, partner_gene], accumulate=True)
    if not bool(torch.isfinite(da).all()) or not bool(torch.isfinite(du).all()):
        raise FloatingPointError('Output scatter gradients exceed finite numeric representation')
    return da, du


def _dimensions(input_dim, n_genes, width, seed):
    _positive_int(input_dim, 'input_dim'); _positive_int(n_genes, 'n_genes')
    _positive_int(width, 'width')
    if n_genes < 2:
        raise ValueError('At least two catalogue genes required')
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise ValueError('seed must be an exact integer in [0,2**63)')


def _encoder(input_dim, width):
    return nn.Sequential(nn.Linear(input_dim, width, dtype=torch.float64, device='cpu'), nn.SiLU(),
                         nn.Linear(width, width, dtype=torch.float64, device='cpu'), nn.SiLU())


class ArrangementNet(nn.Module):
    """Shared two-layer H encoder with all-gene a/u outputs; rank0 is mean-only."""
    def __init__(self, input_dim, n_genes, width=64, rank=4, seed=20261017):
        super().__init__()
        _dimensions(input_dim, n_genes, width, seed); _positive_int(rank, 'rank', zero=True)
        self.input_dim, self.n_genes, self.width, self.rank, self.seed = input_dim, n_genes, width, rank, seed
        # Restore the caller's CPU RNG; construction has deterministic local
        # initialization and does not seed an unrelated scientific computation.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
            self.encoder = _encoder(input_dim, width)
            self.a_head = nn.Linear(width, n_genes, dtype=torch.float64, device='cpu')
            self.u_head = None if rank == 0 else nn.Linear(width, n_genes * rank,
                                                          dtype=torch.float64, device='cpu')
            if self.u_head is not None:
                nn.init.normal_(self.u_head.weight, mean=0., std=.01)
                nn.init.normal_(self.u_head.bias, mean=0., std=.01)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, H):
        _float_tensor(H, 'H', ndim=2)
        if H.shape[0] < 1 or H.shape[1] != self.input_dim:
            raise ValueError('Complete H-only support descriptors with declared input width required')
        z = self.encoder(H)
        a = self.a_head(z)
        u = (a.new_empty((len(H), self.n_genes, 0)) if self.u_head is None
             else self.u_head(z).reshape(len(H), self.n_genes, self.rank))
        _field(a, u)
        return a, u


class AntisymmetricDirectNet(nn.Module):
    """Shared H encoder plus a free pair head, antisymmetrized in both axes.

    F receives (z_i,z_j,onehot_g,onehot_h,K_ij), has one width-sized SiLU hidden
    layer, and returns a scalar.  Its extra pair capacity is explicit in the
    exact parameter_count; it need not correspond to a coherent latent field.
    """
    def __init__(self, input_dim, n_genes, width=64, seed=20261017):
        super().__init__()
        _dimensions(input_dim, n_genes, width, seed)
        self.input_dim, self.n_genes, self.width, self.seed = input_dim, n_genes, width, seed
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
            self.encoder = _encoder(input_dim, width)
            self.pair_head = nn.Sequential(
                nn.Linear(2 * width + 2 * n_genes + 1, width, dtype=torch.float64, device='cpu'),
                nn.SiLU(), nn.Linear(width, 1, dtype=torch.float64, device='cpu'))

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def encode(self, H):
        _float_tensor(H, 'H', ndim=2)
        if H.shape[0] < 1 or H.shape[1] != self.input_dim:
            raise ValueError('Complete H-only support descriptors with declared input width required')
        z = self.encoder(H)
        return _float_tensor(z, 'encoded H', ndim=2)

    def scores_from_encoded(self, encoded, indices, k):
        _float_tensor(encoded, 'encoded H', ndim=2)
        if encoded.shape[0] < 1 or encoded.shape[1] != self.width:
            raise ValueError('Declared complete-support encoded H width required')
        i, j, g, h = _queries(indices, k, len(encoded), self.n_genes)
        def score(first, second, gene1, gene2):
            values = torch.cat((encoded[first], encoded[second],
                F.one_hot(gene1, self.n_genes).to(dtype=torch.float64),
                F.one_hot(gene2, self.n_genes).to(dtype=torch.float64), k[:, None]), dim=1)
            return self.pair_head(values).squeeze(-1)
        T = (score(i, j, g, h) - score(j, i, g, h)
             - score(i, j, h, g) + score(j, i, h, g)) / 4
        if not bool(torch.isfinite(T).all()):
            raise FloatingPointError('Direct arrangement contrast exceeds finite numeric representation')
        return T, torch.sigmoid(T)

    def forward(self, H, indices, k):
        return self.scores_from_encoded(self.encode(H), indices, k)
