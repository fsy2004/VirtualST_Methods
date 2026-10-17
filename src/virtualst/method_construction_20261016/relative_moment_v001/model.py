"""CPU float64 association heads for the full relative-moment quotient.

Initialization uses a private generator. These heads return centered G-by-G
association logits, including same-gene cross-support cells; they return no
old orientation probabilities or molecular marginal predictions.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

MAX_STATE_BYTES = 64 * 1024 ** 2


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(name + ' must be an exact bounded integer')
    return value


def _generator(seed):
    _integer(seed, 'seed', 0)
    if seed >= 2 ** 63:
        raise ValueError('seed must be below 2**63')
    return torch.Generator(device='cpu').manual_seed(seed)


def _real_tensor(value, name, ndim=None):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
            or value.dtype != torch.float64 or (ndim is not None and value.ndim != ndim)
            or not bool(torch.isfinite(value).all())):
        raise ValueError(name + ' must be a finite CPU float64 tensor of the declared shape')
    return value


def _edge_inputs(values, edges, k):
    _real_tensor(values, 'support values')
    if (not isinstance(edges, torch.Tensor) or edges.device.type != 'cpu'
            or edges.dtype not in (torch.int32, torch.int64) or edges.ndim != 2
            or edges.shape[1] != 2 or bool((edges < 0).any())
            or bool((edges >= len(values)).any())):
        raise ValueError('Exact in-catalogue CPU integer E-by-2 support indices required')
    _real_tensor(k, 'overlap values', 1)
    if k.shape != (len(edges),) or bool((k < 0).any()) or bool((k > 1 + 1e-14).any()):
        raise ValueError('One normalized nonnegative overlap value per edge required')
    return edges[:, 0].long(), edges[:, 1].long()


def double_center(matrix):
    """C B C, with elementwise gene axes in the final two dimensions."""
    _real_tensor(matrix, 'association matrix')
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2] or matrix.shape[-1] < 2:
        raise ValueError('Square full gene matrices with G >= 2 required')
    return (matrix - matrix.mean(dim=-2, keepdim=True)
            - matrix.mean(dim=-1, keepdim=True) + matrix.mean(dim=(-2, -1), keepdim=True))


def center_gene_loadings(values):
    _real_tensor(values, 'gene loadings')
    if values.ndim < 2 or values.shape[-2] < 2 or values.shape[-1] < 1:
        raise ValueError('Gene-by-positive-rank loading arrays required')
    return values - values.mean(dim=-2, keepdim=True)


class _LocalLinear(nn.Module):
    """Linear layer whose constructor never consumes the global torch RNG."""
    def __init__(self, input_dim, output_dim, generator, *, head=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((output_dim, input_dim), dtype=torch.float64))
        self.bias = nn.Parameter(torch.empty(output_dim, dtype=torch.float64))
        bound = (0.05 if head else 1.0) / math.sqrt(input_dim)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound, generator=generator)
            self.bias.uniform_(-bound, bound, generator=generator)

    def forward(self, values):
        return F.linear(values, self.weight, self.bias)


def _encoder(input_dim, width, generator):
    return nn.Sequential(_LocalLinear(input_dim, width, generator), nn.SiLU(),
                         _LocalLinear(width, width, generator), nn.SiLU())


def _dimensions(input_dim, n_genes, width, rank=0, *, direct=False):
    for key, value, minimum in (('input_dim', input_dim, 1), ('n_genes', n_genes, 2),
                                ('width', width, 1), ('rank', rank, 0)):
        _integer(value, key, minimum)
    shared = (input_dim + 1) * width + (width + 1) * width
    count = shared + ((2 * width + 2) * width + (width + 1) * n_genes ** 2
                      if direct else (width + 1) * n_genes * rank)
    if 8 * count > MAX_STATE_BYTES:
        raise ValueError('Association architecture exceeds the numerical state cap')


class CenteredKernelNet(nn.Module):
    """H -> centered U; D_ij = K_ij U_i U_j.T has a PSD block representative."""
    def __init__(self, input_dim, n_genes, width=16, rank=2, seed=20261017):
        super().__init__()
        _dimensions(input_dim, n_genes, width, rank)
        _integer(rank, 'rank', 1)
        generator = _generator(seed)
        self.architecture = dict(mode='field', input_dim=input_dim, n_genes=n_genes,
                                 width=width, rank=rank, seed=seed)
        self.encoder = _encoder(input_dim, width, generator)
        self.head = _LocalLinear(width, n_genes * rank, generator, head=True)

    def forward(self, X):
        _real_tensor(X, 'H descriptor', 2)
        if X.shape[1] != self.architecture['input_dim']:
            raise ValueError('H descriptor width differs from the architecture')
        values = self.head(self.encoder(X)).reshape(len(X), self.architecture['n_genes'],
                                                     self.architecture['rank'])
        return center_gene_loadings(values)

    def edge_logits(self, U, edges, k):
        i, j = _edge_inputs(U, edges, k)
        if U.ndim != 3 or U.shape[1:] != (self.architecture['n_genes'], self.architecture['rank']):
            raise ValueError('Exact support-by-gene-by-rank loadings required')
        U = center_gene_loadings(U)
        return k[:, None, None] * torch.bmm(U[i], U[j].transpose(1, 2))

    parameter_count = property(lambda self: parameter_count(self))


class EndpointTransposeDirectNet(nn.Module):
    """Flexible F_ij, symmetrized only as (F_ij + F_ji.T)/2, then centered."""
    def __init__(self, input_dim, n_genes, width=16, seed=20261017):
        super().__init__()
        _dimensions(input_dim, n_genes, width, direct=True)
        generator = _generator(seed)
        self.architecture = dict(mode='direct_pair', input_dim=input_dim, n_genes=n_genes,
                                 width=width, rank=0, seed=seed)
        self.encoder = _encoder(input_dim, width, generator)
        self.pair_hidden = _LocalLinear(2 * width + 1, width, generator)
        self.pair_head = _LocalLinear(width, n_genes ** 2, generator, head=True)

    def encode(self, X):
        _real_tensor(X, 'H descriptor', 2)
        if X.shape[1] != self.architecture['input_dim']:
            raise ValueError('H descriptor width differs from the architecture')
        return self.encoder(X)

    def scores_from_encoded(self, z, edges, k):
        i, j = _edge_inputs(z, edges, k)
        if z.ndim != 2 or z.shape[1] != self.architecture['width']:
            raise ValueError('Exact encoded H width required')
        def ordered(a, b):
            pair = torch.cat((z[a], z[b], k[:, None]), dim=1)
            return self.pair_head(F.silu(self.pair_hidden(pair))).reshape(
                len(edges), self.architecture['n_genes'], self.architecture['n_genes'])
        return double_center(0.5 * (ordered(i, j) + ordered(j, i).transpose(1, 2)))

    def forward(self, X, edges, k):
        return self.scores_from_encoded(self.encode(X), edges, k)

    parameter_count = property(lambda self: parameter_count(self))


class LearnedConstantAssociation(nn.Module):
    """One H-independent symmetric centered full matrix, with G**2 parameters."""
    def __init__(self, n_genes, seed=20261017):
        super().__init__()
        _integer(n_genes, 'n_genes', 2); _generator(seed)
        if 8 * n_genes ** 2 > MAX_STATE_BYTES:
            raise ValueError('Constant association exceeds the numerical state cap')
        self.architecture = dict(mode='constant', input_dim=0, n_genes=n_genes,
                                 width=0, rank=0, seed=seed)
        self.raw = nn.Parameter(torch.zeros((n_genes, n_genes), dtype=torch.float64))

    def forward(self, n_edges):
        _integer(n_edges, 'n_edges', 0)
        return double_center(0.5 * (self.raw + self.raw.T)).expand(n_edges, -1, -1)

    parameter_count = property(lambda self: parameter_count(self))


class FixedZeroAssociation(nn.Module):
    """Prospective unfitted D=0 null; no parameters and no optimizer work."""
    def __init__(self, n_genes):
        super().__init__(); _integer(n_genes, 'n_genes', 2)
        if 8 * n_genes ** 2 > MAX_STATE_BYTES:
            raise ValueError('Zero association exceeds the numerical state cap')
        self.architecture = dict(mode='zero', input_dim=0, n_genes=n_genes,
                                 width=0, rank=0, seed=0)

    def forward(self, n_edges):
        _integer(n_edges, 'n_edges', 0)
        return torch.zeros((n_edges, self.architecture['n_genes'],
                            self.architecture['n_genes']), dtype=torch.float64)

    parameter_count = property(lambda self: parameter_count(self))


def pair_logits(model, X, edges, k):
    """Shared full-table score seam, with exact finite-family dispatch."""
    _real_tensor(X, 'H descriptor', 2); _edge_inputs(X, edges, k)
    if type(model) is CenteredKernelNet:
        return model.edge_logits(model(X), edges, k)
    if type(model) is EndpointTransposeDirectNet:
        return model(X, edges, k)
    if type(model) in (LearnedConstantAssociation, FixedZeroAssociation):
        return model(len(edges))
    raise TypeError('A declared relative-moment association model is required')


def parameter_count(model):
    return sum(value.numel() for value in model.parameters())
