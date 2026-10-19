"""Signed rectangular response blocks on a complete, fixed native-slide graph.

Blocks are cached explicitly: edge storage is E*m*K, in addition to the graph.
The arithmetic ledger uses scalar multiply/add term counts, not wall time.
"""
from __future__ import annotations

import math
import torch


def _float64(value, name, *, device=None):
    if type(value) is not torch.Tensor or value.dtype != torch.float64:
        raise ValueError(name + ' must be a float64 tensor')
    if device is not None and value.device != device:
        raise ValueError(name + ' must use the declared operator device')
    if not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(name + ' must be finite')
    return value


def _graph_indices(graph, n, device):
    if type(graph) is not dict or type(graph.get('n_supports')) is not int or graph['n_supports'] != n:
        raise ValueError('Graph must describe the complete original support roster')
    receiver, sender = graph.get('receiver'), graph.get('sender')
    if any(type(x) is not torch.Tensor or x.dtype != torch.int64 or x.ndim != 1
           for x in (receiver, sender)) or receiver.shape != sender.shape:
        raise ValueError('Graph requires equally sized int64 receiver/sender vectors')
    if receiver.numel() and (bool((receiver < 0).any()) or bool((receiver >= n).any())
            or bool((sender < 0).any()) or bool((sender >= n).any())):
        raise ValueError('Graph index outside the full support roster')
    if receiver.numel() and bool((receiver == sender).any()):
        raise ValueError('Self terms belong in self_blocks, not graph edges')
    return receiver.to(device=device), sender.to(device=device)


def _contraction_inputs(inventory, graph, self_coeff, edge_coeff):
    _float64(self_coeff, 'self_coeff')
    _float64(edge_coeff, 'edge_coeff', device=self_coeff.device)
    _float64(inventory, 'inventory')
    if self_coeff.ndim != 3 or any(d < 1 for d in self_coeff.shape):
        raise ValueError('self_coeff[C,m,K] with positive dimensions required')
    c, m, k = self_coeff.shape
    if inventory.ndim != 2 or inventory.shape[0] < 1 or inventory.shape[1] != c:
        raise ValueError('inventory[N,C] must match coefficient morphotypes')
    if tuple(edge_coeff.shape) != (c, c, 3, m, k):
        raise ValueError('edge_coeff[C,C,3,m,K] must match self coefficients')
    if bool((inventory.detach() < 0).any()) or not bool(torch.allclose(
            inventory.detach().sum(dim=1), torch.ones(inventory.shape[0],
                dtype=torch.float64, device=inventory.device), atol=1e-10, rtol=1e-10)):
        raise ValueError('inventory must lie in the declared probability simplex')
    receiver, sender = _graph_indices(graph, inventory.shape[0], self_coeff.device)
    kernels = _float64(graph.get('kernels'), 'graph kernels')
    if tuple(kernels.shape) != (receiver.numel(), 3):
        raise ValueError('Exactly three float64 graph kernels per admitted edge required')
    return inventory.to(device=self_coeff.device), receiver, sender, kernels.to(device=self_coeff.device)


def construction_costs(inventory, graph, self_coeff, edge_coeff):
    """Ledger for the implemented staged contraction, including cached blocks.

No coefficient contraction is performed by this metadata helper. The two
intermediates are E*C*C and E*3*m*K; neither is described as E-only storage.
    """
    _, receiver, _, _ = _contraction_inputs(inventory, graph, self_coeff, edge_coeff)
    n, c = inventory.shape
    _, m, k = self_coeff.shape
    e = receiver.numel()
    return dict(n_supports=n, edges=e, morphotypes=c, kernels=3,
        self_contraction_multiply_terms=n*c*m*k,
        self_contraction_add_terms=n*max(0, c-1)*m*k,
        inventory_pair_multiplications=e*c*c,
        edge_coefficient_multiply_terms=e*c*c*3*m*k,
        edge_coefficient_add_terms=e*max(0, c*c-1)*3*m*k,
        kernel_multiply_terms=e*3*m*k,
        kernel_add_terms=e*2*m*k,
        context_scale_multiplications=e*m*k,
        self_block_elements=n*m*k, cached_edge_block_elements=e*m*k,
        inventory_pair_intermediate_elements=e*c*c,
        coefficient_intermediate_elements=e*3*m*k,
        kernel_product_intermediate_elements=e*3*m*k,
        dtype_bytes=8, counting_convention='scalar arithmetic terms; autograd backward unmeasured')


def response_blocks(inventory, graph, self_coeff, edge_coeff, context_scale=1.):
    """Contract c_receiver,a*c_sender,b*k_l*U_ab_l without sign constraints.

context_scale modulates the nonself context contribution; the explicit self
response remains separate. Both receiver and sender inventory paths retain
their derivatives. Graph/kernel transfers to coefficient device are explicit.
    """
    c, receiver, sender, kernels = _contraction_inputs(inventory, graph, self_coeff, edge_coeff)
    if type(context_scale) is torch.Tensor:
        _float64(context_scale, 'context_scale', device=self_coeff.device)
        if context_scale.ndim != 0:
            raise ValueError('context_scale must be scalar')
        scale = context_scale
    elif type(context_scale) in (int, float) and math.isfinite(context_scale):
        scale = self_coeff.new_tensor(context_scale)
    else:
        raise ValueError('Finite scalar context_scale required')
    self_blocks = torch.einsum('nc,cmk->nmk', c, self_coeff)
    pairs = c.index_select(0, receiver).unsqueeze(2) * c.index_select(0, sender).unsqueeze(1)
    by_kernel = torch.einsum('eab,ablmk->elmk', pairs, edge_coeff)
    edge_blocks = (by_kernel * kernels[:, :, None, None]).sum(dim=1) * scale
    return self_blocks, edge_blocks


def _checked_blocks(self_blocks, edge_blocks, graph):
    _float64(self_blocks, 'self_blocks')
    _float64(edge_blocks, 'edge_blocks', device=self_blocks.device)
    if self_blocks.ndim != 3 or any(d < 1 for d in self_blocks.shape):
        raise ValueError('self_blocks[N,m,K] with positive dimensions required')
    n, m, k = self_blocks.shape
    receiver, sender = _graph_indices(graph, n, self_blocks.device)
    if tuple(edge_blocks.shape) != (receiver.numel(), m, k):
        raise ValueError('edge_blocks[E,m,K] must match the fixed graph and self blocks')
    return n, m, k, receiver, sender


def _apply(self_blocks, edge_blocks, receiver, sender, z):
    result = torch.einsum('nmk,nk->nm', self_blocks, z)
    messages = torch.einsum('emk,ek->em', edge_blocks, z.index_select(0, sender))
    return result.index_add(0, receiver, messages)


def _adjoint(self_blocks, edge_blocks, receiver, sender, v):
    result = torch.einsum('nmk,nm->nk', self_blocks, v)
    messages = torch.einsum('emk,em->ek', edge_blocks, v.index_select(0, receiver))
    return result.index_add(0, sender, messages)


def apply_response(self_blocks, edge_blocks, graph, z):
    n, _, k, receiver, sender = _checked_blocks(self_blocks, edge_blocks, graph)
    _float64(z, 'z', device=self_blocks.device)
    if tuple(z.shape) != (n, k):
        raise ValueError('Molecular coordinates must have full-slide shape [N,K]')
    return _apply(self_blocks, edge_blocks, receiver, sender, z)


def adjoint_response(self_blocks, edge_blocks, graph, v):
    n, m, _, receiver, sender = _checked_blocks(self_blocks, edge_blocks, graph)
    _float64(v, 'v', device=self_blocks.device)
    if tuple(v.shape) != (n, m):
        raise ValueError('Response observations must have full-slide shape [N,m]')
    return _adjoint(self_blocks, edge_blocks, receiver, sender, v)
