"""Exact hidden-tree inference compiled into depth/degree tensor passes.

Topology compilation is detached CPU metadata and is reusable across parameter
updates for one image. Runtime inference has no Python loop over individual
nodes or siblings: upward/prior passes loop over depths, and the posterior
outside pass loops over depth and parent-degree buckets. A star stores one
``[1, number_of_leaves]`` child bucket, never a square padded adjacency array.

The caller validates the CircuitState and evidence contracts. These functions
also check that a reused topology matches the state's parent and leaf ordering.
They return differentiable CPU float64 results under the same tree-Poisson law.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ChildBucket:
    """Parents of one degree at one depth; children index the following depth."""

    parent_positions: torch.Tensor
    children_positions: torch.Tensor
    edge_indices: torch.Tensor


@dataclass(frozen=True)
class CompiledTree:
    """Detached topology plan; treat its tensors as immutable metadata.

    ``restore_nodes`` and ``restore_edges`` map concatenated depth results back
    to the original topological node/child-edge order. ``restore_children[d]``
    maps concatenated bucket results back to depth ``d + 1`` node order.
    """

    parent: torch.Tensor
    leaf_nodes: torch.Tensor
    nodes_by_depth: tuple[torch.Tensor, ...]
    parent_positions: tuple[torch.Tensor, ...]
    edge_indices: tuple[torch.Tensor, ...]
    leaf_rows: tuple[torch.Tensor, ...]
    leaf_positions: tuple[torch.Tensor, ...]
    child_buckets: tuple[tuple[ChildBucket, ...], ...]
    restore_children: tuple[torch.Tensor, ...]
    restore_nodes: torch.Tensor
    restore_edges: torch.Tensor


def _indices(values):
    return torch.tensor(values, dtype=torch.long)


def compile_tree(parent, leaf_nodes):
    """Validate and snapshot one rooted tree with an exact ordered leaf cover.

    Root is node zero with parent ``-1``; every other parent precedes its child.
    Compilation uses O(V) scalar metadata plus O(V) index storage. Parent degree
    buckets contain exactly V-1 child entries, including highly irregular trees.
    """
    for value, name in ((parent, 'parent'), (leaf_nodes, 'leaf_nodes')):
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or
                value.dtype != torch.long or value.ndim != 1 or value.numel() < 1):
            raise ValueError(f'{name} must be a nonempty one-dimensional CPU long tensor')
    parents, leaves = parent.tolist(), leaf_nodes.tolist()
    v = len(parents)
    if parents[0] != -1 or any(p < 0 or p >= child
                              for child, p in enumerate(parents[1:], 1)):
        raise ValueError('root parent must be -1 and other parents precede children')
    actual_leaves = set(range(v)) - set(parents[1:])
    if len(set(leaves)) != len(leaves) or set(leaves) != actual_leaves:
        raise ValueError('leaf_nodes must uniquely cover exactly all tree leaves')

    depths = [0] * v
    children = [[] for _ in range(v)]
    levels = [[0]]
    for child, p in enumerate(parents[1:], 1):
        depths[child] = depths[p] + 1
        while len(levels) <= depths[child]:
            levels.append([])
        levels[depths[child]].append(child)
        children[p].append(child)
    positions = [0] * v
    for nodes in levels:
        for position, node in enumerate(nodes):
            positions[node] = position
    leaf_row_by_node = {node: row for row, node in enumerate(leaves)}
    leaf_rows, leaf_positions = [], []
    parent_positions, edge_indices = [], []
    child_buckets, restore_children = [], []
    for depth, nodes in enumerate(levels):
        parent_positions.append(_indices([positions[parents[node]] for node in nodes]
                                         if depth else []))
        edge_indices.append(_indices([node - 1 for node in nodes] if depth else []))
        leaf_rows.append(_indices([leaf_row_by_node[node] for node in nodes
                                   if node in leaf_row_by_node]))
        leaf_positions.append(_indices([positions[node] for node in nodes
                                        if node in leaf_row_by_node]))
        by_degree = {}
        for node in nodes:
            degree = len(children[node])
            if degree:
                by_degree.setdefault(degree, []).append(node)
        buckets = []
        flat_children = []
        for degree in sorted(by_degree):
            bucket_nodes = by_degree[degree]
            child_positions = [[positions[child] for child in children[node]]
                               for node in bucket_nodes]
            buckets.append(ChildBucket(
                _indices([positions[node] for node in bucket_nodes]),
                _indices(child_positions),
                _indices([[child - 1 for child in children[node]]
                          for node in bucket_nodes]),
            ))
            flat_children.extend(position for row in child_positions for position in row)
        child_buckets.append(tuple(buckets))
        restore_children.append(_indices(flat_children).argsort())
    ordered_nodes = _indices([node for nodes in levels for node in nodes])
    ordered_edges = _indices([node - 1 for nodes in levels[1:] for node in nodes])
    return CompiledTree(
        parent.detach().clone(), leaf_nodes.detach().clone(),
        tuple(_indices(nodes) for nodes in levels), tuple(parent_positions),
        tuple(edge_indices), tuple(leaf_rows), tuple(leaf_positions),
        tuple(child_buckets), tuple(restore_children), ordered_nodes.argsort(),
        ordered_edges.argsort(),
    )


def _check_topology(state, topology):
    if (not isinstance(topology, CompiledTree) or
            not isinstance(state.parent, torch.Tensor) or
            not isinstance(state.leaf_nodes, torch.Tensor) or
            state.parent.device.type != 'cpu' or state.leaf_nodes.device.type != 'cpu' or
            state.parent.dtype != torch.long or state.leaf_nodes.dtype != torch.long or
            not torch.equal(state.parent, topology.parent) or
            not torch.equal(state.leaf_nodes, topology.leaf_nodes) or
            state.log_rate.shape[0] != topology.leaf_nodes.numel() or
            tuple(state.log_transition.shape) !=
            (topology.parent.numel() - 1, state.log_root.numel(), state.log_root.numel())):
        raise ValueError('compiled topology does not match state parent/leaf_nodes/shapes')


def _logsumexp(value, dim):
    """Use the zero derivative for slices containing only impossible states.

    torch.logsumexp returns the correct -inf value for those slices but its
    derivative is NaN. Such slices are constant zero probability under a valid
    structural-zero model; excluding them keeps reachable-state gradients finite.
    """
    impossible = torch.isneginf(value).all(dim=dim, keepdim=True)
    safe = torch.where(impossible, torch.zeros_like(value), value)
    result = torch.logsumexp(safe, dim=dim)
    return torch.where(impossible.squeeze(dim), -torch.inf, result)


def _prior_depths(state, topology):
    values = [state.log_root[None, :]]
    for depth in range(1, len(topology.nodes_by_depth)):
        parent = values[-1][topology.parent_positions[depth]]
        transition = state.log_transition[topology.edge_indices[depth]]
        values.append(_logsumexp(parent[:, :, None] + transition, 1))
    return values


def prior_logs(state, topology):
    """Hidden-state log prior [V,K], retaining structural-zero and tiny mass."""
    _check_topology(state, topology)
    return torch.cat(_prior_depths(state, topology), 0)[topology.restore_nodes]


def _zero_log_prob(state):
    # Empty evidence is exactly normalized; every parameter keeps a zero path.
    return (torch.logsumexp(state.log_root, -1) * 0 +
            torch.logsumexp(state.log_transition, -1).sum() * 0 +
            state.log_rate[:, :, :0].sum())


def _leaf_scores(state, counts, mask):
    rows, genes = mask.nonzero(as_tuple=True)
    # Missing NaNs never enter Poisson arithmetic; observed zeros remain selected.
    y = counts[rows, genes].to(dtype=torch.float64)
    eta = state.log_rate[rows, :, genes]
    selected = y[:, None] * eta - eta.exp() - torch.lgamma(y[:, None] + 1)
    scores = eta.new_zeros((state.log_rate.shape[0], state.log_root.numel()))
    scores = scores.index_add(0, rows, selected)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('observed Poisson log likelihood exceeds float64 range')
    return scores


def _upward(state, counts, mask, topology):
    leaf_scores = _leaf_scores(state, counts, mask)
    depth_count, k = len(topology.nodes_by_depth), state.log_root.numel()
    upward, messages = [None] * depth_count, [None] * depth_count
    for depth in reversed(range(depth_count)):
        value = state.log_rate.new_zeros((topology.nodes_by_depth[depth].numel(), k))
        value = value.index_add(0, topology.leaf_positions[depth],
                                leaf_scores[topology.leaf_rows[depth]])
        if depth + 1 < depth_count:
            value = value.index_add(0, topology.parent_positions[depth + 1],
                                    messages[depth + 1])
        upward[depth] = value
        if depth:
            transition = state.log_transition[topology.edge_indices[depth]]
            messages[depth] = _logsumexp(transition + value[:, None, :], 2)
    evidence = _logsumexp(state.log_root + upward[0][0], 0)
    return upward, messages, evidence


def log_prob(state, counts, mask, topology):
    """Exact scalar masked count log probability; caller validates evidence."""
    _check_topology(state, topology)
    if not bool(mask.any()):
        return _zero_log_prob(state)
    return _upward(state, counts, mask, topology)[-1]


def posterior_logs(state, counts, mask, topology):
    """Return (log evidence, node log marginals [V,K], edge marginals [V-1,K,K]).

    Each parent-degree bucket forms exclusive prefix and suffix sibling sums.
    This avoids sum-minus-child cancellation and -inf-minus--inf, and performs
    O(V K**2 + N K G) arithmetic without a degree-squared sibling expansion.
    """
    _check_topology(state, topology)
    if not bool(mask.any()):
        nodes = torch.cat(_prior_depths(state, topology), 0)[topology.restore_nodes]
        # Log-domain multiplication also preserves tiny reachable edge mass.
        edges = (nodes[topology.parent[1:], :, None] + state.log_transition).exp()
        return _zero_log_prob(state), nodes, edges
    upward, messages, evidence = _upward(state, counts, mask, topology)
    outside = [state.log_root[None, :]]
    edge_depths = []
    for depth in range(len(topology.nodes_by_depth) - 1):
        next_outside, next_edges = [], []
        for bucket in topology.child_buckets[depth]:
            child = bucket.children_positions
            incoming = messages[depth + 1][child]
            zero = torch.zeros_like(incoming[:, :1])
            prefix = torch.cat((zero, incoming[:, :-1].cumsum(1)), 1)
            suffix = torch.cat((incoming[:, 1:].flip(1).cumsum(1).flip(1), zero), 1)
            cavity = outside[depth][bucket.parent_positions, None, :] + prefix + suffix
            transition = state.log_transition[bucket.edge_indices]
            child_outside = _logsumexp(cavity[:, :, :, None] + transition, 2)
            joint = (cavity[:, :, :, None] + transition +
                     upward[depth + 1][child][:, :, None, :])
            edge = joint.flatten(2).softmax(2).reshape_as(joint)
            next_outside.append(child_outside.flatten(0, 1))
            next_edges.append(edge.flatten(0, 1))
        restore = topology.restore_children[depth]
        outside.append(torch.cat(next_outside, 0)[restore])
        edge_depths.append(torch.cat(next_edges, 0)[restore])
    node_depths = [(outer + inner).log_softmax(1)
                   for outer, inner in zip(outside, upward)]
    nodes = torch.cat(node_depths, 0)[topology.restore_nodes]
    edges = (torch.cat(edge_depths, 0)[topology.restore_edges] if edge_depths
             else state.log_transition.exp())
    return evidence, nodes, edges
