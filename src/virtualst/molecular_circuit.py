"""Differentiable hidden-tree Poisson count inference on a fixed support.

Root and transitions are normalized log probabilities. Each support row is one
tree leaf, with state-conditional gene rates supplied by an image-only model.
Evidence-conditioned means are a training-side operation; ``mean`` uses only
the supplied circuit state. All arithmetic is CPU float64 and log-space tree
messages cost O(V K**2 + N K G), without hidden-assignment enumeration.
"""
from dataclasses import dataclass

import torch
from . import compiled_circuit


@dataclass(frozen=True)
class CircuitState:
    log_root: torch.Tensor
    log_transition: torch.Tensor
    log_rate: torch.Tensor
    parent: torch.Tensor
    leaf_nodes: torch.Tensor
    topology: compiled_circuit.CompiledTree | None = None


@dataclass(frozen=True)
class CircuitPosterior:
    log_prob: torch.Tensor
    node_marginals: torch.Tensor
    edge_marginals: torch.Tensor
    log_node_marginals: torch.Tensor | None = None


def _tensor(value, name, dtype):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or
            value.dtype != dtype):
        raise ValueError(f'{name} must be a CPU {dtype} tensor')


def _normalized(log_probs, name):
    # Zero probability states/edges may have -inf; every row must retain mass.
    if bool(torch.isnan(log_probs).any() or torch.isposinf(log_probs).any()):
        raise ValueError(f'{name} contains NaN or positive infinity')
    normalizer = torch.logsumexp(log_probs, dim=-1)
    if (not bool(torch.isfinite(normalizer).all()) or
            not bool(torch.allclose(normalizer, torch.zeros_like(normalizer),
                                    rtol=0, atol=1e-10))):
        raise ValueError(f'{name} must contain normalized log probabilities')


def validate_state(state):
    """Reject invalid tensor, topology, support, normalization or rate contracts."""
    if not isinstance(state, CircuitState):
        raise ValueError('a CircuitState is required')
    for name in ('log_root', 'log_transition', 'log_rate'):
        _tensor(getattr(state, name), name, torch.float64)
    for name in ('parent', 'leaf_nodes'):
        _tensor(getattr(state, name), name, torch.long)
    if state.log_root.ndim != 1 or state.log_root.numel() < 1:
        raise ValueError('log_root must have positive shape [K]')
    if state.parent.ndim != 1 or state.parent.numel() < 1:
        raise ValueError('parent must have positive shape [V]')
    v, k = state.parent.numel(), state.log_root.numel()
    if tuple(state.log_transition.shape) != (v - 1, k, k):
        raise ValueError('log_transition must have shape [V-1,K,K]')
    if (state.log_rate.ndim != 3 or state.log_rate.shape[0] < 1 or
            state.log_rate.shape[1] != k or state.log_rate.shape[2] < 1):
        raise ValueError('log_rate must have positive shape [N,K,G]')
    n = state.log_rate.shape[0]
    if tuple(state.leaf_nodes.shape) != (n,):
        raise ValueError('leaf_nodes must have shape [N]')
    parents = state.parent.tolist()
    if parents[0] != -1 or any(p < 0 or p >= child
                              for child, p in enumerate(parents[1:], 1)):
        raise ValueError('root parent must be -1 and other parents precede children')
    actual_leaves = set(range(v)) - set(parents[1:])
    leaves = state.leaf_nodes.tolist()
    if len(set(leaves)) != n or set(leaves) != actual_leaves:
        raise ValueError('leaf_nodes must uniquely cover exactly all tree leaves')
    _normalized(state.log_root, 'log_root')
    _normalized(state.log_transition, 'log_transition')
    rates = state.log_rate.exp()
    if (not bool(torch.isfinite(state.log_rate).all()) or
            not bool(torch.isfinite(rates).all()) or not bool((rates > 0).all())):
        raise ValueError('log_rate must exponentiate to finite strictly positive rates')


def _children(state):
    children = [[] for _ in range(state.parent.numel())]
    for child, parent in enumerate(state.parent.tolist()[1:], 1):
        children[parent].append(child)
    return children


def _prior_logs(state):
    logs = [state.log_root]
    for child in range(1, state.parent.numel()):
        parent = int(state.parent[child])
        logs.append(torch.logsumexp(logs[parent][:, None] +
                                    state.log_transition[child - 1], dim=0))
    return torch.stack(logs)


def prior_log_marginals(state):
    """Return log priors without losing tiny state mass before rate weighting."""
    validate_state(state)
    if state.topology is not None:
        return compiled_circuit.prior_logs(state, state.topology)
    return _prior_logs(state)


def prior_marginals(state):
    """Return hidden-state prior probabilities in topological node order [V,K]."""
    return prior_log_marginals(state).exp()


def _validate_evidence(state, counts, observed):
    if (not isinstance(counts, torch.Tensor) or counts.device.type != 'cpu' or
            counts.dtype == torch.bool or counts.is_complex()):
        raise ValueError('counts must be a real CPU tensor')
    if counts.is_floating_point() and counts.dtype != torch.float64:
        raise ValueError('floating counts must use float64')
    _tensor(observed, 'observed', torch.bool)
    shape = (state.log_rate.shape[0], state.log_rate.shape[2])
    if tuple(counts.shape) != shape or tuple(observed.shape) != shape:
        raise ValueError('counts and observed must have shape [N,G]')
    selected = counts[observed]
    if (not bool(torch.isfinite(selected).all()) or
            not bool((selected >= 0).all()) or
            (selected.is_floating_point() and
             not bool((selected == selected.floor()).all()))):
        raise ValueError('observed counts must be finite nonnegative integers')


def _emissions(state, counts, observed):
    emissions = []
    for row in range(state.log_rate.shape[0]):
        # Select first: missing NaNs never enter multiplication or lgamma.
        selected = observed[row]
        y = counts[row, selected].to(dtype=torch.float64)
        eta = state.log_rate[row, :, selected]
        value = (y[None, :] * eta - eta.exp() -
                 torch.lgamma(y[None, :] + 1)).sum(dim=1)
        if not bool(torch.isfinite(value).all()):
            raise ValueError('observed Poisson log likelihood exceeds float64 range')
        emissions.append(value)
    return emissions


def _upward(state, counts, observed):
    children = _children(state)
    emissions = _emissions(state, counts, observed)
    by_node = dict(zip(state.leaf_nodes.tolist(), emissions))
    upward = [None] * state.parent.numel()
    messages = [None] * state.parent.numel()
    for node in reversed(range(state.parent.numel())):
        if children[node]:
            upward[node] = torch.stack([messages[c] for c in children[node]]).sum(0)
        else:
            upward[node] = by_node[node]
        if node:
            messages[node] = torch.logsumexp(
                state.log_transition[node - 1] + upward[node][None, :], dim=1)
    log_prob = torch.logsumexp(state.log_root + upward[0], dim=0)
    return children, upward, messages, log_prob


def _zero_log_prob(state):
    # Exact normalization for empty evidence, retaining zero autograd paths even
    # when normalized probabilities contain -inf and there are no transitions.
    return (torch.logsumexp(state.log_root, -1) * 0 +
            torch.logsumexp(state.log_transition, -1).sum() * 0 +
            state.log_rate[:, :, :0].sum())


def masked_log_prob(state, counts, observed):
    """Log probability of selected count cells, marginalizing all hidden states."""
    validate_state(state)
    _validate_evidence(state, counts, observed)
    if state.topology is not None:
        return compiled_circuit.log_prob(state, counts, observed, state.topology)
    if not bool(observed.any()):
        return _zero_log_prob(state)
    return _upward(state, counts, observed)[-1]


def posterior(state, counts, mask):
    """Return log evidence and node/parent-child posterior probabilities.

    Edge c-1 has axes [parent_state, child_state] for node c. Evidence masks
    select individual support/gene cells; observed zeros contribute likelihood.
    """
    validate_state(state)
    _validate_evidence(state, counts, mask)
    if state.topology is not None:
        log_prob, node_logs, edges = compiled_circuit.posterior_logs(state, counts, mask, state.topology)
        return CircuitPosterior(log_prob, node_logs.exp(), edges, node_logs)
    v, k = state.parent.numel(), state.log_root.numel()
    if not bool(mask.any()):
        node_logs = _prior_logs(state)
        nodes = node_logs.exp()
        edges = [nodes[int(state.parent[c]), :, None] *
                 state.log_transition[c - 1].exp() for c in range(1, v)]
        edges = torch.stack(edges) if edges else state.log_transition.exp()
        return CircuitPosterior(_zero_log_prob(state), nodes, edges, node_logs)
    children, upward, messages, log_prob = _upward(state, counts, mask)
    outside = [None] * v
    outside[0] = state.log_root
    edges = [None] * (v - 1)
    zero = torch.zeros(k, dtype=torch.float64)
    for node in range(v):
        # Prefix/suffix sibling sums avoid cancellation and degree-squared work.
        prefix = [zero]
        for child in children[node]:
            prefix.append(prefix[-1] + messages[child])
        suffix = [zero] * (len(children[node]) + 1)
        for i in reversed(range(len(children[node]))):
            suffix[i] = suffix[i + 1] + messages[children[node][i]]
        for i, child in enumerate(children[node]):
            cavity = outside[node] + prefix[i] + suffix[i + 1]
            joint = (cavity[:, None] + state.log_transition[child - 1] +
                     upward[child][None, :])
            edges[child - 1] = joint.flatten().softmax(0).reshape(k, k)
            outside[child] = torch.logsumexp(
                cavity[:, None] + state.log_transition[child - 1], dim=0)
    node_logs = torch.stack([(outside[node] + upward[node]).log_softmax(0)
                             for node in range(v)])
    nodes = node_logs.exp()
    edges = torch.stack(edges) if edges else state.log_transition.exp()
    return CircuitPosterior(log_prob, nodes, edges, node_logs)


def _gene_indices(state, gene_indices):
    if gene_indices is None:
        return None
    if isinstance(gene_indices, torch.Tensor):
        indices = gene_indices
    else:
        try:
            values = list(gene_indices)
            indices = (torch.tensor(values) if values else
                       torch.empty(0, dtype=torch.long))
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError('gene_indices must be a one-dimensional integer sequence') from error
    _tensor(indices, 'gene_indices', torch.long)
    if (indices.ndim != 1 or bool((indices < 0).any()) or
            bool((indices >= state.log_rate.shape[2]).any())):
        raise ValueError('gene_indices must be one-dimensional and within the gene panel')
    return indices


def mean(state, gene_indices=None):
    """H-only prior mean [N,Q], preserving requested gene order and duplicates."""
    validate_state(state)
    indices = _gene_indices(state, gene_indices)
    eta = state.log_rate if indices is None else state.log_rate[:, :, indices]
    leaf_logs = prior_log_marginals(state)[state.leaf_nodes]
    return torch.logsumexp(leaf_logs[:, :, None] + eta, dim=1).exp()


def conditional_mean(state, counts, mask, query_mask):
    """Evidence-conditioned means at query cells, with NaN outside the query.

    Query/evidence overlap is rejected per support/gene cell. The same gene at
    another support may supply evidence. No query count value is evaluated.
    """
    _tensor(query_mask, 'query_mask', torch.bool)
    if (not isinstance(mask, torch.Tensor) or query_mask.shape != mask.shape or
            mask.dtype != torch.bool or mask.device.type != 'cpu'):
        raise ValueError('query_mask and mask must be matching CPU boolean masks')
    if bool((query_mask & mask).any()):
        raise ValueError('query cells must be disjoint from evidence cells')
    result = posterior(state, counts, mask)
    leaf_logs = result.log_node_marginals[state.leaf_nodes]
    expected = torch.logsumexp(leaf_logs[:, :, None] + state.log_rate, dim=1).exp()
    return expected.masked_fill(~query_mask, float('nan'))
