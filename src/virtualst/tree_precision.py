"""Fixed count-covariance precision from a categorical-tree pilot.

The categorical tree's second moments admit a (K-1)-dimensional Gaussian
innovation-tree representation. Static tree elimination compiles the inverse
of the observed count covariance without an observation-square matrix or an
iterative solve. The pilot is detached and snapshotted; only residuals passed
to the returned linear operator participate in autograd.
"""
from dataclasses import dataclass
import math

import torch

from .compiled_circuit import CompiledTree, compile_tree, prior_logs
from .molecular_circuit import CircuitState, validate_state


@dataclass(frozen=True)
class TreePrecision:
    """Compiled observed-covariance inverse; public tensors are read-only data.

    ``diagonal`` is the full working count covariance's marginal diagonal,
    before observation selection. ``noise_diagonal`` is the working independent
    Poisson shot-noise variance max(pilot mean, diagonal_floor). They differ by
    the nonnegative latent-intensity variance. Unobserved output cells are zero.
    """

    mean: torch.Tensor
    mask: torch.Tensor
    diagonal: torch.Tensor
    noise_diagonal: torch.Tensor
    metadata: dict
    n_observed: int
    _topology: CompiledTree
    _observed_rows: torch.Tensor
    _observed_loadings: torch.Tensor
    _inverse_noise: torch.Tensor
    _smoothing: tuple[torch.Tensor, ...]
    _gains: tuple[torch.Tensor, ...]

    @property
    def nobs(self):
        return self.n_observed

    def _selected(self, residual):
        if (not isinstance(residual, torch.Tensor) or residual.device.type != 'cpu' or
                residual.dtype != torch.float64 or residual.shape != self.mean.shape):
            raise ValueError('residual must be a CPU float64 tensor matching the pilot [N,G]')
        selected = residual[self.mask]
        if not bool(torch.isfinite(selected).all()):
            raise ValueError('observed residual cells must be finite')
        return selected

    def apply(self, residual):
        """Apply the fixed observed precision, ignoring all unobserved values."""
        selected = self._selected(residual)
        weighted = self._inverse_noise * selected
        q = self._observed_loadings.shape[1]
        if not q or not self.n_observed:
            return torch.zeros_like(residual).masked_scatter(self.mask, weighted)
        topology = self._topology
        leaf_rhs = selected.new_zeros((self.mean.shape[0], q)).index_add(
            0, self._observed_rows, self._observed_loadings * weighted[:, None])
        rhs = [None] * len(topology.nodes_by_depth)
        for depth in reversed(range(len(rhs))):
            local = selected.new_zeros((topology.nodes_by_depth[depth].numel(), q))
            local = local.index_add(0, topology.leaf_positions[depth],
                                    leaf_rhs[topology.leaf_rows[depth]])
            if depth + 1 < len(rhs):
                message = (self._gains[depth + 1].transpose(1, 2) @
                           rhs[depth + 1][:, :, None]).squeeze(2)
                local = local.index_add(0, topology.parent_positions[depth + 1], message)
            rhs[depth] = local
        latent = [(self._smoothing[0] @ rhs[0][:, :, None]).squeeze(2)]
        for depth in range(1, len(rhs)):
            local = (self._smoothing[depth] @ rhs[depth][:, :, None]).squeeze(2)
            parent = latent[-1][topology.parent_positions[depth]]
            latent.append(local + (self._gains[depth] @ parent[:, :, None]).squeeze(2))
        all_latent = torch.cat(latent, 0)[topology.restore_nodes]
        leaves = all_latent[topology.leaf_nodes]
        fitted = (self._observed_loadings * leaves[self._observed_rows]).sum(1)
        action = self._inverse_noise * (selected - fitted)
        return torch.zeros_like(residual).masked_scatter(self.mask, action)

    def quadratic(self, residual):
        """Return .5 r_observed.T P r_observed / n_observed, or zero if empty."""
        action = self.apply(residual)
        selected = residual[self.mask]
        return .5 * (selected * action[self.mask]).sum() / max(self.n_observed, 1)


def _helmert(k):
    basis = torch.zeros((k, k - 1), dtype=torch.float64)
    for column in range(k - 1):
        denominator = math.sqrt((column + 1) * (column + 2))
        basis[:column + 1, column] = 1 / denominator
        basis[column + 1, column] = -(column + 1) / denominator
    return basis


def _categorical_covariance(probability, basis):
    # Positive weighted outer products, avoiding diag(p)-p p.T cancellation.
    centered = basis - (probability @ basis)[..., None, :]
    factor = centered * probability.sqrt()[..., :, None]
    return factor.transpose(-1, -2) @ factor


def _symmetric(value):
    return .5 * (value + value.transpose(-1, -2))


def _finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'{name} exceeds the supported finite float64 range')


def _positive_factor(covariance):
    factor, info = torch.linalg.cholesky_ex(_symmetric(covariance))
    if bool((info != 0).any()) or not bool(torch.isfinite(factor).all()):
        raise ValueError('innovation covariance is not numerically positive definite; '
                         'no implicit jitter is applied; an explicit innovation_ridge '
                         'changes the working covariance')
    return factor


def _eliminate(cholesky, information, transition, diagnostics):
    """Compile S, G and the parent information message using small matrices."""
    m = _symmetric(cholesky.transpose(1, 2) @ information @ cholesky)
    _finite(m, 'whitened information')
    eigenvalues, eigenvectors = torch.linalg.eigh(m)
    # Scale-aware roundoff repair only; substantial indefiniteness is an error.
    tolerance = (64 * max(m.shape[-1], 1) * torch.finfo(m.dtype).eps *
                 eigenvalues.abs().amax(1).clamp_min(1))
    if bool((eigenvalues < -tolerance[:, None]).any()):
        raise ValueError('whitened information has a significantly negative eigenvalue')
    negative = eigenvalues < 0
    diagnostics['negative_eigenvalue_clip_count'] += int(negative.sum())
    diagnostics['most_negative_eigenvalue'] = min(
        diagnostics['most_negative_eigenvalue'], float(eigenvalues.min()))
    diagnostics['maximum_roundoff_tolerance'] = max(
        diagnostics['maximum_roundoff_tolerance'], float(tolerance.max()))
    values = eigenvalues.clamp_min(0)
    inverse = 1 / (1 + values)
    p = (eigenvectors * inverse[:, None, :]) @ eigenvectors.transpose(1, 2)
    smoothing = _symmetric(cholesky @ p @ cholesky.transpose(1, 2))
    if transition is None:
        return smoothing, torch.zeros_like(smoothing), None
    u = torch.linalg.solve_triangular(cholesky, transition, upper=False)
    gain = cholesky @ p @ u
    # lambda/(1+lambda) directly, never I-P subtraction for small information.
    ratio = values / (1 + values)
    w = (eigenvectors * ratio[:, None, :]) @ eigenvectors.transpose(1, 2)
    message = _symmetric(u.transpose(1, 2) @ w @ u)
    for value, name in ((smoothing, 'conditional covariance'), (gain, 'conditional gain'),
                        (message, 'parent information message')):
        _finite(value, name)
    return smoothing, gain, message


def _nonnegative_scalar(value, name, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 or (positive and value == 0)):
        qualifier = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be a finite {qualifier} scalar')
    return float(value)


@torch.no_grad()
def compile_precision(state, observed, *, diagonal_floor=1e-8, innovation_ridge=0.):
    """Snapshot an H-only pilot and compile its observed count precision.

    With floor inactive and ridge zero this is the exact covariance of the
    categorical-tree Poisson counts. The floor replaces independent shot-noise
    variances by max(mean,floor). Explicit ridge adds ridge*I to every projected
    innovation covariance, including the root. Both changes are recorded.
    Strictly positive representable root/transition probabilities are required
    for this Cholesky core; the underlying count circuit may allow structural
    zeros. There is no automatic ridge, jitter or adaptive iterative solver.
    """
    diagonal_floor = _nonnegative_scalar(diagonal_floor, 'diagonal_floor', positive=True)
    innovation_ridge = _nonnegative_scalar(innovation_ridge, 'innovation_ridge')
    validate_state(state)
    shape = (state.log_rate.shape[0], state.log_rate.shape[2])
    if (not isinstance(observed, torch.Tensor) or observed.device.type != 'cpu' or
            observed.dtype != torch.bool or tuple(observed.shape) != shape):
        raise ValueError('observed must be a CPU boolean mask of shape [N,G]')
    snapshot = CircuitState(**{name: getattr(state, name).detach().clone()
                              for name in ('log_root', 'log_transition', 'log_rate',
                                           'parent', 'leaf_nodes')})
    root_probability = snapshot.log_root.exp()
    transition_probability = snapshot.log_transition.exp()
    if (not bool((root_probability > 0).all()) or
            not bool((transition_probability > 0).all())):
        raise ValueError('precision compilation requires strictly positive representable '
                         'root/transition probabilities; structural zeros are unsupported')
    mask = observed.detach().clone()
    topology = compile_tree(snapshot.parent, snapshot.leaf_nodes)
    log_prior = prior_logs(snapshot, topology)
    probability = log_prior.exp()
    k, q = snapshot.log_root.numel(), snapshot.log_root.numel() - 1
    basis = _helmert(k)
    rate = snapshot.log_rate.exp()
    mean = torch.logsumexp(log_prior[snapshot.leaf_nodes, :, None] + snapshot.log_rate, 1).exp()
    noise = mean.clamp_min(diagonal_floor)
    _finite(mean, 'pilot mean')
    loadings = rate.transpose(1, 2) @ basis
    _finite(loadings, 'rate loading')
    observed_rows, observed_genes = mask.nonzero(as_tuple=True)
    selected_loadings = loadings[observed_rows, observed_genes]
    inverse_noise = noise[mask].reciprocal()
    _finite(inverse_noise, 'inverse shot-noise variance')
    metadata = {
        'method': 'fixed_tree_gaussian_innovation_precision',
        'teacher_detached': True,
        'static_linear_map': True,
        'num_nodes': snapshot.parent.numel(),
        'latent_states': k,
        'latent_dimension': q,
        'observed_count': int(mask.sum()),
        'diagonal_floor': diagonal_floor,
        'floor_count': int((mean < diagonal_floor).sum()),
        'observed_floor_count': int(((mean < diagonal_floor) & mask).sum()),
        'innovation_ridge': innovation_ridge,
        'ridge_scope': 'root_and_all_child_projected_innovations',
        'diagonal_definition': 'full_working_count_covariance_marginal_variance',
        'noise_diagonal_definition': 'independent_shot_noise_max_pilot_mean_floor',
        'negative_eigenvalue_clip_count': 0,
        'most_negative_eigenvalue': 0.,
        'maximum_roundoff_tolerance': 0.,
        'roundoff_tolerance_rule': '64*q*float64_eps*max(1,max_abs_eigenvalue)',
    }
    if not q:
        smoothing = tuple(rate.new_zeros((nodes.numel(), 0, 0))
                          for nodes in topology.nodes_by_depth)
        return TreePrecision(mean, mask, noise.clone(), noise, metadata, int(mask.sum()),
                             topology, observed_rows, selected_loadings, inverse_noise,
                             smoothing, smoothing)

    root_covariance = _categorical_covariance(root_probability, basis)
    conditional_covariance = _categorical_covariance(transition_probability, basis)
    child_covariance = (probability[snapshot.parent[1:], :, None, None] *
                        conditional_covariance).sum(1)
    innovation = torch.cat((root_covariance[None], child_covariance), 0)
    if innovation_ridge:
        innovation = innovation + innovation_ridge * torch.eye(q, dtype=torch.float64)
    cholesky = _positive_factor(innovation)
    transition = basis.T @ transition_probability.transpose(1, 2) @ basis
    _finite(transition, 'projected transition')

    # Marginal working latent covariance, needed only for an interpretable diagonal.
    covariance_depths = [innovation[:1]]
    for depth in range(1, len(topology.nodes_by_depth)):
        a = transition[topology.edge_indices[depth]]
        parent_covariance = covariance_depths[-1][topology.parent_positions[depth]]
        covariance_depths.append(_symmetric(a @ parent_covariance @ a.transpose(1, 2) +
                                           innovation[topology.nodes_by_depth[depth]]))
    covariance = torch.cat(covariance_depths, 0)[topology.restore_nodes]
    leaf_factor = _positive_factor(covariance[snapshot.leaf_nodes])
    latent_variance = (loadings @ leaf_factor).square().sum(2)
    diagonal = noise + latent_variance
    _finite(diagonal, 'working count covariance diagonal')

    weighted = selected_loadings * inverse_noise.sqrt()[:, None]
    leaf_information = rate.new_zeros((shape[0], q, q)).index_add(
        0, observed_rows, weighted[:, :, None] * weighted[:, None, :])
    depth_count = len(topology.nodes_by_depth)
    smoothing, gains, messages = [None] * depth_count, [None] * depth_count, [None] * depth_count
    for depth in reversed(range(depth_count)):
        information = rate.new_zeros((topology.nodes_by_depth[depth].numel(), q, q))
        information = information.index_add(0, topology.leaf_positions[depth],
                                            leaf_information[topology.leaf_rows[depth]])
        if depth + 1 < depth_count:
            information = information.index_add(0, topology.parent_positions[depth + 1],
                                                messages[depth + 1])
        a = transition[topology.edge_indices[depth]] if depth else None
        smoothing[depth], gains[depth], messages[depth] = _eliminate(
            cholesky[topology.nodes_by_depth[depth]], information, a, metadata)
    return TreePrecision(mean, mask, diagonal, noise, metadata, int(mask.sum()), topology,
                         observed_rows, selected_loadings, inverse_noise,
                         tuple(smoothing), tuple(gains))
