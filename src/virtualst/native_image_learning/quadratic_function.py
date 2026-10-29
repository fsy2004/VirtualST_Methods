"""Independent deterministic exponential-quadratic kernel mean estimator.

Same learned encoder/anchors/bounded kernels/loadings as F, but Q is an
unconstrained symmetric coefficient matrix and fitting uses coefficient ridge.
There is NO PSD/posterior/uncertainty interpretation. Gaussian-to-Q conversion is
an algebraic sanity identity only; a separately fitted Q model is a real control.
"""
from __future__ import annotations

import copy
import torch
from torch import Tensor, nn

from .shared_function import (SharedFunctionModel, KernelBasis, FunctionNumericalFailure,
                               declare_parameter_ancestry)
from .encoder import EncodedScene


class QuadraticKernelModel(SharedFunctionModel):
    family_tag = 'deterministic_quadratic_kernel'

    def __init__(self, **config):
        if 'covariance_mode' in config or 'cholesky_floor' in config:
            raise ValueError('quadratic coefficients have no Gaussian covariance mode/floor')
        # Reuse only the actual encoder/kernel/observation computation. This
        # allocates no covariance factor; global_mean stores linear coefficients.
        super().__init__(**config, covariance_mode='prior_fixed', cholesky_floor=1e-6)
        self.quadratic_packed = nn.Parameter(self.global_mean.new_zeros(
            (self.n_functions, self.tri_rows.numel())))
        self.config = copy.deepcopy(self.config)
        self.config.pop('covariance_mode')
        self.config.pop('cholesky_floor')
        self.reset_work()

    @property
    def linear_coefficients(self):
        """Storage alias; no posterior interpretation of inherited global_mean."""
        return self.global_mean

    def reset_work(self):
        super().reset_work()
        self.work['quadratic_matrix_values'] = 0
        self.work['coefficient_penalty_values'] = 0

    def quadratic_matrix(self):
        lower = self.quadratic_packed.new_zeros((self.n_functions, self.n_inducing, self.n_inducing))
        lower[:, self.tri_rows, self.tri_cols] = self.quadratic_packed
        matrix = lower+lower.transpose(-1, -2)-torch.diag_embed(lower.diagonal(dim1=-2, dim2=-1))
        if not bool(torch.isfinite(matrix).all()):
            raise FunctionNumericalFailure('nonfinite independent symmetric quadratic coefficients')
        self.work['quadratic_matrix_values'] += matrix.numel()
        return matrix

    def coefficient_penalty(self):
        matrix = self.quadratic_matrix()
        self.work['coefficient_penalty_values'] += matrix.numel()+self.linear_coefficients.numel()
        # Frobenius Q norm counts off-diagonal entries twice, as required for the
        # actual symmetric matrix, not the arbitrary packed storage convention.
        return .5*(self.linear_coefficients.square().sum()+matrix.square().sum())

    def variational_cholesky(self):
        raise ValueError('independent Q coefficients are not a covariance factor')

    def global_kl(self):
        raise ValueError('independent Q estimator has coefficient ridge, not a global KL')

    def moments(self, context, basis, **kwargs):
        raise ValueError('independent Q estimator does not report Gaussian moments')

    def count_bound(self, *args, **kwargs):
        raise ValueError('Gaussian aggregate count bound is not defined for indefinite Q')

    def quadratic_mean(self, context: EncodedScene, basis: KernelBasis, *, feature_override: Tensor | None = None):
        self.work['quadratic_attempts'] += 1
        features = self.feature_input(context, feature_override)
        if features.shape[0]*self.n_genes > self.max_source_gene_values:
            raise ValueError('quadratic source mean storage cap exceeded')
        a = self._whitened(features, basis)
        matrix = self.quadratic_matrix()
        linear = torch.einsum('rnm,rm->rn', a, self.linear_coefficients)
        quadratic = torch.einsum('rni,rij,rnj->rn', a, matrix, a)
        _, amplitude = self.kernel_parameters()
        loading = self.loadings()
        # Stationary diagonal term is a fixed-form intercept convention. It can
        # be absorbed into the free gene intercept; it is NOT a variance here.
        log_density = (self.intercept[None]+linear.T@loading.T
                       +(.5*amplitude[:, None].square()+quadratic).T@loading.square().T)
        mean = self.observe(self._exp_positive(log_density, 'independent quadratic positive mean'), context)
        if not bool(torch.isfinite(mean).all()):
            raise FunctionNumericalFailure('nonfinite independent quadratic native mean')
        self.work['source_gene_values'] += log_density.numel()
        self.work['quadratic_returns'] += 1
        return mean

    @torch.no_grad()
    def initialize_native(self, densities: Tensor, *, mean_perturbation: float,
                          generator: torch.Generator):
        self.quadratic_packed.zero_()
        value = super().initialize_native(densities, mean_perturbation=mean_perturbation, generator=generator)
        offset = value.pop('initial_log_variance')
        value['initial_stationary_log_offset'] = [x/2 for x in offset]
        value['quadratic_initialization'] = 'zero_unconstrained_symmetric_Q'
        value['meaning'] = 'homogeneous_native_reference_plus_small_linear_coefficient_perturbation_no_posterior'
        return value

    @torch.no_grad()
    def copy_gaussian_mean_for_identity(self, gaussian: SharedFunctionModel):
        """Copy a Gaussian model's MEAN for a declared sanity identity, not fit.

        Subsequent independent native/ridge fitting is what defines the Q control.
        No eigenvalue clipping or projection is used in its ordinary optimizer.
        """
        if type(gaussian) is not SharedFunctionModel:
            raise ValueError('identity conversion requires an actual Gaussian function model')
        if gaussian.global_mean.device != self.global_mean.device:
            raise ValueError('identity conversion requires one common compute device')
        self.config['encoder'] = copy.deepcopy(self.encoder.config)
        expected = copy.deepcopy(gaussian.config)
        expected['encoder'] = copy.deepcopy(gaussian.encoder.config)
        expected.pop('covariance_mode')
        expected.pop('cholesky_floor')
        if expected != self.config:
            raise ValueError('same encoder/kernel/observation configuration required for identity conversion')
        source = gaussian.state_dict()
        state = self.state_dict()
        for key in state:
            if key in source:
                state[key].copy_(source[key])
        covariance = gaussian.variational_cholesky()
        covariance = covariance@covariance.transpose(-1, -2)
        matrix = .5*(covariance-torch.eye(self.n_inducing, dtype=covariance.dtype, device=covariance.device)[None])
        self.quadratic_packed.copy_(matrix[:, self.tri_rows, self.tri_cols])


def initialize_quadratic_function(*, seed: int, device='cpu', **config):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError('valid initialization seed required')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = QuadraticKernelModel(**config).to(device=device)
    model.initialization_ancestry = declare_parameter_ancestry(model, kind='random', source_id=f'explicit_random_seed:{seed}')
    model.initialization_seed = seed
    return model
