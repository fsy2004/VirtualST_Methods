"""Shared Gaussian morphology functions with an analytic positive native mean.

The learned q is GLOBAL function state. No query RNA or local posterior exists.
Native-risk fitting is a regularized function-distribution estimator, not a claim
of a calibrated Bayesian posterior. Its quadratic kernel mean equivalence is
implemented explicitly. No arrays, weights, encoder or fit are run on import.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import math
from typing import Mapping, Any, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .evidence import SceneEvidence, EvidenceScaler
from .encoder import EncodedScene, ImageEvidenceEncoder


class FunctionNumericalFailure(RuntimeError):
    """Declared finite kernel/moment calculation failed; no silent fallback."""


def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _finite(value: Tensor, name: str):
    if not bool(torch.isfinite(value).all()):
        raise FunctionNumericalFailure(f'nonfinite {name}')


def _inverse_sigmoid(value):
    return math.log(value)-math.log1p(-value)


def tensor_sha256(value: Tensor) -> str:
    x = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(x.dtype).encode())
    digest.update(str(tuple(x.shape)).encode())
    digest.update(x.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class KernelBasis:
    anchors: Tensor
    cholesky: Tensor
    model_instance: int
    parameter_versions: tuple[int, ...]


@dataclass(frozen=True)
class FunctionMoments:
    log_mean: Tensor
    log_variance: Tensor
    native_mean: Tensor
    latent_mean: Tensor
    latent_variance: Tensor
    whitened_features: Tensor
    source_kind: str
    unit_ids: tuple[str, ...]
    native_ids: tuple[str, ...]


class SharedFunctionModel(nn.Module):
    """Full trainable encoder/kernel/loadings/global block-Gaussian model.

    `observation_mode=native_index` is the E0 route; no atom areas/C are invented.
    `measure` explicitly requires a supplied E1 microdomain scene and fixed C0.
    Inducing coordinates are external fitted state, refreshed by the full learner.
    """
    family_tag = 'gaussian_shared_function'

    def __init__(self, *, encoder: Mapping[str, Any], n_genes: int,
                 n_functions: int = 4, n_inducing: int = 16,
                 observation_mode: str = 'native_index',
                 include_full_summary: bool = True, include_coordinates: bool = False,
                 include_domain_size: bool = True,
                 length_min: float = .05, length_max: float = 50., length_initial: float = 1.,
                 amplitude_min: float = .01, amplitude_max: float = 3., amplitude_initial: float = .5,
                 cholesky_floor: float = 1e-6, jitter: float = 1e-6,
                 covariance_mode: str = 'learned', gene_chunk: int = 128,
                 encoder_dtype: str = 'float32', kernel_dtype: str = 'float64',
                 max_kernel_entries: int = 20_000_000, max_source_gene_values: int = 20_000_000):
        super().__init__()
        for name, value, minimum in (('n_genes', n_genes, 1), ('n_functions', n_functions, 2),
                                     ('n_inducing', n_inducing, 2), ('gene_chunk', gene_chunk, 1),
                                     ('max_kernel_entries', max_kernel_entries, 1),
                                     ('max_source_gene_values', max_source_gene_values, 1)):
            _positive_int(value, name, minimum)
        if observation_mode not in ('native_index', 'measure') or covariance_mode not in ('learned', 'prior_fixed'):
            raise ValueError('unknown observation/covariance family')
        if n_functions*n_inducing*n_inducing > max_kernel_entries or n_genes*n_functions > max_source_gene_values:
            raise ValueError('declared inducing/loading storage exceeds construction caps')
        if not isinstance(include_full_summary, bool) or not isinstance(include_coordinates, bool) or not isinstance(include_domain_size, bool):
            raise ValueError('kernel input choices must be explicit booleans')
        if not (0 < length_min < length_initial < length_max < math.inf):
            raise ValueError('finite ordered kernel length bounds/initial value required')
        if not (0 < amplitude_min < amplitude_initial < amplitude_max < math.inf):
            raise ValueError('finite ordered kernel amplitude bounds/initial value required')
        if not (0 < cholesky_floor < 1) or not (math.isfinite(jitter) and jitter > 0):
            raise ValueError('positive covariance floor and fixed jitter required')
        if encoder_dtype not in ('float32', 'float64') or kernel_dtype not in ('float32', 'float64'):
            raise ValueError('explicit float32/float64 encoder/kernel arithmetic required')
        function_dtype = getattr(torch, kernel_dtype)
        self.encoder = ImageEvidenceEncoder(**dict(encoder)).to(dtype=getattr(torch, encoder_dtype))
        self.n_genes, self.n_functions, self.n_inducing = n_genes, n_functions, n_inducing
        self.observation_mode, self.covariance_mode = observation_mode, covariance_mode
        self.include_full_summary, self.include_coordinates = include_full_summary, include_coordinates
        self.include_domain_size = include_domain_size
        self.feature_width = self.encoder.hidden*(3 if include_full_summary else 1)+(2 if include_coordinates else 0)+int(include_domain_size)
        self.length_min, self.length_max = length_min, length_max
        self.amplitude_min, self.amplitude_max = amplitude_min, amplitude_max
        self.cholesky_floor, self.jitter, self.gene_chunk = cholesky_floor, jitter, gene_chunk
        self.max_kernel_entries, self.max_source_gene_values = max_kernel_entries, max_source_gene_values
        self.raw_lengths = nn.Parameter(torch.full((n_functions, self.feature_width),
            _inverse_sigmoid((length_initial-length_min)/(length_max-length_min)), dtype=function_dtype))
        self.raw_amplitudes = nn.Parameter(torch.full((n_functions,),
            _inverse_sigmoid((amplitude_initial-amplitude_min)/(amplitude_max-amplitude_min)), dtype=function_dtype))
        self.raw_loadings = nn.Parameter(torch.randn(n_genes, n_functions, dtype=function_dtype))
        self.intercept = nn.Parameter(torch.zeros(n_genes, dtype=function_dtype))
        self.global_mean = nn.Parameter(torch.zeros(n_functions, n_inducing, dtype=function_dtype))
        rows, cols = torch.tril_indices(n_inducing, n_inducing)
        self.register_buffer('tri_rows', rows)
        self.register_buffer('tri_cols', cols)
        self.register_buffer('tri_diagonal', rows == cols)
        if covariance_mode == 'learned':
            packed = torch.zeros(n_functions, rows.numel(), dtype=function_dtype)
            packed[:, rows == cols] = math.log(math.expm1(1-cholesky_floor))
            self.global_cholesky_raw = nn.Parameter(packed)
        self.config = dict(encoder=copy.deepcopy(self.encoder.config), n_genes=n_genes,
            n_functions=n_functions, n_inducing=n_inducing, observation_mode=observation_mode,
            include_full_summary=include_full_summary, include_coordinates=include_coordinates,
            include_domain_size=include_domain_size,
            length_min=length_min, length_max=length_max, length_initial=length_initial,
            amplitude_min=amplitude_min, amplitude_max=amplitude_max, amplitude_initial=amplitude_initial,
            cholesky_floor=cholesky_floor, jitter=jitter, covariance_mode=covariance_mode,
            encoder_dtype=encoder_dtype, kernel_dtype=kernel_dtype,
            gene_chunk=gene_chunk, max_kernel_entries=max_kernel_entries,
            max_source_gene_values=max_source_gene_values)
        self.reset_work()

    def reset_work(self):
        self.encoder.reset_work()
        self.work = dict(kernel_calls_attempted=0, kernel_calls_returned=0,
                         kernel_scalar_entries=0, kernel_feature_pair_visits=0,
                         basis_attempts=0, basis_returns=0, cholesky_blocks_attempted=0,
                         cholesky_blocks_returned=0, triangular_solve_rhs=0,
                         moment_attempts=0, moment_returns=0, source_gene_values=0,
                         capture_nnz_gene_visits=0, native_index_gene_visits=0,
                         quadratic_attempts=0, quadratic_returns=0,
                         anchor_rows_gathered=0, initial_mean_noise_values=0,
                         low_dimensional_feature_cast_values=0, observation_geometry_cast_values=0,
                         fingerprint_calls=0, fingerprint_bytes=0)

    def work_snapshot(self):
        return {'function': copy.deepcopy(self.work), 'encoder': copy.deepcopy(self.encoder.work)}

    def parameter_versions(self):
        return tuple(p._version for p in self.parameters())

    def state_fingerprint(self):
        # Pure tensor tail initialization may add a reconstructible encoder
        # provenance/config identity after wrapper construction.
        self.config['encoder'] = copy.deepcopy(self.encoder.config)
        self.work['fingerprint_calls'] += 1
        digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode())
        digest.update(self.family_tag.encode())
        for name, value in self.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor_sha256(value).encode())
            self.work['fingerprint_bytes'] += value.numel()*value.element_size()
        return digest.hexdigest()

    def loadings(self):
        norms = self.raw_loadings.square().sum(0).sqrt()
        _finite(norms, 'loading column norms')
        if bool((norms <= 0).any()):
            raise FunctionNumericalFailure('zero loading column cannot be normalized')
        return self.raw_loadings/norms[None]

    def kernel_parameters(self):
        lengths = self.length_min+(self.length_max-self.length_min)*torch.sigmoid(self.raw_lengths)
        amplitudes = self.amplitude_min+(self.amplitude_max-self.amplitude_min)*torch.sigmoid(self.raw_amplitudes)
        _finite(lengths, 'kernel lengths')
        _finite(amplitudes, 'kernel amplitudes')
        return lengths, amplitudes

    def variational_cholesky(self):
        if self.covariance_mode == 'prior_fixed':
            return torch.eye(self.n_inducing, device=self.global_mean.device,
                             dtype=self.global_mean.dtype).expand(self.n_functions, -1, -1)
        raw = self.global_cholesky_raw
        values = torch.where(self.tri_diagonal[None], F.softplus(raw)+self.cholesky_floor, raw)
        chol = raw.new_zeros((self.n_functions, self.n_inducing, self.n_inducing))
        chol[:, self.tri_rows, self.tri_cols] = values
        _finite(chol, 'global variational Cholesky')
        return chol

    def global_kl(self):
        chol = self.variational_cholesky()
        return .5*(self.global_mean.square().sum()+chol.square().sum()
                    -2*chol.diagonal(dim1=-2, dim2=-1).log().sum()
                    -self.n_functions*self.n_inducing)

    def features(self, context: EncodedScene):
        self.encoder.assert_current(context)
        expected = 'native_index' if self.observation_mode == 'native_index' else 'microdomain'
        if context.source_kind != expected:
            raise ValueError('native-index and source-measure observations are distinct model modes')
        x = context.kernel_features(include_full_summary=self.include_full_summary)
        if self.include_coordinates:
            coordinates = context.geometry.unit_coordinates
            x = torch.cat((x, (coordinates-coordinates.mean(0))/context.geometry.coordinate_scale), -1)
        if self.include_domain_size:
            # E0: native-index count; E1: declared full relative source area.
            # No capture summary or query-subset-dependent statistic enters x.
            size = context.geometry.full_weights.sum().log()
            x = torch.cat((x, size.expand(x.shape[0], 1)), -1)
        if x.shape[-1] != self.feature_width:
            raise ValueError('kernel feature width mismatch')
        _finite(x, 'kernel inputs')
        if x.dtype != self.global_mean.dtype or x.device != self.global_mean.device:
            self.work['low_dimensional_feature_cast_values'] += x.numel()
            x = x.to(device=self.global_mean.device, dtype=self.global_mean.dtype)
        return x

    def feature_input(self, context: EncodedScene, override: Tensor | None = None):
        if override is None:
            return self.features(context)
        self.encoder.assert_current(context)
        kind = 'native_index' if self.observation_mode == 'native_index' else 'microdomain'
        if context.source_kind != kind or override.shape != (len(context.unit_ids), self.feature_width):
            raise ValueError('replayed low-dimensional function inputs have the wrong domain/shape')
        if override.dtype != self.global_mean.dtype or override.device != self.global_mean.device:
            raise ValueError('replayed function inputs must use declared kernel arithmetic')
        _finite(override, 'replayed function inputs')
        return override

    def gather_anchors(self, contexts: Sequence[EncodedScene], refs: tuple[tuple[str, str], ...]):
        if len(refs) != self.n_inducing or len(set(refs)) != len(refs):
            raise ValueError('unique fitting anchors must match declared inducing dimension')
        by_scene = {c.identity.scene_id: c for c in contexts}
        if len(by_scene) != len(contexts):
            raise ValueError('duplicate full scene context')
        cache, result = {}, []
        for sid, uid in refs:
            if sid not in by_scene:
                raise ValueError('anchor must come from the complete supplied fitting contexts')
            context = by_scene[sid]
            if uid not in context.unit_ids:
                raise ValueError('anchor unit not present in its recorded scene')
            if sid not in cache:
                cache[sid] = self.features(context)
            result.append(cache[sid][context.unit_ids.index(uid)])
            self.work['anchor_rows_gathered'] += 1
        return torch.stack(result)

    def kernel(self, x: Tensor, z: Tensor):
        self.work['kernel_calls_attempted'] += 1
        if x.ndim != 2 or z.ndim != 2 or x.shape[1] != self.feature_width or z.shape[1] != self.feature_width:
            raise ValueError('kernel inputs must have the declared feature width')
        if x.dtype != self.global_mean.dtype or z.dtype != x.dtype or x.device != self.global_mean.device or z.device != x.device:
            raise ValueError('kernel/model dtype/device mismatch')
        entries = self.n_functions*x.shape[0]*z.shape[0]
        if entries > self.max_kernel_entries:
            raise ValueError('kernel scalar-entry work cap exceeded')
        self.work['kernel_scalar_entries'] += entries
        self.work['kernel_feature_pair_visits'] += entries*self.feature_width
        lengths, amplitudes = self.kernel_parameters()
        # Coordinate-wise accumulation avoids an [R,N,M,F] difference tensor.
        distance = x.new_zeros((self.n_functions, x.shape[0], z.shape[0]))
        for j in range(self.feature_width):
            delta = x[:, j, None]-z[None, :, j]
            distance = distance+delta.square()[None]/lengths[:, j, None, None].square()
        value = amplitudes[:, None, None].square()*torch.exp(-.5*distance)
        _finite(value, 'RBF kernel')
        self.work['kernel_calls_returned'] += 1
        return value

    def prepare_basis(self, anchors: Tensor):
        self.work['basis_attempts'] += 1
        if anchors.shape != (self.n_inducing, self.feature_width):
            raise ValueError('anchor coordinate shape mismatch')
        matrix = self.kernel(anchors, anchors)
        matrix = matrix+self.jitter*torch.eye(self.n_inducing, dtype=matrix.dtype, device=matrix.device)[None]
        self.work['cholesky_blocks_attempted'] += self.n_functions
        chol, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
        if bool((info != 0).any()):
            raise FunctionNumericalFailure('fixed-jitter inducing Cholesky failed; no jitter escalation')
        _finite(chol, 'inducing Cholesky')
        self.work['cholesky_blocks_returned'] += self.n_functions
        self.work['basis_returns'] += 1
        return KernelBasis(anchors, chol, id(self), self.parameter_versions())

    def _whitened(self, x: Tensor, basis: KernelBasis):
        if basis.model_instance != id(self) or basis.parameter_versions != self.parameter_versions():
            raise ValueError('kernel basis is stale after a model update')
        cross = self.kernel(x, basis.anchors)
        self.work['triangular_solve_rhs'] += self.n_functions*x.shape[0]
        a = torch.linalg.solve_triangular(basis.cholesky, cross.transpose(1, 2), upper=False).transpose(1, 2)
        _finite(a, 'whitened inducing features')
        return a

    def observe(self, source_values: Tensor, context: EncodedScene):
        if source_values.shape != (len(context.unit_ids), self.n_genes):
            raise ValueError('positive source-value shape mismatch')
        if self.observation_mode == 'native_index':
            if context.source_kind != 'native_index' or context.unit_ids != context.native_ids:
                raise ValueError('native-index model needs the complete native-index domain')
            self.work['native_index_gene_visits'] += source_values.numel()
            return source_values
        context.require_atoms()
        geometry = context.geometry
        if geometry.areas.dtype != source_values.dtype or geometry.areas.device != source_values.device:
            self.work['observation_geometry_cast_values'] += geometry.areas.numel()+geometry.capture._nnz()
        areas = geometry.areas.to(device=source_values.device, dtype=source_values.dtype)
        capture = geometry.capture.to(device=source_values.device, dtype=source_values.dtype)
        chunks = []
        for first in range(0, self.n_genes, self.gene_chunk):
            amount = areas[:, None]*source_values[:, first:first+self.gene_chunk]
            chunks.append(torch.sparse.mm(capture, amount))
            self.work['capture_nnz_gene_visits'] += geometry.capture._nnz()*amount.shape[1]
        return torch.cat(chunks, -1)

    def _exp_positive(self, value, name):
        out = value.exp()
        _finite(out, name)
        if bool((out <= 0).any()):
            raise FunctionNumericalFailure(f'{name} underflowed; no artificial count floor')
        return out

    def moments(self, context: EncodedScene, basis: KernelBasis, *, feature_override: Tensor | None = None):
        self.work['moment_attempts'] += 1
        x = self.feature_input(context, feature_override)
        if x.shape[0]*self.n_genes > self.max_source_gene_values:
            raise ValueError('source-by-gene moment storage cap exceeded')
        a = self._whitened(x, basis)
        _, amplitudes = self.kernel_parameters()
        residual = amplitudes[:, None].square()-a.square().sum(-1)
        _finite(residual, 'conditional residual variance')
        if bool((residual < 0).any()):
            raise FunctionNumericalFailure('negative finite conditional variance; no clipping')
        chol = self.variational_cholesky()
        latent_mean = torch.einsum('rnm,rm->rn', a, self.global_mean)
        latent_variance = residual+torch.matmul(a, chol).square().sum(-1)
        loading = self.loadings()
        log_mean = self.intercept[None]+latent_mean.T@loading.T
        log_variance = latent_variance.T@loading.square().T
        _finite(log_mean, 'log-intensity mean')
        _finite(log_variance, 'log-intensity variance')
        if bool((log_variance < 0).any()):
            raise FunctionNumericalFailure('negative posterior marginal variance')
        source_mean = self._exp_positive(log_mean+.5*log_variance, 'analytic positive mean')
        native_mean = self.observe(source_mean, context)
        _finite(native_mean, 'native positive mean')
        self.work['source_gene_values'] += log_mean.numel()
        self.work['moment_returns'] += 1
        return FunctionMoments(log_mean, log_variance, native_mean, latent_mean, latent_variance,
                               a, context.source_kind, context.unit_ids, context.native_ids)

    def quadratic_mean(self, context: EncodedScene, basis: KernelBasis, *, feature_override: Tensor | None = None):
        """Exact same-kernel quadratic mean path, not a weaker linear comparator.

        Q=(S-I)/2; its SPD constraint and KL-induced logdet penalty are unchanged.
        This exposes an algebraic identity, not an independent scientific win.
        """
        self.work['quadratic_attempts'] += 1
        x = self.feature_input(context, feature_override)
        if x.shape[0]*self.n_genes > self.max_source_gene_values:
            raise ValueError('quadratic source moment storage cap exceeded')
        a = self._whitened(x, basis)
        _, amplitude = self.kernel_parameters()
        residual = amplitude[:, None].square()-a.square().sum(-1)
        if not bool(torch.isfinite(residual).all()) or bool((residual < 0).any()):
            raise FunctionNumericalFailure('Gaussian quadratic identity requires valid conditional variance too')
        chol = self.variational_cholesky()
        covariance = chol@chol.transpose(-1, -2)
        q = .5*(covariance-torch.eye(self.n_inducing, device=a.device, dtype=a.dtype)[None])
        quadratic = torch.einsum('rni,rij,rnj->rn', a, q, a)
        linear = torch.einsum('rnm,rm->rn', a, self.global_mean)
        loading = self.loadings()
        log_density = self.intercept[None]+linear.T@loading.T+(.5*amplitude[:, None].square()+quadratic).T@loading.square().T
        value = self.observe(self._exp_positive(log_density, 'quadratic positive mean'), context)
        _finite(value, 'quadratic native mean')
        self.work['source_gene_values'] += log_density.numel()
        self.work['quadratic_returns'] += 1
        return value

    def count_bound(self, moments: FunctionMoments, context: EncodedScene,
                    counts: Tensor, observed: Tensor):
        """Negative aggregate exponential-link lower bound, observed entry sum."""
        ell = self.observe(self._exp_positive(moments.log_mean, 'bound mean exponent'), context)
        y, first, mean = counts[observed].to(ell.dtype), ell[observed], moments.native_mean[observed]
        log_argument = torch.where(y > 0, first, torch.ones_like(first))
        return (mean-y*log_argument.log()+torch.lgamma(y+1)).sum()

    @torch.no_grad()
    def initialize_native(self, densities: Tensor, *, mean_perturbation: float,
                          generator: torch.Generator):
        if densities.shape != (self.n_genes,) or densities.device != self.intercept.device or densities.dtype != self.intercept.dtype:
            raise ValueError('fitted native density initialization shape/device/dtype mismatch')
        if not bool(torch.isfinite(densities).all()) or not bool((densities > 0).all()):
            raise ValueError('explicit supported/floored positive initialization required')
        if not math.isfinite(mean_perturbation) or mean_perturbation < 0:
            raise ValueError('finite nonnegative initial mean perturbation required')
        self.global_mean.zero_()
        if self.covariance_mode == 'learned':
            self.global_cholesky_raw.zero_()
            self.global_cholesky_raw[:, self.tri_diagonal] = math.log(math.expm1(1-self.cholesky_floor))
        _, amplitude = self.kernel_parameters()
        v0 = self.loadings().square()@amplitude.square()
        self.intercept.copy_(densities.log()-.5*v0)
        if mean_perturbation:
            noise = torch.randn(self.global_mean.shape, device=self.global_mean.device,
                                dtype=self.global_mean.dtype, generator=generator)
            self.work['initial_mean_noise_values'] += noise.numel()
            norm = noise.square().sum(-1, keepdim=True).sqrt()
            if bool((norm <= 0).any()):
                raise FunctionNumericalFailure('zero initialization noise norm')
            self.global_mean.copy_(mean_perturbation*noise/norm)
        # |a'm| <= amplitude*epsilon at each source, independent of anchor layout.
        bound = mean_perturbation*(self.loadings().abs()@amplitude)
        return {'initial_log_variance': v0.cpu().tolist(), 'density': densities.cpu().tolist(),
                'initial_log_mean_departure_bound': bound.cpu().tolist(),
                'meaning': 'homogeneous_prior_reference_plus_declared_small_global_mean_perturbation'}


def declare_parameter_ancestry(model: SharedFunctionModel, *, kind: str, source_id: str,
                               fit_group_ids: tuple[str, ...] = ()):
    """Bind a caller-declared ancestry to actual parameter bytes; not a proof of it."""
    if kind not in ('random', 'image_only', 'fitting_rna') or not isinstance(source_id, str) or not source_id:
        raise ValueError('explicit lawful parameter ancestry required')
    if not isinstance(fit_group_ids, tuple) or len(set(fit_group_ids)) != len(fit_group_ids) or not all(isinstance(x, str) and x for x in fit_group_ids):
        raise ValueError('unique ancestry fitting groups required')
    if kind == 'fitting_rna' and not fit_group_ids or kind != 'fitting_rna' and fit_group_ids:
        raise ValueError('parameter ancestry kind/group scope conflict')
    return {'kind': kind, 'source_id': source_id, 'fit_group_ids': list(fit_group_ids),
            'state_fingerprint': model.state_fingerprint()}


def initialize_shared_function(*, seed: int, device='cpu', **config):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError('valid initialization seed required')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SharedFunctionModel(**config).to(device=device)
    model.initialization_ancestry = declare_parameter_ancestry(model, kind='random', source_id=f'explicit_random_seed:{seed}')
    model.initialization_seed = seed
    return model
