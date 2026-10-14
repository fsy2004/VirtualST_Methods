"""Compact shared count-query controls and a centered count-moment estimator."""
from collections import Counter
from dataclasses import dataclass, asdict
import math
import json
import torch

from .observation import ImageCase, CountObservation, FeatureScaler, native_count_score
from .solver import SolverOptions, solve_count_state, _preconditioner


_RESIDUAL_FAMILIES = ('residual_explicit', 'residual_tangent', 'residual_state')
_ROOT_FAMILIES = ('state', 'monotone', 'residual_state')
_EDGE_FAMILIES = (*_ROOT_FAMILIES, 'residual_tangent')


@dataclass
class Prediction:
    case_id: str
    support_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    log_mean: torch.Tensor
    state: torch.Tensor
    diagnostics: dict
    units: str = 'native captured-count mean'

    @property
    def mean(self):
        value = self.log_mean.exp()
        if not torch.isfinite(value).all():
            raise FloatingPointError('prediction outside representable count range')
        return value


@dataclass(frozen=True)
class QueryState:
    case_id: str
    support_ids: tuple[str, ...]
    state: torch.Tensor
    loading: torch.Tensor
    beta: torch.Tensor
    diagnostics: dict
    owner: int
    versions: tuple[int, ...]
    solver_options: SolverOptions


class CountQueryEstimator(torch.nn.Module):
    """One fixed gene universe/assay; no RNA field enters predict().

    family='state': compact linear image drive and tied count-moment root.
    family='direct': same compact drive read out explicitly.
    family='direct_mlp': nonlinear explicit control on the same image inputs.
    family='monotone': independent softplus potential, same count output decoder.
    family='residual_state': count correction around an inherited nonlinear base.
    family='residual_explicit': explicit correction around that same base.
    family='residual_tangent': local Fisher-block correction, not a full-graph tangent.
    Direct controls receive graph-aggregated image context too. Parameter counts
    are reported; a matched tuning/capacity schedule is a later run contract.
    """
    def __init__(self, feature_width, gene_ids, descriptors, anchor_genes, *,
                 assay, support, prior_source, prior_fit_groups=(), family='state',
                 mu=1., adapter_bound=.1, spatial_bound=.25, skew_bound=.1,
                 context_bound=1., hidden_width=32, options=None):
        super().__init__()
        if family not in ('state', 'direct', 'direct_mlp', 'monotone', *_RESIDUAL_FAMILIES):
            raise ValueError('unknown estimator family')
        if descriptors.ndim != 2 or descriptors.shape[0] != len(gene_ids) or not torch.isfinite(descriptors).all():
            raise ValueError('finite gene-by-program descriptors required')
        if not gene_ids or len(set(gene_ids)) != len(gene_ids) or not prior_source:
            raise ValueError('gene identities and descriptor ancestry required')
        if not anchor_genes or len(set(anchor_genes)) != len(anchor_genes) or not set(anchor_genes) <= set(gene_ids):
            raise ValueError('unique canonical anchor subset required')
        bounds = (mu, adapter_bound, spatial_bound, skew_bound, context_bound)
        if any(not math.isfinite(x) for x in bounds) or mu <= 0 or min(bounds[1:]) < 0:
            raise ValueError('invalid coefficient bounds')
        if descriptors.dtype not in (torch.float32, torch.float64):
            raise ValueError('floating descriptors required')
        self.gene_ids, self.anchor_genes = tuple(gene_ids), tuple(anchor_genes)
        self.assay, self.support, self.prior_source = assay, support, prior_source
        self.prior_fit_groups = tuple(prior_fit_groups)
        self.family, self.options = family, options or SolverOptions()
        self.adapter_bound, self.spatial_bound = adapter_bound, spatial_bound
        self.skew_bound, self.context_bound = skew_bound, context_bound
        self._contract = dict(gene_ids=self.gene_ids, anchor_genes=self.anchor_genes,
            assay=assay, support=support, prior_source=prior_source,
            prior_fit_groups=self.prior_fit_groups, family=family, mu=float(mu),
            adapter_bound=adapter_bound, spatial_bound=spatial_bound,
            skew_bound=skew_bound, context_bound=context_bound,
            feature_width=feature_width, hidden_width=hidden_width,
            solver_options=asdict(self.options))
        dtype, device = descriptors.dtype, descriptors.device
        self.register_buffer('descriptors', descriptors.detach().clone())
        self.register_buffer('anchor_index', torch.tensor([gene_ids.index(g) for g in anchor_genes], device=device))
        self.register_buffer('alpha', torch.full((len(anchor_genes),), 1/len(anchor_genes), dtype=dtype, device=device))
        self.register_buffer('mu', torch.tensor(mu, dtype=dtype, device=device))
        k = descriptors.shape[1]
        self.register_buffer('drive_transform', torch.eye(k, dtype=dtype, device=device))
        self.scaler = FeatureScaler(feature_width, dtype=dtype).to(device)
        # Local, section and graph-averaged image context; shared by all families.
        width = 3 * feature_width
        self.drive = None if family in ('direct_mlp', *_RESIDUAL_FAMILIES) else torch.nn.Linear(width, k, dtype=dtype, device=device)
        if self.drive is not None:
            torch.nn.init.zeros_(self.drive.weight)
            torch.nn.init.zeros_(self.drive.bias)
        self.gene_adapter = torch.nn.Parameter(torch.zeros(k, k, dtype=dtype, device=device))
        self.intercept = torch.nn.Parameter(torch.zeros(len(gene_ids), dtype=dtype, device=device))
        self.context_gene = torch.nn.Parameter(torch.zeros(k, len(gene_ids), dtype=dtype, device=device))
        self.context_projection = torch.nn.Linear(feature_width, k, bias=False, dtype=dtype, device=device)
        if family in _EDGE_FAMILIES:
            self.edge_logit = torch.nn.Parameter(torch.tensor(-2., dtype=dtype, device=device))
        if family in _ROOT_FAMILIES:
            self.skew_raw = torch.nn.Parameter(torch.zeros(k, k, dtype=dtype, device=device))
            if family == 'monotone':
                self.potential_directions = torch.nn.Parameter(2 * self.descriptors[self.anchor_index].clone())
                self.potential_offset = torch.nn.Parameter(torch.zeros(len(anchor_genes), dtype=dtype, device=device))
                self.register_buffer('potential_weights', self.alpha.clone())
        if family in ('direct_mlp', *_RESIDUAL_FAMILIES):
            self.explicit = torch.nn.Sequential(
                torch.nn.Linear(width, hidden_width, dtype=dtype, device=device),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_width, k, dtype=dtype, device=device))
            torch.nn.init.zeros_(self.explicit[-1].weight)
            torch.nn.init.zeros_(self.explicit[-1].bias)
        if family in _RESIDUAL_FAMILIES:
            self.residual_drive = torch.nn.Linear(3*k, k, dtype=dtype, device=device)
            torch.nn.init.zeros_(self.residual_drive.weight)
            torch.nn.init.zeros_(self.residual_drive.bias)

    @torch.no_grad()
    def fit_preprocessing(self, training_images):
        training_images = tuple(training_images)
        if any(x.assay != self.assay or x.support != self.support for x in training_images):
            raise ValueError('fit assay/support differs')
        groups = {x.source_group for x in training_images}
        if not set(self.prior_fit_groups) <= groups:
            raise ValueError('descriptor fit ancestry outside training groups')
        self.scaler.fit(training_images)

    def _image_terms(self, image):
        image.validate()
        if image.assay != self.assay or image.support != self.support:
            raise ValueError('deployment assay/support differs')
        h = self.scaler(image.features)
        context = h.mean(0, keepdim=True)
        neighbor = torch.zeros_like(h)
        degree = h.new_zeros((len(h), 1))
        if image.edges.numel():
            i, j = image.edges.unbind(1)
            ones = h.new_ones((len(i), 1))
            neighbor = neighbor.index_add(0, i, h[j]).index_add(0, j, h[i])
            degree = degree.index_add(0, i, ones).index_add(0, j, ones)
        neighbor = torch.where(degree > 0, neighbor / degree.clamp_min(1), h)
        drive = (self.drive(torch.cat((h, context.expand_as(h), neighbor), 1))
                 if self.drive is not None else h.new_zeros((len(h), self.descriptors.shape[1])))
        drive = drive @ self.drive_transform.T
        loading = self.descriptors + self.adapter_bound * torch.tanh(self.descriptors @ self.gene_adapter)
        # Bounded low-rank image-only context term, plus gene/assay intercept.
        beta_context = self.context_bound * torch.tanh(
            torch.tanh(self.context_projection(context)) @ torch.tanh(self.context_gene))
        beta = (self.intercept + beta_context).expand(len(h), -1)
        return h, context, neighbor, drive, loading, beta

    def _versions(self):
        return tuple(x._version for x in (*self.parameters(), *self.buffers()))

    def infer(self, image: ImageCase):
        """Solve once; any subsequent gene subset reads this common state."""
        h, context, neighbor, drive, loading, beta = self._image_terms(image)
        if self.family in _RESIDUAL_FAMILIES:
            base_state = self.explicit(torch.cat((h, context.expand_as(h), neighbor),1))
            base_context = base_state.mean(0,keepdim=True).expand_as(base_state)
            base_neighbor = torch.zeros_like(base_state)
            degree = base_state.new_zeros((len(h),1))
            if image.edges.numel():
                i,j=image.edges.unbind(1)
                ones=base_state.new_ones((len(i),1))
                base_neighbor=base_neighbor.index_add(0,i,base_state[j]).index_add(0,j,base_state[i])
                degree=degree.index_add(0,i,ones).index_add(0,j,ones)
            base_neighbor=torch.where(degree>0,base_neighbor/degree.clamp_min(1),base_state)
            drive=self.residual_drive(torch.cat((base_state,base_context,base_neighbor),1)) @ self.drive_transform.T
            # Only anchor base means enter the root; retain compact base_state
            # for later queries instead of materializing an N-by-G base field.
        if self.family in _EDGE_FAMILIES:
            i, j = image.edges.unbind(1)
            similarity = torch.exp(-((h[i] - h[j])**2).mean(1, keepdim=True))
            conductance = (self.spatial_bound * self.edge_logit.sigmoid() * similarity).expand(-1, drive.shape[1])
        if self.family in _ROOT_FAMILIES:
            skew = self.skew_bound * (self.skew_raw.tanh() - self.skew_raw.T.tanh()) / 2
            if self.family in ('state','residual_state'):
                directions, offset, alpha = loading[self.anchor_index], beta[:, self.anchor_index], self.alpha
                if self.family == 'residual_state':
                    offset=offset+base_state @ directions.T
            else:
                directions = self.potential_directions
                offset = self.potential_offset.expand(len(h), -1)
                alpha = self.potential_weights
            z, diagnostics = solve_count_state(drive, directions,
                offset, conductance, skew, self.mu, alpha,
                image.edges, options=self.options, centered=True,
                geometry='count' if self.family in ('state','residual_state') else 'softplus')
        elif self.family == 'residual_tangent':
            directions = loading[self.anchor_index]
            offset = beta[:, self.anchor_index] + base_state @ directions.T
            # Local diagonal blocks at delta=0: no off-node transport or skew.
            local_solve = _preconditioner(torch.zeros_like(drive), directions, offset,
                conductance, self.mu, self.alpha, image.edges, True)
            z = local_solve(drive)
            diagnostics = dict(converged=True, numerical_root=False,
                local_fisher_tangent=True, full_graph_tangent=False,
                local_factorizations=len(h), local_block_solves=len(h))
        elif self.family == 'residual_explicit':
            z = drive / self.mu
            diagnostics = dict(converged=True, numerical_root=False,
                               residual_method='explicit')
        else:
            z = drive / self.mu
            if self.family == 'direct_mlp':
                z = z + self.explicit(torch.cat((h, context.expand_as(h), neighbor), 1))
            diagnostics = dict(converged=True, numerical_root=False)
        if self.family in _RESIDUAL_FAMILIES:
            correction_norm = float(z.detach().norm())
            if not torch.isfinite(z).all() or not math.isfinite(correction_norm):
                raise FloatingPointError('nonfinite residual correction')
            diagnostics['correction_state_norm'] = correction_norm
            z = base_state + z
            if not torch.isfinite(z).all():
                raise FloatingPointError('nonfinite total predictive state')
        return QueryState(image.case_id, image.support_ids, z, loading, beta,
                          diagnostics, id(self), self._versions(), self.options)

    def query(self, inferred: QueryState, gene_queries=None):
        if (inferred.owner != id(self) or inferred.versions != self._versions()
                or inferred.solver_options != self.options):
            raise ValueError('cached query state belongs to a different/updated model')
        queries = self.gene_ids if gene_queries is None else tuple(gene_queries)
        if not queries or len(set(queries)) != len(queries) or not set(queries) <= set(self.gene_ids):
            raise ValueError('unique queries from the fixed gene universe required')
        index = [self.gene_ids.index(g) for g in queries]
        eta = inferred.state @ inferred.loading[index].T + inferred.beta[:, index]
        if not torch.isfinite(eta).all():
            raise FloatingPointError('nonfinite queried log mean')
        diagnostics = dict(converged=inferred.diagnostics['converged'],
                           solver=inferred.diagnostics,
                           solver_options=asdict(inferred.solver_options))
        if self.family in _ROOT_FAMILIES:
            diagnostics['max_log_mean_numerical_error_bound'] = (
                float(inferred.loading[index].detach().norm(dim=1).max()) * inferred.diagnostics['state_error_bound'])
        return Prediction(inferred.case_id, inferred.support_ids, queries, eta,
                          inferred.state, diagnostics)

    def forward(self, image: ImageCase, gene_queries=None):
        return self.query(self.infer(image), gene_queries)

    @torch.no_grad()
    def predict(self, image: ImageCase, gene_queries=None):
        return self(image, gene_queries)

    def configuration(self):
        return dict(**self._current_contract(), fit_groups=self.scaler.fit_groups,
                    parameters=sum(p.numel() for p in self.parameters()),
                    trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    state_geometry={'state':'count','monotone':'softplus',
                        'residual_state':'base-anchored count residual',
                        'residual_explicit':'base-anchored explicit residual',
                        'residual_tangent':'base-anchored local Fisher-block tangent'}.get(self.family, 'explicit'),
                    centered_count_moments=self.family in ('state','residual_state'))

    @torch.no_grad()
    def anchor_to_direct(self, base):
        """Inherit a fitted explicit base and reset correction to exactly zero.

        This is a representable baseline and gradient-path identity, not a
        guarantee of held-out improvement after learning a correction.
        """
        if self.family not in _RESIDUAL_FAMILIES or base.family != 'direct_mlp':
            raise ValueError('a residual family and a direct_mlp base required')
        keys=('gene_ids','anchor_genes','assay','support','prior_source','prior_fit_groups',
              'hidden_width','feature_width','adapter_bound','context_bound','mu')
        if any(self._current_contract()[k] != base._current_contract()[k] for k in keys):
            raise ValueError('base observation/prior/architecture contract differs')
        if self.descriptors.shape != base.descriptors.shape or not base.scaler.fit_groups:
            raise ValueError('compatible latent dimensions and fitted base preprocessing required')
        target=self.state_dict()
        source={key:value for key,value in base.state_dict().items() if key != '_extra_state'}
        # Validate every copy first, so an incompatible base cannot half-update us.
        for key,value in source.items():
            if (key not in target or target[key].shape != value.shape
                    or target[key].dtype != value.dtype or target[key].device != value.device):
                raise ValueError('base tensor shape/dtype/device differs: '+key)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError('nonfinite base tensor: '+key)
        for key,value in source.items():
            target[key].copy_(value)
        self.scaler.fit_groups=base.scaler.fit_groups
        self.residual_drive.weight.zero_()
        self.residual_drive.bias.zero_()

    def configure_residual_training(self):
        """Freeze the inherited base; return the residual trainable-name tuple.

        Call again after loading a model: state_dict persists values, not
        requires_grad flags or optimizer history. The common inherited drive
        transform is unchanged. No parameter in the base remains trainable.
        """
        if self.family not in _RESIDUAL_FAMILIES:
            raise ValueError('a residual family is required for residual-only training')
        names = []
        for name, parameter in self.named_parameters():
            active = name.startswith('residual_drive.') or name in ('edge_logit', 'skew_raw')
            parameter.requires_grad_(active)
            parameter.grad = None
            if active:
                names.append(name)
        return tuple(names)

    def get_extra_state(self):
        return dict(contract=self._current_contract(), fit_groups=self.scaler.fit_groups)

    def _current_contract(self):
        return {**self._contract, 'solver_options': asdict(self.options)}

    def set_extra_state(self, state):
        if json.dumps(state['contract'], sort_keys=True) != json.dumps(self._current_contract(), sort_keys=True):
            raise ValueError('saved estimator observation/model contract differs')
        self.scaler.fit_groups = tuple(state['fit_groups'])


@torch.no_grad()
def fit_count_prior(cases, gene_ids, anchor_genes, *, coordinates=8, ridge=.1):
    """Fitting-source-only descriptor/baseline geometry, shared by all arms.

    log1p is used to fit a representation, never as the scored outcome. Frozen
    inverse training abundance scales the *internal* moment, not the mean loss.
    """
    cases = tuple(cases)
    if not cases or coordinates < 1 or coordinates > len(gene_ids) or ridge <= 0:
        raise ValueError('invalid fitting prior dimensions/ridge')
    if not anchor_genes or len(set(anchor_genes)) != len(anchor_genes) or not set(anchor_genes) <= set(gene_ids):
        raise ValueError('fixed unique anchor subset required')
    groups = Counter(image.source_group for image, _ in cases)
    weighted_mean = weighted_log = mass = None
    blocks = []
    for image, obs in cases:
        obs.validate(image)
        if obs.gene_ids != tuple(gene_ids):
            raise ValueError('prior gene order differs')
        weight = 1/(len(groups)*groups[image.source_group])
        count = obs.observed.sum(0)
        available = count > 0
        data = torch.where(obs.observed, obs.counts, torch.zeros_like(obs.counts))
        means = data.sum(0)/count.clamp_min(1)
        log_means = data.log1p().sum(0)/count.clamp_min(1)
        if weighted_mean is None:
            weighted_mean, weighted_log, mass = torch.zeros_like(means), torch.zeros_like(means), torch.zeros_like(means)
        weighted_mean += weight*means
        weighted_log += weight*log_means
        mass += weight*available
        blocks.append((obs, weight, count))
    if torch.any(mass <= 0):
        raise ValueError('every prior gene needs fitting observations')
    mean, log_center = weighted_mean/mass, weighted_log/mass
    matrix = torch.cat([torch.where(obs.observed, obs.counts.log1p()-log_center, 0.)
                        * (weight/count.clamp_min(1)/mass).sqrt()
                        for obs, weight, count in blocks])
    eigenvalues, vectors = torch.linalg.eigh(matrix.T @ matrix)
    raw = vectors[:, -coordinates:].flip(1)
    sign_rows = raw.abs().argmax(0)
    signs = torch.sign(raw[sign_rows, torch.arange(coordinates, device=raw.device)])
    raw = raw * torch.where(signs == 0, 1., signs)
    index = [tuple(gene_ids).index(g) for g in anchor_genes]
    baseline = mean.clamp_min(.01)
    alpha = 1/(len(index)*mean[index].clamp_min(1.))
    anchor = raw[index]
    curvature = anchor.T @ ((alpha*baseline[index])[:, None]*anchor)
    ev, vv = torch.linalg.eigh(curvature + ridge*torch.eye(coordinates, dtype=raw.dtype, device=raw.device))
    descriptors = raw @ ((vv*ev.rsqrt()) @ vv.T)
    anchor = descriptors[index]
    initial_curvature = anchor.T @ ((alpha*baseline[index])[:, None]*anchor)
    return dict(descriptors=descriptors, baseline=baseline, alpha=alpha,
                potential_weights=alpha*baseline[index], initial_curvature=initial_curvature,
                fit_groups=tuple(sorted(groups)), native_mean=mean,
                construction='training-source-balanced log1p SVD; fixed ridge Fisher whitening',
                ridge=ridge, top_log_count_eigenvalues=eigenvalues[-coordinates:].flip(0))


def fit_estimator(model, cases, *, steps, learning_rate=1e-3):
    """Finite full-batch native-mean fitting; no tuning/evaluation side effects.

    This prototype helper is not called on real project data by behavior checks.
    The future development runner owns budget, persistence and patient metrics.
    """
    cases = tuple(cases)
    if (not isinstance(steps, int) or steps < 1 or not math.isfinite(learning_rate)
            or learning_rate <= 0 or not cases):
        raise ValueError('positive finite training schedule required')
    images = [image for image, _ in cases]
    model.fit_preprocessing(images)
    groups = Counter(image.source_group for image in images)
    for image, observation in cases:
        observation.validate(image)
        if observation.gene_ids != model.gene_ids:
            raise ValueError('fixed training gene order differs')
    coverage = torch.stack([obs.observed.any(0) for _, obs in cases]).any(0)
    if not coverage.all():
        raise ValueError('first fixed-panel prototype requires every gene observed in training')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = sum(native_count_score(model(image).log_mean, obs)
                   / (len(groups) * groups[image.source_group]) for image, obs in cases)
        loss.backward()
        optimizer.step()
        history.append(dict(step=step, loss=float(loss.detach())))
    return history
