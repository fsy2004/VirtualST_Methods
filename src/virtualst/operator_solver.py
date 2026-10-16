"""Convex native-count conditional operator fitting, without data I/O.

The supplied image feature map and log-mean offset are fixed. Counts supervise
only this fitting primitive. It returns rank-one atoms of a coefficient matrix,
not a modified base decoder, inferred biological state or new-source guarantee.
All numerical work uses detached CPU float64 snapshots; no global thread count
or random state is changed. Missing counts are never evaluated as zero labels.
"""
from collections import Counter
from dataclasses import dataclass
import math
from numbers import Real

import torch


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'finite {name} required')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{"positive" if positive else "nonnegative"} {name} required')
    return float(value)


def _integer(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f'{"positive" if positive else "nonnegative"} integer {name} required')
    return value


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'nonfinite {name}; not clipped')


def _floating(value, name):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
            or value.dtype not in (torch.float32, torch.float64)):
        raise ValueError(f'CPU float32/float64 {name} tensor required')
    if not torch.isfinite(value).all():
        raise ValueError(f'finite {name} required')
    return value.detach().to(dtype=torch.float64)


@dataclass(frozen=True)
class OperatorBlock:
    features: torch.Tensor
    base_log_mean: torch.Tensor
    counts: torch.Tensor
    observed: torch.Tensor
    source_group: str
    case_id: str


@dataclass(frozen=True)
class _Prepared:
    phi: torch.Tensor
    eta0: torch.Tensor
    mu0: torch.Tensor
    observed: torch.Tensor
    y: torch.Tensor
    weight: float
    group: int


@dataclass(frozen=True)
class _Point:
    value: float
    gradient: torch.Tensor
    data_gradient: torch.Tensor
    group_gradients: torch.Tensor
    q: torch.Tensor
    means: tuple
    details: dict


class NativeOperatorRisk:
    """Exact base-relative count risk with source/section/cell weighting.

    Within a source, sections have equal mass and each section averages its
    observed native support-by-gene cells. Mean aggregation gives sources equal
    mass. Entropic aggregation softmaxes their base-relative excess risks.
    Ridge adds ridge*||B||_F^2/2 to the declared objective; it is not damping.
    """
    def __init__(self, blocks, aggregation='entropic', temperature=1., ridge=0.):
        if aggregation not in ('mean', 'entropic'):
            raise ValueError('aggregation must be mean or entropic')
        self.aggregation = aggregation
        self.temperature = _number(temperature, 'temperature', positive=True)
        self.ridge = _number(ridge, 'ridge')
        blocks = tuple(blocks)
        if not blocks or any(not isinstance(x, OperatorBlock) for x in blocks):
            raise ValueError('nonempty OperatorBlock fitting collection required')
        cases = [x.case_id for x in blocks]
        for x in blocks:
            if any(not isinstance(s, str) or not s.strip() for s in (x.source_group, x.case_id)):
                raise ValueError('literal fitting source and section identities required')
        if len(set(cases)) != len(cases):
            raise ValueError('duplicate fitting case identity')
        # Preserve the caller's declared intake order in ancestry, while
        # deterministic source/case summation below is independent of that order.
        self.fit_case_ids = tuple(cases)
        blocks = tuple(sorted(blocks, key=lambda x: (x.source_group, x.case_id)))
        self.source_groups = tuple(sorted({x.source_group for x in blocks}))
        sizes = Counter(x.source_group for x in blocks)
        groups = {name: i for i, name in enumerate(self.source_groups)}
        prepared, weights = [], []
        baseline = torch.zeros(len(groups), dtype=torch.float64)
        shape = None
        for x in blocks:
            phi = _floating(x.features, 'operator image features').clone()
            eta = _floating(x.base_log_mean, 'operator base log mean').clone()
            if phi.ndim != 2 or min(phi.shape) < 1 or eta.ndim != 2 or min(eta.shape) < 1:
                raise ValueError('nonempty two-dimensional image/base fields required')
            if phi.shape[0] != eta.shape[0]:
                raise ValueError('image/base native support differs')
            if shape is None:
                shape = (phi.shape[1], eta.shape[1])
            if shape != (phi.shape[1], eta.shape[1]):
                raise ValueError('fitting feature width or gene width differs')
            if (not isinstance(x.observed, torch.Tensor) or x.observed.dtype != torch.bool
                    or x.observed.device.type != 'cpu' or x.observed.shape != eta.shape):
                raise ValueError('CPU bool observed mask matching native base required')
            mask = x.observed.detach().clone()
            if not mask.any():
                raise ValueError('each fitting section needs observed native cells')
            if (not isinstance(x.counts, torch.Tensor) or x.counts.device.type != 'cpu'
                    or x.counts.shape != eta.shape or x.counts.dtype == torch.bool
                    or x.counts.is_complex()):
                raise ValueError('real CPU counts matching native base required')
            original = x.counts.detach()[mask]
            y = original.to(dtype=torch.float64).clone()
            if (not torch.isfinite(y).all() or torch.any(y < 0) or torch.any(y != y.round())
                    or torch.any(y > 2**53) or not torch.equal(y.to(original.dtype), original)):
                raise ValueError('exact nonnegative finite observed integer counts required')
            mu0 = eta.exp()
            _finite(mu0, 'base means')
            if torch.any(mu0 <= 0):
                raise FloatingPointError('base mean outside positive float64 range')
            weight = 1/(sizes[x.source_group]*len(y))
            group = groups[x.source_group]
            prepared.append(_Prepared(phi, eta, mu0, mask, y, weight, group))
            terms = mu0[mask]-y+torch.xlogy(y, y)-y*eta[mask]
            _finite(terms, 'base half-deviance')
            baseline[group] += weight*terms.sum()
            weights.append(dict(case_id=x.case_id, source_group=x.source_group,
                observed_cells=len(y), source_section_mass=1/sizes[x.source_group],
                within_source_cell_weight=weight))
        self.shape = shape
        self.section_weights = tuple(weights)
        self.baseline_losses = {p: float(baseline[i]) for i, p in enumerate(self.source_groups)}
        self._blocks = tuple(prepared)

    def _parameter(self, b, name='coefficient matrix'):
        b = _floating(b, name)
        if b.shape != self.shape:
            raise ValueError(f'{name} shape differs from fitting feature/gene widths')
        return b

    def _aggregate(self, changes):
        _finite(changes, 'source excess risks')
        if self.aggregation == 'mean':
            return changes.mean(), torch.full_like(changes, 1/len(changes))
        top = changes.max()
        logits = (changes-top)/self.temperature
        _finite(logits, 'centered source log weights')
        weights = logits.exp()
        q = weights/weights.sum()
        value = top+self.temperature*(weights.sum().log()-math.log(len(changes)))
        _finite(value, 'entropic data risk')
        return value, q

    def _native(self, block, t):
        _finite(t, 'native log correction')
        mu = (block.eta0+t).exp()
        _finite(mu, 'native means')
        if torch.any(mu <= 0):
            raise FloatingPointError('native mean outside positive float64 range')
        selected = t[block.observed]
        # expm1 is accurate near zero; the other branch avoids overflow in
        # exp(t) when eta0+t is representable but t alone is very large.
        small = selected.abs() < .5
        difference = mu[block.observed]-block.mu0[block.observed]
        difference[small] = block.mu0[block.observed][small]*selected[small].expm1()
        excess = block.weight*(difference-block.y*selected).sum()
        _finite(excess, 'native count excess risk')
        return mu, excess

    def _details(self, changes, q, data, penalty):
        return dict(data_risk=float(data), ridge_penalty=float(penalty),
            source_excess={p: float(changes[i]) for i, p in enumerate(self.source_groups)},
            source_weights={p: float(q[i]) for i, p in enumerate(self.source_groups)})

    def _point(self, b):
        changes = torch.zeros(len(self.source_groups), dtype=torch.float64)
        gradients = torch.zeros((len(changes), *self.shape), dtype=torch.float64)
        means = []
        for block in self._blocks:
            mu, excess = self._native(block, block.phi@b)
            means.append(mu)
            changes[block.group] += excess
            score = torch.zeros_like(mu)
            score[block.observed] = block.weight*(mu[block.observed]-block.y)
            gradients[block.group] += block.phi.T@score
        data, q = self._aggregate(changes)
        data_gradient = torch.einsum('s,spg->pg', q, gradients)
        penalty = self.ridge*b.square().sum()/2 if self.ridge else b.new_zeros(())
        gradient = data_gradient+self.ridge*b
        value = data+penalty
        _finite(value, 'operator objective')
        _finite(gradient, 'operator gradient')
        return _Point(float(value), gradient, data_gradient, gradients, q, tuple(means),
                      self._details(changes, q, data, penalty))

    @torch.no_grad()
    def value_gradient(self, b):
        point = self._point(self._parameter(b))
        return point.value, point.gradient, point.details

    def _hessian_point(self, d, point):
        answer = torch.zeros(self.shape, dtype=torch.float64)
        for block, mu in zip(self._blocks, point.means):
            field = block.phi@d
            curved = torch.zeros_like(mu)
            curved[block.observed] = (block.weight*point.q[block.group]
                                      *mu[block.observed]*field[block.observed])
            answer += block.phi.T@curved
        if self.aggregation == 'entropic':
            centered = point.group_gradients-point.data_gradient
            products = torch.einsum('spg,pg->s', centered, d)
            answer += torch.einsum('s,s,spg->pg', point.q, products, centered)/self.temperature
        answer += self.ridge*d
        _finite(answer, 'operator Hessian product')
        return answer

    @torch.no_grad()
    def hessian_apply(self, b, d):
        b, d = self._parameter(b), self._parameter(d, 'coefficient direction')
        return self._hessian_point(d, self._point(b))

    def _curve(self, b, d):
        return _Curve(self, b, d, tuple((x.phi@b, x.phi@d) for x in self._blocks))

    @torch.no_grad()
    def directional(self, b, d, alpha):
        b, d = self._parameter(b), self._parameter(d, 'coefficient direction')
        if isinstance(alpha, bool) or not isinstance(alpha, Real) or not math.isfinite(alpha):
            raise ValueError('finite real directional alpha required')
        return self._curve(b, d).at(float(alpha))


@dataclass(frozen=True)
class _Curve:
    risk: NativeOperatorRisk
    b: torch.Tensor
    d: torch.Tensor
    fields: tuple

    def at(self, alpha):
        risk = self.risk
        changes = torch.zeros(len(risk.source_groups), dtype=torch.float64)
        first, second = torch.zeros_like(changes), torch.zeros_like(changes)
        for block, (t, dt) in zip(risk._blocks, self.fields):
            mu, excess = risk._native(block, t+alpha*dt)
            dx = dt[block.observed]
            changes[block.group] += excess
            first[block.group] += block.weight*((mu[block.observed]-block.y)*dx).sum()
            second[block.group] += block.weight*(mu[block.observed]*dx.square()).sum()
        data, q = risk._aggregate(changes)
        derivative = (q*first).sum()
        curvature = (q*second).sum()
        if risk.aggregation == 'entropic':
            curvature += (q*(first-derivative).square()).sum()/risk.temperature
        penalty = self.b.new_zeros(())
        if risk.ridge:
            candidate = self.b+alpha*self.d
            penalty = risk.ridge*candidate.square().sum()/2
            derivative += risk.ridge*(candidate*self.d).sum()
            curvature += risk.ridge*self.d.square().sum()
        values = torch.stack((data+penalty, derivative, curvature))
        _finite(values, 'directional risk/derivatives')
        return (float(values[0]), float(values[1]), float(values[2]),
                risk._details(changes, q, data, penalty))


def _matrix(left, right, coefficients):
    return (left.T*coefficients)@right


def _coefficients(g, left, right):
    return torch.einsum('kp,pg,kg->k', left, g, right)


def _oracle(g, b, radius):
    u, s, vh = torch.linalg.svd(g, full_matrices=False)
    gap = float((g*b).sum()+radius*s[0])
    if gap < -1e-10*max(1., radius*float(s[0])):
        raise FloatingPointError('negative exact-oracle gap for feasible iterate')
    return u[:, 0], -radius*vh[0], max(0., gap)


def _line_search(curve, *, tolerance, steps):
    """Bracket a convex derivative root; unsafe trial fields shrink the bracket.

    Cache Phi*B and Phi*D once. Returning alpha=0 explicitly means no accepted
    finite improvement, not convergence of the statistical model.
    """
    initial = curve.at(0.)
    if initial[1] >= 0:
        return 0., initial[0], 1, 0
    evaluations, failures = 1, 0
    best_alpha, best_value = 0., initial[0]
    low, high = 0., 1.
    try:
        end = curve.at(1.)
        evaluations += 1
        if end[0] < best_value:
            best_alpha, best_value = 1., end[0]
        if end[1] <= 0:
            return best_alpha, best_value, evaluations, failures
    except FloatingPointError:
        failures += 1
        evaluations += 1
    alpha = min(.5, max(0., -initial[1]/initial[2])) if initial[2] > 0 else .5
    if not 0 < alpha < 1:
        alpha = .5
    for _ in range(steps):
        try:
            value, derivative, curvature, _ = curve.at(alpha)
            evaluations += 1
        except FloatingPointError:
            evaluations += 1
            failures += 1
            high = alpha
            alpha = (low+high)/2
            continue
        if value < best_value:
            best_alpha, best_value = alpha, value
        if abs(derivative) <= tolerance*max(1., abs(initial[1])):
            break
        if derivative < 0:
            low = alpha
        else:
            high = alpha
        if high-low <= tolerance:
            break
        newton = alpha-derivative/curvature if curvature > 0 else float('nan')
        alpha = newton if math.isfinite(newton) and low < newton < high else (low+high)/2
    return best_alpha, best_value, evaluations, failures


@dataclass(frozen=True)
class OperatorFit:
    """S_j=left_atoms[j,:,None]*right_atoms[j,None,:], no SVD truncation.

    Right atoms contain -radius. All selected atoms, including a zero coefficient,
    are retained exactly; unused simplex mass belongs to the implicit zero atom.
    """
    left_atoms: torch.Tensor
    right_atoms: torch.Tensor
    coefficients: torch.Tensor
    history: tuple[dict, ...]
    source_groups: tuple[str, ...]
    fit_case_ids: tuple[str, ...]
    last_gap: float
    radius: float
    aggregation: str
    temperature: float
    ridge: float
    requested_steps: int
    completed_steps: int
    stop_reason: str

    @property
    def matrix(self):
        return _matrix(self.left_atoms, self.right_atoms, self.coefficients)


@torch.no_grad()
def fit_operator(blocks, *, radius, steps, aggregation='entropic', temperature=1.,
                 ridge=0., correction_steps=2, inner_steps=12, gap_tolerance=1e-8,
                 line_tolerance=1e-11, line_steps=60, armijo=1e-4,
                 backtracking_steps=30, damping=1e-8, guard=None):
    """Finite exact-oracle FW with true count-risk line search and correction.

    Each correction uses a fixed current robust Hessian in a matrix-free
    quadratic-FW simplex subproblem, then a true-risk Armijo line search. It is
    an approximate corrective step, not an exact fully-corrective solve. The
    accepted ordinary FW step is preserved when correction fails. Statistical
    ridge belongs to the risk; numerical damping belongs only to this solve.
    No real data loading, feature fitting, checkpoint selection or I/O occurs.
    """
    radius = _number(radius, 'radius', positive=True)
    steps = _integer(steps, 'steps')
    correction_steps = _integer(correction_steps, 'correction_steps')
    inner_steps = _integer(inner_steps, 'inner_steps', positive=True)
    line_steps = _integer(line_steps, 'line_steps', positive=True)
    backtracking_steps = _integer(backtracking_steps, 'backtracking_steps', positive=True)
    gap_tolerance = _number(gap_tolerance, 'gap_tolerance')
    line_tolerance = _number(line_tolerance, 'line_tolerance', positive=True)
    armijo = _number(armijo, 'armijo', positive=True)
    if armijo >= 1:
        raise ValueError('Armijo constant must be less than one')
    damping = _number(damping, 'numerical damping', positive=True)
    risk = NativeOperatorRisk(blocks, aggregation, temperature, ridge)
    left = torch.empty((0, risk.shape[0]), dtype=torch.float64)
    right = torch.empty((0, risk.shape[1]), dtype=torch.float64)
    alpha = torch.empty(0, dtype=torch.float64)
    b = _matrix(left, right, alpha)
    point = risk._point(b)
    history = [dict(step=0, block='initial', objective=point.value, coefficient_mass=0.,
                    **point.details)]
    stop_reason, completed = 'step_budget', 0
    for step in range(1, steps+1):
        if guard is not None:
            guard()
        u, v, gap = _oracle(point.gradient, b, radius)
        if gap <= gap_tolerance:
            stop_reason = 'gap_tolerance'
            break
        direction = u[:, None]*v[None, :]-b
        gamma, _, evaluations, failures = _line_search(risk._curve(b, direction),
            tolerance=line_tolerance, steps=line_steps)
        if gamma == 0:
            stop_reason = 'line_search_no_decrease'
            break
        candidate_left = torch.cat((left, u[None]), 0)
        candidate_right = torch.cat((right, v[None]), 0)
        candidate_alpha = torch.cat(((1-gamma)*alpha, alpha.new_tensor([gamma])))
        candidate_b = _matrix(candidate_left, candidate_right, candidate_alpha)
        candidate = risk._point(candidate_b)
        # Verify the actually stored factorized iterate, not only the cached
        # line interpolation, before accepting its true-risk decrease.
        if candidate.value >= point.value:
            stop_reason = 'line_search_no_decrease'
            break
        left, right, alpha, b, point = (candidate_left, candidate_right,
            candidate_alpha, candidate_b, candidate)
        completed = step
        history.append(dict(step=step, block='fw', objective=point.value,
            coefficient_mass=float(alpha.sum()), gap_before=gap,
            line_evaluations=evaluations, line_failures=failures, **point.details))
        for _ in range(correction_steps):
            if guard is not None:
                guard()
            c = _coefficients(point.gradient, left, right)
            beta = alpha.clone()
            # Damping is a fixed positive numerical scale for this inner solve,
            # not a new penalty in the fitted objective or source weighting.
            nu = damping*max(1., float(c.abs().max()))

            def product(d):
                matrix_d = _matrix(left, right, d)
                return _coefficients(risk._hessian_point(matrix_d, point), left, right)+nu*d

            for _ in range(inner_steps):
                a = c+product(beta-alpha)
                vertex = torch.zeros_like(beta)
                smallest, index = a.min(0)
                if smallest < 0:
                    vertex[index] = 1.
                d = vertex-beta
                if not torch.any(d):
                    break
                numerator = -float(a@d)
                if numerator <= 0:
                    break
                denominator = float(d@product(d))
                if not math.isfinite(denominator) or denominator <= 0:
                    raise FloatingPointError('nonpositive damped quadratic curvature')
                fraction = min(1., numerator/denominator)
                beta = (1-fraction)*beta+fraction*vertex
            coefficient_direction = beta-alpha
            slope = float(c@coefficient_direction)
            if slope >= 0 or not torch.any(coefficient_direction):
                break
            accepted = False
            fraction, failures, evaluations = 1., 0, 0
            for _ in range(backtracking_steps):
                trial_alpha = (1-fraction)*alpha+fraction*beta
                trial_b = _matrix(left, right, trial_alpha)
                try:
                    trial_point = risk._point(trial_b)
                    evaluations += 1
                except FloatingPointError:
                    failures += 1
                    evaluations += 1
                    fraction /= 2
                    continue
                if (trial_point.value < point.value and
                        trial_point.value <= point.value+armijo*fraction*slope):
                    alpha, b, point = trial_alpha, trial_b, trial_point
                    accepted = True
                    history.append(dict(step=step, block='correction', objective=point.value,
                        coefficient_mass=float(alpha.sum()), line_evaluations=evaluations,
                        line_failures=failures, **point.details))
                    break
                fraction /= 2
            if not accepted:
                break
    if torch.any(alpha < 0) or float(alpha.sum()) > 1+1e-12:
        raise FloatingPointError('atom simplex feasibility lost')
    _, _, gap = _oracle(point.gradient, b, radius)
    if guard is not None:
        guard()
    return OperatorFit(left.clone(), right.clone(), alpha.clone(), tuple(history),
        risk.source_groups, risk.fit_case_ids, gap, radius, risk.aggregation,
        risk.temperature, risk.ridge, steps, completed, stop_reason)
