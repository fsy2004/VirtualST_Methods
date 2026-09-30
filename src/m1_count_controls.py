"""Ordinary logistic/Haar/ridge controls for the new count-field S4 card.

Independent implementation, no external copied code or innovation claim.
Counts/trials are fitting observations only. All predict APIs omit them.
Fitting requires an explicit prospective card ID (or a declared computational
fixture ID); this string is an audit hook, not verification of a scientific freeze.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from src.m1_count_field import CountFieldExample, EPSILON, build_hierarchy, binomial_objective

ROOT_STABILIZATION = 1e-6
REPORT_WEIGHT = 1.0
FAMILIES = ('tree_logit', 'gaussian_tree', 'flexible_context', 'morphology')


def _support(features, geometry, mass):
    x, g, m = (np.asarray(v, dtype=float) for v in (features, geometry, mass))
    if x.ndim != 2 or not len(x) or x.shape[1] < 1 or g.shape != (len(x), 2) or m.shape != (len(x),):
        raise ValueError('Nonempty paired H&E features, 2D geometry and spatial mass required')
    if not all(np.isfinite(v).all() for v in (x, g, m)) or np.any(m <= 0) or not np.isfinite(m.sum()):
        raise ValueError('Finite descriptors and positive finite spatial mass required')
    return x, g, m / m.sum()


def fit_feature_scaler(examples):
    """Same patient-equal spatial-mass scaler as the candidate; no C/L input."""
    if not examples:
        raise ValueError('Nonempty fitting role required')
    supports = [_support(e.features, e.geometry, e.mass) for e in examples]
    d = supports[0][0].shape[1]
    if any(x.shape[1] != d for x, _, _ in supports):
        raise ValueError('Shared H&E feature dimension required')
    center = np.mean([m @ x for x, _, m in supports], axis=0)
    variance = np.mean([m @ ((x - center) ** 2) for x, _, m in supports], axis=0)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    return center, scale


def signed_haar_design(hierarchy, max_depth):
    """Shared depth coefficients, not one free coefficient per tree node.

    For an internal node j with left fraction r_j, each column contribution is
    (1-r_j)*h_j in its left subtree and -r_j*h_j in its right subtree.
    These are spatial-mass-zero detail columns. Logistic decoding does not
    inherit the candidate's probability-mass conservation.
    """
    if not isinstance(max_depth, int) or max_depth < 0 or hierarchy['levels'] > max_depth:
        raise ValueError('Finite depth bank must contain all hierarchy levels')
    root_size = len(hierarchy['root_context'])
    context_size = hierarchy['context_size']
    design = np.zeros((hierarchy['native_sites'], root_size + max_depth * context_size))
    design[:, :root_size] = hierarchy['root_context']
    for node in hierarchy['nodes']:
        if node['left'] is None:
            continue
        start = root_size + node['depth'] * context_size
        columns = slice(start, start + context_size)
        left = hierarchy['nodes'][node['left']]['ids']
        right = hierarchy['nodes'][node['right']]['ids']
        design[left, columns] += (1 - node['ratio']) * node['context']
        design[right, columns] -= node['ratio'] * node['context']
    return design


def _quadratic(x):
    return np.column_stack([x[:, j] * x[:, k] for j in range(x.shape[1]) for k in range(j, x.shape[1])])


def control_design(features, geometry, mass, *, family='tree_logit', max_depth=4):
    """Input is already fit-scaled H&E; geometry/mass remain lawful support."""
    if family not in FAMILIES or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError('Unknown family or invalid finite depth')
    x, g, m = _support(features, geometry, mass)
    tree = build_hierarchy(x, g, m, max_depth=max_depth)
    root_size = len(tree['root_context'])
    root = np.broadcast_to(tree['root_context'], (len(x), root_size))
    if family == 'morphology':
        local = np.c_[x, _quadratic(x), (x[:, :, None] * (m @ x)[None, None, :]).reshape(len(x), -1)]
        design = np.c_[root, local]
        detail_weights = np.ones(local.shape[1])
    else:
        design = signed_haar_design(tree, max_depth)
        detail_weights = np.repeat(np.arange(1, max_depth + 1), tree['context_size']).astype(float)
        if family == 'flexible_context':
            # Explicit additional capacity. The second trig coordinate uses x1
            # when d=1; the scientific card records its actual feature dimension.
            local = np.c_[x, x * x, np.sin(7 * x[:, 0]), np.cos(7 * x[:, min(1, x.shape[1]-1)])]
            global_context = np.r_[m @ x, m @ (x * x)]
            interactions = (local[:, :, None] * global_context[None, None, :]).reshape(len(x), -1)
            extra = np.c_[local, interactions]
            design = np.c_[design, extra]
            detail_weights = np.r_[detail_weights, np.ones(extra.shape[1])]
    return design, np.r_[np.full(root_size, ROOT_STABILIZATION), detail_weights], root_size


def penalty_diagonal(feature_weights, root_size, penalty):
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError('Nonnegative finite penalty required')
    out = np.asarray(feature_weights, dtype=float).copy()
    out[:root_size] = ROOT_STABILIZATION
    out[root_size:] *= penalty
    return out


def _observations(example, native_sites):
    c, l = np.asarray(example.counts, dtype=float), np.asarray(example.library, dtype=float)
    binomial_objective(np.full(len(c), .5), c, l)
    if c.ndim != 1 or len(c) != native_sites:
        raise ValueError('Native count support mismatch')
    a = np.empty((0, native_sites)) if example.operators is None else np.asarray(example.operators, dtype=float)
    if a.ndim != 2 or a.shape[1] != native_sites or not np.isfinite(a).all():
        raise ValueError('Finite paired fitting operator bank required')
    return c, l, a


def count_value_gradient(parameter, designs, observations, ridge, native_loss='binomial'):
    """Patient-equal binomial or fixed working-Gaussian loss + reports + ridge."""
    b, r = np.asarray(parameter, dtype=float), np.asarray(ridge, dtype=float)
    if b.ndim != 1 or r.shape != b.shape or not np.isfinite(b).all() or len(designs) != len(observations) or not designs:
        raise ValueError('Paired finite parameters, designs and patients required')
    if native_loss not in ('binomial', 'working_gaussian'):
        raise ValueError('Unknown fixed native observation loss')
    loss, gradient = float(np.dot(r, b*b)), 2*r*b
    for design, (c, l, a) in zip(designs, observations):
        s = expit(design @ b)
        p = EPSILON + (1 - 2*EPSILON)*s
        derivative = (1 - 2*EPSILON)*s*(1-s)
        if native_loss == 'binomial':
            native = -(c*np.log(p) + (l-c)*np.log1p(-p)).sum()/l.sum()
            dp = (-c/p + (l-c)/(1-p))/l.sum()
        else:
            # A working weighted fraction loss, not a variance/coverage model.
            native = .5*np.dot(l,(p-c/l)**2)/l.sum()
            dp = l*(p-c/l)/l.sum()
        report = 0.0
        if len(a):
            residual = a @ (p-c/l)
            report = float(np.mean(residual*residual))
            dp = dp + REPORT_WEIGHT * 2 * (a.T @ residual) / len(a)
        loss += float(native + REPORT_WEIGHT*report)/len(designs)
        gradient += design.T @ (dp * derivative)/len(designs)
    return loss, gradient


def _require_card(card_id):
    if not isinstance(card_id, str) or not card_id.strip():
        raise ValueError('Fitting requires a prospectively frozen card_id or labeled computational fixture ID')


def fit_control(examples, *, family='tree_logit', max_depth=4, penalty=.01, maxiter=200, card_id=None):
    """Fit only inside the named frozen fitting role; never selects its menu."""
    from scipy.optimize import minimize
    _require_card(card_id)
    if not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError('Positive finite optimizer iteration limit required')
    center, scale = fit_feature_scaler(examples)
    designs, observed = [], []
    root_size = weights = None
    for e in examples:
        design, weights, root_size = control_design((np.asarray(e.features)-center)/scale, e.geometry, e.mass,
                                                   family=family, max_depth=max_depth)
        designs.append(design)
        observed.append(_observations(e, len(design)))
    ridge = penalty_diagonal(weights, root_size, penalty)
    initial = np.zeros(designs[0].shape[1])
    pooled = np.mean([(c/l).mean() for c, l, _ in observed])
    pooled = np.clip(pooled, 1e-5, 1-1e-5)
    initial[0] = np.log(pooled/(1-pooled))
    native_loss = 'working_gaussian' if family == 'gaussian_tree' else 'binomial'
    result = minimize(count_value_gradient, initial, args=(designs, observed, ridge, native_loss), jac=True,
                      method='L-BFGS-B', options={'maxiter':maxiter, 'ftol':1e-12, 'gtol':1e-8})
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError('Control optimization incomplete: '+str(result.message))
    return {'family':family,'parameter':result.x,'feature_center':center,'feature_scale':scale,
            'max_depth':max_depth,'penalty':penalty,'objective':float(result.fun),'fit_patients':len(examples),
            'optimizer_iterations':int(result.nit),'optimizer_status':str(result.message),
            'parameter_count':len(result.x),'root_size':root_size,'native_loss':native_loss,'card_id':card_id,
            'status':'FITTING_RESULT_ONLY_NO_COVERAGE_OR_EFFICACY_CLAIM'}


def predict_control(model, features, geometry, mass):
    """Common native fractions, independent of query/counts/library."""
    x = (np.asarray(features, dtype=float)-model['feature_center'])/model['feature_scale']
    design, _, _ = control_design(x, geometry, mass, family=model['family'], max_depth=model['max_depth'])
    return EPSILON + (1 - 2*EPSILON)*expit(design @ model['parameter'])


def direct_design(features, geometry, mass, operators):
    """Legal query-head features; no target trial count enters this design.

    The head includes global H&E first/second moments, operator-aggregated local
    H&E/quadratic/coordinate descriptors and interactions. Its query-only global
    terms permit a direct endpoint bias and need not be a coherent native field.
    """
    x, g, m = _support(features, geometry, mass)
    a = np.asarray(operators, dtype=float)
    if a.ndim != 2 or a.shape[1] != len(x) or not np.isfinite(a).all():
        raise ValueError('Legal finite operator rows on this support required')
    global_context = np.r_[1., m@x, m@(x*x)]
    coordinate_scale = np.ptp(g, axis=0)
    coordinate_scale[coordinate_scale < 1e-8] = 1.
    coordinates = (g-m@g)/coordinate_scale
    local = np.c_[np.ones(len(x)), x, _quadratic(x), coordinates]
    means = a @ local
    interactions = (means[:, :, None]*global_context[None, None, 1:]).reshape(len(a), means.shape[1]*(len(global_context)-1))
    design = np.c_[np.broadcast_to(global_context,(len(a),len(global_context))), means, interactions]
    return design, len(global_context)


def fit_direct(examples, *, penalty=1e-6, card_id=None):
    """Patient-equal, operator-equal MSE ridge of supplied A(C/L)."""
    _require_card(card_id)
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError('Nonnegative finite direct penalty required')
    center, scale = fit_feature_scaler(examples)
    designs, targets, root_size = [], [], None
    for e in examples:
        c,l,a = _observations(e, len(e.features))
        if not len(a):
            raise ValueError('Direct fitting needs nonempty prespecified operator bank per patient')
        design, root_size = direct_design((np.asarray(e.features)-center)/scale,e.geometry,e.mass,a)
        designs.append(design);targets.append(a @ (c/l))
    size = designs[0].shape[1]
    ridge = np.r_[np.full(root_size,ROOT_STABILIZATION),np.full(size-root_size,penalty)]
    gram, rhs = np.diag(ridge), np.zeros(size)
    for design, target in zip(designs, targets):
        weight = 1/(len(designs)*len(target))
        gram += weight*(design.T@design);rhs += weight*(design.T@target)
    parameter = np.linalg.lstsq(gram,rhs,rcond=None)[0]
    objective = float(np.dot(ridge,parameter*parameter))
    for design,target in zip(designs,targets):objective += float(np.mean((design@parameter-target)**2))/len(designs)
    if not np.isfinite(parameter).all() or not np.isfinite(objective):
        raise RuntimeError('Direct ridge solution is not finite')
    return {'family':'direct_report','parameter':parameter,'feature_center':center,'feature_scale':scale,
            'penalty':penalty,'objective':objective,'parameter_count':size,'root_size':root_size,
            'fit_patients':len(examples),'card_id':card_id,'common_native_field':False,
            'status':'DIRECT_REPORT_CONTROL_ONLY_NO_COVERAGE_OR_EFFICACY_CLAIM'}


def predict_direct(model, features, geometry, mass, operators):
    x = (np.asarray(features,dtype=float)-model['feature_center'])/model['feature_scale']
    design,_ = direct_design(x,geometry,mass,operators)
    return design @ model['parameter']
