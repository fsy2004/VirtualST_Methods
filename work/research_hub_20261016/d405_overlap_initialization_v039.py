"""UNSELECTED non-oracle factorial/spectral/cube initializer and whole fit bridge.

No entry-point, original data loading, installs or external resources. Existing
overlap sources remain unchanged. All spectral rejection paths return the actual
original seeded model; a failed initializer is never relabelled a recovery.
"""
from dataclasses import asdict, dataclass, replace
import copy
import hashlib
import itertools
import math
import torch

from work.research_hub_20261016.d405_overlap_model_v039 import (
    OverlapConfig, OverlapPredictor, prediction_state,
)
from work.research_hub_20261016.d405_overlap_fit_v039 import (
    OverlapFitSpec, PartitionContract, initialize, eligibility, conditional_logjoint,
    denominators, exact_posteriors, full_objective, parameter_penalty, native_gn_blocks, _step, training_signature, field_identity,
)


@dataclass(frozen=True)
class SpectralSpec:
    seed: int = 405039
    contractions: int = 8
    auxiliary_cap: int = 128
    minimum_sources: int = 1
    minimum_rows: int = 8
    rank_floor: float = 1e-7
    negative_mass_tolerance: float = 1e-6
    gap_floor: float = 1e-6
    column_sum_floor: float = 1e-8
    probability_floor: float = 1e-8
    weight_floor: float = 1e-6
    negativity_tolerance: float = 1e-6
    projection_tolerance: float = 1e-5
    reconstruction_tolerance: float = .05
    cube_tolerance: float = .05
    cube_rank_floor: float = 1e-6
    natural_projection_tolerance: float = 1e-6
    cube_candidates: int = 2000
    cube_ties: int = 4
    tie_tolerance: float = 1e-7
    gauge_tolerance: float = 1e-9
    h_steps: int = 5
    b_steps: int = 5
    total_steps: int = 5

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('finite saved seed')
        for name, cap in (('contractions', 64), ('auxiliary_cap', 512), ('minimum_sources', 100000),
                          ('minimum_rows', 10000000), ('cube_candidates', 50000), ('cube_ties', 32)):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= cap:
                raise ValueError('positive finite cap '+name)
        for name in ('h_steps', 'b_steps', 'total_steps'):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 10000:
                raise ValueError('bounded finite warm count')
        for name in ('rank_floor', 'negative_mass_tolerance', 'gap_floor', 'column_sum_floor',
                     'probability_floor', 'weight_floor', 'negativity_tolerance', 'projection_tolerance',
                     'reconstruction_tolerance', 'cube_tolerance', 'cube_rank_floor',
                     'natural_projection_tolerance', 'tie_tolerance', 'gauge_tolerance'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('positive finite admission tolerance '+name)


def saved_contractions(auxiliary_size, spec):
    """Independent saved finite contraction directions, never fitted to outcomes."""
    spec.validate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        eta = torch.randn(spec.contractions, auxiliary_size, dtype=torch.float64)
    return eta/eta.norm(dim=1, keepdim=True)


def factorial_row(y, contractions):
    """Exact without-replacement M1/M2/contracted M3 for a full row N>=3.

    No A**3 object is allocated. eta has shape C,A; returned M3 has C,A,A.
    All repeated-index factorial corrections are included.
    """
    if y.dtype != torch.float64 or y.ndim != 1 or contractions.dtype != torch.float64 or contractions.ndim != 2 or contractions.shape[1] != len(y):
        raise ValueError('float64 y[A], contractions[C,A]')
    N = y.sum()
    if not bool(torch.isfinite(y).all()) or not bool((y >= 0).all()) or not bool((y == y.floor()).all()) or float(N) < 3:
        raise ValueError('nonnegative integer full row N>=3')
    if not bool(torch.isfinite(contractions).all()):
        raise ValueError('finite contractions')
    outer = y[:, None]*y[None, :]
    M2 = (outer-torch.diag(y))/(N*(N-1))
    dot = contractions@y
    numerator = outer[None, :, :]*(dot[:, None, None]-contractions[:, :, None]-contractions[:, None, :])
    correction = torch.diag_embed(y[None, :]*dot[:, None]-2*contractions*y[None, :])
    return y/N, M2, (numerator-correction)/(N*(N-1)*(N-2))


def factorial_moments(fields, contract, auxiliary, spec=None, contractions=None):
    """Same rows/weights for EVERY order: row means then active-source means."""
    spec = spec or SpectralSpec()
    spec.validate()
    fields = tuple(fields)
    contract.validate(fields)
    if len(auxiliary) < 2 or len(set(auxiliary)) != len(auxiliary) or not set(auxiliary).issubset(contract.panel):
        raise ValueError('fixed ordered auxiliary block')
    A = len(auxiliary)
    if A > spec.auxiliary_cap:
        raise ValueError('declared dense auxiliary-size cap exceeded')
    eta = saved_contractions(A, spec) if contractions is None else contractions.detach().clone()
    if eta.dtype != torch.float64 or eta.ndim != 2 or eta.shape[1] != A or not 1 <= len(eta) <= 64 or not bool(torch.isfinite(eta).all()):
        raise ValueError('finite saved float64 contractions')
    indices = tuple(contract.panel.index(g) for g in auxiliary)
    sources = sorted(contract.fitting_sources)
    sums = {s: [torch.zeros(A, dtype=torch.float64), torch.zeros(A, A, dtype=torch.float64),
                torch.zeros(len(eta), A, A, dtype=torch.float64)] for s in sources}
    counts = dict.fromkeys(sources, 0)
    complete_counts = dict.fromkeys(sources, 0)
    signatures = [training_signature(t) for t in fields]
    for t in fields:
        y = t.counts[:, list(indices)][eligibility(t, indices)]
        complete_counts[t.source_id] += len(y)
        for row in y[y.sum(1) >= 3]:
            moments = factorial_row(row, eta)
            for dest, value in zip(sums[t.source_id], moments):
                dest.add_(value)
            counts[t.source_id] += 1
    active = [s for s in sources if counts[s] > 0]
    orders = [torch.zeros_like(x) for x in sums[sources[0]]]
    if active:
        for s in active:
            for dest, value in zip(orders, sums[s]):
                dest.add_(value/(len(active)*counts[s]))
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('moment inputs mutated')
    return dict(M1=orders[0], M2=orders[1], M3=orders[2], contractions=eta,
                metadata=dict(eligible_N3_by_source=counts, complete_A_by_source=complete_counts,
                              active_sources=active, zero_eligible_sources=[s for s in sources if s not in active],
                              active_source_weight=1./len(active) if active else None,
                              weighting='same fullA/N>=3 rows at every order; each active source equal after row averaging',
                              auxiliary=list(auxiliary), signatures=signatures, eligible_rows=sum(counts.values())))


def _relative_error(a, b):
    return float((a-b).norm()/b.norm().clamp_min(1e-12))


def recover_spectral(moments, K, spec=None):
    """Whitening and finite contractions with explicit rejection, no ridge repair."""
    spec = spec or SpectralSpec()
    spec.validate()
    M1, M2, M3, eta = (moments[k] for k in ('M1', 'M2', 'M3', 'contractions'))
    report = dict(admitted=False, reason=None, contractions=[], negative_eigenvalue_mass=None)
    meta = moments.get('metadata', {})
    if 'active_sources' in meta and (len(meta['active_sources']) < spec.minimum_sources or meta['eligible_rows'] < spec.minimum_rows):
        report['reason'] = 'insufficient_active_sources_or_N3_rows'
        return report
    if type(K) is not int or K < 1 or K > len(M1):
        report['reason'] = 'K_exceeds_auxiliary_rank_dimension'
        return report
    if (M2.shape != (len(M1), len(M1)) or M3.shape != (len(eta), len(M1), len(M1))
            or eta.shape[1] != len(M1) or any(x.dtype != torch.float64 or not bool(torch.isfinite(x).all()) for x in (M1, M2, M3, eta))):
        raise ValueError('finite dimensioned float64 factorial moments required')
    M2 = (M2+M2.T)/2
    eigenvalues, eigenvectors = torch.linalg.eigh(M2)
    negative_mass = float((-eigenvalues[eigenvalues < 0]).sum())
    report['negative_eigenvalue_mass'] = negative_mass
    report['M2_eigenvalues'] = eigenvalues.tolist()
    if negative_mass > spec.negative_mass_tolerance:
        report['reason'] = 'negative_M2_mass_exceeds_tolerance'
        return report
    if float(eigenvalues[-K]) < spec.rank_floor:
        report['reason'] = 'M2_rank_floor_failed'
        return report
    Q = eigenvectors[:, -K:]/eigenvalues[-K:].sqrt()[None, :]
    admitted = []
    for c in range(len(eta)):
        row = dict(index=c, admitted=False, reason=None)
        contraction = Q.T@M3[c]@Q
        values, vectors = torch.linalg.eigh((contraction+contraction.T)/2)
        gap = float((values[1:]-values[:-1]).min()) if K > 1 else float('inf')
        row['eigenvalues'], row['gap'] = values.tolist(), gap
        if gap < spec.gap_floor:
            row['reason'] = 'contraction_gap_failed'
            report['contractions'].append(row)
            continue
        h = M2@Q@vectors
        sums = h.sum(0)
        if bool((sums.abs() < spec.column_sum_floor).any()):
            row['reason'] = 'tiny_unwhitened_column_sum'
            report['contractions'].append(row)
            continue
        pi_raw, weights_raw = (h/sums[None, :]).T, sums**2
        if float(pi_raw.min()) < -spec.negativity_tolerance or bool((weights_raw < spec.weight_floor).any()):
            row['reason'] = 'negative_composition_or_tiny_weight'
            report['contractions'].append(row)
            continue
        # Tiny admitted negative/zero entries move to a declared positive floor,
        # then renormalize. This is an explicit empirical projection, not an
        # exact spectral identity; displacement and reconstruction are checked.
        pi = pi_raw.clamp_min(spec.probability_floor)
        pi = pi/pi.sum(1, keepdim=True)
        weights = weights_raw/weights_raw.sum()
        displacement = max(float((pi-pi_raw).abs().max()), float((weights-weights_raw).abs().max()))
        row['projection_displacement'] = displacement
        row['raw_weight_sum'] = float(weights_raw.sum())
        if displacement > spec.projection_tolerance or float(pi.min()) < spec.probability_floor*.5 or float(weights.min()) < spec.weight_floor:
            row['reason'] = 'simplex_projection_or_interior_admission_failed'
            report['contractions'].append(row)
            continue
        errors = [_relative_error(weights@pi, M1), _relative_error(pi.T@(weights[:, None]*pi), M2)]
        for j in range(len(eta)):
            estimate = pi.T@((weights*(pi@eta[j]))[:, None]*pi)
            errors.append(_relative_error(estimate, M3[j]))
        row['reconstruction_relative_errors'] = errors
        score = max(errors)
        if not math.isfinite(score) or score > spec.reconstruction_tolerance:
            row['reason'] = 'moment_reconstruction_failed'
        else:
            row['admitted'] = True
            admitted.append((score, -gap, c, pi, weights))
        report['contractions'].append(row)
    if not admitted:
        report['reason'] = 'all_saved_contractions_rejected'
        return report
    selected = min(admitted, key=lambda x: x[:3])
    report.update(admitted=True, reason='admitted', selected_contraction=selected[2], reconstruction_score=selected[0],
                  pi=selected[3], weights=selected[4], whitening=Q)
    return report


def _assignment_dp(cost):
    """Exact K<=8 one-to-one assignment, no scipy; deterministic lexical ties."""
    K = len(cost)
    if K > 8:
        raise ValueError('bitmask assignment capped at8 states')
    values = cost.detach().tolist()
    dp = [None]*(1 << K)
    dp[0] = (0., ())
    for mask in range(1 << K):
        if dp[mask] is None:
            continue
        row = mask.bit_count()
        if row == K:
            continue
        for col in range(K):
            if mask & (1 << col):
                continue
            entry = (dp[mask][0]+values[row][col], dp[mask][1]+(col,))
            nxt = mask | (1 << col)
            if dp[nxt] is None or entry < dp[nxt]:
                dp[nxt] = entry
    return dp[-1]


def reconstruct_cube(pi, P, auxiliary_bound, spec=None):
    """Finite base/singleton enumeration + EXACT assignment + refit and ties."""
    spec = spec or SpectralSpec()
    spec.validate()
    if type(P) is not int or not 1 <= P <= 3 or len(pi) != 2**P or pi.shape[1]-1 < P:
        return dict(admitted=False, reason='cube_P_or_embedding_dimension_cap_failed', candidates=0, ties=[])
    if not bool(torch.isfinite(pi).all()) or not bool((pi > 0).all()):
        return dict(admitted=False, reason='noninterior_cube_compositions', candidates=0, ties=[])
    K = len(pi)
    z = torch.tensor(list(itertools.product((0., 1.), repeat=P)), dtype=torch.float64)
    design = torch.cat((torch.ones(K, 1, dtype=torch.float64), z), dim=1)
    spin_design = torch.cat((torch.ones(K, 1, dtype=torch.float64), 2*z-1), dim=1)
    # Fixed full-rank binary design: reusable exact least-squares map.
    pseudoinverse = torch.linalg.pinv(design)
    points = torch.log(pi[:, 1:])-torch.log(pi[:, :1])
    required = K*math.perm(K-1, P)
    tried, admissible = 0, []
    bound_rejections, max_coefficient_displacement, max_functional_displacement = 0, 0., 0.
    for base in range(K):
        for neighbors in itertools.permutations([i for i in range(K) if i != base], P):
            if tried >= spec.cube_candidates:
                return dict(admitted=False, reason='cube_search_cap_exhausted', candidates=tried,
                            required_candidates=required, ties=[], natural_bound_rejections=bound_rejections,
                            maximum_coefficient_projection_displacement=max_coefficient_displacement,
                            maximum_functional_projection_displacement=max_functional_displacement)
            tried += 1
            axes = points[list(neighbors)]-points[base]
            generated = points[base]+z@axes
            _, assignment = _assignment_dp(((generated[:, None, :]-points[None, :, :])**2).sum(-1))
            coef = pseudoinverse@points[list(assignment)]
            # Cube geometry is reconstructed in binary coordinates, but the
            # CURRENT bounded/penalized model is SPIN Walsh. Convert BEFORE
            # any natural-bound admission/projection, not after binary boxes.
            spin_coef = torch.cat((coef[:1]+.5*coef[1:].sum(0, keepdim=True), .5*coef[1:]), 0)
            singular = torch.linalg.svdvals(spin_coef[1:].T)
            if len(singular) < P or float(singular[-1]) < spec.cube_rank_floor:
                continue
            projected = spin_coef.clamp(-auxiliary_bound, auxiliary_bound)
            displacement = float((projected-spin_coef).abs().max())
            functional_displacement = float((spin_design@projected-design@coef).abs().max())
            max_coefficient_displacement = max(max_coefficient_displacement, displacement)
            max_functional_displacement = max(max_functional_displacement, functional_displacement)
            if displacement > spec.natural_projection_tolerance:
                bound_rejections += 1
                continue
            residual = float((spin_design@projected-points[list(assignment)]).abs().max())
            if residual <= spec.cube_tolerance:
                admissible.append(dict(residual=residual, assignment=assignment, base=base, neighbors=neighbors,
                                       v=projected[0], U=projected[1:].T, projection_displacement=displacement,
                                       functional_projection_displacement=functional_displacement,
                                       coordinate_law='SPIN v=v_binary+.5sum(U_binary), U=.5U_binary; bounds assessed after conversion',
                                       singular_values=singular.tolist()))
    if not admissible:
        return dict(admitted=False, reason='cube_fit_rank_or_natural_bounds_failed', candidates=tried,
                    required_candidates=required, ties=[], natural_bound_rejections=bound_rejections,
                    maximum_coefficient_projection_displacement=max_coefficient_displacement,
                    maximum_functional_projection_displacement=max_functional_displacement)
    admissible.sort(key=lambda row: (row['residual'], row['assignment'], row['base'], row['neighbors']))
    best = admissible[0]['residual']
    ties, seen = [], set()
    for row in admissible:
        if row['residual'] > best+spec.tie_tolerance:
            break
        if row['assignment'] not in seen:
            ties.append(row)
            seen.add(row['assignment'])
    # The NEW spin all-pair law/degree penalties are closed under signed bit
    # permutations. Do not charge exact gauge copies as distinct cube starts.
    representatives, gauge_copies = [], []
    for row in ties:
        matched = None
        for j, ref in enumerate(representatives):
            best_distance = float('inf')
            for permutation in itertools.permutations(range(P)):
                for signs in itertools.product((-1., 1.), repeat=P):
                    transformed = row['U'][:, list(permutation)]*row['U'].new_tensor(signs)[None, :]
                    distance = max(float((row['v']-ref['v']).abs().max()), float((transformed-ref['U']).abs().max()))
                    best_distance = min(best_distance, distance)
            if best_distance <= spec.gauge_tolerance:
                matched = (j, best_distance)
                break
        if matched is None:
            representatives.append(row)
        else:
            gauge_copies.append(dict(assignment=list(row['assignment']), representative=matched[0], coefficient_distance=matched[1]))
    return dict(admitted=True, reason='admitted', candidates=tried, required_candidates=required,
                material_ties=len(ties), gauge_classes=len(representatives), gauge_copies=gauge_copies,
                retained_ties=min(len(representatives), spec.cube_ties), ties=representatives[:spec.cube_ties],
                natural_bound_rejections=bound_rejections,
                maximum_coefficient_projection_displacement=max_coefficient_displacement,
                maximum_functional_projection_displacement=max_functional_displacement)


def _model_hash(model):
    h = hashlib.sha256()
    h.update(repr((asdict(model.config), model.panel, model.auxiliary, model.scaler.feature_identity,
                   model.scaler.fitting_field_ids)).encode())
    for name, value in (('scaler_mean', model.scaler.mean), ('scaler_scale', model.scaler.scale)):
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    for name, value in model.state_dict().items():
        h.update(repr((name, str(value.dtype), tuple(value.shape))).encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def _warm_step(model, parameters, objective, fit_spec, phase):
    parameters = tuple(parameters)
    loss = objective()
    before = float(loss.detach())
    if not math.isfinite(before):
        return dict(phase=phase, accepted=False, reason='nonfinite_phase_incumbent', trials=0)
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):
        return dict(phase=phase, accepted=False, reason='nonfinite_phase_gradient', before=before, after=before, trials=0)
    old = [p.detach().clone() for p in parameters]
    proposals = []
    for trial in range(fit_spec.backtracks):
        step = fit_spec.initial_step*(.5**trial)
        with torch.no_grad():
            for p, value, grad in zip(parameters, old, gradients):
                p.copy_(value if grad is None else value-step*grad)
            model.project_()
            after = float(objective())
        proposals.append(after if math.isfinite(after) else None)
        if math.isfinite(after) and after <= before and any(not torch.equal(p.detach(), x) for p, x in zip(parameters, old)):
            return dict(phase=phase, accepted=True, before=before, after=after, trials=trial+1, step=step, proposals=proposals)
    with torch.no_grad():
        for p, value in zip(parameters, old):
            p.copy_(value)
    return dict(phase=phase, accepted=False, before=before, after=before, trials=fit_spec.backtracks,
                proposals=proposals, reason='finite_phase_line_search_stalled')


def _conditional_warm_objective(model, fields, fit_spec):
    sources, _, complete = denominators(model, fields)
    value = model.v.new_zeros(())
    for field in fields:
        if complete[field.source_id]:
            value = value-torch.logsumexp(conditional_logjoint(model, field), 1).sum()/(len(sources)*complete[field.source_id])
    return value+parameter_penalty(model, fit_spec)


def _spectral_plain_report(spectral):
    return {k: v for k, v in spectral.items() if k not in ('pi', 'weights', 'whitening')}


def make_warm_start(fields, contract, auxiliary, config=None, fit_spec=None, spectral_spec=None,
                    contractions=None, assignment_index=0):
    """Actual seeded fallback -> moments -> spectral/cube -> H/B/total warm fit.

    Returns training-private model/evidence. No original arrays are opened.
    All phases are finite; U/v fixed during H fitting. P<=3 and A>=2**P are
    spectral restrictions; outside them the original admitted seeded model is
    returned unchanged. free_flat gets the SAME projected structured warm state.
    """
    fields = tuple(fields)
    config, fit_spec, spectral_spec = config or OverlapConfig(), fit_spec or OverlapFitSpec(), spectral_spec or SpectralSpec()
    config.validate()
    fit_spec.validate()
    spectral_spec.validate()
    if type(assignment_index) is not int or assignment_index < 0:
        raise ValueError('nonnegative retained assignment index')
    structured_config = replace(config, free_flat=False)
    model, seeded = initialize(fields, contract, auxiliary, structured_config, fit_spec)
    signatures = [training_signature(t) for t in fields]
    record = dict(status='SEEDED_FALLBACK', seeded_initialization=seeded, reason=None,
                  spectral_spec=asdict(spectral_spec), warm_events=[], assignment_index=assignment_index,
                  initializer_fit_spec=asdict(fit_spec),
                  RNA_consumption='fitting-only completeA/N>=3 factorials, all completeA conditional warm rows, observed B native warm targets and observed A total-map targets',
                  teaching_control='all spectral/moment/H-warm costs charged to both; alpha0 after this initialization is not overall no-auxiliary teaching',
                  actual_h_conditional_steps=0, actual_b_native_steps=0, actual_total_steps=0)
    record['coordinate_law'] = 'NEW spin Walsh all-pair H heads; binary cube logratios converted before degree bounds; no conversion of old nonlinear H warm models'
    evidence = {}
    if config.programmes > 3 or len(auxiliary) < 2**config.programmes or len(auxiliary) > spectral_spec.auxiliary_cap:
        record['reason'] = 'spectral_P_rank_or_auxiliary_cap_unsupported'
    else:
        moments = factorial_moments(fields, contract, auxiliary, spectral_spec, contractions)
        evidence['moments'] = moments
        spectral = recover_spectral(moments, 2**config.programmes, spectral_spec)
        record['moments_metadata'], record['spectral'] = moments['metadata'], _spectral_plain_report(spectral)
        record['saved_contractions'] = moments['contractions'].tolist()
        if not spectral['admitted']:
            record['reason'] = spectral['reason']
        else:
            cube = reconstruct_cube(spectral['pi'], config.programmes, config.auxiliary_bound, spectral_spec)
            evidence.update(spectral=spectral, cube=cube)
            record['cube'] = {k: v for k, v in cube.items() if k != 'ties'}
            if not cube['admitted']:
                record['reason'] = cube['reason']
            elif assignment_index >= len(cube['ties']):
                raise ValueError('requested assignment outside predeclared retained ties')
            else:
                chosen = cube['ties'][assignment_index]
                with torch.no_grad():
                    model.v.copy_(chosen['v'])
                    model.U.copy_(chosen['U'])
                    # NEW spin all-pair H heads, uniform initially. No old
                    # nonlinear binary H model is silently reinterpreted.
                    # Uniform initial state prior; then learn H from RNA-only
                    # conditional evidence with recovered emissions fixed.
                    for head in (model.node_head, model.edge_head):
                        if head is not None:
                            head.weight.zero_()
                            head.bias.zero_()
                    model.project_()
                record.update(status='SPECTRAL_CUBE_ADMITTED', reason='admitted',
                              selected_assignment=list(chosen['assignment']), cube_residual=chosen['residual'],
                              spin_coefficient_projection_displacement=chosen['projection_displacement'],
                              spin_functional_projection_displacement=chosen['functional_projection_displacement'],
                              cube_tie_assignments=[list(row['assignment']) for row in cube['ties']],
                              spectral_weights=spectral['weights'].tolist(),
                              admission_is_initializer_only=True)
                h_parameters = tuple(model.encoder.parameters())+tuple(model.node_head.parameters())+(tuple(model.edge_head.parameters()) if model.edge_head is not None else ())
                h_budget = spectral_spec.h_steps if fit_spec.alpha > 0 else 0
                record['actual_h_conditional_steps'] = h_budget
                record['actual_b_native_steps'] = spectral_spec.b_steps if model.B else 0
                record['actual_total_steps'] = spectral_spec.total_steps
                record['h_warm_skipped_alpha0'] = fit_spec.alpha == 0
                for step in range(h_budget):
                    record['warm_events'].append(dict(phase_iteration=step, **_warm_step(model, h_parameters,
                        lambda: _conditional_warm_objective(model, fields, fit_spec), fit_spec, 'H_conditional_U_v_fixed')))
                native_spec = replace(fit_spec, alpha=0.)
                for step in range(spectral_spec.b_steps if model.B else 0):
                    record['warm_events'].extend(dict(phase_iteration=step, warm_stage='B_native_warm', **event)
                        for event in native_gn_blocks(model, fields, native_spec))
                for step in range(spectral_spec.total_steps):
                    record['warm_events'].append(dict(phase_iteration=step, **_warm_step(model, model.total_head.parameters(),
                        lambda: full_objective(model, fields, native_spec), fit_spec, 'A_native_total')))
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('initializer fitting inputs changed')
    warm = dict(model=model, report=record, evidence=evidence, signatures=signatures,
                partition=asdict(contract), fit_spec=asdict(fit_spec), model_hash=_model_hash(model))
    if config.free_flat:
        warm = paired_flat_warm(warm, flat_prior=config.flat_prior)
    return warm


def paired_flat_warm(warm, flat_prior=True):
    """Copy the actual structured warm state; flat residuals0, no oracle boost.

    Moment/cube/H/B/total work is charged to both. No additional raw-flat start
    is silently supplied; such a start would be a separate fitting opportunity.
    """
    model = warm['model']
    if model.config.free_flat or warm['model_hash'] != _model_hash(model):
        raise ValueError('unchanged structured warm state required')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        flat = OverlapPredictor(replace(model.config, free_flat=True, flat_prior=flat_prior), model.panel, model.auxiliary, model.scaler)
    tensors = flat.state_dict()
    for name, value in model.state_dict().items():
        tensors[name] = value.detach().clone()
    flat.load_state_dict(tensors, strict=True)
    result = dict(warm)
    result['model'] = flat
    result['report'] = copy.deepcopy(warm['report'])
    result['report']['flat_reference'] = 'same projected structured warm parameters/predictions; zero residuals; entire initialization work charged'
    result['model_hash'] = _model_hash(flat)
    return result


def fit_from_warm(warm, fields, contract, fit_spec=None):
    """Actual full exact conditional-GEM from returned, signature-bound warm state."""
    fields = tuple(fields)
    contract.validate(fields)
    fit_spec = fit_spec or OverlapFitSpec(**warm['fit_spec'])
    fit_spec.validate()
    model = warm['model']
    signatures = [training_signature(t) for t in fields]
    if (asdict(contract) != warm['partition'] or signatures != warm['signatures']
            or warm['model_hash'] != _model_hash(model) or model.panel != contract.panel):
        raise ValueError('strict fitting partition/signatures/warm-state identity mismatch')
    initial = float(full_objective(model, fields, fit_spec).detach())
    if not math.isfinite(initial):
        raise FloatingPointError('nonfinite warm objective')
    events = []
    for outer in range(fit_spec.outer_steps):
        for m in range(fit_spec.m_steps):
            q = exact_posteriors(model, fields) if fit_spec.alpha > 0 else None
            events.append(dict(outer=outer, m_step=m, **_step(model, fields, fit_spec, q)))
        for native_step in range(fit_spec.native_steps):
            events.extend(dict(outer=outer, native_step=native_step, **event)
                for event in native_gn_blocks(model, fields, fit_spec))
    final, components = full_objective(model, fields, fit_spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('full GEM fitting inputs mutated')
    ancestry = dict(partition=asdict(contract), fit_spec=asdict(fit_spec), initializer=copy.deepcopy(warm['report']),
                    initial_warm_model_hash=warm['model_hash'], fitting_H=[field_identity(t) for t in fields],
                    implementation='d405_overlap_initialization_v039.py + frozen overlap model/fit',
                    status='UNSELECTED; spectral admission not scientific validity or useful gain')
    return dict(prediction_state=prediction_state(model, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()), components=components,
                            events=events, initialization=copy.deepcopy(warm['report']), signatures=signatures,
                            teaching_control=('WARMSTART_ONLY_TEACHING final alpha0, not overall native-only; initialization consumed auxiliary RNA'
                                              if fit_spec.alpha == 0 else 'spectral/conditional-warm plus full conditional GEM teaching'),
                            extra_flat_parameters=model.extra_flat_parameters(),
                            status='finite GEM budget exhausted; initializer failures preserved; no efficacy claim'))
