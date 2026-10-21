"""B-only finite local-field atlas initialization and training-only teachers.

This stage owns no prediction path. It reuses the ORIGINAL masked rank-D
residual initializer with a rank-only FitConfig COPY, then alternates exact
masked local row ridges and one profiled W/S step. D increases the common gene
dictionary and initial factorization cost; each final teacher still has K axes.
No monotonic descent, optimum, scientific efficacy or equal-capacity claim is
made. All arrays returned here are detached owned copies.
"""
from __future__ import annotations

from dataclasses import replace
import math

import torch

from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, IncompleteFit, Ledger, Limits, check_deadline, checked_ids,
    tensor_record,
)
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.preparation import (
    Preparation, PreparedCase, plain, residual_coordinates,
)
from .atlas import local_frames, project_charts
from .contracts import FieldSpec, FieldTrainingConfig, bounded, cpu64


def _delta(ledger, before):
    result = {}
    for key in set(before) | set(ledger.counts):
        value = ledger.counts.get(key, 0) - before.get(key, 0)
        if value < 0 or not math.isfinite(value):
            raise ValueError('Field initialization ledger must be monotone')
        if value:
            result[key] = value
    return result


def _record(value, ledger):
    ledger.add('field_tensor_digest_calls')
    ledger.add('field_tensor_digest_bytes', value.numel()*value.element_size())
    return tensor_record(value)


def _finite(value, name):
    if not bool(torch.isfinite(value.detach()).all()):
        raise IncompleteFit('NONFINITE_FIELD_'+name.upper())
    return value


def _bound(shape, spec, limits, name, itemsize=8):
    # Both declarations are checked BEFORE allocating/gathering a workspace.
    bounded(shape, spec, name, itemsize=itemsize)
    if math.prod(shape)*itemsize > limits.max_array_bytes:
        raise IncompleteFit('FIELD_ARRAY_LIMIT_'+name)


def _frame_domain(W, S, spec, ledger, deadline):
    check_deadline(deadline)
    cpu64(W, (spec.gene_count, spec.global_dim), 'initial field W')
    cpu64(S, (spec.morphotypes, spec.global_dim-spec.local_dim,
              spec.local_dim), 'initial field S')
    bounded((spec.global_dim, spec.global_dim), spec, 'W domain Gram')
    ledger.add('field_W_domain_checks')
    if not torch.allclose(W.T@W, torch.eye(spec.global_dim, dtype=torch.float64),
                          atol=1e-10, rtol=1e-10):
        raise ValueError('Initial shared gene dictionary must be orthonormal')
    # The original chart admission checks each Frobenius ball and the root.
    for a in range(spec.morphotypes):
        check_deadline(deadline)
        inventory = torch.zeros((1, spec.morphotypes), dtype=torch.float64)
        inventory[0, a] = 1.
        local_frames(inventory, S, spec=spec)
        ledger.add('field_chart_domain_frame_rows')


def _ancestry(session, ids, prepared, bank, baseline, ledger, deadline):
    check_deadline(deadline)
    prep = baseline.prep
    ledger.add('field_preparation_guard_calls'); prep.validate()
    ledger.add('field_baseline_guard_calls'); baseline.validate_frozen()
    source = []; prepared_ids = {}; bank_cases = {}
    for cid in ids:
        check_deadline(deadline)
        pc = prepared[cid]
        ledger.add('field_prepared_guard_calls'); pc.validate()
        case = session.case(cid)
        ledger.add('field_source_identity_guard_cases')
        if (pc.case_id != cid or pc.patient_id != case.patient_id
                or pc.n_supports != case.n_supports
                or pc.hcase.identity != case.identity
                or pc.preparation_identity != prep.identity):
            raise ValueError('Exact complete B prepared/source ancestry required')
        source.append(dict(case_id=cid, patient_id=case.patient_id,
            H_identity=case.identity, assay_identity=session.assays[cid].identity,
            support_count=case.n_supports))
        prepared_ids[cid] = pc.identity
        bank_cases[cid] = bank.case_identity(cid)
        if bank_cases[cid] != case.identity:
            raise ValueError('Original H and image-bank ancestors differ')
    if source != prep.ancestry or bank.image_spec != prep.image_spec:
        raise ValueError('Original B assay/image/preparation ancestry differs')
    bank.validate(); ledger.add('field_ancestry_guard_passes')
    return dict(preparation_identity=prep.identity,
        baseline_identity=baseline.frozen_identity,
        prepared_identities=prepared_ids, source_ancestry=source,
        bank_identity=bank.identity, image_spec=plain(bank.image_spec),
        bank_case_identities=bank_cases)


def _guard(session, ids, prepared, bank, baseline, expected, ledger, deadline):
    check_deadline(deadline)
    if _ancestry(session, ids, prepared, bank, baseline, ledger, deadline) != expected:
        raise ValueError('Frozen field initialization ancestors changed')
    check_deadline(deadline)


def _preflight(session, ids, prepared, bank, baseline, config, spec, fc, limits,
               ledger, deadline):
    check_deadline(deadline)
    if (type(config) is not FitConfig or type(spec) is not FieldSpec
            or type(fc) is not FieldTrainingConfig
            or type(limits) is not Limits or type(ledger) is not Ledger):
        raise TypeError('Owned original config/limits/ledger and field contracts required')
    prep = baseline.prep
    if type(prep) is not Preparation:
        raise TypeError('Original frozen Preparation required')
    if (ids != prep.B_case_ids or set(prepared) != set(ids)
            or any(type(prepared[cid]) is not PreparedCase for cid in ids)
            or config.to_dict() != prep.config.to_dict()
            or baseline.config.to_dict() != config.to_dict()):
        raise ValueError('Complete original K-config B preparation and baseline required')
    if (spec.gene_count != len(prep.gene_ids) or spec.local_dim != config.rank
            or spec.morphotypes != config.morphotypes or spec.channels != config.m
            or spec.max_array_bytes != limits.max_array_bytes
            or spec.gene_count > limits.max_genes
            or not set(ids) <= set(bank.case_ids)):
        raise ValueError('FieldSpec must match original panel/K/C/m/limits and B bank')
    if (session.ledger is not ledger or bank.ledger is not ledger
            or session.limits.to_dict() != limits.to_dict()
            or bank.limits.to_dict() != limits.to_dict()):
        raise ValueError('Shared original source/bank resource contracts required')
    _bound((spec.gene_count, spec.global_dim), spec, limits, 'dictionary')
    _bound((spec.morphotypes, spec.global_dim-spec.local_dim, spec.local_dim),
           spec, limits, 'charts')
    _bound((spec.global_dim, spec.global_dim), spec, limits, 'dictionary_Gram')
    for cid in ids:
        pc = prepared[cid]
        if pc.n_supports > limits.max_supports:
            raise IncompleteFit('FIELD_SUPPORT_LIMIT')
        n = min(pc.n_supports, limits.row_block)
        _bound((pc.n_supports, spec.local_dim), spec, limits, 'teacher_rows')
        _bound((n, spec.local_dim, spec.local_dim), spec, limits, 'teacher_systems')
        _bound((n, min(spec.gene_count, limits.gene_block), spec.local_dim),
               spec, limits, 'local_gene_frame')
        _bound((n, min(spec.gene_count, limits.gene_block)), spec, limits,
               'assay_block', itemsize=9)
    return prep


def _seed_charts(spec, fc, seed, ledger):
    """ONE normalized Gaussian draw per whole chart tensor, never a retry."""
    shape = (spec.morphotypes, spec.global_dim-spec.local_dim, spec.local_dim)
    bounded(shape, spec, 'nonzero seed draw')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    ledger.add('field_chart_seed_draw_attempts')
    draw = torch.randn(shape, dtype=torch.float64, generator=generator)
    _finite(draw, 'seed_draw')
    norm = torch.linalg.vector_norm(draw, dim=(-2, -1), keepdim=True)
    radius = float(spec.beta)*float(fc.chart_seed_scale)
    if (not math.isfinite(radius) or radius <= 0
            or not bool(torch.isfinite(norm).all()) or bool((norm <= 0).any())):
        raise IncompleteFit('INCOMPLETE_FIELD_SEED')
    # Leave a rounding margin even when chart_seed_scale==1. This is a fixed
    # radius recipe, not a retry or a data-dependent seed adjustment.
    S = (draw/norm)*(radius*(1.-16.*torch.finfo(torch.float64).eps))
    _finite(S, 'chart_seed')
    if bool((torch.linalg.vector_norm(S, dim=(-2, -1)) <= 0).any()):
        raise IncompleteFit('INCOMPLETE_FIELD_NONZERO_SEED')
    ledger.add('field_chart_seed_draw_returns')
    ledger.add('field_chart_seed_values', draw.numel())
    return S.detach()


def _observed_residual(session, cid, r0, r1, g0, g1, hidden, baseline,
                       prep, ledger, prefix, deadline):
    check_deadline(deadline)
    y, mask = session.assay_block(cid, r0, r1, prep.gene_ids[g0:g1])
    if (type(y) is not torch.Tensor or type(mask) is not torch.Tensor
            or y.dtype != torch.float64 or y.device.type != 'cpu'
            or mask.dtype != torch.bool or mask.device.type != 'cpu'
            or y.shape != mask.shape or tuple(y.shape) != (r1-r0, g1-g0)
            or y.requires_grad or mask.requires_grad
            or not bool(torch.isfinite(y[mask]).all())
            or bool((y[mask] < 0).any())):
        raise ValueError('Observed native entries must be detached finite nonnegative CPU64')
    with torch.no_grad():
        d0 = baseline.readout(hidden[cid][r0:r1], g0, g1)
    cpu64(d0, y.shape, 'private direct teacher block')
    if d0.requires_grad or d0.grad_fn is not None or bool((d0 < 0).any()):
        raise ValueError('Frozen detached nonnegative private d0 required')
    # Gather/mask BOTH operands BEFORE subtraction: missing payloads may be
    # NaN/Inf/arbitrary, and missing entries never enter any arithmetic.
    E = (torch.where(mask, y, torch.zeros_like(y))
         - torch.where(mask, d0, torch.zeros_like(d0)))/prep.c_B
    _finite(E, 'observed_residual')
    ledger.add(prefix+'_assay_entries', y.numel())
    ledger.add(prefix+'_observed_entries', int(mask.sum()))
    ledger.add(prefix+'_baseline_output_entries', d0.numel())
    return E, mask


def _teacher_rows(session, ids, prepared, hidden, baseline, W, S, *, spec,
                  fc, limits, ledger, deadline, prefix='field_teacher'):
    prep = baseline.prep; G = spec.gene_count; K = spec.local_dim
    result = {}; ledger.add(prefix+'_refresh_entries')
    with torch.no_grad():
        for cid in ids:
            pc = prepared[cid]; p = pc.patient_id; n = pc.n_supports
            _bound((n, K), spec, limits, 'teacher_rows')
            teachers = torch.empty((n, K), dtype=torch.float64)
            ridge = float(fc.axis_ridge)*(prep.patient_D[p]/prep.patient_N[p])
            if not math.isfinite(ridge) or ridge <= 0:
                raise IncompleteFit('INCOMPLETE_FIELD_AXIS_RIDGE')
            for r0 in range(0, n, limits.row_block):
                check_deadline(deadline); r1 = min(n, r0+limits.row_block); b = r1-r0
                ledger.add(prefix+'_frame_row_attempts', b)
                F = local_frames(pc.inventory[r0:r1], S, spec=spec)
                ledger.add(prefix+'_frame_rows', b)
                A = torch.eye(K, dtype=torch.float64).expand(b, K, K).clone()*ridge
                rhs = torch.zeros((b, K), dtype=torch.float64)
                for g0 in range(0, G, limits.gene_block):
                    g1 = min(G, g0+limits.gene_block)
                    E, mask = _observed_residual(session, cid, r0, r1, g0, g1,
                        hidden, baseline, prep, ledger, prefix, deadline)
                    _bound((b, g1-g0, K), spec, limits, 'local_gene_frame')
                    V = torch.einsum('gd,bdk->bgk', W[g0:g1], F)
                    A += torch.einsum('bg,bgk,bgl->bkl', mask.to(torch.float64), V, V)
                    rhs += torch.einsum('bg,bgk->bk', E, V)
                    ledger.add(prefix+'_local_gene_frame_entries', V.numel())
                _finite(A, 'ridge_system'); _finite(rhs, 'ridge_rhs')
                ledger.add(prefix+'_row_solve_attempts', b)
                teachers[r0:r1] = torch.linalg.solve(A, rhs.unsqueeze(2)).squeeze(2)
                _finite(teachers[r0:r1], 'teacher')
                check_deadline(deadline); ledger.add(prefix+'_row_solve_returns', b)
            result[cid] = teachers.detach()
    ledger.add(prefix+'_complete_refreshes')
    return result


def _atlas_pass(session, ids, prepared, hidden, baseline, W, S, teachers, *,
                spec, fc, limits, ledger, deadline, gradients):
    """Full patient objective; profile gradient holds optimal rows fixed.

    Native gene blocks contribute analytic W and frame adjoints. One first-
    order principal-polar VJP per row block supplies S, including all genes.
    No residual/teacher mean is removed. The chart penalty enters BOTH value
    and derivative. Axis ridge is constant in this profiled W/S derivative.
    """
    prep = baseline.prep; P = len(prep.B_patient_ids); G = spec.gene_count
    prefix = 'field_atlas_gradient' if gradients else 'field_atlas_verification'
    ledger.add(prefix+'_pass_entries')
    grad_W = torch.zeros_like(W) if gradients else None
    grad_S = torch.zeros_like(S) if gradients else None
    chart_leaf = S.detach().clone().requires_grad_(gradients)
    data = 0.; axis = 0.; observed = 0
    for cid in ids:
        pc = prepared[cid]; p = pc.patient_id; Dp = prep.patient_D[p]; Np = prep.patient_N[p]
        T = teachers[cid]
        cpu64(T, (pc.n_supports, spec.local_dim), 'raw local teachers')
        if T.requires_grad or T.grad_fn is not None:
            raise ValueError('Profiled row teachers must be detached')
        axis += float(fc.axis_ridge)*float((T/math.sqrt(P)/math.sqrt(Np)).square().sum())
        for r0 in range(0, pc.n_supports, limits.row_block):
            check_deadline(deadline); r1 = min(pc.n_supports, r0+limits.row_block); b = r1-r0
            ledger.add(prefix+'_frame_row_attempts', b)
            with torch.enable_grad() if gradients else torch.no_grad():
                F = local_frames(pc.inventory[r0:r1], chart_leaf, spec=spec)
            ledger.add(prefix+'_frame_rows', b)
            U = torch.einsum('bdk,bk->bd', F.detach(), T[r0:r1])
            H_F = torch.zeros_like(F) if gradients else None
            for g0 in range(0, G, limits.gene_block):
                g1 = min(G, g0+limits.gene_block)
                E, mask = _observed_residual(session, cid, r0, r1, g0, g1,
                    hidden, baseline, prep, ledger, prefix, deadline)
                prediction = U@W[g0:g1].T
                error = torch.where(mask, prediction, torch.zeros_like(prediction))-E
                _finite(error, 'atlas_error')
                data += float((error/math.sqrt(P)/math.sqrt(Dp)).square().sum())
                observed += int(mask.sum())
                if gradients:
                    ell = (2./P/Dp)*error
                    grad_W[g0:g1] += ell.T@U
                    H_F += torch.einsum('bd,bk->bdk', ell@W[g0:g1], T[r0:r1])
                    ledger.add(prefix+'_W_block_adjoint_entries', (g1-g0)*spec.global_dim)
                ledger.add(prefix+'_prediction_entries', prediction.numel())
            if gradients:
                ledger.add(prefix+'_chart_vjp_row_attempts', b)
                with torch.enable_grad():
                    grad_S += torch.autograd.grad(F, chart_leaf, grad_outputs=H_F)[0].detach()
                ledger.add(prefix+'_chart_vjp_rows', b)
    chart = float(fc.chart_ridge)*float((S/math.sqrt(spec.morphotypes)).square().sum())
    if gradients:
        grad_S += (2.*float(fc.chart_ridge)/spec.morphotypes)*S
        _finite(grad_W, 'atlas_W_gradient'); _finite(grad_S, 'atlas_S_gradient')
    value = data+axis+chart
    if not all(math.isfinite(x) and x >= 0 for x in (data, axis, chart, value)):
        raise IncompleteFit('NONFINITE_FIELD_ATLAS_OBJECTIVE')
    if observed != sum(prep.patient_D.values()):
        raise ValueError('Complete atlas observed-entry denominator changed')
    check_deadline(deadline); ledger.add(prefix+'_complete_passes')
    return value, grad_W, grad_S, dict(data_objective=data,
        axis_objective=axis, chart_penalty=chart, observed_entries=observed)


def initialize_field(session, B_case_ids, prepared, bank, baseline, *, config,
                     field_spec, field_config, limits, ledger, deadline):
    """Return ``(W,S,normalized_teachers,s_Z,receipt)`` after finite B-only fit.

    A completion receipt is formed only AFTER final all-row refresh, full atlas
    verification, immutable ancestor verification, a complete bank checkpoint
    and successful source/assay/bank lease exit. Failures return no fitted state.
    This function never mutates preparation, baseline, caller config or inputs.
    """
    ids = tuple(sorted(checked_ids(B_case_ids, 'field B case')))
    if type(ledger) is not Ledger:
        raise TypeError('Original Ledger required')
    total_start = dict(ledger.counts); costs = {}; ledger.add('field_initialization_entries')
    prep = _preflight(session, ids, prepared, bank, baseline, config, field_spec,
                      field_config, limits, ledger, deadline)
    spec = field_spec; fc = field_config
    config_record = config.to_dict(); prep_config_record = prep.config.to_dict()
    rank_D_config = replace(config, rank=spec.global_dim)
    objectives = []; components = []; committed = 0
    with bank.lease(ids), session.lease(ids, include_assays=True):
        ancestry = _ancestry(session, ids, prepared, bank, baseline, ledger, deadline)
        start = dict(ledger.counts); ledger.add('field_initial_rank_D_entries')
        W, discarded_D_teachers, discarded_D_scale, initial = residual_coordinates(
            session, ids, prepared, bank, baseline, config=rank_D_config,
            limits=limits, ledger=ledger, deadline=deadline)
        ledger.add('field_initial_rank_D_function_returns')
        # Retain the ORIGINAL finite-stage receipt and costs, never substitute
        # its D-row teachers/scale for this field's final K-row teacher stage.
        initial = plain(initial)
        if (initial.get('schema') != 'virtualst.optimized.residual_coordinates.v001'
                or initial.get('complete') is not True or initial.get('B_case_ids') != list(ids)
                or initial.get('preparation_identity') != ancestry['preparation_identity']
                or initial.get('baseline_identity') != ancestry['baseline_identity']
                or len(initial.get('axis_objectives', [])) != config.axis_steps
                or len(initial.get('axis_step_sizes', [])) != config.axis_steps
                or initial.get('teacher_refreshed_after_final_frame') is not True
                or initial.get('frame') != _record(W, ledger)):
            raise ValueError('Complete original rank-D initialization receipt required')
        del discarded_D_teachers, discarded_D_scale
        ledger.add('field_initial_rank_D_random_values', spec.gene_count*spec.global_dim)
        ledger.add('field_initial_rank_D_QR_returns', config.axis_steps+1)
        initial_teacher_entries = sum(prepared[cid].n_supports*spec.global_dim for cid in ids)
        ledger.add('field_initial_rank_D_scale_raw_and_normalized_entries', 2*initial_teacher_entries)
        ledger.add('field_initial_rank_D_receipt_tensor_digest_calls', len(ids)+1)
        ledger.add('field_initial_rank_D_receipt_tensor_digest_bytes',
                   8*(spec.gene_count*spec.global_dim+initial_teacher_entries))
        W = W.detach().clone(); ledger.add('field_initial_rank_D_returns')
        costs['initial_rank_D'] = _delta(ledger, start)
        start = dict(ledger.counts)
        S = _seed_charts(spec, fc, config.seed, ledger)
        seed_spec = _record(S, ledger); _frame_domain(W, S, spec, ledger, deadline)
        costs['seed_and_domain'] = _delta(ledger, start)
        start = dict(ledger.counts)
        hidden = {}
        for cid in ids:
            check_deadline(deadline); ledger.add('field_baseline_hidden_case_attempts')
            hidden[cid] = baseline.baseline_hidden(prepared[cid], bank, limits, deadline)
            ledger.add('field_baseline_hidden_cases')
        ledger.add('field_baseline_hidden_retained_bytes', sum(x.numel()*x.element_size() for x in hidden.values()))
        costs['baseline_hidden'] = _delta(ledger, start)
        costs['atlas'] = []
        for step in range(fc.atlas_steps):
            step_cost = {}; start = dict(ledger.counts)
            _guard(session, ids, prepared, bank, baseline, ancestry, ledger, deadline)
            T = _teacher_rows(session, ids, prepared, hidden, baseline, W, S,
                spec=spec, fc=fc, limits=limits, ledger=ledger, deadline=deadline)
            step_cost['teacher_refresh'] = _delta(ledger, start); start = dict(ledger.counts)
            value, gW, gS, detail = _atlas_pass(session, ids, prepared, hidden,
                baseline, W, S, T, spec=spec, fc=fc, limits=limits, ledger=ledger,
                deadline=deadline, gradients=True)
            step_cost['profiled_gradient'] = _delta(ledger, start); start = dict(ledger.counts)
            # Both proposals use the SAME old W/S and complete old-state gradient.
            ledger.add('field_atlas_W_tangent_QR_proposal_attempts')
            next_W = project_frame(W, gW, fc.atlas_frame_learning_rate).detach()
            ledger.add('field_atlas_W_tangent_QR_proposals')
            ledger.add('field_atlas_S_ball_proposal_attempts')
            next_S = project_charts(S, gS, fc.atlas_chart_learning_rate, spec=spec)
            ledger.add('field_atlas_S_ball_proposals')
            _frame_domain(next_W, next_S, spec, ledger, deadline)
            _guard(session, ids, prepared, bank, baseline, ancestry, ledger, deadline)
            W, S = next_W, next_S; committed += 1
            ledger.add('field_atlas_steps_committed')
            objectives.append(value); components.append(detail)
            step_cost['simultaneous_projection_and_guard'] = _delta(ledger, start)
            costs['atlas'].append(step_cost)
        start = dict(ledger.counts)
        T = _teacher_rows(session, ids, prepared, hidden, baseline, W, S,
            spec=spec, fc=fc, limits=limits, ledger=ledger, deadline=deadline,
            prefix='field_final_teacher')
        costs['final_teacher_refresh'] = _delta(ledger, start); start = dict(ledger.counts)
        final_objective, _, _, final_components = _atlas_pass(session, ids,
            prepared, hidden, baseline, W, S, T, spec=spec, fc=fc, limits=limits,
            ledger=ledger, deadline=deadline, gradients=False)
        P = len(prep.B_patient_ids); K = spec.local_dim
        s2 = sum(float((T[cid]/math.sqrt(P)/math.sqrt(prep.patient_N[prepared[cid].patient_id])
                        /math.sqrt(K)).square().sum()) for cid in ids)
        s_Z = math.sqrt(s2); c_R = float(prep.c_B)*s_Z
        if not math.isfinite(s_Z) or s_Z < 1e-8 or not math.isfinite(c_R) or c_R <= 0:
            raise IncompleteFit('INCOMPLETE_FIELD_RESIDUAL_SCALE', dict(s_Z=s_Z))
        teachers = {cid: _finite((T[cid]/s_Z).detach().clone(), 'normalized_teacher') for cid in ids}
        normalized_second = sum(float((teachers[cid]/math.sqrt(P)
            /math.sqrt(prep.patient_N[prepared[cid].patient_id])/math.sqrt(K)).square().sum()) for cid in ids)
        if not math.isclose(normalized_second, 1., rel_tol=1e-10, abs_tol=1e-10):
            raise IncompleteFit('INCOMPLETE_FIELD_NORMALIZED_TEACHER_SCALE')
        ledger.add('field_scale_raw_and_normalized_entries', 2*sum(x.numel() for x in teachers.values()))
        _frame_domain(W, S, spec, ledger, deadline)
        _guard(session, ids, prepared, bank, baseline, ancestry, ledger, deadline)
        if config.to_dict() != config_record or prep.config.to_dict() != prep_config_record:
            raise ValueError('Original K FitConfig mutated during field initialization')
        bank.verify_checkpoint(); check_deadline(deadline)
        _guard(session, ids, prepared, bank, baseline, ancestry, ledger, deadline)
        ledger.add('field_final_verification_returns')
        specs = dict(W=_record(W, ledger), S=_record(S, ledger),
                     teacher_specs={cid: _record(t, ledger) for cid, t in teachers.items()})
        costs['final_verification'] = _delta(ledger, start)
    # Successful exit authenticates original H, original assays and the bank.
    check_deadline(deadline)
    returned_W = W.detach().clone(); returned_S = S.detach().clone()
    ledger.add('field_return_owned_copy_bytes', returned_W.numel()*returned_W.element_size()
               + returned_S.numel()*returned_S.element_size())
    ledger.add('field_initialization_returns')
    costs['total'] = _delta(ledger, total_start)
    receipt = dict(schema='virtualst.native_response_field.initialization.v001',
        complete=True, B_case_ids=list(ids), preparation_identity=ancestry['preparation_identity'],
        baseline_identity=ancestry['baseline_identity'], ancestry=ancestry,
        original_config=config_record, field_spec=spec.to_dict(), field_config=fc.to_dict(),
        initial_rank_D_config=rank_D_config.to_dict(), initial_rank_D=initial,
        initial_rank_D_teachers_and_scale_discarded=True,
        chart_seed=dict(seed=config.seed, draws=1, recipe='normalized_Gaussian_per_chart_fixed_radius_rounding_margin_no_retry',
                        chart_seed_scale=fc.chart_seed_scale, tensor=seed_spec),
        centering='NONE', atlas_steps_planned=fc.atlas_steps,
        atlas_steps_committed=committed, atlas_objectives=objectives,
        atlas_components=components, final_atlas_objective=final_objective,
        final_atlas_components=final_components,
        teacher_refreshed_after_final_frame=True, final_teacher_refresh_complete=True,
        final_verification_complete=True, s_Z=s_Z, c_R=c_R,
        normalized_teacher_second_moment=normalized_second,
        teacher_scale_recipe='sum_p,sum_i ||t_i||^2/(P*N_p*K)',
        fixed_scales=True, W=specs['W'], S=specs['S'], teacher_specs=specs['teacher_specs'],
        capacity=dict(local_inverse_dim=spec.local_dim, global_dictionary_dim=spec.global_dim,
            dictionary_parameters=spec.gene_count*spec.global_dim,
            common_K_dictionary_parameters=spec.gene_count*spec.local_dim,
            chart_parameters=spec.morphotypes*(spec.global_dim-spec.local_dim)*spec.local_dim,
            response_width_multiplier=spec.global_dim/spec.local_dim),
        stage_costs=costs, stage_cost_semantics='Ledger deltas; total includes admission/end leases and all named phases; named phases are subsets, not additive to total',
        scientific_efficacy='UNMEASURED', final_mainline_selected=False)
    return returned_W, returned_S, teachers, s_Z, receipt
