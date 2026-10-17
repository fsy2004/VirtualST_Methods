"""Single finite constructed packet; no biological data or real-data release."""
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from .fixtures import make_records


def json_value(value):
    if is_dataclass(value):
        return json_value({field.name: getattr(value, field.name) for field in fields(value)})
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    return value


def save_json(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(json_value(value), stream, indent=2, sort_keys=True, allow_nan=False)


def _gradient_B(record, V, B, kappa=2., beta=.001):
    S = record.image.operator.forward(V)
    mu = S @ B
    Y = np.where(record.observed, record.targets, 0.)
    n = Y.sum(axis=1)
    t = (record.observed * mu).sum(axis=1)
    gradient = S.T @ (record.weights[:, None] * (
        ((kappa + n) / (kappa + t))[:, None] * record.observed - Y / mu)) - beta / B
    residual = gradient - gradient.mean(axis=1, keepdims=True)
    return gradient, float(np.max(np.abs(residual)))


def run_allocation_discriminator(record, arrays, output):
    """Dense independent small-table check and one free-logV block, no NN fit."""
    from .allocation import stream_allocations, neural_exposures
    from .profiles import solve_profiles
    from .score import masked_score
    started = perf_counter()
    V, B, A = arrays['c1_V'], arrays['c1_B'], arrays['c1_A']
    stats = stream_allocations(record, V, B, kappa=2., gene_chunk=2)
    Y = np.where(record.observed, record.targets, 0.)
    mu, S = A @ V @ B, A @ V
    dense = np.zeros((3, 4, 2, 3))
    for i in range(3):
        for j in range(4):
            for k in range(2):
                for g in range(3):
                    dense[i, j, k, g] = Y[i, g] * A[i, j] * V[j, k] * B[k, g] / mu[i, g]
    weighted = record.weights[:, None, None, None] * dense
    C = weighted.sum(axis=(0, 1))
    T = weighted.sum(axis=(0, 3))
    ehat = (2. + Y.sum(1)) / (2. + (record.observed * mu).sum(1))
    D = np.zeros_like(B)
    for k in range(2):
        for g in range(3):
            D[k, g] = sum(record.weights[i] * ehat[i] * S[i, k] * record.observed[i, g]
                          for i in range(3))
    residuals = {name: float(np.max(np.abs(actual - expected)))
        for name, actual, expected in (('C', stats.C, C), ('T', stats.T, T), ('D', stats.D, D),
                                       ('ehat', stats.ehat, ehat), ('mu', stats.mu, mu))}
    if max(residuals.values()) > 1e-11:
        raise ValueError('Dense enumeration and streamed allocations disagree')
    vt = torch.tensor(V, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    loss = masked_score(record.image.operator.forward(vt) @ bt, record, kappa=2., beta=.001, B=bt)
    gV, gB = torch.autograd.grad(loss, (vt, bt))
    Eold = neural_exposures(record, B, stats.ehat)
    qV = (torch.tensor(T) * vt.log() - torch.tensor(Eold) * vt).sum()
    qB = ((torch.tensor(C) + .001) * bt.log() - torch.tensor(D) * bt).sum()
    gradQv = torch.autograd.grad(qV, vt)[0]
    gradQb = torch.autograd.grad(qB, bt)[0]
    gradient_error = {'V': float(torch.max(torch.abs(gV + gradQv))),
                      'B': float(torch.max(torch.abs(gB + gradQb)))}
    if max(gradient_error.values()) > 1e-10:
        raise ValueError('First observed/Q gradient identity failed')
    profile = solve_profiles(C, D, beta=.001, max_iterations=128, tolerance=1e-10)
    Bnew = np.array(profile.B)
    if profile.status != 'CONVERGED' or not np.isfinite(Bnew).all() or profile.kkt_residual > 1e-8:
        raise ValueError('Constructed masked profile Q root unresolved')
    Enew = np.asarray(neural_exposures(record, Bnew, stats.ehat))
    lv = torch.tensor(np.log(V), dtype=torch.float64, requires_grad=True)
    reference = lv.detach().clone()
    def q(logV):
        return (torch.tensor(T) * logV - torch.tensor(Enew) * logV.exp()).sum() - .0001 * (logV - reference).square().sum()
    q0 = q(lv)
    gradient = torch.autograd.grad(q0, lv)[0]
    direction = gradient / ((.1 * gradient.square()).sqrt() + 1e-8)
    slope = float((gradient * direction).sum())
    trials, accepted = [], False
    candidate = reference
    for trial in range(8):
        step = .1 * .5 ** trial
        proposal = reference + step * direction
        value = float(q(proposal))
        success = bool(value >= float(q0) + 1e-4 * step * slope)
        trials.append({'trial': trial + 1, 'step': step, 'Q': value, 'accepted': success})
        if success:
            candidate, accepted = proposal.detach(), True
            break
    before = float(masked_score(mu, record, kappa=2., beta=.001, B=B))
    Vnew = candidate.exp().numpy()
    penalty = .0001 * float((candidate - reference).square().sum())
    after = float(masked_score(A @ Vnew @ Bnew, record, kappa=2., beta=.001, B=Bnew, neural_penalty=penalty))
    if after > before + 1e-9 * (1 + abs(before)):
        raise ValueError('Full constructed profile/logV block increased observed penalized score')
    report = {'schema': 'he_st_allocation_discriminator.v1', 'status': 'CHECKED' if accepted else 'Q_STALLED',
        'evidence_kind': record.evidence_kind, 'dense_residuals': residuals,
        'first_gradient_residuals': gradient_error, 'profile': {
            'B': Bnew, 'status': profile.status, 'kkt_residual': profile.kkt_residual,
            'simplex_residual': profile.simplex_residual, 'iterations': profile.iterations, 'cost': profile.cost},
        'old_Q_profile': float(((C + .001) * np.log(B) - D * B).sum()),
        'new_Q_profile': float(((C + .001) * np.log(Bnew) - D * Bnew).sum()),
        'inactive_profiles': profile.inactive_profiles, 'profile_row_status': profile.row_status,
        'neural_Q_fixed_old_T_ehat': True, 'free_logV_step_accepted': accepted,
        'Q_before': float(q0), 'Q_after': float(q(candidate)), 'trials': trials,
        'observed_penalized_before': before, 'observed_penalized_after': after,
        'cost': {'neural_fits': 0, 'algorithmic_profile_blocks': 1,
            'algorithmic_free_logV_gradient_steps': 1, 'accepted_logV_updates': int(accepted),
            'gradient_evaluations': 4, 'line_search_trials': len(trials),
            'dense_reference_entries': 72, 'dense_NJKG_used_only_in_this_tiny_checker': True,
            'streamed_engine': stats.cost, 'seconds': perf_counter() - started},
        'limits': 'One allocation/Q-block algorithm check; not an image-network fit or global optimum.'}
    save_json(output / 'report.json', report)
    return report


def run_oracle_profile_discriminator(record, arrays, output):
    from .allocation import stream_allocations
    from .profiles import solve_profiles, independent_convex_profile_reference
    from .score import masked_score
    from .initialization import initialize_profiles_from_training
    started = perf_counter()
    V = arrays['c2_V']
    B, init = initialize_profiles_from_training(record, 2,
        allowed_fit_sources=(record.image.source_group,), held_sources=(), beta=.001)
    B = np.array(B)
    Binit = B.copy()
    S = record.image.operator.forward(V)
    def objective(value):
        return float(masked_score(S @ value, record, kappa=2., beta=.001, B=value))
    previous = objective(B)
    history, root_calls, root_iterations = [], 0, 0
    status = 'MAX_STEPS'
    for iteration in range(128):
        stats = stream_allocations(record, V, B, kappa=2., gene_chunk=2)
        profile = solve_profiles(stats.C, stats.D, beta=.001, max_iterations=128, tolerance=1e-10)
        root_calls += 1
        root_iterations += int(profile.iterations)
        proposed = np.asarray(profile.B)
        if profile.status != 'CONVERGED' or profile.kkt_residual > 1e-8 or not np.isfinite(proposed).all():
            status = 'PROFILE_ROOT_UNRESOLVED'; break
        current = objective(proposed)
        if current > previous + 1e-9 * (1 + abs(previous)):
            status = 'OBSERVED_SCORE_ASCENT_UNRESOLVED'; break
        B = proposed.copy()
        _, stationarity = _gradient_B(record, V, B)
        history.append({'iteration': iteration + 1, 'objective': current,
            'observed_profile_stationarity': stationarity, 'Q_kkt_residual': profile.kkt_residual,
            'inactive_profiles': profile.inactive_profiles, 'profile_row_status': profile.row_status})
        previous = current
        if stationarity <= 1e-9:
            status = 'STATIONARY'; break
    reference = independent_convex_profile_reference(record, V, B_init=Binit,
        kappa=2., beta=.001, max_iterations=128)
    observed_ref = objective(reference.B)
    _, learner_stationarity = _gradient_B(record, V, B)
    report = {'schema': 'he_st_fixed_oracle_profile_discriminator.v1',
        'status': status if reference.status == 'CONVERGED' else 'REFERENCE_UNRESOLVED',
        'learner_status': status,
        'evidence_kind': record.evidence_kind, 'fixed_oracle_V': V,
        'initialization': init, 'learner_B': B, 'learner_objective': objective(B),
        'learner_stationarity': learner_stationarity, 'history': history,
        'reference': {'B': reference.B, 'status': reference.status, 'objective': reference.objective,
            'recomputed_same_objective': observed_ref, 'stationarity': reference.stationarity,
            'iterations': reference.iterations, 'cost': reference.cost,
            'lower_bound': reference.lower_bound, 'certified_interior': reference.certified_interior},
        'learner_minus_reference_objective': objective(B) - observed_ref,
        'learner_native_mean_MSE': float(np.mean((S @ B - record.targets) ** 2)),
        'reference_native_mean_MSE': float(np.mean((S @ reference.B - record.targets) ** 2)),
        'cost': {'profile_learner_invocations': 1, 'learner_profile_blocks': root_calls,
            'learner_root_iterations': root_iterations, 'reference_solver_invocations': 1,
            'profile_initializer_calls': 1, 'neural_fits': 0,
            'seconds': perf_counter() - started},
        'limits': 'Independent convex reference concerns fixed V and full common panel only. No certificate for joint neural or masked observed optimization.'}
    save_json(output / 'report.json', report)
    return report


def _pixel_gradient_check(model, record):
    from .score import masked_score
    pixels = torch.tensor(np.array(record.image.pixels), dtype=torch.float64, requires_grad=True)
    comp = model.components(pixels)
    mu = record.image.operator.forward(comp['V']) @ comp['B']
    loss = masked_score(mu, record, kappa=2., beta=.001, B=comp['B'])
    parameter = next(iter(model.neural_parameters()))
    gp, gw = torch.autograd.grad(loss, (pixels, parameter))
    result = {'pixel_gradient_l1': float(gp.abs().sum()),
        'first_neural_parameter_gradient_l1': float(gw.abs().sum()),
        'finite': bool(torch.isfinite(gp).all() and torch.isfinite(gw).all()),
        'backward_calls': 1, 'optimizer_updates': 0}
    if not result['finite'] or result['pixel_gradient_l1'] == 0 or result['first_neural_parameter_gradient_l1'] == 0:
        raise ValueError('No finite nonzero raw-pixel/encoder gradient at the actual common initialization')
    return result


def _h_only_fit_metadata(fit, record, options, initialization):
    receipt = initialization.to_dict() if hasattr(initialization, 'to_dict') else json_value(initialization)
    return {'options': asdict(options), 'cost': json_value(fit.cost), 'status': fit.status,
        'evidence_kind': record.evidence_kind, 'histories': json_value(fit.history),
        'source_boundary': {'allowed_fit_sources': [record.image.source_group], 'held_sources': [],
                            'training_record_identity': record.identity},
        'input_ancestry': [
            {'input_id': record.image.input_id, 'source_group': record.image.source_group,
             'role': 'fitting', 'modality': 'synthetic_pixels'},
            {'input_id': record.truth_input_id, 'source_group': record.image.source_group,
             'role': 'fitting', 'modality': 'constructed_truth'}],
        'initialization': {k: v for k, v in receipt.items()
            if isinstance(v, (str, int, float, bool)) or v is None}}


def run_pixel_discriminator(record, arrays, metadata, output):
    from .model import MeasureModel
    from .learning import FitOptions, fit_gem, fit_bp
    from .initialization import initialize_from_training
    from .persistence import NativeMeanModel
    started = perf_counter()
    architecture = dict(n_genes=3, n_profiles=2, hidden=8, channels=3,
                        height=2, width_pixels=2, seed=20261017)
    options = FitOptions()
    common = MeasureModel(**architecture, pooling='unpooled')
    initializer = initialize_from_training(record, common,
        allowed_fit_sources=(record.image.source_group,), held_sources=(), beta=.001)
    common_state = {k: v.detach().clone() for k, v in common.state_dict().items()}
    state_hash = sha256(b''.join(value.numpy().tobytes() for _, value in sorted(common_state.items()))).hexdigest()
    pixel_gradient = _pixel_gradient_check(common, record)
    save_json(output / 'initialization.json', {'receipt': initializer, 'common_state_sha256': state_hash,
        'model_parameter_count': sum(p.numel() for p in common.parameters()), 'pixel_gradient': pixel_gradient})
    receipts, sealed, models = [], {}, {}
    for kind, pooling in (('gem', 'unpooled'), ('bp', 'unpooled'), ('pooled', 'destructive_spatial_mean')):
        arm = output / kind
        arm.mkdir()
        model = MeasureModel(**architecture, pooling=pooling)
        model.load_state_dict(common_state, strict=True)
        receipt = {'kind': kind, 'pooling': pooling, 'common_initial_state_sha256': state_hash,
                   'status': 'NOT_STARTED', 'deployment': 'NOT_STARTED'}
        receipts.append(receipt)
        try:
            fit = (fit_gem if kind == 'gem' else fit_bp)(record, model, options=options,
                allowed_fit_sources=(record.image.source_group,), held_sources=())
            receipt.update(status=fit.status, cost=json_value(fit.cost),
                           deployable=bool(fit.deployable))
            save_json(arm / 'fit_receipt.json', {'status': fit.status,
                'cost': fit.cost, 'history': fit.history, 'fit_info': fit.fit_info})
            if not fit.deployable:
                receipt['deployment'] = 'UNRESOLVED_FIT_NO_DEPLOYMENT'
                sealed[kind] = None
                save_json(arm / 'deployment_receipt.json', receipt)
                continue
            deployment = NativeMeanModel.from_model(fit.model, record.image,
                _h_only_fit_metadata(fit, record, options, initializer))
            prediction = deployment.predict(record.image)
            deployment.save(arm / 'H_only_model')
            save_json(arm / 'sealed_prediction.json', {'native_mu': prediction,
                'prediction_inputs': 'synthetic H-only pixels and fixed sparse geometry; no target counts/depth/E-step',
                'before_final_comparative_metrics': True})
            loaded = NativeMeanModel.load(arm / 'H_only_model')
            again = loaded.predict(record.image)
            if not np.array_equal(prediction, again):
                raise ValueError('No-pickle H-only save/reload changed exact native means')
            # A foreign source/section H-only query is permitted by the fixed
            # image/panel/operator convention; it carries no TrainingRecord.
            from .contract import ImageInputs
            query = ImageInputs(pixels=record.image.pixels, operator=record.image.operator,
                gene_ids=record.image.gene_ids, source_group='synthetic_query_only',
                section_id='synthetic_query_section', input_id='synthetic_query_H_no_RNA')
            if not np.array_equal(loaded.predict(query), prediction):
                raise ValueError('Count-free new-source H-only query changed an identical image/geometry')
            sealed[kind] = prediction
            models[kind] = loaded
            receipt['deployment'] = 'EXACT_RELOAD_AND_NEW_H_ONLY_QUERY_VERIFIED'
            save_json(arm / 'deployment_receipt.json', receipt)
        except Exception as exc:
            receipt.update(deployment='UNRESOLVED', failure={'type': type(exc).__name__, 'message': str(exc)})
            sealed[kind] = None
            save_json(arm / 'arm_failure.json', receipt)
    # Every fitted arm and prediction has been sealed before the common metrics.
    comparisons = []
    for kind in ('gem', 'bp', 'pooled'):
        prediction = sealed.get(kind)
        comparisons.append({'kind': kind, 'native_mean_MSE': None if prediction is None else
            float(np.mean((prediction - record.targets) ** 2)),
            'total_count_MSE': None if prediction is None else
            float(np.mean((prediction.sum(axis=1) - record.targets.sum(axis=1)) ** 2)),
            'within_section_difference_MSE': None if prediction is None else
            float(np.mean(((prediction[1:] - prediction[:-1]) - (record.targets[1:] - record.targets[:-1])) ** 2))})
    result = {'schema': 'he_st_pixel_teacher_discriminator.v1',
        'status': 'COMPLETE' if all(sealed.get(k) is not None for k in ('gem', 'bp', 'pooled'))
                  and not any(r['status'] == 'TIME_LIMIT' for r in receipts) else 'COMPLETE_WITH_UNRESOLVED_ARMS',
        'evidence_kind': record.evidence_kind, 'expected_targets_not_integer_draws': True,
        'options': options, 'model_architecture': architecture, 'common_initialization': initializer,
        'pixel_gradient': pixel_gradient, 'teacher': metadata['pixel_teacher'],
        'matched_initial_state_sha256': state_hash, 'arm_receipts': receipts, 'comparisons': comparisons,
        'rank_exceeding_losing_regime': metadata['rank_exceeding'],
        'cost': {'learning_entry_calls': 3, 'common_initializer_calls': 1,
            'model_constructions': 4, 'diagnostic_backward_calls': 1,
            'H_only_roundtrips': len(models), 'seconds': perf_counter() - started},
        'limits': 'One finite expected-pixel-teacher computation. Unequal optimization costs are explicit; no GEM superiority, real H&E efficacy, factor or fine-scale identification follows.'}
    save_json(output / 'report.json', result)
    return result


def _verify_card(card_path):
    card_path = Path(card_path).resolve()
    card = json.loads(card_path.read_text(encoding='utf-8'))
    root = card_path.parents[3]
    if card['schema'] != 'he_st_measure_constructed_card.v001' or card['status'] != 'FROZEN_BEFORE_LEARNING':
        raise ValueError('Frozen constructed card required before any learning')
    manifest_path = root / card['source_manifest']['path']
    if sha256(manifest_path.read_bytes()).hexdigest() != card['source_manifest']['sha256']:
        raise ValueError('Source manifest differs from frozen constructed card')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for pin in manifest['pins'] + card['input_pins']:
        path = root / pin['path']
        if path.stat().st_size != pin['bytes'] or sha256(path.read_bytes()).hexdigest() != pin['sha256']:
            raise ValueError('Frozen execution/input pin changed: ' + pin['path'])
    return card, root


def run_packet(card_path, output_dir):
    started = perf_counter()
    card, root = _verify_card(card_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    records, arrays, metadata = make_records(root / card['input_directory'])
    stages = []
    for key, function in (('allocation', lambda target: run_allocation_discriminator(records['c1'], arrays, target)),
                          ('oracle_profile', lambda target: run_oracle_profile_discriminator(records['c2'], arrays, target)),
                          ('pixel_teacher', lambda target: run_pixel_discriminator(records['c3'], arrays, metadata, target))):
        directory = output / key
        directory.mkdir()
        begin = perf_counter()
        try:
            report = function(directory)
            stage = {'stage': key, 'status': report['status'], 'seconds': perf_counter() - begin,
                     'report': str((directory / 'report.json').relative_to(root))}
        except Exception as exc:
            stage = {'stage': key, 'status': 'FAILED_UNRESOLVED_NO_RETRY',
                'error': {'type': type(exc).__name__, 'message': str(exc)}, 'seconds': perf_counter() - begin}
            save_json(directory / 'failure.json', stage)
        stages.append(stage)
        save_json(output / (key + '_stage_receipt.json'), stage)
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > 256 * 1024 ** 2:
            raise ValueError('Persisted-output ceiling reached; no extension')
        if perf_counter() - started > 600:
            raise TimeoutError('Constructed packet ceiling reached; no extension')
    result = {'schema': 'he_st_measure_constructed_packet.v001',
        'status': 'COMPLETE' if all(s['status'] in ('CHECKED', 'STATIONARY', 'MAX_STEPS', 'COMPLETE') for s in stages)
                  else 'COMPLETE_WITH_UNRESOLVED',
        'scientific_fit': False, 'actual_biological_payload': False,
        'card_sha256': sha256(Path(card_path).read_bytes()).hexdigest(), 'stages': stages,
        'seconds': perf_counter() - started, 'no_tuning_or_retry': True}
    save_json(output / 'result.json', result)
    return result
