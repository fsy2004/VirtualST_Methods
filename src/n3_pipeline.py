"""Four-way patient isolation for the bounded N3 semantic-report prototype.

Mean prediction is supplied with a frozen artifact hash; this module does not
fit it. Geometry patients, calibration patients and evaluation patients must be
disjoint from its declared fitting patients. Declarations/hashes detect common
mix-ups and mutation, not undisclosed provenance or maliciously relabeled data.
All four score families share one fitted geometry and one fixed episode rule.
No target RNA is an inference argument. CPU tested; CUDA requires separate audit.
"""
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
import time

import torch

if __package__:
    from . import n3_semantic_budget as core
else:
    import n3_semantic_budget as core

FAMILIES = ('shared_reference', 'marginal_max', 'marginal_sum', 'residual_shared_reference')
SCHEMA = 'n3_four_way_patient_pipeline_v1'
# Computational support caps, fixed before any label access. Reject, never truncate.
MAX_CANDIDATES = 256
MAX_REFERENCE_ATOMS = 4096
IMPLEMENTATION_HASHES = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for name, path in (('pipeline', __file__), ('score_and_oracle', core.__file__))}


def _serial(value):
    if isinstance(value, Fraction): return {'fraction': [value.numerator, value.denominator]}
    if isinstance(value, float) and value == math.inf: return {'positive_infinity': True}
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    if is_dataclass(value): return {f.name: _serial(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict): return {k: _serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_serial(v) for v in value]
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_serial(value), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError(f'{label} must be a lowercase SHA256')


def _ids(value, label, nonempty=True):
    result = core._ids(value, label)
    if nonempty and not result: raise ValueError(f'{label} must be nonempty')
    return result


def _positive(value, label, integer=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} must be finite and positive')
    if integer and not isinstance(value, int): raise ValueError(f'{label} must be an integer')


@dataclass(frozen=True)
class N3Plan:
    mean_fit_patients: tuple
    geometry_fit_patients: tuple
    calibration_patients: tuple
    evaluation_patients: tuple
    mean_model_sha256: str
    program_sha256: str
    episode_rule_sha256: str
    tau: float
    alpha: float
    eta: float
    feature_dim: int


def audit_plan(plan):
    if not isinstance(plan, N3Plan): raise ValueError('N3Plan required')
    groups = [set(_ids(getattr(plan, name), name)) for name in (
        'mean_fit_patients', 'geometry_fit_patients', 'calibration_patients', 'evaluation_patients')]
    if any(groups[i] & groups[j] for i in range(4) for j in range(i)):
        raise ValueError('Mean, geometry, calibration and evaluation patients must be four-way disjoint')
    for name in ('mean_model_sha256', 'program_sha256', 'episode_rule_sha256'):
        _hash(getattr(plan, name), name)
    if core._fraction(plan.tau, 'tau') < 0: raise ValueError('tau must be nonnegative')
    if not 0 < core._fraction(plan.alpha, 'alpha') < 1: raise ValueError('alpha must be in (0,1)')
    if not 0 <= core._fraction(plan.eta, 'eta') < 1: raise ValueError('eta must be in [0,1)')
    _positive(plan.feature_dim, 'feature_dim', True)
    return _digest({'schema': SCHEMA, 'implementation': IMPLEMENTATION_HASHES,
        'plan': plan, 'score_families': FAMILIES,
        'max_atoms': core.MAX_ATOMS, 'max_candidates': MAX_CANDIDATES,
        'max_reference_atoms': MAX_REFERENCE_ATOMS, 'area_rule': 'exact_uniform',
        'selection_rule': 'fixed_order_disjoint_atomic_semantics'})


@dataclass(frozen=True)
class N3Episode:
    patient_id: str
    episode_id: str
    atom_ids: tuple
    reference_atom_ids: tuple
    atom_features: torch.Tensor
    reference_features: torch.Tensor
    predicted_contrasts: tuple
    atom_areas: tuple
    candidates: tuple
    candidate_order: tuple
    mean_model_sha256: str
    program_sha256: str
    episode_rule_sha256: str
    reference_weights: tuple | None = None


@dataclass(frozen=True)
class N3Labels:
    patient_id: str
    episode_id: str
    atom_ids: tuple
    observed_contrasts: tuple


def _episode(episode, plan, role):
    if not isinstance(episode, N3Episode): raise ValueError('N3Episode required; labels are separate')
    _ids([episode.patient_id], 'patient_id'); _ids([episode.episode_id], 'episode_id')
    if episode.patient_id not in getattr(plan, role + '_patients'):
        raise ValueError('Patient is not in the required frozen role')
    atoms = _ids(episode.atom_ids, 'atom_ids', nonempty=False)
    reference = _ids(episode.reference_atom_ids, 'reference_atom_ids')
    if len(reference) > MAX_REFERENCE_ATOMS:
        raise ValueError('Reference support exceeds the fixed computational atom budget; do not truncate')
    if len(atoms) > core.MAX_ATOMS or set(atoms) & set(reference):
        raise ValueError('At most 24 target atoms and disjoint reference support required')
    for name in ('mean_model_sha256', 'program_sha256', 'episode_rule_sha256'):
        if getattr(episode, name) != getattr(plan, name): raise ValueError('Episode frozen scope differs: '+name)
    for x, size in ((episode.atom_features, len(atoms)), (episode.reference_features, len(reference))):
        if not isinstance(x, torch.Tensor) or not torch.is_floating_point(x) or x.ndim != 2:
            raise ValueError('Floating H&E feature matrices required')
        if x.shape != (size, plan.feature_dim) or not torch.isfinite(x).all():
            raise ValueError('Feature dimensions/atomic support differ or contain nonfinite values')
    pred = tuple(core._fraction(v, 'predicted contrast') for v in episode.predicted_contrasts)
    if len(pred) != len(atoms): raise ValueError('One ordered prediction per atomic support required')
    tau = core._fraction(plan.tau, 'tau')
    margins = tuple(abs(v) - tau for v in pred)
    directions = tuple(1 if v > 0 else -1 for v in pred)
    if any(v <= 0 for v in margins):
        raise ValueError('Episode must contain predeclared image-selected claims with strict positive margins')
    areas = core._uniform_areas(episode.atom_areas, len(atoms))
    if not isinstance(episode.candidates, (list, tuple)) or not all(isinstance(c, core.SemanticCandidate) for c in episode.candidates):
        raise ValueError('Explicit fixed SemanticCandidate sequence required')
    if len(episode.candidates) > MAX_CANDIDATES:
        raise ValueError('Candidate family exceeds the fixed computational budget; do not truncate')
    if episode.reference_weights is not None:
        weights = tuple(core._fraction(v, 'reference weight') for v in episode.reference_weights)
        if len(weights) != len(reference) or any(v < 0 for v in weights) or sum(weights) <= 0:
            raise ValueError('Fixed nonnegative reference weights with positive total required')
    # Infinite budget checks the entire candidate family without certifying any claim.
    geometry = core.SemanticGeometry(atoms, margins, directions, (1.,)*len(atoms), 1., areas)
    core.select_semantic_reports(geometry, episode.candidates, episode.candidate_order,
        core.SemanticBudget(math.inf, 1, Fraction(1, 2), ('validation_only',)), plan.eta)
    return pred, margins, directions, _digest(episode)


def _labels(labels, episode):
    if not isinstance(labels, N3Labels): raise ValueError('Separate N3Labels required')
    if (labels.patient_id, labels.episode_id) != (episode.patient_id, episode.episode_id):
        raise ValueError('Labels do not belong to the same patient episode')
    if _ids(labels.atom_ids, 'label atom_ids', nonempty=False) != tuple(episode.atom_ids):
        raise ValueError('Label atomic support/order differs from image episode')
    values = tuple(core._fraction(v, 'observed contrast') for v in labels.observed_contrasts)
    if len(values) != len(episode.atom_ids): raise ValueError('Incomplete observed contrasts')
    return values


def _batch(episodes, labels, plan, role):
    if not isinstance(episodes, (list, tuple)) or not isinstance(labels, (list, tuple)):
        raise ValueError('Explicit ordered episode and label collections required')
    if len(episodes) != len(labels): raise ValueError('Episode/label counts differ')
    patients = _ids([e.patient_id for e in episodes], 'episode patient IDs')
    if set(patients) != set(getattr(plan, role + '_patients')):
        raise ValueError('Exactly one episode per declared role patient required')
    _ids([e.episode_id for e in episodes], 'episode IDs')
    return [(_episode(e, plan, role), _labels(y, e)) for e, y in zip(episodes, labels)]


def _model_digest(model):
    return _digest({'class': type(model).__name__, 'in_features': model.in_features,
        'scale_floor': model.scale_floor, 'state': model.state_dict()})


@dataclass
class GeometryFit:
    model: core.SharedReferenceGeometryHead
    plan_signature: str
    model_signature: str
    status: str
    steps_completed: int
    trace: tuple
    config: dict
    training_inputs: tuple
    signature: str = ''
    calibration_signature: str | None = None
    prediction_inputs: dict = field(default_factory=dict)


def _fit_digest(fit):
    return _digest({name: getattr(fit, name) for name in ('plan_signature', 'model_signature',
        'status', 'steps_completed', 'trace', 'config', 'training_inputs')})


def _check_fit(fit, plan):
    if not isinstance(fit, GeometryFit) or fit.status != 'completed':
        raise ValueError('Only completed geometry fits can enter calibration/inference')
    if fit.plan_signature != audit_plan(plan) or fit.signature != _fit_digest(fit):
        raise ValueError('Frozen geometry fitting plan/metadata has changed')
    if fit.model.training or any(p.requires_grad for p in fit.model.parameters()):
        raise ValueError('Geometry model must remain frozen in evaluation mode')
    if fit.model_signature != _model_digest(fit.model): raise ValueError('Frozen geometry weights changed')


def _features(episode, model):
    p = next(model.parameters())
    x = episode.atom_features.detach().to(device=p.device, dtype=torch.float64)
    r = episode.reference_features.detach().to(device=p.device, dtype=torch.float64)
    w = None if episode.reference_weights is None else torch.tensor(
        [float(v) for v in episode.reference_weights], device=p.device, dtype=torch.float64)
    return x, r, w


def fit_geometry(episodes, labels, plan, *, max_steps, max_wall_seconds, seed,
                 hidden_dim=32, learning_rate=.001, quadrature_points=20, device='cpu'):
    """One patient-equal joint mask loss per independent geometry episode.

    The supplied mean artifact and all input features stay frozen. Training uses
    only geometry-role labels. Time is cooperative; active tensor operations and
    initialization may exceed it. Partial fits cannot enter this calibration API.
    """
    start = time.monotonic(); plan_sig = audit_plan(plan)
    for value, name, integer in ((max_steps, 'max_steps', True),
        (max_wall_seconds, 'max_wall_seconds', False), (hidden_dim, 'hidden_dim', True),
        (learning_rate, 'learning_rate', False), (quadrature_points, 'quadrature_points', True)):
        _positive(value, name, integer)
    if quadrature_points < 3 or not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError('At least 3 quadrature points and a valid integer seed required')
    checked = _batch(episodes, labels, plan, 'geometry_fit')
    target = torch.device(device)
    if target.type not in {'cpu', 'cuda'} or (target.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested CPU/CUDA unavailable; no silent fallback')
    devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == 'cuda' else []
    trace = []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        model = core.SharedReferenceGeometryHead(plan.feature_dim, hidden_dim).double().to(target)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        for step in range(max_steps):
            if time.monotonic() - start >= max_wall_seconds: break
            optimizer.zero_grad(set_to_none=True); losses = []; exhausted = False
            for episode, ((pred, margins, directions, ep_sig), truth) in zip(episodes, checked):
                if time.monotonic() - start >= max_wall_seconds: exhausted = True; break
                if not margins:
                    # Empty image-selected reports remain a zero-loss patient,
                    # not an omitted patient. The connected zero keeps backward valid.
                    losses.append(sum((p.sum()*0 for p in model.parameters())))
                    continue
                output = model(*_features(episode, model))
                m = torch.tensor([float(v) for v in margins], dtype=torch.float64, device=target)
                d = torch.tensor(directions, dtype=torch.float64, device=target)
                error = torch.tensor([di*y <= core._fraction(plan.tau, 'tau') for di, y in zip(directions, truth)], dtype=torch.bool, device=target)
                losses.append(core.shared_reference_probit_nll(m, d, output['atom_scales'],
                    output['reference_scale'], error, quadrature_points=quadrature_points))
            if exhausted: break
            loss = torch.stack(losses).mean(); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite geometry gradient; update refused')
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if time.monotonic() - start >= max_wall_seconds: break
            optimizer.step()
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Nonfinite geometry parameter after update; invalid model not returned')
            trace.append({'step': step+1, 'patient_mean_joint_mask_nll': float(loss.detach().cpu()),
                'n_patients': len(episodes), 'elapsed_seconds': time.monotonic()-start})
    model.zero_grad(set_to_none=True); model.eval(); model.requires_grad_(False)
    config = {'max_steps': max_steps, 'max_wall_seconds': max_wall_seconds, 'seed': seed,
        'hidden_dim': hidden_dim, 'learning_rate': learning_rate, 'quadrature_points': quadrature_points,
        'device': str(target), 'objective': 'shared_reference_joint_probit_mask_nll_patient_equal',
        'elapsed_seconds': time.monotonic()-start, 'time_scope': 'cooperative_total_call'}
    fit = GeometryFit(model, plan_sig, _model_digest(model),
        'completed' if len(trace) == max_steps else 'budget_exhausted', len(trace), tuple(trace),
        config, tuple((e.patient_id, item[0][3], _digest(y)) for e, y, item in zip(episodes, labels, checked)))
    fit.signature = _fit_digest(fit)
    return fit


def _geometry(fit, episode, checked):
    _, margins, directions, _ = checked
    if not margins:
        # No claim and no score depends on a learned scale in an empty episode.
        return core.SemanticGeometry((), (), (), (), 1., ())
    with torch.no_grad(): output = fit.model(*_features(episode, fit.model))
    return core.SemanticGeometry(tuple(episode.atom_ids), margins, directions,
        tuple(output['atom_scales'].cpu().tolist()), float(output['reference_scale'].cpu()),
        tuple(episode.atom_areas))


@dataclass(frozen=True)
class FrozenCalibration:
    plan_signature: str
    fit_signature: str
    geometry_signature: str
    calibration_inputs: tuple
    scores: tuple
    budgets: tuple
    signature: str = ''


def _sealed_digest(value):
    return _digest({f.name: getattr(value, f.name) for f in fields(value) if f.name != 'signature'})


def calibrate_pipeline(fit, episodes, labels, plan, *, patients_exchangeable):
    """Calibrate every fixed score using the SAME geometry and patient episodes.

    One calibration call per completed fit. No score-family/model selection from
    the resulting budgets is authorized. Each family's guarantee is marginal;
    choosing a winner afterwards is not simultaneous four-family coverage.
    """
    _check_fit(fit, plan)
    if fit.calibration_signature is not None: raise ValueError('This fit has already consumed its calibration data')
    if patients_exchangeable is not True: raise ValueError('Exchangeable calibration/new patients must be declared')
    checked = _batch(episodes, labels, plan, 'calibration')
    scores = {name: [] for name in FAMILIES}; inputs = []
    for episode, label, (item, truth) in zip(episodes, labels, checked):
        geometry = _geometry(fit, episode, item)
        args = (geometry.margins, geometry.directions, geometry.atom_scales, geometry.reference_scale)
        error = tuple(d*y <= core._fraction(plan.tau, 'tau') for d, y in zip(geometry.directions, truth))
        scores['shared_reference'].append(core.semantic_error_score(*args, error))
        scores['marginal_max'].append(core.semantic_marginal_score(*args, error, mode='max'))
        scores['marginal_sum'].append(core.semantic_marginal_score(*args, error, mode='sum'))
        residual = tuple(y-p for y, p in zip(truth, item[0]))
        scores['residual_shared_reference'].append(core.full_residual_score(residual,
            geometry.atom_scales, geometry.reference_scale))
        inputs.append((episode.patient_id, item[3], _digest(label), _digest(geometry)))
    ids = [e.patient_id for e in episodes]
    budgets = tuple((family, core.calibrate_semantic_budget(scores[family], ids, plan.alpha,
        fixed_before_calibration=True, patients_exchangeable=True, calibration_disjoint=True,
        score_family=family)) for family in FAMILIES)
    result = FrozenCalibration(audit_plan(plan), fit.signature, fit.model_signature, tuple(inputs),
        tuple((f, tuple(scores[f])) for f in FAMILIES), budgets)
    object.__setattr__(result, 'signature', _sealed_digest(result))
    fit.calibration_signature = result.signature
    return result


@dataclass(frozen=True)
class N3Prediction:
    patient_id: str
    episode_id: str
    atom_ids: tuple
    predicted_contrasts: tuple
    atom_areas: tuple
    directions: tuple
    geometry: core.SemanticGeometry
    reports: tuple
    plan_signature: str
    calibration_signature: str
    geometry_signature: str
    episode_signature: str
    signature: str = ''


def _check_calibration(fit, calibration, plan):
    _check_fit(fit, plan)
    if not isinstance(calibration, FrozenCalibration) or calibration.signature != _sealed_digest(calibration):
        raise ValueError('Calibration score/budget/scope signature changed')
    if (calibration.plan_signature, calibration.fit_signature, calibration.geometry_signature,
        calibration.signature) != (audit_plan(plan), fit.signature, fit.model_signature, fit.calibration_signature):
        raise ValueError('Calibration is not bound to this frozen plan and exact fitted geometry')
    if tuple(f for f, _ in calibration.budgets) != FAMILIES or any(f != b.score_family for f, b in calibration.budgets):
        raise ValueError('Each budget must be bound to its own fixed score family')


def predict_episode(fit, calibration, episode, plan):
    """H&E features plus frozen image prediction only; target labels are absent."""
    _check_calibration(fit, calibration, plan)
    checked = _episode(episode, plan, 'evaluation')
    previous = fit.prediction_inputs.get(episode.patient_id)
    if previous is not None and previous != checked[3]:
        raise ValueError('A patient already received a prediction for a different image episode')
    geometry = _geometry(fit, episode, checked)
    reports = tuple((family, core.select_semantic_reports(geometry, episode.candidates,
        episode.candidate_order, budget, plan.eta)) for family, budget in calibration.budgets)
    result = N3Prediction(episode.patient_id, episode.episode_id, tuple(episode.atom_ids),
        checked[0], tuple(episode.atom_areas), geometry.directions, geometry, reports,
        audit_plan(plan), calibration.signature, fit.model_signature, checked[3])
    object.__setattr__(result, 'signature', _sealed_digest(result))
    fit.prediction_inputs[episode.patient_id] = checked[3]
    return result


def evaluate_prediction(prediction, labels, plan):
    """Separate measured-contrast evaluation. Empty reports have FDP/utility zero.

    Returns patient-level results, not significance or proof of calibration. The
    measured contrast is the audited comparison scale, not noise-free biology.
    """
    if not isinstance(prediction, N3Prediction) or prediction.signature != _sealed_digest(prediction):
        raise ValueError('Prediction signature changed')
    if prediction.plan_signature != audit_plan(plan) or prediction.patient_id not in plan.evaluation_patients:
        raise ValueError('Evaluation plan or patient role differs')
    truth = _labels(labels, prediction)
    index = {a: i for i, a in enumerate(prediction.atom_ids)}
    error = tuple(d*y <= core._fraction(plan.tau, 'tau') for d, y in zip(prediction.directions, truth))
    output = {}
    for family, report in prediction.reports:
        idx = [index[a] for a in report.atom_ids]
        wrong = sum(error[i] for i in idx); n = len(idx)
        fdp = Fraction(wrong, n) if n else Fraction(0)
        area = sum((core._fraction(prediction.atom_areas[i], 'area') for i in idx), Fraction(0))
        output[family] = {'fdp': float(fdp), 'fdp_exact': str(fdp), 'n_reported_atoms': n,
            'n_wrong_atoms': wrong, 'reported_area': float(area),
            'correct_reported_area': float(sum((core._fraction(prediction.atom_areas[i], 'area') for i in idx if not error[i]), Fraction(0))),
            'tail_exceeded': fdp > core._fraction(plan.eta, 'eta')}
    return {'patient_id': prediction.patient_id, 'episode_id': prediction.episode_id,
        'prediction_signature': prediction.signature, 'plan_signature': prediction.plan_signature,
        'families': output, 'scope': 'one measured patient episode; per-family marginal guarantees require assumptions; no family selection guarantee',
        'scientific_validity_established': False}


def export_pipeline(fit, calibration, plan):
    """JSON metadata only; persist model.state_dict() separately with safe loading.

    Export AFTER inference to preserve its per-patient input locks. A previous
    snapshot cannot remember later calls. Disk file hashes and lineage remain
    the runner's responsibility. No Python module/pickle is embedded here.
    """
    _check_calibration(fit, calibration, plan)
    for patient, signature in fit.prediction_inputs.items():
        if patient not in plan.evaluation_patients: raise ValueError('Unknown predicted patient in lock ledger')
        _hash(signature, 'predicted episode signature')
    metadata = {'schema': SCHEMA, 'plan_signature': audit_plan(plan),
        'implementation_hashes': dict(IMPLEMENTATION_HASHES),
        'fit': {name: getattr(fit, name) for name in ('plan_signature', 'model_signature', 'status',
            'steps_completed', 'trace', 'config', 'training_inputs', 'signature')},
        'calibration': calibration, 'prediction_inputs': dict(fit.prediction_inputs)}
    metadata = _serial(metadata)
    metadata['snapshot_signature'] = _digest(metadata)
    return metadata


def _decode(value):
    if isinstance(value, dict):
        if set(value) == {'fraction'}:
            pair = value['fraction']
            if not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair) or pair[1] <= 0:
                raise ValueError('Malformed exact rational in checkpoint')
            return Fraction(*pair)
        if set(value) == {'positive_infinity'}:
            if value['positive_infinity'] is not True: raise ValueError('Malformed infinite budget')
            return math.inf
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list): return [_decode(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)): return value
    if isinstance(value, float) and math.isfinite(value): return value
    raise ValueError('Checkpoint metadata must be plain JSON with explicit rational/infinity tags')


def restore_pipeline(metadata, state_dict, plan):
    """Restore frozen CPU geometry and calibration; no fitting or label access.

    The runner must load tensors with torch.load(..., weights_only=True,
    map_location='cpu') and verify the file hash before calling. Hash checks are
    corruption/mix-up guards, not cryptographic authentication of authorship.
    """
    expected = {'schema', 'plan_signature', 'implementation_hashes', 'fit',
        'calibration', 'prediction_inputs', 'snapshot_signature'}
    if not isinstance(metadata, dict) or set(metadata) != expected:
        raise ValueError('Unexpected checkpoint metadata fields')
    unsigned = {k: v for k, v in metadata.items() if k != 'snapshot_signature'}
    if metadata['snapshot_signature'] != _digest(unsigned): raise ValueError('Checkpoint snapshot signature changed')
    if metadata['schema'] != SCHEMA or metadata['implementation_hashes'] != IMPLEMENTATION_HASHES:
        raise ValueError('Checkpoint source implementation differs; explicit migration is required')
    if metadata['plan_signature'] != audit_plan(plan): raise ValueError('Checkpoint plan differs')
    decoded = _decode(metadata); fm = decoded['fit']; cm = decoded['calibration']
    if not isinstance(fm, dict) or set(fm) != {'plan_signature', 'model_signature', 'status',
        'steps_completed', 'trace', 'config', 'training_inputs', 'signature'}:
        raise ValueError('Malformed fitted geometry metadata')
    if not isinstance(cm, dict) or set(cm) != {f.name for f in fields(FrozenCalibration)}:
        raise ValueError('Malformed calibration metadata')
    if not isinstance(state_dict, dict) or not state_dict or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) and torch.is_floating_point(v)
        and bool(torch.isfinite(v).all()) for k, v in state_dict.items()):
        raise ValueError('Finite tensor-only state_dict required')
    try:
        _positive(fm['config']['hidden_dim'], 'hidden_dim', True)
        # Preserve caller CPU random state; the random initial values are replaced.
        with torch.random.fork_rng(devices=[]):
            model = core.SharedReferenceGeometryHead(plan.feature_dim, fm['config']['hidden_dim']).double()
        model.load_state_dict(state_dict, strict=True)
        model.eval(); model.requires_grad_(False)
        fit = GeometryFit(model, fm['plan_signature'], fm['model_signature'], fm['status'],
            fm['steps_completed'], tuple(fm['trace']), fm['config'],
            tuple(tuple(row) for row in fm['training_inputs']), fm['signature'], cm['signature'],
            dict(decoded['prediction_inputs']))
        budget_fields = {f.name for f in fields(core.SemanticBudget)}
        budgets = []
        for family, item in cm['budgets']:
            if not isinstance(item, dict) or set(item) != budget_fields:
                raise ValueError('Malformed calibrated score budget')
            item['assumptions'] = tuple(item['assumptions'])
            budgets.append((family, core.SemanticBudget(**item)))
        calibration = FrozenCalibration(cm['plan_signature'], cm['fit_signature'],
            cm['geometry_signature'], tuple(tuple(row) for row in cm['calibration_inputs']),
            tuple((family, tuple(values)) for family, values in cm['scores']),
            tuple(budgets), cm['signature'])
    except (KeyError, TypeError, RuntimeError, IndexError) as exc:
        raise ValueError('Checkpoint model or metadata cannot be reconstructed') from exc
    _check_calibration(fit, calibration, plan)
    # Independently verify that saved budgets still equal their patient score quantiles.
    patients = [row[0] for row in calibration.calibration_inputs]
    if set(_ids(patients, 'saved calibration patients')) != set(plan.calibration_patients):
        raise ValueError('Saved calibration patient role differs')
    if tuple(f for f, _ in calibration.scores) != FAMILIES:
        raise ValueError('Saved score families differ')
    for (family, scores), (budget_family, budget) in zip(calibration.scores, calibration.budgets):
        expected_budget = core.calibrate_semantic_budget(scores, patients, plan.alpha,
            fixed_before_calibration=True, patients_exchangeable=True, calibration_disjoint=True,
            score_family=family)
        if family != budget_family or budget != expected_budget:
            raise ValueError('Saved budget does not match the saved complete patient scores')
    for patient, signature in fit.prediction_inputs.items():
        if patient not in plan.evaluation_patients: raise ValueError('Saved prediction lock has unknown patient')
        _hash(signature, 'saved episode signature')
    return fit, calibration
