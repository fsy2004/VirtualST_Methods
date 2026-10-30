"""Source-private covariance-weighted affine-PGF reference; UNSELECTED.

Original fixed bounded PGF targets, full H/f/A, shared RNA warm initializer,
native source-entry risk and bounded native NNLS are reused unchanged.
Omega is an unconditional FITTING-TARGET covariance precision, not an efficient
conditional residual-GMM weight or a covariance estimator across patients.
No IO, data discovery, real fit, selection or scientific claim occurs on import.
"""
from dataclasses import asdict, dataclass
import copy
import math

import torch

from work.research_hub_20261016.d405_joint_teacher_fit import (
    FitSpec, PrivatePGFTeacher, _finish, _restore_warm, denominators,
    finite_gradient_step, fixed_probe_bank, predictor_penalty,
    probe_targets, update_A_nnls,
)


@dataclass(frozen=True)
class WeightingSpec:
    mode: str = 'full'
    shrinkage: float = .25
    jitter: float = .001
    minimum_common_rows: int = 3
    minimum_probe_rows: int = 2
    insufficient: str = 'diagonal'

    def validate(self):
        if self.mode not in ('full', 'diagonal', 'identity') or self.insufficient not in ('diagonal', 'identity'):
            raise ValueError('declared full/diagonal/identity mode and insufficient-row fallback')
        if not math.isfinite(self.shrinkage) or not 0 <= self.shrinkage <= 1:
            raise ValueError('shrinkage in [0,1]')
        if not math.isfinite(self.jitter) or self.jitter <= 0:
            raise ValueError('positive finite covariance jitter')
        if any(type(x) is not int or x < 2 for x in (self.minimum_common_rows, self.minimum_probe_rows)):
            raise ValueError('at least two observations for covariance/variance')


@torch.no_grad()
def precision_from_targets(values, observed, spec=WeightingSpec()):
    """One source/degree block: common-row PSD sample covariance, fixed weight.

    Full and diagonal modes use the SAME complete common rows when adequate.
    If common rows are insufficient, use declared identity or per-probe sample
    variances from available rows. A probe with too few values uses variance1.
    No pairwise-deletion covariance is formed. Identity always has Omega=I.
    Inverse shrinkage covariance is trace-normalized to block dimension.
    """
    spec.validate()
    if (not isinstance(values, torch.Tensor) or values.dtype != torch.float64 or values.device.type != 'cpu'
            or values.ndim != 2 or values.shape[1] < 1 or not isinstance(observed, torch.Tensor)
            or observed.dtype != torch.bool or observed.device.type != 'cpu' or observed.shape != values.shape):
        raise ValueError('CPU float64 target matrix and matching bool mask')
    data = values[observed]
    if not bool(torch.isfinite(data).all()) or not bool(((data >= 0) & (data <= 1)).all()):
        raise ValueError('observed PGF targets finite in [0,1]')
    common = observed.all(1)
    dimension = values.shape[1]
    identity = torch.eye(dimension, dtype=torch.float64)
    counts = observed.sum(0).tolist()
    report = dict(mode=spec.mode, common_rows=int(common.sum()), available_by_probe=counts,
                  sample_covariance_denominator='n-1', fallback=None,
                  estimand='unconditional fitting probe target covariance, not conditional residual covariance')
    if spec.mode == 'identity':
        return identity, dict(report, covariance_origin='identity_control', precision_trace=float(dimension))
    if int(common.sum()) >= spec.minimum_common_rows:
        x = values[common]
        centered = x-x.mean(0)
        covariance = centered.T@centered/(len(x)-1)
        covariance = (covariance+covariance.T)/2
        report['covariance_origin'] = 'same_complete_common_rows'
    elif spec.insufficient == 'identity':
        return identity, dict(report, covariance_origin='identity_fallback', fallback='insufficient_common_rows', precision_trace=float(dimension))
    else:
        variances = []
        defaulted = []
        for j in range(dimension):
            x = values[:, j][observed[:, j]]
            if len(x) >= spec.minimum_probe_rows:
                variances.append(((x-x.mean())**2).sum()/(len(x)-1))
            else:
                variances.append(values.new_tensor(1.))
                defaulted.append(j)
        covariance = torch.diag(torch.stack(variances))
        report.update(covariance_origin='available_per_probe_diagonal', fallback='insufficient_common_rows',
                      identity_variance_probe_indices=defaulted)
    diagonal = torch.diag(torch.diag(covariance))
    # The mode=full, shrinkage=1 branch is bitwise identical to diagonal mode.
    shrunk = (diagonal if spec.mode == 'diagonal' or spec.shrinkage == 1
              else (1-spec.shrinkage)*covariance+spec.shrinkage*diagonal)
    sigma = shrunk+spec.jitter*identity
    report['raw_covariance'] = covariance.clone()
    report['regularized_covariance'] = sigma.clone()
    try:
        factor = torch.linalg.cholesky(sigma)
        inverse = torch.cholesky_inverse(factor)
        omega = (inverse+inverse.T)/2
        omega = omega*(dimension/torch.trace(omega))
        if not bool(torch.isfinite(omega).all()) or not bool(torch.linalg.eigvalsh(omega).min() > 0):
            raise FloatingPointError('nonfinite/nonpositive derived precision')
    except (RuntimeError, FloatingPointError) as exc:
        report.update(fallback='numerical_covariance_failure_identity', numerical_failure=str(exc), precision_trace=float(dimension))
        return identity, report
    report['precision_trace'] = float(torch.trace(omega))
    return omega.detach(), report


def make_weighting(fields, contract, bank, spec=WeightingSpec()):
    """Training-source-only targets and source/degree block Omega; never held H."""
    fields = tuple(fields)
    contract.validate(fields)
    spec.validate()
    if bank['panel'] != list(contract.panel) or not bank['probes']:
        raise ValueError('frozen bank panel mismatch')
    targets = {t.h.field_id: probe_targets(t, bank) for t in fields}
    families = sorted({p['degree'] for p in bank['probes']})
    blocks = {}
    for source in sorted(contract.fitting_sources):
        blocks[source] = []
        for degree in families:
            indices = [j for j,p in enumerate(bank['probes']) if p['degree'] == degree]
            values = torch.cat([targets[t.h.field_id][0][:, indices] for t in fields if t.source_id == source])
            mask = torch.cat([targets[t.h.field_id][1][:, indices] for t in fields if t.source_id == source])
            omega, report = precision_from_targets(values, mask, spec)
            blocks[source].append(dict(degree=degree, indices=indices, omega=omega, report=report))
    return dict(schema='d405.pgf_target_precision.v039', source_blocks=blocks,
                families=families, bank=copy.deepcopy(bank), spec=asdict(spec)), targets


def weighted_composite(predictor, teacher, fields, targets, weighting, fit_spec, components=False):
    """R_native + weight/(S*families) sum_s,b,i r_i' Omega_sb r_i/(N_s*d_b).

    Residual coordinate is present only when its probe genes are observed.
    Unobserved residuals are algebraic zero, never invented zero counts/targets.
    Cross terms therefore require both coordinates observed on that H row.
    N_s counts ALL H supports; d_b is frozen family size. This differs from the
    older identity-PGF per-probe-available-row normalization under missingness.
    """
    sources, vectors, entries = denominators(fields)
    if tuple(sources) != tuple(teacher.sources) or set(weighting['source_blocks']) != set(sources):
        raise ValueError('fitting source maps disagree')
    native = predictor.A.new_zeros(())
    moment = native.clone()
    for t in fields:
        f = predictor.gate_logprob(t.h).exp()
        mean = f@predictor.A.T
        native = native+((mean[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*entries[t.source_id])
        prediction = teacher(f, t.source_id)
        y, mask = targets[t.h.field_id]
        for block in weighting['source_blocks'][t.source_id]:
            indices, omega = block['indices'], block['omega']
            pred, target, observed = prediction[:, indices], y[:, indices], mask[:, indices]
            residual = torch.zeros_like(pred)
            residual[observed] = pred[observed]-target[observed]
            moment = moment+((residual@omega)*residual).sum()/(len(sources)*len(weighting['families'])*vectors[t.source_id]*len(indices))
    penalty = predictor_penalty(predictor, fit_spec)+fit_spec.private_penalty*(teacher.C**2).mean()
    total = native+fit_spec.pgf_weight*moment+penalty
    if components:
        return total, dict(native_risk=float(native.detach()), weighted_moment_loss=float(moment.detach()), penalty=float(penalty.detach()))
    return total


def restore_shared(fields, contract, warm, fit_spec):
    """The exact original PGF warm f/A/scaler/C, shared by all weighting modes."""
    fields = tuple(fields)
    fit_spec.validate()
    predictor = _restore_warm(warm, fields, contract)
    bank = copy.deepcopy(warm['bank'])
    original_spec = FitSpec(**warm['initializer_spec'])
    if bank != fixed_probe_bank(contract.panel, original_spec):
        raise ValueError('original RNA-independent fixed bank changed')
    sources = tuple(sorted(contract.fitting_sources))
    if tuple(warm['source_map_training_only']) != sources:
        raise ValueError('warm source map differs from fitting patients')
    teacher = PrivatePGFTeacher(sources, len(bank['probes']), predictor.config.K, fit_spec.seed+1)
    teacher.load_state_dict(copy.deepcopy(warm['private_PGF_tensors_training_only']), strict=True)
    return predictor, teacher, bank


def fit_pgf_gmm(fields, contract, warm, fit_spec=FitSpec(), weighting_spec=WeightingSpec()):
    """Complete finite projected weighted-moment fit plus native-head solver.

    No efficiency theorem, actual GMM instrument proof, real run, or native-only
    removal claim. Full/diagonal/identity differ only in fixed Omega; ALL reuse
    the same original warm bundle, native functional, penalties and work knobs.
    """
    fields = tuple(fields)
    weighting_spec.validate()
    predictor, teacher, bank = restore_shared(fields, contract, warm, fit_spec)
    weighting, targets = make_weighting(fields, contract, bank, weighting_spec)
    objective = lambda: weighted_composite(predictor, teacher, fields, targets, weighting, fit_spec)
    initial = float(objective().detach())
    if not math.isfinite(initial):
        raise FloatingPointError('nonfinite initialized full weighted composite')
    trace = []
    def project():
        predictor.project_(); teacher.project_()
    for outer in range(fit_spec.outer_steps):
        old_predictor = {k:v.detach().clone() for k,v in predictor.state_dict().items()}
        old_teacher = {k:v.detach().clone() for k,v in teacher.state_dict().items()}
        before = float(objective().detach())
        steps = [finite_gradient_step(list(predictor.parameters())+list(teacher.parameters()), objective, project, fit_spec)
                 for _ in range(fit_spec.inner_steps)]
        head = update_A_nnls(predictor, fields, fit_spec, objective)
        proposed = float(objective().detach())
        accepted = math.isfinite(proposed) and proposed <= before
        if not accepted:
            predictor.load_state_dict(old_predictor, strict=True)
            teacher.load_state_dict(old_teacher, strict=True)
        trace.append(dict(outer=outer,before=before,proposed=proposed if math.isfinite(proposed) else None,
                          after=proposed if accepted else before,accepted=accepted,steps=steps,native_head=head))
    final, parts = weighted_composite(predictor,teacher,fields,targets,weighting,fit_spec,components=True)
    private = dict(source_map=list(teacher.sources),PGF_tensors={k:v.detach().clone() for k,v in teacher.state_dict().items()},
                   weighting=weighting,initial_objective=initial,final_objective=float(final.detach()),components=parts,
                   interpretation='unconditional target covariance weighted baseline; not efficient conditional residual GMM',
                   missingness_normalization='all native H rows and frozen family sizes, unlike legacy available-row identity')
    return _finish(predictor,fields,contract,fit_spec,warm,trace,'private_affine_PGF_target_covariance_'+weighting_spec.mode,private)


def fit_pgf_full(fields, contract, warm, fit_spec=FitSpec(), weighting_spec=WeightingSpec()):
    from dataclasses import replace
    return fit_pgf_gmm(fields,contract,warm,fit_spec,replace(weighting_spec,mode='full'))


def fit_pgf_diagonal(fields, contract, warm, fit_spec=FitSpec(), weighting_spec=WeightingSpec()):
    from dataclasses import replace
    return fit_pgf_gmm(fields,contract,warm,fit_spec,replace(weighting_spec,mode='diagonal'))


def fit_pgf_identity(fields, contract, warm, fit_spec=FitSpec(), weighting_spec=WeightingSpec()):
    from dataclasses import replace
    return fit_pgf_gmm(fields,contract,warm,fit_spec,replace(weighting_spec,mode='identity'))
