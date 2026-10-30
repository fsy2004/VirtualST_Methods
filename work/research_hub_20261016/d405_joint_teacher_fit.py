"""UNEXECUTED authoring: complete finite fitting functions, no entry-point run.

Import only by canonical namespace below. Callers supply admitted TrainingFields;
this file never opens original arrays, labels, images, weights or server paths.
No validation ranking or resource admission is inferred from these finite knobs.
"""
from dataclasses import asdict, dataclass
import copy
import hashlib
import itertools
import math

import torch
from torch import nn

from work.research_hub_20261016.d405_joint_teacher_model import (
    FeatureScaler, ModelConfig, NativePredictor, PrivateCountTeacher,
    TrainingField, prediction_state, predictor_from_state,
)


@dataclass(frozen=True)
class PartitionContract:
    panel: tuple[str, ...]
    feature_identity: str
    fitting_sources: tuple[str, ...]
    excluded_sources: tuple[str, ...]
    grouping_provenance: str
    mask_assumption: str = "working MAR conditional on admitted H and fitting source; unverified"

    def validate(self, fields):
        if not fields or not self.grouping_provenance or not self.panel or not self.feature_identity:
            raise ValueError("declared fitting partition/provenance required")
        if any(not isinstance(g, str) or not g for g in self.panel) or any(not isinstance(s, str) or not s for s in self.fitting_sources+self.excluded_sources):
            raise ValueError("source and panel IDs must be nonempty strings")
        if len(set(self.fitting_sources)) != len(self.fitting_sources) or set(self.fitting_sources) & set(self.excluded_sources):
            raise ValueError("unique disjoint fitting/excluded source IDs required")
        if {x.source_id for x in fields} != set(self.fitting_sources):
            raise ValueError("fields must be exactly the declared training-source set")
        if len({x.h.field_id for x in fields}) != len(fields):
            raise ValueError("duplicate H fields")
        # Same support ID may occur in different fields; it is field-local.
        for t in fields:
            if type(t) is not TrainingField:
                raise ValueError("TrainingField required")
            t.validate()
            if t.panel != self.panel or t.h.feature_identity != self.feature_identity:
                raise ValueError("panel/feature recipe differs from fitting contract")
        for source in self.fitting_sources:
            if sum(int(t.observed.sum()) for t in fields if t.source_id == source) == 0:
                raise ValueError("each fitting source needs observed native entries")
        for g in range(len(self.panel)):
            if not any(bool(t.observed[:, g].any()) for t in fields):
                raise ValueError("every reported gene needs some fitting observations")


@dataclass(frozen=True)
class FitSpec:
    seed: int = 405
    initializer_steps: int = 50
    outer_steps: int = 20
    inner_steps: int = 2
    backtracks: int = 12
    initial_step: float = .02
    gradient_cap: float = 5.
    alpha: float = .1
    pgf_weight: float = .1
    predictor_penalty: float = .000001
    template_penalty: float = .00001
    private_penalty: float = .001
    nnls_sweeps: int = 100
    nnls_kkt_tolerance: float = 1e-8
    pseudocount: float = .5
    maximum_probes: int = 64
    probe_candidate_cap: int = 1000000
    include_triples: bool = False

    def validate(self):
        for k in ("initializer_steps", "outer_steps", "inner_steps", "backtracks", "nnls_sweeps", "maximum_probes", "probe_candidate_cap"):
            if not isinstance(getattr(self, k), int) or getattr(self, k) < 1:
                raise ValueError("positive finite algorithm counts required")
        if self.backtracks > 32 or self.nnls_sweeps > 10000:
            raise ValueError("backtracking/coordinate budget outside declared prototype caps")
        if self.maximum_probes < (3 if self.include_triples else 2):
            raise ValueError("probe budget must allow at least one slot per declared family")
        for k in ("initial_step", "gradient_cap", "pseudocount", "nnls_kkt_tolerance"):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError("positive finite numerical knob required")
        for k in ("alpha", "pgf_weight", "predictor_penalty", "template_penalty", "private_penalty"):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) < 0:
                raise ValueError("nonnegative finite objective weights required")


def field_identity(t):
    return {"field_id": t.h.field_id, "feature_identity": t.h.feature_identity,
            "feature_payload_sha256": t.h.payload_sha256, "support_ids": list(t.h.support_ids)}


def training_signature(t):
    # Future fitting-only integrity check. Hash observed values only, no sentinel
    # arithmetic. Training signatures never enter the deployment artifact.
    h = hashlib.sha256()
    h.update(repr((field_identity(t), t.source_id, t.panel)).encode("utf-8"))
    # Bind actual supplied tensors as well as the caller's provenance label.
    # This does not verify an original feature file or its recorded payload SHA.
    for name, tensor in (("H_features", t.h.features), ("H_positions", t.h.positions)):
        h.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode("utf-8"))
        h.update(tensor.detach().contiguous().numpy().tobytes())
    h.update(t.observed.contiguous().numpy().tobytes())
    h.update(t.counts[t.observed].contiguous().numpy().tobytes())
    return h.hexdigest()


def denominators(fields):
    sources = sorted({t.source_id for t in fields})
    return sources, {s: sum(len(t.h.support_ids) for t in fields if t.source_id == s) for s in sources}, {
        s: sum(int(t.observed.sum()) for t in fields if t.source_id == s) for s in sources}


def native_risk(predictor, fields):
    sources, _, entries = denominators(fields)
    total = torch.zeros((), dtype=torch.float64)
    for t in fields:
        m = predictor(t.h)
        total = total + ((m[t.observed]-t.counts[t.observed])**2).sum() / (len(sources)*entries[t.source_id])
    return total


def predictor_penalty(predictor, spec):
    return spec.predictor_penalty * sum((p.to(torch.float64)**2).sum() for p in predictor.parameters())


def count_penalty(teacher, spec):
    shared = sum((p**2).mean() for p in (teacher.base_rho, teacher.base_log_mean, teacher.base_log_shape))
    private = sum((p**2).mean() for p in (teacher.delta_rho, teacher.delta_log_mean, teacher.delta_log_shape))
    return spec.template_penalty*shared + spec.private_penalty*private


def count_composite(predictor, teacher, fields, spec, frozen=None):
    """R observed-entry MSE + alpha vector NLL/Q + one declared penalty.

    NLL normalizes by full H vectors per source, including all-missing vectors
    whose log probability is zero; it is not divided by measured-gene count.
    R normalizes by observed native entries per source. All sources equal.
    """
    sources, vectors, entries = denominators(fields)
    risk, teacher_loss = torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
    for t in fields:
        logf = predictor.gate_logprob(t.h)
        m = logf.exp() @ predictor.A.T
        risk = risk + ((m[t.observed]-t.counts[t.observed])**2).sum() / (len(sources)*entries[t.source_id])
        joint = teacher.logjoint(logf, t)
        if frozen is None:
            loss = -torch.logsumexp(joint.flatten(1), dim=1)
        else:
            r = frozen[t.h.field_id]
            if r.requires_grad or r.shape != joint.shape or not bool(torch.isfinite(r).all()) or not bool((r >= 0).all()) or not torch.allclose(r.sum((1, 2)), torch.ones(len(r), dtype=torch.float64), atol=1e-10, rtol=0):
                raise ValueError("detached exact normalized posterior contract")
            loss = -(r*joint).sum((1, 2))
        teacher_loss = teacher_loss + loss.sum() / (len(sources)*vectors[t.source_id])
    return risk + spec.alpha*teacher_loss + predictor_penalty(predictor, spec) + count_penalty(teacher, spec)


@torch.no_grad()
def exact_posteriors(predictor, teacher, fields):
    result = {}
    for t in fields:
        joint = teacher.logjoint(predictor.gate_logprob(t.h), t)
        logp = torch.logsumexp(joint.flatten(1), dim=1)
        result[t.h.field_id] = (joint-logp[:, None, None]).exp().detach()
    return result


def fixed_probe_bank(panel, spec):
    """RNA-independent IDs/bandwidths, deterministic hash sampling, no scale fit.

    Include singleton and pair families (optional triples). A cap on enumeration
    is an explicit unsupported-size error, not a silently truncated gene set.
    Probe availability is subsequently determined ONLY from fitting masks.
    """
    orders = [1, 2] + ([3] if spec.include_triples else [])
    candidates = sum(math.comb(len(panel), r) for r in orders if r <= len(panel))
    if candidates > spec.probe_candidate_cap:
        raise ValueError("probe candidate enumeration exceeds declared finite cap")
    rows = []
    grid = (.001, .01, .1, 1.)
    for degree in orders:
        family = []
        for indices in itertools.combinations(range(len(panel)), degree):
            key = repr((spec.seed, tuple(panel[g] for g in indices))).encode("utf-8")
            digest = hashlib.sha256(key).digest()
            family.append((digest, {"genes": list(indices), "bandwidth": [grid[digest[j] % 4] for j in range(degree)], "degree": degree}))
        # Equal quota per nonempty family; deterministic ID sampling, not outcomes.
        quota = max(1, spec.maximum_probes//len(orders))
        rows.extend(x[1] for x in sorted(family, key=lambda x: x[0])[:quota])
    if not rows:
        raise ValueError("empty fixed probe bank")
    return {"panel": list(panel), "seed": spec.seed, "probes": rows,
            "bandwidth_grid": list(grid), "selected_before_count_values": True}


def probe_targets(t, bank):
    targets, masks = [], []
    for probe in bank["probes"]:
        ix = probe["genes"]
        valid = t.observed[:, ix].all(dim=1)
        target = torch.full((len(t.counts),), float("nan"), dtype=torch.float64)
        # Only observed rows/genes enter exponentiation.
        y = t.counts[valid][:, ix]
        target[valid] = torch.exp(-(y*torch.tensor(probe["bandwidth"], dtype=torch.float64)).sum(1))
        targets.append(target); masks.append(valid)
    return torch.stack(targets, dim=1), torch.stack(masks, dim=1)


class PrivatePGFTeacher(nn.Module):
    """Identity-weighted source-private affine moments C_d f, training only."""
    def __init__(self, sources, probes, K, seed):
        super().__init__()
        if not sources or any(not isinstance(s, str) or not s for s in sources) or len(set(sources)) != len(sources):
            raise ValueError("unique nonempty string fitting source IDs required")
        self.sources = tuple(sources)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.C = nn.Parameter(.45 + .1*torch.rand(len(sources), probes, K, dtype=torch.float64, generator=generator))

    def forward(self, f, source):
        return f @ self.C[self.sources.index(source)].T

    @torch.no_grad()
    def project_(self):
        self.C.clamp_(0., 1.)


def pgf_composite(predictor, teacher, fields, targets, spec):
    """Source-equal, fixed-family-weight, available-probe observed-row loss.

    Unavailable source/probes contribute no fabricated target. They retain their
    fixed bank coordinates; no held mask participates in the availability map.
    """
    sources = list(teacher.sources)
    total = native_risk(predictor, fields) + predictor_penalty(predictor, spec)
    predictions = {t.h.field_id: teacher(predictor.gate_logprob(t.h).exp(), t.source_id) for t in fields}
    source_losses = []
    for source in sources:
        family_terms = []
        for degree in sorted({p["degree"] for p in targets["bank"]["probes"]}):
            probe_indices = [p for p, item in enumerate(targets["bank"]["probes"]) if item["degree"] == degree]
            accum = torch.zeros((), dtype=torch.float64)
            for p in probe_indices:
                numer = torch.zeros((), dtype=torch.float64); count = 0
                for t in fields:
                    if t.source_id != source:
                        continue
                    y, mask = targets[t.h.field_id]
                    valid = mask[:, p]
                    if bool(valid.any()):
                        pred = predictions[t.h.field_id]
                        numer = numer + ((pred[valid, p]-y[valid, p])**2).sum()
                        count += int(valid.sum())
                if count:
                    accum = accum + numer/count
            # Fixed frozen family size, not observed variance or empirical count.
            family_terms.append(accum/len(probe_indices))
        source_losses.append(torch.stack(family_terms).mean())
    return total + spec.pgf_weight*torch.stack(source_losses).mean() + spec.private_penalty*(teacher.C**2).mean()


def finite_gradient_step(parameters, objective, project, spec):
    """Full objective, all active blocks, bounded trials, exact old-state fallback.

    No minibatch acceptance, hidden likelihood closed form or Adam state.
    Float32 H storage can limit tiny-step resolution; rejection is retained.
    """
    parameters = list(parameters)
    old = [p.detach().clone() for p in parameters]
    value = objective()
    old_value = float(value.detach())
    gradients = torch.autograd.grad(value, parameters)
    norm = float(torch.sqrt(sum((g.to(torch.float64)**2).sum() for g in gradients)))
    receipt = {"old": old_value, "gradient_norm": norm, "trials": [], "accepted": False}
    if not math.isfinite(old_value) or not math.isfinite(norm):
        receipt["fallback_reason"] = "nonfinite full objective or gradient"
        return receipt
    factor = min(1., spec.gradient_cap/max(norm, 1e-300))
    with torch.no_grad():
        for backtrack in range(spec.backtracks):
            step = spec.initial_step*.5**backtrack
            for p, initial, gradient in zip(parameters, old, gradients):
                p.copy_(initial-step*factor*gradient)
            project()
            trial = float(objective())
            receipt["trials"].append({"step": step, "objective": trial})
            if math.isfinite(trial) and trial <= old_value:
                receipt["accepted"] = True
                receipt["new"] = trial
                return receipt
        for p, initial in zip(parameters, old):
            p.copy_(initial)
    receipt["new"] = old_value
    receipt["fallback_reason"] = "no complete-objective decrease in bounded trials"
    return receipt


@torch.no_grad()
def equal_source_gene_mean(fields):
    """Best constant per gene for the declared source-equal ENTRY risk.

    Each observed entry from source s has weight1/(D*E_s). If masks vary by
    gene/source this differs from averaging the available per-source gene means.
    """
    panel = fields[0].panel
    sources, _, entries = denominators(fields)
    result = []
    for g in range(len(panel)):
        numerator = torch.zeros((), dtype=torch.float64)
        denominator = 0.
        for t in fields:
            y = t.counts[:, g][t.observed[:, g]]
            weight = 1./(len(sources)*entries[t.source_id])
            numerator += weight*y.sum()
            denominator += weight*len(y)
        if denominator == 0:
            raise ValueError("gene has no fitting observations")
        result.append(numerator/denominator)
    return torch.stack(result)


@torch.no_grad()
def update_A_nnls(predictor, fields, spec, full_objective):
    """Fixed-f bounded quadratic coordinate solver, not an innovation claim.

    Source/entry weights exactly match native risk. Ridge equals the actual A
    penalty. A-constant-across-K rows (pure gene mean) are nested. A finite solver
    need not converge; report KKT residual and accept by actual full objective.
    """
    sources, _, entries = denominators(fields)
    cache = [(t, predictor.gate_logprob(t.h).exp()) for t in fields]
    old, before = predictor.A.detach().clone(), float(full_objective())
    max_residual, sweeps_used = 0., 0
    for g in range(len(predictor.panel)):
        Hessian = spec.predictor_penalty*torch.eye(predictor.config.K, dtype=torch.float64)
        rhs = torch.zeros(predictor.config.K, dtype=torch.float64)
        for t, f in cache:
            obs = t.observed[:, g]
            if bool(obs.any()):
                x, y = f[obs], t.counts[:, g][obs]
                weight = 1./(len(sources)*entries[t.source_id])
                Hessian += weight*x.T@x
                rhs += weight*x.T@y
        a = predictor.A[g].clone()
        residual = float("inf")
        for sweep in range(spec.nnls_sweeps):
            for k in range(len(a)):
                if float(Hessian[k, k]) > 0:
                    a[k] = (a[k]+(rhs[k]-Hessian[k]@a)/Hessian[k, k]).clamp(0., predictor.config.A_upper)
            gradient = 2*(Hessian@a-rhs)
            pg = a-(a-gradient).clamp(0., predictor.config.A_upper)
            residual = float(pg.abs().max())
            if residual <= spec.nnls_kkt_tolerance:
                break
        predictor.A[g].copy_(a)
        max_residual = max(max_residual, residual)
        sweeps_used += sweep+1
    after = float(full_objective())
    accepted = math.isfinite(after) and after <= before
    if not accepted:
        predictor.A.copy_(old)
    return {"kind": "bounded_native_head_coordinate_solver", "accepted": accepted, "before": before,
            "after": after if accepted else before, "proposed_after": after, "total_gene_sweeps": sweeps_used,
            "max_projected_gradient_residual_proposal": max_residual,
            "converged_proposal": max_residual <= spec.nnls_kkt_tolerance}


def make_warm_start(fields, contract, config=ModelConfig(), spec=FitSpec()):
    """Fit shared f/A + private affine PGF inside ONE declared training fold.

    No held fields are accepted. Every outer selection fold must call this anew
    on its training sources. This is not OOF clustering, nor a validation result.
    Return value is reusable unchanged by all three implemented learner APIs.
    """
    config.validate(); spec.validate()
    bank = fixed_probe_bank(contract.panel, spec)  # algorithm has no count/mask input.
    contract.validate(fields)
    scaler = FeatureScaler.fit(fields)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        predictor = NativePredictor(config, contract.panel, scaler)
    with torch.no_grad():
        predictor.A.copy_(equal_source_gene_mean(fields)[:, None].expand_as(predictor.A).clamp(0., config.A_upper))
    sources = tuple(sorted(contract.fitting_sources))
    teacher = PrivatePGFTeacher(sources, len(bank["probes"]), config.K, spec.seed+1)
    targets = {"bank": bank}
    for t in fields:
        targets[t.h.field_id] = probe_targets(t, bank)
    availability = {s: [sum(int(targets[t.h.field_id][1][:, p].sum()) for t in fields if t.source_id == s) for p in range(len(bank["probes"]))] for s in sources}
    objective = lambda: pgf_composite(predictor, teacher, fields, targets, spec)
    def project():
        predictor.project_(); teacher.project_()
    trace = []
    for _ in range(spec.initializer_steps):
        trace.append(finite_gradient_step(list(predictor.parameters())+list(teacher.parameters()), objective, project, spec))
    trace.append(update_A_nnls(predictor, fields, spec, objective))
    return {"schema": "d405.shared_warm_start.v1", "predictor": prediction_state(predictor, [field_identity(t) for t in fields]),
            "contract": asdict(contract), "training_signatures": [training_signature(t) for t in fields],
            "bank": bank, "probe_availability_training_masks_only": availability,
            "initializer_spec": asdict(spec), "initializer_trace": trace,
            "private_PGF_tensors_training_only": {k: v.detach().clone() for k, v in teacher.state_dict().items()},
            "source_map_training_only": list(sources), "selection_result": False}


@torch.no_grad()
def seed_count_teacher(predictor, fields, spec):
    """Actual weighted observed count seeds, never finite-probe inversion.

    Coarse labels share f coordinates across sources. Each source/coarse uses
    deterministic masked log-count projection ordering and weighted quantile L
    bins. Fine means/shapes use weighted native moments plus positive pseudodata
    prior, rho smoothed occupancies. No source independently relabels coarse k.
    Shared log templates are source-equal; private deviations start at differences,
    then declared bounds may clip these seeds. Missing genes use fitting-only
    common prior, not zero-valued invented observations.
    """
    c = predictor.config
    sources = tuple(sorted({t.source_id for t in fields}))
    teacher = PrivateCountTeacher(c, len(predictor.panel), sources)
    prior = equal_source_gene_mean(fields).clamp(c.mean_lower, c.mean_upper)
    all_rho, all_mean, all_shape = [], [], []
    for source in sources:
        rows, masks, gates, scores = [], [], [], []
        for t in fields:
            if t.source_id != source:
                continue
            f = predictor.gate_logprob(t.h).exp()
            for i in range(len(t.counts)):
                obs = t.observed[i]
                if not bool(obs.any()):
                    continue
                coefficients = torch.tensor([int(hashlib.sha256(repr((spec.seed, predictor.panel[g])).encode()).hexdigest()[:8], 16)/2**32-.5 for g in range(len(prior))], dtype=torch.float64)
                score = (torch.log1p(t.counts[i, obs])*coefficients[obs]).sum()/math.sqrt(int(obs.sum()))
                rows.append(t.counts[i]); masks.append(obs); gates.append(f[i]); scores.append(float(score))
        Y, M, F = torch.stack(rows), torch.stack(masks), torch.stack(gates)
        order = sorted(range(len(rows)), key=lambda i: (scores[i], i))
        logmeans = torch.empty(c.K, c.L, len(prior), dtype=torch.float64)
        logshapes = torch.empty_like(logmeans)
        logrho = torch.empty(c.K, c.L, dtype=torch.float64)
        for k in range(c.K):
            weights = F[:, k]
            cumulative = 0.; total = float(weights.sum())
            assignments = torch.empty(len(rows), dtype=torch.long)
            for row in order:
                assignments[row] = min(c.L-1, int((cumulative+.5*float(weights[row]))/max(total, 1e-300)*c.L))
                cumulative += float(weights[row])
            masses = torch.tensor([float(weights[assignments == l].sum())+spec.pseudocount for l in range(c.L)], dtype=torch.float64)
            logrho[k] = (masses/masses.sum()).log()
            for l in range(c.L):
                for g in range(len(prior)):
                    valid = (assignments == l) & M[:, g]
                    w, y = weights[valid], Y[:, g][valid]
                    denominator = w.sum()+spec.pseudocount
                    mean = ((w*y).sum()+spec.pseudocount*prior[g])/denominator
                    second = ((w*y*y).sum()+spec.pseudocount*(prior[g]**2+prior[g]))/denominator
                    variance = (second-mean**2).clamp_min(0.)
                    shape = mean**2/(variance-mean).clamp_min(c.mean_lower)
                    if float(variance) <= float(mean):
                        shape = torch.tensor(c.shape_upper, dtype=torch.float64)
                    logmeans[k, l, g] = mean.clamp(c.mean_lower, c.mean_upper).log()
                    logshapes[k, l, g] = shape.clamp(c.shape_lower, c.shape_upper).log()
        all_rho.append(logrho); all_mean.append(logmeans); all_shape.append(logshapes)
    for base, delta, values in ((teacher.base_rho, teacher.delta_rho, all_rho), (teacher.base_log_mean, teacher.delta_log_mean, all_mean), (teacher.base_log_shape, teacher.delta_log_shape, all_shape)):
        stacked = torch.stack(values)
        base.copy_(stacked.mean(0)); delta.copy_(stacked-base)
    teacher.project_()
    return teacher


def _restore_warm(warm, fields, contract):
    contract.validate(fields)
    if warm.get("schema") != "d405.shared_warm_start.v1" or warm["contract"] != asdict(contract) or warm["training_signatures"] != [training_signature(t) for t in fields]:
        raise ValueError("warm-start ancestry/partition/counts/masks do not match")
    return predictor_from_state(copy.deepcopy(warm["predictor"]))


def _finish(predictor, fields, contract, spec, warm, trace, kind, private_state):
    # Caller may persist these TWO objects separately using its approved writer.
    # No automatic filesystem I/O, unsafe pickle loading or training-data export.
    return {"predictor": prediction_state(predictor, [field_identity(t) for t in fields]),
            "training": {"schema": "d405.training.v1", "kind": kind,
                         "partition": asdict(contract), "fit_spec": asdict(spec),
                         "warm_start_spec": warm["initializer_spec"], "probe_bank": copy.deepcopy(warm["bank"]),
                         "probe_availability": warm["probe_availability_training_masks_only"],
                         "training_signatures": warm["training_signatures"],
                         "initializer_trace": copy.deepcopy(warm["initializer_trace"]),
                         "trace": trace, "private_state": private_state,
                         "scientific_gain": "UNMEASURED", "new_source_density": "UNSPECIFIED",
                         "finite_solver_convergence": "see individual receipts; no global certificate"}}


def fit_joint_teacher(fields, contract, warm, spec=FitSpec()):
    """Complete source-private NB-teacher GEM with separate analytic native head."""
    spec.validate()
    if spec.alpha == 0:
        return fit_native_only(fields, contract, warm, spec)
    predictor = _restore_warm(warm, fields, contract)
    teacher = seed_count_teacher(predictor, fields, spec)
    trace = []
    for outer in range(spec.outer_steps):
        old_predictor = {k: v.detach().clone() for k, v in predictor.state_dict().items()}
        old_teacher = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        frozen = exact_posteriors(predictor, teacher, fields)
        objective = lambda: count_composite(predictor, teacher, fields, spec, frozen)
        actual_before = float(count_composite(predictor, teacher, fields, spec).detach())
        def project():
            predictor.project_(); teacher.project_()
        steps = []
        for _ in range(spec.inner_steps):
            steps.append(finite_gradient_step(list(predictor.parameters())+list(teacher.parameters()), objective, project, spec))
        head = update_A_nnls(predictor, fields, spec, objective)
        actual_after = float(count_composite(predictor, teacher, fields, spec).detach())
        outer_accepted = math.isfinite(actual_after) and actual_after <= actual_before
        if not outer_accepted:
            predictor.load_state_dict(old_predictor, strict=True)
            teacher.load_state_dict(old_teacher, strict=True)
        trace.append({"outer": outer, "actual_observed_composite_before": actual_before,
                      "proposed_actual_observed_composite_after": actual_after,
                      "actual_observed_composite_after": actual_after if outer_accepted else actual_before,
                      "outer_accepted": outer_accepted, "steps": steps, "native_head": head})
    state = {"source_map": list(teacher.sources), "count_teacher_tensors": {k: v.detach().clone() for k, v in teacher.state_dict().items()},
             "count_seed": "f-weighted actual observed native counts; masked projection weighted quantiles; pseudocount moments; shared source-equal log templates"}
    return _finish(predictor, fields, contract, spec, warm, trace, "private_joint_NB_teacher", state)


def fit_native_only(fields, contract, warm, spec=FitSpec()):
    """Actual identical H/f/A control, shared initializer, then R_native+P only."""
    spec.validate()
    predictor = _restore_warm(warm, fields, contract)
    objective = lambda: native_risk(predictor, fields)+predictor_penalty(predictor, spec)
    trace = []
    for outer in range(spec.outer_steps):
        steps = [finite_gradient_step(predictor.parameters(), objective, predictor.project_, spec) for _ in range(spec.inner_steps)]
        head = update_A_nnls(predictor, fields, spec, objective)
        trace.append({"outer": outer, "steps": steps, "native_head": head})
    return _finish(predictor, fields, contract, spec, warm, trace, "same_H_native_only", None)


def fit_identity_pgf_control(fields, contract, warm, spec=FitSpec()):
    """Actual full direct-PGF rival, identity weighting, same H/native head.

    Continues the SAME private C warm start; not a label naming an absent control.
    Covariance-weighted GMM, AR, flat teacher and contrastive rivals are NOT
    implemented here and remain explicit missing comparison implementations.
    """
    spec.validate()
    predictor = _restore_warm(warm, fields, contract)
    bank = copy.deepcopy(warm["bank"])
    teacher = PrivatePGFTeacher(warm["source_map_training_only"], len(bank["probes"]), predictor.config.K, spec.seed+1)
    teacher.load_state_dict(copy.deepcopy(warm["private_PGF_tensors_training_only"]), strict=True)
    targets = {"bank": bank, **{t.h.field_id: probe_targets(t, bank) for t in fields}}
    objective = lambda: pgf_composite(predictor, teacher, fields, targets, spec)
    def project():
        predictor.project_(); teacher.project_()
    trace = []
    for outer in range(spec.outer_steps):
        steps = [finite_gradient_step(list(predictor.parameters())+list(teacher.parameters()), objective, project, spec) for _ in range(spec.inner_steps)]
        head = update_A_nnls(predictor, fields, spec, objective)
        trace.append({"outer": outer, "steps": steps, "native_head": head})
    state = {"source_map": list(teacher.sources), "PGF_tensors": {k: v.detach().clone() for k, v in teacher.state_dict().items()}, "weighting": "identity"}
    return _finish(predictor, fields, contract, spec, warm, trace, "private_affine_PGF_identity", state)


def pure_gene_mean_state(fields, contract, config=ModelConfig(), seed=405):
    """Complete constant native gene-mean control nested as identical A columns.

    Returns the declared entry-risk-optimal constant means, no H dependence. The
    same whole-H encoder is stored but A makes its gates irrelevant to output.
    """
    contract.validate(fields); config.validate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = NativePredictor(config, contract.panel, FeatureScaler.fit(fields))
    with torch.no_grad():
        means = equal_source_gene_mean(fields)
        if bool((means > config.A_upper).any()):
            raise ValueError("gene mean exceeds declared head bound; change bound prospectively")
        model.A.copy_(means[:, None].expand_as(model.A))
    return prediction_state(model, [field_identity(t) for t in fields])


def fit_whole_operation(fields, contract, config=ModelConfig(), spec=FitSpec()):
    """Source-authored full PGF-init -> actual-count seeds -> joint-teacher GEM.

    Not called by this module. No held-data argument, file reader, outer-selection
    logic or automatic run. For matched controls, construct make_warm_start once
    and pass that same bundle to all three explicit fit APIs instead.
    """
    warm = make_warm_start(fields, contract, config, spec)
    return fit_joint_teacher(fields, contract, warm, spec)
