"""Patient-excluded finite objective and ordered descriptor replay."""
from dataclasses import dataclass
import time
import torch
from . import replay
from .head import HeadConfig, solve_head
from ..image_native_projection_v001.training import ProjectionTrainingError, ProjectionPredictor

class WorkCounter:
    def __init__(self, deadline=None):
        self.deadline, self.work = deadline, {}
    def check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError('projection training deadline')
    def __call__(self, kind, n=1):
        self.work[kind] = self.work.get(kind, 0) + n
        self.check_deadline()

@dataclass
class Problem:
    features: object
    cases: tuple
    scenes: tuple
    config: object
    groups: tuple
    denoms: dict
    folds: tuple
    initial_values: dict
    anchor_namedparams: dict
    target_guard: tuple
    source_guard: tuple

def _targets(cases):
    return tuple((id(c.counts), c.counts._version, id(c.observed), c.observed._version) for c in cases)

def _sources(scenes):
    return tuple((s.case_id, tuple(s.support_ids), repr(s.bank.case_identity(s.case_id))) for s in scenes)

def build_problem(features, cases, config=None, *, charge=None):
    config = features.config if config is None else config
    if config != features.config:
        raise ValueError('feature/config mismatch')
    cases = tuple(cases)
    for c in cases: c.validate(config)
    scenes = tuple(c.scene for c in cases)
    if len(set(s.case_id for s in scenes)) != len(scenes):
        raise ValueError('duplicate case IDs')
    groups = tuple(dict.fromkeys(c.patient_id for c in cases))
    if len(groups) < 2: raise ValueError('at least two patient groups required')
    denoms = {g: sum(int(c.observed.sum()) for c in cases if c.patient_id == g) for g in groups}
    if any(n <= 0 for n in denoms.values()): raise ValueError('empty patient observations')
    target_guard, source_guard = _targets(cases), _sources(scenes)
    initial = replay.capture_values(features, scenes, initial=False, charge=charge)
    folds = tuple((g, tuple(c for c in cases if c.patient_id != g), tuple(c for c in cases if c.patient_id == g),
                   replay.fixed_scaler(initial, [c.scene.case_id for c in cases if c.patient_id != g], config.scale_floor)) for g in groups)
    anchor = {n: p.detach().clone() for n,p in features.named_parameters() if p.requires_grad}
    if target_guard != _targets(cases) or source_guard != _sources(scenes): raise RuntimeError('problem changed during capture')
    return Problem(features,cases,scenes,config,groups,denoms,folds,initial,anchor,target_guard,source_guard)

def evaluate_outer(problem, *, gradient=True, charge=None):
    p = problem; f = p.features; cfg = p.config
    if p.target_guard != _targets(p.cases) or p.source_guard != _sources(p.scenes): raise RuntimeError('fit inputs changed')
    state = replay.state_identity(f,p.scenes,charge=charge)
    raw = replay.capture_values(f,p.scenes,initial=False,charge=charge)
    cov = {k: torch.zeros_like(v) for k,v in raw.items()}
    direct = {n: torch.zeros_like(t, dtype=torch.float64) for n,t in [('E',f.E),('b',f.b)] if t.requires_grad}
    loss = torch.zeros((),dtype=torch.float64); records=[]
    hc = HeadConfig(cfg.ridge,cfg.epsilon,cfg.head_steps,cfg.head_backtracks,cfg.head_tolerance)
    for group,included,excluded,scaler in p.folds:
        with torch.set_grad_enabled(gradient):
            leaves = {k:v.detach().requires_grad_(gradient) for k,v in raw.items()}
            phi = {c.scene.case_id:replay.basis_from_values(f,c.scene,leaves[c.scene.case_id],scaler,charge=charge) for c in p.cases}
            result = solve_head(torch.cat([phi[c.scene.case_id] for c in included]),torch.cat([c.counts for c in included]),
                torch.cat([c.observed for c in included]),torch.cat([torch.full_like(c.counts,1/((len(p.groups)-1)*p.denoms[c.patient_id])) for c in included]),
                hc,row_block=cfg.row_block,charge=charge)
            foldloss = torch.zeros((),dtype=torch.float64)
            for c in excluded:
                prediction = cfg.epsilon + phi[c.scene.case_id] @ result.B
                error = prediction[c.observed]-c.counts[c.observed]
                foldloss = foldloss + .5*error.square().sum()/(len(p.groups)*p.denoms[group])
            loss = loss + foldloss.detach()
            records.append({'excluded_patient':group,'status':result.status,'objective':float(result.objective.detach()),'residual':float(result.residual.detach()),'trace':result.trace})
            if gradient:
                inputs = list(leaves.values())+[getattr(f,n) for n in direct]
                gs = torch.autograd.grad(foldloss,inputs,allow_unused=True)
                for k,g in zip(leaves,gs[:len(leaves)]):
                    if g is not None: cov[k] = cov[k]+g.detach().to(torch.float64)
                for n,g in zip(direct,gs[len(leaves):]):
                    if g is not None: direct[n] = direct[n]+g.detach().to(torch.float64)
                del gs,inputs
            del foldloss,prediction,error,result,phi,leaves
    grads = replay.tail_vjp(f,p.scenes,raw,cov,charge=charge,expected_state=state) if gradient else {}
    named = [(n,t) for n,t in f.named_parameters() if t.requires_grad]
    for n,t in named:
        delta = t.detach()-p.anchor_namedparams[n]
        loss = loss + (cfg.trust*.5*delta.square().sum()).to('cpu',torch.float64)
        if gradient:
            grads[n] = (direct[n].to(t) if n in direct else grads.get(n,torch.zeros_like(t))) + cfg.trust*delta
    grads = {n:grads[n] for n,_ in named} if gradient else {}
    if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in grads.values()): raise FloatingPointError('nonfinite outer result')
    if replay.state_identity(f,p.scenes,charge=charge)!=state or p.target_guard!=_targets(p.cases): raise RuntimeError('outer state changed')
    if hasattr(charge,'check_deadline'): charge.check_deadline()
    return loss.detach(),grads,{'folds':records,'state_identity':state,'descriptor_capture_cases':len(raw),'descriptor_cache_reused_folds':len(p.folds),'torch_version':torch.__version__, 'fold_order':p.groups, 'case_order':tuple(c.scene.case_id for c in p.cases), 'outer_reduction_route':'Per excluded case in roster order: epsilon + Phi @ B; boolean observed selection; .5 * square(error).sum() / (P * Npatient); left-associated case and fold sums. Same ideal objective; no previous-route bitwise or ordered-native-primitive equivalence claim.'}

