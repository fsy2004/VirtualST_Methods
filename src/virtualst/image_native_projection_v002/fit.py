"""Bounded full-objective descent and v002 prediction route."""
import copy
import math
import hashlib
import torch
from .training import build_problem, evaluate_outer, WorkCounter, ProjectionTrainingError
from .training import ProjectionPredictor as _Predictor
from .head import HeadConfig, solve_head
from . import replay

class ProjectionPredictor(_Predictor):
    def predict_h(self, scene, support_indices=None, gene_indices=None):
        charge = getattr(self.features, 'ledger', None)
        raw = replay.capture_values(self.features, (scene,), charge=charge)
        with torch.no_grad():
            phi = replay.basis_from_values(self.features, scene, raw[scene.case_id], self.scaler, charge=charge)
            value = self.config.epsilon + phi @ self.B
            if not torch.isfinite(value).all() or not (value > 0).all():
                raise FloatingPointError('invalid full-scene prediction')
            if support_indices is not None: value = value[support_indices]
            if gene_indices is not None: value = value[:, gene_indices]
            return value

def _snapshot(f):
    return (copy.deepcopy(f.state_dict()), {n:p.requires_grad for n,p in f.named_parameters()},
            {n:m.training for n,m in f.named_modules()})

def _restore(f, state):
    f.load_state_dict(state[0])
    for n,p in f.named_parameters(): p.requires_grad_(state[1][n])
    for n,m in f.named_modules(): m.training = state[2][n]

def _sha(scaler):
    return hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in scaler)).hexdigest()

def _heads(receipt):
    if any(r['status'] not in ('CONVERGED','MAX_STEPS') for r in receipt['folds']):
        raise RuntimeError('outer head failed')

def fit_native(features, cases, config=None, *, deadline=None, frozen_representation=False):
    charge = WorkCounter(deadline)
    accepted = _snapshot(features)
    receipt = {'algorithm':'bounded_projection.v002','status':'RUNNING','trials':[], 'work':charge.work}
    try:
        p = build_problem(features,cases,config,charge=charge); cfg = p.config
        receipt['generation_anchor'] = replay.state_identity(features,p.scenes,charge=charge)
        receipt['patient_denominators'] = dict(p.denoms)
        receipt['roster'] = [{'case_id':c.scene.case_id,'patient_id':c.patient_id,
            'support_ids':tuple(c.scene.support_ids),'source':repr(c.scene.bank.case_identity(c.scene.case_id))} for c in p.cases]
        receipt['fold_scalers'] = [{'excluded_patient':g,'included':[c.scene.case_id for c in inc],
            'excluded':[c.scene.case_id for c in exc],'sha256':_sha(s)} for g,inc,exc,s in p.folds]
        baseline,_,record = evaluate_outer(p,gradient=False,charge=charge); _heads(record)
        receipt['baseline_objective'] = float(baseline)
        for step in range(0 if frozen_representation else cfg.outer_steps):
            baseline, grads, record = evaluate_outer(p,gradient=True,charge=charge); _heads(record)
            norm = sum(float(g.double().square().sum()) for g in grads.values()) ** .5
            if not math.isfinite(norm): raise FloatingPointError('nonfinite gradient norm')
            if norm == 0: break
            factor = min(cfg.step_size,cfg.max_step_norm/max(norm,cfg.epsilon))
            admitted = False
            for trial in range(cfg.outer_backtracks):
                _restore(features,accepted)
                with torch.no_grad():
                    for n,t in features.named_parameters():
                        if n in grads: t.add_(grads[n],alpha=-factor*(.5**trial))
                candidate,_,record = evaluate_outer(p,gradient=False,charge=charge); _heads(record)
                margin = float(baseline-candidate)
                receipt['trials'].append({'step':step,'trial':trial,'baseline':float(baseline),'candidate':float(candidate),'margin':margin})
                charge.check_deadline()
                if margin > 0:
                    proposed_snapshot = _snapshot(features)
                    charge.check_deadline()
                    accepted = proposed_snapshot; admitted = True; break
            if not admitted:
                _restore(features,accepted)
                raise RuntimeError('outer backtracking exhausted')
        terminal,_,record = evaluate_outer(p,gradient=False,charge=charge); _heads(record)
        receipt['terminal_objective'] = float(terminal); receipt['terminal'] = record
        scaler = replay.fixed_scaler(p.initial_values,[c.scene.case_id for c in p.cases],cfg.scale_floor)
        receipt['final_scaler_sha256'] = _sha(scaler)
        raw = replay.capture_values(features,p.scenes,charge=charge)
        with torch.no_grad():
            phi = torch.cat([replay.basis_from_values(features,c.scene,raw[c.scene.case_id],scaler,charge=charge) for c in p.cases])
            result = solve_head(phi,torch.cat([c.counts for c in p.cases]),torch.cat([c.observed for c in p.cases]),
                torch.cat([torch.full_like(c.counts,1/(len(p.groups)*p.denoms[c.patient_id])) for c in p.cases]),
                HeadConfig(cfg.ridge,cfg.epsilon,cfg.head_steps,cfg.head_backtracks,cfg.head_tolerance),row_block=cfg.row_block,charge=charge)
        if result.status not in ('CONVERGED','MAX_STEPS') or not torch.isfinite(result.B).all():
            raise RuntimeError('final head failed')
        receipt['final_head'] = {'status':result.status,'objective':float(result.objective),'residual':float(result.residual),'trace':result.trace}
        predictor = ProjectionPredictor(features,cfg,scaler,result.B.detach().to('cpu',torch.float64),receipt)
        charge.check_deadline(); receipt['status'] = 'SUCCESS'
        return predictor
    except Exception as exc:
        _restore(features,accepted)
        receipt['status'] = 'FAILED'; receipt['error'] = str(exc)
        raise ProjectionTrainingError(str(exc),receipt,copy.deepcopy(accepted[0])) from exc

