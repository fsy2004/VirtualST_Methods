"""Finite full-batch reference training, with explicit accepted-state ledger."""
from dataclasses import dataclass,asdict
import copy
import math
import torch
from .model import MolecularMeasure
from .objective import marginal_loss,allocation_loss,weights


@dataclass(frozen=True)
class FitConfig:
    steps: int = 100
    learning_rate: float = .01
    optimizer: str = 'adam'
    penalty: float = 0.
    max_line_trials: int = 12
    shrink: float = .5

    def __post_init__(self):
        if type(self.steps) is not int or self.steps<0 or type(self.max_line_trials) is not int or self.max_line_trials<1: raise ValueError('Invalid finite steps')
        if self.optimizer not in ('adam','auxiliary'): raise ValueError('Unknown optimizer')
        if not all(math.isfinite(v) for v in (self.learning_rate,self.penalty,self.shrink)) or self.learning_rate<=0 or self.penalty<0 or not 0<self.shrink<1: raise ValueError('Invalid fit scalars')


def fit(cases,spec,config=FitConfig()):
    cases=tuple(cases);weights(cases,spec)
    if config.optimizer=='auxiliary' and spec.mode=='direct': raise ValueError('Direct control uses marginal Adam')
    model=MolecularMeasure(spec)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=config.learning_rate)
    ledger={'stage':'constructed_reference_fit','config':asdict(config),'attempted':0,'accepted':0,'rejected':0,'backward_calls':0,'line_trials':0,'history':[]}
    for step in range(config.steps):
        ledger['attempted']+=1
        before=copy.deepcopy(model.state_dict())
        optimizer_before=copy.deepcopy(optimizer.state_dict())
        old=copy.deepcopy(model).requires_grad_(False) if config.optimizer=='auxiliary' else None
        optimizer.zero_grad(set_to_none=True)
        loss=allocation_loss(model,old,cases,config.penalty) if old is not None else marginal_loss(model,cases,config.penalty)
        if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite objective before update')
        loss.backward();ledger['backward_calls']+=1
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params): raise FloatingPointError('Nonfinite gradient')
        accepted=False;before_value=float(loss.detach())
        if old is None:
            optimizer.step()
            try:
                with torch.no_grad(): candidate=marginal_loss(model,cases,config.penalty)
            except FloatingPointError:
                candidate=torch.tensor(float('inf'),dtype=torch.float64)
            accepted=bool(torch.isfinite(candidate))
        else:
            gradients=[None if p.grad is None else p.grad.detach().clone() for p in params]
            for trial in range(config.max_line_trials):
                ledger['line_trials']+=1;model.load_state_dict(before)
                with torch.no_grad():
                    for p,g in zip(params,gradients):
                        if g is not None: p.add_(g,alpha=-config.learning_rate*config.shrink**trial)
                    candidate=allocation_loss(model,old,cases,config.penalty)
                if bool(torch.isfinite(candidate)) and float(candidate)<=before_value:
                    accepted=True;break
        if accepted: ledger['accepted']+=1
        else:
            model.load_state_dict(before);optimizer.load_state_dict(optimizer_before);ledger['rejected']+=1
        with torch.no_grad(): native=float(marginal_loss(model,cases,config.penalty))
        ledger['history'].append({'step':step,'accepted':accepted,'native_objective':native,'proposal_objective_before':before_value,'proposal_objective_after':float(candidate)})
    ledger['stage']='finite_reference_fit_complete'
    return model,ledger

