"""Mean-anchored count dependence and explicit disjoint learning blocks.

This construction changes the nuisance teacher: a joint count fit can change
dependence while the independently fitted native-count mean remains fixed.
It is a source-only component, not a validated complete new estimator.
"""
from dataclasses import dataclass

import torch

from .molecular_circuit import CircuitState, masked_log_prob, prior_log_marginals, validate_state
from .observation import native_count_score


def assert_disjoint_parameters(mean_module, dependence_module):
    """Require distinct trainable branches; fixed feature buffers may be shared."""
    mean={id(parameter) for parameter in mean_module.parameters() if parameter.requires_grad}
    dependence={id(parameter) for parameter in dependence_module.parameters() if parameter.requires_grad}
    if not mean or not dependence or mean & dependence:
        raise ValueError('nonempty disjoint trainable mean/dependence modules required')


def anchor_count_mean(gates, log_mean, log_modulation, *, detach_mean=False):
    """I-project positive state rates onto a prescribed H-only mean per gene.

    Gates carry topology and probabilities; their dummy log_rate values are not
    used. log_modulation is [K,G] or [N,K,G]. No RNA total or count value enters
    this mapping. Positive means and finite component rates remain explicit.
    """
    validate_state(gates)
    n,k=gates.log_rate.shape[:2]
    if (not isinstance(log_mean,torch.Tensor) or log_mean.device.type!='cpu'
            or log_mean.dtype!=torch.float64 or log_mean.ndim!=2 or log_mean.shape[0]!=n
            or log_mean.shape[1]<1 or not bool(torch.isfinite(log_mean).all())):
        raise ValueError('finite CPU float64 log_mean[N,G] required')
    g=log_mean.shape[1]
    if (not isinstance(log_modulation,torch.Tensor) or log_modulation.device.type!='cpu'
            or log_modulation.dtype!=torch.float64
            or tuple(log_modulation.shape) not in ((k,g),(n,k,g))
            or not bool(torch.isfinite(log_modulation).all())):
        raise ValueError('finite state log modulation[K,G] or[N,K,G] required')
    if type(detach_mean) is not bool:
        raise ValueError('explicit boolean mean detachment required')
    base=log_mean.detach() if detach_mean else log_mean
    modulation=log_modulation[None,:,:] if log_modulation.ndim==2 else log_modulation
    prior=prior_log_marginals(gates)[gates.leaf_nodes]
    log_normalizer=torch.logsumexp(prior[:,:,None]+modulation,dim=1)
    rates=base[:,None,:]+modulation-log_normalizer[:,None,:]
    state=CircuitState(gates.log_root,gates.log_transition,rates,gates.parent,
                       gates.leaf_nodes,gates.topology)
    validate_state(state)
    return state


@dataclass(frozen=True)
class SeparatedCountLoss:
    mean_score: torch.Tensor
    dependence_nll: torch.Tensor
    anchored_state: CircuitState


def separated_count_losses(log_mean,gates,log_modulation,observation,*,
                           mean_module,dependence_module):
    """Return losses for separate parameter optimizers, with native RNA unchanged.

    Modules must own the actual independent branches producing their arguments.
    Mean score has no dependence inputs. Joint loss sees a detached mean and
    therefore cannot move that branch through the emission normalization.
    A caller sharing a trainable encoder violates this contract and is rejected.
    """
    assert_disjoint_parameters(mean_module,dependence_module)
    if observation.counts.shape!=log_mean.shape:
        raise ValueError('native observation and mean field shape differ')
    mean_score=native_count_score(log_mean,observation)
    state=anchor_count_mean(gates,log_mean,log_modulation,detach_mean=True)
    nobs=int(observation.observed.sum())
    if nobs==0:
        raise ValueError('native supervision required for the disjoint fitting losses')
    dependence_nll=-masked_log_prob(state,observation.counts,observation.observed)/nobs
    return SeparatedCountLoss(mean_score,dependence_nll,state)
