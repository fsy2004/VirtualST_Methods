"""Mass-preserving gene-to-kinetic-class factorization.

W[p,g] is a birth-program gene simplex; A[g,r] is a gene kinetic-class
simplex. Z[p,r]=sum_g W[p,g] A[g,r] allocates birth mass before kinetics.
Within-class gene composition V[p,r,g]=W[p,g] A[g,r]/Z[p,r].
Dynamics operate on P*R fields, then physical capture precedes gene decoding.
No H*W*G molecular tensor is needed by count-only inference or its gradients.
"""
import torch
from torch import Tensor


def kinetic_factorization(gene_composition: Tensor, class_probability: Tensor):
    """Return class birth fractions [P,R] and gene readout [P*R,G]."""
    joint = gene_composition[:,None,:] * class_probability.T[None]
    fraction = joint.sum(-1)
    denominator = torch.where(fraction > 0, fraction, torch.ones_like(fraction))
    composition = joint / denominator[...,None]
    return fraction, composition.flatten(0,1)


def split_birth_and_rates(birth: Tensor, rates: Tensor, fraction: Tensor,
                          log_modulation: Tensor):
    """Split [P,H,W] births; modulate [K,P,H,W] rates by [K,R,H,W].

    Class membership is gene-specific and fixed across a query's spatial field.
    Local H context modulates class rates rather than reassigning gene identity.
    """
    split_birth = (birth[:,None]*fraction[:,:,None,None]).flatten(0,1)
    split_rates = (rates[:,:,None]*log_modulation.exp()[:,None]).flatten(1,2)
    return split_birth, split_rates
