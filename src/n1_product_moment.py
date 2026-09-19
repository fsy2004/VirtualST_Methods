"""Simple cross-product moment alternative, NOT a new conditional likelihood.

If E[ad|X]=mu_a*mu_d and E[bc|X]=mu_b*mu_c are positive,
E[ad exp(-delta/2)+bc exp(delta/2)|X] is uniquely minimized at
log(mu_a*mu_d/(mu_b*mu_c)). Independent NB cells satisfy the product
condition, unlike the Fisher conditional law. Cross-cell covariance can break
it. Nuisance levels still weight this risk; do not claim exact conditioning,
robustness to arbitrary noise, or a new theory. Never divide by observed ad+bc
without rederiving the target. This is an essential cheap alternative for N1.
"""
import torch


def product_moment_loss(log_odds, four_counts):
    if not isinstance(log_odds,torch.Tensor) or log_odds.ndim!=1 or not log_odds.is_floating_point():
        raise ValueError('One floating log odds per quartet required')
    if not log_odds.numel() or not torch.isfinite(log_odds).all():
        raise ValueError('Finite nonempty log odds required')
    if not isinstance(four_counts,torch.Tensor) or four_counts.shape!=(len(log_odds),2,2):
        raise ValueError('Counts must be Q x 2 x 2')
    if four_counts.dtype==torch.bool or four_counts.is_complex() or not torch.isfinite(four_counts).all():
        raise ValueError('Finite integer counts required')
    if (four_counts<0).any() or (four_counts>2**50).any() or not torch.equal(four_counts,four_counts.round()):
        raise ValueError('Counts outside supported integer range')
    cells=four_counts.detach().to(device=log_odds.device,dtype=torch.float64)
    delta=log_odds.to(torch.float64)
    a=cells[:,0,0]*cells[:,1,1]
    b=cells[:,0,1]*cells[:,1,0]
    loss=a*torch.exp(-delta/2)+b*torch.exp(delta/2)
    if not torch.isfinite(loss).all():
        raise ValueError('Moment loss overflow; no implicit clipping/normalization')
    return {'loss_per_quad':loss,'both_products_zero':(a==0)&(b==0),
            'interpretation':'unconditional_product_moment_not_conditional_probability'}
