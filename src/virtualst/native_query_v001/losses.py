"""Fitting-only masked raw-count and complete-group squared-error sums."""
from __future__ import annotations

import torch

from .contracts import FittedPreprocessing, QueryOutput


def _validate(output, counts, observed, preprocessing):
    if not isinstance(preprocessing, FittedPreprocessing):
        raise TypeError("FittedPreprocessing is required")
    if not isinstance(output, QueryOutput):
        raise TypeError("QueryOutput is required")
    genes = len(preprocessing.gene_ids)
    if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.float64
            or str(counts.device) != "cpu" or counts.ndim != 2
            or counts.shape[1] != genes or counts.shape[0] == 0 or counts.requires_grad):
        raise ValueError("Fixed CPU float64 counts with nonempty [support,fitted_gene] shape required")
    if (not isinstance(observed, torch.Tensor) or observed.dtype != torch.bool
            or str(observed.device) != "cpu" or observed.shape != counts.shape):
        raise ValueError("CPU bool observation mask matching counts required")
    if (not torch.equal(torch.isnan(counts), ~observed)
            or not bool(torch.isfinite(counts[observed]).all())
            or bool((counts[observed] < 0).any())):
        raise ValueError("Finite nonnegative observed counts and NaN exactly at missing entries required")
    for name, tensor, shape in (("mean", output.mean, counts.shape),
            ("initial_mean", output.initial_mean, counts.shape),
            ("group_mean", output.group_mean, (counts.shape[0], preprocessing.group_count))):
        if (not isinstance(tensor, torch.Tensor) or not torch.is_floating_point(tensor)
                or tuple(tensor.shape) != tuple(shape)
                or not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any())):
            raise ValueError(f"Finite nonnegative floating QueryOutput.{name} with shape {tuple(shape)} required")
    if any(tensor.device != output.mean.device or tensor.dtype != output.mean.dtype
           for tensor in (output.initial_mean, output.group_mean)):
        raise ValueError("QueryOutput tensors must share dtype and device")
    with torch.no_grad():
        group_index = preprocessing.group_index.to(output.mean.device)
        expected_group = torch.zeros_like(output.group_mean).scatter_add(
            1, group_index.expand(counts.shape[0], -1), output.mean)
        tolerance = 32 * torch.finfo(output.mean.dtype).eps
        if not torch.allclose(output.group_mean, expected_group, rtol=tolerance, atol=tolerance):
            raise ValueError("QueryOutput.group_mean must equal the sum of its final gene means")


def loss_terms(output: QueryOutput, counts, observed,
               preprocessing: FittedPreprocessing):
    """Return sums for the ROOT trainer's exact patient-level denominators.

    Raw SSEs remain in captured-count units, without case or gene scaling.
    ``complete_group_rows`` counts observed (support, group) pairs, while the
    group objective retains its fixed 1/K factor.  No NaN payload enters an
    arithmetic operation; all three returned sums retain their autograd path.
    """
    _validate(output, counts, observed, preprocessing)
    device, dtype = output.mean.device, output.mean.dtype
    mask = observed.to(device=device)
    target = counts[observed].to(device=device, dtype=dtype)
    final_sse = (output.mean[mask] - target).square().sum()
    initial_sse = (output.initial_mean[mask] - target).square().sum()
    if not bool(torch.isfinite(final_sse) & torch.isfinite(initial_sse)):
        raise ValueError("Nonfinite raw squared-error sums; count magnitude or output dtype is unsupported")
    safe_target = torch.where(observed, counts, torch.zeros_like(counts)).to(device=device, dtype=dtype)
    residual = torch.where(mask, output.mean - safe_target, torch.zeros_like(output.mean))
    group_count = preprocessing.group_count
    group_index = preprocessing.group_index.to(device=device)
    expanded_index = group_index.expand(counts.shape[0], -1)
    group_residual = torch.zeros_like(output.group_mean).scatter_add(1, expanded_index, residual)
    group_observations = torch.zeros((counts.shape[0], group_count), dtype=torch.int64,
                                    device=device).scatter_add(1, expanded_index, mask.to(torch.int64))
    group_sizes = torch.bincount(group_index, minlength=group_count)
    complete = group_observations == group_sizes.unsqueeze(0)
    group_scales = torch.zeros(group_count, dtype=dtype, device=device).scatter_add(
        0, group_index, preprocessing.scales.to(device=device, dtype=dtype))
    if not bool(torch.isfinite(group_scales).all()):
        raise ValueError("Nonfinite group scales in the output dtype")
    scaled = group_residual[complete] / group_scales.expand_as(group_residual)[complete]
    group_sse = scaled.square().sum() / group_count
    if not bool(torch.isfinite(group_sse)):
        raise ValueError("Nonfinite complete-group squared-error sum")
    return dict(final_sse=final_sse, initial_sse=initial_sse, group_sse=group_sse,
                observed_entries=int(observed.sum()), complete_group_rows=int(complete.sum()))
