"""Fixed raw-H retrieval with complete patient-excluded value transforms.

This module uses the canonical immutable bank.  Its values are density ratios
minus one, so the ratio is recovered only inside the permitted BankView.  No
adapter, quadratic head, query truth or fitted query state enters retrieval.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch.nn import functional as F

from virtualst.fused_native_v001.contracts import AtomicCase, _ids
from virtualst.fused_native_v001.reference import ReferenceBank


# Relative to max(1, abs(stored value)), in the original bank value dtype.
# Values below -1 by more than this tolerance are an invalid density transform.
RATIO_ROUNDOFF_TOLERANCE_BY_DTYPE = {torch.float64: 1e-10, torch.float32: 1e-5}


def reference_values(
    case: AtomicCase, bank: ReferenceBank | None, gene_ids: Sequence[str], hidden: int,
    *, enabled: bool = True, dtype: torch.dtype | str | None = None,
    device: torch.device | str | None = None, gene_chunk: int = 32,
) -> torch.Tensor:
    """Return detached [J,G] bounded coordinates using only H and a legal bank.

    The disabled/missing-bank path returns before any bank attribute or method
    is read.  The bank is never rebuilt from a query, including its RNA.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be bool")
    if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
        raise ValueError("hidden must be a positive integer")
    if isinstance(gene_chunk, bool) or not isinstance(gene_chunk, int) or gene_chunk < 1:
        raise ValueError("gene_chunk must be a positive integer")
    if isinstance(gene_ids, (str, bytes)):
        raise ValueError("gene_ids must be an ordered sequence")
    genes = _ids(gene_ids, len(gene_ids), "gene_ids")
    if not genes:
        raise ValueError("gene_ids must be nonempty")
    h = case.features
    if not isinstance(h, torch.Tensor) or h.dtype not in RATIO_ROUNDOFF_TOLERANCE_BY_DTYPE:
        raise TypeError("case.features must be float32 or float64")
    if h.ndim != 2 or min(h.shape) < 1 or not bool(torch.isfinite(h).all()):
        raise ValueError("case.features must be a finite nonempty matrix")
    if isinstance(dtype, str):
        dtype = {"float64": torch.float64, "float32": torch.float32}.get(dtype)
        if dtype is None:
            raise ValueError("dtype must be float32 or float64")
    target_dtype = h.dtype if dtype is None else dtype
    if target_dtype not in RATIO_ROUNDOFF_TOLERANCE_BY_DTYPE:
        raise ValueError("dtype must be float32 or float64")
    target_device = h.device if device is None else torch.device(device)
    result = torch.zeros((h.shape[0], len(genes)), dtype=target_dtype, device=target_device)
    if not enabled or bank is None:
        return result
    if not isinstance(bank, ReferenceBank):
        raise TypeError("bank must be the canonical ReferenceBank")
    if bank.gene_ids != genes:
        raise ValueError("bank gene panel/order does not match gene_ids")
    if bank.feature_identities != (case.feature_identity,):
        raise ValueError("bank and query must share the declared feature basis")

    # view supplies both allowed rows AND their wholly excluded scale/values.
    # Masking the globally normalized values here would leak the query patient.
    view = bank.view(case.patient_id)
    if view.base_keys.ndim != 2 or view.base_keys.shape[1] != h.shape[1]:
        raise ValueError("bank/query feature widths do not match")
    rows = view.base_keys.shape[0]
    if view.values.shape != (rows, len(genes)) or view.value_mask.shape != view.values.shape:
        raise ValueError("bank values and mask must match permitted rows/panel")
    if view.value_mask.dtype != torch.bool:
        raise TypeError("bank value_mask must be bool")
    if view.gene_scale.shape != (len(genes),) or not bool(torch.isfinite(view.gene_scale).all()) or bool((view.gene_scale <= 0).any()):
        raise ValueError("bank view scale must be finite and positive")
    if rows == 0:
        return result
    if view.values.dtype not in RATIO_ROUNDOFF_TOLERANCE_BY_DTYPE:
        raise TypeError("bank values must be float32 or float64")
    with torch.no_grad():
        raw_h = h.detach().to(dtype=target_dtype, device=target_device)
        keys = view.base_keys.detach().to(dtype=target_dtype, device=target_device)
        if not bool(torch.isfinite(raw_h).all()) or not bool(torch.isfinite(keys).all()):
            raise ValueError("raw H/bank keys must be finite in the output dtype")
        query_keys = F.normalize(raw_h, dim=1, eps=1e-12)
        bank_keys = F.normalize(keys, dim=1, eps=1e-12)
        cosine = (query_keys @ bank_keys.T).clamp(-1.0, 1.0)
        weights = torch.softmax(math.sqrt(hidden) * cosine, dim=1)
        for start in range(0, len(genes), gene_chunk):
            stop = min(start + gene_chunk, len(genes))
            original = view.values[:, start:stop].detach()
            mask_original = view.value_mask[:, start:stop]
            if not bool(torch.isfinite(original).all()):
                raise ValueError("bank values must be finite")
            ratios_original = 1.0 + original
            tolerance = RATIO_ROUNDOFF_TOLERANCE_BY_DTYPE[original.dtype]
            material_negative = ratios_original < -tolerance * original.abs().clamp_min(1.0)
            if bool((material_negative & mask_original).any()):
                raise ValueError("bank transform contains a materially negative density ratio")
            ratios = ratios_original.clamp_min(0.0).to(dtype=target_dtype, device=target_device)
            mask = mask_original.to(device=target_device)
            if not bool(torch.isfinite(ratios).all()):
                raise ValueError("bank ratios must be finite in the output dtype")
            denominator = weights @ mask.to(dtype=target_dtype)
            numerator = weights @ torch.where(mask, ratios, torch.zeros_like(ratios))
            r = numerator / denominator.clamp_min(torch.finfo(target_dtype).tiny)
            r = torch.where(denominator > 0, r, torch.zeros_like(r))
            if not bool(torch.isfinite(r).all()) or bool((r < 0).any()):
                raise ValueError("retrieved density ratio must be finite and nonnegative")
            result[:, start:stop] = torch.sqrt(r / (1.0 + r))
    return result.detach()
