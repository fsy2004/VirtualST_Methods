"""Conditional 2x2 count interactions and a protected empirical level head.

The Fisher conditional likelihood is classical, not a new distribution/theorem.
Its row/column nuisance cancellation needs independent Poisson cells with a
multiplicatively separable observation model. It does not hold for arbitrary NB
noise, make biological factors technical, or recover unseen absolute RNA levels.
Shared quartets form a composite objective, not independent patient evidence.

No encoder is downloaded or included. This prototype consumes frozen H&E
features for one declared complete support and fixed gene panel. Declarations
must be substantiated by the project's independent source/information audit.
"""
from itertools import chain

import torch
from torch import nn


_UNKNOWN = {"", "na", "n/a", "unk", "unknown", "none", "null", "nan", "?", "not_audited", "unresolved"}
_DESIGNS = {"preregistered", "image_geometry_fixed_gene_graph"}


def _ids(values, n, label, unique=False):
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError(f"{label} must have one declared ID per row")
    for value in values:
        if (not isinstance(value, str) or value != value.strip()
                or value.lower() in _UNKNOWN or value.lower().startswith("unknown")):
            raise ValueError(f"{label} contains unknown or malformed IDs")
    if unique and len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicate IDs")
    return tuple(values)


def _float_tensor(value, ndim, label):
    if not isinstance(value, torch.Tensor) or value.ndim != ndim or not value.is_floating_point():
        raise ValueError(f"{label} must be a {ndim}D floating tensor")
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{label} must be nonempty and finite")
    return value


def _counts(value, shape, device):
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
        raise ValueError(f"counts must have shape {shape}")
    if value.dtype == torch.bool or value.is_complex() or not torch.isfinite(value).all():
        raise ValueError("counts must be finite nonnegative integers")
    if (value < 0).any() or (value > 2**50).any():
        raise ValueError("counts outside the supported nonnegative exact-integer range")
    if value.is_floating_point() and not torch.equal(value, value.round()):
        raise ValueError("counts must be integers, not normalized/log expression")
    return value.detach().to(device=device, dtype=torch.float64)


def _budget(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _index_array(value, columns, label):
    if (not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != columns
            or not len(value) or value.dtype not in (torch.int32, torch.int64)):
        raise ValueError(f"{label} must be a nonempty integer tensor with {columns} columns")
    if (value < 0).any():
        raise ValueError(f"{label} contains negative indices")
    return value.detach().to(dtype=torch.long)


def conditional_quad_nll(log_odds, four_counts, *, max_support=4096, max_total_support=262144):
    """Exact finite-support Fisher NLL and derivatives; no support truncation.

    log_odds is Q; four_counts is Q x 2 x 2 in [[a,b],[c,d]] order. The
    calculation uses float64 while retaining differentiability to log_odds.
    L=U contributes zero loss/score/curvature and is flagged uninformative.
    Budgets reject oversized exact calculations; callers must not relabel an
    approximation as this routine. Neither observed counts nor log_odds are
    multiplied to demonstrate nuisance invariance: it concerns the model law.
    """
    log_odds = _float_tensor(log_odds, 1, "log_odds")
    max_support = _budget(max_support, "max_support")
    max_total_support = _budget(max_total_support, "max_total_support")
    cells = _counts(four_counts, (len(log_odds), 2, 2), log_odds.device)
    a = cells[:, 0, 0]
    r1 = cells[:, 0, :].sum(dim=1)
    c1 = cells[:, :, 0].sum(dim=1)
    total = cells.sum(dim=(1, 2))
    lower = torch.maximum(torch.zeros_like(total), r1 + c1 - total).to(torch.long)
    upper = torch.minimum(r1, c1).to(torch.long)
    width = upper - lower + 1
    largest = int(width.max().item())
    if largest > max_support or int(width.sum().item()) > max_total_support:
        raise ValueError("exact conditional support exceeds budget; no truncation performed")
    # The current implementation uses a padded dense batch, so account for its
    # allocation as well as the number of valid support elements.
    if len(width) * largest > max_total_support:
        raise ValueError("padded exact conditional support exceeds memory budget; split the batch")
    offsets = torch.arange(largest, device=log_odds.device)
    valid = offsets[None, :] < width[:, None]
    t = lower[:, None] + offsets[None, :]
    safe_t = torch.where(valid, t, lower[:, None]).to(torch.float64)

    def log_choose(n, k):
        return torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)

    delta = log_odds.to(torch.float64)
    # Adjacent exact weights, anchored at the observed table, avoid catastrophic
    # subtraction of logZ - a*delta and large factorial terms. No clipping is
    # used: the observed table has log relative weight 0, hence NLL >= 0.
    step_t = safe_t[:, :-1]
    transitions = offsets[None, :-1] < (width - 1)[:, None]
    one = torch.ones_like(step_t)
    n1 = torch.where(transitions, c1[:, None] - step_t, one)
    n2 = torch.where(transitions, r1[:, None] - step_t, one)
    d1 = torch.where(transitions, step_t + 1, one)
    d2 = torch.where(transitions, total[:, None] - c1[:, None] - r1[:, None] + step_t + 1, one)
    log_ratio = delta[:, None] + n1.log() + n2.log() - d1.log() - d2.log()
    log_ratio = torch.where(transitions, log_ratio, torch.zeros_like(log_ratio))
    cumulative = torch.cat((torch.zeros(len(delta), 1, dtype=torch.float64, device=delta.device),
                            log_ratio.cumsum(dim=1)), dim=1)
    observed_index = (a.to(torch.long) - lower)[:, None]
    relative_logits = cumulative - cumulative.gather(1, observed_index)
    logits = relative_logits.masked_fill(~valid, -torch.inf)
    nll = torch.logsumexp(logits, dim=1)
    probabilities = torch.exp(logits - nll[:, None])
    displacement = safe_t - a[:, None]
    mean_displacement = (probabilities * displacement).sum(dim=1)
    variance = (probabilities * (displacement - mean_displacement[:, None]).square()).sum(dim=1)
    observed_base = log_choose(c1, a) + log_choose(total - c1, r1 - a)
    log_z = nll + a * delta + observed_base
    informative = width > 1
    # Exact zero-info behavior and gradients are explicit, not tiny roundoff.
    nll = torch.where(informative, nll, delta * 0)
    score = torch.where(informative, mean_displacement, delta * 0)
    curvature = torch.where(informative, variance, delta * 0)
    if not all(torch.isfinite(v).all() for v in (log_z, nll, score, curvature)):
        raise ValueError("nonfinite exact likelihood; change numeric scale or batch, not the support")
    return {"nll": nll, "score": score, "curvature": curvature,
            "log_normalizer": log_z, "support_width": width, "informative": informative}


def _validated_quads(H, quadruples):
    H = _float_tensor(H, 2, "H")
    q = _index_array(quadruples, 4, "quadruples").to(H.device)
    if (q[:, :2] >= H.shape[0]).any() or (q[:, 2:] >= H.shape[1]).any():
        raise ValueError("quadruple index outside spot/gene support")
    if (q[:, 0] == q[:, 1]).any() or (q[:, 2] == q[:, 3]).any():
        raise ValueError("each quadruple needs distinct spots and genes")
    seen = set()
    for i, j, g, k in q.detach().cpu().tolist():
        key = (*sorted((i, j)), *sorted((g, k)))
        if key in seen:
            raise ValueError("duplicate or reversed quadruple")
        seen.add(key)
    return H, q


def quad_log_odds(H, quadruples):
    """Compatible double contrasts from a single spot-by-gene field."""
    H, q = _validated_quads(H, quadruples)
    i, j, g, k = q.unbind(dim=1)
    delta = H[i, g] - H[i, k] - H[j, g] + H[j, k]
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite double contrast")
    return delta


def conditional_composite_loss(H, counts, quadruples, patient_ids, section_ids, *,
                               design_origin, quad_weights=None,
                               max_support=4096, max_total_support=262144):
    """Patient-equal composite loss plus observed-information diagnostics.

    Designs are predeclared or image geometry/fixed-gene-graph based. Selection
    on observed internal cells, RNA differences or residuals is not supported.
    This enum checks a declaration, not provenance. All input patients must
    have a declared quartet; zero-info quartets/patients remain in the fixed
    patient normalization and are reported. Weights are detached fixed positive
    weights; no information-adaptive sampling implementation is hidden here.
    """
    if design_origin not in _DESIGNS:
        raise ValueError("RNA-adaptive/unknown quartet design is forbidden")
    H, q = _validated_quads(H, quadruples)
    patients = _ids(patient_ids, len(H), "patient_ids")
    sections = _ids(section_ids, len(H), "section_ids")
    cells = _counts(counts, H.shape, H.device)
    quartet_patients = []
    for i, j, _, _ in q.detach().cpu().tolist():
        if patients[i] != patients[j] or sections[i] != sections[j]:
            raise ValueError("quadruples must be from the same patient and section")
        quartet_patients.append(patients[i])
    if set(quartet_patients) != set(patients):
        raise ValueError("an input patient has no declared quartet; do not silently exclude patients")
    if quad_weights is None:
        weights = torch.ones(len(q), device=H.device, dtype=torch.float64)
    else:
        weights = _float_tensor(quad_weights, 1, "quad_weights").detach().to(device=H.device, dtype=torch.float64)
        if len(weights) != len(q) or (weights <= 0).any():
            raise ValueError("quad_weights must be positive and match the fixed design")
    i, j, g, k = q.unbind(dim=1)
    four = torch.stack((cells[i, g], cells[i, k], cells[j, g], cells[j, k]), dim=1).reshape(-1, 2, 2)
    result = conditional_quad_nll(quad_log_odds(H, q), four, max_support=max_support,
                                  max_total_support=max_total_support)
    losses, diagnostics = [], {}
    for patient in sorted(set(patients)):
        chosen = torch.tensor([p == patient for p in quartet_patients], dtype=torch.bool, device=H.device)
        denominator = weights[chosen].sum()
        if not torch.isfinite(denominator):
            raise ValueError("nonfinite within-patient weight total")
        loss = (result["nll"][chosen] * (weights[chosen] / denominator)).sum()
        losses.append(loss)
        diagnostics[patient] = {"loss": float(loss.detach().cpu()), "n_quartets": int(chosen.sum()),
                                "n_informative": int(result["informative"][chosen].sum()),
                                "curvature_sum": float(result["curvature"][chosen].sum().detach().cpu())}
    return {"loss": torch.stack(losses).mean(), "per_patient": diagnostics,
            "n_patients": len(losses), "n_zero_information": int((~result["informative"]).sum()),
            "quad_diagnostics": result, "independent_unit": "source_patient_not_quartet"}


def point_poisson_loss(empirical_log_mean, counts, patient_ids):
    """Patient-equal Poisson NLL for the empirical head; not a shift guarantee."""
    log_mean = _float_tensor(empirical_log_mean, 2, "empirical_log_mean")
    patients = _ids(patient_ids, len(log_mean), "patient_ids")
    observed = _counts(counts, log_mean.shape, log_mean.device)
    value = log_mean.to(torch.float64)
    nll = torch.exp(value) - observed * value + torch.lgamma(observed + 1)
    if not torch.isfinite(nll).all():
        raise ValueError("empirical Poisson NLL overflow; do not silently clip predicted means")
    return torch.stack([nll[torch.tensor([p == group for p in patients], device=log_mean.device)].mean()
                        for group in sorted(set(patients))]).mean()


class ConditionalInteractionField(nn.Module):
    """Low-rank compatible field and a row+column empirical reconstruction.

    The architecture is a candidate, not a demonstrated original/effective
    algorithm. Uniform double centering fixes a gauge on declared COMPLETE
    support. It must never be recomputed separately for arbitrary minibatches.
    Prediction contains no counts or patient-specific measured margins.
    The row+column point head does not cover extra component-by-gene gauges
    when the spatial/gene comparison design is disconnected. Connectivity is
    audited outside forward; release only relationships on disconnected designs.
    """
    def __init__(self, feature_dim, context_dim, gene_ids, rank=8, hidden_dim=32):
        super().__init__()
        for value, label in ((feature_dim, "feature_dim"), (context_dim, "context_dim"),
                             (rank, "rank"), (hidden_dim, "hidden_dim")):
            _budget(value, label)
        self.gene_ids = _ids(gene_ids, len(gene_ids), "gene_ids", unique=True)
        if len(self.gene_ids) < 2:
            raise ValueError("at least two genes are required for interactions")
        self.feature_dim, self.context_dim = feature_dim, context_dim
        input_dim = feature_dim + context_dim
        self.relation_adapter = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, rank))
        self.gene_embedding = nn.Parameter(torch.empty(len(self.gene_ids), rank))
        nn.init.normal_(self.gene_embedding, std=.1)
        self.spot_level = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
        self.gene_level = nn.Sequential(nn.Linear(context_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, len(self.gene_ids)))

    def relation_parameters(self):
        return chain(self.relation_adapter.parameters(), (self.gene_embedding,))

    def level_parameters(self):
        return chain(self.spot_level.parameters(), self.gene_level.parameters())

    def forward(self, image_features, image_context, *, support_ids, complete_support):
        if complete_support is not True:
            raise ValueError("complete fixed image support must be declared for this gauge")
        features = _float_tensor(image_features, 2, "image_features")
        context = _float_tensor(image_context, 1, "image_context")
        if features.shape[1] != self.feature_dim or len(context) != self.context_dim or len(features) < 2:
            raise ValueError("feature/context dimensions or spot support do not match the model")
        _ids(support_ids, len(features), "support_ids", unique=True)
        if features.dtype != self.gene_embedding.dtype or context.dtype != features.dtype:
            raise ValueError("feature/context dtype must match model dtype")
        if features.device != self.gene_embedding.device or context.device != features.device:
            raise ValueError("feature/context device must match model device")
        # This module consumes a frozen encoder. Point and relation branches
        # cannot backpropagate through these inputs into a hidden shared encoder.
        features, context = features.detach(), context.detach()
        joined = torch.cat((features, context[None, :].expand(len(features), -1)), dim=1)
        raw = self.relation_adapter(joined) @ self.gene_embedding.T
        gauge = raw - raw.mean(dim=0, keepdim=True) - raw.mean(dim=1, keepdim=True) + raw.mean()
        row = self.spot_level(joined)
        column = self.gene_level(context)[None, :]
        point = gauge.detach() + row + column
        if not all(torch.isfinite(v).all() for v in (raw, gauge, point)):
            raise ValueError("nonfinite field prediction")
        return {"interaction_scores": raw, "conditional_interaction": gauge,
                "empirical_log_mean": point, "spot_level": row, "gene_level": column,
                "support_ids": tuple(support_ids), "gene_ids": self.gene_ids,
                "gauge": "uniform_complete_support_double_centering",
                "point_status": "empirical_row_column_only_connected_design_required_for_point_release",
                "point_release_conditions": {
                    "connected_spatial_and_gene_design_required": True,
                    "connectivity_audited_here": False,
                    "disconnected_design_release": "conditional_relationships_only",
                    "absolute_truth_identified": False}}


def _edges(edges, label):
    edges = _index_array(edges, 2, label)
    seen = set()
    for left, right in edges.detach().cpu().tolist():
        if left == right or tuple(sorted((left, right))) in seen:
            raise ValueError(f"{label} has a self/duplicate/reverse edge")
        seen.add(tuple(sorted((left, right))))
    return edges


def cartesian_quads(spot_edges, gene_edges, *, max_quartets=1_000_000):
    """Fixed Cartesian design, not an RNA-dependent quartet selector."""
    spots, genes = _edges(spot_edges, "spot_edges"), _edges(gene_edges, "gene_edges")
    max_quartets = _budget(max_quartets, "max_quartets")
    if len(spots) * len(genes) > max_quartets:
        raise ValueError("Cartesian quartet count exceeds explicit budget")
    if spots.device != genes.device:
        raise ValueError("edge tensors must use the same device")
    return torch.cat((spots.repeat_interleave(len(genes), dim=0), genes.repeat(len(spots), 1)), dim=1)


def contrast_design_rank(n_spots, n_genes, spot_edges, gene_edges, *, max_entries=2_000_000):
    """Small explicit design rank, NOT count Fisher rank or neural identification."""
    n_spots, n_genes = _budget(n_spots, "n_spots"), _budget(n_genes, "n_genes")
    max_entries = _budget(max_entries, "max_entries")
    q = cartesian_quads(spot_edges, gene_edges)
    if len(q) * n_spots * n_genes > max_entries:
        raise ValueError("explicit contrast matrix exceeds diagnostic budget")
    H = torch.zeros(n_spots, n_genes, dtype=torch.float64, device=q.device)
    _, q = _validated_quads(H, q)
    design = torch.zeros(len(q), n_spots * n_genes, dtype=torch.float64, device=q.device)
    rows = torch.arange(len(q), device=q.device)
    i, j, g, k = q.unbind(dim=1)
    design[rows, i * n_genes + g] = 1
    design[rows, i * n_genes + k] = -1
    design[rows, j * n_genes + g] = -1
    design[rows, j * n_genes + k] = 1
    rank = int(torch.linalg.matrix_rank(design))
    return {"rank": rank, "n_rows": len(q), "n_columns": n_spots * n_genes,
            "nullity": n_spots * n_genes - rank,
            "scope": "unweighted_geometric_design_not_observed_information"}
