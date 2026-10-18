"""Fitting-patient-only panel, constant means and molecular grouping.

The patient is the weighting unit even when several cases belong to it.  This
module reads only supplied fitting cases; prediction never refits these objects.
Pair correlation uses float64 tensor sums, followed by deterministic CPU average
linkage.  Its quadratic gene cost is intentional, rather than an approximation
to a different grouping objective.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import heapq
import math

import torch

from .contracts import FittedPreprocessing, NativeTrainingCase


def align_case(case: NativeTrainingCase, preprocessing: FittedPreprocessing):
    """Return owned detached counts/mask in the fitted panel order.

    A fitted gene absent from this case remains missing (NaN/False).  An observed
    zero remains observed, and no case tensor is returned by alias.
    """
    if not isinstance(case, NativeTrainingCase):
        raise TypeError("A NativeTrainingCase is required")
    if not isinstance(preprocessing, FittedPreprocessing):
        raise TypeError("FittedPreprocessing is required")
    case.validate()
    return _align_genes(case, preprocessing.gene_ids)


def _align_genes(case, gene_ids):
    counts = torch.full((case.image.n_supports, len(gene_ids)), float("nan"),
                        dtype=torch.float64, device="cpu")
    observed = torch.zeros_like(counts, dtype=torch.bool)
    source = {gene: index for index, gene in enumerate(case.gene_ids)}
    shared = [(destination, source[gene]) for destination, gene in enumerate(gene_ids)
              if gene in source]
    if shared:
        destination, origin = zip(*shared)
        destination = torch.tensor(destination, dtype=torch.int64)
        origin = torch.tensor(origin, dtype=torch.int64)
        counts[:, destination] = case.counts.detach().index_select(1, origin)
        observed[:, destination] = case.observed.detach().index_select(1, origin)
    return counts, observed


def _safe_values(counts, observed):
    # Never evaluate log/square/products on the missing NaN payload.
    return torch.where(observed, counts, torch.zeros_like(counts))


def _patient_pair_correlations(counts, observed):
    """Pair-centered log1p correlations and the two exact availability flags.

    Complete-mask pairs use centered matrix sums.  Pairs with different masks
    are centered directly on their common rows: subtracting two large moment
    sums can otherwise erase a small, genuine pair variance.  Very small moments
    use the same fallback with rescaled centered vectors to avoid underflow.
    Missing/constant pairs contribute zero.
    """
    mask = observed.to(torch.float64)
    logged = torch.log1p(_safe_values(counts, observed))
    gene_n = mask.sum(0)
    patient_center = logged.sum(0) / gene_n.clamp_min(1)
    centered = torch.where(observed, logged - patient_center,
                           torch.zeros_like(logged))
    joint_n = mask.T @ mask
    joint_sum = centered.T @ mask
    joint_square = centered.square().T @ mask
    denominator_n = joint_n.clamp_min(1)
    covariance = centered.T @ centered - joint_sum * joint_sum.T / denominator_n
    variance = (joint_square - joint_sum.square() / denominator_n).clamp_min(0)
    insufficient = joint_n < 2
    minimum = torch.where(observed, logged, torch.full_like(logged, float("inf"))).amin(0)
    maximum = logged.amax(0)
    variable = maximum > minimum
    both_variable = variable[:, None] & variable[None, :]
    nonpositive_variance = (~insufficient) & (
        ~both_variable | (variance <= 0) | (variance.T <= 0))
    # Different observation sets require a true two-pass common-row center.
    # Full-mask, non-tiny pairs retain the O(NG^2) matrix-product fast path.
    different_masks = (joint_n != gene_n[:, None]) | (joint_n != gene_n[None, :])
    tiny_moment = joint_square < torch.finfo(torch.float64).tiny / torch.finfo(torch.float64).eps
    refine = (~insufficient) & both_variable & (different_masks | tiny_moment | tiny_moment.T)
    available = ~(insufficient | nonpositive_variance | refine)
    result = torch.zeros_like(covariance)
    # Multiplying the variances before sqrt can underflow for valid small counts.
    divisor = torch.sqrt(variance) * torch.sqrt(variance.T)
    result[available] = covariance[available] / divisor[available]
    for left in range(counts.shape[1]):
        right = torch.nonzero(refine[left, left + 1:], as_tuple=False).flatten() + left + 1
        if right.numel() == 0:
            continue
        shared = observed[:, left, None] & observed.index_select(1, right)
        number = shared.sum(0)
        x = logged[:, left, None].expand_as(shared)
        y = logged.index_select(1, right)
        mean_x = torch.where(shared, x, torch.zeros_like(x)).sum(0) / number
        mean_y = torch.where(shared, y, torch.zeros_like(y)).sum(0) / number
        x = torch.where(shared, x - mean_x, torch.zeros_like(x))
        y = torch.where(shared, y - mean_y, torch.zeros_like(y))
        scale_x, scale_y = x.abs().amax(0), y.abs().amax(0)
        valid = (scale_x > 0) & (scale_y > 0)
        x = x / torch.where(scale_x > 0, scale_x, torch.ones_like(scale_x))
        y = y / torch.where(scale_y > 0, scale_y, torch.ones_like(scale_y))
        value = torch.zeros_like(scale_x)
        norm = x.square().sum(0).sqrt() * y.square().sum(0).sqrt()
        value[valid] = (x * y).sum(0)[valid] / norm[valid]
        result[left, right] = value
        result[right, left] = value
        nonpositive_variance[left, right] = ~valid
        nonpositive_variance[right, left] = ~valid
    diagonal = torch.arange(counts.shape[1])
    result[diagonal, diagonal] = variable.to(torch.float64)
    nonpositive_variance[diagonal, diagonal] = (~insufficient[diagonal, diagonal]) & ~variable
    result.clamp_(-1, 1)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite fitting-patient pair correlations")
    return result, insufficient, nonpositive_variance


def _upper_flag_hex(flag):
    """Bit i<j flags, row-major in panel order, least-significant bit first."""
    size = flag.shape[0]
    packed = bytearray((size * (size - 1) // 2 + 7) // 8)
    index = 0
    count = 0
    for row in range(size):
        for value in flag[row, row + 1:].tolist():
            if value:
                packed[index // 8] |= 1 << (index % 8)
                count += 1
            index += 1
    return packed.hex(), count


def _average_linkage(gene_ids, similarity, group_count):
    """Exact average linkage, with lexical member tuples breaking distance ties."""
    size = len(gene_ids)
    members = {index: (gene,) for index, gene in enumerate(gene_ids)}
    active = set(members)
    distances = {}
    heap = []

    def add_pair(left, right, distance):
        key = (min(left, right), max(left, right))
        distances[key] = float(distance)
        if members[right] < members[left]:
            left, right = right, left
        heapq.heappush(heap, (float(distance), members[left], members[right], left, right))

    def distance(left, right):
        return distances[(min(left, right), max(left, right))]

    for left in range(size):
        for right in range(left + 1, size):
            add_pair(left, right, 1.0 - float(similarity[left, right]))
    merges = []
    next_id = size
    while len(active) > group_count:
        while heap:
            value, _, _, left, right = heapq.heappop(heap)
            if left in active and right in active:
                break
        else:  # This cannot occur for a complete finite distance matrix.
            raise RuntimeError("Incomplete average-linkage distance inventory")
        merged = tuple(sorted(members[left] + members[right]))
        members[next_id] = merged
        remaining = sorted(active - {left, right}, key=members.__getitem__)
        for other in remaining:
            average = (len(members[left]) * distance(left, other)
                       + len(members[right]) * distance(right, other)) / len(merged)
            add_pair(next_id, other, average)
        merges.append(dict(left=list(members[left]), right=list(members[right]),
                           distance=value, merged=list(merged)))
        active.difference_update((left, right))
        active.add(next_id)
        next_id += 1
    groups = sorted((members[index] for index in active))
    membership = {gene: group for group, genes in enumerate(groups) for gene in genes}
    return (torch.tensor([membership[gene] for gene in gene_ids], dtype=torch.int64),
            [list(genes) for genes in groups], merges)


def _array_sha(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def fit_preprocessing(cases, *, panel_size: int) -> FittedPreprocessing:
    """Fit the exact panel/scales/grouping inside the supplied patient boundary."""
    if isinstance(panel_size, bool) or not isinstance(panel_size, int) or panel_size <= 0:
        raise ValueError("panel_size must be a positive integer")
    try:
        cases = tuple(cases)
    except TypeError as error:
        raise TypeError("An iterable of fitting NativeTrainingCase objects is required") from error
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting NativeTrainingCase objects required")
    for case in cases:
        case.validate()
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Fitting case IDs must be unique, including within a patient")
    cases = tuple(sorted(cases, key=lambda case: case.case_id))
    recipe = cases[0].image.input_recipe_id
    geometry_names = cases[0].image.geometry_feature_names
    if any(case.image.input_recipe_id != recipe
           or case.image.geometry_feature_names != geometry_names for case in cases):
        raise ValueError("All fitting cases must share input recipe and geometry feature order")

    by_patient = defaultdict(list)
    for case in cases:
        by_patient[case.patient_id].append(case)
    patient_ids = tuple(sorted(by_patient))
    union = tuple(sorted({gene for case in cases for gene in case.gene_ids}))
    patient_union = {}
    patient_means = []
    eligible = torch.ones(len(union), dtype=torch.bool)
    for patient in patient_ids:
        aligned = [_align_genes(case, union) for case in by_patient[patient]]
        counts = torch.cat([value[0] for value in aligned], dim=0)
        observed = torch.cat([value[1] for value in aligned], dim=0)
        number = observed.sum(0)
        raw_mean = (_safe_values(counts, observed) / number.clamp_min(1)).sum(0)
        if not bool(torch.isfinite(raw_mean).all()):
            raise ValueError("Nonfinite patient raw means; fitting count magnitude is unsupported")
        eligible &= number > 0
        patient_means.append(raw_mean)
        patient_union[patient] = (counts, observed)
    rank_means = (torch.stack(patient_means) / len(patient_ids)).sum(0)
    ranking = sorted((index for index in range(len(union)) if bool(eligible[index])),
                     key=lambda index: (-float(rank_means[index]), union[index]))
    if len(ranking) < panel_size:
        raise ValueError(f"panel_size={panel_size} exceeds {len(ranking)} genes observed in every fitting patient")
    selected = ranking[:panel_size]
    gene_ids = tuple(union[index] for index in selected)
    panel_index = torch.tensor(selected, dtype=torch.int64)
    weighted_sum = torch.zeros(panel_size, dtype=torch.float64)
    weight_sum = torch.zeros_like(weighted_sum)
    global_second_moment = 0.0
    average_similarity = torch.zeros((panel_size, panel_size), dtype=torch.float64)
    patient_statistics = []
    pair_flags = []
    for patient in patient_ids:
        union_counts, union_observed = patient_union[patient]
        counts = union_counts.index_select(1, panel_index)
        observed = union_observed.index_select(1, panel_index)
        values = _safe_values(counts, observed)
        observed_entries = int(observed.sum())
        number_by_gene = observed.sum(0)
        # Eligibility guarantees a positive observed-entry denominator for every
        # patient and every selected gene; all that patient's cases share it.
        weighted_sum += (values / observed_entries).sum(0)
        weight_sum += number_by_gene.to(torch.float64) / observed_entries
        # Scale before squaring/summing: the final patient-equal moment may be
        # representable even when an unnormalized square sum is not.
        scaled = values / math.sqrt(observed_entries) / math.sqrt(len(patient_ids))
        global_second_moment += float(scaled.square().sum())
        similarity, insufficient, nonpositive = _patient_pair_correlations(counts, observed)
        average_similarity += similarity / len(patient_ids)
        insufficient_hex, insufficient_count = _upper_flag_hex(insufficient)
        nonpositive_hex, nonpositive_count = _upper_flag_hex(nonpositive)
        pair_flags.append(dict(patient_id=patient,
            insufficient_joint_rows_hex=insufficient_hex,
            nonpositive_variance_hex=nonpositive_hex,
            insufficient_joint_rows_pairs=insufficient_count,
            nonpositive_variance_pairs=nonpositive_count,
            available_pairs=panel_size * (panel_size - 1) // 2
                            - insufficient_count - nonpositive_count))
        patient_statistics.append(dict(patient_id=patient,
            case_ids=[case.case_id for case in by_patient[patient]],
            supports=int(counts.shape[0]), observed_entries_panel=observed_entries,
            observed_entries_by_gene=number_by_gene.tolist(),
            original_entry_weight=1.0 / observed_entries))
    initial_means = weighted_sum / weight_sum
    scales = initial_means.clamp_min(1)
    if (not bool(torch.isfinite(initial_means).all()) or not math.isfinite(global_second_moment)):
        raise ValueError("Nonfinite fitted moments; fitting count magnitude is unsupported")
    group_count = math.isqrt(panel_size - 1) + 1
    group_index, groups, merges = _average_linkage(gene_ids, average_similarity, group_count)
    training_cases = []
    for case in cases:
        panel_observed = _align_genes(case, gene_ids)[1]
        training_cases.append(dict(case_id=case.case_id, patient_id=case.patient_id,
            support_ids=list(case.image.support_ids), gene_ids=list(case.gene_ids),
            supports=case.image.n_supports,
            observed_entries_assay=int(case.observed.sum()),
            observed_entries_panel=int(panel_observed.sum()),
            counts_sha256=_array_sha(case.counts), observed_sha256=_array_sha(case.observed)))
    metadata = dict(
        schema="virtualst.native_query_preprocessing.v001", fitting_boundary="supplied_fitting_patients_only",
        gene_ids=list(gene_ids), input_recipe_id=recipe,
        geometry_feature_names=list(geometry_names),
        training_case_ids=[case.case_id for case in cases],
        training_patient_ids=list(patient_ids), patient_ids=list(patient_ids),
        training_cases=training_cases, patient_statistics=patient_statistics,
        panel_provenance=dict(requested_size=panel_size, union_gene_ids=list(union),
            eligibility="at_least_one_observed_entry_in_every_fitting_patient",
            ranking_method="descending_patient_equal_per_gene_raw_mean_then_lexical_gene_id",
            ranking=[dict(gene_id=union[index], patient_equal_raw_mean=float(rank_means[index]),
                          selected=position < panel_size) for position, index in enumerate(ranking)]),
        constant_mean=dict(objective="patient_equal_observed_selected_panel_raw_squared_error",
            patient_entry_weight="1/n_obs_patient_over_all_selected_panel_entries_and_cases",
            per_gene_weight_denominator=weight_sum.tolist()),
        global_scale=dict(method="max(1,patient_equal_observed_selected_panel_mean_Y_squared)",
                          unbounded_second_moment=global_second_moment),
        grouping=dict(method="exact_average_linkage_patient_equal_joint_pair_centered_log1p_correlation",
            patient_denominator=len(patient_ids), minimum_joint_rows=2,
            invalid_pair_contribution=0, distance="1-patient_equal_mean_correlation",
            tie_break="lexical_sorted_gene_id_member_tuples",
            group_order="lexical_sorted_gene_id_member_tuples", group_count=group_count,
            groups=groups, merges=merges,
            pair_flag_encoding="upper_triangle_i_lt_j_in_panel_order_row_major_lsb_first_hex",
            pair_flags=pair_flags,
            average_similarity_sha256=_array_sha(average_similarity),
            cost=dict(patients=len(patient_ids), cases=len(cases),
                supports=sum(case.image.n_supports for case in cases),
                union_genes=len(union), panel_genes=panel_size,
                gene_pairs=panel_size * (panel_size - 1) // 2,
                pair_tensor_time="O(sum_patient_supports*panel_genes^2)",
                linkage_time="O(panel_genes^2*log(panel_genes))",
                storage="O(sum_patient_supports*union_genes+panel_genes^2)",
                measured_runtime_seconds=None)))
    return FittedPreprocessing(gene_ids=gene_ids, group_index=group_index,
        scales=scales, initial_means=initial_means,
        global_scale_squared=max(1.0, global_second_moment), metadata=metadata)
