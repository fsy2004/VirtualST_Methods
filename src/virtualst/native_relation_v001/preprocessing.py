"""Patient-equal fitted panel and scales, with no fitted molecular grouping.

The immutable native-query implementation is credited for the panel ranking,
constant-risk minimizer, scale and safe alignment contracts.  Singleton group
indices only satisfy its existing FittedPreprocessing storage schema.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import math

import torch

from ..native_query_v001.contracts import FittedPreprocessing, NativeTrainingCase
from ..native_query_v001.encoder import _digest as _input_digest
from ..native_query_v001.preprocessing import align_case


def _align_genes(case, gene_ids):
    """Owned fixed-assay values; an absent fitted gene stays NaN/False."""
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
    return torch.where(observed, counts, torch.zeros_like(counts))


def _array_sha(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def fit_preprocessing(cases, *, panel_size: int) -> FittedPreprocessing:
    """Fit panel/q/globalY2 on supplied patients, without correlation/grouping."""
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
    patient_statistics = []
    for patient in patient_ids:
        union_counts, union_observed = patient_union[patient]
        counts = union_counts.index_select(1, panel_index)
        observed = union_observed.index_select(1, panel_index)
        values = _safe_values(counts, observed)
        observed_entries = int(observed.sum())
        number_by_gene = observed.sum(0)
        weighted_sum += (values / observed_entries).sum(0)
        weight_sum += number_by_gene.to(torch.float64) / observed_entries
        scaled = values / math.sqrt(observed_entries) / math.sqrt(len(patient_ids))
        global_second_moment += float(scaled.square().sum())
        patient_statistics.append(dict(patient_id=patient,
            case_ids=[case.case_id for case in by_patient[patient]],
            supports=int(counts.shape[0]), observed_entries_panel=observed_entries,
            observed_entries_by_gene=number_by_gene.tolist(),
            original_entry_weight=1.0 / observed_entries))
    initial_means = weighted_sum / weight_sum
    scales = initial_means.clamp_min(1)
    if not bool(torch.isfinite(initial_means).all()) or not math.isfinite(global_second_moment):
        raise ValueError("Nonfinite fitted moments; fitting count magnitude is unsupported")
    training_cases = []
    for case in cases:
        panel_observed = _align_genes(case, gene_ids)[1]
        training_cases.append(dict(case_id=case.case_id, patient_id=case.patient_id,
            support_ids=list(case.image.support_ids), gene_ids=list(case.gene_ids),
            supports=case.image.n_supports,
            observed_entries_assay=int(case.observed.sum()),
            observed_entries_panel=int(panel_observed.sum()),
            image_sha256={name: _input_digest(getattr(case.image, name)) for name in
                ("local_views", "context_views", "native_weights", "token_positions", "geometry")},
            counts_sha256=_array_sha(case.counts), observed_sha256=_array_sha(case.observed)))
    metadata = dict(
        schema="virtualst.native_relation_preprocessing.v001",
        fitting_boundary="supplied_fitting_patients_only", gene_ids=list(gene_ids),
        input_recipe_id=recipe, geometry_feature_names=list(geometry_names),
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
        grouping="not_fitted_not_used",
        compatibility_group_index="singleton_arange_only_not_a_model_input",
        credited_preprocessing="virtualst.native_query_v001.preprocessing.panel_q_globalY2")
    return FittedPreprocessing(gene_ids=gene_ids,
        group_index=torch.arange(panel_size, dtype=torch.int64), scales=scales,
        initial_means=initial_means,
        global_scale_squared=max(1.0, global_second_moment), metadata=metadata)
