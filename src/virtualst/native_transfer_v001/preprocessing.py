"""Fitting-boundary-only panels, fixed H spans, raw-risk anchors and nuisance.

All computations are float64. Each boundary records its own work; externally
supplied ``cost`` dictionaries accumulate calls without changing estimator state.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch

from virtualst.fused_native_v001.contracts import validate_cases
from .context import (CONTEXT_RULE, NORMALIZATION, ContextPack, _context_map,
                      _count, _digest, _h_contract, _identifier, _tensor_record,
                      native_support_vectors)


_STATE_KEYS = ("mbar", "between_basis", "within_basis", "between_scale", "within_scale",
               "between_singular_values", "within_singular_values")
_COST_UNITS = {
    "boundary_calls": "one build_boundary invocation",
    "panel_calls": "one S-only full-assay gene ranking",
    "preprocessing_calls": "one S-only two-branch span fit",
    "preprocessing_svd_calls": "one thin float64 input-matrix SVD, including a zero matrix",
    "support_aggregation_calls": "one H-normalization plus paired COO mass/vector pooling",
    "context_calls": "one make_context inventory selection and mean construction",
}


class _CostLedger(dict):
    """Propagate each executed unit immediately, also when construction fails."""
    def __init__(self, parent):
        super().__init__()
        self.parent = parent

    def __setitem__(self, key, value):
        difference = value - self.get(key, 0)
        super().__setitem__(key, value)
        _count(self.parent, key, difference)


def _gene_ids(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("all_gene_ids must be an explicit gene sequence")
    result = tuple(_identifier(value, "gene_id") for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError("all_gene_ids must be nonempty and unique")
    return result


def _fit_h_cases(cases):
    cases = tuple(cases)
    if not cases:
        raise ValueError("a nonempty fitting boundary is required")
    for case in cases:
        _h_contract(case)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("fitting case_ids must be unique")
    if len({case.patient_id for case in cases}) != len(cases):
        raise ValueError("this slice supports exactly one case per patient")
    anchor = cases[0]
    if any(case.features.shape[1] != anchor.features.shape[1] or
           case.features.device != anchor.features.device or
           case.feature_identity != anchor.feature_identity for case in cases):
        raise ValueError("fitting H must share dimension, device and feature identity")
    return cases


def select_panel(cases, all_gene_ids, *, panel_size=128, cost=None):
    """Return exactly the root panel metadata schema and canonical identity."""
    cases = validate_cases(cases, require_truth=True)
    _fit_h_cases(cases)
    genes = _gene_ids(all_gene_ids)
    if type(panel_size) is not int or panel_size < 1:
        raise ValueError("panel_size must be positive")
    if any(case.targets.shape[1] != len(genes) for case in cases):
        raise ValueError("full permitted assay arrays must align with all_gene_ids")
    _count(cost, "panel_calls")
    scores = {}
    for column, gene in enumerate(genes):
        means = []
        for case in cases:
            observed = case.observed[:, column]
            if not bool(observed.any()):
                break
            values = case.targets[:, column][observed].detach().to(dtype=torch.float64)
            means.append(float(values.mean()))
        if len(means) == len(cases):
            scores[gene] = sum(means) / len(cases)
    chosen = tuple(sorted(scores, key=lambda gene: (-scores[gene], gene))[:panel_size])
    if len(chosen) != panel_size:
        raise ValueError("insufficient training-only common observed genes")
    metadata = {"schema": "virtualst.fusion.fit_panel.v001",
                "training_case_ids": [case.case_id for case in cases],
                "patient_ids": [case.patient_id for case in cases], "gene_ids": list(chosen),
                "rule": "case_equal_observed_native_mean_descending_lexical_ties", "size": panel_size}
    metadata["identity"] = _digest(metadata)
    return chosen, metadata


def _thin_basis(matrix, *, cost):
    _count(cost, "preprocessing_svd_calls")
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    largest = float(singular[0]) if singular.numel() else 0.0
    tolerance = max(matrix.shape) * torch.finfo(torch.float64).eps * largest
    keep = singular > tolerance
    basis = vh[keep].T.contiguous()
    if basis.shape[1]:
        maxima = basis.abs().argmax(dim=0)
        signs = torch.sign(basis[maxima, torch.arange(basis.shape[1], device=basis.device)])
        basis = basis * signs[None, :]
    # A bounded diagnostic band only reports; it never changes retained rank.
    borderline = [] if tolerance == 0 else torch.nonzero(
        (singular >= tolerance / 2) & (singular <= tolerance * 2), as_tuple=False).flatten().tolist()
    report = {"shape": list(matrix.shape), "rank": int(keep.sum()), "tolerance": tolerance,
              "singular_values": singular.tolist(), "borderline_indices": borderline,
              "borderline_rule": "[threshold/2,2*threshold],diagnostic_only",
              "retention_rule": "singular_value_strictly_greater_than_threshold"}
    return basis.detach().clone(), singular.detach().clone(), report


class NativePreprocessor:
    """Owned, detached S-only H preprocessing with strict roundtrip identity."""
    def __init__(self, *, input_dim, feature_identity, context_size, context_seed,
                 case_ids, patient_ids, context_identities, between_report, within_report,
                 state, construction_costs=None):
        self.input_dim, self.feature_identity = input_dim, feature_identity
        self.context_size, self.context_seed = context_size, context_seed
        self.case_ids, self.patient_ids = tuple(case_ids), tuple(patient_ids)
        self.context_identities = tuple(context_identities)
        self.between_report, self.within_report = deepcopy(between_report), deepcopy(within_report)
        self.construction_costs = deepcopy(dict(construction_costs or {}))
        if set(state) != set(_STATE_KEYS):
            raise ValueError("preprocessing state has unknown or missing fields")
        for key in _STATE_KEYS:
            value = state[key]
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float64 or value.requires_grad:
                raise ValueError("preprocessing state must be detached float64 tensors")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("preprocessing state must be finite")
            setattr(self, key, value.detach().clone())
        self._validate()
        self.identity = _digest(self._payload())

    def _validate(self):
        if type(self.input_dim) is not int or self.input_dim < 1:
            raise ValueError("invalid preprocessing input dimension")
        _identifier(self.feature_identity, "feature_identity")
        if type(self.context_size) is not int or self.context_size < 1 or type(self.context_seed) is not int:
            raise ValueError("invalid preprocessing context protocol")
        if not self.case_ids or len(set(self.case_ids)) != len(self.case_ids) or len(self.patient_ids) != len(self.case_ids) or len(set(self.patient_ids)) != len(self.case_ids):
            raise ValueError("invalid unique fitting case/patient ancestry")
        if len(self.context_identities) != len(self.case_ids):
            raise ValueError("missing fitting context identities")
        for value in self.case_ids + self.patient_ids:
            _identifier(value, "fitting ancestor")
        if any(not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in self.context_identities):
            raise ValueError("context identities must be lowercase SHA256 strings")
        if not isinstance(self.construction_costs, dict) or any(key not in _COST_UNITS or type(value) is not int or value < 0 for key, value in self.construction_costs.items()):
            raise ValueError("invalid preprocessing construction counters")
        if self.mbar.shape != (self.input_dim,):
            raise ValueError("invalid mbar shape")
        device = self.mbar.device
        for prefix, rows in (("between", len(self.case_ids)), ("within", len(self.case_ids) * self.context_size)):
            basis, singular = getattr(self, prefix + "_basis"), getattr(self, prefix + "_singular_values")
            scale, report = getattr(self, prefix + "_scale"), getattr(self, prefix + "_report")
            if not isinstance(report, dict) or set(report) != {"shape", "rank", "tolerance", "singular_values", "borderline_indices", "borderline_rule", "retention_rule"}:
                raise ValueError("invalid SVD report schema")
            if basis.ndim != 2 or basis.shape[0] != self.input_dim or singular.shape != (min(rows, self.input_dim),):
                raise ValueError("invalid preprocessing basis/singular-value shape")
            if scale.shape != () or basis.device != device or scale.device != device or singular.device != device:
                raise ValueError("preprocessing state must share device and use scalar scales")
            if bool((singular < 0).any()) or (singular.numel() > 1 and bool((singular[:-1] < singular[1:]).any())):
                raise ValueError("singular values must be nonnegative descending")
            tolerance = max(rows, self.input_dim) * torch.finfo(torch.float64).eps * float(singular[0])
            rank = int((singular > tolerance).sum())
            if basis.shape[1] != rank or report["rank"] != rank or report["tolerance"] != tolerance:
                raise ValueError("rank must retain every strictly nonnull declared SVD direction")
            if report["shape"] != [rows, self.input_dim] or report["singular_values"] != singular.tolist():
                raise ValueError("SVD report and state differ")
            borderline = [] if tolerance == 0 else torch.nonzero(
                (singular >= tolerance / 2) & (singular <= tolerance * 2), as_tuple=False).flatten().tolist()
            if report["borderline_indices"] != borderline or report["borderline_rule"] != "[threshold/2,2*threshold],diagnostic_only" or report["retention_rule"] != "singular_value_strictly_greater_than_threshold":
                raise ValueError("invalid fixed SVD retention/borderline protocol")
            if (rank == 0 and float(scale) != 0.0) or (rank > 0 and float(scale) <= 0.0):
                raise ValueError("nonempty branches need positive RMS; empty branches use zero")
            if rank:
                gram = basis.T @ basis
                if not torch.allclose(gram, torch.eye(rank, dtype=torch.float64, device=device), rtol=1e-10, atol=1e-10):
                    raise ValueError("preprocessing basis must be orthonormal")
                indices = basis.abs().argmax(dim=0)
                if bool((basis[indices, torch.arange(rank, device=device)] <= 0).any()):
                    raise ValueError("preprocessing basis signs are not canonical")

    @property
    def feature_count(self):
        return 1 + self.between_basis.shape[1] + self.within_basis.shape[1]

    def _payload(self):
        return {"schema": "virtualst.native_transfer.preprocessing.v001", "input_dim": self.input_dim,
                "feature_identity": self.feature_identity, "dtype": "float64",
                "context_size": self.context_size, "context_seed": self.context_seed,
                "context_rule": CONTEXT_RULE, "normalization": NORMALIZATION,
                "case_ids": list(self.case_ids), "patient_ids": list(self.patient_ids),
                "context_identities": list(self.context_identities),
                "between": deepcopy(self.between_report), "within": deepcopy(self.within_report),
                "arrays": {key: _tensor_record(getattr(self, key)) for key in _STATE_KEYS},
                "construction_costs": deepcopy(self.construction_costs)}

    def metadata(self):
        payload = self._payload()
        if _digest(payload) != self.identity:
            raise ValueError("preprocessor content changed after fitting/loading")
        return dict(payload, identity=self.identity)

    def state_dict(self):
        self.metadata()
        return {key: getattr(self, key).detach().clone() for key in _STATE_KEYS}

    @classmethod
    def from_state(cls, metadata, state):
        if not isinstance(metadata, dict):
            raise ValueError("preprocessing metadata must be a JSON object")
        metadata = deepcopy(metadata)
        expected_keys = {"schema", "input_dim", "feature_identity", "dtype", "context_size", "context_seed",
                         "context_rule", "normalization", "case_ids", "patient_ids", "context_identities",
                         "between", "within", "arrays", "construction_costs", "identity"}
        if set(metadata) != expected_keys or metadata["schema"] != "virtualst.native_transfer.preprocessing.v001":
            raise ValueError("invalid preprocessing metadata schema/fields")
        identity = metadata.pop("identity")
        if _digest(metadata) != identity or metadata["dtype"] != "float64" or metadata["context_rule"] != CONTEXT_RULE or metadata["normalization"] != NORMALIZATION:
            raise ValueError("preprocessing metadata identity or protocol mismatch")
        if set(state) != set(_STATE_KEYS) or set(metadata["arrays"]) != set(_STATE_KEYS):
            raise ValueError("preprocessing state keys mismatch")
        for key in _STATE_KEYS:
            if not isinstance(state[key], torch.Tensor) or state[key].dtype != torch.float64 or state[key].requires_grad:
                raise ValueError("preprocessing load requires detached float64 state")
            if _tensor_record(state[key]) != metadata["arrays"][key]:
                raise ValueError("preprocessing array identity mismatch")
        result = cls(input_dim=metadata["input_dim"], feature_identity=metadata["feature_identity"],
                     context_size=metadata["context_size"], context_seed=metadata["context_seed"],
                     case_ids=metadata["case_ids"], patient_ids=metadata["patient_ids"],
                     context_identities=metadata["context_identities"], between_report=metadata["between"],
                     within_report=metadata["within"], state=state, construction_costs=metadata["construction_costs"])
        if result.identity != identity:
            raise ValueError("preprocessing roundtrip identity mismatch")
        return result

    def query_components(self, case, context, *, cost=None):
        self.metadata()
        if not isinstance(context, ContextPack):
            raise ValueError("prediction requires an explicit fixed ContextPack")
        if case.features.shape[1] != self.input_dim or case.feature_identity != self.feature_identity:
            raise ValueError("query H is outside the saved feature basis")
        if (context.context_size, context.seed) != (self.context_size, self.context_seed):
            raise ValueError("query context protocol differs from fitting protocol")
        vectors, mass = native_support_vectors(case, cost=cost)
        context.validate_query(case, vectors, mass)
        device = mass.device
        mean = context.mean.to(device=device)
        between = (mean - self.mbar.to(device)) @ self.between_basis.to(device)
        within = (vectors - mean) @ self.within_basis.to(device)
        if self.between_basis.shape[1]:
            between = between / self.between_scale.to(device)
        if self.within_basis.shape[1]:
            within = within / self.within_scale.to(device)
        return mass, mass[:, None] * between[None, :], mass[:, None] * within

    def design(self, case, context, beta_between, beta_within, *, cost=None):
        mass, between, within = self.query_components(case, context, cost=cost)
        return _design(mass, between, within, beta_between, beta_within)


def _design(mass, between, within, beta_between, beta_within):
    betas = []
    for value in (beta_between, beta_within):
        value = torch.as_tensor(value, dtype=torch.float64, device=mass.device)
        if value.shape != () or not bool(torch.isfinite(value)) or float(value.detach()) <= 0:
            raise ValueError("branch beta must be a finite positive scalar")
        betas.append(value)
    return torch.cat((mass[:, None], betas[0] * between, betas[1] * within), dim=1)


def fit_preprocessing(cases, contexts, *, cost=None):
    """Fit two complete H spans without reading any RNA field."""
    cases = _fit_h_cases(cases)
    contexts = _context_map(cases, contexts)
    local = _CostLedger(cost)
    _count(local, "preprocessing_calls")
    vectors, means = [], []
    first = contexts[cases[0].case_id]
    if not isinstance(first, ContextPack):
        raise ValueError("fitting requires explicit ContextPacks")
    for case in cases:
        context = contexts[case.case_id]
        if not isinstance(context, ContextPack) or (context.context_size, context.seed) != (first.context_size, first.seed):
            raise ValueError("fitting contexts must share one explicit protocol")
        if case.n_supports != context.context_size:
            raise ValueError("fitting available supports must equal context_size")
        value, mass = native_support_vectors(case, cost=local)
        context.validate_query(case, value, mass)
        if set(case.support_ids) != set(context.support_ids):
            raise ValueError("fitting context must declare exactly the fitting support inventory")
        vectors.append(value)
        means.append(context.mean)
    with torch.no_grad():
        mean_matrix = torch.stack(means)
        mbar = mean_matrix.mean(dim=0)
        between = mean_matrix - mbar
        within = torch.cat([value - mean for value, mean in zip(vectors, means)], dim=0)
        between_basis, between_singular, between_report = _thin_basis(between, cost=local)
        within_basis, within_singular, within_report = _thin_basis(within, cost=local)
        between_scale = (between.square().sum(dim=1).mean()).sqrt() if between_basis.shape[1] else mbar.new_zeros(())
        within_scale = (within.square().sum(dim=1).mean()).sqrt() if within_basis.shape[1] else mbar.new_zeros(())
        state = {"mbar": mbar.detach(), "between_basis": between_basis, "within_basis": within_basis,
                 "between_scale": between_scale.detach(), "within_scale": within_scale.detach(),
                 "between_singular_values": between_singular, "within_singular_values": within_singular}
    result = NativePreprocessor(input_dim=mbar.numel(), feature_identity=cases[0].feature_identity,
                                context_size=first.context_size, context_seed=first.seed,
                                case_ids=[case.case_id for case in cases], patient_ids=[case.patient_id for case in cases],
                                context_identities=[contexts[case.case_id].identity for case in cases],
                                between_report=between_report, within_report=within_report,
                                state=state, construction_costs=local)
    return result


@dataclass
class BoundaryData:
    preprocessor: NativePreprocessor
    gene_ids: tuple[str, ...]
    panel_metadata: dict
    q: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    nuisance: torch.Tensor
    masses: torch.Tensor
    case_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    case_row_slices: dict[str, slice]
    report: dict
    cases: tuple
    _between_features: torch.Tensor
    _within_features: torch.Tensor

    def design(self, beta_between, beta_within):
        return _design(self.masses, self._between_features, self._within_features, beta_between, beta_within)


def build_boundary(cases, all_gene_ids, contexts, *, panel_size=128, cost=None):
    """Construct an S-only panel, H map, raw-risk q and fitting-only nuisance."""
    cases = validate_cases(cases, require_truth=True)
    genes = _gene_ids(all_gene_ids)
    contexts = _context_map(cases, contexts)
    local = _CostLedger(cost)
    _count(local, "boundary_calls")
    chosen, panel = select_panel(cases, genes, panel_size=panel_size, cost=local)
    preprocessor = fit_preprocessing(cases, contexts, cost=local)
    index = torch.tensor([genes.index(gene) for gene in chosen], dtype=torch.int64, device=cases[0].features.device)
    raw, masks, weights, masses, between, within = [], [], [], [], [], []
    slices, observed_counts = {}, {}
    start = 0
    for case in cases:
        target = case.targets.detach().to(dtype=torch.float64).index_select(1, index)
        observed = case.observed.index_select(1, index)
        nobs = int(observed.sum())
        if nobs <= 0:
            raise ValueError("every fitting patient needs selected-panel observations")
        observed_counts[case.case_id] = nobs
        raw.append(torch.where(observed, target, torch.zeros_like(target)))
        masks.append(observed)
        weights.append(observed.to(dtype=torch.float64) * (len(chosen) / (len(cases) * nobs)))
        mass, b, w = preprocessor.query_components(case, contexts[case.case_id], cost=local)
        masses.append(mass)
        between.append(b)
        within.append(w)
        slices[case.case_id] = slice(start, start + case.n_supports)
        start += case.n_supports
    raw, masks, weights, mass = torch.cat(raw), torch.cat(masks), torch.cat(weights), torch.cat(masses)
    numerator = (weights * mass[:, None] * raw).sum(dim=0)
    denominator = (weights * mass[:, None].square()).sum(dim=0)
    if not bool(torch.isfinite(denominator).all()) or bool((denominator <= 0).any()):
        raise ValueError("every panel gene requires a finite positive q denominator")
    q = numerator / denominator
    targets = torch.where(masks, raw - mass[:, None] * q, torch.full_like(raw, float("nan")))
    nuisance = mass.new_zeros((mass.numel(), len(cases)))
    for column, case in enumerate(cases):
        nuisance[slices[case.case_id], column] = mass[slices[case.case_id]]
    inventory = {"schema": "virtualst.native_transfer.full_assay_inventory.v001", "gene_ids": list(genes),
                 "training_case_ids": [case.case_id for case in cases], "array_widths": [case.targets.shape[1] for case in cases],
                 "missing_rule": "NaN/False_only;observed_zero_is_observed"}
    inventory["identity"] = _digest(inventory)
    report = {"schema": "virtualst.native_transfer.boundary.v001", "case_ids": [case.case_id for case in cases],
              "patient_ids": [case.patient_id for case in cases], "gene_ids": list(chosen),
              "panel_identity": panel["identity"], "full_assay_inventory": inventory,
              "preprocessing_identity": preprocessor.identity, "observed_entries_by_case": observed_counts,
              "row_shape": [mass.numel(), preprocessor.feature_count],
              "ranks": {"between": preprocessor.between_basis.shape[1], "within": preprocessor.within_basis.shape[1]},
              "svd": {"between": deepcopy(preprocessor.between_report), "within": deepcopy(preprocessor.within_report)},
              "costs": dict(local), "cost_units": deepcopy(_COST_UNITS)}
    return BoundaryData(preprocessor, chosen, panel, q.detach(), targets.detach(), weights.detach(), nuisance.detach(),
                        mass.detach(), tuple(case.case_id for case in cases), tuple(case.patient_id for case in cases),
                        slices, report, cases, torch.cat(between).detach(), torch.cat(within).detach())
