"""Pure six-gene native-query contracts; no files, fitting or RNA normalization.

The provided native catalogue is part of the estimand. The paper documents RNA
quality control, while this exact provided catalogue's QC ancestry is unresolved.
An RNA-blind feature producer does not resolve that separate provenance question.
Cardinal topology uses exact original integer x/y, never adjusted or pixel
coordinates. All geometry is built before count coverage or values are supplied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ..direct_query.query import (BaseCoefficient, DirectedKernelTerm, FixedQuery,
                                 NativeField, QueryResult, SparseLinearForm,
                                 corrected_count_query)


A_GENES = ("CXCL9", "CXCL10")
B_GENES = ("CD3D", "CD3E", "CD8A", "CD8B")
SIX_GENE_IDS = A_GENES + B_GENES
NATIVE_ASSAY = "HER2ST_original_array_provided_catalogue_counts"
FIT_CASE_IDS = ("B1", "C1", "D1")
EVAL_CASE_IDS = ("E1", "F1", "G2", "H1")
ALL_CASE_IDS = ("A1",) + FIT_CASE_IDS + EVAL_CASE_IDS
_STEPS = ((-1, 0), (0, -1), (0, 1), (1, 0))
_CENTER_RULE = "native-cardinal-center-A2-to-neighbor-B4-unit-v001"
_TILE_RULE = "native-cardinal-tile-A2-to-B4-both-directions-unit-v001"


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be an exact nonempty trimmed string")
    return value


def _ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an ID sequence")
    result = tuple(_text(value, name) for value in values)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must be unique")
    return result


def _provenance(values):
    if not isinstance(values, Mapping):
        raise ValueError("provenance must be a string mapping")
    result = dict(values)
    for key, value in result.items():
        _text(key, "provenance key")
        _text(value, "provenance value")
    return MappingProxyType(result)


def _readonly(values):
    array = np.ascontiguousarray(values)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, eq=False)
class PilotImageCase:
    case_id: str
    source_group: str
    support_ids: Sequence[str]
    native_grid_xy: np.ndarray
    embeddings: np.ndarray
    input_identity: str
    image_producer_identity: str
    provenance: Mapping[str, str] = field(default_factory=dict)
    rna_blind: bool = True

    def __post_init__(self):
        for name in ("case_id", "source_group", "input_identity", "image_producer_identity"):
            _text(getattr(self, name), name)
        supports = _ids(self.support_ids, "native support IDs")
        if not supports:
            raise ValueError("image case must contain native supports")
        grid = np.asarray(self.native_grid_xy)
        if grid.shape != (len(supports), 2) or grid.dtype.kind not in "iu":
            raise ValueError("native_grid_xy must have exact integer dtype and shape (N,2)")
        if np.any(grid > np.iinfo(np.int64).max):
            raise ValueError("native grid exceeds int64 range")
        grid = np.array(grid, dtype=np.int64, copy=True)
        coordinates = tuple((int(x), int(y)) for x, y in grid)
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("native grid coordinates must be unique")
        if any(name != f"{x}x{y}" for name, (x, y) in zip(supports, coordinates)):
            raise ValueError("native IDs must exactly match original integer x/y coordinates")
        if np.iscomplexobj(self.embeddings):
            raise ValueError("H embeddings must be real")
        embeddings = np.array(self.embeddings, dtype=np.float64, copy=True)
        if (embeddings.ndim != 2 or embeddings.shape[0] != len(supports)
                or embeddings.shape[1] == 0 or not np.all(np.isfinite(embeddings))):
            raise ValueError("H embeddings must be a finite nonempty N-by-D matrix")
        if self.rna_blind is not True:
            raise ValueError("image producer must explicitly attest RNA-blind feature extraction")
        object.__setattr__(self, "support_ids", supports)
        object.__setattr__(self, "native_grid_xy", _readonly(grid))
        object.__setattr__(self, "embeddings", _readonly(embeddings))
        provenance = dict(_provenance(self.provenance))
        provenance["provided_catalogue_QC_ancestry"] = "UNRESOLVED"
        object.__setattr__(self, "provenance", _provenance(provenance))

    @property
    def geometry_fingerprint(self):
        rows = sorted((name, int(x), int(y)) for name, (x, y)
                      in zip(self.support_ids, self.native_grid_xy))
        return _fingerprint({"case": self.case_id, "source": self.source_group,
                             "original_integer_grid": rows})

    @property
    def fingerprint(self):
        # Artifact/producer identities bind the actual feature values; no target
        # values are accepted or silently used to define this identity.
        return _fingerprint({"geometry": self.geometry_fingerprint,
                             "input": self.input_identity,
                             "producer": self.image_producer_identity,
                             "provenance": dict(self.provenance), "RNA_blind": True})


@dataclass(frozen=True)
class CountCoverage:
    """Header/count-row-presence metadata, with no count magnitudes or H values."""
    case_id: str
    source_group: str
    support_ids: Sequence[str]
    gene_ids: Sequence[str]
    input_identity: str
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("case_id", "source_group", "input_identity"):
            _text(getattr(self, name), name)
        supports = _ids(self.support_ids, "count-row IDs")
        genes = _ids(self.gene_ids, "gene header IDs")
        if not set(genes).issubset(SIX_GENE_IDS):
            raise ValueError("coverage accepts only the unchanged six gene IDs")
        object.__setattr__(self, "support_ids", supports)
        object.__setattr__(self, "gene_ids", genes)
        object.__setattr__(self, "provenance", _provenance(self.provenance))

    @property
    def fingerprint(self):
        return _fingerprint({"case": self.case_id, "source": self.source_group,
                             "support_ids": sorted(self.support_ids),
                             "gene_ids": sorted(self.gene_ids),
                             "input": self.input_identity,
                             "provenance": dict(self.provenance)})


@dataclass(frozen=True, eq=False)
class SixGeneCounts:
    """Only observed raw native integer counts and genuine masks; no H inputs.

    Missing rows/headers are not zero. Masked cells may contain NaN. Observed
    invalid counts fail validation rather than creating an outcome-selected mask.
    Unit exposure is fixed: no library total or normalization parameter exists.
    """
    case_id: str
    source_group: str
    support_ids: Sequence[str]
    gene_ids: Sequence[str]
    counts: np.ndarray
    observed: np.ndarray
    input_identity: str
    provenance: Mapping[str, str] = field(default_factory=dict)
    assay: str = NATIVE_ASSAY

    def __post_init__(self):
        coverage = CountCoverage(self.case_id, self.source_group, self.support_ids,
                                 self.gene_ids, self.input_identity, self.provenance)
        if self.assay != NATIVE_ASSAY:
            raise ValueError("six-gene pilot requires the declared original-ST count assay")
        if np.iscomplexobj(self.counts):
            raise ValueError("counts must be real")
        counts = np.array(self.counts, dtype=np.float64, copy=True)
        observed = np.asarray(self.observed)
        if counts.shape != (len(coverage.support_ids), len(coverage.gene_ids)):
            raise ValueError("count shape must match exact row/gene IDs")
        if observed.dtype.kind != "b" or observed.shape != counts.shape:
            raise ValueError("observed must be a matching boolean count mask")
        selected = counts[observed]
        if (not np.all(np.isfinite(selected)) or np.any(selected < 0)
                or np.any(selected > 2 ** 53) or np.any(selected != np.floor(selected))):
            raise ValueError("observed native counts must be finite exact nonnegative integers")
        object.__setattr__(self, "support_ids", coverage.support_ids)
        object.__setattr__(self, "gene_ids", coverage.gene_ids)
        object.__setattr__(self, "counts", _readonly(counts))
        object.__setattr__(self, "observed", _readonly(np.array(observed, dtype=bool, copy=True)))
        object.__setattr__(self, "provenance", coverage.provenance)

    @property
    def coverage(self):
        return CountCoverage(self.case_id, self.source_group, self.support_ids,
                             self.gene_ids, self.input_identity, self.provenance)

    def aligned(self, support_ids: Sequence[str]) -> NativeField:
        supports = _ids(support_ids, "requested native support IDs")
        values = np.full((len(supports), 6), np.nan)
        observed = np.zeros(values.shape, dtype=bool)
        rows = {name: i for i, name in enumerate(self.support_ids)}
        genes = {name: j for j, name in enumerate(self.gene_ids)}
        for i, name in enumerate(supports):
            if name not in rows:
                continue
            for j, gene in enumerate(SIX_GENE_IDS):
                if gene in genes:
                    values[i, j] = self.counts[rows[name], genes[gene]]
                    observed[i, j] = self.observed[rows[name], genes[gene]]
        return NativeField(values, observed, supports, SIX_GENE_IDS, self.input_identity,
                           {**dict(self.provenance), "case_id": self.case_id,
                            "source_group": self.source_group, "assay": self.assay,
                            "exposure": "unit1"})

    def program_totals(self, support_ids: Sequence[str]):
        native = self.aligned(support_ids)
        complete = np.all(native.observed, axis=1)
        totals = np.full((len(native.support_ids), 2), np.nan)
        totals[complete, 0] = native.values[complete, :2].sum(axis=1)
        totals[complete, 1] = native.values[complete, 2:].sum(axis=1)
        return _readonly(totals), _readonly(complete)


@dataclass(frozen=True, eq=False)
class CenterQuery:
    center_id: str
    center_index: int
    original_neighbor_ids: tuple[str, ...]
    neighbor_indices: tuple[int, ...]
    directed_edges: np.ndarray
    query: FixedQuery

    @property
    def degree(self):
        return len(self.original_neighbor_ids)

    @property
    def query_id(self):
        return self.query.query_id


@dataclass(frozen=True, eq=False)
class TileQuery:
    tile_key: tuple[int, int]
    native_indices: tuple[int, ...]
    directed_edges: np.ndarray
    query: FixedQuery

    @property
    def query_id(self):
        return self.query.query_id


@dataclass(frozen=True, eq=False)
class PilotQueryPlan:
    case_id: str
    source_group: str
    support_ids: tuple[str, ...]
    queries: tuple[CenterQuery | TileQuery, ...]
    query_contract_id: str
    query_kind: str
    geometry_fingerprint: str
    image_input_identity: str
    image_producer_identity: str
    input_ancestry: Mapping[str, str]
    tile_width: int | None = None
    tile_origin: tuple[int, int] | None = None

    @property
    def query_ids(self):
        return tuple(unit.query.query_id for unit in self.queries)

    @property
    def query_fingerprints(self):
        return tuple(unit.query.fingerprint for unit in self.queries)

    @property
    def fingerprint(self):
        return _fingerprint({"case": self.case_id, "source": self.source_group,
                             "rule": self.query_contract_id, "kind": self.query_kind,
                             "geometry": self.geometry_fingerprint,
                             "image_input": self.image_input_identity,
                             "image_producer": self.image_producer_identity,
                             "queries": self.query_fingerprints,
                             "tile_width": self.tile_width, "tile_origin": self.tile_origin,
                             "input_ancestry": dict(self.input_ancestry)})


def _fixed_query(case, instance_id, edges, rule):
    left = sorted({int(i) for i, _ in edges}, key=lambda i: case.support_ids[i])
    right = sorted({int(j) for _, j in edges}, key=lambda i: case.support_ids[i])
    forms = tuple(SparseLinearForm(f"A@{case.support_ids[i]}", tuple(
        BaseCoefficient(case.support_ids[i], gene, 1.) for gene in A_GENES)) for i in left)
    forms += tuple(SparseLinearForm(f"B@{case.support_ids[j]}", tuple(
        BaseCoefficient(case.support_ids[j], gene, 1.) for gene in B_GENES)) for j in right)
    kernel = tuple(DirectedKernelTerm(f"A@{case.support_ids[i]}",
                                     f"B@{case.support_ids[j]}", 1.) for i, j in edges)
    return FixedQuery(instance_id, forms, kernel, rule, rule, "image_geometry",
                       {**dict(case.provenance), "case_id": case.case_id,
                        "source_group": case.source_group,
                        "H_input": case.input_identity,
                        "H_producer": case.image_producer_identity,
                        "geometry": case.geometry_fingerprint,
                        "catalogue": "conditional_on_provided_native_support",
                        "provided_catalogue_QC_ancestry": "UNRESOLVED"})


def _plan(case, units, rule, kind, width=None, origin=None):
    return PilotQueryPlan(case.case_id, case.source_group, case.support_ids, tuple(units),
                          rule, kind, case.geometry_fingerprint, case.input_identity,
                          case.image_producer_identity, case.provenance, width, origin)


def build_cardinal_queries(case: PilotImageCase) -> PilotQueryPlan:
    """Alternate local helper: A_i times original-cardinal-neighbor mean B."""
    if not isinstance(case, PilotImageCase):
        raise TypeError("case must be PilotImageCase")
    index = {tuple(map(int, xy)): i for i, xy in enumerate(case.native_grid_xy)}
    units = []
    for i, (x, y) in enumerate(case.native_grid_xy):
        neighbors = [index[(int(x) + dx, int(y) + dy)] for dx, dy in _STEPS
                     if (int(x) + dx, int(y) + dy) in index]
        neighbors.sort(key=lambda j: case.support_ids[j])
        edges = _readonly(np.array([(i, j) for j in neighbors], dtype=np.int64).reshape(-1, 2))
        definition = _fixed_query(case, f"{case.case_id}:center:{case.support_ids[i]}",
                                  edges, _CENTER_RULE)
        units.append(CenterQuery(case.support_ids[i], i,
                                 tuple(case.support_ids[j] for j in neighbors),
                                 tuple(neighbors), edges, definition))
    return _plan(case, units, _CENTER_RULE, "center_original_cardinal")


def build_tile_queries(case: PilotImageCase, *, tile_width: int = 4,
                       tile_origin: tuple[int, int]) -> PilotQueryPlan:
    """Primary fixed tile bank, all occupied tiles and both internal directions.

    tile_origin is mandatory and is a declared computational bin anchor. It is
    not inferred from a case minimum or advertised as a physical origin. Empty
    internal-edge tiles remain in the bank with unavailable query labels.
    """
    if not isinstance(case, PilotImageCase):
        raise TypeError("case must be PilotImageCase")
    if isinstance(tile_width, bool) or not isinstance(tile_width, Integral) or tile_width <= 0:
        raise ValueError("tile width must be a positive integer")
    if (not isinstance(tile_origin, tuple) or len(tile_origin) != 2
            or any(isinstance(v, bool) or not isinstance(v, Integral) for v in tile_origin)):
        raise ValueError("tile_origin must be an explicit pair of integers")
    width = int(tile_width)
    origin = tuple(map(int, tile_origin))
    coordinates = tuple(tuple(map(int, xy)) for xy in case.native_grid_xy)
    index = {xy: i for i, xy in enumerate(coordinates)}
    tile_of = lambda xy: ((xy[0] - origin[0]) // width, (xy[1] - origin[1]) // width)
    tiles = {}
    for i, xy in enumerate(coordinates):
        tiles.setdefault(tile_of(xy), []).append(i)
    rule = f"{_TILE_RULE}:width={width}:origin={origin[0]},{origin[1]}"
    units = []
    for key, members in sorted(tiles.items()):
        edges = []
        for i in members:
            x, y = coordinates[i]
            for dx, dy in _STEPS:
                j = index.get((x + dx, y + dy))
                if j is not None and tile_of(coordinates[j]) == key:
                    edges.append((i, j))
        edges.sort(key=lambda pair: (case.support_ids[pair[0]], case.support_ids[pair[1]]))
        edges = _readonly(np.array(edges, dtype=np.int64).reshape(-1, 2))
        definition = _fixed_query(case, f"{case.case_id}:tile:{key[0]},{key[1]}", edges, rule)
        units.append(TileQuery(key, tuple(members), edges, definition))
    return _plan(case, units, rule, "tile_internal_cardinal", width, origin)


@dataclass(frozen=True, eq=False)
class QueryEligibility:
    case_id: str
    source_group: str
    plan_fingerprint: str
    coverage_fingerprint: str
    query_ids: tuple[str, ...]
    available: np.ndarray
    reasons: tuple[str | None, ...]

    @property
    def eligible_query_ids(self):
        return tuple(name for name, flag in zip(self.query_ids, self.available) if flag)

    @property
    def fingerprint(self):
        return _fingerprint({"plan": self.plan_fingerprint, "coverage": self.coverage_fingerprint,
                             "query_ids": self.query_ids, "available": self.available.tolist(),
                             "reasons": self.reasons})


def metadata_query_eligibility(plan: PilotQueryPlan, coverage: CountCoverage) -> QueryEligibility:
    """Declare the complete query population from IDs/headers only, before Y."""
    if plan.case_id != coverage.case_id or plan.source_group != coverage.source_group:
        raise ValueError("coverage must have the plan's exact case/source identity")
    missing_headers = set(SIX_GENE_IDS) - set(coverage.gene_ids)
    present = set(coverage.support_ids)
    reasons = []
    for unit in plan.queries:
        required = {plan.support_ids[int(i)] for edge in unit.directed_edges for i in edge}
        reason = ("missing_required_gene_headers" if missing_headers
                  else "no_internal_cardinal_edges" if not len(unit.directed_edges)
                       and plan.query_kind == "tile_internal_cardinal"
                  else "no_original_cardinal_neighbors" if not len(unit.directed_edges)
                  else "missing_count_rows_fixed_support" if required - present else None)
        reasons.append(reason)
    return QueryEligibility(plan.case_id, plan.source_group, plan.fingerprint,
                            coverage.fingerprint, plan.query_ids,
                            _readonly(np.array([r is None for r in reasons], dtype=bool)),
                            tuple(reasons))


@dataclass(frozen=True, eq=False)
class PilotQueryLabels:
    case_id: str
    plan_fingerprint: str
    eligibility_fingerprint: str
    query_ids: tuple[str, ...]
    values: np.ndarray
    available: np.ndarray
    reasons: tuple[str | None, ...]
    results: tuple[QueryResult | None, ...]
    unexpected_unavailable_query_ids: tuple[str, ...]


def evaluate_count_queries(plan: PilotQueryPlan, counts: SixGeneCounts,
                           declared_eligibility: QueryEligibility | None = None) -> PilotQueryLabels:
    """Evaluate the fixed bank without dropping edges, queries or denominator mass.

    Unexpected missingness in a declared eligible query is returned explicitly;
    the runner/metrics must fail its fixed population rather than score a subset.
    Predeclared unavailable queries stay unavailable even if later data could
    make them computable. This function makes no model inputs from target RNA.
    """
    if plan.case_id != counts.case_id or plan.source_group != counts.source_group:
        raise ValueError("counts must have the plan's exact case/source identity")
    declared = (metadata_query_eligibility(plan, counts.coverage)
                if declared_eligibility is None else declared_eligibility)
    if (declared.plan_fingerprint != plan.fingerprint or declared.query_ids != plan.query_ids
            or declared.case_id != plan.case_id or declared.source_group != plan.source_group):
        raise ValueError("declared eligibility belongs to a different plan/case")
    if declared.available.shape != (len(plan.queries),) or len(declared.reasons) != len(plan.queries):
        raise ValueError("declared eligibility has an invalid query-bank shape")
    values = np.full(len(plan.queries), np.nan)
    available = np.zeros(len(plan.queries), dtype=bool)
    results, reasons, unexpected = [], [], []
    native = counts.aligned(plan.support_ids)
    current_missing_header = set(SIX_GENE_IDS) - set(counts.gene_ids)
    for i, unit in enumerate(plan.queries):
        result = None
        reason = declared.reasons[i]
        if declared.available[i]:
            if current_missing_header:
                reason = "missing_required_gene_headers"
            else:
                result = corrected_count_query(unit.query, native)
                reason = result.reason
                if result.available:
                    values[i] = result.value
                    available[i] = True
            if not available[i]:
                unexpected.append(plan.query_ids[i])
        results.append(result)
        reasons.append(reason)
    return PilotQueryLabels(plan.case_id, plan.fingerprint, declared.fingerprint, plan.query_ids,
                            _readonly(values), _readonly(available), tuple(reasons), tuple(results),
                            tuple(unexpected))
