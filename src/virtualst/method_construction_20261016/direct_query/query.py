"""Sparse fixed native-assay product queries, with no data I/O or fitting.

The corrected label is sum_e k_e [(a_e.Y)(b_e.Y) - (a_e*b_e).Y]
divided by the complete fixed positive kernel mass. Region/form names do not
define overlap: only the common (native support ID, gene ID) base does.
Under conditional Poisson capture (or the same first two conditional moments),
this label targets the captured-intensity second moment. It is not biological
interaction or a threshold probability, and means alone do not determine it.

NativeField is also usable for *model* means: its observed mask then denotes
model-output availability, never an automatically supplied target-RNA mask.
Second-moment callbacks and finite intensity atoms use this same metadata base.
Kernel origin and ancestry are caller attestations; this pure module cannot
prove that a caller obtained its fixed weights without reading RNA.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Callable, Mapping, Sequence, TypeAlias

import numpy as np


BaseKey: TypeAlias = tuple[str, str]
MomentCallback: TypeAlias = Callable[[BaseKey, BaseKey], float | None]


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty, whitespace-trimmed string")
    return value


def _ids(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of exact IDs")
    result = tuple(_text(value, name) for value in values)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must be unique")
    return result


def _weight(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and nonnegative") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _ancestry(value: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("ancestry must be a string mapping")
    copied = dict(value)
    for key, entry in copied.items():
        _text(key, "ancestry key")
        _text(entry, "ancestry value")
    return MappingProxyType(copied)


def _fingerprint(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _readonly(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(np.ascontiguousarray(array).tobytes(),
                         dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class BaseCoefficient:
    support_id: str
    gene_id: str
    weight: float

    def __post_init__(self):
        _text(self.support_id, "support ID")
        _text(self.gene_id, "gene ID")
        object.__setattr__(self, "weight", _weight(self.weight, "coefficient"))

    @property
    def key(self) -> BaseKey:
        return self.support_id, self.gene_id


@dataclass(frozen=True)
class SparseLinearForm:
    """One fixed nonnegative linear form on exact gene/support coordinates.

    Duplicate coordinates reject rather than accidentally counting twice.
    Zero coefficients are discarded; an empty form is the legitimate zero form.
    Distinct form IDs may overlap arbitrarily on the underlying coordinates.
    """

    form_id: str
    coefficients: Sequence[BaseCoefficient]

    def __post_init__(self):
        _text(self.form_id, "form ID")
        coefficients = tuple(self.coefficients)
        if any(not isinstance(entry, BaseCoefficient) for entry in coefficients):
            raise TypeError("coefficients must be BaseCoefficient objects")
        keys = [entry.key for entry in coefficients]
        if len(keys) != len(set(keys)):
            raise ValueError("linear-form base coordinates must be unique")
        coefficients = tuple(sorted((entry for entry in coefficients if entry.weight > 0),
                                    key=lambda entry: entry.key))
        object.__setattr__(self, "coefficients", coefficients)

    @classmethod
    def from_region_program(cls, form_id: str,
                            region_weights: Mapping[str, float],
                            gene_weights: Mapping[str, float]) -> SparseLinearForm:
        """Sparse tensor product of fixed region and program weights."""
        if not isinstance(region_weights, Mapping) or not isinstance(gene_weights, Mapping):
            raise ValueError("region and gene weights must be mappings")
        regions = [(_text(key, "support ID"), _weight(value, "region weight"))
                   for key, value in region_weights.items()]
        genes = [(_text(key, "gene ID"), _weight(value, "gene weight"))
                 for key, value in gene_weights.items()]
        entries = []
        for support, region_weight in regions:
            for gene, gene_weight in genes:
                if region_weight > 0 and gene_weight > 0:
                    entries.append(BaseCoefficient(support, gene, region_weight * gene_weight))
        return cls(form_id, tuple(entries))


@dataclass(frozen=True)
class DirectedKernelTerm:
    left_form_id: str
    right_form_id: str
    weight: float

    def __post_init__(self):
        _text(self.left_form_id, "left form ID")
        _text(self.right_form_id, "right form ID")
        object.__setattr__(self, "weight", _weight(self.weight, "kernel weight"))


@dataclass(frozen=True)
class FixedQuery:
    """One native instance of a separately identified prospective query rule.

    kernel_origin permits only explicit fixed or image/geometry construction.
    The instance fingerprint includes exact support/gene/form/kernel identities;
    it must not be used in place of query_contract_id across different patients.
    Zero-weight terms do not participate, even if their form IDs are absent.
    A positive-weight term naming an empty form is explicitly unavailable.
    """

    query_id: str
    forms: Sequence[SparseLinearForm]
    kernel: Sequence[DirectedKernelTerm]
    kernel_identity: str
    query_contract_id: str
    kernel_origin: str = "fixed"
    ancestry: Mapping[str, str] = dataclass_field(default_factory=dict)

    def __post_init__(self):
        _text(self.query_id, "query instance ID")
        _text(self.query_contract_id, "query contract ID")
        _text(self.kernel_identity, "kernel identity")
        if self.kernel_origin not in ("fixed", "image_geometry"):
            raise ValueError("kernel origin must be fixed or image_geometry; RNA-derived weights forbidden")
        forms = tuple(self.forms)
        if any(not isinstance(entry, SparseLinearForm) for entry in forms):
            raise TypeError("forms must be SparseLinearForm objects")
        ids = tuple(entry.form_id for entry in forms)
        if len(ids) != len(set(ids)):
            raise ValueError("form IDs must be unique")
        kernel = tuple(self.kernel)
        if any(not isinstance(entry, DirectedKernelTerm) for entry in kernel):
            raise TypeError("kernel must contain DirectedKernelTerm objects")
        kernel = tuple(entry for entry in kernel if entry.weight > 0)
        for edge in kernel:
            if edge.left_form_id not in ids or edge.right_form_id not in ids:
                raise ValueError("positive-weight kernel term references an unknown form")
        object.__setattr__(self, "forms", tuple(sorted(forms, key=lambda entry: entry.form_id)))
        object.__setattr__(self, "kernel", tuple(sorted(
            kernel, key=lambda edge: (edge.left_form_id, edge.right_form_id, edge.weight.hex()))))
        object.__setattr__(self, "ancestry", _ancestry(self.ancestry))

    @property
    def fingerprint(self) -> str:
        return _fingerprint({
            "schema": "virtualst.fixed_native_query.v1",
            "query_id": self.query_id, "query_contract_id": self.query_contract_id,
            "kernel_identity": self.kernel_identity, "kernel_origin": self.kernel_origin,
            "forms": [(form.form_id, [(entry.support_id, entry.gene_id, entry.weight.hex())
                                      for entry in form.coefficients]) for form in self.forms],
            "kernel": [(edge.left_form_id, edge.right_form_id, edge.weight.hex())
                       for edge in self.kernel],
            "ancestry": dict(self.ancestry),
        })


@dataclass(frozen=True, eq=False)
class NativeField:
    """Immutable ordered base values with explicit availability and input identity.

    Counts, frozen H-only means and intensity-law metadata use this same shape.
    Values are validated only when a contraction needs them. Unobserved or unused
    cells can contain NaN; neither absence nor NaN is converted into zero.
    Input identity must identify the actual producer/artifact; it is not inferred
    by hashing a full numeric array or assumed from its current ordering.
    """

    values: np.ndarray
    observed: np.ndarray
    support_ids: Sequence[str]
    gene_ids: Sequence[str]
    input_identity: str
    ancestry: Mapping[str, str] = dataclass_field(default_factory=dict)

    def __post_init__(self):
        supports = _ids(self.support_ids, "support IDs")
        genes = _ids(self.gene_ids, "gene IDs")
        _text(self.input_identity, "input identity")
        if np.iscomplexobj(self.values):
            raise ValueError("base values must be real")
        try:
            values = np.array(self.values, dtype=np.float64, copy=True, order="C")
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("base values must be a numeric matrix") from error
        mask = np.asarray(self.observed)
        if values.shape != (len(supports), len(genes)) or values.ndim != 2:
            raise ValueError("base values shape must match exact support/gene IDs")
        if mask.dtype.kind != "b" or mask.shape != values.shape:
            raise ValueError("observed must be a boolean matrix matching base values")
        object.__setattr__(self, "support_ids", supports)
        object.__setattr__(self, "gene_ids", genes)
        object.__setattr__(self, "values", _readonly(values))
        object.__setattr__(self, "observed", _readonly(np.array(mask, dtype=bool, copy=True)))
        object.__setattr__(self, "ancestry", _ancestry(self.ancestry))


@dataclass(frozen=True)
class QueryResult:
    available: bool
    value: float | None
    reason: str | None
    details: tuple[str, ...]
    query_id: str
    query_contract_id: str
    query_fingerprint: str
    input_identity: str
    mean_checkpoint_identity: str | None
    contraction_kind: str
    fingerprint: str
    ancestry: Mapping[str, str]


def _result(query: FixedQuery, native: NativeField, checkpoint: str | None,
            kind: str, value: float | None = None, reason: str | None = None,
            details: Sequence[str] = ()) -> QueryResult:
    ancestry = {"query." + key: value for key, value in query.ancestry.items()}
    ancestry.update({"input." + key: value for key, value in native.ancestry.items()})
    ancestry["kernel.identity"] = query.kernel_identity
    ancestry["kernel.origin"] = query.kernel_origin
    detail_tuple = tuple(details)
    payload = {"query": query.fingerprint, "input": native.input_identity,
               "mean_checkpoint": checkpoint, "kind": kind,
               "value": None if value is None else float(value).hex(),
               "reason": reason, "details": detail_tuple, "ancestry": ancestry}
    return QueryResult(reason is None, value, reason, detail_tuple, query.query_id,
                       query.query_contract_id, query.fingerprint, native.input_identity,
                       checkpoint, kind, _fingerprint(payload), MappingProxyType(ancestry))


def _resolve(query: FixedQuery, native: NativeField):
    if not isinstance(query, FixedQuery) or not isinstance(native, NativeField):
        raise TypeError("query and native must be FixedQuery and NativeField")
    if not query.kernel:
        return None, ("empty_kernel", ())
    try:
        denominator = math.fsum(edge.weight for edge in query.kernel)
    except OverflowError:
        return None, ("nonfinite_kernel_mass", ())
    if not math.isfinite(denominator) or denominator <= 0:
        return None, ("nonfinite_kernel_mass", ())
    active_ids = {value for edge in query.kernel
                  for value in (edge.left_form_id, edge.right_form_id)}
    forms = {form.form_id: {entry.key: entry.weight for entry in form.coefficients}
             for form in query.forms if form.form_id in active_ids}
    empty_forms = tuple(sorted(name for name, coefficients in forms.items() if not coefficients))
    if empty_forms:
        return None, ("empty_active_form", empty_forms)
    required = sorted({key for coefficients in forms.values() for key in coefficients})
    supports = {value: index for index, value in enumerate(native.support_ids)}
    genes = {value: index for index, value in enumerate(native.gene_ids)}
    missing_supports = sorted({key[0] for key in required if key[0] not in supports})
    if missing_supports:
        return None, ("missing_support_ids", tuple(missing_supports))
    missing_genes = sorted({key[1] for key in required if key[1] not in genes})
    if missing_genes:
        return None, ("missing_gene_ids", tuple(missing_genes))
    indices = {key: (supports[key[0]], genes[key[1]]) for key in required}
    absent = tuple(repr(key) for key, index in indices.items() if not native.observed[index])
    if absent:
        return None, ("unobserved_required_base", absent)
    return (forms, indices, denominator), None


def _values(native: NativeField, indices, *, counts: bool):
    values = {}
    for key, index in indices.items():
        value = float(native.values[index])
        if not math.isfinite(value) or value < 0:
            return None, ("invalid_required_value", (repr(key),))
        if counts and (value > 2 ** 53 or value != math.floor(value)):
            return None, ("invalid_native_count", (repr(key),))
        values[key] = value
    return values, None


def _form_values(forms, values):
    return {name: math.fsum(weight * values[key] for key, weight in coefficients.items())
            for name, coefficients in forms.items()}


def _product_query(query: FixedQuery, native: NativeField, checkpoint: str | None,
                   *, corrected: bool) -> QueryResult:
    kind = "corrected_count" if corrected else "mean_product"
    resolved, failure = _resolve(query, native)
    if failure:
        return _result(query, native, checkpoint, kind, reason=failure[0], details=failure[1])
    forms, indices, denominator = resolved
    values, failure = _values(native, indices, counts=corrected)
    if failure:
        return _result(query, native, checkpoint, kind, reason=failure[0], details=failure[1])
    try:
        dots = _form_values(forms, values)
        terms = []
        for edge in query.kernel:
            left, right = forms[edge.left_form_id], forms[edge.right_form_id]
            product = dots[edge.left_form_id] * dots[edge.right_form_id]
            if corrected:
                correction = math.fsum(left[key] * right[key] * values[key]
                                       for key in left.keys() & right.keys())
                product -= correction
            terms.append((edge.weight / denominator) * product)
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        value = math.nan
    if not math.isfinite(value):
        return _result(query, native, checkpoint, kind, reason="nonfinite_contraction")
    return _result(query, native, checkpoint, kind, value=float(value))


def corrected_count_query(query: FixedQuery, native: NativeField) -> QueryResult:
    """Exact overlap-corrected native-count label; every active base is required."""
    return _product_query(query, native, None, corrected=True)


def mean_product_query(query: FixedQuery, native: NativeField,
                       mean_checkpoint_identity: str) -> QueryResult:
    """Contract products of model means, not the full conditional second moment."""
    checkpoint = _text(mean_checkpoint_identity, "mean checkpoint identity")
    return _product_query(query, native, checkpoint, corrected=False)


def second_moment_query(query: FixedQuery, native: NativeField,
                        second_moment: MomentCallback,
                        mean_checkpoint_identity: str) -> QueryResult:
    """Contract requested base moments lazily, without a dense base-by-base matrix.

    Callback values are E[Lambda_left Lambda_right | H], without Poisson shot
    noise, on the exact tuple IDs. None is unavailable. No symmetrization, fitted
    mean substitution, overlap subtraction or missing-pair renormalization occurs.
    A finite nonnegative collection is not by itself proof of a compatible law.
    The native field's values are unused; its IDs/mask supply availability only.
    """
    if not callable(second_moment):
        raise TypeError("second_moment must be a callable")
    checkpoint = _text(mean_checkpoint_identity, "mean checkpoint identity")
    kind = "second_moment"
    resolved, failure = _resolve(query, native)
    if failure:
        return _result(query, native, checkpoint, kind, reason=failure[0], details=failure[1])
    forms, _, denominator = resolved
    cache = {}
    terms = []
    try:
        for edge in query.kernel:
            pair_terms = []
            for left_key, left_weight in forms[edge.left_form_id].items():
                for right_key, right_weight in forms[edge.right_form_id].items():
                    pair = left_key, right_key
                    if pair not in cache:
                        moment = second_moment(left_key, right_key)
                        if moment is None:
                            return _result(query, native, checkpoint, kind,
                                           reason="missing_second_moment", details=(repr(pair),))
                        moment = float(moment)
                        if not math.isfinite(moment) or moment < 0:
                            return _result(query, native, checkpoint, kind,
                                           reason="invalid_second_moment", details=(repr(pair),))
                        cache[pair] = moment
                    pair_terms.append(left_weight * right_weight * cache[pair])
            terms.append((edge.weight / denominator) * math.fsum(pair_terms))
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        return _result(query, native, checkpoint, kind, reason="nonfinite_contraction")
    if not math.isfinite(value):
        return _result(query, native, checkpoint, kind, reason="nonfinite_contraction")
    return _result(query, native, checkpoint, kind, value=float(value))


def finite_law_query(query: FixedQuery, probabilities, atoms, native: NativeField,
                     mean_checkpoint_identity: str) -> QueryResult:
    """Exact E[query(Lambda)] for finite nonnegative intensity atoms (R,N,G).

    Atoms share native's array order; ID-reordered arrays are legal when native
    is reordered with them. Probabilities must already sum to one. Zero-mass
    atoms are irrelevant and no empirical sampling or normalization is performed.
    Only O(R times active sparse-form size + E*R) work is needed, without dense
    base second moments or an E-by-N-by-G tensor.
    """
    checkpoint = _text(mean_checkpoint_identity, "mean checkpoint identity")
    kind = "finite_law"
    resolved, failure = _resolve(query, native)
    if failure:
        return _result(query, native, checkpoint, kind, reason=failure[0], details=failure[1])
    if np.iscomplexobj(probabilities) or np.iscomplexobj(atoms):
        raise ValueError("finite law values must be real")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    atoms = np.asarray(atoms, dtype=np.float64)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("probabilities must be a nonempty vector")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if not math.isclose(math.fsum(probabilities), 1., rel_tol=0., abs_tol=1e-12):
        raise ValueError("finite law probabilities must sum to one without normalization")
    if atoms.shape != (len(probabilities), len(native.support_ids), len(native.gene_ids)):
        raise ValueError("atoms must have shape (R, native supports, native genes)")
    forms, indices, denominator = resolved
    expectations = []
    try:
        for atom_index, probability in enumerate(probabilities):
            if probability == 0:
                continue
            values = {}
            for key, index in indices.items():
                value = float(atoms[(atom_index,) + index])
                if not math.isfinite(value) or value < 0:
                    return _result(query, native, checkpoint, kind,
                                   reason="invalid_intensity_atom", details=(str(atom_index), repr(key)))
                values[key] = value
            dots = _form_values(forms, values)
            contracted = math.fsum((edge.weight / denominator) * dots[edge.left_form_id]
                                   * dots[edge.right_form_id] for edge in query.kernel)
            expectations.append(float(probability) * contracted)
        value = math.fsum(expectations)
    except (OverflowError, ValueError):
        return _result(query, native, checkpoint, kind, reason="nonfinite_contraction")
    if not math.isfinite(value):
        return _result(query, native, checkpoint, kind, reason="nonfinite_contraction")
    return _result(query, native, checkpoint, kind, value=float(value))
