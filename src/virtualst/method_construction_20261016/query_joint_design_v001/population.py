"""The finite joint-mass polytope on an unchanged native query graph.

Every state is a lexicographic B-subset of active endpoints with a nonempty
induced edge set. A variable exists for each legal (state, original edge) pair.
Its nonnegative mass has fixed edge marginal 1/M. No measurements, fitted
moments, optimizer, persistence or scientific performance claim enter here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from numbers import Real

import numpy as np

from ..query_sampling_v001.geometry import (
    CompiledDesign, FiniteObservationDesign, UnavailableDesignError,
    compile_finite_design, compile_geometry,
)


_SCHEMA = "virtualst.query_joint_population.v1"
_RULE = "all-lex-active-Bmin4-nonempty-induced-edge-fixed-uniform-mass-v001"


def _readonly(values, dtype=None):
    array = np.ascontiguousarray(values, dtype=dtype)
    # An immutable bytes owner also prevents setflags(write=True).
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _same_array(actual, expected, name):
    if (not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype
            or not np.array_equal(actual, expected)):
        raise ValueError(f"compiled design array mismatch: {name}")


def _verify_base(base):
    """Recompile native inputs and reject altered derived geometry or ancestry."""
    if not isinstance(base, CompiledDesign):
        raise ValueError("base_geometry must be a CompiledDesign")
    checked = compile_geometry(base.support_ids, base.native_grid_xy,
                               query_id=base.query_id, source_group=base.source_group,
                               geometry_input_id=base.geometry_input_id,
                               tile_origin=base.tile_origin)
    for name in ("fingerprint", "support_ids", "tile_key", "edge_ids", "n_edges",
                 "m", "n_designs", "endpoint_sets", "unique_endpoint_sets"):
        if getattr(base, name) != getattr(checked, name):
            raise ValueError(f"compiled base geometry mismatch: {name}")
    for name in ("native_grid_xy", "edges", "draws", "srs_weights", "rb_weights",
                 "uniform_weights", "probabilities", "support_costs"):
        _same_array(getattr(base, name), getattr(checked, name), name)
    for name in ("endpoint_groups", "group_probabilities"):
        if dict(getattr(base, name)) != dict(getattr(checked, name)):
            raise ValueError(f"compiled base geometry mismatch: {name}")
    return checked


def _verify_design(design):
    if isinstance(design, CompiledDesign):
        _verify_base(design)
        return design
    if not isinstance(design, FiniteObservationDesign):
        raise ValueError("reference design must be a compiled native finite design")
    _verify_base(design.base_geometry)
    checked = compile_finite_design(
        design.base_geometry, design.states_edge_indices, design.probabilities,
        rule=design.rule, observed_endpoint_sets=design.observed_endpoint_sets,
    )
    for name in ("fingerprint", "draws", "endpoint_sets", "observed_endpoint_sets",
                 "unique_endpoint_sets", "n_designs"):
        if getattr(design, name) != getattr(checked, name):
            raise ValueError(f"compiled reference design mismatch: {name}")
    for name in ("probabilities", "ordinary_weights", "rb_weights", "support_costs"):
        _same_array(getattr(design, name), getattr(checked, name), name)
    for name in ("endpoint_groups", "group_probabilities"):
        if dict(getattr(design, name)) != dict(getattr(checked, name)):
            raise ValueError(f"compiled reference design mismatch: {name}")
    return design


def _unit_interval(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"{name} must be a finite real number in [0,1]")
    return float(value)


@dataclass(frozen=True, eq=False)
class JointPopulation:
    """Immutable domain and full-support reference for joint masses q_(S,e).

    The original base (including isolated catalogue rows) is retained for native
    count joins. States use only endpoints incident to its original edge set.
    Flat variables are state-major and original-edge-index-minor. Hence a first
    minimum in flat order is the first lexicographic state for that edge.
    """

    base_geometry: CompiledDesign = field(repr=False)
    base_fingerprint: str = field(init=False)
    query_id: str = field(init=False)
    source_group: str = field(init=False)
    support_ids: tuple[str, ...] = field(init=False)
    native_grid_xy: np.ndarray = field(init=False, repr=False)
    edge_ids: tuple[tuple[str, str], ...] = field(init=False)
    endpoint_sets: tuple[tuple[str, ...], ...] = field(init=False)
    edge_lists: tuple[tuple[int, ...], ...] = field(init=False)
    state_indices: np.ndarray = field(init=False, repr=False)
    edge_indices: np.ndarray = field(init=False, repr=False)
    offsets: np.ndarray = field(init=False, repr=False)
    reference_q: np.ndarray = field(init=False, repr=False)
    reference_p: np.ndarray = field(init=False, repr=False)
    edge_mass: np.ndarray = field(init=False, repr=False)
    n_states: int = field(init=False)
    n_variables: int = field(init=False)
    n_edges: int = field(init=False)
    endpoint_budget: int = field(init=False)
    fingerprint: str = field(init=False)

    def __post_init__(self):
        base = self.base_geometry
        _verify_base(base)
        if not base.available:
            raise UnavailableDesignError("edge-empty fixed query has no joint population")
        active = tuple(sorted({name for edge in base.edge_ids for name in edge}))
        budget = min(4, len(active))
        endpoint_sets, edge_lists = [], []
        for endpoints in combinations(active, budget):
            observed = frozenset(endpoints)
            edges = tuple(e for e, (a, b) in enumerate(base.edge_ids)
                          if a in observed and b in observed)
            if edges:
                endpoint_sets.append(endpoints)
                edge_lists.append(edges)
        endpoint_sets, edge_lists = tuple(endpoint_sets), tuple(edge_lists)
        offsets = np.concatenate(([0], np.cumsum([len(edges) for edges in edge_lists],
                                                dtype=np.int64))).astype(np.int64)
        state_indices = np.repeat(np.arange(len(endpoint_sets), dtype=np.int64),
                                  np.diff(offsets))
        edge_indices = np.asarray([e for edges in edge_lists for e in edges], dtype=np.int64)
        n_variables = len(edge_indices)
        q0 = np.full(n_variables, 1 / (base.n_edges * comb(len(active) - 2, budget - 2)))
        p0 = np.bincount(state_indices, weights=q0, minlength=len(endpoint_sets))
        for name, value in (("base_fingerprint", base.fingerprint), ("query_id", base.query_id),
                            ("source_group", base.source_group), ("support_ids", base.support_ids),
                            ("edge_ids", base.edge_ids), ("endpoint_sets", endpoint_sets),
                            ("edge_lists", edge_lists), ("n_states", len(endpoint_sets)),
                            ("n_variables", n_variables), ("n_edges", base.n_edges),
                            ("endpoint_budget", budget)):
            object.__setattr__(self, name, value)
        for name, value in (("native_grid_xy", base.native_grid_xy),
                            ("state_indices", state_indices), ("edge_indices", edge_indices),
                            ("offsets", offsets), ("reference_q", q0), ("reference_p", p0),
                            ("edge_mass", np.full(base.n_edges, 1 / base.n_edges))):
            object.__setattr__(self, name, _readonly(value))
        identity = dict(schema=_SCHEMA, rule=_RULE, base_fingerprint=base.fingerprint,
                        endpoint_budget=budget, endpoint_sets=endpoint_sets, edge_lists=edge_lists)
        fingerprint = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        object.__setattr__(self, "fingerprint", fingerprint)
        self.validate_mass(self.reference_q)

    def _vector(self, values, name):
        if np.iscomplexobj(values):
            raise ValueError(f"{name} must be real")
        try:
            array = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite real flat vector") from exc
        if array.shape != (self.n_variables,) or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite with shape (n_variables,)")
        return array

    def state_probabilities(self, q):
        """Sum a finite flat vector by state; feasibility is checked separately."""
        q = self._vector(q, "q")
        return _readonly(np.bincount(self.state_indices, weights=q, minlength=self.n_states))

    def edge_masses(self, q):
        """Sum a finite flat vector by original edge index."""
        q = self._vector(q, "q")
        return _readonly(np.bincount(self.edge_indices, weights=q, minlength=self.n_edges))

    def validate_mass(self, q, atol=1e-10):
        """Require nonnegative finite q and the unchanged uniform edge marginal."""
        if (isinstance(atol, (bool, np.bool_)) or not isinstance(atol, Real)
                or not np.isfinite(atol) or atol < 0):
            raise ValueError("atol must be a finite nonnegative real number")
        q = self._vector(q, "q")
        if np.any(q < 0):
            raise ValueError("joint masses must be nonnegative")
        if not np.allclose(self.edge_masses(q), self.edge_mass, atol=atol, rtol=0):
            raise ValueError("joint masses must have the fixed uniform edge marginal")

    def lift_reference(self, q, eta):
        """Mix a feasible q with q0, without renormalization or support repair."""
        eta = _unit_interval(eta, "eta")
        self.validate_mass(q)
        return _readonly((1 - eta) * self._vector(q, "q") + eta * self.reference_q)

    def linear_minimizer(self, gradient, eta):
        """Exact LMO over eta*q0+(1-eta)*Q; ties use first lexicographic S."""
        eta = _unit_interval(eta, "eta")
        gradient = self._vector(gradient, "gradient")
        extreme = np.zeros(self.n_variables, dtype=np.float64)
        for e in range(self.n_edges):
            indices = np.flatnonzero(self.edge_indices == e)
            extreme[indices[np.argmin(gradient[indices])]] = self.edge_mass[e]
        return _readonly(eta * self.reference_q + (1 - eta) * extreme)

    def reference_from_design(self, design):
        """Map every history's actual probability times final-S RB row into q.

        Repeated histories/final endpoint sets are all retained. A reference
        using fewer than B observed endpoints is rejected rather than padded
        implicitly. The old packet and explicitly padded-SRS laws satisfy B.
        """
        design = _verify_design(design)
        base = design if isinstance(design, CompiledDesign) else design.base_geometry
        if base.fingerprint != self.base_fingerprint:
            raise ValueError("reference design must use the same base geometry fingerprint")
        _verify_base(self.base_geometry)
        lookup = {endpoints: s for s, endpoints in enumerate(self.endpoint_sets)}
        q = np.zeros(self.n_variables, dtype=np.float64)
        for endpoints, probability, weights in zip(design.endpoint_sets,
                                                  design.probabilities, design.rb_weights):
            if len(endpoints) != self.endpoint_budget or endpoints not in lookup:
                raise ValueError("reference final endpoints must be a legal exact-B active state")
            s = lookup[endpoints]
            edges = self.edge_lists[s]
            outside = np.ones(self.n_edges, dtype=bool)
            outside[list(edges)] = False
            if np.any(weights[outside] != 0) or abs(float(weights.sum()) - 1) > 1e-12:
                raise ValueError("reference RB weights must be normalized on observed induced edges")
            q[self.offsets[s]:self.offsets[s + 1]] += probability * weights[list(edges)]
        self.validate_mass(q)
        return _readonly(q)


def compile_joint_population(base):
    """Compile the full fixed-B joint domain from an unchanged native geometry."""
    return JointPopulation(base_geometry=base)
