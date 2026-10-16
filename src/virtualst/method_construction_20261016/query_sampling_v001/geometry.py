"""Geometry-only exact endpoint-conditioned sampling for one native 4-by-4 tile.

The population is the retained catalogue's undirected internal Manhattan-1 edges.
No count values, coverage repair, fitted state, or image features enter this file.
Each legal edge subset is equally likely; endpoint conditioning averages only
histories with exactly the same union of native endpoint IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import json
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np


_SCHEMA = "virtualst.query_sampling_geometry.v1"
_RULE = "origin0-native4x4-undirected-cardinal-srswor-mmin2-endpoint-rb-v001"
_ARRAY_FIELDS = ("native_grid_xy", "edges", "draws", "srs_weights", "rb_weights",
                 "uniform_weights", "probabilities", "support_costs")
_FINITE_SCHEMA = "virtualst.query_sampling_finite_geometry.v1"
_FINITE_ARRAY_FIELDS = ("native_grid_xy", "edges", "ordinary_weights", "rb_weights",
                        "uniform_weights", "probabilities", "support_costs",
                        "draws_flat", "draw_offsets")
_DESIGN_TOL = 1e-12


class UnavailableDesignError(ValueError):
    """An edge-empty fixed query has no sampling design or endpoint request."""


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be an exact nonempty trimmed string")
    return value


def _readonly(values, dtype=None):
    array = np.ascontiguousarray(values, dtype=dtype)
    # A bytes owner prevents re-enabling WRITEABLE, unlike setflags(False).
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _hash_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an exact integer")
    return int(value)


def _paths(path):
    path = Path(path)
    if path.suffix not in ("", ".json", ".npz"):
        raise ValueError("geometry path must be a basename, .json, or .npz")
    return path.with_suffix(".json"), path.with_suffix(".npz")


@dataclass(frozen=True, eq=False)
class CompiledDesign:
    """Immutable finite design; row order is shared by every per-draw array.

    ``edges`` contains pairs of indices into the original ``support_ids`` order.
    ``edge_ids`` is lexicographically canonical and fixes the edge feature order.
    Reordering input supports changes the fingerprint even when edge IDs agree.
    M=0 is explicitly unavailable, with no fictitious empty-sample history.
    """

    support_ids: Sequence[str]
    native_grid_xy: np.ndarray = field(repr=False)
    query_id: str
    source_group: str
    geometry_input_id: str
    tile_origin: tuple[int, int] = (0, 0)
    tile_key: tuple[int, int] | None = field(init=False)
    edges: np.ndarray = field(init=False, repr=False)
    edge_ids: tuple[tuple[str, str], ...] = field(init=False)
    n_edges: int = field(init=False)
    m: int = field(init=False)
    n_designs: int = field(init=False)
    draws: np.ndarray = field(init=False, repr=False)
    endpoint_sets: tuple[tuple[str, ...], ...] = field(init=False)
    endpoint_groups: Mapping[tuple[str, ...], tuple[int, ...]] = field(init=False, repr=False)
    unique_endpoint_sets: tuple[tuple[str, ...], ...] = field(init=False)
    group_probabilities: Mapping[tuple[str, ...], float] = field(init=False, repr=False)
    srs_weights: np.ndarray = field(init=False, repr=False)
    rb_weights: np.ndarray = field(init=False, repr=False)
    uniform_weights: np.ndarray = field(init=False, repr=False)
    probabilities: np.ndarray = field(init=False, repr=False)
    support_costs: np.ndarray = field(init=False, repr=False)
    fingerprint: str = field(init=False)

    def __post_init__(self):
        for name in ("query_id", "source_group", "geometry_input_id"):
            _text(getattr(self, name), name)
        if isinstance(self.support_ids, (str, bytes)):
            raise ValueError("support_ids must be a native ID sequence")
        supports = tuple(_text(value, "native support ID") for value in self.support_ids)
        if len(set(supports)) != len(supports):
            raise ValueError("native support IDs must be unique")
        grid = np.asarray(self.native_grid_xy)
        if grid.shape != (len(supports), 2) or grid.dtype.kind not in "iu":
            raise ValueError("native_grid_xy must have exact integer dtype and shape (N,2)")
        if np.any(grid > np.iinfo(np.int64).max):
            raise ValueError("native coordinates exceed int64 range")
        grid = np.array(grid, dtype=np.int64, copy=True)
        coordinates = tuple((int(x), int(y)) for x, y in grid)
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("native grid coordinates must be unique")
        if any(name != f"{x}x{y}" for name, (x, y) in zip(supports, coordinates)):
            raise ValueError("native IDs must exactly match original integer x/y coordinates")
        try:
            origin = tuple(_integer(value, "tile_origin") for value in self.tile_origin)
        except TypeError as exc:
            raise ValueError("tile_origin must be (0,0)") from exc
        if origin != (0, 0):
            raise ValueError("this design requires the fixed native tile_origin (0,0)")
        keys = {(x // 4, y // 4) for x, y in coordinates}
        if len(keys) > 1:
            raise ValueError("support catalogue must belong to one fixed native 4x4 tile")
        tile_key = next(iter(keys)) if keys else None

        # Canonicalize IDs, but retain their original native input row indices.
        index = {name: i for i, name in enumerate(supports)}
        position = dict(zip(supports, coordinates))
        edge_ids = tuple((a, b) for a, b in combinations(sorted(supports), 2)
                         if abs(position[a][0] - position[b][0])
                         + abs(position[a][1] - position[b][1]) == 1)
        edges = np.asarray([(index[a], index[b]) for a, b in edge_ids], dtype=np.int64).reshape(-1, 2)
        n_edges = len(edge_ids)
        if n_edges > 24:  # An explicit guard on the exact enumerative budget.
            raise ValueError("native4x4 geometry cannot contain more than 24 undirected edges")
        m = min(2, n_edges)
        histories = tuple(combinations(range(n_edges), m)) if m else ()
        n_designs = len(histories)
        draws = np.asarray(histories, dtype=np.int64).reshape(n_designs, m)
        endpoint_sets = tuple(tuple(sorted({name for e in draw for name in edge_ids[e]}))
                              for draw in histories)
        groups = {}
        for draw_index, endpoints in enumerate(endpoint_sets):
            groups.setdefault(endpoints, []).append(draw_index)
        groups = {key: tuple(indices) for key, indices in sorted(groups.items())}
        srs = np.zeros((n_designs, n_edges), dtype=np.float64)
        if m:
            srs[np.arange(n_designs)[:, None], draws] = 1.0 / m
        rb = np.zeros_like(srs)
        for indices in groups.values():
            # Integer inclusion counts avoid cumulative averaging roundoff.
            counts = np.bincount(draws[list(indices)].ravel(), minlength=n_edges)
            rb[list(indices)] = counts / (len(indices) * m)
        uniform = np.full(n_edges, 1.0 / n_edges) if n_edges else np.empty(0)
        probabilities = np.full(n_designs, 1.0 / n_designs) if n_designs else np.empty(0)

        for name, value in (("support_ids", supports), ("tile_origin", origin),
                            ("tile_key", tile_key), ("edge_ids", edge_ids),
                            ("n_edges", n_edges), ("m", m), ("n_designs", n_designs),
                            ("endpoint_sets", endpoint_sets),
                            ("endpoint_groups", MappingProxyType(groups)),
                            ("unique_endpoint_sets", tuple(groups)),
                            ("group_probabilities", MappingProxyType({
                                key: len(indices) / n_designs for key, indices in groups.items()}))):
            object.__setattr__(self, name, value)
        for name, value in (("native_grid_xy", grid), ("edges", edges), ("draws", draws),
                            ("srs_weights", srs), ("rb_weights", rb),
                            ("uniform_weights", uniform), ("probabilities", probabilities),
                            ("support_costs", np.array([len(s) for s in endpoint_sets], dtype=np.int64))):
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "fingerprint", _hash_json(self._identity()))

    @property
    def n_supports(self):
        return len(self.support_ids)

    @property
    def available(self):
        return self.n_edges > 0

    @property
    def ordinary_weights(self):
        return self.srs_weights

    def _identity(self):
        return {"schema": _SCHEMA, "rule": _RULE, "query_id": self.query_id,
                "source_group": self.source_group, "geometry_input_id": self.geometry_input_id,
                "support_ids": list(self.support_ids), "native_grid_xy": self.native_grid_xy.tolist(),
                "tile_origin": list(self.tile_origin),
                "tile_key": list(self.tile_key) if self.tile_key is not None else None,
                "edge_ids": [list(edge) for edge in self.edge_ids], "m": self.m}

    def contrast_rows(self, mode="rb"):
        """Return per-history weights minus the fixed population weights."""
        if mode not in ("rb", "srs", "ordinary"):
            raise ValueError("mode must be 'rb', 'srs', or 'ordinary'")
        weights = self.rb_weights if mode == "rb" else self.srs_weights
        return _readonly(weights - self.uniform_weights)

    def covariance(self, mode="rb"):
        """Exact design covariance: R.T @ R / D, zero at census or M=0."""
        rows = self.contrast_rows(mode)
        covariance = rows.T @ rows / self.n_designs if self.n_designs else np.zeros((0, 0))
        return _readonly(covariance)

    def draw_index(self, seed):
        """Select one persisted history using a local, geometry-only RNG."""
        seed = _integer(seed, "seed")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        if not self.available:
            raise UnavailableDesignError("no internal cardinal edges; no acquisition is defined")
        return int(np.random.default_rng(seed).integers(self.n_designs))

    def endpoints_for_draw(self, index):
        index = _integer(index, "draw index")
        if not self.available:
            raise UnavailableDesignError("no internal cardinal edges; no acquisition is defined")
        if not 0 <= index < self.n_designs:
            raise ValueError("draw index is outside the persisted design")
        return self.endpoint_sets[index]

    def weights_for_endpoints(self, endpoints):
        """Return the RB row only for an exact legal observed endpoint union."""
        if not self.available:
            raise UnavailableDesignError("no internal cardinal edges; no acquisition is defined")
        if isinstance(endpoints, (str, bytes)):
            raise ValueError("endpoints must be an exact native ID sequence")
        endpoints = tuple(_text(value, "endpoint ID") for value in endpoints)
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("endpoint IDs must be unique")
        key = tuple(sorted(endpoints))
        if key not in self.endpoint_groups:
            raise ValueError("endpoint union is absent from the fixed sampling design")
        return self.rb_weights[self.endpoint_groups[key][0]]

    def save(self, path):
        """Persist JSON identity and numeric-only NPZ; return both exact paths."""
        json_path, npz_path = _paths(path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, **{name: getattr(self, name) for name in _ARRAY_FIELDS})
        payload = self._identity()
        payload.update(fingerprint=self.fingerprint,
                       npz_sha256=sha256(npz_path.read_bytes()).hexdigest())
        json_path.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                        ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        return json_path, npz_path

    @classmethod
    def load(cls, path):
        """Recompile source geometry and verify every saved numeric array."""
        json_path, npz_path = _paths(path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != _SCHEMA or payload.get("rule") != _RULE:
            raise ValueError("unsupported geometry persistence schema/rule")
        if payload.get("npz_sha256") != sha256(npz_path.read_bytes()).hexdigest():
            raise ValueError("geometry NPZ byte hash mismatch")
        try:
            grid = np.asarray(payload["native_grid_xy"])
            if payload["native_grid_xy"] == []:
                grid = np.empty((0, 2), dtype=np.int64)
            design = cls(support_ids=payload["support_ids"], native_grid_xy=grid,
                         query_id=payload["query_id"], source_group=payload["source_group"],
                         geometry_input_id=payload["geometry_input_id"], tile_origin=payload["tile_origin"])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("invalid persisted geometry source inputs") from exc
        expected = design._identity()
        expected.update(fingerprint=design.fingerprint, npz_sha256=payload["npz_sha256"])
        if payload != expected:
            raise ValueError("persisted geometry identity/fingerprint mismatch")
        with np.load(npz_path, allow_pickle=False) as arrays:
            if set(arrays.files) != set(_ARRAY_FIELDS):
                raise ValueError("geometry NPZ array names mismatch")
            for name in _ARRAY_FIELDS:
                saved, recomputed = arrays[name], getattr(design, name)
                if saved.dtype != recomputed.dtype or not np.array_equal(saved, recomputed):
                    raise ValueError(f"persisted geometry array mismatch: {name}")
        return design


def compile_geometry(support_ids, native_grid_xy, *, query_id, source_group,
                     geometry_input_id, tile_origin=(0, 0)):
    """Compile the unchanged retained-catalogue query before any acquisition."""
    return CompiledDesign(support_ids=support_ids, native_grid_xy=native_grid_xy,
                          query_id=query_id, source_group=source_group,
                          geometry_input_id=geometry_input_id, tile_origin=tile_origin)


@dataclass(frozen=True, eq=False)
class FiniteObservationDesign:
    """A fully specified finite edge-average acquisition law, conditional on S.

    Each supplied state averages its distinct selected edges. Probabilities are
    retained exactly as supplied, never renormalized. Positivity, sum-to-one and
    population-unbiasedness checks use the fixed floating tolerance 1e-12.
    Additional observed endpoints are legal only when explicitly supplied and
    are included in the acquisition cost. The fixed edge denominator is intact.
    """

    base_geometry: CompiledDesign = field(repr=False)
    states_edge_indices: Sequence[Sequence[int]] = field(repr=False)
    probabilities: np.ndarray = field(repr=False)
    rule: str
    observed_endpoint_sets: Sequence[Sequence[str]] | None = field(default=None, repr=False)
    draws: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    endpoint_sets: tuple[tuple[str, ...], ...] = field(init=False)
    endpoint_groups: Mapping[tuple[str, ...], tuple[int, ...]] = field(init=False, repr=False)
    unique_endpoint_sets: tuple[tuple[str, ...], ...] = field(init=False)
    group_probabilities: Mapping[tuple[str, ...], float] = field(init=False, repr=False)
    n_designs: int = field(init=False)
    ordinary_weights: np.ndarray = field(init=False, repr=False)
    rb_weights: np.ndarray = field(init=False, repr=False)
    support_costs: np.ndarray = field(init=False, repr=False)
    fingerprint: str = field(init=False)

    def __getattr__(self, name):
        if name in {"support_ids", "native_grid_xy", "tile_origin", "tile_key", "edges",
                    "edge_ids", "n_edges", "n_supports", "uniform_weights", "query_id",
                    "source_group", "geometry_input_id"}:
            return getattr(self.base_geometry, name)
        raise AttributeError(name)

    def __post_init__(self):
        if not isinstance(self.base_geometry, CompiledDesign):
            raise ValueError("base_geometry must be a compiled native geometry")
        _text(self.rule, "finite acquisition rule")
        if isinstance(self.states_edge_indices, (str, bytes)):
            raise ValueError("states_edge_indices must be finite edge-index sequences")
        states = []
        for state in self.states_edge_indices:
            if isinstance(state, (str, bytes)):
                raise ValueError("each state must be an edge-index sequence")
            indices = tuple(_integer(value, "state edge index") for value in state)
            if not indices or len(set(indices)) != len(indices):
                raise ValueError("each acquisition state must contain distinct nonempty edges")
            if any(index < 0 or index >= self.n_edges for index in indices):
                raise ValueError("state edge index is outside the fixed population")
            states.append(tuple(sorted(indices)))
        states = tuple(states)
        if np.iscomplexobj(self.probabilities):
            raise ValueError("design probabilities must be real")
        probabilities = np.asarray(self.probabilities, dtype=np.float64)
        if (probabilities.shape != (len(states),) or not np.all(np.isfinite(probabilities))
                or np.any(probabilities <= 0)):
            raise ValueError("design probabilities must be finite positive values, one per state")
        if self.n_edges:
            if not states or abs(float(probabilities.sum()) - 1) > _DESIGN_TOL:
                raise ValueError("design probabilities must sum to one")
        elif states or probabilities.size:
            raise ValueError("edge-empty query cannot have acquisition states")

        natural_endpoints = tuple(tuple(sorted({name for e in state for name in self.edge_ids[e]}))
                                  for state in states)
        endpoints = natural_endpoints
        if self.observed_endpoint_sets is not None:
            observed = tuple(self.observed_endpoint_sets)
            if len(observed) != len(states):
                raise ValueError("observed endpoint sets must have one entry per state")
            checked = []
            for supplied, required in zip(observed, natural_endpoints):
                if isinstance(supplied, (str, bytes)):
                    raise ValueError("observed endpoints must be exact native ID sequences")
                ids = tuple(_text(value, "observed endpoint ID") for value in supplied)
                if len(ids) != len(set(ids)) or not set(ids).issubset(self.support_ids):
                    raise ValueError("observed endpoints must be distinct original native IDs")
                if not set(required).issubset(ids):
                    raise ValueError("observed endpoints must contain every selected edge endpoint")
                checked.append(tuple(sorted(ids)))
            endpoints = tuple(checked)
        groups = {}
        for i, observed in enumerate(endpoints):
            groups.setdefault(observed, []).append(i)
        groups = {key: tuple(indices) for key, indices in sorted(groups.items())}
        ordinary = np.zeros((len(states), self.n_edges), dtype=np.float64)
        for i, state in enumerate(states):
            ordinary[i, list(state)] = 1 / len(state)
        if self.n_edges and not np.allclose(probabilities @ ordinary, self.uniform_weights,
                                           atol=_DESIGN_TOL, rtol=0):
            raise ValueError("finite edge averages must be unbiased for the unchanged population weights")
        group_probabilities = {key: float(probabilities[list(indices)].sum())
                               for key, indices in groups.items()}
        rb = np.zeros_like(ordinary)
        for key, indices in groups.items():
            selected = list(indices)
            # Normalize first: multiplying a tiny positive p by 1/|F| before
            # division can underflow even in a singleton compatibility group.
            conditional = probabilities[selected] / group_probabilities[key]
            row = conditional @ ordinary[selected]
            rb[selected] = row
            for e in np.flatnonzero(row > 0):
                if not set(self.edge_ids[e]).issubset(key):
                    raise ValueError("positive conditional weight requires observed edge endpoints")
        for name, value in (("states_edge_indices", states), ("draws", states),
                            ("observed_endpoint_sets", endpoints), ("endpoint_sets", endpoints),
                            ("endpoint_groups", MappingProxyType(groups)),
                            ("unique_endpoint_sets", tuple(groups)),
                            ("group_probabilities", MappingProxyType(group_probabilities)),
                            ("n_designs", len(states)), ("probabilities", _readonly(probabilities)),
                            ("ordinary_weights", _readonly(ordinary)), ("rb_weights", _readonly(rb)),
                            ("support_costs", _readonly([len(s) for s in endpoints], dtype=np.int64))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "fingerprint", _hash_json(self._identity()))

    @property
    def srs_weights(self):
        """Compatibility alias; the finite acquisition law need not be SRS."""
        return self.ordinary_weights

    @property
    def m(self):
        return None

    @property
    def available(self):
        return self.n_designs > 0

    def _identity(self):
        return {"schema": _FINITE_SCHEMA, "rule": self.rule,
                "base_geometry": self.base_geometry._identity(),
                "base_geometry_fingerprint": self.base_geometry.fingerprint,
                "states_edge_indices": [list(state) for state in self.draws],
                "probabilities": self.probabilities.tolist(),
                "observed_endpoint_sets": [list(s) for s in self.endpoint_sets]}

    def contrast_rows(self, mode="rb"):
        if mode not in ("rb", "ordinary", "srs"):
            raise ValueError("mode must be 'rb' or 'ordinary' ('srs' is a compatibility alias)")
        weights = self.rb_weights if mode == "rb" else self.ordinary_weights
        return _readonly(weights - self.uniform_weights)

    def covariance(self, mode="rb"):
        rows = self.contrast_rows(mode)
        return _readonly(rows.T @ (self.probabilities[:, None] * rows))

    def draw_index(self, seed):
        seed = _integer(seed, "seed")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        if not self.available:
            raise UnavailableDesignError("no internal cardinal edges; no acquisition is defined")
        return int(np.random.default_rng(seed).choice(self.n_designs, p=self.probabilities))

    def endpoints_for_draw(self, index):
        return CompiledDesign.endpoints_for_draw(self, index)

    def weights_for_endpoints(self, endpoints):
        return CompiledDesign.weights_for_endpoints(self, endpoints)

    def _arrays(self):
        arrays = {name: getattr(self, name) for name in _FINITE_ARRAY_FIELDS
                  if name not in ("draws_flat", "draw_offsets")}
        arrays["draws_flat"] = np.asarray([e for state in self.draws for e in state], dtype=np.int64)
        arrays["draw_offsets"] = np.concatenate((np.zeros(1, dtype=np.int64),
                                                 np.cumsum([len(state) for state in self.draws], dtype=np.int64)))
        return arrays

    def save(self, path):
        json_path, npz_path = _paths(path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, **self._arrays())
        payload = self._identity()
        payload.update(fingerprint=self.fingerprint, npz_sha256=sha256(npz_path.read_bytes()).hexdigest())
        json_path.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False,
                                        allow_nan=False) + "\n", encoding="utf-8")
        return json_path, npz_path

    @classmethod
    def load(cls, path):
        json_path, npz_path = _paths(path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != _FINITE_SCHEMA:
            raise ValueError("unsupported finite geometry persistence schema")
        if payload.get("npz_sha256") != sha256(npz_path.read_bytes()).hexdigest():
            raise ValueError("finite geometry NPZ byte hash mismatch")
        try:
            base_input = payload["base_geometry"]
            grid = np.asarray(base_input["native_grid_xy"])
            if base_input["native_grid_xy"] == []:
                grid = np.empty((0, 2), dtype=np.int64)
            base = compile_geometry(base_input["support_ids"], grid, query_id=base_input["query_id"],
                                    source_group=base_input["source_group"],
                                    geometry_input_id=base_input["geometry_input_id"],
                                    tile_origin=base_input["tile_origin"])
            design = cls(base, payload["states_edge_indices"], payload["probabilities"],
                         rule=payload["rule"], observed_endpoint_sets=payload["observed_endpoint_sets"])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("invalid persisted finite design inputs") from exc
        expected = design._identity()
        expected.update(fingerprint=design.fingerprint, npz_sha256=payload["npz_sha256"])
        if payload != expected:
            raise ValueError("persisted finite geometry identity/fingerprint mismatch")
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = design._arrays()
            if set(archive.files) != set(arrays):
                raise ValueError("finite geometry NPZ array names mismatch")
            for name, recomputed in arrays.items():
                if archive[name].dtype != recomputed.dtype or not np.array_equal(archive[name], recomputed):
                    raise ValueError(f"persisted finite geometry array mismatch: {name}")
        return design


def compile_finite_design(base_geometry, states_edge_indices, probabilities, *, rule,
                          observed_endpoint_sets=None):
    """Compile a declared geometry-only finite law; reject biased edge averages."""
    return FiniteObservationDesign(base_geometry, states_edge_indices, probabilities,
                                   rule=rule, observed_endpoint_sets=observed_endpoint_sets)
