"""One fresh two-round assay with an explicit before-second-read boundary.

The observer belongs to an isolated simulator or assay provider. The score
callback receives only a typed two-row pilot and the immutable prepared H state.
Exact-history replay is labelled separately from a random acquisition.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from types import MappingProxyType

import numpy as np

from ..query_sampling_v001.inference import SIX_GENE_IDS
from .contract import AdaptiveCounts, PreparedContext, validate_counts
from .inference import reconstruct_final, water_filling, padding_probability


def _identity(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class AcquisitionResult:
    observation: AdaptiveCounts
    prediction: object
    events: tuple
    policy_identity: str
    mode: str
    pilot_index: int | None
    second_index: int | None
    history_probability: float
    conditional_law_identity: str | None
    unique_endpoints_observed: int


class SequentialAcquisition:
    """Single-use capability; an exception consumes this acquisition as well."""

    def __init__(self, prepared, score_pilot, observer, *, policy_identity,
                 acquisition_identity):
        if not isinstance(prepared, PreparedContext):
            raise TypeError("Prepared immutable H/geometry required")
        if not callable(score_pilot) or not callable(observer):
            raise TypeError("Explicit policy and private observer required")
        for value in (policy_identity, acquisition_identity):
            if not isinstance(value, str) or not value:
                raise ValueError("Frozen policy and acquisition identities required")
        self.prepared = prepared
        self.score_pilot = score_pilot
        self._observer = observer
        self.policy_identity = policy_identity
        self.acquisition_identity = acquisition_identity
        self._started = False
        self._seen = {}
        self._events = []

    def _event(self, name, **details):
        record = {"index": len(self._events), "event": name, **details}
        self._events.append(MappingProxyType(record))

    def _read(self, identifiers, stage):
        identifiers = tuple(identifiers)
        active = set(self.prepared.active_endpoint_ids)
        if (not identifiers or len(set(identifiers)) != len(identifiers)
                or not set(identifiers) <= active
                or set(identifiers) & set(self._seen)):
            raise ValueError("Only fresh issued active endpoint rows may be read")
        if len(self._seen) + len(identifiers) > self.prepared.support_budget:
            raise ValueError("Unique endpoint allowance exceeded")
        request = _identity({"acquisition": self.acquisition_identity,
            "prepared": self.prepared.identity, "policy": self.policy_identity,
            "stage": stage, "ids": identifiers, "ordinal": len(self._events)})
        self._event("REQUEST_ISSUED", stage=stage, endpoint_ids=identifiers,
                    request_identity=request)
        rows = self._observer(identifiers, stage=stage, request_identity=request)
        typed = AdaptiveCounts(self.prepared.design.fingerprint, identifiers,
            SIX_GENE_IDS, rows, self.prepared.identity, request,
            "pilot" if stage == "pilot" else "final")
        for ident, row in zip(typed.endpoint_ids, typed.counts):
            self._seen[ident] = np.array(row, dtype=np.float64, copy=True)
        self._event("REQUEST_OBSERVED", stage=stage, endpoint_ids=identifiers,
                    unique_endpoint_count=len(self._seen))
        return typed

    def run(self, rng, *, exact_history=None):
        if self._started:
            raise RuntimeError("A consumed acquisition cannot be retried")
        self._started = True
        if not isinstance(rng, np.random.Generator):
            raise TypeError("Explicit NumPy random generator required")
        prepared = self.prepared
        design = prepared.design
        mode = "exact_history_replay" if exact_history is not None else "random_acquisition"
        self._event("FROZEN_POLICY_AND_H_BOUND", prepared_identity=prepared.identity,
                    policy_identity=self.policy_identity, mode=mode)
        if prepared.is_census:
            if exact_history is not None:
                raise ValueError("Census has no pilot/second-edge history")
            self._read(prepared.active_endpoint_ids, "census")
            pilot = second = None
            law_identity = None
            history_probability = 1.
            q = None
        else:
            n_edges = design.n_edges
            if exact_history is None:
                pilot = int(rng.integers(n_edges))
            else:
                if not isinstance(exact_history, tuple) or len(exact_history) != 3:
                    raise ValueError("Replay requires (pilot, second, padding IDs)")
                pilot = exact_history[0]
                if type(pilot) is not int or not 0 <= pilot < n_edges:
                    raise ValueError("Replay pilot outside original edge bank")
            pilot_ids = tuple(design.edge_ids[pilot])
            pilot_counts = self._read(pilot_ids, "pilot")
            validate_counts(prepared, pilot_counts, stage="pilot", pilot_index=pilot)
            scores = self.score_pilot(pilot, pilot_counts)
            q = water_filling(scores, pilot)
            law_identity = _identity({"policy": self.policy_identity,
                "prepared": prepared.identity, "pilot_request": pilot_counts.request_identity,
                "pilot": pilot, "q": q.tolist()})
            self._event("CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA",
                        pilot_index=pilot, q=tuple(float(x) for x in q),
                        conditional_law_identity=law_identity)
            if exact_history is None:
                second = int(rng.choice(n_edges, p=q))
            else:
                second = exact_history[1]
                if (type(second) is not int or not 0 <= second < n_edges
                        or second == pilot or q[second] <= 0):
                    raise ValueError("Replay second edge has no conditional support")
            new_second = tuple(x for x in design.edge_ids[second] if x not in self._seen)
            if new_second:
                self._read(new_second, "second_edge")
            missing = prepared.support_budget - len(self._seen)
            remaining = tuple(x for x in prepared.active_endpoint_ids if x not in self._seen)
            if exact_history is None:
                indices = rng.choice(len(remaining), size=missing, replace=False)
                padding = tuple(remaining[int(i)] for i in indices)
            else:
                padding = tuple(exact_history[2])
                if (len(padding) != missing or len(set(padding)) != missing
                        or not set(padding) <= set(remaining)):
                    raise ValueError("Replay padding does not complete the same endpoint budget")
            if padding:
                self._read(padding, "padding")
            final_ids = tuple(sorted(self._seen))
            g = padding_probability(design, final_ids, pilot, second)
            history_probability = float(q[second] * g / n_edges)
            if not np.isfinite(history_probability) or history_probability <= 0:
                raise ArithmeticError("Acquired history has invalid actual probability")
        final_ids = tuple(sorted(self._seen))
        if len(final_ids) != prepared.support_budget:
            raise ArithmeticError("Acquisition did not observe exactly the fixed budget")
        final_request = _identity({"acquisition": self.acquisition_identity,
            "prepared": prepared.identity, "ids": final_ids, "stage": "final"})
        observation = AdaptiveCounts(design.fingerprint, final_ids, SIX_GENE_IDS,
            np.stack([self._seen[x] for x in final_ids]), prepared.identity,
            final_request, "final")
        validate_counts(prepared, observation, stage="final")
        self._event("FINAL_OBSERVATION_SEALED", endpoint_ids=final_ids,
                    request_identity=final_request)
        prediction = reconstruct_final(prepared, observation, self.score_pilot)
        if q is not None and not np.array_equal(
                prediction.conditional_probabilities[pilot], q):
            raise ArithmeticError("Pilot law changed after the second RNA read")
        self._event("FINAL_RB_RECONSTRUCTED", final_set_probability=prediction.probability)
        return AcquisitionResult(observation, prediction, tuple(self._events),
            self.policy_identity, mode, pilot, second, history_probability,
            law_identity, len(final_ids))
