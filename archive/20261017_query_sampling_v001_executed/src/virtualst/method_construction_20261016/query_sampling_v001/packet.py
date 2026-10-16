"""Fixed geometry-only graph packets and equal-active-support padded SRS.

These finite acquisition laws change how the unchanged native edge query is
observed. They never inspect counts, missingness, features, or fitted outcomes.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from types import MappingProxyType

import numpy as np

from .geometry import CompiledDesign, FiniteObservationDesign, compile_finite_design


PACKET_RULE = "native4x4-fivecycles-else-greedy-induced-edges-activepad-Bmin4-finalS-rb-v001"
PADDED_SRS_RULE = "native4x4-srswor-mmin2-activepad-Bmin4-finalS-rb-v001"
_CYCLES = ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2))
_PADDING_RULE = "uniform-without-replacement-from-remaining-original-active-supports"


def _base(base):
    if not isinstance(base, CompiledDesign):
        raise ValueError("acquisition compilation requires a CompiledDesign base geometry")
    return base


def _slot(base, index):
    x, y = (int(v) for v in base.native_grid_xy[index])
    tx, ty = base.tile_key
    return 4 * (y - 4 * ty) + x - 4 * tx


def active_support_ids(base):
    """Original active native IDs in local row-major lattice-slot order."""
    _base(base)
    indices = sorted({int(i) for edge in base.edges for i in edge}, key=lambda i: _slot(base, i))
    return tuple(base.support_ids[i] for i in indices)


def packet_partition(base):
    """Partition every original edge once, using the frozen complete/greedy rule."""
    _base(base)
    if not base.available:
        return ()
    if base.n_supports == 16 and base.n_edges == 24:
        by_slots = {tuple(sorted((_slot(base, int(a)), _slot(base, int(b))))): e
                    for e, (a, b) in enumerate(base.edges)}
        packets = []
        for x, y in _CYCLES:
            a, b, c, d = 4 * y + x, 4 * y + x + 1, 4 * (y + 1) + x, 4 * (y + 1) + x + 1
            packets.append(tuple(sorted(by_slots[tuple(sorted(edge))]
                                        for edge in ((a, b), (a, c), (b, d), (c, d)))))
        used = {e for packet in packets for e in packet}
        # Base edge order is canonical lexicographic native-ID pair order.
        remaining = tuple(e for e in range(base.n_edges) if e not in used)
        if len(remaining) != 4:
            raise ValueError("complete native tile five-cycle partition must leave four edges")
        packets.extend((remaining[:2], remaining[2:]))
        result = tuple(packets)
    else:
        active = tuple(sorted({int(i) for edge in base.edges for i in edge}, key=lambda i: _slot(base, i)))
        budget = min(4, len(active))
        candidates = []
        for size in range(2, budget + 1):
            for vertices in combinations(active, size):
                vertex_set = set(vertices)
                induced = frozenset(e for e, (a, b) in enumerate(base.edges)
                                    if int(a) in vertex_set and int(b) in vertex_set)
                if induced:
                    candidates.append((size, tuple(_slot(base, i) for i in vertices), induced))
        unassigned = set(range(base.n_edges))
        packets = []
        while unassigned:
            # Minimize this tuple to maximize remaining induced edges first.
            best = min(candidates, key=lambda c: (-len(c[2] & unassigned), c[0], c[1]))
            packet = tuple(sorted(best[2] & unassigned))
            if not packet:
                raise ValueError("greedy native packet construction failed to assign an edge")
            packets.append(packet)
            unassigned.difference_update(packet)
        result = tuple(packets)
    flattened = tuple(e for packet in result for e in packet)
    if sorted(flattened) != list(range(base.n_edges)):
        raise ValueError("packet construction must partition the unchanged original edges exactly once")
    if any(len({name for e in packet for name in base.edge_ids[e]}) > 4 for packet in result):
        raise ValueError("native edge packet exceeds four endpoints")
    return result


def _padded_rows(base, states_and_probabilities):
    active = active_support_ids(base)
    budget = min(4, len(active))
    states, probabilities, observations = [], [], []
    for state, state_p in states_and_probabilities:
        endpoints = {name for e in state for name in base.edge_ids[e]}
        remaining = tuple(name for name in active if name not in endpoints)
        need = budget - len(endpoints)
        multiplicity = comb(len(remaining), need)
        probability = state_p / multiplicity
        for padding in combinations(remaining, need):
            states.append(state)
            probabilities.append(float(probability))
            observations.append(tuple(sorted(endpoints.union(padding))))
    return tuple(states), np.asarray(probabilities, dtype=np.float64), tuple(observations)


def compile_packet_design(base):
    """Sample size-proportional packets, pad uniformly, then condition on final S."""
    _base(base)
    packets = packet_partition(base)
    law = ((packet, Fraction(len(packet), base.n_edges)) for packet in packets)
    states, probabilities, observations = _padded_rows(base, law)
    return compile_finite_design(base, states, probabilities, rule=PACKET_RULE,
                                 observed_endpoint_sets=observations)


def compile_padded_srs_design(base):
    """Pad each original SRS history to the identical active-support budget."""
    _base(base)
    law = ((tuple(int(e) for e in draw), Fraction(1, base.n_designs)) for draw in base.draws)
    states, probabilities, observations = _padded_rows(base, law)
    return compile_finite_design(base, states, probabilities, rule=PADDED_SRS_RULE,
                                 observed_endpoint_sets=observations)


def acquisition_metadata(design):
    """A reproducible, immutable geometry-only receipt, including rational p_h."""
    if not isinstance(design, FiniteObservationDesign) or design.rule not in (PACKET_RULE, PADDED_SRS_RULE):
        raise ValueError("metadata requires a fixed packet or padded-SRS design")
    base = design.base_geometry
    is_packet = design.rule == PACKET_RULE
    expected = compile_packet_design(base) if is_packet else compile_padded_srs_design(base)
    if expected.fingerprint != design.fingerprint:
        raise ValueError("design does not match the declared fixed acquisition rule")
    active = active_support_ids(base)
    budget = min(4, len(active))
    packets = packet_partition(base) if is_packet else ()
    probability_fractions = []
    for state in design.draws:
        n_endpoints = len({name for e in state for name in base.edge_ids[e]})
        denominator = comb(len(active) - n_endpoints, budget - n_endpoints)
        p = Fraction(len(state), base.n_edges) if is_packet else Fraction(1, base.n_designs)
        probability_fractions.append(str(p / denominator))
    cost_p = Counter()
    for cost, p in zip(design.support_costs, probability_fractions):
        cost_p[int(cost)] += Fraction(p)
    return MappingProxyType({
        "rule": design.rule, "geometry_fingerprint": base.fingerprint,
        "design_fingerprint": design.fingerprint, "query_id": base.query_id,
        "source_group": base.source_group, "geometry_input_id": base.geometry_input_id,
        "active_support_ids": active,
        "active_local_slots": tuple(_slot(base, base.support_ids.index(name)) for name in active),
        "support_budget": budget, "padding_rule": _PADDING_RULE,
        "partition_rule": ("five-disjoint-four-cycles-then-canonical-edge-lex-pairs"
                           if base.n_supports == 16 and base.n_edges == 24 else
                           "max-remaining-induced-edges-then-min-U-then-local-rowmajor-slot-lex")
                          if is_packet else None,
        "packets_edge_indices": packets,
        "packets_edge_ids": tuple(tuple(base.edge_ids[e] for e in packet) for packet in packets),
        "edge_partition_verified": True if is_packet else None,
        "probability_fractions": tuple(probability_fractions),
        "support_cost_probability_fractions": tuple((cost, str(p)) for cost, p in sorted(cost_p.items())),
        "n_histories": design.n_designs, "n_final_endpoint_sets": len(design.endpoint_groups),
        "uniform_edge_marginal_max_error": float(np.max(np.abs(design.probabilities @ design.ordinary_weights
                                                               - design.uniform_weights))) if base.available else 0.,
    })
