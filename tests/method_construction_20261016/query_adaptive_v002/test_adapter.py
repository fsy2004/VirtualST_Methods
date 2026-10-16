"""Behavior of fresh, finite two-stage access; invented rows only."""
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext
from virtualst.method_construction_20261016.query_adaptive_v002.contract import PreparedContext
from virtualst.method_construction_20261016.query_adaptive_v002.adapter import SequentialAcquisition


def fixture(points=None):
    points = [(x, y) for y in range(2) for x in range(3)] if points is None else points
    xy = np.asarray(points, dtype=np.int64)
    ids = tuple(f"{x}x{y}" for x, y in xy)
    design = compile_geometry(ids, xy, query_id="invented-tile", source_group="invented-held",
                              geometry_input_id="invented-native-catalogue")
    context = HOnlyQueryContext(design.fingerprint, ids,
        np.arange(len(ids)*8).reshape(-1, 8)/17, "invented-PCA8", "invented-H")
    prepared = PreparedContext(design, context)
    counts = {ident: np.arange(1, 7, dtype=float) + i for i, ident in enumerate(ids)}
    return prepared, counts


def raw_t(design, counts):
    return np.asarray([(counts[a][:2].sum()*counts[b][2:].sum()
                        + counts[b][:2].sum()*counts[a][2:].sum())/2
                       for a, b in design.edge_ids])


class StagedAssayBehavior(unittest.TestCase):
    def test_law_is_frozen_before_new_rows_and_unique_budget_is_exact(self):
        prepared, counts = fixture()
        calls, policies = [], []
        def observer(ids, *, stage, request_identity):
            calls.append((stage, ids, request_identity))
            return np.stack([counts[x] for x in ids])
        def score(i, pilot):
            policies.append((i, pilot.endpoint_ids, pilot.counts.shape))
            values = np.arange(1, prepared.design.n_edges+1, dtype=float)
            values[i] = 0.
            return values
        design = prepared.design
        i = 0
        f = next(j for j, ids in enumerate(design.edge_ids)
                 if j != i and len(set(ids) & set(design.edge_ids[i])) == 1)
        union = set(design.edge_ids[i]) | set(design.edge_ids[f])
        padding = (next(x for x in prepared.active_endpoint_ids if x not in union),)
        assay = SequentialAcquisition(prepared, score, observer,
            policy_identity="invented-frozen-policy", acquisition_identity="invented-acq")
        result = assay.run(np.random.default_rng(1), exact_history=(i, f, padding))
        self.assertEqual([x[0] for x in calls], ["pilot", "second_edge", "padding"])
        observed = [x for _, ids, _ in calls for x in ids]
        self.assertEqual(len(observed), len(set(observed)))
        self.assertEqual(len(observed), 4)
        self.assertEqual(result.unique_endpoints_observed, 4)
        self.assertEqual(result.mode, "exact_history_replay")
        events = [x["event"] for x in result.events]
        freeze = events.index("CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA")
        second_request = next(k for k, event in enumerate(result.events)
                              if event["event"] == "REQUEST_ISSUED"
                              and event["stage"] == "second_edge")
        self.assertLess(freeze, second_request)
        self.assertTrue(all(shape == (2, 6) for _, _, shape in policies))
        self.assertTrue(all(set(ids) <= set(result.observation.endpoint_ids)
                            for _, ids, _ in policies))
        self.assertGreater(result.history_probability, 0.)
        self.assertLessEqual(result.history_probability, result.prediction.probability + 1e-14)
        seen_edges = [v for edge, v in zip(design.edge_ids, raw_t(design, counts))
                      if set(edge) <= set(result.observation.endpoint_ids)]
        self.assertGreaterEqual(result.prediction.value, min(seen_edges)-1e-10)
        self.assertLessEqual(result.prediction.value, max(seen_edges)+1e-10)
        with self.assertRaises(RuntimeError):
            assay.run(np.random.default_rng(2))

    def test_observer_failure_consumes_attempt_without_retry(self):
        prepared, _ = fixture()
        calls = []
        def observer(ids, **kwargs):
            calls.append(ids)
            raise OSError("invented assay failure")
        assay = SequentialAcquisition(prepared, lambda *_: np.ones(prepared.design.n_edges),
            observer, policy_identity="p", acquisition_identity="a")
        with self.assertRaises(OSError):
            assay.run(np.random.default_rng(1))
        with self.assertRaises(RuntimeError):
            assay.run(np.random.default_rng(1))
        self.assertEqual(len(calls), 1)

    def test_census_reads_all_active_once_and_never_calls_policy(self):
        prepared, counts = fixture([(0, 0), (1, 0), (2, 0)])
        calls = []
        def observer(ids, **kwargs):
            calls.append((ids, kwargs["stage"]))
            return np.stack([counts[x] for x in ids])
        def forbidden(*_):
            raise AssertionError("Census policy must be bypassed")
        assay = SequentialAcquisition(prepared, forbidden, observer,
            policy_identity="p", acquisition_identity="census")
        result = assay.run(np.random.default_rng(1))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "census")
        self.assertEqual(set(calls[0][0]), set(prepared.active_endpoint_ids))
        self.assertAlmostEqual(result.prediction.value, raw_t(prepared.design, counts).mean())
        self.assertEqual(result.prediction.probability, 1.)
        self.assertEqual(result.history_probability, 1.)

    def test_policy_change_after_second_read_is_rejected(self):
        prepared, counts = fixture()
        changed = [False]
        def observer(ids, *, stage, **kwargs):
            if stage == "second_edge":
                changed[0] = True
            return np.stack([counts[x] for x in ids])
        def score(i, pilot):
            values = np.ones(prepared.design.n_edges)
            if changed[0]:
                values[(i+1) % len(values)] = 1e6
            values[i] = 0.
            return values
        assay = SequentialAcquisition(prepared, score, observer,
            policy_identity="mutated-invented-rule", acquisition_identity="a")
        with self.assertRaisesRegex(ArithmeticError, "law changed"):
            assay.run(np.random.default_rng(3))

    def test_invalid_padding_cannot_read_an_outside_endpoint(self):
        prepared, counts = fixture()
        calls = []
        def observer(ids, **kwargs):
            calls.extend(ids)
            return np.stack([counts[x] for x in ids])
        score = lambda i, _: np.asarray([0. if j == i else 1.
                                          for j in range(prepared.design.n_edges)])
        assay = SequentialAcquisition(prepared, score, observer,
            policy_identity="p", acquisition_identity="a")
        i = 0
        f = next(j for j in range(prepared.design.n_edges)
                 if j != i and len(set(prepared.design.edge_ids[j])
                                   & set(prepared.design.edge_ids[i])) == 1)
        with self.assertRaisesRegex(ValueError, "padding"):
            assay.run(np.random.default_rng(1), exact_history=(i, f, ("999x999",)))
        self.assertNotIn("999x999", calls)
        self.assertLessEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
