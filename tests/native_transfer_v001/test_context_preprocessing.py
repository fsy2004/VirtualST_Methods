"""Necessary invented H/context/panel boundary checks; no real data or core solve."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_transfer_v001.context import make_context, native_support_vectors
from virtualst.native_transfer_v001.preprocessing import (NativePreprocessor, build_boundary,
                                                         fit_preprocessing, select_panel)


AUDIT = {"atomic_case_constructions": 0, "truth_proxy_constructions": 0}


def case(name, features, *, counts=None, observed=None, masses=None, patient=None):
    features = torch.tensor(features, dtype=torch.float64)
    n = features.shape[0]
    targets = None if counts is None else torch.tensor(counts, dtype=torch.float64)
    mask = None if targets is None else (~torch.isnan(targets) if observed is None else torch.tensor(observed, dtype=torch.bool))
    AUDIT["atomic_case_constructions"] += 1
    return AtomicCase(name, patient or name + "-patient", features,
                      torch.arange(n), torch.arange(n),
                      torch.ones(n, dtype=torch.float64) if masses is None else torch.tensor(masses, dtype=torch.float64),
                      n, targets, mask, tuple(name + ":s" + str(i) for i in range(n)), feature_identity="invented-basis")


def subset(source, order, *, mass_factor=1.0, support_ids=None):
    rows, columns, weights = [], [], []
    for new, old in enumerate(order):
        selected = source.row == old
        rows.extend([new] * int(selected.sum()))
        columns.extend(source.col[selected].tolist())
        weights.extend((source.weight[selected] * mass_factor).tolist())
    AUDIT["atomic_case_constructions"] += 1
    return AtomicCase(source.case_id, source.patient_id, source.features,
                      torch.tensor(rows, dtype=torch.int64), torch.tensor(columns, dtype=torch.int64),
                      torch.tensor(weights, dtype=torch.float64), len(order),
                      support_ids=tuple(source.support_ids[i] for i in order) if support_ids is None else support_ids,
                      feature_identity=source.feature_identity)


class TruthThrower:
    def __init__(self, source):
        self.source = source
        AUDIT["truth_proxy_constructions"] += 1

    def __getattr__(self, name):
        if name in ("targets", "observed", "counts", "row_mass", "without_truth"):
            raise AssertionError("H-only path touched truth or a target-aware helper: " + name)
        return getattr(self.source, name)


class ContextPreprocessingTests(unittest.TestCase):
    def test_atomic_normalization_duplicate_coo_mass_and_no_truth(self):
        h = torch.tensor([[3., 0.], [0., 4.], [0., 0.]], dtype=torch.float64, requires_grad=True)
        AUDIT["atomic_case_constructions"] += 1
        source = AtomicCase("pool", "pool-p", h, torch.tensor([0, 0, 0, 1, 1]),
                            torch.tensor([0, 0, 1, 1, 2]), torch.tensor([1., 2., 1., 2., 1.]),
                            2, support_ids=("left", "right"), feature_identity="invented-basis")
        proxy, cost = TruthThrower(source), {}
        v, mass = native_support_vectors(proxy, cost=cost)
        torch.testing.assert_close(v, torch.tensor([[.75, .25], [0., 2 / 3]], dtype=torch.float64))
        torch.testing.assert_close(mass, torch.tensor([4., 3.], dtype=torch.float64))
        self.assertFalse(v.requires_grad)
        self.assertEqual(v.dtype, torch.float64)
        pack = make_context(proxy, context_size=2, cost=cost)
        pack.validate_query(proxy, v, mass)
        self.assertEqual(cost, {"support_aggregation_calls": 2, "context_calls": 1})
        scaled = subset(source, [0, 1], mass_factor=2)
        v2, mass2 = native_support_vectors(TruthThrower(scaled))
        torch.testing.assert_close(v2, v)
        torch.testing.assert_close(mass2, mass * 2)
        with self.assertRaisesRegex(ValueError, "masses differ"):
            pack.validate_query(scaled, v2, mass2)

    def test_fixed_full_inventory_context_survives_reorder_and_subsets(self):
        source = case("query", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1, 0]], masses=[1, 2, 3, 4])
        pack = make_context(TruthThrower(source), context_size=2)
        expected = tuple(sorted(source.support_ids, key=lambda name: (
            sha256(f"native-transfer-context-v001|20261018|query|{name}".encode()).hexdigest(), name))[:2])
        self.assertEqual(pack.chosen_ids, expected)
        self.assertEqual(pack.metadata()["support_ids"], list(source.support_ids))
        for order in ([3, 1], [1], [2, 0, 3, 1]):
            query = subset(source, order)
            vectors, mass = native_support_vectors(TruthThrower(query))
            pack.validate_query(TruthThrower(query), vectors, mass)
        with self.assertRaisesRegex(ValueError, "fewer supports"):
            make_context(source)  # actual default16 does not duplicate padding
        unknown = subset(source, [0], support_ids=("unknown",))
        with self.assertRaisesRegex(ValueError, "absent"):
            pack.validate_query(unknown, *native_support_vectors(unknown))
        pack.mean.add_(.1)
        with self.assertRaisesRegex(ValueError, "mean"):
            pack.metadata()

    def test_s_only_panel_schema_full_assay_anchor_mask_and_nuisance(self):
        genes = ("z", "b", "a", "missing")
        a = case("a-case", [[1, 0, 0], [0, 1, 0]], masses=[2, 1],
                 counts=[[2, 4, 4, 1000], [0, 0, float("nan"), 1000]])
        b = case("b-case", [[0, 1, 0], [0, 0, 1]], masses=[1, 3],
                 counts=[[6, 4, 4, float("nan")], [2, 0, 0, float("nan")]])
        contexts = {c.case_id: make_context(c, context_size=2) for c in (a, b)}
        chosen, metadata = select_panel((a, b), genes, panel_size=3)
        self.assertEqual(chosen, ("a", "z", "b"))
        payload = {"schema": "virtualst.fusion.fit_panel.v001", "training_case_ids": [a.case_id, b.case_id],
                   "patient_ids": [a.patient_id, b.patient_id], "gene_ids": list(chosen),
                   "rule": "case_equal_observed_native_mean_descending_lexical_ties", "size": 3}
        payload["identity"] = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(metadata, payload)
        self.assertEqual(len(metadata), 7)
        cost = {}
        boundary = build_boundary((a, b), genes, contexts, panel_size=3, cost=cost)
        self.assertEqual(boundary.panel_metadata, metadata)
        self.assertEqual(boundary.report["full_assay_inventory"]["gene_ids"], list(genes))
        self.assertNotIn("full_assay_inventory", metadata)
        self.assertEqual(boundary.case_row_slices, {"a-case": slice(0, 2), "b-case": slice(2, 4)})
        self.assertEqual(boundary.cases, (a, b))
        expected_q = []
        for gene in chosen:
            column, num, den = genes.index(gene), 0., 0.
            for source in (a, b):
                nobs = sum(int(source.observed[:, genes.index(g)].sum()) for g in chosen)
                for row in range(source.n_supports):
                    if bool(source.observed[row, column]):
                        w = len(chosen) / (2 * nobs)
                        mass = float(source.weight[row])
                        num += w * mass * float(source.targets[row, column])
                        den += w * mass * mass
            expected_q.append(num / den)
        torch.testing.assert_close(boundary.q, torch.tensor(expected_q, dtype=torch.float64))
        self.assertEqual(int(torch.isnan(boundary.targets).sum()), 1)
        self.assertEqual(int((boundary.weights == 0).sum()), 1)
        torch.testing.assert_close(boundary.nuisance, torch.tensor([[2, 0], [1, 0], [0, 1], [0, 3]], dtype=torch.float64))
        self.assertEqual(cost, {"boundary_calls": 1, "panel_calls": 1, "preprocessing_calls": 1,
                                "support_aggregation_calls": 4, "preprocessing_svd_calls": 2})
        self.assertEqual(boundary.report["costs"], cost)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            select_panel((a, b), genes, panel_size=4)
        with self.assertRaisesRegex(ValueError, "align"):
            select_panel((a, b), genes[:-1], panel_size=3)

    def test_panel_case_equal_means_lexical_ties_and_boundary_exclusion(self):
        genes = ("b", "a", "z")
        a = case("small", [[1, 0], [0, 1]], counts=[[4, 4, 0], [0, 0, 0]])
        b = case("large", [[1, 0], [0, 1], [1, 1]], counts=[[2, 2, 100], [2, 2, 100], [2, 2, 100]])
        self.assertEqual(select_panel((a,), genes, panel_size=2)[0], ("a", "b"))
        selected, metadata = select_panel((a, b), genes, panel_size=2)
        self.assertEqual(selected, ("z", "a"))
        self.assertEqual(metadata["training_case_ids"], ["small", "large"])
        # Excluded b cannot affect the a-only selection, nor is b an ancestor.
        only = select_panel((a,), genes, panel_size=2)[1]
        self.assertEqual(only["patient_ids"], [a.patient_id])

    def test_failed_boundary_keeps_costs_of_executed_work(self):
        a = case("cost-a", [[1, 0], [0, 1]], counts=[[1], [2]])
        b = case("cost-b", [[1, 0], [0, 1]], counts=[[3], [4]])
        a_context = make_context(a, context_size=2)
        b_context = make_context(b, context_size=2)
        cost = {}
        with self.assertRaisesRegex(ValueError, "identity differs"):
            build_boundary((a, b), ("gene",), {a.case_id: b_context, b.case_id: a_context}, panel_size=1, cost=cost)
        # Panel and first pooling really ran before the context failure; no SVD did.
        self.assertEqual(cost, {"boundary_calls": 1, "panel_calls": 1,
                                "preprocessing_calls": 1, "support_aggregation_calls": 1})

    def test_h_only_full_rank_retention_rms_state_and_beta_gradients(self):
        cases = (case("p", [[1, 0, 0, 0], [0, 1, 0, 0]]),
                 case("r", [[1, 0, 0, 0], [-1, 0, 0, 0]]),
                 case("s", [[0, 1, 0, 0], [0, -1, 0, 0]]))
        contexts = {c.case_id: make_context(TruthThrower(c), context_size=2) for c in cases}
        cost = {}
        preprocessing = fit_preprocessing(tuple(TruthThrower(c) for c in cases), contexts, cost=cost)
        self.assertEqual(cost, {"preprocessing_calls": 1, "support_aggregation_calls": 3, "preprocessing_svd_calls": 2})
        between, within = [], []
        for source in cases:
            mass, b, w = preprocessing.query_components(TruthThrower(source), contexts[source.case_id])
            between.append(b[0] / mass[0])
            within.append(w / mass[:, None])
        self.assertAlmostEqual(float(torch.stack(between).square().sum(dim=1).mean()), 1., places=12)
        self.assertAlmostEqual(float(torch.cat(within).square().sum(dim=1).mean()), 1., places=12)
        for branch in ("between", "within"):
            singular = getattr(preprocessing, branch + "_singular_values")
            report = preprocessing.metadata()[branch]
            self.assertEqual(getattr(preprocessing, branch + "_basis").shape[1], int((singular > report["tolerance"]).sum()))
        bb = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        bw = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
        design = preprocessing.design(TruthThrower(cases[0]), contexts[cases[0].case_id], bb, bw)
        gradients = torch.autograd.grad(design.square().sum(), (bb, bw))
        self.assertTrue(all(bool(torch.isfinite(g)) and float(g) > 0 for g in gradients))
        restored = NativePreprocessor.from_state(preprocessing.metadata(), preprocessing.state_dict())
        self.assertEqual(restored.metadata(), preprocessing.metadata())
        torch.testing.assert_close(restored.design(cases[0], contexts[cases[0].case_id], bb, bw), design)
        state = preprocessing.state_dict()
        state["mbar"][0] += 1
        with self.assertRaisesRegex(ValueError, "array identity"):
            NativePreprocessor.from_state(preprocessing.metadata(), state)
        with self.assertRaisesRegex(ValueError, "explicit"):
            preprocessing.query_components(cases[0], None)
        # Fitting support count is exact; a large inventory is lawful only at query.
        with self.assertRaisesRegex(ValueError, "equal context_size"):
            fit_preprocessing((cases[0],), {cases[0].case_id: make_context(cases[0], context_size=1)})

    def test_empty_branches_duplicate_patient_and_fixed_query_mean(self):
        cases = (case("empty-a", [[1, 0], [1, 0]]), case("empty-b", [[1, 0], [1, 0]]))
        contexts = {c.case_id: make_context(c, context_size=2) for c in cases}
        preprocessing = fit_preprocessing(cases, contexts)
        self.assertEqual(preprocessing.feature_count, 1)
        self.assertEqual(float(preprocessing.between_scale), 0.)
        self.assertEqual(float(preprocessing.within_scale), 0.)
        restored = NativePreprocessor.from_state(preprocessing.metadata(), preprocessing.state_dict())
        self.assertEqual(restored.metadata(), preprocessing.metadata())
        duplicate = case("duplicate", [[1, 0], [0, 1]], patient=cases[0].patient_id)
        with self.assertRaisesRegex(ValueError, "one case per patient"):
            fit_preprocessing((cases[0], duplicate), (contexts[cases[0].case_id], make_context(duplicate, context_size=2)))
        training = (case("train-a", [[1, 0], [0, 1]]), case("train-b", [[-1, 0], [0, -1]]))
        training_contexts = {c.case_id: make_context(c, context_size=2) for c in training}
        preprocessor = fit_preprocessing(training, training_contexts)
        query = case("new", [[1, 0], [0, 1], [-1, 0]], masses=[2, 3, 4])
        context = make_context(TruthThrower(query), context_size=2)
        full = preprocessor.design(TruthThrower(query), context, 1., 1.)
        order = [2, 0]
        partial = preprocessor.design(TruthThrower(subset(query, order)), context, 1., 1.)
        torch.testing.assert_close(partial, full[order], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
