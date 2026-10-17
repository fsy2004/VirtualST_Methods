"""Invented computational checks; no scientific payload or efficacy claim."""
from __future__ import annotations

import copy
import json
import unittest

import torch

from virtualst.fused_native_v001.contracts import AtomicCase, AtomicCaseTorch, validate_cases
from virtualst.fused_native_v001.reference import ReferenceBank


def make_case(case_id="a", patient_id="p1", *, targets=None, features=None, weight=None, **kwargs):
    if features is None:
        features = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)
    if weight is None:
        weight = torch.tensor([1., 1., 2.], dtype=torch.float64)
    if targets is None:
        targets = torch.tensor([[0., float("nan")], [8., 4.]], dtype=torch.float64)
    return AtomicCase(case_id, patient_id, features,
                      torch.tensor([0, 0, 1], dtype=torch.int64),
                      torch.tensor([0, 1, 1], dtype=torch.int64), weight, 2,
                      targets, ~torch.isnan(targets), **kwargs)


class ContractReferenceTests(unittest.TestCase):
    def test_sparse_aggregation_and_h_only_preserve_graph(self):
        features = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64, requires_grad=True)
        case = make_case(features=features)
        self.assertIs(AtomicCase, AtomicCaseTorch)
        h_only = case.without_truth()
        self.assertIs(h_only.features, features)
        self.assertIsNone(h_only.targets)
        self.assertIsNone(h_only.observed)
        torch.testing.assert_close(case.row_mass, torch.tensor([2., 2.], dtype=torch.float64))
        torch.testing.assert_close(h_only.aggregate(features), torch.tensor([[1., 2.], [0., 4.]], dtype=torch.float64))
        h_only.aggregate(features).sum().backward()
        torch.testing.assert_close(features.grad, torch.tensor([[1., 1.], [3., 3.]], dtype=torch.float64))

    def test_independent_feature_weight_count_precision(self):
        features = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float32, requires_grad=True)
        case = make_case(features=features)
        self.assertEqual(case.targets.dtype, torch.float64)
        self.assertEqual(case.aggregate(features).dtype, torch.float32)
        bank = ReferenceBank.from_cases([case], ["g1", "g2"])
        self.assertEqual(bank.base_keys.dtype, torch.float32)
        self.assertEqual(bank.values.dtype, torch.float64)
        self.assertEqual(bank.gene_scale.dtype, torch.float64)
        case.aggregate(features).sum().backward()
        self.assertIsNotNone(features.grad)

    def test_observed_zero_and_missing_are_distinct(self):
        case = make_case()
        bank = ReferenceBank.from_cases([case], ["g1", "g2"])
        self.assertTrue(bank.value_mask[0, 0].item())
        self.assertEqual(bank.values[0, 0].item(), -1.)
        self.assertFalse(bank.value_mask[0, 1].item())
        self.assertEqual(bank.values[0, 1].item(), 0.)
        invalid = case.targets.clone()
        invalid[0, 1] = 0.
        with self.assertRaisesRegex(ValueError, "NaN/False"):
            AtomicCase("bad", "p", case.features, case.row, case.col, case.weight, 2, invalid, case.observed)

    def test_invalid_sparse_counts_and_ids_are_rejected(self):
        for change in ({"weight": torch.tensor([1., -1., 2.], dtype=torch.float64)},
                       {"weight": torch.tensor([0., 0., 2.], dtype=torch.float64)},
                       {"weight": torch.ones(3, dtype=torch.float64, requires_grad=True)},
                       {"support_ids": ("same", "same")},
                       {"case_id": " bad"},
                       {"targets": torch.tensor([[.5, 0.], [1., 2.]], dtype=torch.float64)}):
            with self.subTest(change=tuple(change)):
                with self.assertRaises((ValueError, TypeError)):
                    make_case(**change)
        case = make_case()
        with self.assertRaisesRegex(TypeError, "int64"):
            AtomicCase("bad", "p", case.features, case.row.int(), case.col, case.weight, 2)
        if torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "device"):
                AtomicCase("bad", "p", case.features.cuda(), case.row, case.col, case.weight, 2)

    def test_duplicate_measurement_and_derived_factors_are_rejected(self):
        first = make_case(measurement_id="native_origin")
        alias = make_case("b", "p2", measurement_id="native_origin")
        with self.assertRaisesRegex(ValueError, "measurement"):
            validate_cases([first, alias], require_truth=True)
        with self.assertRaisesRegex(ValueError, "derived"):
            validate_cases([make_case(derived_observation=True)], require_truth=True)

    def test_feature_identity_is_common_recipe_not_case_value_hash(self):
        first = make_case(feature_identity="h_recipe_v1")
        second = make_case("b", "p2", feature_identity="h_recipe_v1",
                           features=torch.full((2, 2), 42., dtype=torch.float64))
        bank = ReferenceBank.from_cases([first, second], ["g1", "g2"])
        self.assertEqual(bank.feature_identities, ("h_recipe_v1",))
        self.assertEqual(bank.metadata()["case_ids"], ["a", "a", "b", "b"])
        self.assertEqual(bank.metadata()["support_ids"], ["a:0", "a:1", "b:0", "b:1"])
        different_basis = make_case("c", "p3", feature_identity="h_recipe_v2")
        with self.assertRaisesRegex(ValueError, "recipe/basis"):
            validate_cases([first, different_basis], require_truth=True)
        with self.assertRaisesRegex(ValueError, "recipe/basis"):
            ReferenceBank.from_cases([first, different_basis], ["g1", "g2"])

    def test_all_missing_case_is_legal(self):
        case = make_case(targets=torch.full((2, 2), float("nan"), dtype=torch.float64))
        self.assertEqual(len(validate_cases([case], require_truth=True)), 1)
        bank = ReferenceBank.from_cases([case], ["g1", "g2"])
        self.assertFalse(bank.value_mask.any().item())
        torch.testing.assert_close(bank.gene_scale, torch.full((2,), 1e-6, dtype=torch.float64))
        torch.testing.assert_close(bank.values, torch.zeros((2, 2), dtype=torch.float64))

    def test_patient_equal_scale_and_complete_patient_exclusion(self):
        # p1 has two cases, p2 one: equal patients, not equal cases or supports.
        cases = [make_case("a", "p1", targets=torch.full((2, 2), 4., dtype=torch.float64)),
                 make_case("b", "p1", targets=torch.full((2, 2), 8., dtype=torch.float64)),
                 make_case("c", "p2", targets=torch.full((2, 2), 20., dtype=torch.float64))]
        bank = ReferenceBank.from_cases(cases, ["g1", "g2"])
        torch.testing.assert_close(bank.gene_scale, torch.full((2,), 6.5, dtype=torch.float64))
        own_excluded = bank.view("p1")
        self.assertEqual(own_excluded.case_ids, ("c", "c"))
        self.assertEqual(own_excluded.patient_ids, ("p2", "p2"))
        self.assertEqual(own_excluded.effective_fit_case_ids, ("c",))
        self.assertEqual(own_excluded.effective_fit_patient_ids, ("p2",))
        torch.testing.assert_close(own_excluded.gene_scale, torch.full((2,), 10., dtype=torch.float64))
        torch.testing.assert_close(own_excluded.values, torch.zeros((2, 2), dtype=torch.float64))
        altered = [make_case("a", "p1", targets=torch.full((2, 2), 4000., dtype=torch.float64)),
                   make_case("b", "p1", targets=torch.full((2, 2), 8000., dtype=torch.float64)), cases[2]]
        altered_view = ReferenceBank.from_cases(altered, ["g1", "g2"]).view("p1")
        torch.testing.assert_close(altered_view.values, own_excluded.values, rtol=0, atol=0)
        torch.testing.assert_close(altered_view.gene_scale, own_excluded.gene_scale, rtol=0, atol=0)
        self.assertEqual(bank.allowed("p1").tolist(), [False, False, False, False, True, True])

    def test_masked_gene_scale_uses_observed_patients_only(self):
        first = make_case(targets=torch.tensor([[0., float("nan")], [8., float("nan")]], dtype=torch.float64))
        second = make_case("b", "p2", targets=torch.tensor([[20., 6.], [20., 6.]], dtype=torch.float64))
        bank = ReferenceBank.from_cases([first, second], ["g1", "g2"])
        torch.testing.assert_close(bank.gene_scale, torch.tensor([6., 3.], dtype=torch.float64))
        excluded = bank.view("p2")
        torch.testing.assert_close(excluded.gene_scale, torch.tensor([2., 1e-6], dtype=torch.float64))
        self.assertFalse(excluded.value_mask[:, 1].any().item())

    def test_single_patient_empty_view_and_new_patient_default(self):
        bank = ReferenceBank.from_cases([make_case()], ["g1", "g2"])
        empty = bank.view("p1")
        self.assertEqual(empty.base_keys.shape, (0, 2))
        self.assertEqual(empty.values.shape, (0, 2))
        self.assertEqual(empty.value_mask.shape, (0, 2))
        self.assertEqual(empty.effective_fit_case_ids, ())
        self.assertEqual(empty.effective_fit_patient_ids, ())
        torch.testing.assert_close(empty.gene_scale, torch.full((2,), 1e-6, dtype=torch.float64))
        new = bank.view("new_patient")
        torch.testing.assert_close(new.values, bank.values, rtol=0, atol=0)
        torch.testing.assert_close(new.gene_scale, bank.gene_scale, rtol=0, atol=0)
        self.assertEqual(new.effective_fit_patient_ids, ("p1",))

    def test_detached_owned_reference_and_operator(self):
        features = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64, requires_grad=True)
        weight = torch.tensor([1., 1., 2.], dtype=torch.float64)
        case = make_case(features=features, weight=weight)
        weight.fill_(9.)
        torch.testing.assert_close(case.row_mass, torch.tensor([2., 2.], dtype=torch.float64))
        bank = ReferenceBank.from_cases([case], ["g1", "g2"])
        keys = bank.base_keys.clone()
        with torch.no_grad():
            features.fill_(50.)
        torch.testing.assert_close(bank.base_keys, keys, rtol=0, atol=0)
        for tensor in bank.state_dict().values():
            self.assertFalse(tensor.requires_grad)
            self.assertIsNone(tensor.grad_fn)
        exported = bank.state_dict()
        exported["values"].fill_(99.)
        self.assertFalse(torch.equal(exported["values"], bank.values))

    def test_safe_state_roundtrip_and_tamper_rejection(self):
        bank = ReferenceBank.from_cases([make_case(), make_case("b", "p2")], ["g1", "g2"])
        metadata, state = bank.metadata(), bank.state_dict()
        self.assertEqual(json.loads(json.dumps(metadata, allow_nan=False)), metadata)
        restored = ReferenceBank.from_state(metadata, state)
        self.assertEqual(restored.identity, bank.identity)
        for patient in (None, "p1", "p2", "new"):
            left, right = bank.view(patient), restored.view(patient)
            torch.testing.assert_close(left.base_keys, right.base_keys, rtol=0, atol=0)
            torch.testing.assert_close(left.values, right.values, rtol=0, atol=0)
            torch.testing.assert_close(left.gene_scale, right.gene_scale, rtol=0, atol=0)
        self.assertFalse(any(any(term in key.lower() for term in ("target", "optimizer", "posterior")) for key in state))
        self.assertTrue(all("p1" not in key and "p2" not in key for key in state))
        bad_state = {key: value.clone() for key, value in state.items()}
        bad_state["base_keys"][0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            ReferenceBank.from_state(metadata, bad_state)
        bad_state = dict(state, raw_targets=torch.ones(1))
        with self.assertRaisesRegex(ValueError, "undeclared"):
            ReferenceBank.from_state(metadata, bad_state)
        bad_metadata = copy.deepcopy(metadata)
        bad_metadata["fitted_case_ids"] = ["unfitted", "b"]
        with self.assertRaises(ValueError):
            ReferenceBank.from_state(bad_metadata, state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
