"""New constructed checks only: no fitting, solver, original data or old suite."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import unittest
from unittest import mock

import torch
from torch.nn import functional as F

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.reference import ReferenceBank
from virtualst.native_psd_v001.model import (
    NativePSDModel, PSD_ROUNDOFF_TOLERANCE_BY_DTYPE,
    QUADRATIC_ROUNDOFF_TOLERANCE_BY_DTYPE,
)
from virtualst.native_psd_v001.reference import reference_values


GENES = ("gene_zero", "gene_other", "gene_unsupported")
BASIS = "invented_common_raw_H_v001"


def case(case_id="query", patient_id="q", *, truth=False, dtype=torch.float64):
    h = torch.tensor([[1., 0., .2], [0., 1., -.2], [1., 1., .5], [-1., .3, .1]], dtype=dtype)
    y = torch.tensor([[0., 4., float("nan")], [8., float("nan"), float("nan")],
                      [2., 6., float("nan")]], dtype=torch.float64) if truth else None
    return AtomicCase(case_id, patient_id, h, torch.tensor([0, 0, 1, 1, 2, 2, 2]),
                      torch.tensor([0, 1, 1, 2, 0, 2, 3]),
                      torch.tensor([.2, .5, 1.2, .3, .1, .4, .7], dtype=dtype), 3,
                      y, None if y is None else ~torch.isnan(y), feature_identity=BASIS)


def fitting_cases(*, dtype=torch.float64):
    cases = [case(f"case_{i}", f"p{i}", truth=True, dtype=dtype) for i in range(3)]
    cases[1] = replace(cases[1], targets=torch.tensor([[4., 0., float("nan")],
                        [0., float("nan"), float("nan")], [12., 2., float("nan")]], dtype=torch.float64))
    cases[2] = replace(cases[2], targets=torch.tensor([[2., 8., float("nan")],
                        [6., float("nan"), float("nan")], [4., 10., float("nan")]], dtype=torch.float64))
    return cases


def dense_prediction(model, item, v=None):
    phi = model.encode(item)
    z = phi[:, None, :].expand(-1, len(GENES), -1)
    if model.reference_enabled:
        v = phi.new_zeros((phi.shape[0], len(GENES))) if v is None else v
        z = torch.cat((z, v[:, :, None]), dim=-1)
    atomic = model.epsilon_m + torch.einsum("jgk,gkl,jgl->jg", z, model.Q, z)
    return item.aggregate(atomic)


class PoisonBank:
    def __getattribute__(self, name):
        raise AssertionError(f"disabled bank accessed: {name}")


class HOnlyCase:
    """Deployment wrapper that makes any truth/trainer access fail immediately."""
    def __init__(self, item):
        self._item = item

    def __getattr__(self, name):
        if name not in {"features", "feature_identity", "patient_id", "row", "col",
                        "weight", "n_supports", "row_mass", "aggregate"}:
            raise AssertionError(f"non-H/W query access: {name}")
        return getattr(self._item, name)


class ModelReferenceTests(unittest.TestCase):
    def test_encode_recipe_gradient_common_seed_and_config(self):
        item = case(dtype=torch.float32)
        rng = torch.random.get_rng_state().clone()
        direct = NativePSDModel(3, GENES, hidden=4, reference_enabled=False)
        full = NativePSDModel(3, GENES, hidden=4)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(direct.adapter.weight, full.adapter.weight))
        self.assertTrue(torch.equal(direct.adapter.bias, full.adapter.bias))
        phi = direct.encode(item)
        expected = torch.cat((torch.ones((4, 1), dtype=torch.float64),
                              torch.tanh(direct.adapter(item.features.double())) / 2.), dim=1)
        self.assertTrue(torch.equal(phi, expected))
        phi[:, 1:].square().sum().backward()
        self.assertIsNotNone(direct.adapter.weight.grad)
        self.assertGreater(float(direct.adapter.weight.grad.abs().sum()), 0.)
        self.assertTrue(bool((phi.square().sum(1) <= 2.).all()))
        self.assertEqual(set(direct.state_dict()), {"Q", "adapter.weight", "adapter.bias"})
        self.assertEqual(set(direct.config()), {"input_dim", "gene_ids", "hidden", "seed",
                                              "epsilon_m", "reference_enabled", "dtype"})
        self.assertEqual(direct.config()["dtype"], "float64")
        rebuilt = NativePSDModel(**json.loads(json.dumps(direct.config())))
        self.assertTrue(torch.equal(direct.adapter.weight, rebuilt.adapter.weight))
        self.assertEqual(direct.Q.shape, (3, 5, 5))
        self.assertEqual(full.Q.shape, (3, 6, 6))

    def test_common_Q_positive_atomic_native_and_exact_off(self):
        item = case()
        direct = NativePSDModel(3, GENES, hidden=3, reference_enabled=False)
        full = NativePSDModel(3, GENES, hidden=3)
        gen = torch.Generator().manual_seed(41)
        B = torch.randn((3, 5, 5), generator=gen, dtype=torch.float64)
        Q = B @ B.transpose(-1, -2)
        full.set_Q(Q)
        direct.set_Q(Q[:, :4, :4].clone())
        bank = ReferenceBank.from_cases(fitting_cases(), GENES)
        v = reference_values(item, bank, GENES, 3)
        on = full.predict_mean(item, bank)
        self.assertTrue(torch.allclose(on, dense_prediction(full, item, v), atol=2e-14, rtol=2e-14))
        self.assertTrue(bool((on > 0).all()))
        with mock.patch("virtualst.native_psd_v001.model.reference_values", side_effect=AssertionError("off retrieval")) as retrieve:
            off = full.predict_mean(item, PoisonBank(), reference_enabled=False)
            same_direct = direct.predict_mean(item, PoisonBank(), reference_enabled=True)
            self.assertEqual(retrieve.call_count, 0)
        self.assertTrue(torch.equal(off, same_direct))
        self.assertTrue(torch.allclose(off, dense_prediction(full, item), atol=2e-14, rtol=2e-14))
        self.assertTrue(torch.equal(full.predict_mean(item, None), off))

    def test_H_only_common_basis_and_finite_adapter(self):
        model = NativePSDModel(3, GENES, hidden=2)
        model.expected_feature_identity = BASIS
        model.set_Q(torch.eye(4, dtype=torch.float64).repeat(3, 1, 1))
        query = HOnlyCase(case())
        bank = ReferenceBank.from_cases(fitting_cases(), GENES)
        self.assertTrue(torch.equal(model.predict_mean(query, bank), model.predict_mean(case(), bank)))
        with self.assertRaisesRegex(ValueError, "common basis"):
            model.encode(replace(case(), feature_identity="different_basis"))
        with self.assertRaises(ValueError):
            model.expected_feature_identity = "  not_trimmed"
        with torch.no_grad():
            model.adapter.weight[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "adapter state must be finite"):
            model.encode(query)
        with torch.no_grad():
            model.adapter.weight[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "adapter state must be finite"):
            model.encode(query)

    def test_Q_validation_retains_rank_and_roundoff_policy(self):
        self.assertEqual(PSD_ROUNDOFF_TOLERANCE_BY_DTYPE[torch.float64], 1e-10)
        self.assertEqual(QUADRATIC_ROUNDOFF_TOLERANCE_BY_DTYPE[torch.float32], 1e-5)
        model = NativePSDModel(3, GENES, hidden=1, reference_enabled=False)
        Q = torch.diag(torch.tensor([1., 1e-14], dtype=torch.float64)).repeat(3, 1, 1)
        model.set_Q(Q)
        self.assertTrue(torch.equal(model.Q, Q))
        Q[0, 0, 0] = 99.
        self.assertEqual(float(model.Q[0, 0, 0]), 1.)
        asymmetric = model.Q.clone()
        asymmetric[:, 0, 1] = 1e-12
        model.set_Q(asymmetric)
        self.assertTrue(torch.equal(model.Q, model.Q.transpose(-1, -2)))
        for bad in (torch.zeros((3, 3, 3), dtype=torch.float64),
                    model.Q.float(), torch.full_like(model.Q, float("nan")),
                    torch.tensor([[-1., 0.], [0., 1.]], dtype=torch.float64).repeat(3, 1, 1),
                    torch.tensor([[1., .1], [0., 1.]], dtype=torch.float64).repeat(3, 1, 1)):
            with self.assertRaises(ValueError):
                model.set_Q(bad)
        tiny = torch.zeros_like(model.Q)
        tiny[:, 0, 0] = -5e-11
        model.set_Q(tiny)
        self.assertTrue(torch.equal(model.Q, tiny))  # no eigenvalue truncation
        expected_floor = case().row_mass[:, None].expand(-1, 3) * model.epsilon_m
        self.assertTrue(torch.equal(model.predict_mean(case(), reference_enabled=False), expected_floor))
        with torch.no_grad():
            model.Q[:, 0, 0] = -1e-3
        with self.assertRaisesRegex(ValueError, "PSD"):
            model.predict_mean(case(), reference_enabled=False)

    def test_bounded_finite_metadata_and_invalid_constructor(self):
        model = NativePSDModel(3, GENES)
        report = {"status": "constructed_only", "selected_control": {"rho": .001},
                  "latest_head_certificate": {"gap": 0., "qualified": True}}
        model.fit_metadata = report
        report["status"] = "external_mutation"
        self.assertEqual(model.fit_metadata["status"], "constructed_only")
        returned = model.fit_metadata
        returned["status"] = "returned_mutation"
        self.assertEqual(model.fit_metadata["status"], "constructed_only")
        for invalid in ({"x": float("nan")}, {"x": torch.zeros(1)}, {"x": "a" * 65536}, {1: "integer_key"}):
            with self.assertRaises((ValueError, TypeError)):
                model.fit_metadata = invalid
        for kwargs in ({"hidden": 0}, {"reference_enabled": 1}, {"seed": True},
                       {"epsilon_m": 0.}, {"dtype": "float16"},
                       {"epsilon_m": 1e-300, "dtype": "float32"}):
            with self.assertRaises((ValueError, TypeError)):
                NativePSDModel(3, GENES, **kwargs)

    def test_fixed_rawH_masked_retrieval_and_mixed_bank_dtype(self):
        query = case(dtype=torch.float32)
        bank = ReferenceBank.from_cases(fitting_cases(dtype=torch.float32), GENES)
        self.assertEqual(bank.base_keys.dtype, torch.float32)
        self.assertEqual(bank.values.dtype, torch.float64)
        got = reference_values(query, bank, GENES, 4, dtype=torch.float64, gene_chunk=1)
        view = bank.view(query.patient_id)
        weight = torch.softmax(2. * (F.normalize(query.features.double(), dim=1) @ F.normalize(view.base_keys.double(), dim=1).T).clamp(-1., 1.), dim=1)
        denominator = weight @ view.value_mask.double()
        numerator = weight @ torch.where(view.value_mask, 1. + view.values, torch.zeros_like(view.values))
        r = torch.where(denominator > 0, numerator / denominator.clamp_min(torch.finfo(torch.float64).tiny), torch.zeros_like(numerator))
        expected = torch.sqrt(r / (1. + r))
        self.assertTrue(torch.allclose(got, expected, atol=2e-15, rtol=2e-15))
        self.assertTrue(torch.equal(got[:, 2], torch.zeros(4, dtype=torch.float64)))
        self.assertFalse(got.requires_grad)
        self.assertTrue(bool(((got >= 0) & (got <= 1)).all()))
        model = NativePSDModel(3, GENES, hidden=4)
        with torch.no_grad():
            model.adapter.weight.add_(100.)
            model.Q.fill_(5.)
        self.assertTrue(torch.equal(got, reference_values(query, bank, GENES, 4, dtype=torch.float64, gene_chunk=1)))
        self.assertTrue(torch.allclose(got, reference_values(query, bank, GENES, 4, dtype=torch.float64), atol=2e-15, rtol=2e-15))
        h = query.features.clone().requires_grad_()
        self.assertFalse(reference_values(replace(query, features=h), bank, GENES, 4).requires_grad)
        self.assertFalse(bank.base_keys.requires_grad)

    def test_float32_positive_forward_and_material_quadratic_rejection(self):
        model = NativePSDModel(3, GENES, hidden=2, dtype=torch.float32)
        model.set_Q(torch.eye(4, dtype=torch.float32).repeat(3, 1, 1))
        item = case(dtype=torch.float32)
        bank = ReferenceBank.from_cases(fitting_cases(dtype=torch.float32), GENES)
        v = reference_values(item, bank, GENES, 2, dtype=torch.float32)
        self.assertTrue(torch.allclose(model.predict_mean(item, bank), dense_prediction(model, item, v), atol=2e-6, rtol=2e-6))
        self.assertEqual(model.config()["dtype"], "float32")
        # An eigenvalue within Q's absolute numerical tolerance can still make
        # a material negative contraction under an enormous support mass.
        tiny = torch.zeros_like(model.Q)
        tiny[:, 0, 0] = -5e-6
        model.set_Q(tiny)
        enlarged = replace(item, weight=item.weight * 1e8)
        with self.assertRaisesRegex(ValueError, "materially negative"):
            model.predict_mean(enlarged, reference_enabled=False)

    def test_whole_patient_exclusion_uses_its_own_transform(self):
        sources = fitting_cases()
        bank = ReferenceBank.from_cases(sources, GENES)
        query = replace(sources[0], case_id="different_case_same_patient").without_truth()
        got = reference_values(query, bank, GENES, 3)
        view = bank.view(query.patient_id)
        self.assertEqual(set(view.patient_ids), {"p1", "p2"})
        independent = ReferenceBank.from_cases(sources[1:], GENES)
        self.assertTrue(torch.equal(view.gene_scale, independent.gene_scale))
        self.assertTrue(torch.equal(view.values, independent.values))
        self.assertTrue(torch.equal(got, reference_values(query, independent, GENES, 3)))
        changed = list(sources)
        changed[0] = replace(changed[0], targets=changed[0].targets * 1000.)
        changed_bank = ReferenceBank.from_cases(changed, GENES)
        self.assertFalse(torch.equal(bank.gene_scale, changed_bank.gene_scale))
        self.assertTrue(torch.equal(got, reference_values(query, changed_bank, GENES, 3)))

    def test_disabled_missing_unsupported_empty_allowed_and_ratio_rejection(self):
        item = case()
        zeros = torch.zeros((4, 3), dtype=torch.float64)
        self.assertTrue(torch.equal(reference_values(item, PoisonBank(), GENES, 3, enabled=False), zeros))
        self.assertTrue(torch.equal(reference_values(item, None, GENES, 3), zeros))
        only = fitting_cases()[0]
        bank = ReferenceBank.from_cases([only], GENES)
        self.assertTrue(torch.equal(reference_values(only.without_truth(), bank, GENES, 3), zeros))
        sources = fitting_cases()
        bank = ReferenceBank.from_cases(sources, GENES)
        # Invalid transformed density is rejected; a declared tiny negative is
        # clamped only at the ratio recovery boundary.  No bank is repaired.
        bank.values[0, 0] = -1. - 5e-11
        self.assertTrue(bool(torch.isfinite(reference_values(item, bank, GENES, 3)).all()))
        bank.values[0, 0] = -1.01
        with self.assertRaisesRegex(ValueError, "negative density ratio"):
            reference_values(item, bank, GENES, 3)
        with self.assertRaisesRegex(ValueError, "panel/order"):
            reference_values(item, bank, tuple(reversed(GENES)), 3)
        with self.assertRaisesRegex(ValueError, "feature basis"):
            reference_values(replace(item, feature_identity="other_basis"), bank, GENES, 3)


if __name__ == "__main__":
    unittest.main()
