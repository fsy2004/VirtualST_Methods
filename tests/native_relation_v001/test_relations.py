"""Invented probes only: patient moments and independent dense-autograd VJPs."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from virtualst.native_relation_v001.contracts import NativeTrainingCase
from virtualst.native_relation_v001.preprocessing import fit_preprocessing, align_case
from virtualst.native_relation_v001.relations import accumulate_moments, moment_vjp
from virtualst.native_query_v001.encoder import _digest as _input_digest
from relation_fixture import make_batch


def _case(case_id, patient_id, values, offset=0.):
    counts = torch.tensor(values, dtype=torch.float64)
    return NativeTrainingCase(make_batch(case_id, patient_id, len(values), offset),
        ("g0", "g1", "g2", "g3"), counts, ~torch.isnan(counts))


def _cases():
    return (
        _case("a", "p1", [[0., 5., float("nan"), 3.],
                            [4., 5., 2., float("nan")]], .02),
        _case("b", "p1", [[2., 5., float("nan"), 3.]], .09),
        _case("c", "p2", [[6., 1., 3., 9.], [2., 2., float("nan"), 9.],
                            [4., 1., float("nan"), float("nan")]], .17),
    )


class _Probe(nn.Module):
    """A nonlinear current-state image-only probe with a constant coordinate."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[.2, -.3], [.4, .1]], dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor([.15, -.2], dtype=torch.float64))
        self.calls = []
        self.costs = {}

    def probe(self, batch, *, prefix_cache=None):
        self.calls.append((batch.case_id, torch.is_grad_enabled(), prefix_cache))
        inputs = torch.stack((batch.geometry[:, 1],
                              batch.local_views[:, 0, 0, 0].to(torch.float64)), 1)
        u = torch.tanh(inputs @ self.weight + self.bias)
        u = torch.cat((u, torch.full((batch.n_supports, 1), .3, dtype=torch.float64)), 1)
        return torch.cat((u, u.square()), 1)


def _dense(model, cases, preprocessing):
    """Independent dense tensor objective: autograd differentiates all centers.

    Exact constants are recognized on each actual common observed set before
    interpreting rounded means.  No streamed-adjoint formula is used here.
    """
    probes = {case.case_id: model.probe(case.image) for case in cases}
    aligned = {case.case_id: align_case(case, preprocessing) for case in cases}
    patients = tuple(sorted({case.patient_id for case in cases}))
    rows_a, rows_v, rows_C, rows_b, rows_n = [], [], [], [], []
    for patient in patients:
        patient_cases = [case for case in cases if case.patient_id == patient]
        x = torch.cat([probes[case.case_id] for case in patient_cases])
        y = torch.cat([aligned[case.case_id][0] for case in patient_cases])
        mask = torch.cat([aligned[case.case_id][1] for case in patient_cases])
        a, v, covariance, b, n = [], [], [], [], []
        for gene in range(len(preprocessing.gene_ids)):
            observed_x, observed_y = x[mask[:, gene]], y[mask[:, gene], gene]
            number = len(observed_y)
            n.append(number)
            if not number:
                a.append(torch.zeros(x.shape[1], dtype=torch.float64))
                v.append(torch.zeros(x.shape[1], dtype=torch.float64))
                covariance.append(torch.zeros(x.shape[1], dtype=torch.float64))
                b.append(torch.zeros((), dtype=torch.float64))
                continue
            mean_x, mean_y = observed_x.mean(0), observed_y.mean()
            a.append(mean_x)
            b.append(mean_y)
            if number < 2:
                v.append(mean_x * 0)
                covariance.append(mean_x * 0)
                continue
            constant_x = (observed_x == observed_x[0]).all(0)
            centered_x = torch.where(constant_x, observed_x - observed_x[0],
                                     observed_x - mean_x)
            centered_y = (observed_y - observed_y[0] if bool((observed_y == observed_y[0]).all())
                          else observed_y - mean_y)
            v.append(centered_x.square().mean(0))
            covariance.append((centered_x * centered_y[:, None]).mean(0))
        rows_a.append(torch.stack(a))
        rows_v.append(torch.stack(v))
        rows_C.append(torch.stack(covariance))
        rows_b.append(torch.stack(b))
        rows_n.append(torch.tensor(n, dtype=torch.int64))
    return (torch.stack(rows_a), torch.stack(rows_v), torch.stack(rows_C),
            torch.stack(rows_b), torch.stack(rows_n), probes)


class RelationTests(unittest.TestCase):
    def test_no_grouping_panel_q_and_scale_have_patient_equal_objective(self):
        cases = _cases()
        preprocessing = fit_preprocessing(reversed(cases), panel_size=4)
        self.assertEqual(preprocessing.metadata["grouping"], "not_fitted_not_used")
        self.assertTrue(torch.equal(preprocessing.group_index, torch.arange(4)))
        case_ancestry = {entry["case_id"]: entry for entry in preprocessing.metadata["training_cases"]}
        for case in cases:
            self.assertEqual(case_ancestry[case.case_id]["image_sha256"],
                {name: _input_digest(getattr(case.image, name)) for name in
                 ("local_views", "context_views", "native_weights", "token_positions", "geometry")})
        raw_rank = {}
        for gene_index, gene in enumerate(cases[0].gene_ids):
            raw_rank[gene] = sum(
                torch.cat([case.counts[:, gene_index][case.observed[:, gene_index]]
                           for case in cases if case.patient_id == patient]).mean().item()
                for patient in ("p1", "p2")) / 2
        self.assertEqual(preprocessing.gene_ids,
                         tuple(sorted(raw_rank, key=lambda gene: (-raw_rank[gene], gene))))
        numerator = torch.zeros(4, dtype=torch.float64)
        denominator = torch.zeros_like(numerator)
        expected_scale = 0.
        for patient in ("p1", "p2"):
            aligned = [align_case(case, preprocessing) for case in cases if case.patient_id == patient]
            y, mask = torch.cat([a[0] for a in aligned]), torch.cat([a[1] for a in aligned])
            entries = int(mask.sum())
            expected_scale += y[mask].square().mean().item() / 2
            for gene in range(4):
                numerator[gene] += y[:, gene][mask[:, gene]].sum() / entries
                denominator[gene] += int(mask[:, gene].sum()) / entries
        torch.testing.assert_close(preprocessing.initial_means, numerator / denominator,
                                   rtol=1e-14, atol=1e-14)
        self.assertAlmostEqual(preprocessing.global_scale_squared, max(1., expected_scale), places=12)
        self.assertEqual(preprocessing.identity, fit_preprocessing(cases, panel_size=4).identity)
        copied_counts, copied_mask = align_case(cases[0], preprocessing)
        copied_counts[copied_mask] = 999.
        copied_mask.zero_()
        self.assertEqual(float(cases[0].counts[0, 0]), 0.)
        self.assertTrue(bool(cases[0].observed[0, 0]))

    def test_two_pass_moments_and_streamed_vjp_match_independent_dense_autograd(self):
        cases = _cases()
        preprocessing = fit_preprocessing(cases, panel_size=4)
        model = _Probe()
        caches = {case.case_id: object() for case in cases}
        moments = accumulate_moments(model, reversed(cases), preprocessing, caches,
                                     deadline=time.monotonic() + 10)
        self.assertEqual([entry[0] for entry in model.calls], ["a", "b", "c"] * 2)
        self.assertTrue(all(not entry[1] for entry in model.calls))
        self.assertTrue(all(entry[2] is caches[entry[0]] for entry in model.calls))
        self.assertEqual(moments.metadata["costs"]["probe_case_forwards"], 6)
        self.assertEqual(moments.metadata["costs"]["probe_support_forwards"], 12)
        self.assertEqual(model.costs["moment_passes_completed"], 2)
        self.assertEqual(moments.patient_ids, ("p1", "p2"))
        self.assertTrue(all(not value.requires_grad and value.grad_fn is None
                            for value in (moments.a, moments.v, moments.C, moments.b)))
        a, v, covariance, b, n, probes = _dense(model, cases, preprocessing)
        for actual, expected in ((moments.a, a), (moments.v, v),
                                 (moments.C, covariance), (moments.b, b)):
            torch.testing.assert_close(actual, expected.detach(), atol=1e-14, rtol=1e-13)
        self.assertTrue(torch.equal(moments.n, n))
        self.assertTrue(torch.equal(moments.available, n >= 2))
        g2 = preprocessing.gene_ids.index("g2")
        self.assertTrue(torch.equal(moments.n[:, g2], torch.ones(2, dtype=torch.int64)))
        self.assertTrue(torch.equal(moments.C[:, g2], torch.zeros_like(moments.C[:, g2])))
        self.assertTrue(torch.equal(moments.v[..., 2], torch.zeros_like(moments.v[..., 2])))
        size = a.numel()
        da = torch.arange(size, dtype=torch.float64).reshape_as(a) / 23 - .4
        dv = torch.cos(torch.arange(size, dtype=torch.float64)).reshape_as(a)
        dC = torch.sin(torch.arange(size, dtype=torch.float64)).reshape_as(a)
        loss = ((a * da + v * dv + covariance * dC) * (n >= 2)[..., None]).sum()
        dense_probe_gradients = torch.autograd.grad(loss, tuple(probes.values()), retain_graph=True)
        dense_parameter_gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        for case, expected in zip(cases, dense_probe_gradients):
            y, mask = align_case(case, preprocessing)
            actual = moment_vjp(moments, case.patient_id, probes[case.case_id].detach(),
                                y, mask, da, dv, dC)
            torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-12)
            self.assertTrue(bool(torch.isfinite(actual).all()))
            self.assertIsNone(actual.grad_fn)
            zeta = model.probe(case.image)
            zeta.backward(actual)
        for parameter, expected in zip(model.parameters(), dense_parameter_gradients):
            torch.testing.assert_close(parameter.grad, expected, atol=1e-12, rtol=1e-11)
        ancestry = moments.metadata["observed_set_ancestry"]
        self.assertEqual([entry["case_id"] for entry in ancestry], ["a", "b", "c"])
        self.assertTrue(all(len(entry["aligned_observed_sha256"]) == 64 for entry in ancestry))
        self.assertFalse(any(key in entry for entry in ancestry for key in ("counts", "observed", "zeta")))

    def test_stable_anchor_vjp_and_exact_constants_at_large_offsets(self):
        count = 1e16
        case = NativeTrainingCase(make_batch("large", "p1", 3), ("g",),
            torch.full((3, 1), count, dtype=torch.float64), torch.ones((3, 1), dtype=torch.bool))
        preprocessing = fit_preprocessing((case,), panel_size=1)
        anchor = float(2 ** 52)
        values = torch.tensor([[anchor, 1e24], [anchor, 1e24], [anchor + 2, 1e24]], dtype=torch.float64)

        class LargeProbe:
            def probe(self, batch, *, prefix_cache=None):
                return values.clone()

        moments = accumulate_moments(LargeProbe(), (case,), preprocessing)
        self.assertAlmostEqual(float(moments.v[0, 0, 0]), 8 / 9, places=14)
        self.assertEqual(float(moments.v[0, 0, 1]), 0.)
        self.assertTrue(torch.equal(moments.C, torch.zeros_like(moments.C)))
        self.assertEqual(float(moments.y_offset_mean[0, 0]), 0.)
        flags = moments.metadata["degenerate_flags"]
        self.assertEqual(flags["constant_observed_counts"], [[True]])
        self.assertEqual(flags["constant_probe_coordinates"], [[[False, True]]])
        self.assertEqual(flags["zero_centered_relation"], [[True]])
        da, dv, dC = torch.zeros_like(moments.a), torch.ones_like(moments.a), torch.zeros_like(moments.a)
        y, mask = align_case(case, preprocessing)
        actual = moment_vjp(moments, "p1", values, y, mask, da, dv, dC)
        expected = torch.zeros_like(values)
        expected[:, 0] = 2 * (torch.tensor([0., 0., 2.], dtype=torch.float64) - 2 / 3) / 3
        torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-15)
        self.assertNotEqual(float(moments.a[0, 0, 0] - anchor),
                            float(moments.x_offset_mean[0, 0, 0]))

    def test_current_parameter_state_is_recomputed_and_stochastic_probe_rejected(self):
        cases = _cases()
        preprocessing = fit_preprocessing(cases, panel_size=4)
        model = _Probe()
        first = accumulate_moments(model, cases, preprocessing)
        with torch.no_grad():
            model.bias.add_(.25)
        second = accumulate_moments(model, cases, preprocessing)
        self.assertFalse(torch.equal(first.a, second.a))
        self.assertEqual(len(model.calls), 12)

        class StochasticProbe(_Probe):
            def probe(self, batch, *, prefix_cache=None):
                value = super().probe(batch, prefix_cache=prefix_cache)
                return value + len(self.calls) / 100

        with self.assertRaisesRegex(RuntimeError, "deterministic"):
            accumulate_moments(StochasticProbe(), cases, preprocessing)

    def test_midpass_model_mutation_and_deadline_have_no_partial_result(self):
        cases = _cases()
        preprocessing = fit_preprocessing(cases, panel_size=4)

        class MutatingProbe(_Probe):
            def probe(self, batch, *, prefix_cache=None):
                value = super().probe(batch, prefix_cache=prefix_cache)
                with torch.no_grad():
                    self.bias.add_(.001)
                return value

        with self.assertRaisesRegex(RuntimeError, "state changed"):
            accumulate_moments(MutatingProbe(), cases, preprocessing)
        model = _Probe()
        with self.assertRaises(TimeoutError) as stopped:
            accumulate_moments(model, cases, preprocessing, deadline=0.)
        self.assertEqual(len(model.calls), 0)
        self.assertEqual(stopped.exception.costs["probe_case_forwards"], 0)
        clock = [0.]

        class DelayedProbe(_Probe):
            def probe(self, batch, *, prefix_cache=None):
                value = super().probe(batch, prefix_cache=prefix_cache)
                if len(self.calls) == len(cases) + 1:
                    clock[0] = 2.
                return value

        model = DelayedProbe()
        with patch("virtualst.native_relation_v001.relations.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaises(TimeoutError) as stopped:
                accumulate_moments(model, cases, preprocessing, deadline=1.)
        self.assertEqual(stopped.exception.costs["passes_completed"], 1)
        self.assertEqual(stopped.exception.costs["probe_case_forwards"], len(cases) + 1)
        self.assertEqual(model.costs["moment_probe_case_forwards"], len(cases) + 1)

    def test_vjp_shape_patient_mask_validation_and_selected_patient_adjoints(self):
        cases = _cases()
        preprocessing = fit_preprocessing(cases, panel_size=4)
        model = _Probe()
        moments = accumulate_moments(model, cases, preprocessing)
        case = cases[0]
        zeta = model.probe(case.image).detach()
        y, mask = align_case(case, preprocessing)
        da, dv, dC = (torch.ones_like(moments.a) * value for value in (.2, -.3, .4))
        actual = moment_vjp(moments, case.patient_id, zeta, y, mask, da, dv, dC)
        selected = moment_vjp(moments, case.patient_id, zeta, y, mask, da[0], dv[0], dC[0])
        self.assertTrue(torch.equal(actual, selected))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            moment_vjp(moments, "unknown", zeta, y, mask, da, dv, dC)
        with self.assertRaisesRegex(ValueError, "Aligned"):
            moment_vjp(moments, case.patient_id, zeta, y[:, :-1], mask, da, dv, dC)
        with self.assertRaisesRegex(ValueError, "adjoint|shape|must have"):
            moment_vjp(moments, case.patient_id, zeta, y, mask, da[..., :1], dv, dC)
        with self.assertRaises(ValueError):
            moment_vjp(moments, case.patient_id, zeta, torch.nan_to_num(y), mask, da, dv, dC)
        with self.assertRaises(ValueError):
            fit_preprocessing(cases + (cases[0],), panel_size=4)
        with self.assertRaises(ValueError):
            fit_preprocessing(cases, panel_size=True)
        with self.assertRaises(ValueError):
            accumulate_moments(model, cases, preprocessing, deadline=math.nan)


if __name__ == "__main__":
    unittest.main()
