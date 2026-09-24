"""Generated patient fixtures for R0 role, leakage and query contracts."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.r0_readout import (
    SectionRecord, _patient_section_weights, _ridge_system, _section_output, _solve_ridge,
    common_gene_universe, normalized_labels, plan_folds, region_partition,
    run_readout, section_record_from_sources, select_panel, smooth_four_neighbors,
)
from src.stnet_input import Spot


GENES = tuple(f"ENSG{i:04d}" for i in range(10))


def make_section(patient, section=None, *, counts=None, genes=GENES, xy=None):
    section = section or f"{patient}_A"
    if xy is None:
        xy = np.array([(x, y) for y in range(4) for x in range(8)], dtype=np.float64)
    n = len(xy)
    if counts is None:
        patient_number = int(patient[1:]) if patient[1:].isdigit() else 0
        counts = np.array([[(i * (g + 1) + patient_number + g) % 7 + 1
                            for g in range(len(genes))] for i in range(n)], dtype=np.uint32)
    embeddings = np.column_stack((xy[:, 0] / 7, xy[:, 1] / 3,
                                  np.full(n, float(len(patient)) / 10))).astype(np.float32)
    return SectionRecord(section, patient, tuple(f"{section}:{i}" for i in range(n)),
                         genes, xy, embeddings, counts, "fixture_frozen_encoder")


class R0ReadoutTests(unittest.TestCase):
    def test_balanced_patient_roles_are_disjoint_and_reproducible(self):
        patients = [f"p{i:02d}" for i in range(23)]
        folds = plan_folds(patients)
        self.assertEqual(folds, plan_folds(reversed(patients)))
        self.assertEqual(sorted(len(f.evaluation) for f in folds), [4, 4, 5, 5, 5])
        self.assertEqual(sorted(len(f.mean_fit) + len(f.tuning) for f in folds), [14, 14, 14, 15, 15])
        self.assertEqual(set(p for f in folds for p in f.evaluation), set(patients))
        for fold in folds:
            groups = (fold.mean_fit, fold.tuning, fold.residual, fold.evaluation)
            self.assertEqual(sum(map(len, groups)), 23)
            self.assertEqual(len(set(p for group in groups for p in group)), 23)
            self.assertEqual((len(fold.tuning), len(fold.residual)), (3, 4))

    def test_normalization_uses_every_assayed_gene_and_zero_total_is_unavailable(self):
        counts = np.array([[2, 8, 90], [0, 0, 0], [5, 0, 5]], dtype=np.uint32)
        xy = np.array([(i, 0) for i in range(3)], dtype=np.float64)
        record = make_section("p0", counts=counts, genes=("ENSG_A", "ENSG_B", "EXTRA"), xy=xy)
        labels, valid, totals = normalized_labels(record, ("ENSG_A",))
        self.assertEqual(totals.tolist(), [100, 0, 10])
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertAlmostEqual(labels[0, 0], np.log1p(200))
        self.assertTrue(np.isnan(labels[1, 0]))
        self.assertAlmostEqual(labels[2, 0], np.log1p(5000))

    def test_region_partition_and_fixed_smoother_use_only_xy_predictions(self):
        record = make_section("p0")
        region, counts = region_partition(record.xy)
        self.assertEqual(counts.tolist(), [8, 8, 8, 8])
        self.assertEqual(region[:4].tolist(), [0, 0, 0, 0])
        self.assertEqual(region[4:8].tolist(), [1, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "four-rectangle support"):
            region_partition(record.xy[:31])
        points = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (9, 9)], float)
        prediction = np.arange(6, dtype=float)[:, None]
        smoothed = smooth_four_neighbors(prediction, points, tuple("abcdef"))
        self.assertAlmostEqual(smoothed[0, 0], np.mean([0, 1, 2, 3, 4]))

    def test_query_standardization_claim_margin_and_unknown_truth(self):
        record = make_section("p0")
        region, region_counts = region_partition(record.xy)
        observed_region = np.array([2.0, 2.5, 1.0, 3.0])
        predicted_region = np.array([2.0, 3.5, 2.2, 2.4])
        labels = np.repeat(observed_region[region, None], 2, axis=1)
        prediction = np.repeat(predicted_region[region, None], 2, axis=1)
        output = _section_output(0, "fixture", "evaluation", record, GENES[:2],
                                 labels, np.ones(32, bool), prediction, region,
                                 region_counts, np.array([2.0, 2.0]))
        np.testing.assert_allclose(output.observed_contrast[:, 0], [0.25, -0.5, 0.5])
        np.testing.assert_allclose(output.predicted_contrast[:, 0], [0.75, 0.1, 0.2])
        self.assertEqual(output.claim_direction[:, 0].tolist(), [1, 0, 0])
        self.assertAlmostEqual(output.margin[0, 0], 0.25)
        self.assertEqual(output.claim_failure[0, 0], 1)
        valid = np.ones(32, bool)
        valid[0] = False
        output = _section_output(0, "fixture", "evaluation", record, GENES[:2],
                                 labels, valid, prediction, region, region_counts,
                                 np.array([2.0, 2.0]))
        self.assertEqual(output.claim_direction[0, 0], 1)
        self.assertTrue(np.isnan(output.claim_failure[0, 0]))

    def test_encoder_npz_binding_rejects_order_and_count_mismatch(self):
        spots = tuple(Spot(f"{i}x0", i, 0, float(i), 0.0) for i in range(4))
        source = SimpleNamespace(section="S", source_patient_label="P", spots=spots,
                                 counts=np.arange(12, dtype=np.int64).reshape(4, 3),
                                 gene_ids=("g0", "g1", "g2"),
                                 manifest_sha256="a" * 64, catalog_manifest_sha256="b" * 64)
        payload = dict(section_id="S", patient_id="P",
                       spot_ids=np.array(["0x0", "2x0"], dtype="U"),
                       xy=np.array([[0., 0.], [2., 0.]]),
                       embeddings=np.ones((2, 3), dtype=np.float32),
                       provenance=dict(input_manifest_sha256="a" * 64,
                                       catalog_manifest_sha256="b" * 64,
                                       model_weight_local_sha256="c" * 64,
                                       encoder_code_sha256="d" * 64,
                                       preprocessing={"crop_size": 224}))
        retained = np.array([[0, 1, 2], [6, 7, 8]], dtype=np.uint32)
        result = section_record_from_sources(source, payload, retained_counts=retained,
                                             retained_count_spot_ids=("0x0", "2x0"))
        self.assertEqual(result.spot_ids, ("0x0", "2x0"))
        self.assertEqual(result.counts.dtype, np.uint32)
        self.assertEqual(len(result.feature_source_id), 64)
        with self.assertRaisesRegex(ValueError, "retained count values differ"):
            section_record_from_sources(source, payload, retained_counts=retained + 1,
                                        retained_count_spot_ids=("0x0", "2x0"))
        with self.assertRaisesRegex(ValueError, "coordinate-order subsequence"):
            section_record_from_sources(source, {**payload,
                "spot_ids": np.array(["2x0", "0x0"], dtype="U")}, retained_counts=retained,
                retained_count_spot_ids=("2x0", "0x0"))
        # A coordinate-only ID is absent from adapter's exact inner join and
        # cannot be restored by an embedding file, even if its XY is plausible.
        joined_source = SimpleNamespace(**source.__dict__, excluded_coordinate_ids=("9x0",))
        with self.assertRaisesRegex(ValueError, "embedding spot absent from source coordinates"):
            section_record_from_sources(joined_source, {**payload,
                "spot_ids": np.array(["0x0", "9x0"], dtype="U")},
                retained_counts=retained, retained_count_spot_ids=("0x0", "9x0"))

    def test_patient_section_weights_and_unpenalized_intercept(self):
        a = make_section("p0", "p0_A")
        b = make_section("p0", "p0_B")
        c = make_section("p1", "p1_A")
        valid = {r.section_id: np.ones(len(r.spot_ids), bool) for r in (a, b, c)}
        valid[a.section_id][0] = False
        weights, receipts = _patient_section_weights((a, b, c), valid)
        self.assertAlmostEqual(weights[a.section_id].sum(), 0.25)
        self.assertAlmostEqual(weights[b.section_id].sum(), 0.25)
        self.assertAlmostEqual(weights[c.section_id].sum(), 0.5)
        self.assertEqual([r["valid_spots_in_section"] for r in receipts], [31, 32, 32])
        x = np.array([[-1.0], [1.0]])
        y = np.array([[3.0], [7.0]])
        system = _ridge_system(x, y, np.array([0.5, 0.5]))
        intercept, coef = _solve_ridge(system, 1.0, width=1)
        self.assertAlmostEqual(coef[0, 0], 1.0)
        self.assertAlmostEqual(intercept[0], 5.0)

    def test_header_intersection_and_meanfit_only_panel(self):
        fit_a = make_section("p0")
        fit_b = make_section("p1", genes=GENES + ("EXTRA",),
                             counts=np.column_stack((make_section("p1").counts,
                                                    np.ones(32, dtype=np.uint32))))
        eval_record = make_section("p2", genes=GENES + ("EVAL_ONLY",),
                                   counts=np.column_stack((make_section("p2").counts,
                                                          np.arange(32, dtype=np.uint32))))
        records = (fit_a, fit_b, eval_record)
        common = common_gene_universe(records)
        self.assertEqual(common, GENES)
        panel, candidates, scores = select_panel(records, ("p0", "p1"), common, block_genes=3)
        self.assertEqual(len(panel), 8)
        self.assertEqual(candidates, 10)
        changed = eval_record.counts.copy()
        changed[:, :10] = np.arange(32, dtype=np.uint32)[:, None] * 100
        eval_changed = make_section("p2", genes=GENES + ("EVAL_ONLY",), counts=changed)
        panel_changed, count_changed, scores_changed = select_panel(
            (fit_a, fit_b, eval_changed), ("p0", "p1"), common, block_genes=4)
        self.assertEqual((panel, candidates), (panel_changed, count_changed))
        np.testing.assert_allclose([item[2] for item in scores],
                                   [item[2] for item in scores_changed], rtol=0, atol=1e-12)

    def test_full_small_run_keeps_eval_outcomes_out_of_model_selection(self):
        records = tuple(make_section(f"p{i:02d}") for i in range(23))
        first = run_readout(records)
        self.assertEqual(first.ridge_fit_count, 40)
        self.assertEqual(len(first.folds), 5)
        self.assertEqual({o.arm for o in first.folds[0].outputs},
                         {"local_plus_section_mean", "local_plus_section_mean_smoothed",
                          "local_only", "local_only_smoothed", "mean_control"})
        self.assertEqual({o.role for o in first.folds[0].outputs},
                         {"mean_fit", "tuning", "residual", "evaluation"})
        eval_patient = first.folds[0].roles.evaluation[0]
        altered = []
        for record in records:
            if record.patient_id == eval_patient:
                changed = record.counts.copy()
                changed[:, 0] += np.arange(32, dtype=np.uint32) * 10
                altered.append(make_section(eval_patient, counts=changed))
            else:
                altered.append(record)
        second = run_readout(tuple(altered))
        left, right = first.folds[0], second.folds[0]
        self.assertEqual(left.selected_gene_ids, right.selected_gene_ids)
        np.testing.assert_array_equal(left.target_sd_meanfit, right.target_sd_meanfit)
        self.assertEqual([m.penalty for m in left.models], [m.penalty for m in right.models])
        a = next(o for o in left.outputs if o.patient_id == eval_patient and o.arm == "local_plus_section_mean")
        b = next(o for o in right.outputs if o.patient_id == eval_patient and o.arm == "local_plus_section_mean")
        np.testing.assert_allclose(a.spot_prediction, b.spot_prediction)
        self.assertFalse(np.allclose(a.region_observed_mean, b.region_observed_mean))

    def test_unavailable_region_does_not_change_deployment_claim(self):
        records = [make_section(f"p{i:02d}") for i in range(23)]
        altered = records[0].counts.copy()
        altered[0] = 0
        records[0] = make_section("p00", counts=altered)
        run = run_readout(tuple(records))
        output = next(o for o in run.folds[0].outputs
                      if o.patient_id == "p00" and o.arm == "local_plus_section_mean")
        self.assertEqual(output.region_valid_label_counts[0], 7)
        self.assertTrue(np.isnan(output.region_observed_mean[0]).all())
        self.assertTrue(np.isfinite(output.region_predicted_mean).all())
        self.assertTrue(np.isnan(output.observed_contrast).all())
        self.assertTrue(np.isnan(output.claim_failure).all())


if __name__ == "__main__":
    unittest.main()
