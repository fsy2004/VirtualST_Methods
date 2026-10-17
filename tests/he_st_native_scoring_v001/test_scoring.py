"""Literal count/mask identities and consequential primary-score boundaries."""
import json
from copy import deepcopy
import unittest
import numpy as np
from virtualst.he_st_native_scoring_v001 import score_case, aggregate_scores, make_neighbor_pairs


ARMS = ("reference", "candidate", "stronger")


def simple(case, reference_error, candidate_error, stronger_error=0.):
    truth = np.zeros((1, 1), dtype=np.float64)
    preds = {a: np.full((1, 1), e, dtype=np.float64)
             for a, e in zip(ARMS, (reference_error, candidate_error, stronger_error))}
    return score_case(case, truth, np.ones((1, 1), dtype=bool), preds,
        support_ids=("s",), gene_ids=("g",), source_key="source/"+case, expected_arms=ARMS)


def aggregate(rows, cases=("u", "v")):
    return aggregate_scores(rows, candidate_arm="candidate", primary_arm="reference",
                            expected_case_ids=cases, expected_arms=ARMS)


class ScoringTests(unittest.TestCase):
    def test_literal_missing_zero_decomposition_and_partial_mass(self):
        y = np.array([[0., 2., np.nan], [1., np.nan, np.nan], [np.nan]*3])
        mask = ~np.isnan(y)
        p = np.array([[1., 0., 7.], [4., 8., 9.], [5., 6., 7.]])
        row = score_case("u", y, mask, {a:p for a in ARMS}, support_ids=("s1","s2","s3"),
            gene_ids=("g1","g2","g3"), source_key="src", expected_arms=ARMS,
            neighbor_pairs=np.array([[0,1],[1,2]], dtype=np.int64))
        r = row["arms"]["candidate"]
        self.assertEqual(r["sse"], 14.)
        self.assertAlmostEqual(r["mse"], 14/3)
        self.assertEqual(r["mae"], 2.)
        self.assertEqual(r["sse_row_mean"], 9.5)
        self.assertEqual(r["sse_within_row"], 4.5)
        self.assertEqual(r["panel_mass_mse"], 5.)
        self.assertEqual(r["spatial_difference_mse"], 4.)
        self.assertEqual(row["observation"]["missing_rows"], 1)
        self.assertEqual(row["observation"]["partial_panel_rows"], 2)
        json.dumps(row, allow_nan=False)

    def test_no_common_edge_has_missing_score(self):
        y = np.array([[0.,np.nan],[np.nan,1.]])
        row = score_case("u", y, ~np.isnan(y), {a:np.ones((2,2)) for a in ARMS},
            support_ids=("s1","s2"),gene_ids=("g1","g2"),source_key="src",expected_arms=ARMS,
            neighbor_pairs=np.array([[0,1]], dtype=np.int64))
        self.assertIsNone(row["arms"]["candidate"]["spatial_difference_mse"])
        self.assertEqual(row["neighbors"]["status"], "NO_COMMON_OBSERVED_EDGE")

    def test_persisted_empty_json_neighbor_graph_is_not_a_zero_spatial_error(self):
        y = np.zeros((1,1),dtype=np.float64)
        row = score_case("u",y,np.ones((1,1),dtype=bool),{a:y for a in ARMS},
            support_ids=("s",),gene_ids=("g",),source_key="src",expected_arms=ARMS,
            neighbor_pairs=[])
        self.assertEqual(row["neighbors"]["edges"],0)
        self.assertEqual(row["neighbors"]["status"],"NO_COMMON_OBSERVED_EDGE")
        self.assertIsNone(row["arms"]["candidate"]["spatial_difference_mse"])

    def test_every_prediction_entry_and_exact_mask_are_validated(self):
        y = np.array([[1., np.nan]])
        args = dict(support_ids=("s",),gene_ids=("g1","g2"),source_key="src",expected_arms=ARMS)
        for invalid in (np.array([[1.,np.nan]]),np.array([[1.,-1.]]),np.ones((1,2),dtype=np.float32)):
            with self.assertRaises(ValueError):
                score_case("u", y,~np.isnan(y),{a:invalid for a in ARMS},**args)
        with self.assertRaises(ValueError):
            score_case("u",np.array([[1.,0.]]),np.array([[True,False]]),{a:np.ones((1,2)) for a in ARMS},**args)

    def test_mean_case_relative_is_primary_and_stronger_has_no_veto(self):
        result = aggregate([simple("v",10.,8.),simple("u",1.,0.)])
        self.assertEqual(result["primary"]["status"], "TARGET_MET")
        self.assertEqual(result["primary"]["mean_case_relative_reduction_percent"], 68.)
        self.assertAlmostEqual(result["primary"]["ratio_of_mean_MSE_reduction_percent"],100*(1-64/101))
        self.assertIsNone(result["candidate_contrasts"]["stronger"]["mean_case_relative_reduction_percent"])

    def test_zero_reference_retained_and_cannot_pass(self):
        result = aggregate([simple("u",0.,1.),simple("v",1.,0.)])
        self.assertEqual(result["primary"]["status"],"UNDEFINED_ZERO_REFERENCE")
        self.assertEqual(result["primary"]["undefined_cases"],["u"])
        result = aggregate([simple("u",0.,0.),simple("v",1.,0.)])
        self.assertEqual(result["primary"]["case_relative_reduction_percent"]["u"],0.)

    def test_strict_minimum_and_no_win_count_gate(self):
        # Literal supplied MSE values isolate exact threshold arithmetic from sqrt.
        for mean,status in ((20.,"BELOW_MINIMUM"),(25.,"USEFUL_BELOW_TARGET"),(30.,"TARGET_MET")):
            rows = [simple("u",1.,np.sqrt(1-2*mean/100)),simple("v",1.,1.)]
            self.assertEqual(aggregate(rows)["primary"]["status"],status)
            self.assertEqual(aggregate(rows)["primary"]["wins"],1)

    def test_exact_cases_arms_panel_and_duplicates(self):
        rows = [simple("u",1.,0.),simple("v",1.,0.)]
        for invalid in (rows[:1], [rows[0],rows[0]], rows+[simple("w",1.,0.)]):
            with self.assertRaises(ValueError): aggregate(invalid)
        del rows[1]["arms"]["stronger"]
        with self.assertRaises(ValueError): aggregate(rows)

    def test_h_only_radius_graph_is_complete_capped_and_canonical(self):
        c = np.array([[0.,0.],[1.,0.],[2.,0.],[9.,9.]])
        np.testing.assert_array_equal(make_neighbor_pairs(c,1.,1.5,2),[[0,1],[1,2]])
        with self.assertRaises(ValueError): make_neighbor_pairs(c,1.,1.5,1)
        with self.assertRaises(ValueError): make_neighbor_pairs(c,1.,1.5,True)

    def test_aggregate_rejects_incomplete_reidentified_or_modified_cases(self):
        rows = [simple("u",1.,0.),simple("v",1.,0.)]
        for field in ("source_key","neighbors","observation","identity"):
            bad = deepcopy(rows)
            del bad[0][field]
            with self.assertRaises(ValueError): aggregate(bad)
        bad = deepcopy(rows)
        bad[0]["source_key"] = "different_source"
        with self.assertRaises(ValueError): aggregate(bad)
        bad = deepcopy(rows)
        bad[0]["arms"]["candidate"]["mse"] = .1
        with self.assertRaises(ValueError): aggregate(bad)


if __name__ == "__main__":
    unittest.main()
