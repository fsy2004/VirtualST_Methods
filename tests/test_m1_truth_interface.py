"""Semantic missing-support/transform checks for the real-screen interface."""
import unittest
import numpy as np
from src.m1_her2st_data import measured_reports, thinning_repeat_tolerance


class TruthInterface(unittest.TestCase):
    def test_no_boundary_or_required_missing_truth_is_unavailable(self):
        y=np.array([[1.,2.,np.nan],[2.,4.,np.nan],[np.nan,np.nan,np.nan]])
        a=np.array([[1.,-1.,0.],[0.,1.,-1.],[0.,0.,0.]])
        got=measured_reports(a,y,np.array([.5,.5,0.]))
        self.assertEqual(got[0],-1.5)
        self.assertTrue(np.isnan(got[1:]).all())
        self.assertTrue(np.isnan(measured_reports(a[:1],y,np.array([1/3]*3))[0]))

    def test_operational_tolerance_uses_fixed_support_without_padding(self):
        truth=dict(marker_counts=np.array([[10.,5.,0.,0.],[2.,8.,0.,0.],[np.nan]*4]),
                   library_totals=np.array([100.,100.,np.nan]))
        report=np.array([1.,-1.,0.])
        noise=thinning_repeat_tolerance([(report,truth)],seed=4,repeats=8)
        self.assertGreater(noise["delta"],0)
        np.testing.assert_equal(noise,thinning_repeat_tolerance([(report,truth)],seed=4,repeats=8))
        off_support=dict(marker_counts=truth["marker_counts"].copy(),library_totals=truth["library_totals"].copy())
        off_support["marker_counts"][2]=0.;off_support["library_totals"][2]=0.
        np.testing.assert_equal(noise,thinning_repeat_tolerance([(report,off_support)],seed=4,repeats=8))
        with self.assertRaises(ValueError):
            thinning_repeat_tolerance([(np.array([0.,1.,-1.]),truth)],seed=4,repeats=8)


if __name__=="__main__":unittest.main()
