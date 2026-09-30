import unittest
import numpy as np
from scipy.stats import binom
from src.m1_count_measurement import SCALE, compartment_operator, measured_fraction, report_observation


class MeasurementIdentities(unittest.TestCase):
    def test_exact_binomial_expectation(self):
        # Independent finite distribution enumeration, no sampling approximation.
        for n in (2, 3, 11, 100):
            k = np.arange(n+1)
            z, v = measured_fraction(np.column_stack((k,np.zeros(n+1))), np.full(n+1,n))
            for p in (.001, .1, .5, .9):
                mass = binom.pmf(k,n,p)
                self.assertAlmostEqual(mass@v, SCALE**2*p*(1-p)/n, places=7)
                prediction = SCALE*.2
                corrected = mass@((prediction-z)**2-v)
                self.assertAlmostEqual(corrected,(prediction-SCALE*p)**2,places=6)

    def test_metadata_support_and_no_outcome_renormalization(self):
        g = {'compartments':['connective tissue']*3+['invasive cancer']*2,
             'count_row_present':[True,True,False,True,True]}
        a = compartment_operator(g)
        np.testing.assert_array_equal(a,[.5,.5,0,-.5,-.5])
        c = np.array([[0,0],[3,1],[0,0],[1,0],[1,0]],float)
        z,v = measured_fraction(c,np.full(5,20))
        self.assertTrue(report_observation(a,z,v)['available'])
        z[0]=np.nan
        self.assertFalse(report_observation(a,z,v)['available'])
        self.assertIsNone(compartment_operator({'compartments':['connective tissue','invasive cancer'],
                                                'count_row_present':[True,True]}))

    def test_correlated_sites_are_an_adverse_case(self):
        # Two perfectly correlated Bernoulli captures: independence formula
        # underestimates variance of their average by a factor of two.
        p=.3
        independent_var = 2*(.5**2)*p*(1-p)
        true_correlated_var = p*(1-p)
        self.assertAlmostEqual(true_correlated_var,2*independent_var)


if __name__=='__main__':
    unittest.main()
