import unittest
import numpy as np
from src.m1_tumor_distance import tumor_distance_operator


class TumorDistanceTests(unittest.TestCase):
    def geometry(self):
        return {'compartments':['connective tissue']+['invasive cancer']*4,
                'count_row_present':np.ones(5,dtype=bool),
                'cardinal_edges':np.array([[0,1],[1,2],[2,3]],dtype=int)}

    def test_field_gradient_constant_null_and_unanchored_retention(self):
        r=tumor_distance_operator(self.geometry());a=r['operator']
        self.assertEqual(r['audit']['unanchored_tumor_nodes'],[4])
        np.testing.assert_array_equal(r['native_graph_depth'],[-1,0,1,2,-1])
        self.assertEqual(a[0],0);self.assertEqual(a[4],0)
        self.assertAlmostEqual(a.sum(),0)
        field=np.array([999,2,3.5,5,777.])
        self.assertAlmostEqual(float(a@field),3.)
        self.assertAlmostEqual(float(a@np.ones(5)),0.)

    def test_depth_normalization_precedes_count_support(self):
        g=self.geometry();g['count_row_present'][3]=False
        r=tumor_distance_operator(g)
        self.assertEqual(r['audit']['max_native_graph_depth'],2)
        self.assertEqual(r['relative_depth'][2],.5)
        np.testing.assert_allclose(r['operator'],[0,-2,2,0,0])
        self.assertEqual(r['audit']['missing_count_anchored_nodes'],[3])

    def test_missing_anchor_interior_and_invalid_edges(self):
        g=self.geometry();g['count_row_present'][1]=False
        self.assertEqual(tumor_distance_operator(g)['audit']['unavailable_reason'],'no_measured_anchor')
        g=self.geometry();g['cardinal_edges']=np.array([[1,2]])
        self.assertEqual(tumor_distance_operator(g)['audit']['unavailable_reason'],'no_tumor_connective_anchor')
        g=self.geometry();g['count_row_present'][2:4]=False
        self.assertEqual(tumor_distance_operator(g)['audit']['unavailable_reason'],'no_measured_interior')
        g=self.geometry();g['cardinal_edges']=np.array([[0,99]])
        with self.assertRaises(ValueError):tumor_distance_operator(g)


if __name__=='__main__':unittest.main()
