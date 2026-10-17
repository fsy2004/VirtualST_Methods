"""Necessary constructed checks for the declared-query compatibility diagnostic."""
import unittest
import numpy as np

from virtualst.method_construction_20261016.arrangement_geometry_v001 import prepare_mean_compatibility


class ArrangementGeometryTests(unittest.TestCase):
    def test_positive_shared_field_cycle_is_not_any_mean_map(self):
        q=((0,1,0,1),(1,2,0,1),(2,0,0,1))
        geom=prepare_mean_compatibility(3,2,q)
        # Analytic Gaussian cross moments, K=1, all coordinate means=1.
        u=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        logM=lambda i,j,g,h: u[i,g]*u[j,h]
        T=np.array([logM(i,j,g,h)-logM(i,j,h,g) for i,j,g,h in q])
        np.testing.assert_array_equal(T,[1.,1.,0.])
        split=geom.split(T)
        self.assertEqual((geom.rank,geom.beyond_mean_dimension),(2,1))
        np.testing.assert_allclose(split['beyond_mean'],np.full(3,2/3),atol=1e-14)
        self.assertAlmostEqual(split['beyond_mean_energy'],4/3)
        self.assertAlmostEqual(split['beyond_mean_fraction'],2/3)

    def test_all_free_mean_potentials_and_gauges_vanish(self):
        q=tuple((i,j,g,h) for i,j in ((0,1),(1,2),(2,0)) for g,h in ((0,1),(1,2),(2,0)))
        geom=prepare_mean_compatibility(3,3,q)
        a=np.array([[2.,-4.,3.],[7.,8.,9.],[1.,6.,-2.]])
        self.assertEqual(geom.rank,4)
        np.testing.assert_allclose(geom.split(geom.mean_contrasts(a))['beyond_mean'],0,atol=3e-14)
        gauge=np.arange(3.)[:,None]+np.array([4.,2.,1.])[None,:]
        np.testing.assert_allclose(geom.mean_contrasts(a+gauge),geom.mean_contrasts(a))

    def test_tree_by_tree_domain_cannot_distinguish_free_mean(self):
        q=tuple((i,j,g,h) for i,j in ((0,1),(1,2)) for g,h in ((0,1),(1,2)))
        geom=prepare_mean_compatibility(3,3,q)
        self.assertEqual(geom.beyond_mean_dimension,0)
        np.testing.assert_allclose(geom.split([1.,-7.,4.,2.])['beyond_mean'],0,atol=1e-14)

    def test_square_cycle_without_triangles_is_detected(self):
        geom=prepare_mean_compatibility(4,2,((0,1,0,1),(1,2,0,1),(2,3,0,1),(3,0,0,1)))
        self.assertEqual(geom.beyond_mean_dimension,1)
        np.testing.assert_allclose(geom.split([1.,1.,1.,1.])['beyond_mean'],1,atol=1e-14)

    def test_weighted_projection_orthogonality_orientation_and_scale(self):
        q=((0,1,0,1),(1,2,0,1),(2,0,0,1))
        weights=np.array([1.,4.,9.]);T=np.array([1.,-2.,7.])
        geom=prepare_mean_compatibility(3,2,q,weights=weights)
        result=geom.split(T);r=result['beyond_mean'];mean=result['mean_compatible']
        np.testing.assert_allclose(geom.contrast.T@(weights*r),0,atol=2e-13)
        self.assertAlmostEqual(float(mean@(weights*r)),0,places=12)
        self.assertAlmostEqual(result['total_energy'],float(mean@(weights*mean))+result['beyond_mean_energy'])
        qflip=tuple((j,i,g,h) if z==1 else (i,j,g,h) for z,(i,j,g,h) in enumerate(q))
        signs=np.array([1.,-1.,1.])
        flip=prepare_mean_compatibility(3,2,qflip,weights=weights).split(signs*T)
        np.testing.assert_allclose(flip['beyond_mean'],signs*r,atol=2e-14)
        scaled=prepare_mean_compatibility(3,2,q,weights=100*weights).split(T)
        np.testing.assert_allclose(scaled['beyond_mean'],r,atol=2e-14)

    def test_same_realization_log_products_remain_mean_compatible(self):
        counts=np.array([[2.,8.],[3.,4.],[7.,5.]])
        geom=prepare_mean_compatibility(3,2,((0,1,0,1),(1,2,0,1),(2,0,0,1)))
        np.testing.assert_allclose(geom.split(geom.mean_contrasts(np.log(counts)))['beyond_mean'],0,atol=1e-14)
        # This cannot estimate population log(E[A]/E[B]) from one realized table.

    def test_zero_domain_validation_cap_and_immutability(self):
        q=((0,1,0,1),)
        geom=prepare_mean_compatibility(2,2,q)
        self.assertIsNone(geom.split([0.])['beyond_mean_fraction'])
        for arr in (geom.weights,geom.contrast,geom.whitened_basis):
            with self.assertRaises(ValueError): arr.setflags(write=True)
        for args,kw in [((True,2,q),{}),((2,2,((0,0,0,1),)),{}),
                        ((2,2,q),{'weights':[0.]}),((2,2,q),{'weights':[float('inf')]}),
                        ((2,2,q+q),{}),((2,2,q),{'max_dense_entries':3})]:
            with self.subTest(args=args,kw=kw),self.assertRaises(ValueError):
                prepare_mean_compatibility(*args,**kw)
        with self.assertRaises(ValueError): geom.split([float('nan')])


if __name__=='__main__': unittest.main()
