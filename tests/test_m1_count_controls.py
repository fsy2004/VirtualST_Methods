"""Constructed computational checks only; no scientific comparison/data."""
import inspect
import unittest
import numpy as np
from src.m1_count_field import CountFieldExample, build_hierarchy
from src.m1_count_controls import (signed_haar_design, control_design, fit_feature_scaler,
    count_value_gradient, penalty_diagonal, _observations, fit_control, predict_control,
    direct_design, fit_direct, predict_direct)


def examples():
    out=[]
    for n,shift in [(3,.2),(5,-.1)]:
        g=np.c_[np.linspace(0,1,n),np.linspace(0,1,n)**2]
        x=np.c_[np.linspace(-.7,.8,n)+shift,np.linspace(.8,-.2,n)**2]
        m=np.arange(1,n+1,dtype=float)
        l=np.arange(n)+30;c=np.arange(n)+2
        a=np.vstack([np.ones(n)/n,np.r_[1.,np.zeros(n-2),-1.]])
        out.append(CountFieldExample(x,g,m,c,l,a))
    return out


class ComputationalControlChecks(unittest.TestCase):
    def test_matrix_signed_path_equals_independent_node_recursion(self):
        e=examples()[1];tree=build_hierarchy(e.features,e.geometry,e.mass,max_depth=3)
        design=signed_haar_design(tree,3);root_size=len(tree['root_context']);cs=tree['context_size']
        b=np.linspace(-.3,.2,design.shape[1]);expected=np.empty(len(e.features))
        def visit(j,parent):
            node=tree['nodes'][j]
            if node['left'] is None:expected[node['ids']]=parent;return
            score=node['context']@b[root_size+node['depth']*cs:root_size+(node['depth']+1)*cs]
            visit(node['left'],parent+(1-node['ratio'])*score)
            visit(node['right'],parent-node['ratio']*score)
        visit(0,tree['root_context']@b[:root_size])
        np.testing.assert_allclose(design@b,expected,atol=2e-14)
        np.testing.assert_allclose(tree['mass']@design[:,root_size:],0,atol=2e-14)
        order=np.array([4,0,3,1,2]);other=build_hierarchy(e.features[order],e.geometry[order],e.mass[order],max_depth=3)
        np.testing.assert_allclose(signed_haar_design(other,3),design[order],atol=2e-14)

    def test_analytic_gradient_against_independent_finite_differences(self):
        ex=examples();center,scale=fit_feature_scaler(ex)
        for family in ['tree_logit','gaussian_tree','flexible_context','morphology']:
            designs=[];observed=[]
            for e in ex:
                d,w,root=control_design((e.features-center)/scale,e.geometry,e.mass,family=family,max_depth=2)
                designs.append(d);observed.append(_observations(e,len(d)))
            ridge=penalty_diagonal(w,root,.013);b=np.linspace(-.11,.09,len(ridge))
            native_loss='working_gaussian' if family=='gaussian_tree' else 'binomial'
            _,gradient=count_value_gradient(b,designs,observed,ridge,native_loss)
            numerical=np.empty_like(b)
            for j in range(len(b)):
                delta=np.zeros_like(b);delta[j]=1e-6
                numerical[j]=(count_value_gradient(b+delta,designs,observed,ridge,native_loss)[0]-count_value_gradient(b-delta,designs,observed,ridge,native_loss)[0])/2e-6
            np.testing.assert_allclose(gradient,numerical,rtol=3e-6,atol=3e-8)

    def test_scaler_uses_equal_patients_and_predict_has_no_rna_api(self):
        ex=examples();center,scale=fit_feature_scaler(ex)
        independent_center=sum((e.mass/e.mass.sum())@e.features for e in ex)/2
        independent_variance=sum((e.mass/e.mass.sum())@((e.features-independent_center)**2) for e in ex)/2
        np.testing.assert_allclose(center,independent_center)
        np.testing.assert_allclose(scale,np.sqrt(independent_variance))
        for func in [predict_control,predict_direct]:
            self.assertNotIn('counts',inspect.signature(func).parameters)
            self.assertNotIn('library',inspect.signature(func).parameters)
        with self.assertRaises(ValueError):fit_control(ex,card_id=None)

    def test_direct_ridge_equals_augmented_weighted_least_squares(self):
        ex=examples();model=fit_direct(ex,penalty=.03,card_id='COMPUTATIONAL_DIRECT_IDENTITY_V001')
        rows=[];targets=[]
        for e in ex:
            design,root=direct_design((e.features-model['feature_center'])/model['feature_scale'],e.geometry,e.mass,e.operators)
            weight=1/np.sqrt(len(ex)*len(design));rows.append(weight*design);targets.append(weight*(e.operators@(e.counts/e.library)))
        ridge=np.r_[np.full(root,1e-6),np.full(model['parameter_count']-root,.03)]
        augmented=np.vstack(rows+[np.diag(np.sqrt(ridge))]);target=np.r_[np.concatenate(targets),np.zeros(len(ridge))]
        expected=np.linalg.lstsq(augmented,target,rcond=None)[0]
        np.testing.assert_allclose(model['parameter'],expected,rtol=3e-8,atol=3e-10)
        result=predict_direct(model,ex[0].features,ex[0].geometry,ex[0].mass,ex[0].operators)
        self.assertEqual(result.shape,(2,))

    def test_one_preregistered_constant_optimizer_fixture(self):
        # Sole numerical optimizer invocation in this check batch, fixed upfront.
        n=8;x=np.zeros((n,2));g=np.c_[np.arange(n),np.zeros(n)]
        e=CountFieldExample(x,g,np.ones(n),np.full(n,2),np.full(n,40),np.ones((1,n))/n)
        model=fit_control([e],family='tree_logit',max_depth=2,penalty=.01,maxiter=80,
                          card_id='COMPUTATIONAL_CONSTANT_CONTROL_V001')
        p=predict_control(model,x,g,np.ones(n))
        self.assertLess(np.max(np.abs(p-.05)),.001)
        self.assertEqual(model['fit_patients'],1)


if __name__=='__main__':unittest.main()
