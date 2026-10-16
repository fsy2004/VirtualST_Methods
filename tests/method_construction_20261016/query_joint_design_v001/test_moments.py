"""Necessary moment identities on invented variable native graphs only."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_joint_design_v001 import moments
from virtualst.method_construction_20261016.query_joint_design_v001.moments import (
    MomentImageROI,MomentTrainingROI,MomentFitOptions,fit_moment_shapes,
    predict_moment_shapes,moment_objective_and_gradient,load_moment_state)

WORK=Path(__file__).resolve().parents[3]/'work/method_construction_20261016/query_joint_design_v001'


def image(points=((0,0),(1,0),(2,0)),*,source='fitA',roi='A:roi',X=None,width=1):
    xy=np.asarray(points,dtype=np.int64)
    geo=compile_geometry(tuple(f'{x}x{y}' for x,y in xy),xy,query_id=roi,source_group=source,geometry_input_id='invented-C:'+roi)
    if X is None:
        X=np.arange(geo.n_edges*width,dtype=float).reshape(geo.n_edges,width)/max(1,width)
    return MomentImageROI(geometry=geo,X=X,feature_names=tuple(f'H{i}' for i in range(width)),
        feature_identity='invented-global-H-scaled:'+str(width),h_input_identity='H:'+source,
        feature_contract='actual_52' if width==52 else 'constructed_tiny')


def training(img=None,t=(1.,3.)):
    img=image() if img is None else img
    return MomentTrainingROI(image=img,full_t=np.asarray(t),observed_edges=np.ones(len(t),bool),
        input_ancestry=(InputAncestry(img.h_input_identity,img.source_group),
            InputAncestry('RNA:'+img.source_group,img.source_group,modality='training_truth')))


def fit(rois,**options):
    return fit_moment_shapes(rois,allowed_fit_sources=tuple(sorted({r.source_group for r in rois})),
        held_sources=('heldE',),evidence_kind='constructed',options=MomentFitOptions(**options))


class MomentRegressorChecks(unittest.TestCase):
    def test_analytic_matrix_scalar_gradient_matches_finite_direction(self):
        rng=np.random.default_rng(11)
        first=image(X=rng.normal(size=(2,3)),width=3)
        second=image(((0,0),(1,0),(1,1),(0,1)),roi='A:square',X=rng.normal(size=(4,3)),width=3)
        rois=[training(first,[1,4]),training(second,[2,1,7,3])]
        Gamma=np.array([[.4,.1,-.2],[.1,.7,.05],[-.2,.05,.6]])
        direction=rng.normal(size=(3,3));direction=(direction+direction.T)/2
        nu,omega=.3,.2;dn,dw=.7,-.4;eps=1e-6
        value,g=moment_objective_and_gradient(rois,Gamma,nu,omega,source_scale=2.)
        plus=moment_objective_and_gradient(rois,Gamma+eps*direction,nu+eps*dn,omega+eps*dw,source_scale=2.)[0]
        minus=moment_objective_and_gradient(rois,Gamma-eps*direction,nu-eps*dn,omega-eps*dw,source_scale=2.)[0]
        expected=float(np.sum(g[0]*direction)+g[1]*dn+g[2]*dw)
        self.assertAlmostEqual((plus-minus)/(2*eps),expected,places=6)
        self.assertGreater(value,0)

    def test_known_nonnegative_quadratic_optimum_and_strong_convexity_gap(self):
        state=fit([training()]);model=state.models['fitA']
        # For this actual2edge path: target=P; M=(.5Gamma+1.5nu+.5omega)P.
        c=np.array([.5,1.5,.5]);optimum=c/(1+c@c);fstar=1/(1+c@c)
        np.testing.assert_allclose([model.Gamma[0,0],model.nu,model.omega],optimum,atol=2e-5)
        self.assertGreaterEqual(model.fit_info['gap_bound']+1e-12,model.fit_info['loss']-fstar)
        self.assertLessEqual(model.fit_info['relative_gap'],1e-6)
        self.assertEqual(model.fit_info['status'],'converged')
        self.assertLessEqual(model.fit_info['accepted_steps'],2000)
        self.assertGreaterEqual(model.nu,0);self.assertGreaterEqual(model.omega,0)
        self.assertEqual(state.cost['scientific_fitting_objects'],0)

    def test_per_source_scale_invariance_and_no_held_source_or_missing_source(self):
        a=training();b=training(image(source='fitB',roi='B:roi'),[10,30])
        state=fit([a,b]);A,B=state.models['fitA'],state.models['fitB']
        self.assertAlmostEqual(B.sigma/A.sigma,10,places=12)
        np.testing.assert_allclose(A.Gamma,B.Gamma,atol=1e-13)
        self.assertAlmostEqual(A.nu,B.nu,places=13)
        for kwargs in (dict(allowed_fit_sources=('fitA',),held_sources=('fitA',)),
                       dict(allowed_fit_sources=('fitA','missing'),held_sources=('heldE',))):
            with self.assertRaises(ValueError):
                fit_moment_shapes([a],evidence_kind='constructed',**kwargs)
        with self.assertRaises(ValueError):
            replace(a,input_ancestry=(InputAncestry('other-H','heldE'),InputAncestry('RNA','fitA',modality='training_truth')))
        with self.assertRaises(ValueError):
            replace(a,role='held_truth')

    def test_zero_source_one_edge_and_edge_empty_are_explicit(self):
        one=image(((0,0),(1,0)),roi='A:one',X=np.ones((1,2)),width=2)
        constant=image(roi='A:constant',X=np.ones((2,2)),width=2)
        state=fit([training(one,[7]),training(constant,[9,9])]);model=state.models['fitA']
        self.assertTrue(model.zero_contrast);self.assertEqual(model.sigma,1)
        self.assertEqual(model.fit_info['status'],'zero_contrast_source')
        self.assertEqual(model.fit_info['accepted_steps'],0)
        np.testing.assert_array_equal(predict_moment_shapes(state,one)['fitA'],np.zeros((1,1)))
        empty=image(((0,0),(3,3)),roi='E:empty',source='heldE',X=np.empty((0,2)),width=2)
        self.assertEqual(predict_moment_shapes(state,empty)['fitA'].shape,(0,0))
        with self.assertRaisesRegex(ValueError,'unavailable'):
            training(empty,[])

    def test_missing_edge_target_or_24_zero_padding_cannot_enter_fit(self):
        row=training()
        with self.assertRaisesRegex(ValueError,'Missing actual-edge'):
            replace(row,observed_edges=np.array([True,False]))
        with self.assertRaisesRegex(ValueError,'ORIGINAL'):
            replace(row,full_t=np.zeros(24),observed_edges=np.ones(24,bool))
        with self.assertRaises(ValueError):
            replace(row.image,X=np.zeros((24,1)))
        with self.assertRaises(ValueError):
            replace(row,full_t=[1,np.nan])

    def test_variable_geometry_prediction_psd_and_unprojected_diagonal_control(self):
        state=fit([training()]);img=image(source='heldE',roi='E:constantH',X=np.ones((2,1)))
        full=predict_moment_shapes(state,img)['fitA'];diagonal=predict_moment_shapes(state,img,diagonal_control=True)['fitA']
        m=state.models['fitA'];P=np.eye(2)-np.ones((2,2))/2
        L=np.array([[1,1,0],[0,1,1]],float)/np.sqrt(2)
        raw=img.X@m.Gamma@img.X.T+m.nu*np.diag(1+np.sum(img.X**2,axis=1))+m.omega*(L@L.T)
        np.testing.assert_allclose(full,P@raw@P,atol=1e-14)
        np.testing.assert_allclose(diagonal,P@np.diag(np.diag(raw))@P,atol=1e-14)
        wrong=P@np.diag(np.diag(P@raw@P))@P
        self.assertGreater(np.max(np.abs(diagonal-wrong)),.05)
        np.testing.assert_allclose(full@np.ones(2),0,atol=1e-14)
        self.assertGreaterEqual(np.linalg.eigvalsh(full).min(),-1e-12)
        with self.assertRaises(TypeError):
            predict_moment_shapes(state,training())  # No training truth object accepted at prediction.

    def test_native_edge_permutation_equivariance(self):
        state=fit([training()]);original=image()
        reversed_geometry=compile_geometry(original.geometry.support_ids[::-1],original.geometry.native_grid_xy[::-1],
            query_id=original.roi_id,source_group=original.source_group,geometry_input_id='different-order')
        # Canonical edge IDs preserve row correspondence despite support permutation.
        other=replace(original,geometry=reversed_geometry)
        np.testing.assert_allclose(predict_moment_shapes(state,original)['fitA'],predict_moment_shapes(state,other)['fitA'],atol=1e-14)

    def test_finite_caps_keep_feasible_unresolved_state_and_no_budget_extension(self):
        state=fit([training()],max_steps=0);m=state.models['fitA']
        self.assertEqual(m.fit_info['status'],'max_steps');self.assertEqual(m.fit_info['accepted_steps'],0)
        self.assertGreater(m.fit_info['gap_bound'],0);np.testing.assert_array_equal(m.Gamma,0)
        timed=fit([training()],max_seconds=0).models['fitA']
        self.assertEqual(timed.fit_info['status'],'time_limit');self.assertEqual(timed.fit_info['accepted_steps'],0)
        for change in (dict(max_steps=2001),dict(max_seconds=61),dict(max_halvings=41),dict(lambda_m=2)):
            with self.assertRaises(ValueError):
                MomentFitOptions(**change)

    def test_actual52_contract_is_available_but_tiny_is_never_a_scientific_config(self):
        row=training(image(width=52,X=np.arange(104.).reshape(2,52)/52))
        state=fit([row],max_steps=2)
        self.assertEqual(state.models['fitA'].Gamma.shape,(52,52))
        self.assertGreaterEqual(np.linalg.eigvalsh(state.models['fitA'].Gamma).min(),-1e-12)
        with self.assertRaisesRegex(ValueError,'52 H features'):
            fit_moment_shapes([training()],allowed_fit_sources=('fitA',),held_sources=(),evidence_kind='scientific')

    def test_no_pickle_persistence_content_source_hash_and_reload(self):
        state=fit([training()]);WORK.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK,prefix='moment-state-') as directory:
            root=Path(directory);state.save(root/'model');loaded=load_moment_state(root/'model')
            self.assertEqual(state.identity,loaded.identity)
            np.testing.assert_array_equal(predict_moment_shapes(state,image())['fitA'],predict_moment_shapes(loaded,image())['fitA'])
            with self.assertRaises(ValueError):
                loaded.models['fitA'].Gamma.setflags(write=True)
            path=root/'model/model.json';record=json.loads(path.read_text(encoding='utf-8'))
            record['models'][0]['implementation_sha256']='0'*64
            record.pop('metadata_hash');record['metadata_hash']=moments._hash(record)
            path.write_text(json.dumps(record),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'source hash'):
                load_moment_state(root/'model')
        with tempfile.TemporaryDirectory(dir=WORK,prefix='moment-tamper-') as directory:
            root=Path(directory);state.save(root/'model')
            with (root/'model/moments.npz').open('ab') as stream:
                stream.write(b'invented changed byte')
            with self.assertRaisesRegex(ValueError,'byte integrity'):
                load_moment_state(root/'model')


if __name__=='__main__':
    unittest.main()
