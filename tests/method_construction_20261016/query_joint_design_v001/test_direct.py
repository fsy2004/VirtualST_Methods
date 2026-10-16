"""Matched363ridge tests using invented fixed laws, never scientific fitting."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_joint_design_v001.population import compile_joint_population
from virtualst.method_construction_20261016.query_joint_design_v001.optimizer import optimize_joint_design
from virtualst.method_construction_20261016.query_joint_design_v001.direct import JointDirectROI,fit_joint_direct_ridge,load_joint_direct_model


NAMES=tuple(['intercept']+[f'invented_{i}' for i in range(362)])
def record(source,name,x,*,census=False):
    xy=np.asarray([(0,0),(1,0)] if census else [(x,y) for y in range(2) for x in range(3)])
    base=compile_geometry(tuple(f'{a}x{b}' for a,b in xy),xy,query_id=name,source_group=source,geometry_input_id='inventedH:'+name)
    pop=compile_joint_population(base);law=optimize_joint_design(pop,{})
    Z=np.zeros((pop.n_states,363));Z[:,0]=1;Z[:,1]=x;Z[:,2]=np.arange(pop.n_states);Z[:,3]=5
    ancestry=(InputAncestry('H:'+name,source,modality='h_only'),InputAncestry('Y:'+name,source,modality='training_truth'))
    return JointDirectROI(pop,law,Z,2+3*x,NAMES,'invented363schema',ancestry)


class JointDirectChecks(unittest.TestCase):
    def test_normal_equation_matches_independent_gradient_and_original_weights(self):
        rows=[record('s1','r1',1),record('s1','r2',3),record('s2','r3',2)]
        model=fit_joint_direct_ridge(rows,allowed_fit_sources=('s1','s2'),held_sources=('held',))
        self.assertAlmostEqual(model.mean[1],2.);self.assertEqual(model.scale[3],1.);self.assertEqual(model.mean[3],5.)
        gradient=model.coefficients.copy();gradient[0]=0
        for row,w in zip(rows,(.25,.25,.5)):
            Z=(row.Z-model.mean)/model.scale
            error=Z@model.coefficients-row.target_T
            gradient+=Z.T@(w*row.solution.p*error)
        np.testing.assert_allclose(gradient,0,atol=1e-10)
        self.assertEqual(model.metadata['cost']['closed_solves'],1)
        self.assertAlmostEqual(model.metadata['cost']['loss_mass'],1.)

    def test_census_zero_loss_keeps_original_mass_and_scaler_all_rows(self):
        rows=[record('s1','r1',1),record('s1','r2',3),record('s2','census',100,census=True)]
        model=fit_joint_direct_ridge(rows,allowed_fit_sources=('s1','s2'),held_sources=())
        self.assertAlmostEqual(model.mean[1],51.)
        self.assertAlmostEqual(model.metadata['cost']['loss_mass'],.5)
        # Independent score retains the .25/.25 original weights, not .5/.5.
        gradient=model.coefficients.copy();gradient[0]=0
        for row in rows[:2]:
            Z=(row.Z-model.mean)/model.scale
            gradient+=Z.T@(.25*row.solution.p*(Z@model.coefficients-row.target_T))
        np.testing.assert_allclose(gradient,0,atol=1e-10)

    def test_all_census_minimum_norm_has_no_closed_solve(self):
        rows=[record('s','c1',1,census=True),record('s','c2',5,census=True)]
        model=fit_joint_direct_ridge(rows,allowed_fit_sources=('s',),held_sources=())
        np.testing.assert_array_equal(model.coefficients,np.zeros(363))
        self.assertEqual(model.metadata['cost']['closed_solves'],0)
        self.assertIn('bypass',model.metadata['prediction_scope'])

    def test_fit_boundary_duplicate_ROI_and_schema_are_rejected(self):
        row=record('s','r',1)
        for rows,allowed,held in [([row],('s',),('s',)),([row,row],('s',),()),([row],('unknown',),())]:
            with self.assertRaises(ValueError):fit_joint_direct_ridge(rows,allowed_fit_sources=allowed,held_sources=held)
        model=fit_joint_direct_ridge([row],allowed_fit_sources=('s',),held_sources=('h',))
        with self.assertRaises(ValueError):model.predict_features(row.Z,feature_identity='different')
        with self.assertRaises(ValueError):model.coefficients.setflags(write=True)

    def test_direct_model_roundtrip_and_tamper(self):
        row=record('s','r',2);model=fit_joint_direct_ridge([row],allowed_fit_sources=('s',),held_sources=('h',))
        work=Path('work/research_hub_20261016/joint_direct_v001');work.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as temp:
            folder=Path(temp)/'model';model.save(folder);other=load_joint_direct_model(folder)
            self.assertEqual(other.identity,model.identity)
            np.testing.assert_array_equal(other.predict_features(row.Z,feature_identity=row.feature_identity),model.predict_features(row.Z,feature_identity=row.feature_identity))
            path=folder/'arrays.npz';blob=bytearray(path.read_bytes());blob[-1]^=1;path.write_bytes(blob)
            with self.assertRaises(ValueError):load_joint_direct_model(folder)


if __name__=='__main__':unittest.main()
