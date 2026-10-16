"""Fixed compiler/fit-only preprocessing on entirely constructed inputs."""
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.contract import PilotImageCase
from virtualst.method_construction_20261016.query_sampling_v001.features import (
    DIRECT_FEATURE_NAMES, EDGE_FEATURE_NAMES, DirectConditionalAdapter, EdgeFeatureRecord,
    EdgeFeatureScaler, compile_h_context, direct_features, edge_features,
    fit_edge_scaler, fit_h_projection, validate_frozen_h_projection,
)
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import (
    EndpointCounts, HOnlyQueryContext, SIX_GENE_IDS, estimate_query, freeze_helper, prepare_acquisition,
)
from virtualst.method_construction_20261016.query_sampling_v001.learning import (
    DirectTrainingROI, InputAncestry, TrainingROI, fit_direct_conditional_ridge, fit_supervised_helper,
)


WORK=Path(__file__).resolve().parents[3]/'work/method_construction_20261016/query_sampling_v001/learning'
SQUARE=((0,0),(1,0),(0,1),(1,1))


def design(points=SQUARE,source='A',roi='a1'):
    return compile_geometry(tuple(f'{x}x{y}' for x,y in points),np.array(points,dtype=np.int64),
        query_id=roi,source_group=source,geometry_input_id=f'geometry:{roi}')


def context(d):
    return HOnlyQueryContext(d.fingerprint,d.support_ids,np.arange(len(d.support_ids)*8).reshape(-1,8)/7,
        'constructed-PCA8-v1',f'H:{d.query_id}')


def helper(d):
    values=np.arange(d.n_edges,dtype=float)-np.mean(np.arange(d.n_edges,dtype=float))
    return freeze_helper(d,values,feature_identity='constructed-scaled52-v1',
        model_identity='constructed-frozen-candidate-v1',training_design='rb')


def observation(request):
    # Each original coordinate has a deterministic six-gene vector; order
    # changes cannot change the underlying endpoint law.
    rows=[]
    for ident in request.endpoint_ids:
        x,y=(int(v) for v in ident.split('x'))
        rows.append(np.arange(1,7)+x+2*y)
    return EndpointCounts(request.fingerprint,request.query_id,request.source_group,
        request.endpoint_ids,SIX_GENE_IDS,np.array(rows),np.ones((len(rows),6),bool),'fixture-RNA')


def edge_record(d,offset=0):
    H=context(d)
    X,names,identity=edge_features(d,H)
    X=np.array(X,copy=True);X[:,0]+=offset
    # Exercise exact constant SD policy independently from native edge values.
    X[:,51]=13.
    return EdgeFeatureRecord(source_group=d.source_group,roi_id=d.query_id,design=d,X=X,
        feature_names=names,feature_identity=identity,input_ancestry=(InputAncestry(f'H:{d.query_id}',d.source_group),))


class FixedFeatureTests(unittest.TestCase):
    def test_exact52_endpoint_invariance_and_svec_frobenius(self):
        d=design(((0,0),(1,0)));H=context(d)
        X,names,identity=edge_features(d,H)
        x,y=H.features
        expected=list((x+y)/2)+list(abs(x-y))
        outer=(np.outer(x,y)+np.outer(y,x))/2
        expected.extend(outer[i,j]*(1 if i==j else np.sqrt(2)) for i in range(8) for j in range(i,8))
        self.assertEqual(X.shape,(1,52));self.assertEqual(len(names),52)
        np.testing.assert_allclose(X[0],expected,atol=1e-14)
        self.assertAlmostEqual(float(X[0,16:]@X[0,16:]),float(np.sum(outer**2)),places=10)
        swapped=dataclasses.replace(H,features=H.features[::-1])
        other,other_names,other_identity=edge_features(d,swapped)
        np.testing.assert_array_equal(X,other);self.assertEqual(names,other_names);self.assertEqual(identity,other_identity)
        with self.assertRaises(ValueError):
            X.setflags(write=True)

    def test_source_roi_edge_weighted_shared_scaler_and_centered_helpers(self):
        records=(edge_record(design(),0),edge_record(design(SQUARE+((2,0),(2,1)),roi='a2'),10),
                 edge_record(design(source='B',roi='b1'),30))
        scaler=fit_edge_scaler(records,allowed_fit_sources=('A','B'),held_sources=('E',),evidence_kind='constructed')
        X=np.vstack([r.X for r in records]);weights=np.r_[np.full(4,.25/4),np.full(7,.25/7),np.full(4,.5/4)]
        expected_mean=weights@X
        expected_mean[51]=13.
        expected_scale=np.sqrt(weights@((X-expected_mean)**2));expected_scale[51]=1
        np.testing.assert_allclose(scaler.centers,expected_mean,atol=1e-13)
        np.testing.assert_allclose(scaler.scales,expected_scale,atol=1e-13)
        self.assertGreater(abs(scaler.centers[0]-X[:,0].mean()),1)
        self.assertEqual(scaler.scales[51],1)
        self.assertEqual(tuple(r.risk_weight for r in scaler.fitting_records),(.25,.25,.5))
        training=[]
        for record in records:
            transformed=scaler.transform(record.X,feature_names=record.feature_names,feature_identity=record.feature_identity)
            training.append(TrainingROI(source_group=record.source_group,roi_id=record.roi_id,design=record.design,
                X=transformed,full_t=2+np.arange(record.design.n_edges)**2,
                feature_names=record.feature_names,feature_identity=scaler.output_feature_identity,
                input_ancestry=record.input_ancestry+(InputAncestry('truth:'+record.roi_id,record.source_group,modality='training_truth'),)))
        for mode in ('rb','srs'):
            model=fit_supervised_helper(training,allowed_fit_sources=('A','B'),held_sources=('E',),mode=mode,evidence_kind='constructed')
            for roi in training:
                b=model.predict(roi.X,feature_names=roi.feature_names,feature_identity=roi.feature_identity)
                self.assertAlmostEqual(float(b.mean()),0,places=13)
        # Changing full training truth cannot affect this H-only scaler.
        raw_training=[dataclasses.replace(roi,X=record.X,feature_identity=record.feature_identity)
            for roi,record in zip(training,records)]
        second=fit_edge_scaler(raw_training,allowed_fit_sources=('A','B'),held_sources=('E',),evidence_kind='constructed')
        changed_truth=[dataclasses.replace(roi,full_t=roi.full_t+9000) for roi in raw_training]
        third=fit_edge_scaler(changed_truth,allowed_fit_sources=('A','B'),held_sources=('E',),evidence_kind='constructed')
        np.testing.assert_array_equal(scaler.centers,second.centers)
        np.testing.assert_array_equal(second.centers,third.centers)
        np.testing.assert_array_equal(second.scales,third.scales)
        self.assertTrue(all(a.modality=='h_only' for a in second.input_ancestry))
        self.assertEqual(scaler.cost.scientific_fitting_objects,0)
        self.assertEqual(scaler.cost.fitting_objects,1)

    def test_edge_scaler_source_schema_and_reload_tamper(self):
        record=edge_record(design())
        for args in (dict(allowed_fit_sources=('B',),held_sources=()),
                     dict(allowed_fit_sources=('A',),held_sources=('A',))):
            with self.assertRaises(ValueError):
                fit_edge_scaler([record],evidence_kind='constructed',**args)
        with self.assertRaises(ValueError):
            dataclasses.replace(record,input_ancestry=(InputAncestry('truth','A',modality='training_truth'),))
        with self.assertRaises(ValueError):
            dataclasses.replace(record,role='evaluation')
        scaler=fit_edge_scaler([record],allowed_fit_sources=('A',),held_sources=('E',),evidence_kind='constructed')
        with self.assertRaises(ValueError):
            scaler.transform(record.X,feature_names=record.feature_names,feature_identity='changed')
        WORK.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            manifest=scaler.save(Path(tmp)/'scaler');loaded=EdgeFeatureScaler.load(manifest)
            self.assertEqual(loaded.identity,scaler.identity)
            self.assertEqual(loaded.output_feature_identity,scaler.output_feature_identity)
            np.testing.assert_array_equal(loaded.centers,scaler.centers)
            np.testing.assert_array_equal(loaded.scales,scaler.scales)
            meta=json.loads(manifest.read_text());meta['feature_identity']='tampered'
            manifest.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                EdgeFeatureScaler.load(manifest)
        for values in (scaler.centers,scaler.scales,record.X):
            with self.assertRaises(ValueError):
                values.setflags(write=True)

    def test_exact362_original_slots_masks_counts_edges_and_candidate(self):
        d=design(tuple((x+4,y+8) for x,y in SQUARE));H=context(d);b=helper(d)
        request=prepare_acquisition(d,[b],draw_index=0,image_context=H)
        obs=observation(request)
        z,names,_=direct_features(d,request,obs,H,helper=b)
        self.assertEqual(z.shape,(362,));self.assertEqual(len(names),362);self.assertEqual(names,DIRECT_FEATURE_NAMES)
        byname=dict(zip(names,z));self.assertEqual(byname['intercept'],1)
        for i,(x,y) in enumerate(d.native_grid_xy):
            slot=4*(int(y)%4)+(int(x)%4)
            np.testing.assert_array_equal([byname[f'H_slot{slot}_pc{k}'] for k in range(8)],H.features[i])
            self.assertEqual(byname[f'catalogue_slot{slot}'],1)
            self.assertEqual(byname[f'assayed_slot{slot}'],int(d.support_ids[i] in request.endpoint_ids))
        for slot in set(range(16))-{0,1,4,5}:
            self.assertEqual(byname[f'catalogue_slot{slot}'],0)
            self.assertEqual(byname[f'assayed_slot{slot}'],0)
        for ident,row in zip(obs.endpoint_ids,obs.counts):
            x,y=(int(v) for v in ident.split('x'));slot=4*(y%4)+x%4
            np.testing.assert_array_equal([byname[f'count_slot{slot}_{g}'] for g in SIX_GENE_IDS],row)
        self.assertEqual(byname['population_edges'],4)
        self.assertEqual(byname['unique_assayed_supports'],len(request.endpoint_ids))
        self.assertEqual(byname['molecular_only_RB'],estimate_query(d,request,obs,mode='rb').value)
        self.assertEqual(byname['candidate_assisted_RB'],estimate_query(d,request,obs,mode='rb',helper=b).value)
        a=obs.counts[:,:2].sum();beta=obs.counts[:,2:].sum()
        self.assertEqual(byname['sum_A2_squared'],a*a);self.assertEqual(byname['sum_B4_squared'],beta*beta)
        self.assertEqual(byname['sum_A2_times_sum_B4'],a*beta)
        # Four native edges occupy h0,h3,v12,v13 in original row-major slots.
        self.assertEqual({i for i in range(24) if byname[f'edge_present_slot{i}']},{0,3,12,13})
        self.assertEqual(sum(byname[f'edge_observed_slot{i}'] for i in range(24)),2)
        for e,(first,second) in enumerate(d.edge_ids):
            ax,ay=(int(v)%4 for v in first.split('x'));bx,by=(int(v)%4 for v in second.split('x'))
            slot=3*ay+min(ax,bx) if ay==by else 12+4*min(ay,by)+ax
            self.assertEqual(byname[f'frozen_b_slot{slot}'],b.values[e])
        reverse=dataclasses.replace(obs,endpoint_ids=obs.endpoint_ids[::-1],gene_ids=obs.gene_ids[::-1],
            counts=obs.counts[::-1,::-1],observed=obs.observed[::-1,::-1])
        np.testing.assert_array_equal(direct_features(d,request,reverse,H,helper=b)[0],z)

    def test_direct_features_depend_on_observable_S_not_history_and_require_prebinding(self):
        d=design();H=context(d);b=helper(d)
        group=next(indices for indices in d.endpoint_groups.values() if len(indices)>1)
        features=[]
        for i in group:
            request=prepare_acquisition(d,[b],draw_index=i,image_context=H)
            features.append(direct_features(d,request,observation(request),H,helper=b)[0])
        for z in features[1:]:
            np.testing.assert_array_equal(z,features[0])
        request=prepare_acquisition(d,draw_index=0,image_context=H)
        with self.assertRaises(ValueError):
            direct_features(d,request,observation(request),H,helper=b)
        request=prepare_acquisition(d,[b],draw_index=0,image_context=H)
        with self.assertRaises(ValueError):
            direct_features(d,request,observation(request),dataclasses.replace(H,input_identity='changed'),helper=b)

    def test_concrete_direct_adapter_binds_candidate_and_uses_fitted_scaler(self):
        d=design();H=context(d);b=helper(d);rows=[]
        for i in range(d.n_designs):
            request=prepare_acquisition(d,[b],draw_index=i,image_context=H)
            z,names,identity=direct_features(d,request,observation(request),H,helper=b);rows.append(z)
        roi=DirectTrainingROI(source_group='A',roi_id=d.query_id,design=d,Z=np.array(rows),target_T=17,
            state_probabilities=d.probabilities,feature_names=names,feature_identity=identity,
            input_ancestry=(InputAncestry('H:a1','A'),InputAncestry('truth:a1','A',modality='training_truth')))
        model=fit_direct_conditional_ridge([roi],allowed_fit_sources=('A',),held_sources=('E',),evidence_kind='constructed')
        adapter=DirectConditionalAdapter(model).for_design(d,b)
        request=prepare_acquisition(d,[b],draw_index=0,image_context=H,direct_model_identities=(adapter.identity,))
        self.assertAlmostEqual(adapter.predict_query(H,request,observation(request)),17,places=11)
        other=freeze_helper(d,b.values+1,feature_identity=b.feature_identity,model_identity='other',training_design='rb')
        with self.assertRaises(ValueError):
            DirectConditionalAdapter(model).for_design(d,other).predict_query(H,request,observation(request))

    def test_projection_fallback_and_historical_ancestry_producer_checks(self):
        rng=np.random.default_rng(42);images={}
        for case in ('B1','C1','D1'):
            images[case]=PilotImageCase(case,case+'source',tuple(f'{x}x{y}' for x,y in SQUARE),
                np.array(SQUARE,dtype=np.int64),rng.normal(size=(4,768)),case+'-H-input','frozen-H-producer',
                {'execution_kind':'constructed_fixture'})
        projection=fit_h_projection(images,evidence_kind='constructed')
        args=dict(expected_identity=projection.identity,feature_producer_identity='frozen-H-producer',
            fitting_case_input_ids={c:images[c].input_identity for c in images},
            fitting_source_groups={c:images[c].source_group for c in images})
        self.assertIs(validate_frozen_h_projection(projection,**args),projection)
        d=design(source='B1source');H=compile_h_context(d,images['B1'],projection,
            expected_projection_identity=projection.identity)
        self.assertEqual(H.features.shape,(4,8))
        for changed in (dict(expected_identity='wrong'),dict(feature_producer_identity='wrong'),
                        dict(fitting_case_input_ids={'B1':'other','C1':'C1-H-input','D1':'D1-H-input'})):
            with self.assertRaises(ValueError):
                validate_frozen_h_projection(projection,**(args|changed))
        with self.assertRaises(ValueError):
            compile_h_context(d,images['B1'],projection,expected_projection_identity='wrong')
        changed_rows=('badprefix:'+projection.fit_row_ids[0],)+tuple(projection.fit_row_ids[1:])
        changed=dataclasses.replace(projection,fit_row_ids=changed_rows)
        with self.assertRaises(ValueError):
            validate_frozen_h_projection(changed,**(args|{'expected_identity':changed.identity}))


if __name__=='__main__':
    unittest.main()
