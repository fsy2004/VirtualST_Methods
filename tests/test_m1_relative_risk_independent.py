"""D133 independent computational checks: manual oracles, no scientific input.

Only this new file and SOURCE_REVIEW_v001.json are writable by the reviewer.
Run once with python -B; callback attempts remain cumulative in the review.
No historical suite, resource fixture, data loader, NPZ, or scientific run.
"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
import json
import math
import sys
import time
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from src import m1_relative_risk_learner as L
from src import m1_relative_risk_data as D
from src import run_m1_relative_risk_real as R
from src.m1_soft_reference_learner import ImagePatient, FitTruth

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT/'workstreams/method_innovation/increment_20261002/SOURCE_REVIEW_v001.json'
CALLBACKS, PURE_CHECKS = [], []
PINNED = {
    'src/m1_relative_risk_learner.py': 'aaf68ef71bc9ac5d3087366139cdb1140b8b6d4b85ce9fe8237525df58148494',
    'src/m1_relative_risk_data.py': '4a8dfa915df74889d521faffbf1f29084e9e4fca29dbc95c616cc3d9eb9c4858',
    'src/run_m1_relative_risk_real.py': '823d3189a900711639c3c8a212794c30cb8b5f784b67732352f88814e3cdaf58',
    'src/run_m1_relative_risk_resource.py': '0cab7a67fcc1bf4a7344e0dd1bd5955d1c194ce1c2ef86c323eb059f563b3f01',
    'tests/test_m1_relative_risk_runner.py': 'd2e863cb5476f74a72119b975b8fe8730ae2997d31ccc05b7ccff74cbc997b87',
}


def registered(label, callback):
    if len(CALLBACKS) >= 24:
        raise RuntimeError('Independent cumulative callback cap')
    row = {'index': len(CALLBACKS)+1, 'label': label, 'status': 'STARTED'}
    CALLBACKS.append(row)
    try:
        result = callback()
        row['status'] = 'RETURNED'
        if isinstance(result, L.CorrectionModel):
            row['diagnostics'] = result.diagnostics
        return result
    except Exception as exc:
        row.update(status='RAISED', error=repr(exc))
        if hasattr(exc, 'diagnostics'):
            row['diagnostics'] = exc.diagnostics
        raise


def manual(h_value=1., r_value=1., singular=False, invalid_null=False):
    """Scalar exact problem embedded in the prescribed full773 coordinates."""
    keys = ('P0','P1','P2','P3')
    fmap = L.FeatureMap(keys, np.zeros(L.DIMENSION), np.ones(L.DIMENSION))
    H = np.eye(L.DIMENSION) if not singular else np.diag(np.r_[1.,np.zeros(L.DIMENSION-1)])
    h = np.zeros(L.DIMENSION); h[0] = h_value
    T = np.zeros((3,L.DIMENSION)); T[:,0] = 1.
    if invalid_null: T[:,1] = 1.
    return L.FittingPreparation(fmap, 1., 1., H, h, max(1.,r_value*r_value), T,
        np.full(3,r_value), keys, keys[:3], (2,2,2,2))


def toy_sources():
    images, truths = {}, {}
    for j,p in enumerate(('P0','P1','P2','P3','Q')):
        n = 2+j
        x = np.zeros((n,768)); x[:,0] = j+np.arange(n)/n
        depth = np.linspace(0,1,n)
        a = (depth-depth.mean())/np.sum((depth-depth.mean())**2)
        images[p] = ImagePatient(p,x,depth,np.ones(n,bool),np.ones(n,bool),
            np.zeros(n,bool),np.ones(n,bool),a)
        y = .2+.03*j+.1*depth
        truths[p] = FitTruth(p,y,np.ones(n,bool),a,True)
    return images,truths


class IndependentChecks(unittest.TestCase):
    def test_01_inactive_and_active_manual_primal_dual(self):
        for active in (False,True):
            prep = manual(.1 if active else 1.,2. if active else 1.)
            expected_w, expected_mu = (.2,16.) if active else (.5,0.)
            relative_primal = -.72 if active else -.5
            for arm in L.ARMS:
                model = registered(('active_' if active else 'inactive_')+arm,
                    lambda: L.fit_correction(prep,arm,1.,None if arm==R.MEAN else 1.))
                self.assertAlmostEqual(model.coef[0],expected_w,places=6)
                self.assertLess(np.linalg.norm(model.coef[1:]),1e-12)
                c = model.diagnostics['certificate']
                target = relative_primal+(prep.r[0]**2 if arm==R.ABSOLUTE else 0.)
                self.assertAlmostEqual(c['primal'],target,places=6)
                self.assertAlmostEqual(c['native_multiplier'],expected_mu,places=4)
                # Fresh independent scalar dual, separate from author Woodbury/Cholesky.
                K = 2.+c['native_multiplier']
                b = prep.r[0]+c['native_multiplier']*prep.h[0]
                dual = -b*b/K+(prep.r[0]**2 if arm==R.ABSOLUTE else 0.)
                self.assertLessEqual(c['dual_lower_bound'],dual+1e-11)
                self.assertLessEqual(abs(c['primal']-dual),c['gap_tolerance'])
                self.assertTrue(c['accepted'])
                self.assertLessEqual(c['native_q'],c['native_feasibility_tolerance'])
                self.assertLessEqual(c['linear_residual'],1e-9)
                np.testing.assert_allclose(c['patient_weights'],np.full(3,1/3),atol=1e-14)
                PURE_CHECKS.append({'type':'manual_scalar_primal_dual','arm':arm,
                    'active':active,'expected_w':expected_w,'expected_mu':expected_mu,'expected_primal':target})

    def test_02_exact_zero_invalid_null_and_nearzero(self):
        prep = manual(0.,1.,singular=True)
        model = registered('exact_h0_valid_rowspace',lambda:L.fit_correction(prep,R.CANDIDATE,1.,1.))
        self.assertEqual(model.status,'ZERO_CORRECTION')
        self.assertTrue(np.array_equal(model.coef,np.zeros(L.DIMENSION)))
        c = model.diagnostics['certificate']
        self.assertEqual(c['null_dimension'],772)
        self.assertEqual(c['report_null_error'],0.)
        self.assertIsNone(c['native_multiplier'])
        with self.assertRaisesRegex(L.NumericalFailure,'NON_SLATER_NULLSPACE'):
            registered('exact_h0_invalid_rowspace',lambda:L.fit_correction(
                manual(0.,1.,singular=True,invalid_null=True),R.CANDIDATE,1.,1.))
        near = registered('nonzero_small_h_ordinary_mean',lambda:L.fit_correction(manual(1e-6),R.MEAN,1.,None))
        self.assertEqual(near.status,'CONVERGED')
        self.assertEqual(near.diagnostics['certificate']['certificate_type'],'FRESH_FULL_CHOLESKY_PRIMAL_DUAL')
        self.assertGreater(near.coef[0],0.)
        self.assertAlmostEqual(near.coef[0],2e-6,places=10)
        PURE_CHECKS.append({'type':'h0_separate_nonSlater','null_dimension':772,
            'near_h':1e-6,'no_rounding_to_exact_zero':True})

    def test_03_patient_equal_statistics_and_support_join(self):
        images,truths = toy_sources(); keys=tuple(p for p in images if p!='Q')
        fields={p:np.full(len(images[p].embeddings),.25) for p in keys}
        prep=L.prepare_fitting({p:images[p] for p in keys},{p:truths[p] for p in keys},fields)
        raw={p:np.column_stack((np.ones(len(images[p].embeddings)),images[p].embeddings,
            images[p].relative_depth,images[p].anchored_tumor,images[p].tumor,images[p].stroma)) for p in keys}
        weights={p:1/(4*len(raw[p])) for p in keys}
        mean=sum(weights[p]*raw[p].sum(0) for p in keys);mean[0]=0
        variance=sum(weights[p]*np.sum((raw[p]-mean)**2,0) for p in keys)
        sd=np.sqrt(variance);sd[sd<1e-12]=1;sd[0]=1
        np.testing.assert_allclose(prep.feature_map.mean,mean,atol=1e-14)
        np.testing.assert_allclose(prep.feature_map.sd,sd,atol=1e-14)
        phi={p:(raw[p]-mean)/sd for p in keys}
        ybar=sum(float(truths[p].fraction.mean()) for p in keys)/4
        sigma=max(math.sqrt(sum(float(np.mean((truths[p].fraction-ybar)**2)) for p in keys)/4),1e-6)
        cF=sum(float(images[p].operator@images[p].operator) for p in keys)/4
        H=sum(weights[p]*(phi[p].T@phi[p]) for p in keys)
        h=sum(weights[p]*phi[p].T@((truths[p].fraction-fields[p])/sigma) for p in keys)
        N0=sum(weights[p]*np.sum(((truths[p].fraction-fields[p])/sigma)**2) for p in keys)
        T=np.stack([images[p].operator@phi[p]/math.sqrt(cF) for p in keys])
        r=np.array([images[p].operator@(truths[p].fraction-fields[p])/(sigma*math.sqrt(cF)) for p in keys])
        np.testing.assert_allclose(prep.H,H,atol=1e-13);np.testing.assert_allclose(prep.h,h,atol=1e-13)
        np.testing.assert_allclose(prep.T,T,atol=1e-13);np.testing.assert_allclose(prep.r,r,atol=1e-13)
        self.assertAlmostEqual(prep.N0,N0,places=12)
        self.assertAlmostEqual(prep.sigma,sigma,places=14);self.assertAlmostEqual(prep.c_F,cF,places=14)
        w=np.zeros(L.DIMENSION);w[0]=.04;w[1]=.07
        direct=sum(float(np.mean(((fields[p]+sigma*(phi[p]@w)-truths[p].fraction)/sigma)**2)) for p in keys)/4
        self.assertAlmostEqual(direct-N0,float(w@H@w-2*h@w),places=12)
        for j,p in enumerate(keys):
            report=(5000*float(images[p].operator@(fields[p]+sigma*(phi[p]@w)-truths[p].fraction)))**2
            self.assertAlmostEqual(report/(5000**2*sigma**2*cF),(T[j]@w-r[j])**2,places=10)
        bad_y=truths['P0'].fraction.copy();bad_y[0]=np.nan
        bad={p:truths[p] for p in keys};bad['P0']=FitTruth('P0',bad_y,np.array([False,True]),images['P0'].operator,True)
        with self.assertRaisesRegex(ValueError,'every fixed support row valid'):
            L.prepare_fitting({p:images[p] for p in keys},bad,fields)
        invalid={**fields,'P0':np.array([-2.,2.])}
        with self.assertRaisesRegex(ValueError,'complete baseline'):
            L.prepare_fitting({p:images[p] for p in keys},{p:truths[p] for p in keys},invalid)
        PURE_CHECKS.append({'type':'independent_direct_patient_equal_statistics','rows':[2,3,4,5],
            'full_basis':773,'native_and_5000_report_units':True,'invalid_support_rejected':True})

    def test_04_gradient_and_dual_separate_no_fit(self):
        prep=manual();T=prep.T.copy();T[:,:2]=[[1.,.3],[-.2,1.],[.4,-.6]]
        r=np.array([.2,-.4,.9]);prep=replace(prep,T=T,r=r)
        w=np.zeros(L.DIMENSION);w[:2]=[.13,-.21]
        pi=np.array([.2,.5,.3]);mu=.7
        for arm in L.ARMS:
            tau=None if arm==R.MEAN else 1.
            value,grad,q,actualpi,loss=L._objective(prep,w,arm,1.,tau)
            z=T@w;ell=(z-r)**2 if arm==R.ABSOLUTE else z*z-2*r*z
            if arm==R.MEAN:expected=float(ell.mean())+w@w
            else:
                maxloss=float(ell.max());expected=maxloss+math.log(float(np.exp(ell-maxloss).mean()))+w@w
            self.assertAlmostEqual(value,expected,places=13)
            for j in range(2):
                e=np.zeros(L.DIMENSION);e[j]=1e-6
                numeric=(L._objective(prep,w+e,arm,1.,tau)[0]-L._objective(prep,w-e,arm,1.,tau)[0])/2e-6
                self.assertAlmostEqual(numeric,grad[j],places=8)
            chosen=np.full(3,1/3) if arm==R.MEAN else pi
            K=np.eye(2)+(T[:,:2].T*chosen)@T[:,:2]+mu*np.eye(2)
            b=T[:,:2].T@(chosen*r)+mu*prep.h[:2]
            u=np.linalg.solve(K,b)
            dual=-float(b@u)
            if arm==R.ABSOLUTE:dual+=float(chosen@(r*r))
            if arm!=R.MEAN:dual-=float(np.sum(chosen*np.log(3*chosen)))
            got=L._dual_eval(prep,chosen,mu,arm,1.,tau)
            self.assertAlmostEqual(got[0],dual,places=12)
            np.testing.assert_allclose((prep.eigenvectors@got[3])[:2],u,atol=1e-13)
            PURE_CHECKS.append({'type':'gradient_and_independent_2x2_dual','arm':arm,
                'central_difference_coordinates':2,'fit_callbacks':0})
        # At w0 relative weights are uniform; absolute weights depend on r².
        zero=np.zeros(L.DIMENSION)
        np.testing.assert_allclose(L._objective(prep,zero,R.CANDIDATE,1.,1.)[3],np.full(3,1/3))
        self.assertGreater(np.linalg.norm(L._objective(prep,zero,R.ABSOLUTE,1.,1.)[3]-np.full(3,1/3)),.01)

    def test_05_deployment_only_and_complete_baseline(self):
        images,truths=toy_sources();fmap=L.FeatureMap.fit({p:images[p] for p in images if p!='Q'})
        coef=np.zeros(L.DIMENSION);coef[0]=.4
        model=L.CorrectionModel(fmap,.5,coef,fmap.patients,R.MEAN,1.,None,1.,{'status':'CONVERGED'})
        n=len(images['Q'].embeddings);b=np.linspace(.7,.9,n)
        packet={'field':b,'raw_field':np.full(n,-7.),'unclipped_field':np.full(n,2.)}
        first=L.predict_correction(model,images['Q'],packet,alpha=.5)
        truths['Q']=replace(truths['Q'],fraction=np.zeros(n))
        again=L.predict_correction(model,images['Q'],packet,alpha=.5)
        np.testing.assert_array_equal(first['field'],again['field'])
        np.testing.assert_allclose(first['baseline'],b)
        np.testing.assert_allclose(first['raw'],b+.1)
        np.testing.assert_array_equal(first['field'],np.clip(b+.1,0,1))
        snapshot=L.model_snapshot(model)
        self.assertFalse(set(snapshot)&{'H','h','T','r','fraction','valid_native','operator'})
        # Query/operator cannot affect construction of the full field.
        noquery=replace(images['Q'],operator=None)
        np.testing.assert_array_equal(first['field'],L.predict_correction(model,noquery,packet,.5)['field'])
        with self.assertRaises(ValueError):L.predict_correction(model,images['P0'],{'field':np.ones(2)})
        with self.assertRaises(ValueError):L.predict_correction(model,images['Q'],{'field':np.full(n,2.)})
        PURE_CHECKS.append({'type':'deployment_no_truth_or_query','full_baseline_offset_distinction':True,
            'alpha':.5,'sigma_applied_only_to_correction':True})

    def test_06_strict_provider_cache_roles_and_failure_accounting(self):
        images,truths=toy_sources();F=('P0','P1','P2','P3');seen=[];events=[]
        def prepare(im,yt):
            self.assertEqual(tuple(im),tuple(yt));seen.append(tuple(im))
            return SimpleNamespace(patients=tuple(im),counters={'PCA_fits':1,
                'reference_preparation_attempts':len(im)+1,'lloyd_updates':20*(len(im)+1),
                'supervised_fits':0,'coupling_requests':0})
        def fit(prep,*policy):
            self.assertEqual(policy,('ROW_RESIDUAL',.5,.01));prep.counters['supervised_fits']+=1
            prep.counters['coupling_requests']+=len(prep.patients)
            return SimpleNamespace(patients=prep.patients,status='CONVERGED',arm=policy[0],tau=policy[1],ridge=policy[2])
        def predict(model,image):
            self.assertNotIn(image.patient,model.patients)
            n=len(image.embeddings)
            return {'field':np.full(n,.4),'raw_field':np.full(n,-5.),'unclipped_field':np.full(n,.4),
                'diagnostics':{'status':'CONVERGED','counters':{'deployment_coupling_requests':1}}}
        def observer(event,detail):
            events.append(event)
            if event=='before_prepare':registered('baseline_prepare_fit:'+','.join(detail['fitting']),lambda:None)
        provider=D.BaselineProvider(images,truths,observer)
        with patch.object(D,'prepare_fold',prepare),patch.object(D,'fit_arm',fit),patch.object(D,'predict_arm',predict):
            fields=provider.crossfit(F)
            self.assertEqual(set(fields),set(F))
            self.assertEqual(set(seen),{tuple(q for q in F if q!=p) for p in F})
            outside=provider.predict(F,'Q')
            provider.truths['Q']=object() # Target truth cannot enter prediction or source guards.
            self.assertIs(outside,provider.predict(tuple(reversed(F)),'Q'))
            self.assertIs(outside,provider.predict(F,'Q'))
            self.assertEqual(tuple(seen[-1]),F)
            with self.assertRaises(ValueError):provider.predict(F,'P0')
            provider.images['Q']=replace(images['Q'],embeddings=images['Q'].embeddings+.1)
            with self.assertRaisesRegex(ValueError,'Same-ID image'):provider.predict(F,'Q')
        stats=provider.stats()
        self.assertEqual(stats['baseline_fit_calls'],5);self.assertEqual(stats['supervised_fits'],5)
        self.assertEqual(stats['baseline_prediction_calls'],5);self.assertEqual(stats['baseline_prediction_cache_hits'],2)
        self.assertEqual(stats['reference_preparation_attempts'],21)
        self.assertEqual(stats['baseline_training_recipient_packets'],16)
        self.assertEqual(stats['baseline_ROW_coupling_requests'],21)
        self.assertEqual(events.count('before_prepare'),5);self.assertEqual(events.count('before_fit'),5)
        def reject(event,detail):
            if event=='before_prepare':
                registered('guard_rejection_before_baseline_work',lambda:None)
                raise RuntimeError('registered cap refusal')
        failed=D.BaselineProvider(images,truths,reject)
        with patch.object(D,'prepare_fold',side_effect=AssertionError('expensive work was reached')):
            with self.assertRaisesRegex(RuntimeError,'cap refusal'):failed.model(F[:3])
            with self.assertRaises(D.BaselineFailure):failed.model(F[:3])
        self.assertEqual(failed.stats()['baseline_fit_attempts'],1)
        self.assertEqual(failed.stats()['baseline_fit_calls'],0)
        self.assertEqual(failed.stats()['baseline_preparation_calls'],0)
        self.assertEqual(failed.fit_journal[0]['status'],'FAILED')
        PURE_CHECKS.append({'type':'strict_baseline_exactF_mock','unique_fit_callbacks':6,
            'all_nuisance_inputs_exclude_recipient':True,'target_truth_ignored':True,'failed_no_retry':True})

    def test_07_exact_clipped_shrink_manual_cases(self):
        for target,expected in ((0.,.3),(1.,.8),(1.5,.8)):
            result=R.exact_shrink([.2,.8],[1.,-1.],[1.,-1.],target)
            self.assertAlmostEqual(result['alpha'],expected,places=13)
        # Report increases to .8 at alpha=.6, then decreases to .6 at alpha=1.
        # b=(.2,.3), d=(2,1), a=(1,-1): g(0)=-.1; slope1 until.4,
        # then slope-1 until.7, then zero. Target.1 has roots.2 and.6: select.2.
        result=R.exact_shrink([.2,.3],[2.,1.],[1.,-1.],.1)
        self.assertAlmostEqual(result['alpha'],.2,places=13)
        self.assertLess(result['fraction_squared_error'],1e-28)
        self.assertEqual(R.exact_shrink([0.,1.],[-2.,2.],[1.,-1.],0.)['alpha'],0.)
        self.assertEqual(R.exact_shrink([.2,.8],[0.,0.],[1.,-1.],0.)['alpha'],0.)
        PURE_CHECKS.append({'type':'manual_clipped_line_global_minimum','nonmonotone_earliest_root':.2,
            'plateau_smallest_alpha':.8,'fit_callbacks':0})

    def test_08_all_config_failure_and_retained_alpha(self):
        patients=('A1','B1','C1','D1','E1','F1','G2','H1')
        image=SimpleNamespace(embeddings=np.zeros((2,768)),operator=np.array([-1.,1.]),
            anchored_tumor=np.ones(2,bool),count_present=np.ones(2,bool))
        truth=SimpleNamespace(primary_available=True,operator=image.operator,
            fraction=np.array([.2,.4]),valid_native=np.ones(2,bool))
        images={p:image for p in patients};truths={p:truth for p in patients}
        engine=R.Engine(images,truths,ROOT,lambda:None,None,None)
        engine.checkpoint=lambda:None
        def configured(fitting,arm,config,recipient,alpha=1.):
            def answer():
                if config==R.ROBUST_MENU[1]:raise RuntimeError('unselected numerical slot failed')
                return {'field':truth.fraction,'unclipped_field':truth.fraction}
            return registered('all_config:'+repr(config),answer)
        engine.predict=configured
        with self.assertRaisesRegex(RuntimeError,'unselected numerical'):engine.select('B1',R.CANDIDATE)
        self.assertEqual(engine.selections,[])
        # No write methods run: this is a mock selection with checkpoint suppressed.
        baseline=np.array([.2,.2]);raw=np.array([.2,.6]);applied=[]
        engine=R.Engine(images,truths,ROOT,lambda:None,None,SimpleNamespace(
            predict=lambda fitting,recipient:{'field':baseline}))
        engine.checkpoint=lambda:None
        def retained(fitting,arm,config,recipient,alpha=1.):
            def answer():
                if len(fitting)==7:applied.append((recipient,alpha,tuple(fitting)))
                field=baseline+alpha*(raw-baseline)
                return {'field':np.clip(field,0,1),'unclipped_field':field}
            return registered('retained_inner_alpha:'+repr(config)+':'+str(len(fitting)),answer)
        engine.predict=retained
        engine.select('B1',R.SHRUNK)
        self.assertAlmostEqual(applied[0][1],.5,places=14)
        self.assertNotIn('B1',applied[0][2]);self.assertEqual(engine.selections[0]['selected_index'],0)
        self.assertEqual(len(engine.shrink_journal),4)
        PURE_CHECKS.append({'type':'runner_all_config_failure_and_inner_alpha_retention',
            'failure_callbacks':2,'alpha_callbacks':5,'outer_alpha':.5,'tie_first_menu':True})

    def test_09_static_source_menus_roles_caps_oldpins(self):
        for rel,pin in PINNED.items():self.assertEqual(sha256((ROOT/rel).read_bytes()).hexdigest(),pin)
        evaluator=json.loads((ROOT/'workstreams/method_innovation/increment_20261002/INTEGRATED_CRITIC_EVALUATOR_v001.json').read_text())['evaluator']
        self.assertEqual(R.VALID,tuple(evaluator['target']['valid_primary']))
        self.assertEqual(R.ROBUST_MENU,tuple((x['lambda'],x['tau']) for x in evaluator['tuning']['candidate_and_absolute_menu']))
        self.assertEqual(tuple(x[0] for x in R.MEAN_MENU),tuple(evaluator['tuning']['mean_and_shrink_lambda']))
        self.assertEqual(R.PRIMARY,tuple(x['arm'] for x in evaluator['opponents']))
        budget=evaluator['accounting']
        self.assertEqual(8+28+21,budget['baseline_fits'])
        self.assertEqual(8*8+28*7+21*6,budget['baseline_reference_preparation_attempts'])
        self.assertEqual(8*7+28*6+21*5,budget['baseline_training_recipient_packets'])
        self.assertEqual(57+36+36+44,budget['scientific_supervised_fits_max'])
        self.assertEqual(116*300,budget['correction_optimizer_iterations_max'])
        self.assertEqual(116*800,budget['correction_joint_evaluations_max'])
        self.assertEqual(evaluator['opponents'][0]['exact_mse'],.23006225293258906)
        source=(ROOT/'src/run_m1_relative_risk_real.py').read_text()
        self.assertIn("if not necessary['passed']:",source)
        self.assertIn('STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE',source)
        self.assertIn('NOT_COMPUTED_UNKNOWN',source)
        self.assertIn("if abs(row_mean-.23006225293258906) > 1e-14",source)
        self.assertIn("result.update(status='FAILED_COMPUTATION_UNCERTAIN'",source)
        resource=(ROOT/'src/run_m1_relative_risk_resource.py').read_text()
        self.assertIn('np.random.default_rng(42)',resource);self.assertIn(".open('x'",resource)
        self.assertIn('len(provider.fit_journal) != 5 or len(corrections) != 3',resource)
        self.assertIn('time.monotonic()-START > 180',resource)
        PURE_CHECKS.append({'type':'static_final_source_roles_menus_counts_gate',
            'scientific_fits_max':173,'baseline_fits':57,'correction_fits':116,
            'old_ROW_exact_mse':.23006225293258906,'fixture_executed':False,
            'pending_card_specific_oldROW_lock_and_resource_cap_verification':True})


if __name__=='__main__':
    if RECORD.exists():
        raise RuntimeError('Initial independent attempt exists; no suite replay allowed')
    started=time.monotonic()
    with threadpool_limits(limits=1):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(IndependentChecks))
    record={
        'schema':1,'reviewer':'/root/lane_a_native_operator',
        'role':'Independent computational source review; no B authorship or second integrated method criticism',
        'status':'STATIC_BEHAVIOR_ENTRY_ACCEPTED_AWAITING_RESOURCE' if result.wasSuccessful() else 'COMPUTATIONAL_ENTRY_REJECTED',
        'model':{'requested':'gpt-6.1-sol/ultra','independent_runtime_identity':'UNAVAILABLE'},
        'scope':{'scientific_inputs_or_NPZ_reads':0,'scientific_fits':0,'resource_fixture_replays':0,
            'core_source_writes':0,'Git_actions':0,'external_actions':0},
        'source_hashes':PINNED,
        'review_test_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_read_depths':{'learner':'FULL468lines','data':'FULL323lines','runner':'FULL392lines',
            'resource':'FULL128lines static only','root_runner_tests':'FULL9checks, not replayed'},
        'mandate_plan_receipt':{'mandate':'FULL160lines bounded85+75 before this attempt',
            'plan':'FULL current4.69','operative_state':'top3lines','D034_and_D133':'full operative passages previously read',
            'protocol':'FULL42lines','critic':'entire operative evaluator','B_original':'entire JSON, candidate+allotherproperties'},
        'attempts':[{'attempt':1,'tests_run':result.testsRun,'passed':result.wasSuccessful(),
            'failures':[{'test':str(t),'traceback':s} for t,s in result.failures],
            'errors':[{'test':str(t),'traceback':s} for t,s in result.errors],
            'wall_seconds':time.monotonic()-started,'callbacks':CALLBACKS,'pure_checks':PURE_CHECKS}],
        'callback_accounting':{'independent_cumulative':len(CALLBACKS),'independent_cap':24,
            'learner_author_cumulative':15,'adapter_author_cumulative':8,'root_cumulative':15,
            'shared_cumulative':38+len(CALLBACKS),'shared_cap':64,'shared_repairs_used_before_review':1,
            'gradient_only_reported_separately':True},
        'mathematical_limits':[
            'Non-Slater rowspace check is floating point with frozen eigenvalue/report tolerances; this is computational certification, not a new exact symbolic theorem.',
            'Raw fitting/native constraints do not guarantee clipped or held-patient benefit.',
            'Deterministic solver may reject ill-conditioned feasible inputs; uncertainty is preserved, no fallback/restart/tolerance relaxation.',
            'SLSQP success is not the acceptance criterion; fresh full-coordinate feasibility/linear-residual/gap is.'],
        'pending_final_acceptance':['Exactly one root-owned actual resource fixture saved output and caps',
            'Final source hashes unchanged or targeted review after explicit repair',
            'New card exact oldROW evidence/source/input/roles/menus/cap locks and private source freeze'],
        'efficacy':'UNKNOWN; only in-memory manual/mock computational entry assessed',
    }
    RECORD.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('REVIEW_PACKAGE='+json.dumps({'status':record['status'],'tests_run':result.testsRun,
        'passed':result.wasSuccessful(),'callbacks':len(CALLBACKS),'shared_callbacks':38+len(CALLBACKS),
        'record':str(RECORD),'sha256':sha256(RECORD.read_bytes()).hexdigest()},sort_keys=True))
    sys.exit(0 if result.wasSuccessful() else 1)
