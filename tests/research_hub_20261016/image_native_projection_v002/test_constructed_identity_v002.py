"""NEW v002 contracts; source preparation is not authorization to execute."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import traceback
import unittest
import weakref
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
SCOPE = Path(__file__).resolve().parent
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
sys.path.append(str(USER_SITE))
sys.path.insert(0, str(REPO/'src'))
sys.path.insert(0, str(SCOPE.parent/'image_native_projection_v001'))
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ARTIFACTS = None
OBS = {}
DTYPE = torch.float64


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')


def imports():
    return sorted({str(Path(m.__file__).resolve().relative_to(REPO)).replace('\\', '/')
        for n,m in sys.modules.items() if (n.startswith('virtualst') or n in ('fixtures_v001','projection_retained_tiny'))
        and getattr(m,'__file__',None)})


def configuration(**changes):
    from virtualst.image_native_projection_v001.contracts import ProjectionConfig
    values = dict(genes=('g0','g1','g2'), embedding_dim=8, frozen_width=2, learned_width=2,
        seed=41, epsilon=.01, ridge=.2, scale_floor=.02, trust=.03, head_steps=3,
        head_backtracks=4, head_tolerance=1e-10, outer_steps=1, outer_backtracks=3,
        step_size=.0001, max_step_norm=.05, row_block=2)
    values.update(changes)
    return ProjectionConfig(**values)


def prepared(name, config=None):
    """Read-only reuse of exact frozen v001 RGB/Tiny fixture, not its tests."""
    from fixtures_v001 import inputs, engine, GENES
    from virtualst.image_native_projection_v001.features import ProjectionFeatures
    from virtualst.image_native_projection_v001.contracts import Scene, FitScene
    from virtualst.image_context_measure_v002.geometry import build_graph
    directory = ARTIFACTS/name
    directory.mkdir(exist_ok=False)
    session,native,params = inputs(directory/'inputs')
    eng = engine()
    cfg = configuration() if config is None else config
    feature = ProjectionFeatures(eng._backbone.blocks[11], eng._backbone.norm, cfg,
        ledger={}, image_spec=eng.image_spec)
    ids = tuple(session.cases)
    geometries = {}
    h = session.H_only()
    with h.lease(ids):
        for cid in ids:
            hc = h.require_lease(cid)
            geometries[cid] = (hc.centers_xy,hc.component_ids,hc.support_ids)
    bank = eng.prepare(h,ids,directory/'bank',math.inf)
    scenes = {cid:Scene(bank,cid,build_graph(*geometries[cid],k=2),tuple(geometries[cid][2])) for cid in ids}
    fitting = []
    with session.lease(tuple(native)):
        for cid,(expected_y,expected_mask,pid) in native.items():
            yy=[]; mm=[]
            for start in range(0,len(scenes[cid].support_ids),2):
                y,m = session.assay_block(cid,start,min(start+2,len(scenes[cid].support_ids)),GENES)
                yy.append(y); mm.append(m)
            y=torch.cat(yy); m=torch.cat(mm)
            torch.testing.assert_close(y,expected_y,equal_nan=True,rtol=0,atol=0)
            assert torch.equal(m,expected_mask)
            fitting.append(FitScene(scenes[cid],y,m,pid))
    return feature,fitting,scenes['h0'],session,params,directory


def state_hash(feature):
    digest=hashlib.sha256()
    for name,value in sorted(feature.state_dict().items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def ordered_stats_reference(phi,y,mask,weights,epsilon,row_block):
    """Literal declared block primitives, including out-of-place sum and once sym."""
    weights=torch.broadcast_to(weights[:,None] if weights.ndim==1 else weights,y.shape)
    hs=[phi.new_zeros(phi.shape[1],phi.shape[1]) for _ in range(y.shape[1])]
    rs=[phi.new_zeros(phi.shape[1]) for _ in range(y.shape[1])]
    cs=[phi.new_zeros(()) for _ in range(y.shape[1])]
    for start in range(0,len(phi),row_block):
        for g in range(y.shape[1]):
            ix=torch.nonzero(mask[start:start+row_block,g],as_tuple=True)[0]+start
            p=phi[ix]; t=y[ix,g]-epsilon; w=weights[ix,g]
            hs[g]=hs[g]+p.T@(w[:,None]*p)
            rs[g]=rs[g]+p.T@(w*t)
            cs[g]=cs[g]+.5*torch.sum(w*(t*t))
    raw=torch.stack(hs)
    return .5*(raw+raw.transpose(1,2)),torch.stack(rs,1),torch.stack(cs)


def dense_outer_reference(features,cases,scalers,anchor):
    """Tiny all-fold graph reference, never a bounded production path."""
    from virtualst.image_native_projection_v002.head import HeadConfig,solve_head
    cfg=features.config
    groups=tuple(dict.fromkeys(c.patient_id for c in cases))
    denoms={p:sum(int(c.observed.sum()) for c in cases if c.patient_id==p) for p in groups}
    hc=HeadConfig(cfg.ridge,cfg.epsilon,cfg.head_steps,cfg.head_backtracks,cfg.head_tolerance)
    total=torch.zeros((),dtype=DTYPE); traces=[]
    for p in groups:
        included=tuple(c for c in cases if c.patient_id!=p)
        phi=torch.cat([features.basis(c.scene,scalers[p]) for c in included])
        weights=torch.cat([torch.full_like(c.counts,1/((len(groups)-1)*denoms[c.patient_id])) for c in included])
        result=solve_head(phi,torch.cat([c.counts for c in included]),
            torch.cat([c.observed for c in included]),weights,hc,row_block=cfg.row_block)
        traces.append([(r['iteration'],r['trial'],r['accepted']) for r in result.trace])
        for c in cases:
            if c.patient_id==p:
                prediction=cfg.epsilon+features.basis(c.scene,scalers[p])@result.B
                error=prediction[c.observed]-c.counts[c.observed]
                total=total+.5*error.square().sum()/(len(groups)*denoms[p])
    for name,p in features.named_parameters():
        if p.requires_grad:
            total=total+.5*cfg.trust*(p-anchor[name]).square().sum()
    return total,traces


class LocalPrimitiveGraphs:
    """Observe actual local replay graph tensors, not inferred process memory."""
    def __init__(self):
        self.calls=[]; self.prior=[]; self.max_previous_live=0
    def __enter__(self):
        self.original=torch.autograd.grad
        def grad(outputs,inputs,*args,**kwargs):
            is_stats=isinstance(outputs,tuple) and len(outputs)==3 and outputs[0].ndim==2 and outputs[1].ndim==1 and outputs[2].ndim==0
            if is_stats:
                self.max_previous_live=max(self.max_previous_live,sum(ref() is not None for ref in self.prior))
                self.calls.append(dict(output_shapes=[list(t.shape) for t in outputs],
                    input_shapes=[list(t.shape) for t in inputs],
                    output_bytes=sum(t.numel()*t.element_size() for t in outputs),
                    input_bytes=sum(t.numel()*t.element_size() for t in inputs)))
                self.prior=[weakref.ref(t) for t in outputs]
            return self.original(outputs,inputs,*args,**kwargs)
        self.patcher=patch.object(torch.autograd,'grad',new=grad)
        self.patcher.__enter__()
        return self
    def __exit__(self,*args):
        self.patcher.__exit__(*args)


class SavedGraphMeter:
    """Actual saved-tensor reference lifetime; bytes may include aliases."""
    class Handle:
        def __init__(self,tensor,meter):
            self.tensor=tensor.detach(); self.meter=meter
            self.size=tensor.numel()*tensor.element_size()
            meter.live+=1; meter.live_bytes+=self.size
            meter.peak=max(meter.peak,meter.live)
            meter.peak_bytes=max(meter.peak_bytes,meter.live_bytes)
            meter.max_array_bytes=max(meter.max_array_bytes,self.size)
            meter.saved+=1
        def __del__(self):
            self.meter.live-=1; self.meter.live_bytes-=self.size
    def __init__(self):
        self.live=0; self.live_bytes=0; self.peak=0; self.peak_bytes=0
        self.max_array_bytes=0; self.saved=0
    def __enter__(self):
        self.hooks=torch.autograd.graph.saved_tensors_hooks(lambda t:self.Handle(t,self),lambda handle:handle.tensor)
        self.hooks.__enter__(); return self
    def __exit__(self,*args):
        self.hooks.__exit__(*args)
    def report(self):
        return dict(saved_references=self.saved,live_references=self.live,
            live_reference_bytes=self.live_bytes,peak_references=self.peak,
            peak_reference_bytes=self.peak_bytes,max_saved_array_bytes=self.max_array_bytes,
            scope='Actual autograd saved tensor reference arrays; aliases may be counted more than once; excludes backend workspace/RSS')


class ConstructedTests(unittest.TestCase):
    def test_01_ordered_statistics_primitive_replay_native_and_masked_FD(self):
        from virtualst.image_native_projection_v002.stats import compile_stats,native_evaluate
        base=torch.tensor([[1.,.4,.8],[.7,1.2,.9],[1.1,.6,.3],[.8,.5,1.3]],dtype=DTYPE)
        target=torch.tensor([[0.,2.,float('nan')],[3.,float('nan'),float('nan')],
            [1.,4.,float('nan')],[2.,1.,float('nan')]],dtype=DTYPE)
        mask=torch.isfinite(target)
        weight=torch.tensor([.11,.17,.23,.19],dtype=DTYPE)
        epsilon=.03; row_block=2
        p=base.clone().requires_grad_(); y=target.clone().requires_grad_(); w=weight.clone().requires_grad_()
        calls=[]
        raw,r,c=compile_stats(p,y,mask,w,epsilon=epsilon,row_block=row_block,charge=calls.append)
        H=.5*(raw+raw.transpose(1,2))
        seedH=torch.arange(27,dtype=DTYPE).reshape(3,3,3)/31-.3
        seedr=torch.arange(9,dtype=DTYPE).reshape(3,3)/13-.2
        seedc=torch.tensor([.2,-.3,.4],dtype=DTYPE)
        scalar=(H*seedH).sum()+(r*seedr).sum()+(c*seedc).sum()
        with LocalPrimitiveGraphs() as graphs:
            actual=torch.autograd.grad(scalar,(p,y,w))
        pp=base.clone().requires_grad_(); yy=target.clone().requires_grad_(); ww=weight.clone().requires_grad_()
        reference=ordered_stats_reference(pp,yy,mask,ww,epsilon,row_block)
        for a,b in zip((H,r,c),reference):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        refgrad=torch.autograd.grad(sum((a*b).sum() for a,b in zip(reference,(seedH,seedr,seedc))),(pp,yy,ww))
        for a,b in zip(actual,refgrad):
            torch.testing.assert_close(a,b,rtol=2e-13,atol=2e-13)
        self.assertEqual(actual[1][~mask].count_nonzero().item(),0)
        self.assertEqual(H[2].count_nonzero().item(),0)
        self.assertEqual(calls.count('stats_forward_block'),2)
        self.assertEqual(calls.count('stats_reverse_block'),2)
        self.assertEqual(len(graphs.calls),6)
        self.assertEqual(graphs.max_previous_live,0)
        self.assertTrue(all(q['input_shapes'][0][0]<=row_block for q in graphs.calls))
        direction=torch.tensor([[.2,-.3,.1],[.4,.1,-.2],[-.2,.5,.3],[.1,-.2,.4]],dtype=DTYPE)
        h=2e-6; values=[]
        for sign in (1,-1):
            hh,rr,cc=compile_stats(base+sign*h*direction,target,mask,weight,epsilon=epsilon,row_block=row_block)
            hh=.5*(hh+hh.transpose(1,2))
            values.append(float((hh*seedH).sum()+(rr*seedr).sum()+(cc*seedc).sum()))
        fd=(values[0]-values[1])/(2*h); ad=float((actual[0]*direction).sum())
        self.assertAlmostEqual(ad,fd,delta=2e-7+2e-6*abs(fd))
        B=torch.tensor([[.3,.4,.1],[.2,.7,.2],[.5,.2,.3]],dtype=DTYPE,requires_grad=True)
        q,g=native_evaluate(base,target,mask,weight,B,epsilon=epsilon,ridge=.21,row_block=row_block)
        literal=.5*.21*B.square().sum()
        for i in range(len(base)):
            for gene in range(target.shape[1]):
                if mask[i,gene]:
                    literal=literal+.5*weight[i]*(epsilon+sum(base[i,k]*B[k,gene] for k in range(3))-target[i,gene])**2
        native_grad=torch.autograd.grad(literal,B)[0]
        torch.testing.assert_close(q,literal,rtol=2e-14,atol=2e-14)
        torch.testing.assert_close(g,native_grad,rtol=2e-14,atol=2e-14)
        # The custom primitive's original-input version checks must reject mutation.
        mutable=base.clone().requires_grad_()
        z=compile_stats(mutable,target,mask,weight,epsilon=epsilon,row_block=row_block)
        with torch.no_grad(): mutable.add_(.01)
        with self.assertRaises(RuntimeError): torch.autograd.grad(sum(a.sum() for a in z),mutable)
        OBS['statistics']=dict(forward_exact_declared_primitives=True,
            VJP_tolerance=dict(atol=2e-13,rtol=2e-13),directional_VJP=ad,centralFD=fd,
            FD_step=h,FD_tolerance='2e-7+2e-6*abs(FD)',observed_zero=True,empty_gene=True,
            masked_target_derivative_zero=True,version_mutation_rejected=True,work=calls,
            local_primitive_graphs=dict(calls=graphs.calls,max_previous_output_tensors_live=graphs.max_previous_live),
            measurement_scope='Actual local primitive inputs/outputs and weakref graph lifetime; no whole-RSS reduction inference')

    def test_02_finite_Gram_B_VJP_numeric_L_native_predicates_and_frozen_v001_comparison(self):
        from virtualst.image_native_projection_v002.head import solve_head,HeadConfig
        from virtualst.image_native_projection_v001.head import solve_head as frozen_solve
        base=torch.tensor([[.7,1.2],[1.3,.8],[.9,.5]],dtype=DTYPE)
        direction=torch.tensor([[.2,-.3],[.4,.1],[-.2,.5]],dtype=DTYPE)
        y=torch.tensor([[2.,4.],[5.,float('nan')],[3.,1.]],dtype=DTYPE)
        mask=torch.isfinite(y); w=torch.tensor([.11,.17,.23],dtype=DTYPE)
        covector=torch.tensor([[.4,-.2],[.7,.5]],dtype=DTYPE)
        def signature(value):
            return [(t['iteration'],t['trial'],t['accepted']) for t in value.trace if t['trial'] is not None]
        comparisons=[]
        for steps in (1,4):
            cfg=HeadConfig(ridge=.21,epsilon=.03,max_steps=steps,max_backtracks=4,tolerance=0.)
            phi=base.clone().requires_grad_(); calls=[]
            result=solve_head(phi,y,mask,w,cfg,row_block=2,charge=calls.append)
            gradient=torch.autograd.grad((result.B*covector).sum(),phi)[0]
            ad=float((gradient*direction).sum()); h=2e-6; values=[]
            for sign in (1,-1):
                shifted=solve_head(base+sign*h*direction,y,mask,w,cfg,row_block=2)
                self.assertEqual(signature(shifted),signature(result))
                self.assertEqual((shifted.B>0).tolist(),(result.B>0).tolist())
                values.append(float((shifted.B*covector).sum()))
            fd=(values[0]-values[1])/(2*h)
            self.assertAlmostEqual(ad,fd,delta=2e-6+2e-5*abs(fd))
            for record in result.trace:
                if record.get('stopped'): self.assertGreaterEqual(record['stop_margin'],0)
                else:
                    self.assertLess(record['stop_margin'],0)
                    self.assertGreaterEqual(record['clamp_zero_proximity'],0)
                    self.assertEqual(record['accepted'],record['majorization_margin']>=0 and record['decrease_margin']>=0)
            # Independent observed-entry native objective and autograd gradient.
            B=result.B.detach().clone().requires_grad_(); literal=.5*cfg.ridge*B.square().sum()
            for i in range(len(base)):
                for gene in range(y.shape[1]):
                    if mask[i,gene]:
                        error=sum(base[i,k]*B[k,gene] for k in range(2))+cfg.epsilon-y[i,gene]
                        literal=literal+.5*w[i]*error.square()
            ng=torch.autograd.grad(literal,B)[0]
            residual=torch.linalg.vector_norm(B-torch.clamp(B-ng,min=0))
            torch.testing.assert_close(result.objective,literal,rtol=2e-13,atol=2e-13)
            torch.testing.assert_close(result.residual,residual,rtol=2e-13,atol=2e-13)
            self.assertFalse(result.objective.requires_grad)
            self.assertFalse(result.residual.requires_grad)
            oldphi=base.clone().requires_grad_(); old=frozen_solve(oldphi,y,mask,w,cfg)
            oldgradient=torch.autograd.grad((old.B*covector).sum(),oldphi)[0]
            differences=dict(B_max_abs=float((result.B-old.B).abs().max()),
                objective_abs=abs(float(result.objective-old.objective)),
                VJP_max_abs=float((gradient-oldgradient).abs().max()),
                branch_match=signature(result)==signature(old),v002_trace=result.trace,v001_trace=old.trace)
            OBS.setdefault('frozen_route_comparisons',[]).append(differences)
            # These tolerances apply to this admitted stable fixture only.
            torch.testing.assert_close(result.B,old.B,rtol=5e-11,atol=5e-12)
            torch.testing.assert_close(result.objective,old.objective,rtol=5e-11,atol=5e-12)
            torch.testing.assert_close(gradient,oldgradient,rtol=5e-11,atol=5e-12)
            self.assertTrue(differences['branch_match'],'Record and preserve disagreement; no inherited equivalence')
            comparisons.append(dict(steps=steps,VJP=ad,centralFD=fd,trace=result.trace,
                native_objective=float(literal),native_residual=float(residual),work=calls))
        # One actual one-step B derivative detects detaching global numeric L.
        phi=base.clone().requires_grad_()
        H,r,_=ordered_stats_reference(phi,y,mask,w,.03,2)
        L=phi.new_zeros(())
        for g in range(y.shape[1]): L=L+torch.trace(H[g])
        L=L+.21
        detached=torch.clamp(r/L.detach(),min=0)
        partial=float((torch.autograd.grad((detached*covector).sum(),phi)[0]*direction).sum())
        self.assertGreater(abs(partial-comparisons[0]['VJP']),1e-4)
        zero=solve_head(base,y,mask,w,HeadConfig(ridge=.21,epsilon=.03,max_steps=0),row_block=2)
        self.assertEqual(zero.B.count_nonzero().item(),0)
        self.assertEqual(zero.trace,[])
        OBS['finite_head']=dict(comparisons=comparisons,detached_L_surrogate=partial,
            detached_L_derivative_difference=abs(partial-comparisons[0]['VJP']),
            FD_step=2e-6,FD_tolerance='2e-6+2e-5*abs(FD)',
            frozen_v001_comparison_tolerance=dict(rtol=5e-11,atol=5e-12),
            finite_route='New Gram candidate/majorizer, native stopping/acceptance/final diagnostics',
            claim='Fixture agreement only; no bitwise/branch equivalence beyond recorded case')

    def test_03_cached_dictionary_tail_cast_replay_and_state_guards(self):
        from virtualst.image_native_projection_v002 import replay
        feature,cases,_,_,_,_=prepared('cached_replay')
        scenes=tuple(c.scene for c in cases)
        work={}
        initial=replay.capture_values(feature,scenes,initial=True,charge=work)
        fixed=replay.fixed_scaler(initial,tuple(s.case_id for s in scenes),feature.config.scale_floor)
        joined=torch.cat(list(initial.values()))
        torch.testing.assert_close(fixed[0],joined.mean(0),rtol=0,atol=0)
        torch.testing.assert_close(fixed[1],joined.std(0,unbiased=False).clamp_min(.02),rtol=0,atol=0)
        # Make the input VJP of frozen dictionary C visible independently of E.
        with torch.no_grad():
            feature.E.zero_(); feature.b.zero_(); feature.C.zero_(); feature.d.zero_()
            feature.C[0,1+2*feature.config.embedding_dim]=1.
        values=replay.capture_values(feature,scenes,charge=work)
        identity=replay.state_identity(feature,scenes)
        covectors={}; dense_loss=torch.zeros((),dtype=DTYPE); forward_errors={}
        for scene in scenes:
            leaf=values[scene.case_id].clone().requires_grad_()
            cached=replay.basis_from_values(feature,scene,leaf,fixed)
            dense=feature.basis(scene,fixed)
            torch.testing.assert_close(cached,dense,rtol=2e-13,atol=2e-13)
            forward_errors[scene.case_id]=float((cached-dense).abs().max())
            scalar=cached[:,1].sum()
            bar=torch.autograd.grad(scalar,leaf)[0]
            self.assertGreater(float(bar[:,2*feature.config.embedding_dim:].abs().sum()),1e-7)
            # Three invented fold contributions are aggregated in float64 first.
            contributions=(bar*.4,bar*.7,bar*(-.1))
            total=torch.zeros_like(bar)
            for contribution in contributions: total=total+contribution
            covectors[scene.case_id]=total
            dense_loss=dense_loss+dense[:,1].sum()
        tail=[(n,p) for n,p in feature.named_parameters() if n.startswith(('tail_block.','tail_norm.')) and p.requires_grad]
        dense_grads=torch.autograd.grad(dense_loss,[p for _,p in tail],allow_unused=True)
        replayed=replay.tail_vjp(feature,scenes,values,covectors,charge=work,expected_state=identity)
        errors={}
        for (name,p),expected in zip(tail,dense_grads):
            expected=torch.zeros_like(p) if expected is None else expected
            self.assertEqual(replayed[name].dtype,p.dtype)
            torch.testing.assert_close(replayed[name],expected,rtol=8e-5,atol=5e-5)
            errors[name]=float((replayed[name]-expected).abs().max())
        self.assertEqual(work['descriptor_view_rows'],8*11)
        self.assertEqual(work['replay_read_rows'],11)
        self.assertEqual(work['replay_view_rows'],22)
        # Tail bias FD traverses the actual float32 branch and CPU64 output cast.
        parameter=feature.tail_norm.bias
        original=parameter.detach().clone(); h=2e-3; forward=[]
        for sign in (1,-1):
            with torch.no_grad(): parameter.copy_(original); parameter[0].add_(sign*h)
            with torch.no_grad():
                forward.append(float(sum((feature.descriptors(s)*covectors[s.case_id]).sum() for s in scenes)))
        with torch.no_grad(): parameter.copy_(original)
        fd=(forward[0]-forward[1])/(2*h); ad=float(replayed['tail_norm.bias'][0])
        self.assertAlmostEqual(ad,fd,delta=3e-3+3e-3*abs(fd))
        fresh_identity=replay.state_identity(feature,scenes)
        bad={k:v.clone() for k,v in values.items()}
        bad[scenes[0].case_id][0,2*feature.config.embedding_dim]+=.25
        with self.assertRaisesRegex(RuntimeError,'Cached CLS mismatch'):
            replay.tail_vjp(feature,scenes,bad,covectors,expected_state=fresh_identity)
        with torch.no_grad(): parameter[0].add_(.125)
        with self.assertRaisesRegex(RuntimeError,'Old state mismatch'):
            replay.tail_vjp(feature,scenes,values,covectors,expected_state=fresh_identity)
        with torch.no_grad(): parameter.copy_(original)
        live=replay.state_identity(feature,scenes)
        bank=scenes[0].bank; case_identity=bank.case_identity
        def altered(cid):
            return hashlib.sha256((case_identity(cid)+'|constructed_changed_source').encode('utf8')).hexdigest()
        with patch.object(bank,'case_identity',side_effect=altered):
            self.assertNotEqual(live,replay.state_identity(feature,scenes))
            with self.assertRaisesRegex(RuntimeError,'Old state mismatch'):
                replay.tail_vjp(feature,scenes,values,covectors,expected_state=live)
        deterministic=torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(not deterministic)
            self.assertNotEqual(live,replay.state_identity(feature,scenes))
            with self.assertRaisesRegex(RuntimeError,'Old state mismatch'):
                replay.tail_vjp(feature,scenes,values,covectors,expected_state=live)
        finally:
            torch.use_deterministic_algorithms(deterministic)
        feature.tail_block.training=True
        try:
            with self.assertRaisesRegex(ValueError,'all-eval'):
                replay.capture_values(feature,scenes)
        finally:
            feature.tail_block.training=False
        OBS['cache_replay']=dict(cached_dense_forward_max_absolute_errors=forward_errors,
            forward_tolerance=dict(rtol=2e-13,atol=2e-13),
            cached_dense_tail_parameter_VJP_max_absolute_errors=errors,
            parameter_tolerance=dict(rtol=8e-5,atol=5e-5),
            fold_covectors_aggregated_in_float64=True,original_float32_forward_cast_in_VJP=True,
            frozen_C_input_gradient=True,FD_step=h,tail_bias_VJP=ad,tail_bias_centralFD=fd,
            FD_tolerance='3e-3+3e-3*abs(FD)',state_and_bank_identity_rejection=True,
            runtime_policy_and_train_mode_rejection=True,
            wrong_cached_output_rejection=True,work=work,
            scope='Cache hit reuse is measured in training test; no symbolic RSS/speedup claim')

    def test_04_complete_fold_gradient_dense_reference_FD_and_graph_lifetime(self):
        from virtualst.image_native_projection_v002 import training
        from virtualst.image_native_projection_v002 import dictionary
        feature,cases,_,_,_,_=prepared('complete_gradient')
        counter=training.WorkCounter(time.monotonic()+90.)
        problem=training.build_problem(feature,cases,charge=counter)
        self.assertEqual(problem.groups,('A','B','C'))
        self.assertEqual(problem.denoms,{'A':12,'B':8,'C':6})
        scalers={group:scaler for group,_,_,scaler in problem.folds}
        # Nonzero deltas make the once-only trust contribution observable.
        with torch.no_grad():
            feature.E[0,2].add_(.001)
            feature.tail_norm.bias[0].add_(.002)
        captures=[]; headrefs=[]; original=training.solve_head
        cache_observed=dict(captures=0,hits=0,tail_replay_calls=0,arrays={})
        original_capture=training.replay.capture_values
        original_basis=training.replay.basis_from_values
        original_tail=training.replay.tail_vjp
        original_local=dictionary._local
        dictionary_calls=[]; prior_dictionary=[]; previous_live=[]
        def dictionary_local(u,c,m,q,E,b,C,d):
            phase='replay' if torch.is_grad_enabled() else 'forward'
            if phase=='replay':
                previous_live.append(sum(ref() is not None for ref in prior_dictionary))
            result=original_local(u,c,m,q,E,b,C,d)
            dictionary_calls.append(dict(phase=phase,rows=len(u),Phi_shape=list(result.shape),
                Phi_bytes=result.numel()*result.element_size(),dictionary_coordinate_width=1+6*u.shape[1]))
            if phase=='replay': prior_dictionary[:]=[weakref.ref(result)]
            return result
        def capture_values(*args,**kwargs):
            result=original_capture(*args,**kwargs)
            cache_observed['captures']+=1
            cache_observed['arrays']={k:dict(pointer=v.data_ptr(),shape=list(v.shape),
                bytes=v.numel()*v.element_size()) for k,v in result.items()}
            return result
        def basis(features,scene,X,scaler,**kwargs):
            expected=cache_observed['arrays'][scene.case_id]
            self.assertEqual(X.data_ptr(),expected['pointer'])
            self.assertTrue(X.is_leaf)
            self.assertEqual(X.dtype,DTYPE)
            cache_observed['hits']+=1
            return original_basis(features,scene,X,scaler,**kwargs)
        def tail(*args,**kwargs):
            cache_observed['tail_replay_calls']+=1
            return original_tail(*args,**kwargs)
        def head(*args,**kwargs):
            value=original(*args,**kwargs)
            captures.append(dict(active=(value.B>0).tolist(),
                branch=[(t['iteration'],t['trial'],t['accepted']) for t in value.trace],
                B_shape=list(value.B.shape),B_bytes=value.B.numel()*value.B.element_size()))
            headrefs.append(weakref.ref(value.B))
            return value
        before=dict(counter.work)
        with patch.object(training,'solve_head',new=head), \
             patch.object(training.replay,'capture_values',new=capture_values), \
             patch.object(training.replay,'tail_vjp',new=tail), \
             patch.object(dictionary,'_local',new=dictionary_local), \
             patch.object(training.replay,'basis_from_values',new=basis),SavedGraphMeter() as meter:
            loss,grads,receipt=training.evaluate_outer(problem,gradient=True,charge=counter)
        gc.collect()
        self.assertEqual(sum(ref() is not None for ref in headrefs),0)
        self.assertEqual(meter.live,0)
        self.assertLessEqual(meter.max_array_bytes,64*1024**2)
        delta={k:v-before.get(k,0) for k,v in counter.work.items()}
        self.assertEqual(delta['descriptor_read_rows'],11)
        self.assertEqual(delta['descriptor_view_rows'],44)
        self.assertEqual(delta['replay_read_rows'],11)
        self.assertEqual(delta['replay_view_rows'],22)
        self.assertEqual(receipt['descriptor_cache_reused_folds'],3)
        self.assertEqual(cache_observed['captures'],1)
        self.assertEqual(cache_observed['hits'],12)
        self.assertEqual(cache_observed['tail_replay_calls'],1)
        self.assertEqual(sum(x['rows'] for x in dictionary_calls if x['phase']=='forward'),33)
        self.assertEqual(sum(x['rows'] for x in dictionary_calls if x['phase']=='replay'),33)
        self.assertTrue(all(x['rows']<=feature.config.row_block for x in dictionary_calls))
        self.assertTrue(all(n==0 for n in previous_live))
        named=[(n,p) for n,p in feature.named_parameters() if p.requires_grad]
        self.assertEqual(tuple(grads),tuple(n for n,_ in named))
        dense,dense_traces=dense_outer_reference(feature,cases,scalers,problem.anchor_namedparams)
        expected=torch.autograd.grad(dense,[p for _,p in named],allow_unused=True)
        self.assertAlmostEqual(float(loss),float(dense),delta=2e-11+2e-11*abs(float(dense)))
        errors={}
        for (name,p),reference in zip(named,expected):
            reference=torch.zeros_like(p) if reference is None else reference
            tolerance=dict(rtol=2e-10,atol=2e-11) if name in ('E','b') else dict(rtol=3e-4,atol=2e-4)
            torch.testing.assert_close(grads[name],reference,**tolerance)
            errors[name]=float((grads[name]-reference).abs().max())
        self.assertEqual([x['branch'] for x in captures],dense_traces)
        checks=[]
        for name,index,h,atol,rtol in [('E',(0,2),2e-6,2e-5,2e-4),
                                      ('tail_norm.bias',(0,),2e-3,2e-3,5e-3)]:
            parameter=dict(named)[name]; initial=parameter.detach().clone(); values=[]; shifted=[]
            for sign in (1,-1):
                with torch.no_grad(): parameter.copy_(initial); parameter[index].add_(sign*h)
                active=[]
                def fdhead(*args,**kwargs):
                    result=original(*args,**kwargs)
                    active.append(dict(active=(result.B>0).tolist(),branch=[
                        (t['iteration'],t['trial'],t['accepted']) for t in result.trace]))
                    return result
                with patch.object(training,'solve_head',new=fdhead):
                    value,unused,rr=training.evaluate_outer(problem,gradient=False,charge=counter)
                self.assertEqual(unused,{})
                self.assertEqual(active,[{k:c[k] for k in ('active','branch')} for c in captures])
                values.append(float(value)); shifted.append(rr['folds'])
            with torch.no_grad(): parameter.copy_(initial)
            fd=(values[0]-values[1])/(2*h); ad=float(grads[name][index])
            self.assertGreater(abs(ad),1e-7)
            self.assertAlmostEqual(ad,fd,delta=atol+rtol*abs(fd))
            checks.append(dict(parameter=name,index=list(index),FD_step=h,VJP=ad,centralFD=fd,
                tolerance=dict(atol=atol,rtol=rtol),stable_branches_and_clamp_sets=True,shifted_folds=shifted))
        OBS['complete_gradient']=dict(value=float(loss),all_named_parameter_VJP_max_errors=errors,
            dense_reference_tolerance='E/b abs2e-11 rel2e-10; tail abs2e-4 rel3e-4',
            finite_differences=checks,fold_head_arrays=captures,fold_head_graphs_released=True,
            saved_graphs=meter.report(),actual_one_gradient_work=delta,
            actual_cache_accesses={k:v for k,v in cache_observed.items() if k!='arrays'},
            descriptor_arrays={k:{kk:vv for kk,vv in v.items() if kk!='pointer'} for k,v in cache_observed['arrays'].items()},
            actual_dictionary_local_arrays=dictionary_calls,
            previous_dictionary_local_graph_output_live=previous_live,
            descriptors_captured_once_then_reused_for_3folds=True,trust_test_nonzero_delta=True,
            resource_scope='Measured tiny source arrays/work/lifetime only; global descriptor/context covectors remain fullscene; no768/RSS/speedup claim')

    def test_05_actual_decrease_transaction_rollback_and_allF_final_refit(self):
        from virtualst.image_native_projection_v002 import fit,replay
        from virtualst.image_native_projection_v002.head import solve_head,HeadConfig
        feature,cases,held,_,_,_=prepared('fit_complete')
        cfg=feature.config; initial=state_hash(feature); problems=[]; original_build=fit.build_problem
        def build(*args,**kwargs):
            result=original_build(*args,**kwargs); problems.append(result); return result
        with patch.object(fit,'build_problem',new=build):
            predictor=fit.fit_native(feature,cases,deadline=time.monotonic()+90.)
        self.assertEqual(predictor.receipt['status'],'SUCCESS')
        self.assertEqual(predictor.receipt['algorithm'],'bounded_projection.v002')
        self.assertTrue(any(t['margin']>0 for t in predictor.receipt['trials']))
        self.assertLess(predictor.receipt['terminal_objective'],predictor.receipt['baseline_objective'])
        self.assertNotEqual(initial,state_hash(feature))
        self.assertEqual(predictor.receipt['patient_denominators'],{'A':12,'B':8,'C':6})
        problem=problems[0]
        joined=torch.cat([problem.initial_values[c.scene.case_id] for c in cases])
        all_scaler=(joined.mean(0),joined.std(0,unbiased=False).clamp_min(cfg.scale_floor))
        for actual,expected in zip(predictor.scaler,all_scaler):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertTrue(all(not t.requires_grad for t in predictor.scaler))
        phi=torch.cat([feature.basis(c.scene,all_scaler).detach() for c in cases])
        weights=torch.cat([torch.full_like(c.counts,1/(3*problem.denoms[c.patient_id])) for c in cases])
        independent=solve_head(phi,torch.cat([c.counts for c in cases]),
            torch.cat([c.observed for c in cases]),weights,
            HeadConfig(cfg.ridge,cfg.epsilon,cfg.head_steps,cfg.head_backtracks,cfg.head_tolerance),row_block=2)
        torch.testing.assert_close(predictor.B,independent.B,rtol=5e-11,atol=5e-12)
        self.assertAlmostEqual(predictor.receipt['final_head']['objective'],float(independent.objective),
            delta=5e-12+5e-11*abs(float(independent.objective)))
        self.assertEqual([(t['iteration'],t['trial'],t['accepted']) for t in predictor.receipt['final_head']['trace']],
            [(t['iteration'],t['trial'],t['accepted']) for t in independent.trace])
        prediction=predictor.predict_h(held)
        self.assertTrue(bool(torch.isfinite(prediction).all() & (prediction>0).all()))
        # Fail after a real accepted proposal, mutate full owned state, then roll back.
        failed,failed_cases,_,_,_,_=prepared('fit_rollback')
        start_hash=state_hash(failed); snapshots=[]; original_snapshot=fit._snapshot
        def snapshot(features):
            result=original_snapshot(features); snapshots.append(result); return result
        def fail_final(*args,**kwargs):
            with torch.no_grad():
                failed.E.add_(7.)
                failed.C.add_(3.)
            failed.frozen_norm.weight.requires_grad_(True)
            failed.tail_block.training=True
            raise TimeoutError('Constructed final-refit deadline injection after accepted proposal')
        with patch.object(fit,'_snapshot',new=snapshot),patch.object(fit,'solve_head',new=fail_final):
            with self.assertRaises(fit.ProjectionTrainingError) as caught:
                fit.fit_native(failed,failed_cases,deadline=time.monotonic()+90.)
        self.assertGreaterEqual(len(snapshots),2)
        self.assertIsInstance(caught.exception.__cause__,TimeoutError)
        self.assertEqual(caught.exception.receipt['status'],'FAILED')
        self.assertNotEqual(start_hash,state_hash(failed))
        accepted=snapshots[-1]
        for name,value in failed.state_dict().items():
            torch.testing.assert_close(value,accepted[0][name],rtol=0,atol=0)
            torch.testing.assert_close(value,caught.exception.latest_accepted_state[name],rtol=0,atol=0)
        self.assertEqual({n:p.requires_grad for n,p in failed.named_parameters()},accepted[1])
        self.assertEqual({n:m.training for n,m in failed.named_modules()},accepted[2])
        self.assertTrue(any(t['margin']>0 for t in caught.exception.receipt['trials']))
        OBS['fit_transaction']=dict(success_receipt=predictor.receipt,
            actual_decrease=True,initial_generation_allF_scaler=True,
            independent_final_B_max_abs=float((predictor.B-independent.B).abs().max()),
            final_comparison_tolerance=dict(rtol=5e-11,atol=5e-12),
            independent_final_status=independent.status,independent_final_trace=independent.trace,
            failure_receipt=caught.exception.receipt,latest_accepted_parameters_buffers_flags_modes_restored=True,
            failure_after_actual_accepted_proposal=True,no_successful_predictor_on_failure=True)

    def test_06_owned_public_envelope_atomic_failure_reload_fit_and_fresh_H(self):
        from fixtures_v001 import inputs,engine,factory,limits,hcase,GENES
        from virtualst.image_native_projection_v001.contracts import FitScene
        from virtualst.image_native_projection_v002 import public,fit
        from virtualst.native_response_optimized_v001.source import HOnlySession,SourceSession,DirectoryAssay
        from virtualst.native_response_optimized_v001.contracts import Ledger
        from virtualst.he_st_tokens_v001 import loader
        import virtualst.native_response_optimized_v001.source as source
        directory=ARTIFACTS/'public_roundtrip'; directory.mkdir(exist_ok=False)
        session,native,_=inputs(directory/'inputs'); cfg=configuration()
        system=public.System(engine(),cfg,architecture='constructed_fake')
        trusted_spec=json.loads(json.dumps(system.image_spec))
        scenes=system.prepare(session.H_only(),tuple(session.cases),directory/'bank',time.monotonic()+60.,k=2)
        by_id={s.case_id:s for s in scenes}; cases=[]
        with session.lease(tuple(native)):
            for cid,(_,_,pid) in native.items():
                yy=[]; mm=[]
                for start in range(0,len(by_id[cid].support_ids),2):
                    y,m=session.assay_block(cid,start,min(start+2,len(by_id[cid].support_ids)),GENES)
                    yy.append(y); mm.append(m)
                cases.append(FitScene(by_id[cid],torch.cat(yy),torch.cat(mm),pid))
        result=system.fit(cases,deadline=time.monotonic()+90.)
        self.assertIsInstance(result,fit.ProjectionPredictor)
        reference=system.predict(by_id['h0']).clone()
        original_dump=public.json.dump
        def fail_outer(value,*args,**kwargs):
            if isinstance(value,dict) and value.get('schema')=='projection.v002':
                raise OSError('Constructed outer metadata serialization failure')
            return original_dump(value,*args,**kwargs)
        failed_target=directory/'failed_bundle'
        with patch.object(public.json,'dump',new=fail_outer):
            with self.assertRaisesRegex(OSError,'serialization failure'):
                system.save(failed_target)
        self.assertFalse(failed_target.exists())
        deadline_target=directory/'deadline_bundle'; actual_deadline=public._deadline
        def expire_after_metadata(deadline):
            if any(p.is_file() for p in directory.glob('deadline_bundle.*.partial/projection.json')):
                raise TimeoutError('Constructed deadline at outer metadata admission')
            return actual_deadline(deadline)
        with patch.object(public,'_deadline',new=expire_after_metadata):
            with self.assertRaisesRegex(TimeoutError,'metadata admission'):
                system.save(deadline_target,deadline=time.monotonic()+60.)
        self.assertFalse(deadline_target.exists())
        bundle=directory/'bundle'; system.save(bundle,provenance=dict(constructed=True,seed=41))
        meta=json.loads((bundle/'projection.json').read_text(encoding='utf8'))
        self.assertEqual(meta['schema'],'projection.v002')
        self.assertEqual(meta['route'],public.ROUTE)
        self.assertEqual(meta['source_pins'],public.source_pins())
        self.assertIn('fit.py',meta['source_pins']); self.assertIn('training.py',meta['source_pins'])
        self.assertIn('dictionary.py',meta['source_pins'])
        self.assertEqual(set(meta['inventory']),{p.name for p in (bundle/'model').iterdir()})
        saved={str(p.relative_to(bundle)):hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.rglob('*') if p.is_file()}
        del result,system
        gc.collect()
        calls={'RNA':0,'base':0,'factory':0}
        def forbidden(*args,**kwargs): calls['RNA']+=1; raise AssertionError('H-only load/predict read RNA')
        def no_base(*args,**kwargs): calls['base']+=1; raise AssertionError('Original pretrained weights requested')
        def create(): calls['factory']+=1; return factory()
        with patch.object(SourceSession,'assay_block',new=forbidden),patch.object(DirectoryAssay,'read',new=forbidden), \
             patch.object(source,'aligned_read',new=forbidden),patch.object(loader,'load_base',new=no_base):
            restored=public.load_system(bundle,backbone_factory=create,expected_image_spec=trusted_spec,
                limits=limits(),ledger=Ledger(),device='cpu',architecture='constructed_fake')
            self.assertIsInstance(restored,public.System)
            self.assertIsInstance(restored.predictor,fit.ProjectionPredictor)
            torch.testing.assert_close(restored.predict(by_id['h0']),reference,rtol=0,atol=0)
            fresh,params=hcase(directory/'newH','new_only_after_export','never_seen_patient',ordinal=19,n=3)
            H=HOnlySession({fresh.case_id:fresh},limits=limits(),ledger=Ledger())
            scene=restored.prepare(H,(fresh.case_id,),directory/'reloaded_bank',time.monotonic()+60.)[0]
            new_prediction=restored.predict(scene).clone()
            dispatched=[]; actual_fit=public.fit_native
            def refit(*args,**kwargs):
                value=actual_fit(*args,**kwargs); dispatched.append(value.receipt['algorithm']); return value
            with patch.object(public,'fit_native',new=refit):
                refitted=restored.fit(cases,deadline=time.monotonic()+90.,frozen_representation=True)
            self.assertEqual(dispatched,['bounded_projection.v002'])
            self.assertIsInstance(refitted,fit.ProjectionPredictor)
            self.assertEqual(refitted.receipt['status'],'SUCCESS')
            def failed_refit(*args,**kwargs):
                raise TimeoutError('Constructed new-generation fit failure')
            with patch.object(public,'fit_native',new=failed_refit):
                with self.assertRaisesRegex(TimeoutError,'new-generation'):
                    restored.fit(cases,deadline=time.monotonic()+60.)
            self.assertIsNone(restored.predictor)
            with self.assertRaises(ValueError): restored.predict(scene)
        self.assertEqual(calls['RNA'],0); self.assertEqual(calls['base'],0)
        rejections=[]
        for mode in ('route','training_source','row_block_before_factory'):
            target=directory/('reject_'+mode); shutil.copytree(bundle,target)
            envelope=json.loads((target/'projection.json').read_text(encoding='utf8'))
            if mode=='route': envelope['route']='changed_route'
            elif mode=='training_source': envelope['source_pins']['training.py']='0'*64
            else:
                inner=target/'model/bundle.json'
                inner_meta=json.loads(inner.read_text(encoding='utf8'))
                inner_meta['config']['row_block']=limits().row_block+1
                write(inner,inner_meta)
                raw=inner.read_bytes()
                envelope['inventory']['bundle.json']=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            write(target/'projection.json',envelope)
            factory_calls=[]
            def forbidden_factory(): factory_calls.append(True); raise AssertionError('Guard must reject before factory')
            with self.assertRaises((ValueError,KeyError,TypeError)):
                public.load_system(target,backbone_factory=forbidden_factory,expected_image_spec=trusted_spec,
                    limits=limits(),ledger=Ledger(),device='cpu',architecture='constructed_fake')
            self.assertEqual(factory_calls,[]); rejections.append(mode)
        request=directory/'fresh_request.json'
        write(request,dict(bundle=str(bundle),image_spec=trusted_spec,H_params=params))
        del restored,refitted,cases,scenes,by_id,session,native,H,scene,fresh
        gc.collect()
        child_dir=directory/'fresh_child'
        command=[sys.executable,'-s','-B','-X','utf8',str(Path(__file__).resolve()),
            '--artifact-dir',str(child_dir),'--fresh-child',str(request)]
        with (directory/'fresh_stdout.txt').open('wb') as stdout,(directory/'fresh_stderr.txt').open('wb') as stderr:
            child=subprocess.run(command,cwd=str(REPO),stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                timeout=60,check=False,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.assertEqual(child.returncode,0)
        receipt=json.loads((child_dir/'receipt.json').read_text(encoding='utf8'))
        torch.testing.assert_close(torch.from_numpy(np.load(child_dir/'newH.npy',allow_pickle=False)),new_prediction,rtol=0,atol=0)
        self.assertEqual(saved,{str(p.relative_to(bundle)):hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.rglob('*') if p.is_file()})
        OBS['public_roundtrip']=dict(route=meta['route'],new_source_pins=meta['source_pins'],
            original_prediction_reload_exact=True,outer_serialization_failure_unpublished=True,
            post_metadata_deadline_unpublished=True,public_fit_failure_invalidates_previous_predictor=True,
            reload_fit_dispatch=dispatched,reload_fit_semantics='NEW generation anchored at CURRENT loaded theta0; fresh fixed scalers, not resume-state/v001-bitidentity guarantee',
            rejected_before_factory=rejections,parent_calls=calls,fresh_receipt=receipt,
            new_H_created_after_export=True,fresh_exact_public_prediction=True,bundle_unchanged=True)


class RecordingResult(unittest.TextTestResult):
    def startTest(self,test):
        self.started=time.monotonic(); super().startTest(test)
    def checkpoint_error(self,test,kind,error):
        write(ARTIFACTS/(test._testMethodName+'_'+kind+'.json'),dict(method=test.id(),kind=kind,
            traceback=''.join(traceback.format_exception(*error)),observations=OBS))
    def addFailure(self,test,error):
        super().addFailure(test,error); self.checkpoint_error(test,'failure',error)
    def addError(self,test,error):
        super().addError(test,error); self.checkpoint_error(test,'error',error)
    def stopTest(self,test):
        OBS.setdefault('elapsed_methods',{})[test.id()]=time.monotonic()-self.started
        write(ARTIFACTS/'checkpoint.json',dict(testsRun=self.testsRun,failures=len(self.failures),
            errors=len(self.errors),observations=OBS))
        super().stopTest(test)


def fresh_child(request,directory):
    from fixtures_v001 import factory,limits
    from virtualst.image_native_projection_v002.public import load_system,ROUTE
    from virtualst.image_native_projection_v002.fit import ProjectionPredictor
    from virtualst.native_response_optimized_v001.source import HOnlySession,SourceSession,DirectoryAssay
    from virtualst.native_response_optimized_v001.adapters import hcase_her2st
    from virtualst.native_response_optimized_v001.contracts import Ledger
    from virtualst.he_st_tokens_v001 import loader
    import virtualst.native_response_optimized_v001.source as source
    directory=Path(directory); directory.mkdir(exist_ok=False)
    data=json.loads(Path(request).read_text(encoding='utf8')); calls={'RNA':0,'base':0,'factory':0}
    def forbidden(*args,**kwargs): calls['RNA']+=1; raise AssertionError('No RNA capability in fresh H-only process')
    def no_base(*args,**kwargs): calls['base']+=1; raise AssertionError('No pretrained base-weight read in fresh process')
    def create(): calls['factory']+=1; return factory()
    with patch.object(SourceSession,'assay_block',new=forbidden),patch.object(DirectoryAssay,'read',new=forbidden), \
         patch.object(source,'aligned_read',new=forbidden),patch.object(loader,'load_base',new=no_base):
        system=load_system(data['bundle'],backbone_factory=create,expected_image_spec=data['image_spec'],
            limits=limits(),ledger=Ledger(),device='cpu',architecture='constructed_fake')
        assert isinstance(system.predictor,ProjectionPredictor)
        assert system.projection_route==ROUTE
        h=hcase_her2st(data['H_params'],limits=limits(),ledger=Ledger(),deadline=time.monotonic()+30.)
        H=HOnlySession({h.case_id:h},limits=limits(),ledger=Ledger())
        assert not hasattr(H,'assay_block') and not hasattr(H,'assays')
        scene=system.prepare(H,(h.case_id,),directory/'bank',time.monotonic()+30.)[0]
        prediction=system.predict(scene)
        torch.testing.assert_close(system.predict(scene,support_indices=[2,0],gene_indices=[2,0]),
            prediction[[2,0]][:,[2,0]],rtol=0,atol=0)
        np.save(directory/'newH.npy',prediction.numpy(),allow_pickle=False)
    assert calls['RNA']==0 and calls['base']==0
    write(directory/'receipt.json',dict(route=ROUTE,calls=calls,own_v002_public_bundle=True,
        no_train_objects_or_RNA=True,subset_exact_from_full_scene=True,actual_project_imports=imports()))


def main():
    global ARTIFACTS
    parser=argparse.ArgumentParser(); parser.add_argument('--artifact-dir',required=True)
    parser.add_argument('--fresh-child')
    args=parser.parse_args()
    if args.fresh_child: return fresh_child(args.fresh_child,args.artifact_dir)
    ARTIFACTS=Path(args.artifact_dir); ARTIFACTS.mkdir(exist_ok=True)
    started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ConstructedTests))
    project_imports=set(imports())
    for receipt in ARTIFACTS.rglob('receipt.json'):
        if receipt.parent.name=='fresh_child':
            project_imports.update(json.loads(receipt.read_text(encoding='utf8')).get('actual_project_imports',[]))
    write(ARTIFACTS/'test_result.json',dict(schema='virtualst.projection.constructed.v002',
        testsRun=result.testsRun,successful=result.wasSuccessful(),failures=len(result.failures),
        errors=len(result.errors),elapsed_seconds=time.monotonic()-started,observations=OBS,
        actual_project_imports=sorted(project_imports),runtime=dict(python=sys.version,torch=str(torch.__version__),
            numpy=np.__version__,CPU_only=True,threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
        failure_details=[(str(t),tb) for t,tb in result.failures+result.errors],
        scope='Only NEW v002 behavior on frozen invented RGB/Tiny fixture; no real utility/scaling claim'))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__': main()
