"""Invented CPU1 behavioral checks; never open real/model/original14 artifacts."""
import hashlib,json,subprocess,time,types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import torch
from work.research_hub_20261016 import d405_countfield_context_v040 as m
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_fit_control_v041 as ctl

ROOT=Path(__file__).resolve().parents[2]
RESULT=Path(__file__).with_name('d406_context_fit_control_v041_result.json')
SOURCES=[Path(m.__file__),Path(C.__file__),Path(ctl.__file__)]
def hashes():return {str(p.relative_to(ROOT)).replace(chr(92),'/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}
def fixture():
    h=C.CoreH(('a','b','c'),torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=torch.float64),torch.tensor([[-1.],[0.],[1.]],dtype=torch.float64))
    f=C.CoreCounts(h,'invented',torch.tensor([[0.,2.],[3.,1.],[5.,0.]],dtype=torch.float64),torch.ones(3,2,dtype=torch.bool),'invented_assay')
    t=C.CountFieldSpec(teacher_steps=1,teacher_h_steps=1,native_steps=1,native_qp_steps=2,gene_block=1,backtracks=3)
    s=m.ContextSpec(width=4,heads=1,query_chunk=2,key_chunk=2,distill_steps=1,native_steps=1,backtracks=2,native_qp_steps=2,gene_block=1)
    return [f],('g1','g2'),t,s

def stopped(call,terminal):
    try:call()
    except ctl.FitStopped as exc:
        assert exc.terminal==terminal,(exc.terminal,terminal,exc.detail);return exc
    raise AssertionError('expected '+terminal)

@contextmanager
def capture():
    nets=[];original=m.ContextNet.__init__
    def init(self,*a,**kw):original(self,*a,**kw);nets.append(self)
    with patch.object(m.ContextNet,'__init__',init):yield nets

def equal_weights(net,saved):return all(torch.equal(v,saved[k]) for k,v in net.state_dict().items())

class StopAt(ctl.FitControl):
    def __init__(self,phase,terminal,kind=None):super().__init__();self.target=phase;self.reason=terminal;self.kind=kind
    def check(self,phase,work=None):
        state=self.accepted_state
        if phase==self.target and state is not None and (self.kind is None or state.get('kind')==self.kind):
            if self.reason=='CANCELLED':self.cancel=lambda:True
            elif self.reason=='BUDGET_EXHAUSTED':self.deadline=time.monotonic()-1
            else:self.memory_limit_bytes=1;self.memory_sample=lambda:2
        super().check(phase,work)

def main():
    started=time.monotonic();torch.set_num_threads(1);before=hashes();results=[]
    assert before[str(Path(C.__file__).relative_to(ROOT)).replace(chr(92),'/')]=='0d02c7b18083d45db65a950db4bff28d5f8eba25ad0e6e2609c31be3a18d885a'
    assert before[str(Path(ctl.__file__).relative_to(ROOT)).replace(chr(92),'/')]=='5c1939fb6c098be8cb02d2fcc602eb2a85afb44559ddd4d189a2ca296dad99f9'
    def run(name,fn):fn();results.append(name)
    fields,panel,teacher,spec=fixture();bundle=C.prepare_teacher_bundle(fields,panel,spec=teacher)
    def fit(**kw):return m.fit_core(fields,panel,teacher_spec=teacher,spec=spec,**kw)
    def same_teacher():
        with patch.object(C,'prepare_teacher_bundle',side_effect=AssertionError('duplicate teacher fit')):
            o=fit(mode='unconstrained',bundle=bundle,control=ctl.FitControl())
        assert o['report']['teacher_bundle_identity']==bundle['bundle_identity'] and not o['report']['teacher_prepared_here']
        assert o['report']['trust']['policy']=='unrestricted' and o['report']['trust']['delta']==float('inf')
        assert o['state']['provenance']['teacher_cost_charged']
        cert=o['report']['native']['certificate'];assert cert['status']=='HEAD_ADEQUATE'
        assert cert['normalized_sum']<=1e-4 and cert['worst_output']<=1e-3 and cert['guarded_excess']<=1e-3*cert['raw_risk_scale']
        assert max(cert['sweeps'])>spec.native_qp_steps and max(cert['sweeps'])<=4096
        d=o['report']['native']['local_diagnostic'];assert d['auxiliary_gradient_norm']==0 and d['native_f_gradient_norm']>0 and d['feasible_linear_descent']>0
        assert set(o['report']['distill'][0]['channels'])=={'node','conditional_node','pair','tree'}
        assert 'native_f_channel_improvement' in o['report']['distill'][0]
        dd=o['report']['distill'][0]['diagnostic']
        assert dd['objective_units']=='composite_KL' and 'raw_risk_scaled_descent' not in dd
        assert dd['objective_scale']==max(1.,abs(o['report']['distill'][0]['before']))
        assert abs(dd['objective_scaled_descent']-dd['feasible_linear_descent']/dd['objective_scale'])<1e-12
        assert d['objective_units']=='raw_count_MSE' and 'objective_scaled_descent' not in d
        assert abs(d['raw_risk_scaled_descent']-d['feasible_linear_descent']/cert['raw_risk_scale'])<1e-12
        assert abs(cert['raw_risk_scale']-C.native_raw_risk_scale(fields,C.source_weights(fields)[1]))<1e-12
    run('same_teacher_no_duplicate_fit_unrestricted_head_accuracy_and_native_aux_separation',same_teacher)
    def clean():
        with patch.object(C,'prepare_teacher_bundle',side_effect=AssertionError('clean teacher access')):
            o=fit(mode='clean',control=ctl.FitControl())
        assert o['report']['teacher_bundle_identity'] is None and not o['report']['distill'] and not o['report']['teacher_cost_charged']
        stopped(lambda:fit(mode='clean',bundle=bundle,control=ctl.FitControl()),'FIT_EXCEPTION')
        changed=dict(bundle);changed['producer_sha']='stale'
        stopped(lambda:fit(bundle=changed,control=ctl.FitControl()),'FIT_EXCEPTION')
    run('clean_no_teacher_ancestry_and_stale_teacher_rejection',clean)
    def historic():
        original=subprocess.check_output(['git','show','fa23776:work/research_hub_20261016/d405_countfield_context_v040.py'],cwd=ROOT)
        assert hashlib.sha256(original).hexdigest()=='da5ad992a4e52d05e9551739722ee16840c787a0b11f8a977b7943252f143b08'
        old=types.ModuleType('invented_historical_context');old.__file__=m.__file__
        import sys
        sys.modules[old.__name__]=old
        try:
            exec(compile(original,m.__file__,'exec'),old.__dict__)
            for mode in ('clean','unconstrained'):
                kwargs=dict(bundle=bundle) if mode!='clean' else {}
                expected=old.fit_core(fields,panel,teacher_spec=teacher,spec=old.ContextSpec(**m.asdict(spec)),mode=mode,**kwargs)
                actual=fit(mode=mode,**kwargs)
                assert expected['state']['schema']==actual['state']['schema'] and set(expected['state'])==set(actual['state'])
                assert torch.equal(expected['state']['cN'],actual['state']['cN'])
                assert all(torch.equal(v,actual['state']['weights'][k]) for k,v in expected['state']['weights'].items())
                assert torch.equal(expected['model'].predict(fields[0].h),actual['model'].predict(fields[0].h))
                assert torch.equal(actual['model'].predict(fields[0].h,('b',)),actual['model'].predict(fields[0].h)[1:2])
        finally:sys.modules.pop(old.__name__,None)
    run('historical_exact_context_no_control_clean_unrestricted_query_compatibility',historic)
    def stops():
        targets=[('context.distill.trial.before_accept','CANCELLED','context_distill'),('context.attention.key.after','BUDGET_EXHAUSTED','context_distill'),('context.head.sweep.after','RESOURCE_STOP','context_native'),('context.native.trial.before_accept','CANCELLED','context_native')]
        for phase,terminal,kind in targets:
            control=StopAt(phase,terminal,kind)
            with capture() as nets:e=stopped(lambda:fit(bundle=bundle,control=control),terminal)
            assert e.accepted_state['kind']==kind and equal_weights(nets[0],e.accepted_state['weights']),(phase,kind)
            if kind=='context_native':assert e.accepted_state['cN'].shape==(2,2) and e.accepted_state['certificate']['status']=='HEAD_ADEQUATE'
            else:assert e.accepted_state['cN'] is None
    run('actual_public_distill_attention_native_head_trial_stops_restore_live_network',stops)
    def exception():
        real=m.native_objective;calls=[0];control=ctl.FitControl()
        def failing(*a,**kw):
            calls[0]+=1
            if calls[0]==3:raise RuntimeError('invented proposed objective exception')
            return real(*a,**kw)
        with capture() as nets,patch.object(m,'native_objective',side_effect=failing):
            e=stopped(lambda:fit(mode='clean',control=control),'FIT_EXCEPTION')
        assert e.accepted_state['kind']=='context_native' and e.accepted_state['work']['outer']==-1
        assert equal_weights(nets[0],e.accepted_state['weights'])
        assert torch.isfinite(e.accepted_state['cN']).all()
    run('actual_public_exception_after_mutated_trial_rolls_back_live_weights_and_head',exception)
    def rejected():
        real=m.native_objective;calls=[0];control=ctl.FitControl()
        def rejected_objective(*a,**kw):
            calls[0]+=1;v=real(*a,**kw)
            return v+1e6 if calls[0]>=3 else v
        with capture() as nets,patch.object(m,'native_objective',side_effect=rejected_objective):o=fit(mode='clean',control=control)
        assert o['report']['native']['status']=='LINESEARCH_STALLED'
        assert all(not t['accepted'] for e in o['report']['native']['events'] for t in e['trials'])
        assert equal_weights(nets[0],control.accepted_state['weights']) and control.accepted_state['work']['outer']==-1
        assert torch.equal(o['state']['cN'],control.accepted_state['cN'])
    run('actual_public_rejected_trials_do_not_publish_network_or_head',rejected)
    def trust():
        real=m.composite_kl;calls=[0]
        def outside(*a,**kw):
            calls[0]+=1;v,parts=real(*a,**kw)
            return (v+1e6 if calls[0]>=5 else v),parts
        with patch.object(m,'composite_kl',side_effect=outside):o=fit(bundle=bundle,control=ctl.FitControl())
        assert o['report']['native']['status']=='TRUST_LIMITED'
        assert o['report']['trust']['unrestricted_counterpart_required']
        assert o['report']['native']['local_diagnostic']['raw_risk_scaled_descent']>1e-4
    run('active_trust_boundary_keeps_native_descent_distinct_from_stationarity',trust)
    def incomplete():
        c=ctl.FitControl();c.accept({'kind':'previous','marker':1});real=m.quadratic_box_certificate
        def forced(*a,**kw):
            result=real(*a,**kw)
            for k in ('numerator_sum','normalized_sum','maximum_output_normalized'):result['summary'][k]=torch.tensor(1e6)
            return result
        with torch.random.fork_rng(devices=[]):torch.manual_seed(spec.seed);net=m.ContextNet(1,2,2,spec)
        trees=[C.geometry_trees(f.h,teacher) for f in fields]
        with patch.object(m,'quadratic_box_certificate',side_effect=forced):e=stopped(lambda:m.refit_native(net,fields,trees,C.source_weights(fields)[1],spec,control=c),'HEAD_INCOMPLETE')
        assert e.detail['sweeps']==[4096,4096] and e.accepted_state=={'kind':'previous','marker':1}
    run('same_fixed_head4096_cap_incomplete_preserves_previous_whole_state',incomplete)
    def projected_oracle():
        # Independent scalar projection at a real network parameter box boundary.
        net=torch.nn.Linear(1,1,bias=False).double();net.weight.data.fill_(1.)
        from dataclasses import replace
        d=m.local_projected_diagnostic(net,[torch.tensor([[2.]],dtype=torch.float64)],replace(spec,step=.25,parameter_bound=1.),2.)
        assert d['feasible_linear_descent']==1. and d['projected_delta_L2']==.5 and d['maximum_relative_box_step']==.25 and d['raw_risk_scaled_descent']==.5
    run('independent_projected_feasible_local_descent_scalar_oracle',projected_oracle)
    def adapter():
        from dataclasses import dataclass
        @dataclass
        class Config:tail_trainable:bool=True;checkpoint_tail:bool=True
        front=types.SimpleNamespace(full_config=Config(),tail=types.SimpleNamespace(requires_grad_=lambda x:None),scaler_fitting_fields=('invented_assay',),scaler_fitting_raw_signatures=('signature',))
        h=types.SimpleNamespace(field_id='invented_assay',signature=lambda:'signature',support_ids=fields[0].h.ids,positions=fields[0].h.positions)
        f=types.SimpleNamespace(h=h,source_id='invented',counts=fields[0].y,observed=fields[0].mask)
        contract=types.SimpleNamespace(panel=panel,validate=lambda fs:None)
        module=types.ModuleType('work.research_hub_20261016.d405_full_descriptor_ridge_v040');module._features=lambda *a:fields[0].h.x;module._check_original=lambda f:None
        c=ctl.FitControl();seen=[]
        def core(fs,p,**kw):seen.append((kw['control'],kw['bundle'],kw['mode']));return {'state':{},'report':{}}
        import sys
        with patch.dict(sys.modules,{module.__name__:module}),patch.object(m,'fit_core',side_effect=core),patch.object(C,'_adapter_state',return_value={'constructed':True}),patch.object(m,'ContextNative',side_effect=lambda s:s):o=m.fit_full_context([f],contract,front,teacher_spec=teacher,spec=spec,mode='unconstrained',bundle=bundle,control=c)
        assert seen==[(c,bundle,'unconstrained')] and o['report']['actual_adapter_executed']
    run('actual_full_adapter_constructed_control_bundle_mode_forwarding',adapter)
    source=Path(m.__file__).read_bytes();assert source.count(b'\n')==source.count(b'\r\n')
    assert hashes()==before;elapsed=time.monotonic()-started;assert elapsed<120
    result=dict(schema='d406.context_control_constructed_check.v041',status='PASS',checks=results,check_count=len(results),seconds=elapsed,cpu_threads=torch.get_num_threads(),source_hashes=before,source_bytes_unchanged=True,real_array_reads=0,real_fits=0,held_outcomes=0,original14_reads=0,scientific_status='Both goals ACTIVE_UNPROVEN; invented software conduct only',prior_attempts=[dict(status='PASS_SUPERSEDED',checks=10,seconds=13.875,context_sha256='df19ef568482414ce69bfb7dfc2f45831fe459f489a4c1da4e60643643422f6e',scope='initial constructed control checks; root review then corrected compositeKL diagnostic units and restored source CRLF')])
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps({'status':'PASS','checks':len(results),'seconds':elapsed,'source_hashes':before}))
if __name__=='__main__':main()
