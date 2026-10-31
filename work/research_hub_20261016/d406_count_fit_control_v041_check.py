"""CPU1 invented checks only. No real arrays, original14 or model files."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import types
from unittest.mock import patch
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as m
from work.research_hub_20261016 import d406_fit_control_v041 as ctl

ROOT=Path(__file__).resolve().parents[2]
RESULT=Path(__file__).with_name('d406_count_fit_control_v041_result.json')
SOURCES=[Path(m.__file__),Path(ctl.__file__)]

def hashes():return {str(p.relative_to(ROOT)).replace(chr(92),'/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}

def fixture():
    h=m.CoreH(('a','b','c'),torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=torch.float64),torch.tensor([[-1.],[0.],[1.]],dtype=torch.float64))
    f=m.CoreCounts(h,'invented',torch.tensor([[0.,2.],[3.,1.],[5.,0.]],dtype=torch.float64),torch.ones(3,2,dtype=torch.bool),'invented_assay')
    spec=m.CountFieldSpec(teacher_steps=1,teacher_h_steps=1,native_steps=1,native_qp_steps=2,gene_block=1,backtracks=3)
    return [f],('g1','g2'),spec

class PhaseControl(ctl.FitControl):
    def __init__(self,target,terminal):super().__init__();self.target=target;self.request=terminal
    def check(self,phase,work=None):
        if phase==self.target:
            if self.request=='CANCELLED':self.cancel=lambda:True
            elif self.request=='BUDGET_EXHAUSTED':self.deadline=time.monotonic()-1
            else:self.memory_limit_bytes=1;self.memory_sample=lambda:2
        super().check(phase,work)

def stopped(call,terminal):
    try:call()
    except ctl.FitStopped as exc:
        assert exc.terminal==terminal,(exc.terminal,terminal,exc.detail)
        return exc
    raise AssertionError('expected '+terminal)

def main():
    started=time.monotonic();torch.set_num_threads(1);before=hashes();results=[]
    def run(name,fn):fn();results.append(name)
    fields,panel,spec=fixture()
    def memory():
        v=ctl.process_memory_bytes();assert isinstance(v['private_bytes'],int) and v['private_bytes']>0 and isinstance(v['available_bytes'],int) and v['available_bytes']>0
        c=ctl.FitControl(memory_limit_bytes=100,min_available_bytes=20,memory_sample=lambda:dict(private_bytes=30,available_bytes=50));c.check('okay')
        c.memory_sample=lambda:dict(private_bytes=30,available_bytes=10);stopped(lambda:c.check('low'),'RESOURCE_STOP')
        c=ctl.FitControl(min_available_bytes=20,memory_sample=lambda:30);stopped(lambda:c.check('unknown'),'RESOURCE_STOP')
    run('live_memory_and_private_available_distinction',memory)
    def atom():
        c=ctl.FitControl(checkpoint_path=RESULT,identity={'input':'invented','spec':'tiny'},max_events=2)
        x=torch.tensor([1.],requires_grad=True);c.accept({'x':x});x.data.add_(9)
        stored=torch.load(RESULT,weights_only=False);assert stored['state']['x'].item()==1 and c.accepted_state['x'].item()==1 and not c.accepted_state['x'].requires_grad
        for j in range(5):c.emit({'i':j})
        assert len(c.events)==2 and c.dropped_events==4
        original=RESULT.read_bytes()
        with patch.object(ctl.os,'replace',side_effect=OSError('invented IO fault')):
            e=stopped(lambda:c.accept({'x':torch.tensor([2.])}),'IO_FAILURE')
        assert e.accepted_state['x'].item()==1 and RESULT.read_bytes()==original
        c.cancel=lambda:True;stopped(lambda:c.check('later'),'IO_FAILURE')
        c=ctl.FitControl(event_sink=lambda event:(_ for _ in ()).throw(OSError('sink')))
        stopped(lambda:c.emit({'phase':'test'}),'IO_FAILURE')
    run('atomic_checkpoint_deep_snapshot_io_failure_sticky',atom)
    baseline=m.fit_core(fields,panel,spec=spec)
    def compatibility():
        original=subprocess.check_output(['git','show','fa23776:work/research_hub_20261016/d405_countfield_whole_v040.py'],cwd=ROOT)
        assert hashlib.sha256(original).hexdigest()=='2be7204f7244aac02b846fd33662f4064059ff98325f232110bd8d878011240a'
        old=types.ModuleType('invented_legacy_count');old.__file__=m.__file__
        import sys
        sys.modules[old.__name__]=old
        try:
            exec(compile(original,m.__file__,'exec'),old.__dict__)
            result=old.fit_core(fields,panel,spec=old.CountFieldSpec(**m.asdict(spec)))
            assert result['state']['schema']==baseline['state']['schema']
            assert torch.equal(result['state']['cN'],baseline['state']['cN'])
            assert all(torch.equal(v,baseline['state']['theta'][k]) for k,v in result['state']['theta'].items())
            assert torch.equal(result['model'].predict(old.CoreH(fields[0].h.ids,fields[0].h.positions,fields[0].h.x)),baseline['model'].predict(fields[0].h))
        finally:sys.modules.pop(old.__name__,None)
    run('exact_pinned_historical_no_control_public_prediction_compatibility',compatibility)
    def phase_stops():
        for phase,terminal in [('teacher.E.field.after','CANCELLED'),('teacher.H.trial.before_accept','BUDGET_EXHAUSTED'),('native.head.sweep.after','RESOURCE_STOP'),('native.trial.before_accept','CANCELLED')]:
            c=PhaseControl(phase,terminal)
            e=stopped(lambda:m.fit_core(fields,panel,spec=spec,control=c),terminal)
            assert e.accepted_state is not None and e.accepted_state['kind'] in ('teacher','native')
            if phase.startswith('native.trial'):assert e.accepted_state['kind']=='native' and e.accepted_state['outer']==-1
            else:assert e.accepted_state['kind']=='teacher'
            if e.accepted_state['kind']=='teacher':assert e.accepted_state['cT'].shape==(2,2) and 'cN' not in e.accepted_state
    run('actual_public_E_H_trial_head_stops_salvage_complete_state',phase_stops)
    def exceptions():
        c=ctl.FitControl();real=m.native_objective;calls=[0]
        def faulty(*a,**kw):
            calls[0]+=1
            if calls[0]==3:raise RuntimeError('invented trial failure')
            return real(*a,**kw)
        with patch.object(m,'native_objective',side_effect=faulty):
            e=stopped(lambda:m.fit_core(fields,panel,spec=spec,teacher_enabled=False,control=c),'FIT_EXCEPTION')
        assert e.accepted_state['outer']==-1 and e.accepted_state['kind']=='native'
        assert torch.isfinite(e.accepted_state['cN']).all()
    run('actual_public_trial_exception_keeps_initial_native',exceptions)
    def rejected():
        c=ctl.FitControl();real=m.native_objective;calls=[0]
        def reject(*a,**kw):
            calls[0]+=1
            value=real(*a,**kw)
            return value+1e12 if calls[0]>=3 else value
        with patch.object(m,'native_objective',side_effect=reject):out=m.fit_core(fields,panel,spec=spec,teacher_enabled=False,control=c)
        assert out['report']['native']['status']=='LINESEARCH_STALLED'
        assert not any(t['accepted'] for e in out['report']['native']['events'] for t in e['trials'])
        assert c.accepted_state['outer']==-1
        assert torch.equal(c.accepted_state['cN'],out['state']['cN'])
        assert all(torch.equal(v,out['state']['theta'][k]) for k,v in c.accepted_state['theta'].items())
    run('actual_public_rejected_trials_excluded_from_accepted_state',rejected)
    controlled=m.fit_core(fields,panel,spec=spec,control=ctl.FitControl())
    def accuracy():
        cert=controlled['report']['native']['certificate'];assert cert['status']=='HEAD_ADEQUATE'
        assert max(cert['sweeps'])>spec.native_qp_steps and max(cert['sweeps'])<=4096
        assert cert['aggregate_normalized']<=1e-4 and cert['maximum_output_normalized']<=1e-3
        assert cert['guarded_excess_upper_bound']<=1e-3*cert['raw_risk_scale']
        # Independent raw source-equal constant-predictor SSE on this full mask.
        y=fields[0].y;expected=max(1.,float(((y-y.mean(0))**2).mean()))
        assert abs(cert['raw_risk_scale']-expected)<1e-12
        diag=controlled['teacher_bundle']['teacher_report']['diagnostics'];assert diag['fresh_q'] and diag['outer_GEM_nonconvex'] and diag['gap']>=0 and diag['emission_surrogate_gain']>=0
    run('same_subproblem_accuracy_continuation_raw_scale_aggregate_worst_fresh_q',accuracy)
    def early_exit():
        from dataclasses import replace
        real=m.teacher_diagnostics
        def settled(*args,**kwargs):
            d=real(*args,**kwargs);d.update(normalized_gap=0.,emission_relative_gain=0.);return d
        with patch.object(m,'teacher_diagnostics',side_effect=settled):
            b=m.prepare_teacher_bundle(fields,panel,spec=replace(spec,teacher_steps=3),control=ctl.FitControl())
        assert len(b['teacher_report']['events'])==1
        assert b['teacher_report']['diagnostics']['H_movement_squared']>0 and b['teacher_report']['diagnostics']['outer_GEM_nonconvex']
        assert b['teacher_work']['GEM_events']==1 and b['teacher_work']['diagnostic_fresh_E_field_posteriors']==len(fields)
    run('controlled_teacher_settled_diagnostics_early_exit_at_accepted_boundary',early_exit)
    def incomplete():
        real=m.quadratic_box_certificate
        def bad(*a,**kw):
            v=real(*a,**kw);v['summary']['numerator_sum']=torch.tensor(1e6);v['summary']['normalized_sum']=torch.tensor(1e6);v['summary']['maximum_output_normalized']=torch.tensor(1e6);return v
        c=ctl.FitControl();c.accept({'kind':'previous','marker':1})
        weights=m.source_weights(fields)[1];trees=[m.geometry_trees(f.h,spec) for f in fields]
        with patch.object(m,'quadratic_box_certificate',side_effect=bad):
            e=stopped(lambda:m.refit_native(fields,baseline['state']['theta'],spec,trees,weights,control=c),'HEAD_INCOMPLETE')
        assert e.accepted_state=={'kind':'previous','marker':1};assert e.detail['sweeps']==[4096,4096]
    run('explicit4096_cap_HEAD_INCOMPLETE_no_partial_gene_commit',incomplete)
    def gap_oracle():
        # K2 centered symmetric subspace has unit basis C (Frobenius norm1).
        C=m.centered_identity(2);theta={'unary':torch.zeros(2,2,dtype=torch.float64),'mix':torch.zeros(2,dtype=torch.float64),'edge':torch.stack([.2*C,-.3*C,.1*C])}
        grads={'unary':torch.tensor([[1.,-2.],[3.,-4.]],dtype=torch.float64),'mix':torch.tensor([2.,-3.],dtype=torch.float64),'edge':torch.stack([3*C,-2*C,4*C])}
        got=m.h_support_gap(theta,grads,spec)['gap']
        # Independent three scalar intervals and ordinary coordinate boxes.
        expected=spec.theta_bound*15+sum(a*b+spec.interaction_bound*abs(b) for a,b in zip([.2,-.3,.1],[3.,-2.,4.]))
        assert abs(got-expected)<1e-12,(got,expected)
        # Orthogonal antisymmetric/constant gradient contributes no edge support.
        grads['edge']=torch.ones(3,2,2,dtype=torch.float64)
        assert abs(m.h_support_gap(theta,grads,spec)['parts']['edge'])<1e-12
    run('independent_box_centered_symmetric_support_function_oracle',gap_oracle)
    def adapter():
        # Actual full adapter body, constructed front and features; no original14.
        from dataclasses import dataclass
        @dataclass
        class Config:tail_trainable:bool=True;checkpoint_tail:bool=True
        front=types.SimpleNamespace(full_config=Config(),tail=types.SimpleNamespace(requires_grad_=lambda x:None),scaler_fitting_fields=('invented_assay',),scaler_fitting_raw_signatures=('signature',))
        h=types.SimpleNamespace(field_id='invented_assay',signature=lambda:'signature',support_ids=fields[0].h.ids,positions=fields[0].h.positions)
        field=types.SimpleNamespace(h=h,source_id='invented',counts=fields[0].y,observed=fields[0].mask)
        contract=types.SimpleNamespace(panel=panel,validate=lambda fs:None)
        module=types.ModuleType('work.research_hub_20261016.d405_full_descriptor_ridge_v040');module._features=lambda *a:fields[0].h.x;module._check_original=lambda f:None
        c=ctl.FitControl();seen=[]
        def core(fs,p,**kw):seen.append(kw['control']);return {'state':{},'report':{}}
        import sys
        with patch.dict(sys.modules,{module.__name__:module}),patch.object(m,'fit_core',side_effect=core),patch.object(m,'_adapter_state',return_value={'constructed':True}),patch.object(m,'CountFieldNative',side_effect=lambda s:s):
            out=m.fit_full_countfield([field],contract,front,spec=spec,control=c)
        assert seen==[c] and out['report']['full197_adapter_executed']
    run('actual_full_adapter_control_forwarding_constructed_boundary',adapter)
    assert hashes()==before
    elapsed=time.monotonic()-started;assert elapsed<120
    result=dict(schema='d406.count_control_constructed_check.v041',status='PASS',checks=results,check_count=len(results),seconds=elapsed,cpu_threads=torch.get_num_threads(),source_hashes=before,source_bytes_unchanged=True,real_array_reads=0,real_fits=0,held_outcomes=0,original14_reads=0,scientific_status='Both goals ACTIVE_UNPROVEN; invented software checks only',prior_attempts=[{'scope':'invented integration','status':'FAIL_REPAIRED','error':'_checked control argument collision; private argument renamed ctl'},{'scope':'edit script','status':'FAIL_REPAIRED','error':'default GBK read failed; UTF8 explicit; two n-squared docstring mojibake restored ASCII n**2 after root review'},{'scope':'historical query comparison fixture','status':'FAIL_REPAIRED','error':'module exact CoreH class mismatch; historical CoreH fixture used; subsequent predictions bitwise equal'}])
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(results),'seconds':elapsed,'source_hashes':before}))

if __name__=='__main__':main()
