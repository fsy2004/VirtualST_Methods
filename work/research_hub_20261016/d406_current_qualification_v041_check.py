"""CPU1 constructed public consumer checks; NEVER real arrays/original14/model."""
import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d406_count_context_qualification_v041 as R


def run():
    import torch
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016 import d405_countfield_context_v040 as G
    from work.research_hub_20261016.d406_fit_control_v041 import FitControl,FitStopped
    started=time.monotonic();torch.set_num_threads(1);before=R.source_hashes();checks=[]
    def ok(name,value):
        if not value: raise AssertionError(name)
        checks.append(dict(name=name,status='PASS'))
    def rejected(name,fn):
        try: fn()
        except (ValueError,FitStopped): ok(name,True); return
        raise AssertionError(name+' did not reject')
    with tempfile.TemporaryDirectory(prefix='d406_current_qualification_v041_tmp_',dir=ROOT/'work/research_hub_20261016') as temporary:
        tmp=Path(temporary)
        # Read source cards only. DRAFT denial happens before transitive/data IO.
        draft=ROOT/'protocols/d406_count_context_fit_qualification_v041.json'
        rejected('DRAFT_no_execution',lambda:R.read_card(draft,R.sha(draft),'fit'))
        stale=dict(before);stale[next(iter(stale))]='0'*64
        rejected('stale_source_seal',lambda:R.checked_sources(stale))
        rejected('card_external_seal',lambda:R.read_card(draft,'0'*64,'fit'))
        draft_card=json.loads(draft.read_text(encoding='utf-8-sig'))
        ok('original14_namespace_metadata_pinned',{'original_ancestry_bundle','original_prefix_bank'}<=set(draft_card['metadata']))
        # Synthetic frozen-status fixtures only exercise rejection before any
        # original14 namespace/model/input read or worker creation.
        for name,gate in [('below3GiB',2*R.GIB),('lower_gate_no_root_rationale',3*R.GIB)]:
            fixture=copy.deepcopy(draft_card);fixture.update(status='ROOT_FROZEN',root_execution_approved=True,source_hashes=before)
            fixture['budget']['startup_available_bytes']=gate
            path=tmp/(name+'.json');R.atomic_json(path,fixture)
            rejected(name,lambda path=path:R.read_card(path,R.sha(path),'fit'))
        rejected('resource_only_no_admission',lambda:R.run_resource_only(tmp,'0'*64,{},FitControl()))
        cli=subprocess.run([sys.executable,str(Path(R.__file__)),'--card',str(draft),'--card-sha',R.sha(draft),
                            '--mode','fit','--output',str(tmp/'never_created'),'--prepared',str(tmp)],cwd=ROOT,capture_output=True,text=True,timeout=10)
        ok('actual_CLI_DRAFT_denial_before_output',cli.returncode!=0 and 'DRAFT/no execution authorization' in cli.stderr and not (tmp/'never_created').exists())
        # Lightweight front calls the ACTUAL public normalization implementation;
        # genuine derived() here is an explicitly constructed2312 test tensor.
        from work.research_hub_20261016 import d405_full_h_v039 as H
        class TinyFront:
            def __init__(self):
                self.derived_mean=torch.zeros(2312,dtype=torch.float64);self.derived_scale=torch.ones(2312,dtype=torch.float64)
                self.full_config=SimpleNamespace(scaler_floor=1e-5);self.calls=[]
            def derived(self,h): self.calls.append(h.field_id);return h.constructed
            fit_normalization=H.FullHEncoder.fit_normalization
        hf=[]
        for i,n in enumerate((2,3,1)):
            h=SimpleNamespace(field_id='constructed'+str(i),support_ids=tuple(str(j) for j in range(n)),positions=torch.arange(n*2,dtype=torch.float64).reshape(n,2),
                              provider=SimpleNamespace(recipe={'constructed':'H-only'}),constructed=torch.full((n,2312),float(i),dtype=torch.float64))
            h.signature=lambda i=i:'constructed_signature'+str(i)
            hf.append(SimpleNamespace(h=h,source_id='source'+str(i//2)))
        cached=TinyFront();reference=TinyFront();reference.fit_normalization(hf)
        features=R.normalize_once(cached,hf)
        ok('H_only_public_source_equal_normalization_once',cached.calls==[t.h.field_id for t in hf] and torch.equal(cached.derived_mean,reference.derived_mean) and torch.equal(cached.derived_scale,reference.derived_scale) and all(x.shape==(len(t.h.support_ids),2314) for x,t in zip(features,hf)) and 'derived' not in cached.__dict__)
        ok('H_only_source_equal_not_pooled',abs(float(cached.derived_mean[0])-1.3)<1e-12)
        fields=[]
        for i in range(2):
            x=torch.zeros(3,2314,dtype=torch.float64);x[:,0]=torch.tensor([-.1,.2,.1]);x[:,1]=i*.05
            h=C.CoreH(tuple('s%d_%d'%(i,j) for j in range(3)),torch.tensor([[0.,0.],[1.,0.],[0.,1.]],dtype=torch.float64),x)
            y=torch.tensor([[0.,1.],[2.,3.],[float('nan'),float('nan')]],dtype=torch.float64);mask=torch.isfinite(y)
            fields.append(C.CoreCounts(h,'source'+str(i),y,mask,'complete_assay'+str(i)))
        fields=tuple(fields);panel=('geneA','geneB')
        cs=C.CountFieldSpec(states=2,teacher_steps=1,teacher_h_steps=1,backtracks=1,native_steps=1,native_qp_steps=4096,gene_block=2)
        gs=G.ContextSpec(width=4,heads=1,query_chunk=2,key_chunk=2,distill_steps=1,native_steps=1,backtracks=1,native_qp_steps=4096,gene_block=2)
        def ctl(name):
            directory=tmp/name;directory.mkdir()
            control=FitControl(deadline=started+100,checkpoint_path=directory/'current.pt',identity=dict(source_hashes=before,input_identity=C.fitting_identity(fields,panel,cs)),max_events=16)
            control.event_sink=R.AcceptedJournal(directory,control.identity,started+100)
            return control
        bundle=R.fit_phase('teacher',fields,panel,cs,gs,ctl('teacher'))
        identity=bundle['bundle_identity'];bundle_before=C.digest(bundle)
        count=R.fit_phase('count',fields,panel,cs,gs,ctl('count'),bundle)
        context=R.fit_phase('context',fields,panel,cs,gs,ctl('context'),bundle)
        ridge=R.fit_phase('ridge',fields,panel,cs,gs,ctl('ridge'))
        ok('same_one_signed_teacher_C_G',count['state']['provenance']['teacher_bundle_identity']==identity==context['state']['provenance']['teacher_bundle_identity'] and bundle['teacher_work']['teacher_fit_calls']==1 and C.digest(bundle)==bundle_before)
        ok('CPU64_full2314_ridge_C_G',ridge['beta'].shape==(2314,2) and ridge['beta'].dtype==torch.float64 and count['state']['cN'].dtype==context['state']['cN'].dtype==torch.float64)
        ok('complete_H_assay_source_masks_and_zeros',count['report']['native_nodes']==6 and count['report']['unobserved_rows']==2 and count['report']['observed_zeros']==2 and ridge['receipt']['observed_entries']==8 and len(count['report']['assay_scale_units'])==2)
        ok('unrestricted_context',context['report']['mode']=='unconstrained' and context['report']['trust']['policy']=='unrestricted')
        nc=C.fit_core(fields,panel,spec=cs,teacher_bundle=bundle)
        ok('Count_no_control_same_result',torch.equal(nc['state']['cN'],count['state']['cN']) and all(torch.equal(nc['state']['theta'][k],v) for k,v in count['state']['theta'].items()))
        ng=G.fit_core(fields,panel,teacher_spec=cs,spec=gs,mode='unconstrained',bundle=bundle)
        ok('context_no_control_same_result',torch.equal(ng['state']['cN'],context['state']['cN']) and all(torch.equal(ng['state']['weights'][k],v) for k,v in context['state']['weights'].items()))
        # Mutation fails at the real core entry before fitting, not a guard copy.
        bad=copy.deepcopy(bundle);bad['producer_sha']='0'*64
        rejected('actual_core_stale_teacher',lambda:R.fit_phase('count',fields,panel,cs,gs,ctl('stale'),bad))
        rec=R.save_new(tmp/'seal.pt',dict(value=torch.ones(1)))
        rec['sha256']='0'*64
        rejected('private_artifact_byte_seal',lambda:R.load_private(tmp,rec))
        accepted=torch.load(tmp/'count'/'accepted_0000.pt',weights_only=True)
        ok('immutable_accepted_core_identity',accepted['identity']['source_hashes']==before and accepted['state']['kind']=='native' and accepted['trainer_resume'] is False)
        control=FitControl(deadline=time.monotonic()-1)
        rejected('deadline_before_teacher',lambda:R.fit_phase('teacher',fields,panel,cs,gs,control))
        c=FitControl(checkpoint_path=tmp/'absent'/'current.pt')
        try: c.accept(dict(a=torch.ones(1)))
        except FitStopped: pass
        rejected('sticky_IO_failure',lambda:c.check('later'))
        # Supervisor hard-kills a constructed, owned process; no fit/array IO.
        monitor=tmp/'monitor';monitor.mkdir()
        stop=R.supervise([sys.executable,'-c','import time; time.sleep(10)'],monitor,time.monotonic()+.3,2**60,0,sample=lambda pid:0)
        ok('hard_owned_process_deadline_terminal',stop['status']=='HARD_DEADLINE' and stop['returncode']!=0 and stop['terminal'] and not stop['restart'])
        rejected('terminal_no_rerun',lambda:R.supervise([sys.executable,'-c','pass'],monitor,time.monotonic()+1,2**60,0))
        monitor=tmp/'memory_monitor';monitor.mkdir()
        stop=R.supervise([sys.executable,'-c','import time; time.sleep(10)'],monitor,time.monotonic()+1,10,0,sample=lambda pid:11)
        ok('hard_owned_memory_stop',stop['status']=='HARD_RESOURCE_STOP' and stop['returncode']!=0)
    ok('source_unchanged_across_checks',before==R.source_hashes())
    elapsed=time.monotonic()-started;ok('constructed_under120s',elapsed<120)
    result=dict(status='PASS',checks=checks,seconds=elapsed,source_hashes=before,source_unchanged=True,torch_version=str(torch.__version__),CPU_threads=1,
        real_data_reads=0,original14_reads=0,prefix_reads=0,real_fit_calls=0,held_numeric_reads=0,query_predictions=0,scores=0,
        scope='CONSTRUCTED_CURRENT_CONSUMER_ONLY',scientific_goals='BOTH_ACTIVE_UNPROVEN',
        temporary_namespace='work/research_hub_20261016/d406_current_qualification_v041_tmp_*; owned TemporaryDirectory cleaned')
    R.atomic_json(Path(__file__).with_name('d406_current_qualification_v041_result.json'),result)
    print(json.dumps(dict(status=result['status'],checks=len(checks),seconds=elapsed)))
    return result


if __name__=='__main__': run()

