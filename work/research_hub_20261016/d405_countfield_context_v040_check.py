"""Pure CPU64 small fixture only; ORIGINAL14 adapter NOT executed."""
import hashlib,io,json,sys,time,traceback,copy,subprocess
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT)not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from work.research_hub_20261016 import d405_countfield_context_v040 as G
from work.research_hub_20261016 import d405_countfield_whole_v040 as C


def run(result):
    torch.set_num_threads(1);start=time.monotonic();checks=result['checks']
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    fields=[]
    for j,n in enumerate((3,2)):
        x=torch.tensor([[.2,.8,-.3],[.7,-.1,.4],[-.3,.5,.6]][:n],dtype=torch.float64)+j*.1
        pos=torch.tensor([[0.,0.],[1.,0.],[.4,1.]][:n],dtype=torch.float64)
        h=C.CoreH(tuple(f's{j}_{i}'for i in range(n)),pos,x)
        y=torch.tensor([[1.,2.,0.],[3.,1.,2.],[0.,2.,1.]][:n],dtype=torch.float64);mask=torch.ones_like(y,dtype=torch.bool)
        if j==0:mask[-1,1]=False;y[-1,1]=float('nan')
        fields.append(C.CoreCounts(h,'patient'+str(j),y,mask,'assay'+str(j)))
    fields=tuple(fields);panel=('a','b','c')
    ts=C.CountFieldSpec(states=2,teacher_steps=1,teacher_h_steps=1,backtracks=2,native_steps=1)
    gs=G.ContextSpec(width=8,heads=2,query_chunk=2,key_chunk=2,distill_steps=1,native_steps=1,backtracks=3,native_qp_steps=64,gene_block=2)
    bundle=G.prepare_teacher_bundle(fields,panel,spec=ts);frozen=G.digest(bundle)
    original_fit=C.fit_teacher
    def no_refit(*a,**kw):raise AssertionError('second teacher fit forbidden')
    C.fit_teacher=no_refit
    try:
        candidate=C.fit_core(fields,panel,spec=ts,teacher_bundle=bundle)
        out=G.fit_core(fields,panel,teacher_spec=ts,spec=gs,mode='anchored',bundle=bundle)
    finally:C.fit_teacher=original_fit
    ck('actual C and G consume ONE authoritative teacher without refit',candidate['report']['teacher_work']['bundle_identity']==out['report']['teacher_bundle_identity']==bundle['bundle_identity'])
    owned=G.validate_bundle(bundle,fields,panel,ts);owned['cT'].add_(.01)
    ck('authoritative validator returns owned copy assigned by consumers',G.digest(bundle)==frozen and owned['cT'].data_ptr()!=bundle['cT'].data_ptr())
    warm=G.fit_core(fields,panel,teacher_spec=ts,spec=gs,mode='warm_only',bundle=bundle)
    clean=G.fit_core(fields,panel,teacher_spec=ts,spec=gs,mode='clean')
    ck('external teacher bundle physically reused without mutation',G.digest(bundle)==frozen and not out['report']['teacher_prepared_here'])
    ck('same complete frozen teacher identity across enabled variants',out['report']['teacher_bundle_identity']==warm['report']['teacher_bundle_identity']==bundle['bundle_identity'])
    ck('clean native removal shares initialization but excludes teacher ancestry',out['state']['provenance']['initial_clean_identity']==clean['state']['provenance']['initial_clean_identity'] and clean['state']['provenance']['teacher_bundle_identity']is None)
    ck('warm-only offers unrestricted native opportunity',warm['report']['trust']['delta']==float('inf'))
    net=G.ContextNet(3,2,2,gs);support,weights=C.source_weights(fields);trees=bundle['trees']
    loss,channels=G.composite_kl(net,fields,trees,bundle['qY'],support)
    gradient=torch.autograd.grad(channels['node'],net.f.weight,retain_graph=True)[0]
    ck('native simplex f directly receives count-posterior node supervision',float(gradient.abs().max())>0)
    ck('all privileged teacher channels present',set(channels)=={'node','conditional_node','pair','tree'})
    c,certificate=G.refit_native(net,fields,trees,weights,gs)
    # Independent scalar loops reconstruct ORIGINAL masked risk/ridge.
    manual=0.
    with torch.no_grad():
        for field,t in zip(fields,trees):
            p=net(field.h,t,native_only=True)
            for i in range(len(field.h.ids)):
                for gene in range(len(panel)):
                    if field.mask[i,gene]:manual+=weights[field.source]*float((p[i]@c[:,gene]-field.y[i,gene])**2)
        manual+=gs.native_ridge/len(panel)*float(c.square().sum())
    ck('native head objective matches independent source/mask scalar oracle',abs(manual-float(G.native_objective(net,c,fields,trees,weights,gs)))<1e-12)
    ck('native certificate covers every gene and per-output ridge',certificate['outputs']==3 and certificate['effective_ridge']==gs.native_ridge/3)
    eight=G.ContextNet(3,8,2,gs)
    ck('K8 generic simplex and typed pair channels execute',eight(fields[0].h,trees[0])['node'].shape==(3,8) and eight(fields[0].h,trees[0])['pairs'][0].shape[1:]==(8,8))
    default_net=G.ContextNet(2314,8,2,G.ContextSpec())
    result['default_instantiated_parameters']=dict(context_network=sum(p.numel() for p in default_net.parameters()),native_13538=8*13538,total=sum(p.numel() for p in default_net.parameters())+8*13538,
        scope='pure generic constructor parameter count only; no ORIGINAL14 or real descriptors read')
    del default_net
    altered=C.CoreH(fields[0].h.ids,fields[0].h.positions,fields[0].h.x.clone());altered.x[-1,0]+=.8
    with torch.no_grad():a=net(fields[0].h,trees[0],native_only=True);b=net(altered,trees[0],native_only=True)
    ck('query node responds to other full-domain H through context',not torch.equal(a[0],b[0]))
    original_prior,original_posterior=C.prior_field,C.count_posterior
    def trap(*a,**kw):raise AssertionError('teacher inference reached query')
    C.prior_field=C.count_posterior=trap
    try:
        h=fields[0].h;full=out['model'].predict(h);subset=out['model'].predict(h,(h.ids[-1],))
        ck('teacher inference Trap never called by distinct query operator',bool(torch.isfinite(full).all()))
        ck('full-context inference then exact ID slicing',torch.equal(subset,full[-1:]))
        buf=io.BytesIO();torch.save(out['state'],buf);buf.seek(0)
        loaded=G.ContextNative(torch.load(buf,weights_only=True,map_location='cpu'))
        ck('weights-only persistence restores exact H-only predictions',torch.equal(loaded.predict(h),full))
    finally:C.prior_field,C.count_posterior=original_prior,original_posterior
    bad=copy.deepcopy(out['state']);bad['qY']=bundle['qY']
    try:G.ContextNative(bad)
    except ValueError:ck('private teacher targets rejected in query state',True)
    else:raise AssertionError('private data guard')
    changed=list(fields);f=changed[0];y=f.y.clone();y[0,0]+=1;changed[0]=C.CoreCounts(f.h,f.source,y,f.mask,f.assay_id)
    try:G.validate_bundle(bundle,changed,panel,ts)
    except ValueError:ck('observed count change invalidates same-teacher claim',True)
    else:raise AssertionError('bundle identity')
    G.validate_bundle(bundle,fields,panel,__import__('dataclasses').replace(ts,native_kl_delta=float('inf')))
    ck('native-only hyperparameter changes do not alter teacher identity',True)
    invalid=[((replace(fields[0],source='other'),)+fields[1:],panel,ts),
             ((replace(fields[0],mask=~fields[0].mask),)+fields[1:],panel,ts),
             (fields,panel[::-1],ts),(fields,panel,replace(ts,theta_ridge=ts.theta_ridge+.001)),
             ((replace(fields[0],h=C.CoreH(fields[0].h.ids,fields[0].h.positions+1,fields[0].h.x)),)+fields[1:],panel,ts)]
    for index,(ff,pp,ss) in enumerate(invalid):
        try:G.fit_core(ff,pp,teacher_spec=ss,spec=gs,mode='unconstrained',bundle=bundle)
        except ValueError:ck('identity mismatch rejected before contextual fit '+str(index),True)
        else:raise AssertionError('wrong shared teacher identity')
    from work.research_hub_20261016.d405_fit_only_qualification_v039 import host_memory
    peak=host_memory()['peak_RSS_bytes'];ck('pure fixture process stays below .8GiB',peak<=.8*1024**3)
    result.update(elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak,parameters=out['report']['parameters'],report=out['report'],adapter_executed=False)


def adapter_check(result):
    """ONE authorized combined C/G ORIGINAL14 n2+n3/G3/K3 interface seam."""
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016 import d405_full_h_fit_v039 as F
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_full_h_v039_check import raw_field
    from work.research_hub_20261016.d405_fit_only_qualification_v039 import host_memory
    torch.set_num_threads(1);started=time.monotonic()
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        result['checks'].append(name)
        if time.monotonic()-started>180:raise TimeoutError('combined adapter180s')
    fields=[];panel=('a','b','c')
    for j,n in enumerate((2,3)):
        h=raw_field('context_shared_adapter_'+str(j),n,.3+j)
        y=torch.tensor([[1.,2.,0.],[3.,1.,2.],[0.,2.,1.]][:n],dtype=torch.float64);mask=torch.ones_like(y,dtype=torch.bool)
        if j==1:mask[-1,1]=False;y[-1,1]=float('nan')
        fields.append(F.FullTrainingField(h,'invented_patient'+str(j),panel,y,mask,dict(scope='constructed adapter only')))
    fields=tuple(fields);contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),tuple(f.source_id for f in fields),('excluded_invented',),'constructed groups')
    original,origin,receipt=load_original14()
    shared=F.make_shared_front(fields,contract,original,origin,config=H.FullHConfig(representation=3,unit_batch=2,checkpoint_tail=False,tail_trainable=False,allow_constructed=True,device='cpu'),seed=405)
    front=shared['front'];before=G.digest(front.state_dict());norm=(G.digest(front.derived_mean),G.digest(front.derived_scale))
    with torch.no_grad():converted=tuple(C.CoreCounts(C.CoreH(f.h.support_ids,f.h.positions,_features(front,f.h,'whole_field_relative_xy')),f.source_id,f.counts,f.observed,f.h.field_id) for f in fields)
    ts=C.CountFieldSpec(states=3,teacher_steps=1,teacher_h_steps=1,backtracks=3,native_steps=1,native_qp_steps=512,native_kl_delta=float('inf'))
    gs=G.ContextSpec(width=8,heads=2,query_chunk=2,key_chunk=2,distill_steps=1,native_steps=1,backtracks=3,native_qp_steps=512,gene_block=2)
    bundle=C.prepare_teacher_bundle(converted,panel,spec=ts);identity=bundle['bundle_identity'];untouched=G.digest(bundle)
    prior_fit=C.fit_teacher
    def trap_fit(*a,**kw):raise AssertionError('adapter consumer refit shared teacher')
    C.fit_teacher=trap_fit
    try:
        candidate=C.fit_full_countfield(fields,contract,front,spec=ts,teacher_bundle=bundle)
        generic=G.fit_full_context(fields,contract,front,teacher_spec=ts,spec=gs,mode='unconstrained',bundle=bundle)
    finally:C.fit_teacher=prior_fit
    ck('actual full197 C/G consumers share exact ONE teacher identity',candidate['report']['teacher_work']['bundle_identity']==generic['report']['teacher_bundle_identity']==identity)
    ck('both native consumers leave caller bundle unchanged',G.digest(bundle)==untouched)
    ck('original tail and source scalers unmodified',G.digest(front.state_dict())==before and norm==(G.digest(front.derived_mean),G.digest(front.derived_scale)))
    ck('actual descriptors are complete frozen2314',all(f.h.x.shape[1]==2314 for f in converted))
    ck('generic native certificate adequate on named small conditional solve',generic['report']['native']['certificate']['normalized_sum']<1e-5 and generic['report']['native']['certificate']['worst_output']<1e-4)
    ck('candidate certificate covers allG',candidate['report']['native']['certificate']['outputs']==3)
    ck('native f receives actual count-node teaching gradient',generic['report']['distill'][0]['gradient_norm']>0)
    ck('deployed states contain no private RNA/teacher arrays',not any(k in generic['state'] for k in ('qY','pT0','theta','cT','teacher_bundle','counts','mask')))
    query=raw_field('context_shared_unseen_H',2,4.)
    old_prior,old_post=C.prior_field,C.count_posterior
    def trap_query(*a,**kw):raise AssertionError('teacher inference at generic query')
    C.prior_field=C.count_posterior=trap_query
    try:
        prediction=generic['model'].predict(query);sliced=generic['model'].predict(query,(query.support_ids[-1],))
        ck('actual FullH generic query independent of teacher inference',torch.isfinite(prediction).all())
        ck('actual full-domain context before ID slicing',torch.equal(sliced,prediction[-1:]))
    finally:C.prior_field,C.count_posterior=old_prior,old_post
    wire=io.BytesIO();torch.save(dict(candidate=candidate['state'],generic=generic['state']),wire)
    code="""import io,sys,json,torch
torch.set_num_threads(1)
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d405_countfield_context_v040 as G
from work.research_hub_20261016.d405_full_h_v039_check import raw_field
s=torch.load(io.BytesIO(sys.stdin.buffer.read()),map_location='cpu',weights_only=True)
h=raw_field('context_shared_unseen_H',2,4.)
c=C.CountFieldNative(s['candidate']).predict(h)
def trap(*a,**kw):raise RuntimeError('teacher query')
C.prior_field=C.count_posterior=trap
m=G.ContextNative(s['generic']);g=m.predict(h);sub=m.predict(h,(h.support_ids[-1],))
print(json.dumps(dict(candidate=c.tolist(),generic=g.tolist(),subset=sub.tolist())))
"""
    child=subprocess.run([sys.executable,'-c',code],input=wire.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT,timeout=max(1,180-(time.monotonic()-started)))
    if child.returncode:raise RuntimeError(child.stderr.decode(errors='replace')[-1800:])
    decoded=json.loads(child.stdout)
    ck('fresh-process weights-only generic unseen-H equality',torch.equal(torch.tensor(decoded['generic'],dtype=torch.float64),prediction))
    ck('fresh-process weights-only candidate unseen-H equality',torch.equal(torch.tensor(decoded['candidate'],dtype=torch.float64),candidate['model'].predict(query)))
    ck('fresh-process subset remains full-context slice',torch.equal(torch.tensor(decoded['subset'],dtype=torch.float64),prediction[-1:]))
    result.update(adapter_executed=True,shared_bundle_identity=identity,producer_sha=C.producer_sha(),
        original14_receipt=receipt,elapsed_seconds=time.monotonic()-started,peak_RSS_bytes=host_memory()['peak_RSS_bytes'],serialized_bytes=wire.getbuffer().nbytes,
        C_teacher_work=candidate['report']['teacher_work'],G_report=generic['report'],scope='ONE constructed ORIGINAL14/full197/frozen2314 n2+n3/G3/K3 combined C/G seam; no real data or scientific gain')


if __name__=='__main__':
    base=Path(__file__).parent;names=('d405_countfield_context_v040.py','d405_countfield_context_v040_check.py','d405_countfield_whole_v040.py')
    adapter='--adapter'in sys.argv
    if adapter:names=names+('d405_full_h_v039.py','d405_full_h_fit_v039.py','d405_full_descriptor_ridge_v040.py','d405_full_h_original14_v039.py','d405_full_h_v039_check.py')
    pins={n:hashlib.sha256((base/n).read_bytes()).hexdigest()for n in names}
    result=dict(status='RUNNING',checks=[],source_pins=pins,scope='PURE_CPU64_ONLY; no originalweights/prefix/data arrays; no scientific gain',scientific_goals='ACTIVE_UNPROVEN')
    try:
        (adapter_check if adapter else run)(result);result['status']='PASS_SHARED_TEACHER_ACTUAL_ADAPTER_ONLY' if adapter else 'PASS_PURE_CONTEXT_OPERATION_ONLY'
    except BaseException as exc:result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    result['source_bytes_unchanged']=all(hashlib.sha256((base/n).read_bytes()).hexdigest()==s for n,s in pins.items())
    path=base/'d405_countfield_context_v040_result.json'
    if path.exists():
        previous=json.loads(path.read_text());result['prior_attempts']=previous.get('prior_attempts',[])+[{k:previous[k]for k in ('status','error','source_pins')if k in previous}]
        if adapter and previous.get('status')=='PASS_PURE_CONTEXT_OPERATION_ONLY' and previous.get('source_pins',{}).get('d405_countfield_context_v040_check.py')==pins['d405_countfield_context_v040_check.py']:
            result['same_source_pure_evidence']={k:previous[k]for k in ('status','checks','elapsed_seconds','peak_RSS_bytes','source_pins','default_instantiated_parameters')}
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if result['status'].startswith('FAILED'):raise SystemExit(1)
