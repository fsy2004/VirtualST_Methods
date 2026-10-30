"""Frozen, single tiny deterministic SOURCE check; no scientific inference.

Only invented integers/features, CPU one thread, 60s computation deadline.
First execution is final for this script version: fail immediately, retain receipt.
"""
import ast
import copy
from dataclasses import replace
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PINS = {
    'd405_joint_teacher_model.py': 'f947af59a5ab48c4c875a31aa516f285d522a35843e8a31a271b534ef98b3a67',
    'd405_joint_teacher_fit.py': 'f98e948321bd6752a6892228d0f16461445a67044eaa287aee7b3911dd50c57b',
}
RESULT = HERE / 'd405_joint_teacher_check_result.json'
MD = HERE / 'd405_joint_teacher_check_result.md'
ARTIFACT = HERE / 'd405_joint_teacher_check_synthetic_predictor.pt'
LEDGER = HERE / 'd405_joint_teacher_check_attempts.json'
checks = []
started = time.perf_counter()
compute_started = None
phase = 'static'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, condition, detail=None):
    if compute_started is not None and time.perf_counter()-compute_started > 60:
        raise RuntimeError('frozen 60-second computation cap exceeded')
    if not bool(condition):
        raise AssertionError(name + ': ' + str(detail))
    checks.append({'name': name, 'status': 'PASS', 'detail': detail})


def close(a, b, atol=1e-10, rtol=1e-10):
    return bool(torch.allclose(a, b, atol=atol, rtol=rtol))


def reject(name, fn):
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        check(name, True)
    else:
        check(name, False, 'invalid input accepted')


def hfield(name, n, offset=0):
    # Entire deterministic descriptor payload is invented, never pretrained.
    ix = torch.arange(n*768, dtype=torch.float32).reshape(n, 768)
    x = torch.sin(ix*.017+offset)*.4 + torch.cos(ix*.003)*.1
    ids = tuple(f's{j:02d}' for j in range(n))
    # Deliberate exact distance ties test support-ID secondary ordering.
    p = torch.zeros((n, 2), dtype=torch.float64)
    return M.HField(name, ids, x, p, 'invented-768-v1', 'a'*64)


def fixture():
    panel = ('g0', 'g1', 'g2')
    fields = []
    for name, n, source, offset in [('A19',19,'inventedA',0), ('A3',3,'inventedA',1), ('B7',7,'inventedB',2)]:
        h = hfield(name,n,offset)
        # A19 has two missing support rows; order genes and rows independently.
        rows = list(range(n-2 if name=='A19' else n))[::-1]
        cp = ('g2','g0','g1')
        y = torch.tensor([[(i+2*j+offset)%6 for j in (2,0,1)] for i in rows],dtype=torch.float64)
        mask = torch.ones_like(y,dtype=torch.bool)
        if name=='A19':
            mask[:,0] = False
            y[:,0] = float('nan')
        if name=='B7':
            mask[::2,2] = False
            y[::2,2] = float('nan')
        fields.append(M.TrainingField.align_counts(h,source,panel,[h.support_ids[i] for i in rows],cp,y,mask))
    return fields


def dense_gate(model,h):
    e = model.encoder
    x = e.projection(model.scaler.apply(h))
    pos, nb = M.relative_positions(h), M.neighborhood(h,e.config)
    for block in e.blocks:
        x = block(x,pos,nb)
    z = e.cross_norm(x)
    q = e.cross_q(z).reshape(len(x),4,16)
    k,v = e.cross_kv(z).chunk(2,-1)
    k,v = k.reshape(len(x),4,16),v.reshape(len(x),4,16)
    # Independent dense full-field formula; no streaming maximum recurrence.
    weights = torch.softmax(torch.einsum('qhd,khd->qhk',q,k)/4.,dim=-1)
    mixed = x + e.cross_out(torch.einsum('qhk,khd->qhd',weights,v).reshape(len(x),64))
    return torch.log_softmax(e.gate(mixed).to(torch.float64),-1)


def literal_joint(p,t,f):
    # Deliberately scalar math.lgamma NB evaluator, independent of tensor NB.
    d=t.sources.index(f.source_id)
    rho_logits=(t.base_rho+t.delta_rho[d]).detach().tolist()
    means=(t.base_log_mean+t.delta_log_mean[d]).detach().tolist()
    shapes=(t.base_log_shape+t.delta_log_shape[d]).detach().tolist()
    gate=p.gate_logprob(f.h).detach().tolist()
    out=[]
    for i in range(len(f.counts)):
        coarse=[]
        for k in range(p.config.K):
            z=sum(math.exp(v-max(rho_logits[k])) for v in rho_logits[k])
            fine=[]
            for l in range(p.config.L):
                v=gate[i][k]+rho_logits[k][l]-max(rho_logits[k])-math.log(z)
                for g in range(3):
                    if not bool(f.observed[i,g]):
                        continue
                    y=float(f.counts[i,g]); mu=math.exp(min(math.log(p.config.mean_upper),max(math.log(p.config.mean_lower),means[k][l][g])))
                    s=math.exp(min(math.log(p.config.shape_upper),max(math.log(p.config.shape_lower),shapes[k][l][g])))
                    v += math.lgamma(y+s)-math.lgamma(s)-math.lgamma(y+1)+s*math.log(s/(s+mu))+y*math.log(mu/(s+mu))
                fine.append(v)
            coarse.append(fine)
        out.append(coarse)
    return torch.tensor(out,dtype=torch.float64)


def literal_objective(p,t,fields,spec):
    sources=sorted(set(f.source_id for f in fields))
    risk=0.; nll=0.
    for source in sources:
        fs=[f for f in fields if f.source_id==source]
        entries=sum(int(f.observed.sum()) for f in fs); nodes=sum(len(f.counts) for f in fs)
        for f in fs:
            pred=p(f.h).detach()
            risk+=sum((float(pred[i,g])-float(f.counts[i,g]))**2 for i in range(len(f.counts)) for g in range(3) if bool(f.observed[i,g]))/len(sources)/entries
            j=literal_joint(p,t,f).flatten(1)
            for row in j.tolist():
                mx=max(row); nll-=(mx+math.log(sum(math.exp(v-mx) for v in row)))/len(sources)/nodes
    pp=spec.predictor_penalty*sum(float((v.detach().double()**2).sum()) for v in p.parameters())
    cp=0.
    for name,v in t.named_parameters():
        cp+=(spec.template_penalty if name.startswith('base_') else spec.private_penalty)*float((v.detach()**2).mean())
    return risk+spec.alpha*nll+pp+cp, risk, nll


def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state['predictor_tensors'].items()):
        h.update(k.encode()); h.update(v.numpy().tobytes())
    h.update(state['scaler_mean'].numpy().tobytes()); h.update(state['scaler_scale'].numpy().tobytes())
    return h.hexdigest()


def main():
    global torch,M,F,compute_started,phase
    for file,pin in PINS.items():
        check('source pin '+file,sha(HERE/file)==pin)
        tree=ast.parse((HERE/file).read_text(encoding='utf-8'))
        check('AST '+file,isinstance(tree,ast.Module))
    phase='canonical imports'
    import torch as imported_torch
    torch=imported_torch
    torch.set_num_threads(1)
    M=importlib.import_module('work.research_hub_20261016.d405_joint_teacher_model')
    F=importlib.import_module('work.research_hub_20261016.d405_joint_teacher_fit')
    compute_started=time.perf_counter()
    if '--reload' in sys.argv:
        # Restricted tensor/plain-data loading; synthetic count-free artifact only.
        state=torch.load(ARTIFACT,weights_only=True,map_location='cpu')
        out=M.predict_from_state(state,hfield('NEW-unseen',20,5),('s19','s00'))
        print(json.dumps({'values':out.tolist(),'dtype':str(out.dtype),'shape':list(out.shape)}))
        return
    phase='frozen constructed source check'
    fields=fixture(); h=fields[0].h
    check('keyed join all19 H nodes / two missing rows',len(fields[0].counts)==19 and not fields[0].observed[-2:].any() and torch.isnan(fields[0].counts[-2:]).all())
    check('permuted rows+genes observed zero retained',fields[0].counts[0,0]==0 and fields[0].observed[0,0] and fields[0].counts[1,1]==3 and not fields[0].observed[:,2].any())
    cfg=M.ModelConfig(K=2,L=2,geometry_chunk=5,query_chunk=5,key_chunk=7)
    spec=F.FitSpec(initializer_steps=1,outer_steps=1,inner_steps=1,backtracks=3,nnls_sweeps=3,maximum_probes=6)
    contract=F.PartitionContract(('g0','g1','g2'),'invented-768-v1',('inventedA','inventedB'),('invented-excluded',),'constructed invented groups only')
    contract.validate(fields)
    scaler=M.FeatureScaler.fit(fields)
    aa=torch.cat([f.h.features.double() for f in fields if f.source_id=='inventedA'])
    bb=fields[2].h.features.double()
    mean=(aa.mean(0)+bb.mean(0))/2
    scale=(((aa.square().mean(0)+bb.square().mean(0))/2-mean.square()).clamp_min(1e-10)).sqrt()
    check('independent source-equal scaler all H',close(scaler.mean,mean.float(),1e-7,1e-6) and close(scaler.scale,scale.float(),1e-7,1e-6))
    torch.manual_seed(405)
    p=M.NativePredictor(cfg,contract.panel,scaler)
    with torch.no_grad():
        p.A.copy_(torch.tensor([[1.,4.],[2.,1.],[.5,3.]],dtype=torch.float64))
    nb=M.neighborhood(h,cfg)
    expected=torch.tensor([[i]+[j for j in range(19) if j!=i][:16] for i in range(19)])
    check('actual 16 other neighbors+self, deterministic ties',torch.equal(nb,expected))
    e=p.encoder
    check('actual full specified architecture',len(e.blocks)==2 and e.projection.weight.shape==(64,768) and all(b.heads==4 and b.depth==16 and b.ff[0].out_features==128 for b in e.blocks))
    stream=p.gate_logprob(h); dense=dense_gate(p,h)
    check('dense all-key attention vs streaming value',close(stream,dense,2e-6,2e-6),float((stream-dense).abs().max()))
    weights=torch.arange(38,dtype=torch.float64).reshape(19,2)/37
    params=list(e.parameters())
    gs=torch.autograd.grad((stream*weights).sum(),params)
    gd=torch.autograd.grad((dense*weights).sum(),params)
    check('dense all-key attention vs streaming gradients',all(close(a,b,3e-5,3e-4) for a,b in zip(gs,gd)),max(float((a-b).abs().max()) for a,b in zip(gs,gd)))
    check('float32 H, float64 native and nonzero gradient paths',all(v.dtype==torch.float32 for v in params) and p.A.dtype==torch.float64 and stream.dtype==torch.float64 and float(gs[0].abs().sum())>0)
    full=p(h); ids=('s18','s00','s09')
    check('query subset and reordered batches preserve full H context',close(p(h,ids),full[[18,0,9]],2e-6,2e-6) and close(torch.cat([p(h,(s,)) for s in ids]),full[[18,0,9]],2e-6,2e-6))
    perm=torch.arange(18,-1,-1)
    hp=replace(h,support_ids=tuple(h.support_ids[i] for i in perm),features=h.features[perm],positions=h.positions[perm])
    check('support permutation preserves keyed prediction',close(p(hp,ids),full[[18,0,9]],3e-6,3e-6))
    newh=hfield('NEW-unseen',20,5); newfull=p(newh)
    check('new full H batching invariant',close(p(newh,('s19','s00')),newfull[[19,0]],2e-6,2e-6))
    # Store only a manually authored/random untrained predictor, never fitted weights.
    state=M.prediction_state(p,[{'kind':'synthetic untrained manually authored fixture'}])
    check('predictor export excludes teacher/counts/RNA/train state',set(state)=={'schema','config','panel','feature_identity','scaler_mean','scaler_scale','scaler_fitting_field_ids','fitting_feature_identities','predictor_tensors'} and not any('teacher' in k or 'count' in k for k in state['predictor_tensors']))
    torch.save(state,ARTIFACT)
    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--reload'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    check('fresh process predictor-only reload',child.returncode==0,child.stderr)
    reload=json.loads(child.stdout.strip().splitlines()[-1])
    reloaded=torch.tensor(reload['values'],dtype=torch.float64)
    parent_same=p(newh,('s19','s00')).detach()
    persistence_diff=float((reloaded-parent_same).abs().max())
    batching_diff=float((reloaded-newfull[[19,0]].detach()).abs().max())
    reload_detail={'same_shape_max_abs_diff':persistence_diff,'full20_vs_query2_max_abs_diff':batching_diff,'child_dtype':reload['dtype'],'parent_dtype':str(parent_same.dtype),'CPU_threads':torch.get_num_threads(),'query_chunk':cfg.query_chunk,'key_chunk':cfg.key_chunk,'strict_persistence_atol_rtol':1e-12,'frozen_batch_atol_rtol':2e-6}
    check('fresh process new H same2-query exact persistence',close(reloaded,parent_same,1e-12,1e-12) and reload['dtype']=='torch.float64',reload_detail)
    check('fresh2 query vs full20 subset float32 batching tolerance',close(reloaded,newfull[[19,0]].detach(),2e-6,2e-6),reload_detail)
    for what in ('dtype','bounds','identity','trainingkey'):
        bad=copy.deepcopy(state)
        if what=='dtype': bad['predictor_tensors']['A']=bad['predictor_tensors']['A'].float()
        if what=='bounds': bad['predictor_tensors']['A'][0,0]=-1
        if what=='identity': bad['feature_identity']='wrong-recipe'
        if what=='trainingkey': bad['teacher']={}
        reject('reject stored '+what,lambda:M.predict_from_state(bad,newh))
    teacher=F.seed_count_teacher(p,fields,spec)
    post=F.exact_posteriors(p,teacher,fields)
    for f in fields:
        j=literal_joint(p,teacher,f)
        actual=teacher.logjoint(p.gate_logprob(f.h),f)
        posterior=torch.softmax(j.flatten(1),-1).reshape_as(j)
        check('independent scalar lgamma joint/posterior '+f.h.field_id,close(j,actual,2e-10,2e-10) and close(post[f.h.field_id],posterior,2e-10,2e-10) and not post[f.h.field_id].requires_grad)
    literal,risk,nll=literal_objective(p,teacher,fields,spec)
    check('independent observed-entry/source and vector/source objective',abs(float(F.count_composite(p,teacher,fields,spec))-literal)<1e-9 and abs(float(F.native_risk(p,fields))-risk)<1e-10)
    rho,mu,_=teacher.source_parameters('inventedA')
    teachermean=(p.gate_logprob(h).exp()[:,:,None,None]*rho.exp()[None,:,:,None]*mu[None]).sum((1,2))
    check('native expectation is separate A f, differs teacher mean',close(p(h),p.gate_logprob(h).exp()@p.A.T) and not close(p(h),teachermean,1e-4,1e-4))
    loss=F.count_composite(p,teacher,fields,spec)
    ga,gt=torch.autograd.grad(loss,[p.A,teacher.base_log_mean])
    check('native A and private-count gradients nonzero float64',ga.dtype==torch.float64 and gt.dtype==torch.float64 and ga.abs().sum()>0 and gt.abs().sum()>0)
    frozen_digest={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in post.items()}
    obj=lambda:F.count_composite(p,teacher,fields,spec,post)
    before=literal_objective(p,teacher,fields,spec)[0]
    def project(): p.project_(); teacher.project_()
    step=F.finite_gradient_step(list(p.parameters())+list(teacher.parameters()),obj,project,spec)
    nnls=F.update_A_nnls(p,fields,spec,obj)
    after=literal_objective(p,teacher,fields,spec)[0]
    check('full R+alpha NLL+penalty one GEM monotonic independent evaluator',after<=before+1e-9,{'before':before,'after':after,'gradient_step':step,'head':nnls})
    check('count posterior remains frozen',all(hashlib.sha256(v.numpy().tobytes()).hexdigest()==frozen_digest[k] for k,v in post.items()))
    # Independent fixed-f gradient/KKT residual; finite3 sweeps are NOT convergence.
    head=F.update_A_nnls(p,fields,spec,lambda:F.native_risk(p,fields)+F.predictor_penalty(p,spec))
    grad=2*spec.predictor_penalty*p.A.detach().clone()
    for source in ('inventedA','inventedB'):
        fs=[f for f in fields if f.source_id==source]; count=sum(int(f.observed.sum()) for f in fs)
        for f in fs:
            gate=p.gate_logprob(f.h).exp().detach()
            for g in range(3):
                ix=f.observed[:,g]
                grad[g]+=2*(gate[ix].T@(gate[ix]@p.A[g].detach()-f.counts[ix,g]))/(2*count)
    residual=float((p.A.detach()-(p.A.detach()-grad).clamp(0,cfg.A_upper)).abs().max())
    check('fixed-f NNLS independent gradient/KKT report',abs(residual-head['max_projected_gradient_residual_proposal'])<1e-9,{'independent_residual':residual,'receipt':head})
    const=F.pure_gene_mean_state(fields,contract,cfg)
    means=[]
    for g in range(3):
        num=den=0.
        for source in ('inventedA','inventedB'):
            fs=[f for f in fields if f.source_id==source]; ent=sum(int(f.observed.sum()) for f in fs)
            for f in fs:
                for i in range(len(f.counts)):
                    if f.observed[i,g]: num+=float(f.counts[i,g])/ent; den+=1/ent
        means.append(num/den)
    check('exact risk-optimal constant with unequal gene masks',close(const['predictor_tensors']['A'],torch.tensor(means,dtype=torch.float64)[:,None].expand(3,2),1e-12,1e-12))
    warm=F.make_warm_start(fields,contract,cfg,spec)
    digest=state_digest(warm['predictor']); restorations=[]
    original_restore=F._restore_warm
    def audited_restore(w,fs,c):
        model=original_restore(w,fs,c)
        restorations.append(state_digest(M.prediction_state(model,[])))
        return model
    F._restore_warm=audited_restore
    native=F.fit_native_only(fields,contract,warm,spec)
    pgf=F.fit_identity_pgf_control(fields,contract,warm,spec)
    joint=F.fit_joint_teacher(fields,contract,warm,spec)
    zero=F.fit_joint_teacher(fields,contract,warm,replace(spec,alpha=0))
    F._restore_warm=original_restore
    check('same warm actual native/PGF/joint/alpha0 API restore hashes',restorations==[digest]*4 and state_digest(warm['predictor'])==digest,{'warm_hash':digest,'actual_restore_hashes':restorations})
    check('alpha0 routes native exactly',zero['training']['kind']=='same_H_native_only' and state_digest(zero['predictor'])==state_digest(native['predictor']))
    pi=M.predictor_from_state(warm['predictor']); ti=F.seed_count_teacher(pi,fields,spec)
    po=M.predictor_from_state(joint['predictor']); to=M.PrivateCountTeacher(cfg,3,joint['training']['private_state']['source_map'])
    to.load_state_dict(joint['training']['private_state']['count_teacher_tensors'])
    ji=literal_objective(pi,ti,fields,spec)[0]; jo=literal_objective(po,to,fields,spec)[0]
    receipt=joint['training']['trace'][0]
    check('actual API GEM independent full composite and receipt',jo<=ji+1e-9 and abs(ji-receipt['actual_observed_composite_before'])<1e-8 and abs(jo-receipt['actual_observed_composite_after'])<1e-8,{'before':ji,'after':jo,'receipt':receipt})
    for kind in ('H','coordinates','counts'):
        altered=copy.deepcopy(fields)
        if kind=='H': altered[0].h.features[0,0]+=.125
        elif kind=='coordinates': altered[0].h.positions[0,0]+=.125
        else: altered[0].counts[0,0]+=1
        reject('warm rejects actual '+kind+' mutation with same claimed SHA',lambda:F._restore_warm(warm,altered,contract))
    for file,pin in PINS.items(): check('unchanged final source pin '+file,sha(HERE/file)==pin)


if __name__=='__main__':
    if '--reload' in sys.argv:
        main()
    else:
        try:
            main(); status='PASS_FROZEN_CONSTRUCTED_SOURCE_CHECK_ONLY'; error=None
        except BaseException:
            status='FAIL_STOPPED_NO_REPAIR_OR_RERUN'; error=traceback.format_exc()
        result={'schema':'d405.joint_teacher.independent_source_check.v1','status':status,'phase':phase,
                'script_sha256':sha(Path(__file__)),'source_pins':PINS,'source_after':{k:sha(HERE/k) for k in PINS},
                'settings':{'invented_fields':'A19+A3/source inventedA; B7/source inventedB','G':3,'feature_dim':768,'K':2,'L':2,'seed':405,'CPU_threads':1,'initializer_steps':1,'outer_steps_per_API':1,'inner_steps':1,'backtracks':3,'nnls_sweeps':3,'query_chunk':5,'key_chunk':7,'geometry_chunk':5,'compute_cap_seconds':60,'scientific_benefit_measured':False},
                'checks':checks,'error':error,'wall_seconds':time.perf_counter()-started,
                'compute_seconds':None if compute_started is None else time.perf_counter()-compute_started,
                'limits':['Only named deterministic synthetic wiring properties; no real arrays or learned checkpoints','No scientific adequacy, convergence, novelty, resource admission or improvement claim','Useful H-only prediction and >=20 percent REAL grouped gain remain UNPROVEN'],
                'synthetic_artifact':str(ARTIFACT) if ARTIFACT.exists() else None}
        RESULT.write_text(json.dumps(result,indent=2),encoding='utf-8')
        ledger=json.loads(LEDGER.read_text(encoding='utf-8-sig'))
        ledger['attempts'].append(result)
        LEDGER.write_text(json.dumps(ledger,indent=2),encoding='utf-8')
        MD.write_text('# D405 independent frozen source check\n\n'+status+'\n\n'+str(len(checks))+' named checks passed.\n\n'+('\n'.join('- '+x['name'] for x in checks))+'\n\n'+(error or '')+'\n\nUseful H-only prediction and >=20% REAL gain remain UNPROVEN. Full scientific fitting/convergence/resource admission were not tested.\n',encoding='utf-8')
        print(json.dumps({'status':status,'passed_checks':len(checks),'error':error,'compute_seconds':result['compute_seconds']}))
        sys.exit(0 if error is None else 1)
