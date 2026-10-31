"""Invented CPU contracts plus authorized ORIGINAL14 read; no real data fit."""
import hashlib
import io
import json
from pathlib import Path
import time
import torch
from work.research_hub_20261016 import d405_full_descriptor_ridge_v040 as R
from work.research_hub_20261016.d405_full_h_v039 import FullHEncoder,FullHConfig,FullHField,TensorRoleProvider,ORIGINAL_PREFIX_IDENTITY,plain_hash
from work.research_hub_20261016.d405_full_h_fit_v039 import FullTrainingField,FullPartitionContract
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14

T=lambda x:torch.tensor(x,dtype=torch.float64)


def raw(name,n,shift):
    i=torch.arange(n*197*768,dtype=torch.float32).reshape(n,197,768)
    roles=dict(local=torch.sin(i*.003+shift)*.2,context=torch.cos(i*.005+shift)*.3,
        weights=1.+torch.arange(n*196,dtype=torch.float64).reshape(n,196)%7,
        geometry=T([[1.,.9]]).repeat(n,1),rgb=torch.arange(n*6,dtype=torch.float64).reshape(n,6)*.01)
    ids=tuple(f'{name}:{j}' for j in range(n))
    recipe=dict(frozen_prefix_identity=ORIGINAL_PREFIX_IDENTITY,fixture='CONSTRUCTED_FULL197_ONLY',layout='CLS_then_14x14')
    return FullHField(name,ids,T([[float(j),float(j%2)] for j in range(n)]),
                      TensorRoleProvider(roles,recipe=recipe,support_ids=ids))


def main():
    torch.set_num_threads(1); started=time.perf_counter(); checks=[]
    def ck(name,condition):
        if not bool(condition): raise AssertionError(name)
        if time.perf_counter()-started>180: raise RuntimeError('constructed CPU 180s cap')
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,RuntimeError):ck(name,True)
        else:raise AssertionError(name)
    X=T([[0.,1.,3.],[1.,2.,1.],[2.,0.,2.],[4.,1.,1.],[3.,2.,2.],[1.,3.,4.]])
    y=T([[0.,2.,3.,2.],[0.,3.,float('nan'),3.],[0.,5.,7.,5.],
         [0.,float('nan'),8.,float('nan')],[0.,1.,9.,1.],[float('nan')]*4])
    mask=torch.isfinite(y); sources=['a','a','a','b','b','b']
    p=R.solve_masked_ridge(X,y,mask,sources,ridge=.6,method='primal',gene_chunk=1)
    d=R.solve_masked_ridge(X,y,mask,sources,ridge=.6,method='dual',gene_chunk=2)
    ck('independent_primal_dual_unequal_source_entries_masks_and_zero_gene',
       torch.allclose(p['beta'],d['beta'],atol=1e-12,rtol=1e-12) and
       torch.allclose(p['intercept'],d['intercept'],atol=1e-12,rtol=1e-12) and
       torch.equal(p['beta'][:,0],torch.zeros(3,dtype=torch.float64)) and float(p['intercept'][0])==0.)
    ck('identical_masks_share_factorization_all_native_H_rows_recorded',p['receipt']['factorizations']==3 and p['receipt']['native_rows']==6 and p['receipt']['observed_entries']==int(mask.sum()))
    # Independent augmented weighted normal equations including unpenalized bias.
    weights=T([1./(2*11)]*3+[1./(2*6)]*3)
    for g in range(4):
        xx=torch.cat((torch.ones(int(mask[:,g].sum()),1,dtype=torch.float64),X[mask[:,g]]),1)
        w=weights[mask[:,g]]; yy=y[mask[:,g],g]
        penalty=torch.diag(T([0.,.15,.15,.15]))
        exact=torch.linalg.solve(xx.T@(w[:,None]*xx)+penalty,xx.T@(w*yy))
        ck('augmented_unpenalized_intercept_exact_gene_'+str(g),torch.allclose(exact,torch.cat((p['intercept'][g:g+1],p['beta'][:,g])),atol=1e-12,rtol=1e-12))
    ck('native_ridge_original_gradient_small',p['receipt']['max_slope_gradient']<1e-12 and p['receipt']['max_intercept_gradient']<1e-12)
    reject('unmeasured_gene_fail_closed',lambda:R.solve_masked_ridge(X,y,mask&torch.tensor([[True,True,False,True]]),sources,ridge=.6))
    reject('zero_ridge_fail_closed',lambda:R.solve_masked_ridge(X,y,mask,sources,ridge=0.))
    # Native intercept solution is exactly constant regardless ridge magnitude.
    const=R.solve_masked_ridge(X,T([[7.,0.]]).repeat(6,1),torch.ones(6,2,dtype=torch.bool),sources,ridge=1000.)
    ck('constant_counts_intercept_not_penalized',torch.allclose(const['intercept'],T([7.,0.]),atol=1e-12,rtol=0) and float(const['beta'].abs().max())<1e-12)
    print('original14_constructed_full197_phase',flush=True)
    original,origin,oreceipt=load_original14()
    ck('authorized_actual_original14_identity',oreceipt['selected_members']==14)
    h1,h2=raw('constructed_A',2,.2),raw('constructed_B',3,.6)
    panel=('zero','signal','partial')
    fields=(FullTrainingField(h1,'a',panel,T([[0.,2.,1.],[0.,4.,float('nan')]]),torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool),{'scope':'invented'}),
            FullTrainingField(h2,'b',panel,T([[0.,5.,3.],[0.,1.,2.],[float('nan')]*3]),torch.tensor([[1,1,1],[1,1,1],[0,0,0]],dtype=torch.bool),{'scope':'invented'}))
    contract=FullPartitionContract(panel,'full197:'+plain_hash(h1.provider.recipe),('a','b'),('held_never_read',),'invented sources')
    cfg=FullHConfig(allow_constructed=True,tail_trainable=False,checkpoint_tail=False,unit_batch=2,device='cpu')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(405);front=FullHEncoder(cfg,original,origin)
    front.fit_normalization(fields)
    before_rng=torch.random.get_rng_state().clone()
    model=R.fit_full_descriptor_ridge(fields,contract,front,ridge=.6,gene_chunk=2)
    ck('full2312_original_descriptor_plus_declared_H_XY',model.beta.shape==(2314,3) and model.receipt['native_rows']==5 and model.receipt['observed_entries']==11 and model.receipt['groups'][0]['method']=='dual')
    ck('saved_original_normalization_exact',torch.equal(model.front.derived_mean,front.derived_mean) and torch.equal(model.front.derived_scale,front.derived_scale))
    # Change random 2312->768 projection dramatically; derived reference ignores it.
    with torch.no_grad(): model.front.projection.weight.fill_(123.)
    new=raw('NEW_query',2,.9)
    pred=model.predict(new); subset=model.predict(new,[new.support_ids[1]])
    ck('H_only_new_input_every_native_node_then_slice',pred.shape==(2,3) and torch.equal(pred[1:2],subset) and bool((pred>=0).all()) and float(pred[:,0].abs().max())==0.)
    ck('actual_full197_tail_traversed',model.front.work['tail_role_rows']>=2*(5+2+2))
    state=model.state(); buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0)
    loaded=R.FullDescriptorRidge.from_state(torch.load(buffer,weights_only=True,map_location='cpu'))
    ck('weights_only_original14_scaler_head_persistence_new_query',torch.equal(loaded.predict(new),pred) and torch.equal(before_rng,torch.random.get_rng_state()))
    ck('saved_state_contains_no_training_counts_or_raw_H',not any(k in state for k in ('counts','observed','fields','local','context','X')))
    # Explicit fail closed when a nominal frozen original tail has been trained.
    with torch.no_grad():next(loaded.front.tail.parameters()).view(-1)[0]+=.01
    reject('nonoriginal_trained_tail_rejected',lambda:loaded.predict(new))
    reject('pooled768_field_facade_rejected',lambda:model.predict(object()))
    paths=[Path(__file__),Path(__file__).with_name('d405_full_descriptor_ridge_v040.py')]
    receipt=dict(schema='d405.full_descriptor_ridge_constructed.v040',status='PASS',checks=checks,count=len(checks),
        elapsed_seconds=time.perf_counter()-started,runtime='CPU float64 head / actual ORIGINAL14 float32 tail',
        original14_receipt=oreceipt,real_prefix_arrays=False,real_RNA=False,held_H=False,real_fits=False,
        scope='constructed full197 adapter/persistence and exact native ridge contracts only',
        prior_attempts=[dict(status='FAILED_CHECK_ASSERTION',phase='constant_intercept',reason='checker demanded bit-exact weighted-mean 7; corrected to 1e-12 floating arithmetic tolerance; solver unchanged'),
                        dict(status='FAILED_INTERFACE_GUARD',phase='original_tail_identity',reason='state_dict includes qualification buffer beyond original14; compare exact named_parameters instead')],
        scientific_status='Both full goals ACTIVE_UNPROVEN; source/reference is not scientific result',
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    Path(__file__).with_name('d405_full_descriptor_ridge_v040_result.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='original14_receipt'},indent=2))


if __name__=='__main__':main()
