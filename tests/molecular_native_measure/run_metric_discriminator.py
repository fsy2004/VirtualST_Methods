"""One same-anchor molecular-metric learning discriminator; no tuning loop."""
import json
from pathlib import Path
import sys
import numpy as np
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures
from virtualst.molecular_native_measure import (
    MolecularBank, Config, fit_measure, fit_recoverable_operator,
    response_pullback_metric, fit_metric_native,
)


def mse(a,b):
    return float(np.mean((a-b)**2))


def main():
    output=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'work/research_hub_20261016/molecular_native_measure/metric_discriminator'
    output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists(): raise FileExistsError('Use fresh retained output directory')
    states=np.array([(u,v,r) for u in (-1.,0.,1.) for v in (-1.,1.) for r in (-.2,.2)])
    u,v,r=states.T
    basal=np.column_stack([2+u,2-u,.6+.2*v+.2*r,1+.15*u*v])
    response=np.column_stack([4+u+2*v,4-u-2*v,2+v+.2*r,2+.8*u*v])
    bank=MolecularBank(np.stack([basal,response]),('basal','response'),tuple(f's{i}' for i in range(12)),tuple(f'g{i}' for i in range(4)),'constructed-12state-decoded-bank')
    prior=np.array([9,3,4,1,12,4,6,2,5,2,3,1],float); prior/=prior.sum()
    def mixtures(t,z):
        logits=np.log(prior)[None]+t[:,None]*u+z[:,None]*v+.4*(t*z)[:,None]*r
        a=np.exp(logits-logits.max(axis=1,keepdims=True)); a/=a.sum(axis=1,keepdims=True)
        return a*np.logaddexp(0.,.5+.2*t-.1*z)[:,None]
    grid=np.array([(t,z) for t in np.linspace(-1.3,1.3,8) for z in np.linspace(-1.2,1.2,8)])
    ref_a=mixtures(grid[:,0],grid[:,1]); ref_w=1+.25*np.cos(grid[:,0])+.15*grid[:,1]; ref_w/=ref_w.sum()
    # Zero residual initialization + zero Adam updates gives the exact reference
    # weighted linear operator through the production API, with persisted state.
    operator_fit=fit_recoverable_operator(bank,ref_a,ref_w,bank.gene_ids,
                                         Config(hidden=3,steps=0,learning_rate=.03,seed=17,ridge=1e-6))
    operator=operator_fit.operator
    train_t=np.linspace(-1.2,1.2,32); train_z=np.sin(np.arange(32)*1.7)
    held_t=np.linspace(-1.1,1.1,23)+.009; held_z=np.cos(np.arange(23)*1.3)*.9
    def features(t,z,prefix):
        return FixedFeatures(np.column_stack([t,z]),('shape','context'),BaseReference('constructed-rich-bank','fixed-two','fixed','native-row'),tuple(f'{prefix}{i}' for i in range(len(t))))
    train,held=features(train_t,train_z,'f'),features(held_t,held_z,'h')
    train_y=mixtures(train_t,train_z)@basal
    held_a=mixtures(held_t,held_z)
    truth_native,truth_response=held_a@basal,held_a@response
    groups=tuple(f'group{i//8}' for i in range(32)); mask=np.ones_like(train_y,bool)
    direct_bank=MolecularBank(np.eye(4)[None],('basal',),tuple(f'd{i}' for i in range(4)),bank.gene_ids,'constructed-direct')
    cfg=Config(hidden=8,steps=250,learning_rate=.03,seed=17,ridge=1e-6)
    anchor=fit_measure(train,train_y,mask,groups,bank.gene_ids,direct_bank,cfg)
    anchor_train=anchor.model.predict(train)
    metric,scale=response_pullback_metric(operator,anchor_train,query='response',kappa=1.)
    diagonal=np.zeros_like(metric)
    diagonal[:,np.arange(4),np.arange(4)]=np.diagonal(metric,axis1=1,axis2=2)
    identity=np.broadcast_to(np.eye(4),metric.shape).copy()
    anchor_native=anchor.model.predict(held)
    anchor_response=operator.predict(anchor_native,'response')
    operator.save(output/'reference_operator.npz')
    anchor.model.save(output/'anchor_native.npz')
    arrays=dict(reference_amplitudes=ref_a,reference_weights=ref_w,bank=bank.values,
                train_y=train_y,anchor_train=anchor_train,full_metric=metric,
                truth_native=truth_native,truth_response=truth_response,
                anchor_native=anchor_native,anchor_response=anchor_response,
                train_features=train.values,held_features=held.values)
    results={}
    for name,arm_metric in [('identity',identity),('diagonal',diagonal),('full_molecular',metric)]:
        fit=fit_metric_native(train,train_y,mask,groups,bank.gene_ids,anchor.model,arm_metric,cfg)
        native=fit.model.predict(held)
        raw_response=operator.predict_raw(native,'response')
        query=operator.predict(native,'response')
        fit.model.save(output/(name+'_native.npz'))
        results[name]=dict(native_mse=mse(native,truth_native),response_mse=mse(query,truth_response),
                           native_gene_mse=np.mean((native-truth_native)**2,axis=0).tolist(),
                           response_gene_mse=np.mean((query-truth_response)**2,axis=0).tolist(),
                           raw_negative_entries=int((raw_response<0).sum()),raw_minimum=float(raw_response.min()),
                           checkpoint_history=fit.history,
                           start_native_raw_risk=fit.history[0]['raw_risk'])
        arrays[name+'_native']=native; arrays[name+'_response']=query; arrays[name+'_raw_response']=raw_response
    report=dict(scope='Constructed H learning under a molecular response metric; not real or causal efficacy',
                hypothesis='Equal-work same-anchor native training with molecular cross-gene sensitivity can improve response prediction beyond identity and diagonal sensitivity weighting; native tradeoffs remain visible.',
                predeclared=dict(reference_rows=64,reference_operator_adam_steps=0,h_train_rows=32,h_new_rows=23,
                                 anchor_steps=250,continuation_arms=3,steps_each=250,total_adam_updates=1000,
                                 hidden=8,seed=17,kappa=1.,metric_scale=scale,
                                 metric='I+JJ^T / mean_trace(JJ^T)/G; evaluated at frozen H-only anchor; reference operator is linear',
                                 optimizer='Adam moments restart equally for all continuations; baseline params/scalers shared',
                                 selection='Each arm minimum scheduled training metric risk; no held target selection'),
                reference=dict(true_basal_response_mse=mse(operator.predict(truth_native,'response'),truth_response),
                               operator_history=operator_fit.history),
                anchor=dict(native_mse=mse(anchor_native,truth_native),response_mse=mse(anchor_response,truth_response),history=anchor.history),
                metric_matrix=metric[0].tolist(),metric_eigenvalues=np.linalg.eigvalsh(metric[0]).tolist(),
                arms=results,
                interpretation='Full versus diagonal isolates cross-gene susceptibility from scalar gene reweighting. Report any native loss or no gain; no seed/cap rescue. All query predictions use only H-native prediction plus frozen reference operator.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(output/'predictions.npz',**arrays)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
