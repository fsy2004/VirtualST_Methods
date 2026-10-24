"""One three-fit native-mixture recovery discriminator, fixed before execution."""
import json
from pathlib import Path
import sys
import numpy as np
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures
from virtualst.molecular_native_measure import (
    MolecularBank, Config, fit_measure, fit_recoverable_operator, RecoveredModel,
    regulatory_response_bank,
)


def mse(a, b):
    return float(np.mean((a-b)**2))


def main():
    root = Path(__file__).resolve().parents[2]
    output = Path(sys.argv[1]) if len(sys.argv)>1 else root/'work/research_hub_20261016/molecular_native_measure/recoverable_discriminator'
    output.mkdir(parents=True, exist_ok=True)
    if (output/'result.json').exists():
        raise FileExistsError('Use a fresh output directory; previous evidence is retained')
    states = np.array([(u, v, r) for u in (-1., 0., 1.) for v in (-1., 1.) for r in (-.2, .2)])
    u, v, r = states.T
    basal = np.column_stack([2+u, 2-u, .6+.2*v+.2*r, 1+.15*u*v])
    response = np.column_stack([4+u+2*v, 4-u-2*v, 2+v+.2*r, 2+.8*u*v])
    bank = MolecularBank(np.stack([basal,response]), ('basal','response'),
                         tuple(f's{i}' for i in range(12)), tuple(f'g{i}' for i in range(4)),
                         'constructed-12state-decoded-bank')
    prior = np.array([9,3,4,1,12,4,6,2,5,2,3,1],float); prior/=prior.sum()
    def mixtures(t,z):
        logits=np.log(prior)[None]+t[:,None]*u+z[:,None]*v+.4*(t*z)[:,None]*r
        normalized=np.exp(logits-logits.max(axis=1,keepdims=True))
        normalized/=normalized.sum(axis=1,keepdims=True)
        mass=np.logaddexp(0., .5+.2*t-.1*z)
        return normalized*mass[:,None]
    grid=np.array([(t,z) for t in np.linspace(-1.3,1.3,8) for z in np.linspace(-1.2,1.2,8)])
    reference_a=mixtures(grid[:,0],grid[:,1])
    reference_w=1+.25*np.cos(grid[:,0])+.15*grid[:,1]
    reference_w/=reference_w.sum()
    # Matched row/work budget but deliberately different support: pure-state
    # response learning is a transfer control, not identically distributed data.
    pure_a=np.zeros((64,12))
    pure_a[np.arange(64),np.arange(64)%12]=np.logaddexp(0., .5+.2*grid[:,0]-.1*grid[:,1])
    operator_cfg=Config(hidden=3,steps=250,learning_rate=.03,seed=17,ridge=1e-6)
    mixture_fit=fit_recoverable_operator(bank,reference_a,reference_w,bank.gene_ids,operator_cfg)
    pure_fit=fit_recoverable_operator(bank,pure_a,reference_w,bank.gene_ids,operator_cfg)
    train_t=np.linspace(-1.2,1.2,32); train_z=np.sin(np.arange(32)*1.7)
    held_t=np.linspace(-1.1,1.1,23)+.009; held_z=np.cos(np.arange(23)*1.3)*.9
    def features(t,z,prefix):
        return FixedFeatures(np.column_stack([t,z]),('shape','context'),
                             BaseReference('constructed-rich-bank','fixed-two','fixed','native-row'),
                             tuple(f'{prefix}{i}' for i in range(len(t))))
    train,held=features(train_t,train_z,'f'),features(held_t,held_z,'h')
    targets=mixtures(train_t,train_z)@basal
    truth_a=mixtures(held_t,held_z)
    truth_basal,truth_response=truth_a@basal,truth_a@response
    direct_bank=MolecularBank(np.eye(4)[None],('basal',),tuple(f'd{i}' for i in range(4)),bank.gene_ids,'constructed-direct')
    direct_cfg=Config(hidden=8,steps=250,learning_rate=.03,seed=17,ridge=1e-6)
    direct=fit_measure(train,targets,np.ones_like(targets,bool),tuple(f'group{i//8}' for i in range(32)),bank.gene_ids,direct_bank,direct_cfg)
    predicted_basal=direct.model.predict(held)
    linear=mixture_fit.operator.projection[1]
    linear_true=np.maximum(0.,truth_basal@linear)
    linear_h=np.maximum(0.,predicted_basal@linear)
    records={}; arrays=dict(reference_amplitudes=reference_a,reference_weights=reference_w,
                            pure_amplitudes=pure_a,bank=bank.values,truth_amplitudes=truth_a,
                            truth_basal=truth_basal,truth_response=truth_response,
                            predicted_basal=predicted_basal,linear_true_basal=linear_true,linear_h=linear_h)
    for name,fit in [('mixture_trained',mixture_fit),('pure_state_trained',pure_fit)]:
        model=RecoveredModel(direct.model,fit.operator)
        oracle_raw=fit.operator.predict_raw(truth_basal,'response')
        oracle=fit.operator.predict(truth_basal,'response')
        prediction_raw=model.predict_raw(held,'response')
        prediction=model.predict(held,'response')
        native=model.predict(held)
        records[name]=dict(true_basal_response_mse=mse(oracle,truth_response),
                           h_response_mse=mse(prediction,truth_response),
                           h_vs_true_basal_response_mse=mse(prediction,oracle),
                           native_mse=mse(native,truth_basal),
                           max_native_difference_from_shared_direct=float(np.max(np.abs(native-predicted_basal))),
                           raw_response_negative_entries=int((prediction_raw<0).sum()),
                           raw_response_minimum=float(prediction_raw.min()),
                           history_initial=fit.history[0],history_terminal=fit.history[-1])
        arrays[name+'_true_basal_response']=oracle
        arrays[name+'_true_basal_raw']=oracle_raw
        arrays[name+'_h_response']=prediction
        arrays[name+'_h_raw']=prediction_raw
        arrays[name+'_native']=native
    # Exact reference recoverability failure, independent of any H fit:
    # choose a response-sensitive vector in the basal nullspace, then form two
    # strictly nonnegative native mixtures with identical basal observations.
    _,singular,vh=np.linalg.svd(basal.T,full_matrices=True)
    rank=int((singular>1e-10).sum())
    null=vh[rank:].T
    # Pick a nullspace basis direction with maximal response norm, deterministically.
    null_response_norm=np.sum((null.T@response)**2,axis=1)
    delta=null[:,int(np.argmax(null_response_norm))]
    step=.45*np.min(prior[np.abs(delta)>1e-12]/np.abs(delta[np.abs(delta)>1e-12]))
    alias_left,alias_right=prior+step*delta,prior-step*delta
    left_basal,right_basal=alias_left@basal,alias_right@basal
    left_response,right_response=alias_left@response,alias_right@response
    alias_prediction=mixture_fit.operator.predict(np.stack([left_basal,right_basal]),'response')
    arrays.update(alias_left=alias_left,alias_right=alias_right,alias_basal=np.stack([left_basal,right_basal]),
                  alias_truth_response=np.stack([left_response,right_response]),alias_prediction=alias_prediction)
    # One no-fit molecular mechanism witness. Parameters are arbitrary declared
    # construction values, not estimated biological regulation or a treatment.
    dynamics_basal=np.array([[.5,3.],[3.,.5]])
    regulation=np.array([[0.,1.2],[-.8,0.]])
    decay=np.array([.7,1.1]); dt=.15; steps=8
    mixture_weight=np.array([.35,.65]); multiplier=np.array([.25,1.])
    interventions={'identity':(np.ones(2),steps),'production_reduction':(multiplier,steps)}
    dynamics=regulatory_response_bank(dynamics_basal,regulation,decay,interventions,dt,
                                      ('regulator','target'),('state0','state1'))
    pooled_basal=mixture_weight@dynamics_basal
    pooled=regulatory_response_bank(pooled_basal[None],regulation,decay,interventions,dt,
                                    ('regulator','target'),('pooled',))
    zero=regulatory_response_bank(dynamics_basal,np.zeros_like(regulation),decay,interventions,dt,
                                  ('regulator','target'),('state0','state1'))
    zero_pooled=regulatory_response_bank(pooled_basal[None],np.zeros_like(regulation),decay,interventions,dt,
                                         ('regulator','target'),('pooled',))
    integrated=mixture_weight@dynamics.values[2]
    pooled_response=pooled.values[2,0]
    mechanism=dict(
        estimand='Finite constructed production/decay response with state-specific basal equilibrium offsets; not a biological or causal estimate',
        parameters=dict(regulation_target_by_regulator=regulation.tolist(),decay=decay.tolist(),
                        dt=dt,steps=steps,production_multiplier=multiplier.tolist(),mixture_weight=mixture_weight.tolist()),
        integrated_response=integrated.tolist(),pooled_reanchored_response=pooled_response.tolist(),
        before_mixture_vs_pooled_mse=mse(integrated,pooled_response),
        identity_max_change=float(np.max(np.abs(dynamics.values[1]-dynamics_basal))),
        zero_regulation_commutation_max_difference=float(np.max(np.abs(mixture_weight@zero.values[2]-zero_pooled.values[2,0]))),
        interpretation='The pooled comparator recomputes its equilibrium offset at pooled basal input; the gap includes this anchoring change and nonlinear propagation. Zero regulation gives affine production/decay and should commute. This is one mechanism illustration, not evidence of real perturbation validity.')
    arrays.update(dynamics_basal=dynamics_basal,dynamics_regulation=regulation,dynamics_decay=decay,
                  dynamics_multiplier=multiplier,dynamics_mixture_weight=mixture_weight,
                  dynamics_bank=dynamics.values,dynamics_pooled_bank=pooled.values,
                  dynamics_zero_bank=zero.values,dynamics_zero_pooled_bank=zero_pooled.values)
    report=dict(
        scope='Constructed reference recoverability and finite H transfer; not real or patient-causal efficacy',
        hypothesis='Training nonlinear response residuals on native mixtures can improve recovery versus the same-mixture linear map and pure-state-trained residual; native direct output stays fixed.',
        predeclared=dict(states=12,observed_genes=4,reference_rows_each=64,operator_code_width=3,
                         h_fit_rows=32,new_h_rows=23,operator_fits=2,h_fits=1,adam_steps_each=250,
                         total_adam_steps=750,seed=17,pure_control='64 scaled pure states, same row/work count but different reference support'),
        direct=dict(native_mse=mse(predicted_basal,truth_basal),history_initial=direct.history[0],history_terminal=direct.history[-1]),
        same_mixture_linear=dict(true_basal_response_mse=mse(linear_true,truth_response),h_response_mse=mse(linear_h,truth_response)),
        operators=records,
        no_fit_regulatory_mechanism=mechanism,
        losing_alias=dict(basal_max_difference=float(np.max(np.abs(left_basal-right_basal))),
                          response_mse_separation=mse(left_response,right_response),
                          equal_pair_minimum_average_mse=mse(left_response,right_response)/4,
                          model_prediction_max_difference=float(np.max(np.abs(alias_prediction[0]-alias_prediction[1])))),
        interpretation='True-basal error isolates the reference operator; added H error is not an additive decomposition. Alias shows irreducible ambiguity under basal-only input. All gains/losses retained; no threshold or seed rescue.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(output/'predictions.npz',**arrays)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
