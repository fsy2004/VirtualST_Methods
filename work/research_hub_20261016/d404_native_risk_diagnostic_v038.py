"""Post-hoc analytic risk accounting. No fitting or model-selection execution.

Reconstruct frozen synthetic inputs from original source/seeds; original outputs
are immutable. Oracle law is assessment only. This is not real-data evidence.
"""
import sys
sys.dont_write_bytecode = True
import json
import hashlib
from pathlib import Path
import torch
import d404_inverse_learning as frozen

ROOT = Path(__file__).parent

def moments(mean, variance):
    # exp(2 clip(T,-L,L)) = exp(clip(2T,-2L,2L)).
    first = frozen.core.clipped_normal_moments(mean, variance, 2.2)[1]
    second = frozen.core.clipped_normal_moments(2*mean, 4*variance, 4.4)[1]
    return first, second

def main():
    torch.set_num_threads(1)
    original = json.loads((ROOT/'d404_inverse_learning_result.json').read_text())
    geom = .75*torch.eye(4,dtype=torch.float64)+.25*torch.ones(4,4,dtype=torch.float64)
    result = {'status':'POSTHOC_SYNTHETIC_ANALYTIC_DIAGNOSTIC_NO_REFIT',
              'source_hashes':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                ['d404_inverse_learning.py','d404_math_inverse.py','d404_inverse_learning_result.json']},
              'contract':'Original seeds regenerate synthetic H/Y/masks only. No original fit/main invocation, parameter update, checkpoint selection or changed fresh law. Oracle constants are diagnostic; fitted constant is a newly exposed posthoc analytic control, never independent confirmation.',
              'outcomes':{}}
    with torch.no_grad():
        for name, seed in frozen.MANIFEST['seeds'].items():
            if name == 'initialization':
                continue
            fitlaw = frozen.true_law(name,geom)
            law = frozen.true_law(name,geom,True)
            fitcases = frozen.generate(fitlaw,8,torch.Generator().manual_seed(seed))
            fresh = frozen.generate(law,24,torch.Generator().manual_seed(seed+1000))
            observed = [int(mask.sum()) for _,_,mask in fitcases]
            assert observed == original['outcomes'][name]['observed_fit_entries']
            means, floors = [], []
            for x,_,_ in fresh:
                post = frozen.core.h_posterior(x,law['A'],law['B'],law['D'],law['sigma'],law['K'],law['intercept'])
                mean = law['b'][None,:] + post['mean'].reshape(4,1) @ law['W'].T
                variance = post['covariance'].diagonal()[:,None]*law['W'].square().sum(1)[None,:] + law['C'].square().sum(1) + law['V'].square().sum(1)
                m, second = moments(mean,variance)
                assert torch.all(second >= m.square()-1e-12)
                means.append(m)
                floors.append(m+second-m.square())
            means = torch.stack(means)
            floors = torch.stack(floors)
            noise = float(floors.mean())
            # Unconditional law is unchanged by the declared H transport flip.
            unconditional_var = 1.25*law['W'].square().sum(1)+law['C'].square().sum(1)+law['V'].square().sum(1)
            population_constant = moments(law['b'],unconditional_var)[0]
            # Exact minimizer of fitting case-equal masked native squared error.
            # Each case is normalized by its TOTAL observed entries (as frozen).
            numerator = sum((y*mask).sum(0)/mask.sum() for _,y,mask in fitcases)
            denominator = sum(mask.sum(0)/mask.sum() for _,_,mask in fitcases)
            fitted_constant = numerator/denominator
            risks = {}
            for learner, rec in original['outcomes'][name]['learners'].items():
                excess = rec['fresh_conditional_mean_mse_terminal']
                risks[learner] = {'excess_mean_mse':excess,'expected_native_count_risk_conditional_on_frozen_H':noise+excess}
            for label, constant in [('oracle_population_constant',population_constant),('posthoc_exact_fitting_mse_constant',fitted_constant)]:
                excess = float((means-constant).square().mean())
                risks[label] = {'constant':constant.tolist(),'excess_mean_mse':excess,'expected_native_count_risk_conditional_on_frozen_H':noise+excess}
            inverse = risks['inverse']['expected_native_count_risk_conditional_on_frozen_H']
            factor = risks['conditional_factor']['expected_native_count_risk_conditional_on_frozen_H']
            result['outcomes'][name] = {'regenerated_fit_observed_counts_match':True,
                'common_native_irreducible_risk':noise,'risks':risks,
                'inverse_gain_vs_factor_percent':100*(factor-inverse)/factor,
                'floor_case_min':float(floors.mean((1,2)).min()),'floor_case_max':float(floors.mean((1,2)).max())}
    out = ROOT/'d404_native_risk_diagnostic_v038.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({name:{'floor':r['common_native_irreducible_risk'],'gain_percent':r['inverse_gain_vs_factor_percent'],'excess':{k:v['excess_mean_mse'] for k,v in r['risks'].items()}} for name,r in result['outcomes'].items()},indent=2))

if __name__ == '__main__':
    main()
