"""Independent fairness counterexample; no real data or pretrained models.

Within a valid independent-node subfamily of both operators, the current
contextual composite divergence is four times the field joint KL per support.
Equal numeric trust deltas therefore do not specify equal restrictions.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def run(actual=False):
    n=3; p=(.5,.5); q=(.8,.2); rho=(.5,.5)
    categorical=sum(a*math.log(a/b) for a,b in zip(p,q))
    joint=0.
    for r in range(2):
        for z in itertools.product(range(2),repeat=n):
            a=rho[r]*math.prod(p[k] for k in z)
            b=rho[r]*math.prod(q[k] for k in z)
            joint+=a*math.log(a/b)
    pair=sum(p[i]*p[j]*math.log(p[i]*p[j]/(q[i]*q[j])) for i in range(2) for j in range(2))
    channels=dict(native_node=categorical,conditional_node=categorical,pair=pair,tree=0.)
    composite=sum(channels.values())
    result=dict(schema='d406.kl_separating_counterexample.v040',
        evidence_kind='DERIVATION_ORACLE',real_data=False,real_fit=False,
        scientific_gain=False,native_supports=n,exact_augmented_joint_KL=joint,
        exact_joint_KL_per_support=joint/n,composite_channels=channels,
        current_composite_KL=composite,ratio=composite/(joint/n),
        conclusion='Equal numeric joint/composite deltas are not equivalent; include adequately fitted unconstrained generic and declare each geometry.',
        limits='Constructed independent-node subfamily; not an empirical benefit or a universal constant ratio for arbitrary fields.')
    assert abs(joint/n-categorical)<1e-12 and abs(result['ratio']-4)<1e-12
    if actual:
        import torch
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        torch.set_num_threads(1)
        spec=C.CountFieldSpec(states=2)
        h=C.CoreH(('a','b','c'),torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=torch.float64),torch.zeros(n,1,dtype=torch.float64))
        fields=(C.CoreCounts(h,'invented_source',torch.zeros(n,1,dtype=torch.float64),torch.ones(n,1,dtype=torch.bool),assay_id='invented_complete_assay'),)
        def theta(prob):
            return dict(unary=torch.tensor([[0.,0.],[math.log(prob[0]),math.log(prob[1])]],dtype=torch.float64),
                edge=torch.zeros(3,2,2,dtype=torch.float64),mix=torch.zeros(2,dtype=torch.float64))
        trees=C.geometry_trees(h,spec);prior=C.prior_field(h,theta(p),spec,trees)
        observed_joint=float(C.augmented_prior_kl(prior,h,theta(q),spec,trees))/n
        context=G.ContextSpec(width=4,heads=1)
        net=G.ContextNet(1,2,2,context)
        with torch.no_grad():
            for value in net.parameters():value.zero_()
            net.f.bias.copy_(torch.tensor(q,dtype=torch.float64).log())
            net.conditional.bias.copy_(torch.tensor(q,dtype=torch.float64).log())
            net.pair[-1].bias.copy_(torch.tensor([q[i]*q[j] for i in range(2) for j in range(2)],dtype=torch.float64).log())
        labels=C.teacher_targets(prior=prior)
        observed_composite,observed_channels=G.composite_kl(net,fields,[trees],[labels],[1/n])
        assert abs(observed_joint-joint/n)<1e-11
        assert abs(float(observed_composite)-composite)<1e-11
        result['actual_operators']=dict(joint_per_support=observed_joint,
            composite=float(observed_composite),channels={k:float(v) for k,v in observed_channels.items()},
            source_sha256={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (C,G)},
            pretrained_model_reads=0,actual_RNA_reads=0)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actual-operators',action='store_true')
    parser.add_argument('--output',required=True)
    args=parser.parse_args();result=run(args.actual_operators)
    target=Path(args.output).resolve()
    if target.exists():raise FileExistsError('immutable oracle receipt exists')
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))
