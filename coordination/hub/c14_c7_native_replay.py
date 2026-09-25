"""Independent saved-native audit. Never imports the tested C7/C14 modules.

Called by the hub only after the registered role checkpoints exist. It draws
no data, refits no model, and uses elementary native truth/support operations.
"""
from pathlib import Path
import hashlib
import itertools
import math
import numpy as np

IDS = ('Q1','Q2','Q3','Q4','Q5','Q7')
SUPPORTS = ({1},{2},{3},{1,2},{2,3},{2})
TAU = np.array((.5,.5,.5,.4,.6,.5))
CONTEXTS = tuple(itertools.product((-1,1), repeat=2))

def native_mu(context):
    x1,x2 = CONTEXTS[int(context)]
    return np.array(((.2*x1,.2*x2),(1+.2*x1,.5+.2*x2),
                     (.4+.2*x1,1.2+.2*x2))).ravel()

def atom_truth(context, y):
    residual=np.asarray(y,dtype=float).reshape(3,2)-native_mu(context).reshape(3,2)
    program=residual.sum(axis=1)/math.sqrt(2)
    values=np.array((program[0],program[1],program[2],
        (program[0]+program[1])/2,program[1]-program[2],
        (residual[1,0]-residual[1,1])/math.sqrt(2)))
    return np.abs(values)<=TAU

def canonical_library():
    answer={'EMPTY':()}
    for size in range(1,7):
        for positions in itertools.combinations(range(6),size):
            if len(set().union(*(SUPPORTS[j] for j in positions)))<=2:
                names=tuple(IDS[j] for j in positions)
                answer[','.join(names)]=names
    assert len(answer)==29 and max(map(len,answer.values()))==4
    return answer

def native_report(context,y,report_id):
    names=canonical_library()[report_id]
    positions=[IDS.index(name) for name in names]
    truth=atom_truth(context,y)
    correct=int(truth[positions].sum()) if positions else 0
    cost=len(set().union(*(SUPPORTS[j] for j in positions))) if positions else 0
    return {'atom_ids':names,'correct':correct,'wrong':len(names)-correct,
            'any_wrong':bool(len(names)-correct),'union_cost':cost,
            'correct_C':sum(bool(truth[j]) for j in positions if j!=4),
            'correct_G':int(4 in positions and truth[4]),
            'correct_nonleaf':sum(bool(truth[j]) for j in positions if j in (3,4))}

def load_audited_role(path,process,role,n):
    path=Path(path)
    with np.load(path,allow_pickle=False) as z:
        context=z['context'].copy(); component=z['component'].copy()
        y=z['y'].copy(); patient_ids=z['patient_ids'].tolist()
    assert context.shape==(n,) and component.shape==(n,) and y.shape==(n,6)
    assert np.isfinite(y).all() and np.isin(context,range(4)).all()
    assert np.isin(component,range(3)).all()
    assert patient_ids==[f'C14-C7-v001/{process}/{role}/{i:03d}' for i in range(n)]
    digest=hashlib.sha256()
    for name,a,dtype in [('context',context,'<i4'),('component',component,'<i4'),('native_y',y,'<f8')]:
        v=np.ascontiguousarray(a,dtype=dtype)
        digest.update(name.encode());digest.update(str(v.shape).encode());digest.update(v.tobytes())
    return {'context':context,'y':y,'patient_ids':patient_ids,
            'native_sha256':digest.hexdigest(),
            'npz_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def proposals(atom_p,report_p):
    """Independent exhaustive 29-library selector with original exact ties."""
    bank=canonical_library()
    options=[('EMPTY',0.,0,0.,1.)]
    for rid,names in bank.items():
        if not names: continue
        positions=[IDS.index(name) for name in names]
        q=float(report_p[rid]); utility=sum(float(atom_p[j]) for j in positions)
        cost=len(set().union(*(SUPPORTS[j] for j in positions)))
        options.append((rid,utility,cost,1-q,q))
    chosen={}
    for epsilon in (.02,.05,.1,.2):
        eligible=[o for o in options if o[3]<=epsilon]
        if eligible:
            best=min(eligible,key=lambda o:(-o[1],o[2],o[3],o[0]))
            chosen[best[0]]=best
    return sorted(chosen.values(),key=lambda o:(-o[1],o[2],o[3],o[0]))

def replay_calibration(role,context_proposals):
    scores=[]
    for context,y in zip(role['context'],role['y']):
        bad=[p[4] for p in context_proposals[int(context)]
             if native_report(context,y,p[0])['any_wrong']]
        scores.append(max(bad,default=-math.inf))
    rank=math.ceil((len(scores)+1)*.95)
    q=sorted(scores)[rank-1] if rank<=len(scores) else math.inf
    return scores,q

def replay_evaluation(role,context_proposals,q):
    values=[]
    for context,y in zip(role['context'],role['y']):
        eligible=[p for p in context_proposals[int(context)] if p[4]>q]
        best=min(eligible,key=lambda p:(-p[1],p[2],p[3],p[0])) if eligible else None
        rid=best[0] if best else 'EMPTY'
        values.append({'report_id':rid,**native_report(context,y,rid)})
    return values


def audit_saved_process(experiment, process):
    """Read saved outcomes only; execution must be charged by an external wrapper."""
    import json
    directory=Path(experiment)/process
    fit_path=directory/'fit_checkpoint_v001.json'
    outcome_path=directory/'calibration_eval_v001.json'
    fit=json.loads(fit_path.read_text(encoding='utf-8'))
    outcomes=json.loads(outcome_path.read_text(encoding='utf-8'))
    assert fit['status']==outcomes['status']=='complete'
    assert outcomes['fit_checkpoint_sha256']==hashlib.sha256(fit_path.read_bytes()).hexdigest()
    assert fit['source_sha256']==outcomes['source_sha256']
    assert fit['config_sha256']==outcomes['config_sha256']
    cal=load_audited_role(directory/'role_calibration_v001.npz',process,'calibration',39)
    evaluation=load_audited_role(directory/'role_evaluation_v001.npz',process,'evaluation',64)
    for role_name,role in [('calibration',cal),('evaluation',evaluation)]:
        receipt=json.loads((directory/f'role_{role_name}_v001.json').read_text(encoding='utf-8'))
        assert receipt['role_sha256']==role['native_sha256']
        assert receipt['npz_sha256']==role['npz_sha256']
        assert outcomes[f'{role_name}_patient_ids']==role['patient_ids']
    assert not set(cal['patient_ids']) & set(evaluation['patient_ids'])
    assert not set(fit['all_fit_tune_patient_ids']) & (set(cal['patient_ids'])|set(evaluation['patient_ids']))
    def number(value):
        if isinstance(value,dict) and 'extended_real' in value:
            return math.inf if value['extended_real']=='+inf' else -math.inf
        return float(value)
    summary={}
    bank=canonical_library()
    for arm,compiled in fit['compiled']['arms'].items():
        context_proposals=[]
        for c in range(4):
            report_p=dict(zip(fit['compiled']['report_ids'],compiled['report_scores_by_context'][c]))
            choices=proposals(compiled['atom_scores_by_context'][c],report_p)
            assert [p[0] for p in choices]==[p['report_id'] for p in compiled['proposals_by_context'][c]['proposals']]
            context_proposals.append(choices)
        actual=outcomes['arms'][arm]
        assert actual['status']=='complete'
        scores,q=replay_calibration(cal,context_proposals)
        assert scores==[number(x) for x in actual['calibration_T']]
        assert q==number(actual['quantile'])
        replay=replay_evaluation(evaluation,context_proposals,q)
        assert len(actual['evaluation'])==64
        for i,(expected,observed) in enumerate(zip(replay,actual['evaluation'])):
            assert not observed['latency_failure'], 'Timeout needs explicit separate zero-output audit'
            assert observed['patient_id']==evaluation['patient_ids'][i]
            assert observed['context']==int(evaluation['context'][i])
            assert (observed['selected_report_id'] or 'EMPTY')==expected['report_id']
            assert tuple(observed['selected_atom_ids'])==bank[expected['report_id']]
            for observed_key,expected_key in [('utility','correct'),('wrong','wrong'),('cost','union_cost'),
                    ('C_correct','correct_C'),('G_correct','correct_G'),('nonleaf_correct','correct_nonleaf')]:
                assert observed[observed_key]==expected[expected_key], (arm,i,observed_key)
            truth=atom_truth(evaluation['context'][i],evaluation['y'][i])
            assert observed['selected_atom_truth']=={name:bool(truth[IDS.index(name)]) for name in observed['selected_atom_ids']}
        summary[arm]={'patients_replayed':64,'correct_total':sum(x['correct'] for x in replay),
                      'any_wrong_count':sum(x['any_wrong'] for x in replay),
                      'physical_cost_total':sum(x['union_cost'] for x in replay)}
    return {'status':'PASS_SAVED_NATIVE_REPLAY','process':process,'arms':summary,
            'fit_checkpoint_sha256':hashlib.sha256(fit_path.read_bytes()).hexdigest(),
            'calibration_eval_sha256':hashlib.sha256(outcome_path.read_bytes()).hexdigest(),
            'source_imports_from_tested_modules':0,'random_draws':0,'refits':0}


if __name__=='__main__':
    import argparse,json,sys
    parser=argparse.ArgumentParser()
    parser.add_argument('--process',required=True,choices=('SUPPORTIVE','NULL','HOSTILE-TYING'))
    parser.add_argument('--output',required=True)
    arguments=parser.parse_args()
    repository=Path(__file__).resolve().parents[2]
    output=Path(arguments.output).resolve()
    assert output.is_relative_to(repository/'coordination'/'hub')
    assert not output.exists(), 'Never replace an existing replay result'
    result=audit_saved_process(repository/'experiments'/'C14_C7_LEARNED',arguments.process)
    result['audit_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['runtime']={'python':sys.version,'numpy':np.__version__}
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'process':arguments.process,'arms':len(result['arms'])}))
