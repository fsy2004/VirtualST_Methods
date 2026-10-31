"""ROOT's actual research graph, not the engine's invented fixtures.

Bootstraps once from current source/receipts, reserves ONE actual consumer
repair, then leaves dispatch to the existing Codex collaboration tools.
"""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
from tools.research_hub_20261016 import scientific_loop_graph as E

ROOT=Path(__file__).resolve().parents[2]
OWNER='01a18f5c-38a6-7731-953c-439f1de72f06'
DIRECTORY=ROOT/'coordination/research_hub_20261016/scientific_loop'
WORK=ROOT/'work/research_hub_20261016'
ACTION=ROOT/'coordination/research_hub_20261016/d406_actions/count_context_shared_teacher.json'


def pin(path,artifact,scope):
    value=E.metadata_pin(ROOT/path if isinstance(path,str) else path,scope=scope)
    value['artifact_id']=artifact
    return value


def node(key,source,inputs,*,kind,scope,role='implementation',action='CHECK_SOURCE',route='INTEGRATION'):
    policy={'implementation':('gpt-6.1-sol','high'),'scientific_thinking':('gpt-6-astra','low')}
    model,effort=policy[role]
    return dict(id=key,title=key,semantic=dict(estimand='native_raw_count_MSE',
        information=['H_ONLY_QUERY','FITTING_COUNTS','FROZEN_ORIGINAL14_FULL2314'],
        predictive_operation='native_mean.'+key,learning_operation='learning.'+key,
        truth_conditions=['same_teacher_identity.v040','raw_count_source_groups.v1']),
        unresolved_joint='Current scientific consumer: '+key,
        owner=dict(id='/root/fit_adequacy' if role=='implementation' else '/root/learning_operation',
            role=role,model=model,effort=effort,
            write_scope=[str(WORK/('d405_countfield_context_v040'+s)) for s in ('.py','_check.py','_result.json','.md')]),
        required_inputs=inputs,source_pins=[source],assumptions=['ONE_ADAPTIVE_HER2ST_COHORT','PRETRAIN_OVERLAP_UNKNOWN'],
        controls=['DISTINCT_CONTEXT','UNCONSTRAINED_GENERIC','FULL_DESCRIPTOR_NATIVE_REFERENCE'],
        premise=dict(id=key,version_sha=E.digest(dict(source=source['sha256'],inputs=[p['sha256'] for p in inputs]))),
        output_contract=dict(kind=kind,scope=scope),permitted_information=dict(numeric_cases=[],query_inputs=['H']),
        budget=dict(seconds=1800,bytes=536870912,fit_calls=0),action=action,route=route,required=True,status='OPEN',
        compatibility=dict(estimand='native_raw_count_MSE',native_units='raw_count_squared',
            panel_sha=E.metadata_pin(WORK/'d405_common_panel_v039.json',scope='CONDITIONAL_EXPORT_PANEL')['sha256'],
            mask_rule='missing_false_measured_zero_observed_all_H_supports',query_inputs=['H'],
            source_weighting='equal_source_original_observed_entry',
            latent_coordinate_ancestry=E.digest('ONE_AUTHORITATIVE_COUNT_TEACHER_ORDER')))


def adopted(n,result,source,executor,scope):
    receipt=pin(result,'receipt.'+n['id'],scope)
    receipt.update(executor=executor,receipt_id='ALREADY_EXECUTED.'+n['id'])
    return dict(id='EVIDENCE.'+n['id'],kind=n['output_contract']['kind'],scope=n['output_contract']['scope'],
        source_sha=source['sha256'],input_sha=E.digest([p['sha256'] for p in n['required_inputs']]),
        config_sha=E.digest(n['semantic']),synthetic=True,tool_receipt=receipt,
        claims=['scoped_correctness'],outputs=[receipt])


def bootstrap():
    if (DIRECTORY/'events.jsonl').exists():
        raise E.Conflict('Actual graph already exists; resume/trace it, never bootstrap another')
    g=E.ScientificGraph.create(DIRECTORY,owner=OWNER,owner_epoch=1,
        plan=E.metadata_pin(ROOT/'PLAN.md',scope='SOLE_CANONICAL_PLAN21_12'))
    count=pin('work/research_hub_20261016/d405_countfield_whole_v040.py','COUNT_SOURCE','COUNT_AUTHORITATIVE_CURRENT_SOURCE')
    result=pin('work/research_hub_20261016/d405_countfield_whole_v040_result.json','COUNT_TEST105','PURE_COUNT_BUNDLE_SCOPE')
    reference=pin('work/research_hub_20261016/d405_countfield_context_reference_v040.md','CONTEXT_CONTRACT','CONTEXT_SAME_INFO_CONTRACT')
    reference_json=pin('work/research_hub_20261016/d405_countfield_context_reference_v040.json','CONTEXT_CONTRACT_JSON','CONTEXT_SAME_INFO_CONTRACT')
    brief=pin(ACTION,'ROOT_ACTION_BRIEF','DIRECT_D406_AUTHORIZED_CONSUMER_REPAIR')
    consumer=pin('work/research_hub_20261016/d405_countfield_context_v040.py','CONTEXT_SOURCE','PRE_REPAIR_CONTEXT_SOURCE')
    before=pin(WORK/('d406_loop_inputs/context_before_'+consumer['sha256']+'.py'),'CONTEXT_BEFORE_IMMUTABLE','ONE_IMMUTABLE_BEFORE_REF_GIT_F5F2478')
    a=node('COUNT_SHARED_PRODUCER',count,[result],kind='SOURCE_TEST',scope='COUNT_SHARED_PRODUCER_SCOPED')
    b=node('CONTEXT_INFORMATION_CONTRACT',reference,[reference_json],kind='DERIVATION',scope='CONTEXT_INFORMATION_CONTRACT_SCOPED',role='scientific_thinking')
    child=node('CONTEXT_SHARED_CONSUMER',consumer,[count,reference,brief,before],kind='SOURCE_TEST',
        scope='ACTUAL_SAME_TEACHER_CONTEXT_CONSUMER_AND_HONLY_QUERY',action='REPAIR_SOURCE',route='CONTRACT_MISMATCH')
    child['unresolved_joint']='GNN still owns old duplicate teacher schema; C and G must consume the EXACT authoritative frozen teacher without refit or query leakage.'
    with g.writer(OWNER,1):
        def apply(op,payload,event):
            return g.apply(dict(op=op,payload=payload),event_id=event,expected_revision=g.read()['revision'])
        for p in (count,result,reference,reference_json,brief,before,consumer):
            apply('ARTIFACT',dict(artifact=p),'register.'+p['artifact_id'])
        for n in (a,b):apply('NODE',dict(node=n),'node.'+n['id'])
        apply('ADOPT_EVIDENCE',dict(node_id=a['id'],evidence=adopted(a,Path(result['path']),count,'/root/native_certificates','ACTUAL_PRIOR_PURE105_RECEIPT')),'adopt.COUNT105')
        apply('ADOPT_EVIDENCE',dict(node_id=b['id'],evidence=adopted(b,Path(reference_json['path']),reference,'/root/learning_operation','ACTUAL_CONTEXT_CONTRACT_RECEIPT')),'adopt.CONTEXT_CONTRACT')
        proposal=g.propose_merge([a['id'],b['id']],child,operator='abstract_shared_operation')
        assert proposal['child']['status']=='OPEN' and not proposal['dispatch_allowed']
        apply('MERGE',dict(parents=[a['id'],b['id']],child=child,operator='abstract_shared_operation'),'search.actual_shared_teacher_abstraction')
        ready=g.ready()
        candidates=[x for x in ready['actions'] if x['kind']=='PLANNED_ACTION']
        if not candidates or candidates[0]['node_id']!=child['id']:raise E.GraphError('actual routing did not select required shared-teacher consumer')
        job=dict(card_sha=brief['sha256'],source_sha=consumer['sha256'],
            input_sha=E.digest([p['sha256'] for p in child['required_inputs']]),config_sha=E.digest(child['semantic']))
        admitted=g.begin(child['id'],job,event_id='begin.actual_context_consumer.v1',expected_revision=g.read()['revision'])
        if not admitted['dispatch_allowed']:raise E.GraphError('existing attempt must reconcile instead of repeat')
    out=dict(schema='d406.actual_root_loop_admission.v1',root=OWNER,graph_directory=str(DIRECTORY),
        actual_not_fixture=True,action_brief=brief,before_source_ref=before,ready=ready,admission=admitted,
        external_tool_dispatch='ROOT_MUST_CALL_COLLABORATION_AFTER_THIS_RECEIPT',
        no_real_data_fits=True,scientific_goals=g.read()['goals'])
    path=WORK/'d406_actual_loop_admission_v040.json'
    if path.exists():raise FileExistsError('immutable admission receipt exists')
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(path),node=child['id'],attempt=admitted['attempt']['id'],
        actual_graph_created=True,external_dispatch_performed=False,goals=out['scientific_goals'])


def finish_context():
    admission=json.loads((WORK/'d406_actual_loop_admission_v040.json').read_text(encoding='utf-8'))
    graph=E.ScientificGraph(DIRECTORY);state=graph.read()
    attempt=admission['admission']['attempt'];old=state['nodes'][attempt['node_version']]
    result_path=WORK/'d405_countfield_context_v040_result.json'
    result=json.loads(result_path.read_text(encoding='utf-8'))
    if result['status']!='PASS_SHARED_TEACHER_ACTUAL_ADAPTER_ONLY':
        raise E.GraphError('actual combined shared-teacher adapter result required')
    source=pin('work/research_hub_20261016/d405_countfield_context_v040.py','CONTEXT_SOURCE','PRODUCED_SHARED_TEACHER_CONTEXT_SOURCE')
    if result['source_pins']['d405_countfield_context_v040.py']!=source['sha256']:
        raise E.GraphError('actual result is not current tested consumer')
    receipt_pin=pin(result_path,'CONTEXT_REAL_TOOL_RECEIPT','ACTUAL_CONSTRUCTED_FULLH_CONSUMER_EXECUTION')
    receipt_pin.update(executor='/root/fit_adequacy',receipt_id='D406_ACTUAL_SHARED_CG_ORIGINAL14_ADAPTER')
    outputs=[source,receipt_pin,
        pin('work/research_hub_20261016/d405_countfield_context_v040_check.py','CONTEXT_CHECKER','ACTUAL_CHECKER_SOURCE'),
        pin('work/research_hub_20261016/d405_countfield_context_v040.md','CONTEXT_CHANGED_CONTRACT','ACTUAL_CHANGED_CONSUMER_CONTRACT')]
    produced=copy.deepcopy(old);produced['source_pins']=[source];produced['status']='OPEN'
    produced['semantic']['learning_operation']='COUNT_authoritative_shared_bundle_native_consumer.v2'
    produced['premise']=dict(id='same_fitted_teacher_consumed',version_sha=source['sha256'])
    evidence=dict(id='EVIDENCE.CONTEXT_SHARED_CONSUMER.ACTUAL_V2',kind='SOURCE_TEST',
        scope=old['output_contract']['scope'],source_sha=source['sha256'],input_sha=attempt['job']['input_sha'],
        config_sha=attempt['job']['config_sha'],synthetic=True,tool_receipt=receipt_pin,
        claims=['scoped_correctness'],outputs=outputs)
    start=None
    for line in graph.journal.read_text(encoding='utf-8').splitlines():
        event=json.loads(line)
        if event['event_id']=='begin.actual_context_consumer.v1':start=datetime.fromisoformat(event['utc'])
    elapsed=(datetime.now(timezone.utc)-start).total_seconds()
    receipt=dict(summary='Actual graph-admitted C/G consumer repair: one authoritative teacher, zero refits on consumption, owned snapshots, combined constructed ORIGINAL14 and fresh-H query. No real RNA fit/gain.',
        external_execution_receipt=receipt_pin,spent=dict(seconds=elapsed,bytes=sum(p['bytes'] for p in outputs),fit_calls=0),
        work_scope='dispatch-to-receipt wall time; source/metadata output bytes only; constructed original14/model IO separately recorded in producer receipt',
        delta=dict(kind='CONSUMER',changed_load_bearing_prerequisite=True,before_sha=attempt['job']['source_sha'],after_sha=source['sha256'],
            consumer_consequence='CountField and distinct contextual native learner now consume exactly the same signed frozen teacher; no duplicate teacher/schema.',
            discriminator='Old independent duplicate schema versus authoritative same-bundle/no-refit plus H-only unseen query'),
        output_source_binding=dict(before_sha=attempt['job']['source_sha'],before_ref=admission['before_source_ref'],
            after_sha=source['sha256'],output_pin=source,validation_receipt=receipt_pin,
            tested_source_pointer=['source_pins','d405_countfield_context_v040.py'],produced_node=produced))
    with graph.writer(OWNER,1):
        finished=graph.finish(attempt['id'],receipt,[evidence],event_id='finish.actual_context_consumer.v2',expected_revision=state['revision'])
    path=WORK/'d406_actual_loop_consumer_finish_v040.json'
    if path.exists():raise FileExistsError('immutable actual finish receipt exists')
    payload=dict(actual_not_fixture=True,admission_attempt=attempt['id'],result=finished,
        source_transition=dict(before=attempt['job']['source_sha'],after=source['sha256']),
        real_RNA_fits=0,real_grouped_scores=0,scientific_goals=graph.read()['goals'],next=graph.ready())
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(path),finish=finished,source_transition=payload['source_transition'])


def admit_kl():
    graph=E.ScientificGraph(DIRECTORY);state=graph.read()
    if state['statuses']['CONTEXT_SHARED_CONSUMER']['status']!='VERIFIED_SCOPED':
        raise E.GraphError('actual same-teacher consumer must finish first')
    script=pin('work/research_hub_20261016/d406_kl_separation_v040.py','KL_ORACLE_SOURCE','INDEPENDENT_FAIRNESS_ORACLE_SOURCE')
    count=pin('work/research_hub_20261016/d405_countfield_whole_v040.py','COUNT_KL_OPERATOR','ACTUAL_JOINT_KL_OPERATOR')
    context=pin('work/research_hub_20261016/d405_countfield_context_v040.py','CONTEXT_KL_OPERATOR','ACTUAL_COMPOSITE_KL_OPERATOR')
    n=node('TRUST_GEOMETRY_SEPARATION',script,[count,context],kind='DERIVATION',
        scope='CURRENT_OPERATOR_JOINT_COMPOSITE_KL_SEPARATION',action='DERIVE',route='MATH_COUNTEREXAMPLE')
    n['owner']=dict(id=OWNER,role='implementation',model='gpt-6.1-sol',effort='high',write_scope=[str(WORK/'d406_kl_separation_v040_result.json')])
    n['unresolved_joint']='Equal numeric trust deltas must not be treated as equal restrictions for joint versus composite teacher KL.'
    n['budget']=dict(seconds=120,bytes=1048576,fit_calls=0)
    with graph.writer(OWNER,1):
        graph.apply(dict(op='NODE',payload=dict(node=n)),event_id='node.actual_KL_challenge',expected_revision=state['revision'])
        edge=dict(id='actual_consumer_to_KL',producer='CONTEXT_SHARED_CONSUMER',consumer=n['id'],kind='requires',
            producer_version=graph.read()['current']['CONTEXT_SHARED_CONSUMER'],required_scope='ACTUAL_SAME_TEACHER_CONTEXT_CONSUMER_AND_HONLY_QUERY',acceptance='VERIFIED_SCOPED')
        graph.apply(dict(op='EDGE',payload=dict(edge=edge)),event_id='edge.actual_consumer_to_KL',expected_revision=graph.read()['revision'])
        ready=graph.ready();selected=[a for a in ready['actions'] if a['kind']=='PLANNED_ACTION']
        if not selected or selected[0]['node_id']!=n['id']:raise E.GraphError('KL next-action routing failed')
        job=dict(card_sha=E.digest(n['premise']),source_sha=script['sha256'],input_sha=E.digest([count['sha256'],context['sha256']]),config_sha=E.digest(n['semantic']))
        admitted=graph.begin(n['id'],job,event_id='begin.actual_KL_challenge',expected_revision=graph.read()['revision'])
    path=WORK/'d406_actual_KL_admission_v040.json'
    if path.exists():raise FileExistsError('KL admission already exists')
    path.write_text(json.dumps(dict(node=n,admission=admitted,ready=ready),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(path),attempt=admitted['attempt']['id'],dispatch_allowed=admitted['dispatch_allowed'])


def finish_kl():
    graph=E.ScientificGraph(DIRECTORY)
    admission=json.loads((WORK/'d406_actual_KL_admission_v040.json').read_text(encoding='utf-8'))
    attempt=admission['admission']['attempt'];path=WORK/'d406_kl_separation_v040_result.json'
    machine=json.loads(path.read_text(encoding='utf-8'))
    if 'actual_operators' not in machine or abs(machine['ratio']-4)>1e-10:raise E.GraphError('actual-operator separation missing')
    result=pin(path,'KL_ACTUAL_ORACLE_RECEIPT','CONSTRUCTED_NATS_SEPARATION_NOT_MSE_GAIN')
    result.update(executor=OWNER,receipt_id='D406_ROOT_ACTUAL_OPERATOR_KL_ORACLE')
    evidence=dict(id='EVIDENCE.ACTUAL_KL_GEOMETRY_SEPARATION',kind='DERIVATION',scope=admission['node']['output_contract']['scope'],
        source_sha=attempt['job']['source_sha'],input_sha=attempt['job']['input_sha'],config_sha=attempt['job']['config_sha'],
        synthetic=True,tool_receipt=result,claims=['load_bearing_construction'],outputs=[result])
    begin=next(json.loads(line) for line in graph.journal.read_text(encoding='utf-8').splitlines()
        if json.loads(line)['event_id']=='begin.actual_KL_challenge')
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(begin['utc'])).total_seconds()
    receipt=dict(summary='Independent enumerated valid product-tree subfamily and actual operators agree: composite trust is 4x joint KL/support here; equal numeric deltas cannot justify equal regularization. NOT MSE gain.',
        external_execution_receipt=result,spent=dict(seconds=elapsed,bytes=result['bytes'],fit_calls=0),
        delta=dict(kind='TRUTH_CONDITION',changed_load_bearing_prerequisite=True,
            before_sha=E.digest('EQUAL_NUMERIC_DELTA_DOES_NOT_ESTABLISH_EQUAL_GEOMETRY_UNRESOLVED'),
            after_sha=E.digest(machine),consumer_consequence='Prospective comparison explicitly retains unconstrained/clean generic and separate trust units; no same-delta fairness claim.',
            discriminator='Independent exact joint enumeration versus current contextual four-channel composite'))
    with graph.writer(OWNER,1):finished=graph.finish(attempt['id'],receipt,[evidence],event_id='finish.actual_KL_challenge',expected_revision=graph.read()['revision'])
    out=WORK/'d406_actual_KL_finish_v040.json'
    if out.exists():raise FileExistsError('KL finish already exists')
    out.write_text(json.dumps(dict(result=finished,oracle=machine,next=graph.ready()),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(out),finish=finished,ratio_unit='KL nats geometry, not predictive gain')


def admit_adequacy():
    graph=E.ScientificGraph(DIRECTORY);state=graph.read()
    contract=pin('protocols/d406_countfield_fair_comparison_v040.json','FAIR_REAL_COMPARISON_DRAFT','TRUST_REPAIRED_FAIR_COMPARISON_NOT_FROZEN')
    count=pin('work/research_hub_20261016/d405_countfield_whole_v040.py','COUNT_CURRENT_SOURCE','CURRENT_COMPLETE_COUNT_OPERATOR')
    context=pin('work/research_hub_20261016/d405_countfield_context_v040.py','CONTEXT_CURRENT_SOURCE','CURRENT_COMPLETE_CONTEXT_OPERATOR')
    n=node('CURRENT_FINITE_FITTING_ADEQUACY',contract,[count,context],kind='DERIVATION',
        scope='CURRENT_COUNT_CONTEXT_ADEQUATE_FAIR_FITTING_CONTRACT',role='scientific_thinking',action='DERIVE',route='OPTIMIZATION_FAILURE')
    n['unresolved_joint']='Current complete bodies have no actual full-panel fitting adequacy or qualified strongest-reference result; define executable sufficient finite opportunity without mistaking tests/iterations for scientific benefit.'
    n['owner']['write_scope']=[str(WORK/'d406_countfield_adequacy_v040.md'),str(WORK/'d406_countfield_adequacy_v040.json')]
    with graph.writer(OWNER,1):
        graph.apply(dict(op='NODE',payload=dict(node=n)),event_id='node.actual_fitting_adequacy_joint',expected_revision=state['revision'])
        edge=dict(id='KL_truth_to_fitting_adequacy',producer='TRUST_GEOMETRY_SEPARATION',consumer=n['id'],kind='requires',
            producer_version=graph.read()['current']['TRUST_GEOMETRY_SEPARATION'],required_scope='CURRENT_OPERATOR_JOINT_COMPOSITE_KL_SEPARATION',acceptance='VERIFIED_SCOPED')
        graph.apply(dict(op='EDGE',payload=dict(edge=edge)),event_id='edge.KL_to_actual_adequacy',expected_revision=graph.read()['revision'])
        ready=graph.ready();selected=[a for a in ready['actions'] if a['kind']=='PLANNED_ACTION']
        if not selected or selected[0]['node_id']!=n['id']:raise E.GraphError('next scientific joint did not route to adequate fitting')
        job=dict(card_sha=contract['sha256'],source_sha=contract['sha256'],input_sha=E.digest([count['sha256'],context['sha256']]),config_sha=E.digest(n['semantic']))
        admitted=graph.begin(n['id'],job,event_id='begin.actual_fitting_adequacy_contract',expected_revision=graph.read()['revision'])
    out=WORK/'d406_actual_adequacy_admission_v040.json'
    if out.exists():raise FileExistsError('adequacy reservation already exists; reconcile')
    out.write_text(json.dumps(dict(node=n,admission=admitted,ready=ready),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(out),attempt=admitted['attempt']['id'],dispatch_allowed=admitted['dispatch_allowed'],goals=graph.read()['goals'])


def finish_adequacy():
    graph=E.ScientificGraph(DIRECTORY)
    admission=json.loads((WORK/'d406_actual_adequacy_admission_v040.json').read_text(encoding='utf-8'))
    attempt=admission['admission']['attempt']
    path=WORK/'d406_countfield_adequacy_v040.json'
    machine=json.loads(path.read_text(encoding='utf-8'))
    if machine['attempt']!=attempt['id'] or machine['status']!='DERIVATION_COMPLETE_NOT_FIT_ADEQUATE_NOT_REAL_RELEASE':
        raise E.GraphError('current actual derivation receipt required')
    for name,key in [('whole','source_count'),('context','source_context')]:
        if E.metadata_pin(WORK/('d405_countfield_'+name+'_v040.py'),scope='CURRENT_SOURCE')['sha256']!=machine[key]:
            raise E.GraphError('adequacy derivation source has drifted')
    result=pin(path,'ADEQUACY_ACTUAL_DERIVATION','PROSPECTIVE_FINITE_ACCURACY_NOT_MEASURED_ADEQUACY')
    result.update(executor='/root/learning_operation',receipt_id='D406_ASTRA_ACTUAL_FINITE_ADEQUACY_DERIVATION')
    detail=pin(WORK/'d406_countfield_adequacy_v040.md','ADEQUACY_MATH_DETAIL','CURRENT_SOURCE_EQUATIONS_AND_PROPOSED_STOPS')
    evidence=dict(id='EVIDENCE.ACTUAL_FINITE_ADEQUACY_DERIVATION',kind='DERIVATION',scope=admission['node']['output_contract']['scope'],
        source_sha=attempt['job']['source_sha'],input_sha=attempt['job']['input_sha'],config_sha=attempt['job']['config_sha'],
        synthetic=True,tool_receipt=result,claims=['load_bearing_construction'],outputs=[result,detail])
    begin=next(json.loads(line) for line in graph.journal.read_text(encoding='utf-8').splitlines()
        if json.loads(line)['event_id']=='begin.actual_fitting_adequacy_contract')
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(begin['utc'])).total_seconds()
    receipt=dict(summary='Actual current-source derivation: convex fixed-q Count H gap, scaled native head excess, local GNN/trust diagnostics, and exact primary aggregation ambiguity. No actual fit adequacy or real release.',
        external_execution_receipt=result,spent=dict(seconds=elapsed,bytes=result['bytes']+detail['bytes'],fit_calls=0),
        delta=dict(kind='TRUTH_CONDITION',changed_load_bearing_prerequisite=True,
            before_sha=E.digest('ITERATION_CAP_IS_NOT_CURRENT_COUNT_CONTEXT_FITTING_ADEQUACY'),after_sha=E.digest(machine),
            consumer_consequence='Implement fixed-q convex gap/native error diagnostics and bounded accepted-state hooks; freeze explicit ratio of mean patient risks before any outcomes.',
            discriminator='Fresh-posterior convex subproblem gap and raw-risk error bound distinguish iteration caps or rejected-step plateaus from adequate finite fitting.'))
    with graph.writer(OWNER,1):
        finished=graph.finish(attempt['id'],receipt,[evidence],event_id='finish.actual_fitting_adequacy_contract',expected_revision=graph.read()['revision'])
    out=WORK/'d406_actual_adequacy_finish_v040.json'
    if out.exists():raise FileExistsError('adequacy finish already exists')
    out.write_text(json.dumps(dict(result=finished,next=graph.ready(),real_fits=0,real_scores=0),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(receipt=str(out),finish=finished)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['bootstrap','finish-context','admit-kl','finish-kl','admit-adequacy','finish-adequacy','ready','trace'])
    args=parser.parse_args()
    if args.command=='bootstrap':out=bootstrap()
    elif args.command=='finish-context':out=finish_context()
    elif args.command=='admit-kl':out=admit_kl()
    elif args.command=='finish-kl':out=finish_kl()
    elif args.command=='admit-adequacy':out=admit_adequacy()
    elif args.command=='finish-adequacy':out=finish_adequacy()
    else:
        graph=E.ScientificGraph(DIRECTORY);out=graph.ready() if args.command=='ready' else graph.trace()
    print(json.dumps(out,indent=2,allow_nan=False))
