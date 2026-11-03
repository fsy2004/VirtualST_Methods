"""Metadata-only routing regression fixtures and immutable canonical replay check."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import uuid

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E


def main():
    before=subprocess.check_output(['git','show','HEAD:tools/research_hub_20261016/scientific_loop_graph.py'],cwd=ROOT)
    old=types.ModuleType('nov03_historical_graph')
    exec(compile(before,'historical_git_graph.py','exec'),old.__dict__)
    canonical=ROOT/'coordination/research_hub_20261016/scientific_loop'
    original_bytes=(canonical/'events.jsonl').read_bytes()
    old_state=old.ScientificGraph(canonical).read()
    new_state=E.ScientificGraph(canonical).read()
    assert old_state==new_state
    checks=['canonical_pretransition_replay_exactly_equal_to_git_baseline']
    out=ROOT/'work/nov03_model_policy_fixture'/uuid.uuid4().hex
    authority=E.metadata_pin(ROOT/'knowledge/model_policy.json',scope='LATEST_DIRECT_USER_ALL_ROLES_ASTRA_LOW')
    src=dict(E.metadata_pin(Path(__file__),scope='FIXTURE_SOURCE_ONLY'),artifact_id='fixture-source')
    g=E.ScientificGraph.create(out,owner='FIXTURE_ONLY',owner_epoch=1,plan=authority)
    def node(name,model,effort,role='implementation'):
        return dict(id=name,semantic=dict(estimand='FIXTURE',information=['METADATA_ONLY'],
            predictive_operation='NONE',learning_operation=name,truth_conditions=['ROUTING_ONLY']),
            unresolved_joint='Fixture routing admission only',owner=dict(id='FIXTURE_WORKER',role=role,model=model,effort=effort,write_scope=[str(out)]),
            required_inputs=[],source_pins=[src],assumptions=['NO_EXTERNAL_DISPATCH'],controls=['POLICY'],
            premise=dict(id=name,version_sha=src['sha256']),output_contract=dict(kind='SOURCE_TEST',scope='FIXTURE'),
            permitted_information=dict(numeric_cases=[],query_inputs=['METADATA']),budget=dict(seconds=1,bytes=1024,fit_calls=0),
            action='CHECK_SOURCE',route='CONTRACT_MISMATCH',required=True,status='OPEN')
    event=dict(op='MODEL_POLICY',payload=dict(policy_id=E.ASTRA_MODEL_POLICY,authority_pin=authority))
    def apply(e,ident):
        return g.apply(e,event_id=ident,expected_revision=g.read()['revision'])
    def rejected(call):
        journal=g.journal.read_bytes()
        try:call()
        except E.GraphError:pass
        else:raise AssertionError('expected policy rejection')
        assert g.journal.read_bytes()==journal
    def job():
        return dict(card_sha=authority['sha256'],source_sha=src['sha256'],input_sha=E.digest('fixture-input'),config_sha=E.digest('fixture-config'))
    with g.writer('FIXTURE_ONLY',1):
        apply(dict(op='NODE',payload=dict(node=node('old','gpt-6.1-sol','high'))),'old-node')
        rejected(lambda:apply(dict(op='NODE',payload=dict(node=node('too-early','gpt-6-astra','low'))),'too-early'))
        checks.append('legacy_policy_still_requires_legacy_implementation_role')
        a=g.begin('old',job(),event_id='old-begin',expected_revision=g.read()['revision'])
        assert a['dispatch_allowed']
        rejected(lambda:apply(event,'switch'))
        checks.append('policy_transition_refused_while_reserved_without_journal_mutation')
        receipt_path=out/'fixture_receipt.json'
        receipt_path.write_text('{"scope":"fixture only; no external dispatch"}\n',encoding='utf-8')
        receipt=E.metadata_pin(receipt_path,scope='FIXTURE_ONLY')
        g.finish(a['attempt']['id'],dict(summary='Fixture cancellation without external dispatch',external_execution_receipt=receipt,
            failure='FAILED_EXECUTION'),[],event_id='old-finish',expected_revision=g.read()['revision'])
        apply(dict(op='NODE',payload=dict(node=node('old-open','gpt-6.1-sol','high'))),'old-open-node')
        apply(event,'switch')
        checks.append('all_role_astra_policy_committed_as_new_event')
        rejected(lambda:apply(dict(op='NODE',payload=dict(node=node('new-sol','gpt-6.1-sol','high'))),'new-sol-node'))
        rejected(lambda:g.begin('old-open',job(),event_id='old-open-begin',expected_revision=g.read()['revision']))
        checks.append('new_sol_declarations_and_legacy_open_admissions_refused')
        for role in ('implementation','scientific_thinking'):
            name='astra-'+role
            apply(dict(op='NODE',payload=dict(node=node(name,'gpt-6-astra','low',role))),name+'-node')
            begun=g.begin(name,job(),event_id=name+'-begin',expected_revision=g.read()['revision'])
            assert begun['dispatch_allowed']
            again=g.begin(name,job(),event_id=name+'-begin',expected_revision=g.read()['revision'])
            assert again['dispatch_allowed'] is False
        checks.append('both_astra_roles_admitted_and_idempotent_begin_never_redispatches')
    replay=g.read()
    assert replay['nodes'][replay['current']['old']]['owner']['model']=='gpt-6.1-sol'
    assert replay['policy']['model_routing_id']==E.ASTRA_MODEL_POLICY
    assert not E._owner_matches_policy(replay,replay['nodes'][replay['current']['old-open']])
    assert 'MODEL_POLICY_REBIND_REQUIRED:old-open' in g._blockers(replay,'old-open',{})
    assert not any('MODEL_POLICY' in b for b in g._blockers(replay,'old',{}))
    checks.append('historical_finished_evidence_not_invalidated_by_owner_policy_only')
    assert (canonical/'events.jsonl').read_bytes()==original_bytes
    result=dict(status='PASS',checks=checks,canonical_revision=new_state['revision'],canonical_head=new_state['head'],
        canonical_journal_unchanged=True,before_source_sha256=hashlib.sha256(before).hexdigest(),
        after_source_sha256=hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest(),fixture_output=str(out),
        scientific_imports=0,scientific_execution=0,canonical_writes=0)
    target=ROOT/'work/research_hub_20261016/nov03_model_policy_check.json'
    with target.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
