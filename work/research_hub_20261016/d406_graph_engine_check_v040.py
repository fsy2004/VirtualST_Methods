"""Public-interface metadata fixtures only; never writes root's research graph."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E


def main():
    start=time.monotonic();checks=[];work=Path(__file__).with_name('d406_graph_engine_fixtures')/uuid.uuid4().hex
    work.mkdir(parents=True,exist_ok=False)
    def ck(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(name,fn,error=E.GraphError):
        try:fn()
        except error:ck(name,True)
        else:raise AssertionError(name)
    def file(name,value):
        p=work/name
        if isinstance(value,(dict,list)):value=json.dumps(value,sort_keys=True)
        p.write_text(value,encoding='utf-8');return p
    H=lambda s:hashlib.sha256(s.encode()).hexdigest()
    plan=E.metadata_pin(file('fixture_contract.md','Constructed plan-reference fixture; not a project PLAN.'),scope='CONSTRUCTED_PLAN_REFERENCE')
    g=E.ScientificGraph.create(work/'graph',owner='ROOT_FIXTURE',owner_epoch=40,plan=plan)
    def node(name,**changes):
        p=E.metadata_pin(file(name+'_source.py','# Constructed source for '+name+'\n'),scope='CONSTRUCTED_SOURCE');p['artifact_id']=name+'_source'
        n=dict(id=name,title=name,semantic=dict(estimand='native_raw_count_MSE',information=['H_ONLY_QUERY','FITTING_COUNTS'],
            predictive_operation='operation.'+name,learning_operation='learning.'+name,truth_conditions=['same_teacher.v1','native_endpoint.v1']),
            unresolved_joint='fixture joint '+name,owner=dict(id='worker_fixture',role='implementation',model='gpt-6.1-sol',effort='high',write_scope=[str(work)]),
            required_inputs=[],source_pins=[p],assumptions=['source_grouping.v1'],controls=['distinct_reference.v1'],premise={'id':'premise.'+name,'version_sha':H(name)},
            output_contract=dict(kind='SOURCE_TEST',scope='scope.'+name),permitted_information=dict(numeric_cases=[],query_inputs=['H']),
            budget=dict(seconds=10,bytes=1024**2,fit_calls=0),action='CHECK_SOURCE',route='INTEGRATION',required=True,status='OPEN',
            compatibility=dict(estimand='native_raw_count_MSE',native_units='raw_count_squared',panel_sha=H('panel'),mask_rule='missing_false_zero_observed',
                query_inputs=['H'],source_weighting='equal_source_original_entry',latent_coordinate_ancestry=H('shared_teacher')))
        n.update(changes);return n
    def apply(op,payload,event=None):
        return g.apply(dict(op=op,payload=payload),event_id=event or uuid.uuid4().hex,expected_revision=g.read()['revision'])
    def register(n):return apply('NODE',dict(node=n))
    def job(n,tag='0'):return dict(card_sha=H('card'+tag),source_sha=n['source_pins'][0]['sha256'],input_sha=H('inputs'+n['id']),config_sha=H('config'+tag))
    def receipt(name,changed=True,failure=None):
        pin=E.metadata_pin(file(name+'_tool.json',dict(synthetic=True,executor='constructed_tool',status='returned')),scope='CONSTRUCTED_TOOL_RECEIPT')
        pin.update(executor='constructed_tool',receipt_id=name)
        value=dict(summary='CONSTRUCTED receipt '+name,external_execution_receipt=pin,spent=dict(seconds=.1,bytes=128,fit_calls=0),
            delta=dict(kind='CONSUMER',changed_load_bearing_prerequisite=changed,before_sha=H('before'),after_sha=H('after'),consumer_consequence='changed fixture consumer',discriminator='old versus repaired interface'))
        if failure:value['failure']=failure
        return value,pin
    def evidence(n,j,pin,name):
        return dict(id=name,kind=n['output_contract']['kind'],scope=n['output_contract']['scope'],source_sha=j['source_sha'],input_sha=j['input_sha'],config_sha=j['config_sha'],
            synthetic=True,tool_receipt=pin,claims=['scoped_correctness'],outputs=[])
    class Crash(Exception):pass
    def crash():raise Crash('injected crash after journal fsync before materialized view')
    with g.writer('ROOT_FIXTURE',40):
        parent=node('COUNT');child=node('GNN');later=node('KL')
        for n in (parent,child,later):register(n)
        def edge(a,b):
            return dict(id=a+'->'+b,producer=a,consumer=b,kind='requires',producer_version=g.read()['current'][a],required_scope='scope.'+a,acceptance='VERIFIED_SCOPED')
        apply('EDGE',dict(edge=edge('COUNT','GNN')));apply('EDGE',dict(edge=edge('GNN','KL')))
        ck('typed_ready_all_parent_scopes_not_fixed_phase_ladder',[a['node_id'] for a in g.ready()['actions'] if a['kind']=='PLANNED_ACTION']==['COUNT'])
        adopt,pin=receipt('adopt_COUNT');ev=evidence(parent,job(parent),pin,'e_COUNT')
        apply('ADOPT_EVIDENCE',dict(node_id='COUNT',evidence=ev))
        ck('existing_matching_receipt_adoption_routes_actual_next_consumer',[a['node_id'] for a in g.ready()['actions'] if a['kind']=='PLANNED_ACTION']==['GNN'])
        j=job(child);admitted=g.begin('GNN',j,event_id='begin_GNN',expected_revision=g.read()['revision'])
        effects=file('external_effect_count.txt','1')  # root fixture, outside engine
        ck('begin_is_metadata_only_not_fake_dispatch',admitted['dispatch_allowed'] and effects.read_text()=='1' and not g.trace()['external_dispatch_performed'])
        repeat=g.begin('GNN',j,event_id='begin_GNN',expected_revision=0)
        ck('same_attempt_never_duplicates_external_effect',not repeat['dispatch_allowed'] and effects.read_text()=='1')
        ck('persisted_RUNNING_is_not_live',g.ready()['actions'][0]['liveness']=='UNKNOWN_NOT_INFERRED_FROM_RUNNING')
        rc,pin=receipt('GNN');ev=evidence(child,j,pin,'e_GNN');oldview=json.loads(g.view.read_text())['revision']
        try:g.finish(admitted['attempt']['id'],rc,[ev],event_id='finish_GNN',expected_revision=g.read()['revision'],after_append=crash)
        except Crash:pass
        ck('crash_after_journal_before_view_replays_state_only',json.loads(g.view.read_text())['revision']==oldview and E.ScientificGraph(g.directory).read()['statuses']['GNN']['status']=='VERIFIED_SCOPED' and effects.read_text()=='1')
        duplicate=g.finish(admitted['attempt']['id'],rc,[ev],event_id='finish_GNN',expected_revision=0)
        ck('finish_event_idempotent_after_crash',duplicate['credit']=='IMPLEMENTATION_RELIABILITY')
        bad=copy.deepcopy(ev);bad['scope']='changed'
        rejects('same_evidence_ID_conflicting_content_rejected',lambda:apply('ADOPT_EVIDENCE',dict(node_id='COUNT',evidence=dict(bad,scope='scope.COUNT'))))
        clash=node('CLASH');register(clash);cj=job(clash);ca=g.begin('CLASH',cj,event_id='bc',expected_revision=g.read()['revision']);cr,cp=receipt('clash')
        rejects('immutable_evidence_ID_conflict_after_valid_contract',lambda:g.finish(ca['attempt']['id'],cr,[evidence(clash,cj,cp,'e_COUNT')],event_id='conflicting_finish',expected_revision=g.read()['revision']),E.Conflict)
        rejects('same_event_ID_different_content_fails',lambda:g.apply(dict(op='NODE',payload=dict(node=node('event_conflict'))),event_id='init',expected_revision=g.read()['revision']),E.Conflict)
        admission=node('ADMISSION_CRASH');register(admission);admission_job=job(admission)
        try:g.begin(admission['id'],admission_job,event_id='admission_crash',expected_revision=g.read()['revision'],after_append=crash)
        except Crash:pass
        ck('crash_during_admission_durable_reservation_never_auto_restarts',not g.begin(admission['id'],admission_job,event_id='admission_crash',expected_revision=0)['dispatch_allowed'])
        # A metadata-only repeat never closes an unresolved scientific joint.
        memo=node('MEMO');register(memo);m=g.begin('MEMO',job(memo),event_id='bm',expected_revision=g.read()['revision'])
        rr,pp=receipt('memo',changed=False)
        out=g.finish(m['attempt']['id'],rr,[evidence(memo,job(memo),pp,'memo')],event_id='fm',expected_revision=g.read()['revision'])
        ck('memo_repeat_is_MAINTENANCE_not_science',out['credit']=='MAINTENANCE' and g.read()['statuses']['MEMO']['status']=='MAINTENANCE')
        renamed=copy.deepcopy(memo);renamed['title']='Fresh branding only'
        register(renamed)
        ck('display_rename_does_not_resurrect_or_change_semantic_object',g.read()['statuses']['MEMO']['status']=='MAINTENANCE')
        ck('maintenance_routes_same_unresolved_joint_without_round_quota',any(a.get('node_id')=='MEMO' and a['kind']=='CHANGE_LOAD_BEARING_PREMISE' for a in g.ready()['actions']))
        sx=copy.deepcopy(parent['semantic']);sy=copy.deepcopy(sx);sx['truth_conditions']=['P'];sy['truth_conditions']=['p']
        ck('case_sensitive_math_concepts_not_conflated',E.semantic_key(sx)!=E.semantic_key(sy))
        sx['truth_conditions']=['KRT19'];sy['truth_conditions']=['krt19']
        ck('species_gene_ID_case_preserved',E.semantic_key(sx)!=E.semantic_key(sy))
        sx['truth_conditions']=['Ｐ'];sy['truth_conditions']=['P']
        ck('compatibility_unicode_not_automatically_aliased',E.semantic_key(sx)!=E.semantic_key(sy))
        # Multi-parent search prevents GoT-style right-biased information overwrite.
        merge=node('SHARED_INTERFACE');merge.update(status='VERIFIED_SCOPED',valid=True,evidence_refs=['e_COUNT'])
        proposal=g.propose_merge(['COUNT','GNN'],merge,operator='abstract_shared_operation')
        ck('multi_parent_abstraction_clears_inherited_validity',proposal['child']['status']=='OPEN' and 'valid' not in proposal['child'] and 'evidence_refs' not in proposal['child'])
        apply('MERGE',dict(parents=['COUNT','GNN'],child=merge,operator='abstract_shared_operation'))
        ck('merge_child_OPEN_no_inherited_scoped_verification',g.read()['statuses']['SHARED_INTERFACE']['status']=='OPEN')
        querybad=node('QUERY_RNA');querybad['compatibility']['query_inputs']=['H','QUERY_RNA_TOTAL'];querybad['permitted_information']['query_inputs']=['H','QUERY_RNA_TOTAL'];register(querybad)
        rejects('merge_H_only_with_query_RNA_total_rejected',lambda:g.propose_merge(['COUNT','QUERY_RNA'],node('badmerge')))
        estimandbad=node('COMPOSITION');estimandbad['semantic']['estimand']='composition_fraction';estimandbad['compatibility']['estimand']='composition_fraction';register(estimandbad)
        rejects('merge_native_count_with_composition_rejected',lambda:g.propose_merge(['COUNT','COMPOSITION'],node('badmerge2')))
        inconsistent=node('inconsistent_child');inconsistent['permitted_information']['query_inputs']=['H','QUERY_RNA_TOTAL']
        rejects('merge_child_cannot_hide_extra_query_inputs_in_other_field',lambda:g.propose_merge(['COUNT','GNN'],inconsistent))
        ck('retain_incomparable_keeps_both_without_scalar_rank',g.propose_merge(['COUNT','COMPOSITION'],operator='retain_incomparable')['scalar_ranking'] is None)
        latent=node('OTHER_LABELS');latent['compatibility']['latent_coordinate_ancestry']=H('other teacher');register(latent)
        rejects('latent_label_ancestry_not_spliced',lambda:g.propose_merge(['COUNT','OTHER_LABELS'],node('badlabels')))
        critic=node('CRITIC',action='DERIVE');proposal=g.propose_merge(['COUNT','OTHER_LABELS'],critic,operator='counterexample_join')
        ck('counterexample_join_retains_alignment_obligation_no_tensor_merge',bool(proposal['child']['proof_obligations']) and proposal['child']['search_origin']['not_an_ensemble'])
        # A live source/receipt can become stale WITHOUT a version event yet.
        lp=node('LIVE_PARENT');lc=node('LIVE_CHILD');lg=node('LIVE_GRANDCHILD')
        for n in (lp,lc,lg):register(n)
        apply('EDGE',dict(edge=edge(lp['id'],lc['id'])));apply('EDGE',dict(edge=edge(lc['id'],lg['id'])))
        lpr,lpp=receipt('live_parent');apply('ADOPT_EVIDENCE',dict(node_id=lp['id'],evidence=evidence(lp,job(lp),lpp,'live_parent_e')))
        lcr,lcp=receipt('live_child');apply('ADOPT_EVIDENCE',dict(node_id=lc['id'],evidence=evidence(lc,job(lc),lcp,'live_child_e')))
        lgj=job(lg);lga=g.begin(lg['id'],lgj,event_id='blg',expected_revision=g.read()['revision'])
        livepath=Path(lp['source_pins'][0]['path']);original_text=livepath.read_text();livepath.write_text('changed outside graph\n')
        ck('live_pin_change_seen_without_trusting_stale_verified_status',any(a.get('node_id')==lp['id'] and a['kind']=='REBIND_STALE_PREREQUISITE' for a in g.ready()['actions']))
        lgr,lgp=receipt('live_grandchild');last=g.finish(lga['attempt']['id'],lgr,[evidence(lg,lgj,lgp,'live_grandchild_e')],event_id='flg',expected_revision=g.read()['revision'])
        ck('stale_ancestor_during_attempt_cannot_promote_finished_child',last['status']['status']=='INVALIDATED')
        livepath.write_text(original_text);Path(lpp['path']).write_text('changed prior tool receipt\n')
        ck('changed_parent_receipt_invalidates_effective_scope_transitively',any(a.get('node_id')==lc['id'] and a['kind']=='REBIND_STALE_PREREQUISITE' for a in g.ready()['actions']))
        # Changed source versions invalidate multiple descendants, retaining history.
        changed=copy.deepcopy(parent);changed['premise']['version_sha']=H('new premise');changed['source_pins'][0]['sha256']=H('new immutable source metadata')
        changed['source_pins'][0].pop('path');changed['source_pins'][0].pop('bytes')
        register(changed)
        ck('changed_parent_transitively_invalidates_current_claims',all(g.read()['statuses'][x]['status']=='INVALIDATED' for x in ('GNN','KL','SHARED_INTERFACE')) and 'e_GNN' in g.read()['evidence'])
        ck('stale_parent_routes_narrow_rebinding',any(a['kind']=='REBIND_STALE_PREREQUISITE' and a.get('node_id')=='GNN' for a in g.ready()['actions']))
        # Exact failure taxonomy and explicit fair opportunity extension.
        failed=node('ADEQUACY');register(failed);aj=job(failed,'a');a=g.begin('ADEQUACY',aj,event_id='ba',expected_revision=g.read()['revision'])
        rr,pp=receipt('adequacy',failure='OPTIMIZATION_INCOMPLETE');ae=evidence(failed,aj,pp,'adequacy_e')
        g.finish(a['attempt']['id'],rr,[ae],event_id='fa',expected_revision=g.read()['revision'])
        rename=copy.deepcopy(failed);rename['title']='New name';rename['budget']['seconds']=20
        rejects('budget_only_unapproved_failed_branch_cannot_resurrect',lambda:register(rename))
        approved=dict(root_owner='ROOT_FIXTURE',prior_attempt_id=a['attempt']['id'],new_card_sha=H('newcard'),new_config_sha=H('newconfig'),
            all_arms_matched=True,before_held_scores=True,evidence_refs=['adequacy_e'],root_receipt=pp)
        apply('REOPEN_OPPORTUNITY',dict(node=rename,authorization=approved))
        ck('explicit_root_all_arm_new_card_extension_keeps_hypothesis',g.read()['statuses']['ADEQUACY']['status']=='OPEN' and g.trace('ADEQUACY')['attempts'][0]['receipt']['failure']=='OPTIMIZATION_INCOMPLETE')
        j2=dict(aj,card_sha=H('newcard'),config_sha=H('newconfig'));a2=g.begin('ADEQUACY',j2,event_id='ba2',expected_revision=g.read()['revision'])
        r2,p2=receipt('adequacy2');done=g.finish(a2['attempt']['id'],r2,[evidence(rename,j2,p2,'adequacy2_e')],event_id='fa2',expected_revision=g.read()['revision'])
        ck('fitting_opportunity_success_is_optimizer_credit_not_science',done['credit']=='OPTIMIZER_RELIABILITY' and all(v=='ACTIVE_UNPROVEN' for v in done['goals'].values()))
        budget=node('BUDGET',budget=dict(seconds=.01,bytes=1024,fit_calls=0));register(budget);bj=job(budget);ba=g.begin('BUDGET',bj,event_id='bbudget',expected_revision=g.read()['revision'])
        brr,bpp=receipt('budget');bres=g.finish(ba['attempt']['id'],brr,[evidence(budget,bj,bpp,'budget_e')],event_id='fbudget',expected_revision=g.read()['revision'])
        ck('budget_exhaustion_retains_receipt_not_maturity',bres['status']['status']=='FAILED' and g.trace('BUDGET')['attempts'][0]['receipt']['budget_exhausted'])
        invalidloss=node('INVALID_SCIENCE_LOSS');register(invalidloss);ij=job(invalidloss);ia=g.begin(invalidloss['id'],ij,event_id='bis',expected_revision=g.read()['revision']);ir,ip=receipt('not_scientific',failure='SCIENTIFIC_LOSS')
        rejects('source_test_failure_not_mislabeled_scientific_loss',lambda:g.finish(ia['attempt']['id'],ir,[evidence(invalidloss,ij,ip,'invalidloss_e')],event_id='fis',expected_revision=g.read()['revision']))
        # Real tiny source construction: old input -> NEW actually tested source.
        repair=node('REPAIR',action='REPAIR_SOURCE');register(repair);rjob=job(repair,'repair');rstart=g.begin('REPAIR',rjob,event_id='begin_repair',expected_revision=g.read()['revision'])
        before_path=Path(repair['source_pins'][0]['path']);before_ref=E.metadata_pin(file('repair_before_snapshot.py',before_path.read_text()),scope='IMMUTABLE_CONSTRUCTED_BEFORE_SOURCE')
        before_path.write_text("print('constructed_new_source_pass')\n")
        actual_python=subprocess.run([sys.executable,str(before_path)],cwd=ROOT,capture_output=True,text=True,timeout=5)
        ck('source_repair_fixture_actually_tests_new_Python',actual_python.returncode==0 and actual_python.stdout.strip()=='constructed_new_source_pass')
        after=E.metadata_pin(before_path,scope='CONSTRUCTED_PRODUCED_SOURCE');after['artifact_id']=repair['source_pins'][0]['artifact_id']
        testpin=E.metadata_pin(file('repair_actual_test.json',dict(synthetic=True,source_sha256=after['sha256'],returncode=actual_python.returncode,stdout=actual_python.stdout)),scope='ACTUAL_CONSTRUCTED_PYTHON_TEST')
        testpin.update(executor='subprocess.fixture',receipt_id='actual_repair_test')
        produced=copy.deepcopy(repair);produced['source_pins']=[after]
        rr=dict(summary='actual constructed code repaired and tested',external_execution_receipt=testpin,spent=dict(seconds=.1,bytes=128,fit_calls=0),
            delta=dict(kind='CONSUMER',changed_load_bearing_prerequisite=True,before_sha=rjob['source_sha'],after_sha=after['sha256'],consumer_consequence='new actual fixture consumer',discriminator='old versus repaired code'),
            output_source_binding=dict(before_sha=rjob['source_sha'],after_sha=after['sha256'],before_ref=before_ref,output_pin=after,
                validation_receipt=testpin,tested_source_pointer=['source_sha256'],produced_node=produced))
        re=evidence(repair,rjob,testpin,'repair_new_e');re['source_sha']=after['sha256'];re['outputs']=[after]
        repair_result=g.finish(rstart['attempt']['id'],rr,[re],event_id='finish_repair',expected_revision=g.read()['revision'])
        newversion=g.read()['current']['REPAIR']
        ck('construction_finish_binds_NEW_source_and_revalidated_version',repair_result['status']['status']=='VERIFIED_SCOPED' and newversion!=rstart['attempt']['node_version'] and g.read()['evidence']['repair_new_e']['operation_version']==newversion)
        ck('construction_keeps_old_input_attempt_and_new_output_identity',g.trace('REPAIR')['attempts'][0]['job']['source_sha']==rjob['source_sha'] and g.trace('REPAIR')['attempts'][0]['produced_version']==newversion)
        ck('source_repair_admission_retry_reconciles_old_version_no_effect',not g.begin('REPAIR',rjob,event_id='begin_repair',expected_revision=0)['dispatch_allowed'])
        rejects('ordinary_frozen_CHECK_cannot_use_construction_source_override',lambda:g.finish(ia['attempt']['id'],dict(rr,delta=rr['delta']),[re],event_id='illegal_source_override',expected_revision=g.read()['revision']))
        # Same construction binding must NOT hide an unrelated changed parent.
        parent2=node('REPAIR_PARENT');register(parent2);pr,pp=receipt('repair_parent');apply('ADOPT_EVIDENCE',dict(node_id=parent2['id'],evidence=evidence(parent2,job(parent2),pp,'repair_parent_e')))
        badrepair=node('REPAIR_STALE_PARENT',action='REPAIR_SOURCE');register(badrepair);apply('EDGE',dict(edge=edge(parent2['id'],badrepair['id'])))
        bj=job(badrepair,'repair_stale');bs=g.begin(badrepair['id'],bj,event_id='begin_badrepair',expected_revision=g.read()['revision'])
        path=Path(badrepair['source_pins'][0]['path']);old=E.metadata_pin(file('stale_repair_before.py',path.read_text()),scope='IMMUTABLE_BEFORE')
        path.write_text("print('new but upstream invalid')\n");newpin=E.metadata_pin(path,scope='CONSTRUCTED_PRODUCED_SOURCE');newpin['artifact_id']=badrepair['source_pins'][0]['artifact_id']
        checkpin=E.metadata_pin(file('stale_repair_check.json',dict(synthetic=True,source_sha256=newpin['sha256'])),scope='CONSTRUCTED_SOURCE_TEST_ONLY');checkpin.update(executor='fixture',receipt_id='stale_repair')
        Path(parent2['source_pins'][0]['path']).write_text('unrelated parent changed\n')
        newnode=copy.deepcopy(badrepair);newnode['source_pins']=[newpin]
        rb=copy.deepcopy(rr);rb.update(external_execution_receipt=checkpin)
        rb['delta'].update(before_sha=bj['source_sha'],after_sha=newpin['sha256'])
        rb['output_source_binding']=dict(before_sha=bj['source_sha'],after_sha=newpin['sha256'],before_ref=old,output_pin=newpin,validation_receipt=checkpin,tested_source_pointer=['source_sha256'],produced_node=newnode)
        be=evidence(badrepair,bj,checkpin,'stale_repair_e');be['source_sha']=newpin['sha256'];be['outputs']=[newpin]
        invalidated=g.finish(bs['attempt']['id'],rb,[be],event_id='finish_badrepair',expected_revision=g.read()['revision'])
        ck('construction_output_does_not_bypass_stale_unrelated_parent',invalidated['status']['status']=='INVALIDATED')
        real=node('REAL',action='REAL_FIT',budget=dict(seconds=10,bytes=1024**2,fit_calls=1));register(real)
        rj=dict(job(real,'r'),protocol_id='fixture_prospective');auth=dict(real_fit_protocols=['fixture_prospective'],card_sha=rj['card_sha'])
        ra=g.begin('REAL',rj,event_id='br',expected_revision=g.read()['revision'],authorization=auth)
        rejects('real_fit_same_card_source_inputs_cannot_reenter_new_ordinal',lambda:g.begin('REAL',rj,event_id='br2',expected_revision=g.read()['revision'],authorization=auth,ordinal=2),E.ReplayRefused)
        # No real action executed: reservation and reconciliation metadata only.
        ck('real_fit_resume_only_reconciles_no_automatic_effect',not g.begin('REAL',rj,event_id='br',expected_revision=0,authorization=auth)['dispatch_allowed'])
        sealed=node('SEALED');sealed['permitted_information']['numeric_cases']=['C1'];register(sealed)
        rejects('sealed_numeric_case_cannot_begin',lambda:g.begin('SEALED',job(sealed),event_id='bs',expected_revision=g.read()['revision']))
        sample=evidence(child,j,pin,'fake_scientific');sample['claims']=['real_gain_ge_20percent']
        rejects('synthetic_source_gain_cannot_complete_scientific_goals',lambda:E.validate_evidence(sample))
        rejects('source_scope_evidence_cannot_promote_goal',lambda:g.goal_review('real_gain_ge_20percent',['e_GNN'],event_id='goal',expected_revision=g.read()['revision']))
        ck('both_scientific_goals_remain_active_unproven',all(v=='ACTIVE_UNPROVEN' for v in g.read()['goals'].values()))
        # Stale CAS and same-ID conflict cannot corrupt durable history.
        rejects('stale_expected_revision_rejected',lambda:g.apply(dict(op='NODE',payload=dict(node=node('CAS'))),event_id='cas',expected_revision=0),E.Conflict)
    rejects('wrong_root_owner_cannot_write',lambda:wrong_owner(g),E.WriterConflict)
    # Real cross-process OS lease, not only same-instance bookkeeping.
    script="from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph; import time; from pathlib import Path; g=ScientificGraph("+repr(str(g.directory))+");\nwith g.writer('ROOT_FIXTURE',40):\n Path("+repr(str(work/'locked.txt'))+").write_text('locked'); time.sleep(.8)"
    childproc=subprocess.Popen([sys.executable,'-c',script],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    until=time.monotonic()+5
    while not (work/'locked.txt').exists() and childproc.poll() is None and time.monotonic()<until:time.sleep(.02)
    try:rejects('exclusive_actual_writer_cross_process',lambda:wrong_owner(g,'ROOT_FIXTURE'),E.WriterConflict)
    finally:
        try:childproc.communicate(timeout=5)
        except subprocess.TimeoutExpired:childproc.kill();childproc.communicate()
    ck('owned_fixture_writer_child_terminal',childproc.returncode==0)
    # Journal corruption is retained and fails closed, never auto-truncated.
    journal=work/'corrupt';journal.mkdir();(journal/'events.jsonl').write_bytes(g.journal.read_bytes()+b'{"partial":')
    rejects('partial_corrupt_journal_fails_closed',lambda:E.ScientificGraph(journal).read(),E.CorruptJournal)
    rejects('array_model_path_never_hashed',lambda:E.metadata_pin(work/'never_opened.npy',scope='forbidden'))
    # Typed REAL negatives/adaptive observations: no heterogeneous metric escape.
    comparison=dict(protocol_sha=H('protocol'),panel_sha=H('panel'),information_sha=H('H'),reference_identity=H('distinct reference'),candidate_source_sha=H('cand'),reference_source_sha=H('ref'),
        estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',
        candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',
        candidate_by_group={'p1':12.,'p2':15.},reference_by_group={'p1':10.,'p2':10.},prospective=False)
    mp=E.metadata_pin(file('adaptive_negative.json',dict(synthetic=False,kind='REAL_DEVELOPMENT',comparison=comparison)),scope='CONSTRUCTED_FAKE_MACHINE_SCHEMA_ONLY')
    mp.update(executor='fixture_schema_emitter',receipt_id='negative_schema')
    real_e=dict(id='real_shape_fixture',kind='REAL_DEVELOPMENT',scope='typed_negative_schema',source_sha=H('s'),input_sha=H('i'),config_sha=H('c'),synthetic=False,tool_receipt=mp,claims=[],outputs=[],comparison=comparison)
    # Validation exercise only: NEVER journal/promote this invented REAL-shaped record.
    ck('typed_negative_development_schema_allows_loss_without_gain',E.compare_raw_count_metrics(comparison)['relative_gain']<0 and E.validate_evidence(real_e)['kind']=='REAL_DEVELOPMENT')
    mixed=copy.deepcopy(real_e);mixed['comparison']['reference_metric']='PCC'
    rejects('unclaimed_negative_REAL_still_rejects_MSE_PCC_comparison',lambda:E.validate_evidence(mixed))
    mismatch=copy.deepcopy(real_e);mismatch['comparison']['candidate_by_group']['p1']=1.
    rejects('numeric_evidence_must_match_pinned_machine_receipt',lambda:E.validate_evidence(mismatch))
    # Ownership continuation is explicit, single-successor, same journal only.
    with g.writer('ROOT_FIXTURE',40):
        state=g.read();transfer=dict(schema='d406.scientific_graph.owner_transfer.v1',old_actual_owner='ROOT_FIXTURE',new_actual_owner='SUCCESSOR_FIXTURE',
            old_epoch=40,new_epoch=41,graph_directory=str(g.directory),prior_journal_head=state['head'],
            verified_single_successor=True,successor_verified_ready=True,final_ack_dispatched=False,predecessor_allstop_after_event=True)
        prepared=E.metadata_pin(file('prepared_transfer.json',transfer),scope='CONSTRUCTED_TRANSFER_ONLY')
        rejects('prepared_undispatched_FINAL_ACK_does_not_transfer_owner',lambda:g.transfer_owner('SUCCESSOR_FIXTURE',41,prepared,event_id='transfer',expected_revision=state['revision']))
        transfer['final_ack_dispatched']=True;actual=E.metadata_pin(file('fixture_transfer_ack.json',transfer),scope='CONSTRUCTED_TRANSFER_ONLY')
        outcome=g.transfer_owner('SUCCESSOR_FIXTURE',41,actual,event_id='transfer',expected_revision=state['revision'])
        rejects('predecessor_open_lease_allstop_immediately_after_transfer',lambda:apply('NODE',dict(node=node('old_forbidden'))),E.WriterConflict)
    rejects('old_actual_owner_cannot_reacquire_after_transfer',lambda:wrong_owner(g,'ROOT_FIXTURE'),E.WriterConflict)
    with g.writer('SUCCESSOR_FIXTURE',41):
        prior_count=len(g.read()['attempts'])
        reused=g.begin('REAL',rj,event_id='br',expected_revision=0,authorization=auth)
        ck('successor_same_graph_no_duplicate_attempt_or_effect',not reused['dispatch_allowed'] and len(g.read()['attempts'])==prior_count and effects.read_text()=='1' and g.read()['owner']=='SUCCESSOR_FIXTURE')
    cli=subprocess.run([sys.executable,str(Path(E.__file__)),'ready','--directory',str(g.directory)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=5)
    ck('CLI_ready_reads_same_persistent_graph_without_dispatch',cli.returncode==0 and json.loads(cli.stdout)['external_dispatch_performed'] is False)
    result=dict(schema='d406.scientific_graph_engine_fixture.v1',status='PASS',checks=checks,count=len(checks),
        elapsed_seconds=time.monotonic()-start,fixture_directory=str(work),root_primary_graph_writes=False,
        actual_agent_dispatch=False,actual_real_fit=False,model_or_array_reads=False,
        actual_owner_transfer_or_chat_creation=False,
        scientific_goals='BOTH_ACTIVE_UNPROVEN',source_sha256=hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(__file__).with_name('d406_graph_engine_result_v040.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


def wrong_owner(graph,owner='FOREIGN'):
    with graph.writer(owner,40):pass


if __name__=='__main__':main()
