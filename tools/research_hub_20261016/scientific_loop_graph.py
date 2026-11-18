"""Persistent research-control graph, NOT a molecular graph or an executor.

Original stdlib implementation. Root owns one PLAN and actual dispatch. This
module plans metadata, durably reserves attempts, and accepts pinned receipts;
it never invokes a model/tool/fit, restarts a process, or reads research arrays.
Journal replay runs only deterministic state reducers, never external effects.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import unicodedata
import uuid

EVIDENCE_KINDS={'PRIMARY_READ','DERIVATION','SOURCE_TEST','RESOURCE','REAL_DEVELOPMENT','REAL_CONFIRMATION'}
FAILURES={'FAILED_EXECUTION','INVALID_EVALUATION','OPTIMIZATION_INCOMPLETE','SCIENTIFIC_LOSS','ASSUMPTION_REFUTED','RESOURCE_NOT_ADMITTED'}
NODE_STATES={'OPEN','HELD','PARKED','RUNNING','VERIFIED_SCOPED','INVALIDATED','FAILED','MAINTENANCE'}
DEPENDENCIES={'requires','source','assumption','control','shares_teacher','derived_from'}
FEEDBACK={'refutes_assumption','repairs_failure','equivalent_to','resurrected_by','separates','redirects_joint','invalidates_evaluation','contrasts_with'}
SEARCH_OPERATORS={'compatible_merge','abstract_shared_operation','counterexample_join','transport_operation',
    'refine_whole_operation','retain_incomparable','resurrect_by_changed_premise'}
ROUTES=('STALE_PARENT','CONTRACT_MISMATCH','MATH_COUNTEREXAMPLE','MISSING_DISTINCT_CONTROL',
        'OPTIMIZATION_FAILURE','RESOURCE_FAILURE','REAL_NEGATIVE','CONSTRUCTION','INTEGRATION','REAL_DISCRIMINATION')
FAILURE_ROUTE={'FAILED_EXECUTION':'CONTRACT_MISMATCH','INVALID_EVALUATION':'CONTRACT_MISMATCH',
    'OPTIMIZATION_INCOMPLETE':'OPTIMIZATION_FAILURE','SCIENTIFIC_LOSS':'REAL_NEGATIVE',
    'ASSUMPTION_REFUTED':'MATH_COUNTEREXAMPLE','RESOURCE_NOT_ADMITTED':'RESOURCE_FAILURE'}
META_SUFFIX={'.py','.md','.json','.jsonl','.txt','.toml','.yaml','.yml'}
MAX_METADATA=8*1024**2


class GraphError(ValueError):pass
class Conflict(GraphError):pass
class WriterConflict(GraphError):pass
class ReplayRefused(GraphError):pass
class CorruptJournal(GraphError):pass


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def _copy(value):return copy.deepcopy(value)
def _sha(value):return isinstance(value,str) and bool(re.fullmatch('[0-9a-f]{64}',value))
def _source_identities(node):
    values=sorted(p['sha256'] for p in node['source_pins'])
    return values+[digest(values)]


def semantic_key(semantic):
    """Case-preserving stable concept IDs, NOT semantic equivalence inference.

    Caller supplies stable concept IDs, never display titles or free expressions.
    Only NFC and whitespace normalization apply. P/p, species/gene case and
    compatibility Unicode forms stay distinct. Explicit equivalence needs root
    derivation/equivalent_to evidence; it is never inferred by this key.
    """
    required={'estimand','information','predictive_operation','learning_operation','truth_conditions'}
    if not isinstance(semantic,dict) or set(semantic)!=required:raise GraphError('complete canonical semantic object required')
    def norm(v):
        if isinstance(v,str):
            x=unicodedata.normalize('NFC',v).strip()
            return re.sub(r'\s+',' ',x)
        if isinstance(v,list):return sorted(set(norm(x) for x in v))
        raise GraphError('semantic fields must be nonempty strings or lists of stable IDs')
    normalized={k:norm(v) for k,v in semantic.items()}
    if any(not v for v in normalized.values()):raise GraphError('empty semantic field')
    return digest(normalized)


def metadata_pin(path,*,scope,maximum=MAX_METADATA):
    """Hash bounded source/metadata only; never original arrays/models/weights."""
    path=Path(path).resolve()
    if path.suffix.lower() not in META_SUFFIX or not path.is_file() or path.is_symlink():raise GraphError('bounded metadata/source regular file required')
    before=path.stat()
    if before.st_size>maximum:raise GraphError('metadata size cap exceeded')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise Conflict('metadata mutated while hashing')
    return dict(path=str(path),sha256=h.hexdigest(),bytes=after.st_size,scope=scope)


def _verify_pin(pin):
    if not _sha(pin.get('sha256')) or not pin.get('scope'):raise GraphError('pin hash/scope required')
    if pin.get('path'):
        actual=metadata_pin(pin['path'],scope=pin['scope'])
        if actual['sha256']!=pin['sha256'] or ('bytes' in pin and actual['bytes']!=pin['bytes']):raise Conflict('stale metadata/source pin: '+pin['path'])


def _premise(node):
    pins=lambda values:sorted((dict(sha256=p['sha256'],scope=p['scope']) for p in values),key=lambda p:(p['sha256'],p['scope']))
    return digest(dict(semantic=semantic_key(node['semantic']),inputs=pins(node['required_inputs']),source=pins(node['source_pins']),
        assumptions=node['assumptions'],controls=node['controls'],premise=node['premise']))


LEGACY_MODEL_ROUTING={'implementation':('gpt-6.1-sol','high'),'scientific_thinking':('gpt-6-astra','low')}
ASTRA_MODEL_POLICY='ASTRA_LOW_ALL_ROLES_20261102'
ASTRA_HIGH_MODEL_POLICY='ASTRA_HIGH_ALL_ROLES_20261108'
ASTRA_62_XHIGH_MODEL_POLICY='ASTRA_62_XHIGH_ALL_ROLES_20261118'
MODEL_POLICY_ROUTING={ASTRA_MODEL_POLICY:('gpt-6-astra','low'),
                      ASTRA_HIGH_MODEL_POLICY:('gpt-6-astra','high'),
                      ASTRA_62_XHIGH_MODEL_POLICY:('gpt-6.2-astra','xhigh')}


def _owner_matches_policy(state,node):
    owner=node['owner'];role=owner.get('role')
    expected=MODEL_POLICY_ROUTING.get(state['policy'].get('model_routing_id'),LEGACY_MODEL_ROUTING.get(role))
    return role in LEGACY_MODEL_ROUTING and (owner.get('model'),owner.get('effort'))==expected


def _node(node):
    node=_copy(node)
    required={'id','semantic','unresolved_joint','owner','required_inputs','source_pins','assumptions','controls',
        'premise','output_contract','permitted_information','budget','action','route','required','status'}
    if not isinstance(node,dict) or not required<=set(node):raise GraphError('node contract incomplete')
    if not node['id'] or not node['unresolved_joint'] or not node['premise']:raise GraphError('stable node/joint/premise required')
    node['semantic_key']=semantic_key(node['semantic'])
    if node['status'] not in {'OPEN','HELD','PARKED'} or node['route'] not in ROUTES:raise GraphError('initial state/route')
    owner=node['owner']
    # Parse both historical and new declarations; the event-ordered reducer
    # enforces the policy active at admission without rewriting old node hashes.
    if owner.get('role') not in LEGACY_MODEL_ROUTING or (owner.get('model'),owner.get('effort')) not in (LEGACY_MODEL_ROUTING.get(owner.get('role')),*MODEL_POLICY_ROUTING.values()):raise GraphError('declared project model/role; no fallback')
    if not owner.get('id') or not isinstance(owner.get('write_scope'),list):raise GraphError('actual worker identity/write scope required')
    if node['output_contract'].get('kind') not in EVIDENCE_KINDS or not node['output_contract'].get('scope'):raise GraphError('typed output evidence contract')
    if node['action'] not in ('READ_PRIMARY','DERIVE','REPAIR_SOURCE','CHECK_SOURCE','RESOURCE_PROBE','REAL_FIT','WHOLE_RECONSTRUCTION'):raise GraphError('typed action required')
    if type(node['required']) is not bool:raise GraphError('required joint flag')
    for key in ('seconds','bytes','fit_calls'):
        if type(node['budget'].get(key)) not in (int,float) or not math.isfinite(node['budget'][key]) or node['budget'][key]<0:raise GraphError('bounded numeric work budget')
    for p in node['required_inputs']+node['source_pins']:
        if not p.get('artifact_id') or not p.get('scope') or not _sha(p.get('sha256')):raise GraphError('immutable input/source artifact pin required')
    if not isinstance(node['permitted_information'].get('numeric_cases',[]),list):raise GraphError('information contract')
    if node.get('compatibility') and sorted(node['compatibility'].get('query_inputs',[]))!=sorted(node['permitted_information'].get('query_inputs',[])):
        raise GraphError('declared query information conflicts with compatibility contract')
    node['premise_key']=_premise(node)
    node['version']=digest({k:v for k,v in node.items() if k not in ('version','title','label','notes')})
    return node


def validate_evidence(evidence,*,verify_files=True):
    e=_copy(evidence)
    required={'id','kind','scope','source_sha','input_sha','config_sha','synthetic','tool_receipt','claims','outputs'}
    if not isinstance(e,dict) or not required<=set(e) or e['kind'] not in EVIDENCE_KINDS:raise GraphError('typed evidence contract')
    if not e['id'] or not e['scope'] or type(e['synthetic']) is not bool:raise GraphError('evidence scope/synthetic identity')
    for k in ('source_sha','input_sha','config_sha'):
        if not _sha(e[k]):raise GraphError('exact evidence provenance '+k)
    if not isinstance(e['claims'],list) or any(c not in ('scoped_correctness','load_bearing_construction','useful_operation','real_gain_ge_20percent') for c in e['claims']):raise GraphError('typed claims only; no LLM scores')
    if not e['tool_receipt'].get('executor') or not e['tool_receipt'].get('receipt_id'):raise GraphError('actual external tool/agent receipt identity required')
    if verify_files:
        _verify_pin(e['tool_receipt'])
        for p in e['outputs']:_verify_pin(p)
    scientific=bool(set(e['claims'])&{'useful_operation','real_gain_ge_20percent'})
    if e['kind'] in ('REAL_DEVELOPMENT','REAL_CONFIRMATION'):
        compare_raw_count_metrics(e.get('comparison',{}))
        if e['synthetic']:raise GraphError('REAL comparison evidence cannot be synthetic')
        if type(e['comparison'].get('prospective')) is not bool:raise GraphError('prospective/adaptive observation scope must be explicit')
        if e['kind']=='REAL_CONFIRMATION' and e['comparison']['prospective'] is not True:raise GraphError('confirmation requires prospective protocol')
        if verify_files:
            machine=json.loads(Path(e['tool_receipt']['path']).read_text(encoding='utf-8'))
            if machine.get('synthetic') is not False or machine.get('kind')!=e['kind'] or machine.get('comparison')!=e['comparison']:
                raise GraphError('real metric record must exactly match pinned machine receipt, including negative/adaptive outcomes')
    if scientific:
        if e['kind']!='REAL_CONFIRMATION' or e['synthetic']:raise GraphError('source/math/resource/development/synthetic evidence cannot establish scientific goals')
        comparison=compare_raw_count_metrics(e['comparison'])
        contract=e['comparison']
        if not all(contract.get(k) is True for k in ('prospective','independent_groups','strongest_distinct_reference','matched_information','adequate_fitting','controls_complete')):raise GraphError('scientific comparison qualification missing')
        if 'real_gain_ge_20percent' in e['claims'] and comparison['relative_gain']<.20:raise GraphError('raw grouped gain below20percent')
        if verify_files:
            machine=json.loads(Path(e['tool_receipt']['path']).read_text(encoding='utf-8'))
            if machine.get('synthetic') is not False or machine.get('kind')!=e['kind'] or machine.get('comparison')!=contract:
                raise GraphError('scientific numeric record must match pinned machine receipt; no invented text metrics')
    return e


def compare_raw_count_metrics(comparison):
    """Typed machine-produced group metrics, never heterogeneous averages."""
    c=comparison
    for k in ('protocol_sha','panel_sha','information_sha','reference_identity','candidate_source_sha','reference_source_sha'):
        if not _sha(c.get(k)):raise GraphError('frozen comparative identity '+k)
    if c.get('estimand')!='native_raw_count_MSE' or c.get('units')!='raw_count_squared' or c.get('direction')!='lower' or c.get('aggregation')!='equal_independent_group_mean' or c.get('group_unit') not in ('patient','source','donor') or c.get('target_transform')!='none':raise GraphError('incomparable scientific metric units/estimand/grouping')
    if any(c.get(k)!='native_raw_count_MSE' for k in ('candidate_metric','reference_metric')) or any(c.get(k)!='raw_count_squared' for k in ('candidate_units','reference_units')):raise GraphError('candidate/reference metric family and units must match; no MSE/PCC averaging')
    a,b=c.get('candidate_by_group'),c.get('reference_by_group')
    if not isinstance(a,dict) or not a or set(a)!=set(b or {}):raise GraphError('same prespecified independent groups required')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in list(a.values())+list(b.values())):raise GraphError('finite raw MSE values')
    aa=sum(a.values())/len(a);bb=sum(b.values())/len(b)
    if bb<=0:raise GraphError('nonpositive reference MSE cannot prove relative gain')
    return dict(candidate_mean=aa,reference_mean=bb,relative_gain=(bb-aa)/bb,groups=len(a),units=c['units'])


def _empty():
    return dict(schema='d406.scientific_loop_graph.v1',revision=0,head='0'*64,owner=None,owner_epoch=0,plan=None,
        nodes={},current={},statuses={},edges={},evidence={},artifacts={},attempts={},consumed_runs={},events={},
        goals={'useful_operation':'ACTIVE_UNPROVEN','real_gain_ge_20percent':'ACTIVE_UNPROVEN'},
        policy={'sealed_numeric_cases':['C1','E1','F1','G2','H1'],'forbidden_protocols':['old44','S0']})


def _descendants(state,root):
    seen={root};todo=[root]
    while todo:
        x=todo.pop()
        for edge in state['edges'].values():
            if edge['kind'] in DEPENDENCIES and edge['producer']==x and edge['consumer'] not in seen:seen.add(edge['consumer']);todo.append(edge['consumer'])
    return sorted(seen)


def _invalidate(state,node_id,reason):
    for x in _descendants(state,node_id):
        if x in state['current']:state['statuses'][x]=dict(status='INVALIDATED',reason=reason)


def _reduce(state,event):
    """Pure deterministic journal reducer. NO files/tools/processes/clock."""
    op=event['op'];p=event['payload']
    if op=='INIT':
        if state['owner'] is not None:raise Conflict('already initialized')
        state.update(owner=p['owner'],owner_epoch=p['epoch'],plan=p['plan'])
    elif op=='NODE':
        node=p['node'];key=node['id'];old=state['nodes'].get(state['current'].get(key,''))
        if not _owner_matches_policy(state,node):raise GraphError('node owner conflicts with event-ordered model policy')
        if old and old['version']==node['version']:return
        if old and old['version']!=node['version']:
            status=state['statuses'][key]['status']
            if status in ('FAILED','PARKED','MAINTENANCE') and old['premise_key']==node['premise_key']:raise GraphError('branch resurrection needs a changed load-bearing premise, not a rename/budget/round')
            _invalidate(state,key,'changed immutable operation/prerequisite version')
        state['nodes'][node['version']]=node;state['current'][key]=node['version']
        state['statuses'][key]=dict(status=node['status'],reason='root versioned operation')
    elif op=='EDGE':
        edge=p['edge'];key=edge['id'];old=state['edges'].get(key)
        state['edges'][key]=edge
        if edge['kind'] in DEPENDENCIES:
            if edge['producer'] in _descendants(state,edge['consumer']):raise GraphError('dependency cycle; feedback must be explicitly typed')
            if old and old!=edge:_invalidate(state,edge['consumer'],'changed dependency version/contract')
    elif op=='ARTIFACT':
        a=p['artifact'];old=state['artifacts'].get(a['artifact_id'])
        if old and old['sha256']!=a['sha256']:
            for key,v in state['current'].items():
                n=state['nodes'][v]
                if any(x['artifact_id']==a['artifact_id'] and x['sha256']!=a['sha256'] for x in n['required_inputs']+n['source_pins']):_invalidate(state,key,'changed source/assumption/control artifact')
        state['artifacts'][a['artifact_id']]=a
    elif op=='INVALIDATE':_invalidate(state,p['node_id'],p['reason'])
    elif op=='ADOPT_EVIDENCE':
        evidence=p['evidence'];old=state['evidence'].get(evidence['id'])
        if old is not None and old!=evidence:raise Conflict('immutable evidence ID content conflict')
        state['evidence'][evidence['id']]=evidence
        state['statuses'][evidence['node_id']]=dict(status='VERIFIED_SCOPED',reason='root adopted matching already-executed scoped receipt; no new work/progress')
    elif op=='MERGE':
        # Search produces an UNVERIFIED child; dependencies remain all-parent.
        _reduce(state,dict(op='NODE',payload=dict(node=p['proposal']['child'])))
        for edge in p['proposal']['edges']:_reduce(state,dict(op='EDGE',payload=dict(edge=edge)))
    elif op=='REOPEN_OPPORTUNITY':
        node=p['node'];key=node['id'];_invalidate(state,key,'explicit root-authorized matched fitting-opportunity change, not scientific progress')
        if not _owner_matches_policy(state,node):raise GraphError('reopened owner conflicts with model policy')
        state['nodes'][node['version']]=node;state['current'][key]=node['version']
        state['statuses'][key]=dict(status='OPEN',reason='authorized new card/config fitting opportunity; hypothesis unchanged; earlier failure retained')
    elif op=='BEGIN':
        a=p['attempt'];state['attempts'][a['id']]=a
        if not _owner_matches_policy(state,state['nodes'][a['node_version']]):raise GraphError('new admission requires current model policy owner')
        if a['real_fit']:state['consumed_runs'][a['job_key']]=a['id']
        state['statuses'][a['node_id']]=dict(status='RUNNING',attempt_id=a['id'],reason='intent durably reserved; liveness UNKNOWN')
    elif op=='FINISH':
        a=state['attempts'][p['attempt_id']]
        if a['status']!='RESERVED':raise Conflict('attempt already terminal')
        produced=p.get('produced_node')
        if produced:
            key=a['node_id'];_invalidate(state,key,'construction produced/tested a new immutable source version')
            state['nodes'][produced['version']]=produced;state['current'][key]=produced['version']
            a['produced_version']=produced['version']
            _reduce(state,dict(op='ARTIFACT',payload=dict(artifact=p['receipt']['output_source_binding']['output_pin'])))
        for evidence in p['evidence']:
            old=state['evidence'].get(evidence['id'])
            if old is not None and old!=evidence:raise Conflict('immutable evidence ID content conflict')
            state['evidence'][evidence['id']]=evidence
        a.update(status='FINISHED',receipt=p['receipt'],evidence_refs=[e['id'] for e in p['evidence']],credit=p['credit'],stale_parent_at_finish=p.get('stale_parent',False))
        failure=p['receipt'].get('failure')
        if failure:state['statuses'][a['node_id']]=dict(status='FAILED',failure=failure,route=FAILURE_ROUTE[failure],reason=p['receipt']['summary'])
        else:
            status='MAINTENANCE' if p['credit']=='MAINTENANCE' else 'VERIFIED_SCOPED'
            # Never promote a result computed for superseded operation/parents.
            if state['current'][a['node_id']]!=(produced['version'] if produced else a['node_version']) or p.get('stale_parent'):status='INVALIDATED'
            state['statuses'][a['node_id']]=dict(status=status,attempt_id=a['id'],reason=p['receipt']['summary'])
    elif op=='GOAL_REVIEW':
        # A router cannot select mainline or certify all scientific obligations.
        state['goals'][p['goal']]='EVIDENCE_RECORDED_ROOT_SCIENTIFIC_DECISION_PENDING'
    elif op=='OWNER_TRANSFER':
        state.update(owner=p['new_owner'],owner_epoch=p['new_epoch'])
    elif op=='MODEL_POLICY':
        if p.get('policy_id') not in MODEL_POLICY_ROUTING:raise GraphError('unknown versioned model policy')
        if any(a['status']=='RESERVED' for a in state['attempts'].values()):raise GraphError('finish existing attempts before model policy transition')
        state['policy']['model_routing_id']=p['policy_id']
        state['policy']['model_routing_authority']=_copy(p['authority_pin'])
    else:raise GraphError('unknown event operation')


class ScientificGraph:
    """Small interface: create/writer/apply, ready/begin/finish/invalidate/trace."""
    def __init__(self,directory):
        self.directory=Path(directory).resolve();self.journal=self.directory/'events.jsonl';self.view=self.directory/'state.json';self._lease=None

    @classmethod
    def create(cls,directory,*,owner,owner_epoch,plan):
        g=cls(directory)
        if not owner or type(owner_epoch)is not int or owner_epoch<1 or not plan.get('path') or not _sha(plan.get('sha256')):raise GraphError('one actual root/epoch/existing PLAN pin')
        _verify_pin(plan)
        g.directory.mkdir(parents=True,exist_ok=True)
        if g.journal.exists():raise Conflict('graph already exists; do not replace plan/journal')
        with g.writer(owner,owner_epoch,initial=True):g._commit('init',dict(op='INIT',payload=dict(owner=owner,epoch=owner_epoch,plan=plan)),0)
        return g

    @contextmanager
    def writer(self,owner,owner_epoch,*,initial=False):
        if self._lease is not None:raise WriterConflict('nested writer lease denied')
        self.directory.mkdir(parents=True,exist_ok=True);handle=(self.directory/'writer.lock').open('a+b')
        try:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                if handle.read(1)==b'':handle.write(b'0');handle.flush()
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except (OSError,BlockingIOError) as exc:handle.close();raise WriterConflict('another actual writer owns graph') from exc
        try:
            state=self.read() if self.journal.exists() else _empty()
            if state['owner'] is not None and (state['owner'],state['owner_epoch'])!=(owner,owner_epoch):raise WriterConflict('root identity/epoch mismatch')
            self._lease=(owner,owner_epoch,os.getpid(),handle)
            if state['owner'] is not None:self._materialize(state)
            yield self
        finally:
            self._lease=None
            if os.name=='nt':
                import msvcrt
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
            handle.close()

    def read(self):
        if not self.journal.is_file():raise GraphError('graph not initialized')
        state=_empty()
        with self.journal.open('rb') as stream:
            for raw in stream:
                if not raw.endswith(b'\n'):raise CorruptJournal('partial journal record; reconcile explicitly, never truncate/replay effects')
                if len(raw)>MAX_METADATA:raise CorruptJournal('journal event metadata cap')
                try:
                    record=json.loads(raw)
                    if not isinstance(record,dict):raise ValueError('journal object required')
                    body={k:v for k,v in record.items() if k!='hash'}
                except (ValueError,TypeError) as exc:raise CorruptJournal('invalid journal JSON') from exc
                if record.get('seq')!=state['revision']+1 or record.get('prev_hash')!=state['head'] or record.get('hash')!=digest(body):raise CorruptJournal('journal chain/sequence mismatch')
                if record['event_id'] in state['events']:raise CorruptJournal('duplicate durable event ID')
                if record['event']['op']!='INIT' and (record['owner'],record['owner_epoch'])!=(state['owner'],state['owner_epoch']):raise CorruptJournal('journal owner/epoch mismatch')
                try:_reduce(state,record['event'])
                except (GraphError,KeyError,TypeError,AttributeError) as exc:raise CorruptJournal('invalid journal transition') from exc
                state['revision']=record['seq'];state['head']=record['hash'];state['events'][record['event_id']]=digest(record['event'])
        return state

    def _materialize(self,state):
        temporary=self.view.with_name(self.view.name+'.'+uuid.uuid4().hex+'.tmp')
        with temporary.open('xb') as stream:stream.write(canonical(state)+b'\n');stream.flush();os.fsync(stream.fileno())
        for attempt in range(6):
            try:os.replace(temporary,self.view);break
            except PermissionError:
                if attempt==5:raise
                time.sleep(.01*2**attempt)

    def _commit(self,event_id,event,expected_revision,*,after_append=None):
        if self._lease is None:raise WriterConflict('actual root writer context required')
        owner,epoch,pid,_=self._lease
        if pid!=os.getpid():raise WriterConflict('writer lease cannot be inherited by another process')
        state=self.read() if self.journal.exists() else _empty();signature=digest(event)
        if state['owner'] is not None and (owner,epoch)!=(state['owner'],state['owner_epoch']):raise WriterConflict('durable root owner/epoch mismatch')
        if event_id in state['events']:
            if state['events'][event_id]!=signature:raise Conflict('same event ID different content')
            return state,False
        if state['revision']!=expected_revision:raise Conflict('expected prior revision mismatch')
        future=_copy(state);_reduce(future,event)
        record=dict(seq=state['revision']+1,prev_hash=state['head'],event_id=event_id,owner=owner,owner_epoch=epoch,
            writer_pid=pid,utc=utc(),event=event)
        record['hash']=digest(record)
        raw=canonical(record)+b'\n'
        if len(raw)>MAX_METADATA:raise GraphError('journal metadata event exceeds cap; persist evidence once and reference pins')
        with self.journal.open('ab') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        # Fault seam models process death after durable admission/result, before view.
        if after_append is not None:after_append()
        future['revision']=record['seq'];future['head']=record['hash'];future['events'][event_id]=signature
        self._materialize(future)
        return future,True

    def apply(self,event,*,event_id,expected_revision,after_append=None):
        e=_copy(event);op=e.get('op');p=e.get('payload',{})
        if op=='NODE':p['node']=_node(p['node'])
        elif op=='MODEL_POLICY':
            _verify_pin(p['authority_pin'])
            authority=json.loads(Path(p['authority_pin']['path']).read_text(encoding='utf-8-sig'))
            roles=('routine','algorithm_model_paradigm_and_code','scientific_thinking_and_failure_mechanisms','verification','optional_visual_document_work')
            expected=MODEL_POLICY_ROUTING.get(p.get('policy_id'))
            if expected is None or authority.get('allowed_models')!=[expected[0]] or authority.get('automatic_fallback_allowed') is not False or any((authority.get(k,{}).get('model'),authority.get(k,{}).get('reasoning_effort'))!=expected for k in roles):raise GraphError('explicit versioned all-role Astra authority required')
        elif op=='EDGE':
            edge=p['edge'];state=self.read()
            if edge.get('kind') not in DEPENDENCIES|FEEDBACK or not edge.get('id') or any(edge.get(k) not in state['current'] for k in ('producer','consumer')):raise GraphError('typed existing-node edge')
            if edge['kind'] in DEPENDENCIES and (not edge.get('required_scope') or not edge.get('producer_version') or edge.get('acceptance') not in ('VERIFIED_SCOPED','RECORDED_FAILURE')):raise GraphError('versioned dependency acceptance contract')
            if edge.get('acceptance')=='RECORDED_FAILURE' and edge.get('failure_type') not in FAILURES:raise GraphError('exact typed failure prerequisite required')
        elif op=='ARTIFACT':_verify_pin(p['artifact'])
        elif op=='ADOPT_EVIDENCE':
            state=self.read();key=p['node_id'];n=state['nodes'][state['current'][key]]
            if state['statuses'][key]['status'] not in ('OPEN','VERIFIED_SCOPED'):raise GraphError('adoption cannot resurrect/overwrite a failed, stale or reserved operation')
            evidence=validate_evidence(p['evidence'])
            if self._blockers(state,key,{}):raise GraphError('adopted scope has stale/unresolved prerequisites')
            if (evidence['kind'],evidence['scope'])!=(n['output_contract']['kind'],n['output_contract']['scope']):raise GraphError('adopted evidence output scope mismatch')
            if evidence['source_sha'] not in _source_identities(n):raise GraphError('adopted receipt source not declared by operation')
            evidence.update(node_id=key,operation_version=n['version']);p['evidence']=evidence
        elif op=='MERGE':
            proposal=self.propose_merge(p['parents'],p['child'],operator=p['operator'])
            if proposal['kind']=='RETAIN_INCOMPARABLE':raise GraphError('retaining alternatives does not merge or inherit validity')
            p=dict(proposal=proposal)
        elif op=='REOPEN_OPPORTUNITY':
            state=self.read();authorization=p['authorization'];key=p['node']['id'];old=state['nodes'][state['current'][key]]
            status=state['statuses'][key];attempt=state['attempts'][authorization['prior_attempt_id']]
            if status['status']!='FAILED' or status.get('failure') not in ('OPTIMIZATION_INCOMPLETE','RESOURCE_NOT_ADMITTED') or attempt['node_id']!=key or attempt['status']!='FINISHED':raise GraphError('only a retained optimization/resource failure can extend fitting opportunity')
            if authorization.get('root_owner')!=state['owner'] or authorization.get('all_arms_matched') is not True or authorization.get('before_held_scores') is not True:raise GraphError('explicit root all-arm opportunity authorization BEFORE held scores required')
            for part in ('new_card_sha','new_config_sha'):
                if not _sha(authorization.get(part)):raise GraphError('new frozen card/config needed')
            if authorization['new_card_sha']==attempt['job']['card_sha'] or authorization['new_config_sha']==attempt['job']['config_sha']:raise ReplayRefused('same consumed card/config is not a new opportunity')
            if not authorization.get('evidence_refs') or any(e not in state['evidence'] for e in authorization['evidence_refs']):raise GraphError('actual fitting/resource evidence references required')
            _verify_pin(authorization['root_receipt'])
            raw=p['node'];raw['opportunity_authorization']=authorization;new=_node(raw)
            if new['semantic_key']!=old['semantic_key'] or new['budget']==old['budget']:raise GraphError('opportunity extension changes approved budget, not hypothesis labels')
            p=dict(node=new,authorization=authorization)
        else:raise GraphError('use typed apply NODE/EDGE/ARTIFACT; attempts and goals have guarded methods')
        e['payload']=p;state,_=self._commit(event_id,e,expected_revision,after_append=after_append)
        return state

    def propose_merge(self,parent_ids,child=None,*,operator='compatible_merge'):
        """Typed research SEARCH operation, separate from task execution.

        No parameter tensors or right-biased dictionary merge. Incompatible
        estimand/query/native contracts stay incomparable. Parent validity and
        numerical claims NEVER become child validity. Root must implement and
        verify the resulting interface/whole-operation child using real tools.
        """
        state=self.read()
        if operator not in SEARCH_OPERATORS or not parent_ids or len(set(parent_ids))!=len(parent_ids):raise GraphError('typed search operator/unique parents')
        parents=[state['nodes'][state['current'][key]] for key in parent_ids]
        if operator=='retain_incomparable':
            return dict(kind='RETAIN_INCOMPARABLE',parents=[dict(id=n['id'],version=n['version']) for n in parents],
                scalar_ranking=None,scientific_success=False,dispatch_allowed=False)
        if len(parents)<2 and operator!='resurrect_by_changed_premise':raise GraphError('multi-parent research operation requires multiple actual parents')
        if child is None or child.get('id') in state['current']:raise GraphError('fresh explicit child contract required')
        fields={'estimand','native_units','panel_sha','mask_rule','query_inputs','source_weighting','latent_coordinate_ancestry'}
        contracts=[]
        for n in parents:
            c=n.get('compatibility')
            if not isinstance(c,dict) or set(c)!=fields or not isinstance(c['query_inputs'],list) or not c['query_inputs'] or not _sha(c['panel_sha']):raise GraphError('explicit scientific merge compatibility contract required')
            if semantic_key(dict(n['semantic'],estimand=c['estimand']))!=n['semantic_key']:raise GraphError('merge estimand conflicts with operation semantic object')
            contracts.append(c)
        first=contracts[0]
        for c in contracts[1:]:
            for key in fields-{'latent_coordinate_ancestry'}:
                left=sorted(c[key]) if key=='query_inputs' else c[key];right=sorted(first[key]) if key=='query_inputs' else first[key]
                if left!=right:raise GraphError('incompatible research merge '+key+'; retain branches or formulate explicit separating obligation')
        new=_copy(child)
        for key in ('valid','validated','solved','evidence_refs','verification','numeric_claims','version','semantic_key','premise_key'):new.pop(key,None)
        new['status']='OPEN'
        if new.get('compatibility')!=first:raise GraphError('child must explicitly preserve estimand/query/native contract; no parent overwrite')
        latent={digest(c['latent_coordinate_ancestry']) for c in contracts}
        if len(latent)>1:
            if operator!='counterexample_join' or new['action'] not in ('DERIVE','WHOLE_RECONSTRUCTION'):raise GraphError('latent coordinate ancestry mismatch; no tensor splicing')
            new['proof_obligations']=['incompatible latent coordinates retained; compare laws or establish simultaneous function-preserving alignment, never splice tensors']
        if operator=='transport_operation' and not new.get('transport_preconditions'):
            raise GraphError('solver/observation transport requires explicit preserving preconditions')
        if operator=='resurrect_by_changed_premise':
            if not any(state['statuses'][n['id']]['status'] in ('FAILED','PARKED') for n in parents):raise GraphError('resurrection must retain an actually failed/parked branch')
            if any(_premise(new)==n['premise_key'] for n in parents):raise GraphError('resurrection needs an actual changed premise, not a rename')
        new['search_origin']=dict(operator=operator,parents=[dict(id=n['id'],version=n['version']) for n in parents],
            verification_inherited=False,numeric_claims_inherited=False,not_an_ensemble=True)
        new=_node(new);edges=[]
        for n in parents:
            status=state['statuses'][n['id']]
            edge=dict(id='merge:'+new['id']+':'+n['id'],producer=n['id'],consumer=new['id'],kind='derived_from',
                producer_version=n['version'],required_scope=n['output_contract']['scope'],acceptance='VERIFIED_SCOPED')
            if status['status']=='FAILED':edge.update(acceptance='RECORDED_FAILURE',failure_type=status['failure'])
            edges.append(edge)
        return dict(kind='UNVERIFIED_RESEARCH_CHILD',operator=operator,child=new,edges=edges,dispatch_allowed=False,
            obligations='Root executes changed consumer/operation and supplies scoped receipts; search aggregation adds provenance, not independent evidence')

    def _blockers(self,state,node_id,authorization,visited=None):
        visited=set() if visited is None else visited
        if node_id in visited:return []
        visited.add(node_id)
        n=state['nodes'][state['current'][node_id]];blocks=self._pin_blockers(state,node_id)
        if state['statuses'][node_id]['status']=='OPEN' and not _owner_matches_policy(state,n):blocks.append('MODEL_POLICY_REBIND_REQUIRED:'+node_id)
        def valid_receipt(e):
            try:
                _verify_pin(e['tool_receipt'])
                for pin in e['outputs']:_verify_pin(pin)
                return True
            except (GraphError,OSError):return False
        if state['statuses'][node_id]['status']=='VERIFIED_SCOPED':
            own=[e for e in state['evidence'].values() if e.get('node_id')==node_id and e.get('operation_version')==n['version'] and e['scope']==n['output_contract']['scope']]
            if not any(valid_receipt(e) for e in own):blocks.append('STALE_VERIFIED_RECEIPT:'+node_id)
        for edge in state['edges'].values():
            if edge['kind'] not in DEPENDENCIES or edge['consumer']!=node_id:continue
            parent=edge['producer'];version=state['current'][parent]
            if edge['producer_version']!=version:blocks.append('STALE_PARENT:'+parent);continue
            if self._pin_blockers(state,parent):blocks.append('STALE_PARENT_SOURCE:'+parent);continue
            if self._blockers(state,parent,{'real_fit_protocols':['historical_receipt_only']},visited):blocks.append('STALE_PARENT_CONTRACT:'+parent);continue
            parent_status=state['statuses'][parent]
            accepted=(parent_status['status']=='VERIFIED_SCOPED' if edge['acceptance']=='VERIFIED_SCOPED' else
                parent_status['status']=='FAILED' and parent_status.get('failure')==edge.get('failure_type'))
            if not accepted:blocks.append('UNRESOLVED_PARENT:'+parent);continue
            refs=[e for e in state['evidence'].values() if e.get('node_id')==parent and e.get('operation_version')==version and e['scope']==edge['required_scope']]
            if not any(valid_receipt(e) for e in refs):blocks.append('PARENT_SCOPE_OR_RECEIPT_STALE:'+parent)
        numeric=set(n['permitted_information'].get('numeric_cases',[]))
        if numeric&set(state['policy']['sealed_numeric_cases']):blocks.append('SEALED_NUMERIC_INPUT')
        if n['action']=='REAL_FIT' and not authorization.get('real_fit_protocols'):blocks.append('REAL_FIT_NOT_AUTHORIZED')
        if n['budget']['fit_calls']>0 and n['action']!='REAL_FIT':blocks.append('FIT_EFFECT_MUST_BE_EXPLICIT_REAL_FIT')
        return blocks

    def _pin_blockers(self,state,node_id,visited=None):
        visited=set() if visited is None else visited
        if node_id in visited:return []
        visited.add(node_id)
        n=state['nodes'][state['current'][node_id]];blocks=[]
        for p in n['required_inputs']+n['source_pins']:
            known=state['artifacts'].get(p['artifact_id'])
            if known and known['sha256']!=p['sha256']:blocks.append('STALE_ARTIFACT:'+p['artifact_id'])
            try:_verify_pin(p)
            except (GraphError,OSError):blocks.append('STALE_PIN:'+p['artifact_id'])
        for edge in state['edges'].values():
            if edge['kind'] in DEPENDENCIES and edge['consumer']==node_id and self._pin_blockers(state,edge['producer'],visited):
                blocks.append('STALE_UPSTREAM_PIN:'+edge['producer'])
        return blocks

    def ready(self,authorization=None):
        """Return planned actions only; RUNNING is never evidence of liveness."""
        state=self.read();auth=authorization or {};actions=[];held=[];joints=[]
        for key,version in sorted(state['current'].items()):
            n=state['nodes'][version];status=state['statuses'][key]
            if not n['required']:continue
            if status['status']=='VERIFIED_SCOPED' and not self._blockers(state,key,{'real_fit_protocols':['historical_read_only']}):continue
            joints.append(n['unresolved_joint'])
            if status['status']=='RUNNING':
                actions.append(dict(kind='RECONCILE_EXISTING_ATTEMPT',node_id=key,attempt_id=status['attempt_id'],dispatch_allowed=False,liveness='UNKNOWN_NOT_INFERRED_FROM_RUNNING',route='STALE_PARENT'));continue
            blocks=self._blockers(state,key,auth)
            if blocks:
                if any(b.startswith(('STALE_','PARENT_SCOPE')) for b in blocks):
                    actions.append(dict(kind='REBIND_STALE_PREREQUISITE',node_id=key,route='STALE_PARENT',
                        blockers=blocks,dispatch_allowed=False,unresolved_joint=n['unresolved_joint']))
                held.append(dict(node_id=key,reason=blocks,unresolved_joint=n['unresolved_joint']));continue
            if status['status'] in ('HELD','PARKED','FAILED','MAINTENANCE','INVALIDATED'):
                if status['status'] in ('FAILED','MAINTENANCE','INVALIDATED'):
                    actions.append(dict(kind='RESOLVE_TYPED_FAILURE' if status['status']=='FAILED' else 'CHANGE_LOAD_BEARING_PREMISE',node_id=key,
                        route=status.get('route','STALE_PARENT' if status['status']=='INVALIDATED' else 'CONSTRUCTION'),
                        unresolved_joint=n['unresolved_joint'],dispatch_allowed=False,reason=status))
                held.append(dict(node_id=key,reason=status,unresolved_joint=n['unresolved_joint']));continue
            actions.append(dict(kind='PLANNED_ACTION',node_id=key,node_version=version,semantic_key=n['semantic_key'],
                unresolved_joint=n['unresolved_joint'],action=n['action'],route=n['route'],owner=n['owner'],budget=n['budget'],
                required_inputs=n['required_inputs'],output_contract=n['output_contract'],dispatch_allowed=False,
                source_pins=n['source_pins'],admissible_execution_source_sha=_source_identities(n),
                instruction='Root reserves begin, ACTUALLY dispatches using existing tools, then finishes with pinned receipt'))
        actions.sort(key=lambda a:(ROUTES.index(a['route']),a.get('budget',{}).get('seconds',0),a.get('budget',{}).get('bytes',0),a['node_id']))
        if not actions and (joints or any(v=='ACTIVE_UNPROVEN' for v in state['goals'].values())):
            actions=[dict(kind='BROAD_RECONSTRUCTION_OR_PREREQUISITE_REBIND',unresolved_joints=sorted(set(joints)),dispatch_allowed=False,
                reason='no available action changes a remaining load-bearing prerequisite, or scoped engineering is complete while science is unproved; no round quota or automatic fit')]
        return dict(revision=state['revision'],actions=actions,held=held,goals=state['goals'],external_dispatch_performed=False)

    def begin(self,node_id,job,*,event_id,expected_revision,authorization=None,ordinal=1,after_append=None):
        state=self.read();auth=authorization or {}
        previous=next((a for a in state['attempts'].values() if a.get('admission_event_id')==event_id),None)
        if previous:
            if previous['node_id']!=node_id or previous['job']!=job or previous['ordinal']!=ordinal:raise Conflict('same admission event ID different job')
            return dict(kind='RECONCILE_EXISTING_ATTEMPT',attempt=_copy(previous),dispatch_allowed=False,liveness='UNKNOWN',reason='durable admission remains consumed across produced versions/owner handoff')
        n=state['nodes'][state['current'][node_id]]
        for k in ('card_sha','source_sha','input_sha','config_sha'):
            if not _sha(job.get(k)):raise GraphError('job exact '+k)
        if job['source_sha'] not in _source_identities(n):raise GraphError('attempt source must match declared execution source/closure')
        if type(ordinal)is not int or ordinal<1:raise GraphError('explicit attempt ordinal')
        base=digest({k:job[k] for k in ('card_sha','source_sha','input_sha','config_sha')})
        aid=digest(dict(node_version=n['version'],job=job,ordinal=ordinal))
        if aid in state['attempts']:
            return dict(kind='RECONCILE_EXISTING_ATTEMPT',attempt=_copy(state['attempts'][aid]),dispatch_allowed=False,liveness='UNKNOWN',reason='idempotent admission is NOT permission to repeat effect')
        if n['action']=='REAL_FIT' and base in state['consumed_runs']:raise ReplayRefused('real fitting job already consumed, regardless of attempt ordinal/status; reconcile, never replay')
        if state['statuses'][node_id]['status']!='OPEN' or self._blockers(state,node_id,auth):raise GraphError('joint not ready/current/authorized; rebind or reconcile first')
        real=n['action']=='REAL_FIT'
        if n.get('opportunity_authorization'):
            approval=n['opportunity_authorization']
            if job['card_sha']!=approval['new_card_sha'] or job['config_sha']!=approval['new_config_sha']:raise GraphError('attempt must use explicitly approved new card/config')
        if real:
            protocol=job.get('protocol_id')
            if protocol in state['policy']['forbidden_protocols'] or protocol not in auth.get('real_fit_protocols',[]) or auth.get('card_sha')!=job['card_sha']:raise GraphError('real frozen protocol/card authorization required; old44/S0 never replay')
        attempt=dict(id=aid,admission_event_id=event_id,node_id=node_id,node_version=n['version'],semantic_key=n['semantic_key'],premise_key=n['premise_key'],job=job,
            job_key=base,ordinal=ordinal,status='RESERVED',real_fit=real,parent_versions={e['producer']:state['current'][e['producer']] for e in state['edges'].values() if e['kind'] in DEPENDENCIES and e['consumer']==node_id})
        _,created=self._commit(event_id,dict(op='BEGIN',payload=dict(attempt=attempt)),expected_revision,after_append=after_append)
        return dict(kind='ACTION_ADMITTED',attempt=attempt,dispatch_allowed=created,
            instruction='Root performs exactly one actual external action; this module dispatched NOTHING')

    def finish(self,attempt_id,receipt,evidence,*,event_id,expected_revision,after_append=None):
        state=self.read();attempt=state['attempts'][attempt_id];node=state['nodes'][attempt['node_version']]
        evidence=[validate_evidence(e) for e in evidence];receipt=_copy(receipt)
        if not receipt.get('summary') or not receipt.get('external_execution_receipt'):raise GraphError('actual root tool/agent receipt and bounded summary required')
        _verify_pin(receipt['external_execution_receipt'])
        failure=receipt.get('failure')
        if failure is not None and failure not in FAILURES:raise GraphError('failure taxonomy must remain separate')
        if failure=='SCIENTIFIC_LOSS' and not any(e['kind'] in ('REAL_DEVELOPMENT','REAL_CONFIRMATION') and not e['synthetic'] for e in evidence):raise GraphError('source/math/execution failure is not a measured scientific loss')
        if failure=='ASSUMPTION_REFUTED' and not any(e['kind'] in ('DERIVATION','REAL_DEVELOPMENT','REAL_CONFIRMATION') for e in evidence):raise GraphError('assumption refutation needs a derivation or actual comparative evidence')
        produced=None;allowed_stale=set();expected_source=attempt['job']['source_sha']
        binding=receipt.get('output_source_binding')
        if binding:
            if node['action'] not in ('REPAIR_SOURCE','WHOLE_RECONSTRUCTION') or failure:raise GraphError('source transition only for successful explicitly scoped construction')
            if binding.get('before_sha')!=attempt['job']['source_sha'] or not _sha(binding.get('after_sha')) or binding['after_sha']==binding['before_sha']:raise GraphError('construction before/after source identity required')
            _verify_pin(binding['before_ref'])
            if binding['before_ref']['sha256']!=binding['before_sha']:raise GraphError('immutable before source ref mismatch')
            pin=binding['output_pin'];_verify_pin(pin)
            if pin['sha256']!=binding['after_sha'] or not pin.get('artifact_id'):raise GraphError('produced source identity mismatch')
            target=Path(pin['path']).resolve()
            if not any(target==Path(s).resolve() or target.is_relative_to(Path(s).resolve()) for s in node['owner']['write_scope']):raise GraphError('produced source outside authorized owner write scope')
            _verify_pin(binding['validation_receipt'])
            machine=json.loads(Path(binding['validation_receipt']['path']).read_text(encoding='utf-8'))
            observed=machine
            try:
                for key in binding['tested_source_pointer']:observed=observed[key]
            except (KeyError,TypeError,IndexError) as exc:raise GraphError('invalid tested-source receipt pointer') from exc
            if observed!=binding['after_sha'] or not any(e['tool_receipt']['sha256']==binding['validation_receipt']['sha256'] for e in evidence):raise GraphError('produced source must be bound to the actual pinned test receipt')
            produced=_node(binding['produced_node'])
            if produced['status']!='OPEN':raise GraphError('produced version must start unverified/open before this scoped validation')
            if produced['id']!=node['id'] or produced['required_inputs']!=node['required_inputs'] or produced['owner']!=node['owner'] or produced['permitted_information']!=node['permitted_information'] or produced['output_contract']!=node['output_contract']:
                raise GraphError('construction cannot change admitted inputs/owner/information/output scope')
            if any(produced['semantic'][k]!=node['semantic'][k] for k in ('estimand','information')):raise GraphError('construction cannot silently change estimand or information budget')
            if not any(p['artifact_id']==pin['artifact_id'] and p['sha256']==pin['sha256'] for p in produced['source_pins']):raise GraphError('new operation must declare actual produced/tested source')
            delta=receipt.get('delta',{})
            if (delta.get('before_sha'),delta.get('after_sha'))!=(binding['before_sha'],binding['after_sha']):raise GraphError('construction delta and source binding disagree')
            allowed_stale={p['artifact_id'] for p in node['source_pins'] if p['sha256']==binding['before_sha'] and p['artifact_id']==pin['artifact_id']}
            if not allowed_stale:raise GraphError('changed source was not an admitted construction input')
            expected_source=binding['after_sha']
        for e in evidence:
            if (e['source_sha'],e['input_sha'],e['config_sha'])!=(expected_source,attempt['job']['input_sha'],attempt['job']['config_sha']):raise Conflict('evidence execution provenance mismatch')
            e.update(node_id=attempt['node_id'],operation_version=produced['version'] if produced else attempt['node_version'])
        if not failure and not any(e['kind']==node['output_contract']['kind'] and e['scope']==node['output_contract']['scope'] for e in evidence):raise GraphError('scoped output contract not met')
        spent=receipt.get('spent',{})
        if spent:
            if any(type(spent.get(k)) not in (int,float) or not math.isfinite(spent[k]) or spent[k]<0 for k in ('seconds','bytes','fit_calls')):raise GraphError('actual work units required')
            if any(spent[k]>node['budget'][k] for k in ('seconds','bytes','fit_calls')):
                receipt.update(failure=receipt.get('failure') or 'FAILED_EXECUTION',budget_exhausted=True)
                failure=receipt['failure']
        delta=receipt.get('delta',{})
        changed=(delta.get('changed_load_bearing_prerequisite') is True and delta.get('kind') in ('OPERATION','TRUTH_CONDITION','CONSUMER','OPTIMIZER')
            and _sha(delta.get('before_sha')) and _sha(delta.get('after_sha')) and delta['before_sha']!=delta['after_sha']
            and bool(delta.get('consumer_consequence')) and bool(delta.get('discriminator')))
        credit='MAINTENANCE'
        if changed:credit='SCIENTIFIC_CONSTRUCTION' if any(e['kind'] in ('DERIVATION','REAL_DEVELOPMENT','REAL_CONFIRMATION') for e in evidence) else 'IMPLEMENTATION_RELIABILITY'
        if node.get('opportunity_authorization') and not any(e['kind']=='REAL_CONFIRMATION' and set(e['claims'])&{'useful_operation','real_gain_ge_20percent'} for e in evidence):credit='OPTIMIZER_RELIABILITY'
        blocks=self._blockers(state,attempt['node_id'],{'real_fit_protocols':['reserved_reconciliation_only']})
        if binding:
            blocks=[b for b in blocks if b not in {prefix+key for key in allowed_stale for prefix in ('STALE_PIN:','STALE_ARTIFACT:')}]
        stale=(attempt['stale_parent_at_finish'] if attempt['status']=='FINISHED' else
            any(state['current'].get(p)!=v for p,v in attempt['parent_versions'].items()) or
            state['statuses'][attempt['node_id']]['status']=='INVALIDATED' or
            bool(blocks))
        event=dict(op='FINISH',payload=dict(attempt_id=attempt_id,receipt=receipt,evidence=evidence,credit=credit,stale_parent=stale,produced_node=produced))
        future,_=self._commit(event_id,event,expected_revision,after_append=after_append)
        return dict(status=future['statuses'][attempt['node_id']],credit=credit,goals=future['goals'])

    def invalidate(self,node_id,reason,*,event_id,expected_revision):
        if not reason or node_id not in self.read()['current']:raise GraphError('existing node and reason required')
        state,_=self._commit(event_id,dict(op='INVALIDATE',payload=dict(node_id=node_id,reason=reason)),expected_revision)
        return dict(invalidated=_descendants(state,node_id),revision=state['revision'])

    def goal_review(self,goal,evidence_ids,*,event_id,expected_revision):
        state=self.read()
        if goal not in state['goals'] or not evidence_ids:raise GraphError('known scientific goal and actual confirmation evidence')
        for key in evidence_ids:
            e=validate_evidence(state['evidence'][key])
            if goal not in e['claims'] or e['kind']!='REAL_CONFIRMATION' or e['synthetic']:raise GraphError('typed current real confirmation needed; synthetic/source pass cannot complete goals')
            if state['current'].get(e.get('node_id'))!=e.get('operation_version') or state['statuses'][e['node_id']]['status']!='VERIFIED_SCOPED':raise GraphError('stale/failed scientific evidence cannot promote goals')
            if self._blockers(state,e['node_id'],{'real_fit_protocols':['historical_read_only']}):raise GraphError('stale source/receipt prerequisite blocks scientific review')
        state,_=self._commit(event_id,dict(op='GOAL_REVIEW',payload=dict(goal=goal,evidence_ids=evidence_ids)),expected_revision)
        return state['goals']

    def transfer_owner(self,new_actual_owner,new_epoch,transfer_receipt_pin,*,event_id,expected_revision):
        """Current root only; actual single-successor FINAL_ACK, same graph.

        No chat creation/ack dispatch is simulated. A prepared-but-undispatched
        handoff is insufficient. After this event the predecessor lease cannot
        commit again, including within its still-open context manager.
        """
        state=self.read();_verify_pin(transfer_receipt_pin)
        receipt=json.loads(Path(transfer_receipt_pin['path']).read_text(encoding='utf-8'))
        if not new_actual_owner or new_actual_owner==state['owner'] or new_epoch!=state['owner_epoch']+1:raise GraphError('one actual successor and exact next owner epoch required')
        expected=dict(schema='d406.scientific_graph.owner_transfer.v1',old_actual_owner=state['owner'],new_actual_owner=new_actual_owner,
            old_epoch=state['owner_epoch'],new_epoch=new_epoch,graph_directory=str(self.directory),prior_journal_head=state['head'])
        if any(receipt.get(k)!=v for k,v in expected.items()) or any(receipt.get(k) is not True for k in
            ('verified_single_successor','successor_verified_ready','final_ack_dispatched','predecessor_allstop_after_event')):
            raise GraphError('verified same-graph single-child actual-ID FINAL_ACK receipt required; preparation alone does not transfer')
        future,_=self._commit(event_id,dict(op='OWNER_TRANSFER',payload=dict(new_owner=new_actual_owner,new_epoch=new_epoch,receipt_pin=transfer_receipt_pin)),expected_revision)
        return dict(owner=future['owner'],owner_epoch=future['owner_epoch'],predecessor='PERMANENT_ALLSTOP',actual_chat_created=False)

    def trace(self,node_id=None):
        state=self.read()
        return dict(revision=state['revision'],head=state['head'],owner=state['owner'],owner_epoch=state['owner_epoch'],plan=state['plan'],
            statuses={k:v for k,v in state['statuses'].items() if node_id is None or k==node_id},
            versions=[v for v in state['nodes'].values() if node_id is None or v['id']==node_id],
            attempts=[a for a in state['attempts'].values() if node_id is None or a['node_id']==node_id],
            evidence=[e for e in state['evidence'].values() if node_id is None or e.get('node_id')==node_id],goals=state['goals'],
            liveness='not inferred; reconcile actual tools/process receipts',external_dispatch_performed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('init','apply','ready','begin','finish','invalidate','trace','transfer'))
    p.add_argument('--directory',required=True);p.add_argument('--owner');p.add_argument('--epoch',type=int,default=1)
    p.add_argument('--payload',help='bounded JSON metadata file');p.add_argument('--event-id');p.add_argument('--revision',type=int)
    p.add_argument('--node');args=p.parse_args();payload={}
    if args.payload:
        metadata_pin(args.payload,scope='CLI metadata payload');payload=json.loads(Path(args.payload).read_text(encoding='utf-8'))
    if args.command=='init':
        graph=ScientificGraph.create(args.directory,owner=args.owner,owner_epoch=args.epoch,plan=payload['plan']);result=graph.trace()
    else:
        graph=ScientificGraph(args.directory)
        if args.command=='ready':result=graph.ready(payload)
        elif args.command=='trace':result=graph.trace(args.node)
        else:
            if not args.event_id or args.revision is None:p.error('mutations need event-id and expected revision')
            with graph.writer(args.owner,args.epoch):
                if args.command=='apply':result=graph.apply(payload,event_id=args.event_id,expected_revision=args.revision)
                elif args.command=='begin':result=graph.begin(payload['node_id'],payload['job'],event_id=args.event_id,expected_revision=args.revision,authorization=payload.get('authorization'),ordinal=payload.get('ordinal',1))
                elif args.command=='finish':result=graph.finish(payload['attempt_id'],payload['receipt'],payload['evidence'],event_id=args.event_id,expected_revision=args.revision)
                elif args.command=='invalidate':result=graph.invalidate(payload['node_id'],payload['reason'],event_id=args.event_id,expected_revision=args.revision)
                else:result=graph.transfer_owner(payload['new_actual_owner'],payload['new_epoch'],payload['transfer_receipt_pin'],event_id=args.event_id,expected_revision=args.revision)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
