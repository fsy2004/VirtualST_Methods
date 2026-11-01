"""V046 retained full-H resource closure with invented source counts only.

Authoring/AST validation grants no runtime release. prepare requires exact
independent runner AND driver reviews; run additionally requires root release.
No actual RNA, audit/truth packet, scorer, replay, model change or scientific gain.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
BASE = 'work/research_hub_20261016/'
SELF = BASE + 'd407_rank_resource_v046.py'
RUNNER = BASE + 'd407_rank_minimum_runner_v045.py'
CERT = 'manifests/d407_worker_execution_identity_v046.json'
ENGINE = 'tools/research_hub_20261016/scientific_loop_graph.py'
OLD_CARD = 'protocols/d407_distribution_minimum_v045.json'
CONTRACT = BASE + 'd407_rank_resource_contract_v046.json'
ADMISSION = BASE + 'd407_rank_resource_admission_v046.json'
OUTPUT = 'work/d407_rank_resource_v046/run01'
NODE = 'D407_RANK_FULL_H_INVENTED_RESOURCE_V046'
OWNER = '01a1972a-722c-7810-9c05-1981db8e0797'
GIB = 1024**3
FROZEN = {
    BASE+'d407_rank_response_v045.py': '4898cddc5e9bcdafc8f3370f25f042dabca536fc2d6a14d7e1f7ceff677baa63',
    BASE+'d407_rank_kernel_v045.py': '8a9d5271851339b2073b52abf75b2f1936c09e1da8df4a69fa621e81f531a028',
    BASE+'d407_kernel_sharing_calibration_v045.md': 'bd943b4673f88e93ce0e6d3b610e580d2f10a4c8b540381c0bd4fd14d5fee700',
}
BANK_SHA = '243f3a73822a1844493324069d7bcfde213f14d59d40ab8453ec995626628a22'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path(relative):
    value = (ROOT / relative).resolve()
    require(value.is_relative_to(ROOT), 'sole repository path only')
    return value


def read(relative):
    p = path(relative)
    require(p.suffix == '.json' and p.stat().st_size <= 8*1024**2, 'bounded metadata only')
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    digest = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def pin(relative):
    p = path(relative)
    require(p.suffix in ('.py', '.json', '.md') and p.stat().st_size <= 8*1024**2,
            'bounded source/metadata pin only')
    return dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=sha(p))


def write_new(relative, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode() + b'\n'
    require(len(data) <= 2*1024**2, 'original2MiB metadata bound')
    with path(relative).open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def verify_pin(record):
    require(pin(record['path']) == {k:record[k] for k in ('path','bytes','sha256')}, 'metadata/source pin drift')


def review(relative, source, key):
    record = read(relative)
    require(record['status'] == 'PASS' and record[key] == pin(source)['sha256'],
            'independent PASS exact source review required: '+source)
    return pin(relative)


def local_closure(seed_paths):
    """Static transitive repository import inventory; executes no imported code."""
    queue = list(seed_paths)
    done = set()
    while queue:
        relative = queue.pop()
        if relative in done:
            continue
        done.add(relative)
        if not relative.endswith('.py'):
            continue
        p = path(relative)
        tree = ast.parse(p.read_text(encoding='utf-8-sig'), filename=relative)
        package = p.relative_to(ROOT).with_suffix('').parts[:-1]
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [v.name for v in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = list(package[:len(package)-node.level+1]) if node.level else []
                module = '.'.join(prefix + ([node.module] if node.module else []))
                names = [module] + [module+'.'+v.name for v in node.names if v.name != '*']
            for name in names:
                if not name:
                    continue
                for source_root in (ROOT, ROOT/'src'):
                    candidate = source_root.joinpath(*name.split('.'))
                    for q in (candidate.with_suffix('.py'), candidate/'__init__.py'):
                        if q.is_file():
                            queue.append(q.relative_to(ROOT).as_posix())
    return [pin(p) for p in sorted(done)]


def runtime():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    from tools.research_hub_20261016 import scientific_loop_graph as E
    from work.research_hub_20261016.d407_execution_identity_v046 import identity
    return E, identity


def prepare(runner_review, driver_review):
    """Metadata-only freeze and one graph reservation; never dispatches work."""
    require(not path(CONTRACT).exists() and not path(ADMISSION).exists() and not path(OUTPUT).exists(),
            'fresh V046 contract/admission/output only; never replay')
    ignored = subprocess.run(['git','check-ignore','--quiet',OUTPUT+'/receipt.json'], cwd=ROOT)
    require(ignored.returncode == 0, 'private output must already be ignored')
    rr = review(runner_review, RUNNER, 'runner_sha256')
    dr = review(driver_review, SELF, 'driver_sha256')
    tree = ast.parse(path(RUNNER).read_text(encoding='utf-8-sig'))
    required = next(ast.literal_eval(n.value) for n in tree.body
                    if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id == 'REQUIRED_SOURCES' for t in n.targets))
    old = read(OLD_CARD)
    seeds = {p['path'] for p in old['source_pins']}
    seeds.update(BASE+n for n in required)
    seeds.update([SELF,RUNNER,ENGINE,BASE+'d407_execution_identity_v046.py',*FROZEN])
    sources = local_closure(seeds)
    by_path = {p['path']:p for p in sources}
    require(all(by_path[f]['sha256'] == h for f,h in FROZEN.items()), 'frozen rank mathematics and sources')
    card_identity = dict(owner=OWNER,epoch=7,execution_identity=pin(CERT),source_pins=sources)
    E, identity = runtime()
    identity(card_identity)
    bankpin = pin(old['precomputed_H_bank']['path'])
    require(bankpin['sha256'] == BANK_SHA, 'exact retained H-only bank metadata')
    bank = read(bankpin['path'])
    require(bank['status'] == 'H_ONLY_BANK_SEALED' and bank['counts_read'] is False, 'sealed H-only bank')
    require(old['cases'] == ['A1','B1','D1'] and old['roi'] == 36 and old['seed'] == 405
            and len(old['panel']) == len(set(old['panel'])) == 256, 'fixed prior metadata panel/cases')
    for case in old['cases']:
        ids = [i for i,c in zip(bank['ids'],bank['cases']) if c == case]
        require(ids == old['ids'][case] and len(ids) == len(set(ids)) == 36, 'ordered source-specific bank IDs')
    bounds = [dict(path=k,max=v) for k,v in dict(seconds=240.,peak_private_bytes=3*GIB,
              accepted_publications=100,maximum_trials_between_commits=12).items()]
    bounds.append(dict(path='minimum_OS_available_bytes',min=2*GIB))
    arms = [dict(id=a,role='candidate' if a == 'C' else 'reference',module='work.research_hub_20261016.d407_rank_response_v045',
                 config=dict(mode=a,seed=405,solver_seconds=240.,probe_reserve_seconds=30.,max_steps=100),
                 accepted_statuses=['QUALIFIED'],diagnostic_bounds=copy.deepcopy(bounds)) for a in ('C','G','P','C0','G0')]
    c = dict(schema='d407.rank.resource.v046',identity=card_identity,ids=old['ids'],panel=old['panel'],bank=bankpin,
             outer_case='A1',train=['B1','D1'],arms=arms,output=OUTPUT,fit_seconds=300,query_seconds=30,total_seconds=1650,
             wrapper_fit_calls=5,source_learning_calls=4,scientific_real_data_fits=0,worker_phases=10,
             publication_counts=dict(C=20,G=19,P=19,C0=19),
             invented_counts='(row*(gene%3+1)+gene+source_index*3)%13',invented_masks='alltrue except mask[::7,0]=False',
             scope='RETAINED_FULL_H_PLUS_INDEPENDENT_INVENTED_COUNTS_NO_ACTUAL_RNA_OR_SCORE',
             real_RNA_read=False,scientific_scoring=False,runner=pin(RUNNER),driver=pin(SELF),reviews=[rr,dr],
             full_goals='BOTH_ACTIVE_UNPROVEN')
    write_new(CONTRACT,c)
    graph = E.ScientificGraph(path('coordination/research_hub_20261016/scientific_loop'))
    state = graph.read()
    require(NODE not in state['current'], 'new graph operation only')
    oldnode = state['nodes'][state['current']['D407_DISTRIBUTION_FULL_H_INVENTED_RESOURCE_V045']]
    n = {k:copy.deepcopy(v) for k,v in oldnode.items() if k not in ('version','semantic_key','premise_key')}
    def graphpin(record, scope):
        return dict(record,path=str(path(record['path'])),artifact_id=record['path'],scope=scope)
    n.update(id=NODE,status='OPEN',action='REAL_FIT',
             owner=dict(id=OWNER,model='gpt-6.1-sol',effort='high',role='implementation',write_scope=[str(path(OUTPUT))]),
             unresolved_joint='Full exact retained H four cold rank fits and derivedG0/save/tenphase query closure under unchanged finite resource bounds.',
             premise=dict(id='ActualRetainedHClosedRRRSourceOnlyResourceV046',version_sha=c['runner']['sha256']),
             source_pins=[graphpin(p,'STRICT_TRANSITIVE_LOCAL_SOURCE') for p in sources],
             required_inputs=[graphpin(pin(CONTRACT),'EXACT_NEW_RESOURCE_CONTRACT')]+[graphpin(p,'INDEPENDENT_EXACT_STATIC_PASS') for p in (rr,dr)],
             output_contract=dict(kind='SOURCE_TEST',scope=c['scope']),
             permitted_information=dict(numeric_cases=[],query_inputs=['EXISTING_AUTHORIZED_H_ONLY','INVENTED_COUNTS_MASKS']),
             budget=dict(seconds=1650,bytes=3*GIB,fit_calls=4),
             invented_effect_scope='ENGINE_FIT_EFFECT_CLASS_ONLY_INVENTED_SOURCE_TEST; scientific_real_data_fits=0',
             assumptions=['EXACT_RETAINED_H_METADATA_PIN','INVENTED_SOURCE_COUNTS_ONLY','ACTUAL_FULL_H_RESOURCE_UNKNOWN'],
             controls=['FOUR_FRESH_SOURCE_FITS_PLUS_DERIVED_G0','EXACT_PUBLIC_WORKER','PARENT_OWNED_QUERY_ROLLBACK','ORIGINAL_RESOURCE_QUALIFICATION'])
    n['semantic'] = dict(estimand='INVENTED_SOURCE_TEST_NO_SCIENTIFIC_ESTIMAND',information=['RETAINED_FULL_H','INDEPENDENT_INVENTED_COUNTS_MASKS'],
        learning_operation='ClosedMaskGroupRRRFullKernelsSourceLODO',predictive_operation='ExactSavedHOnlyJointC_G0Query',
        truth_conditions=['ALL10_PHASES_QUALIFIED','NO_ACTUAL_RNA_OR_SCORE','NO_REPLAY','UNCHANGED_LOCAL_BOUNDS'])
    job = dict(card_sha=pin(CONTRACT)['sha256'],source_sha=c['runner']['sha256'],input_sha=E.digest(dict(bank=bankpin,counts=c['invented_counts'],mask=c['invented_masks'])),
               config_sha=E.digest(arms),protocol_id='D407_RANK_RETAINED_H_INVENTED_RESOURCE_V046')
    with graph.writer(OWNER,7):
        state = graph.apply(dict(op='NODE',payload=dict(node=n)),event_id='V046.RANK_FULL_H_RESOURCE_NODE',expected_revision=state['revision'])
        admission = graph.begin(NODE,job,event_id='V046.RANK_FULL_H_RESOURCE_BEGIN',expected_revision=state['revision'],
                                authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
    require(admission['dispatch_allowed'], 'fresh graph admission required')
    write_new(ADMISSION,admission)
    return dict(status='PREPARED_NOT_LAUNCHED',contract=pin(CONTRACT),admission=pin(ADMISSION),next='ROOT release required')


def run(root_release):
    """Root-only external resource action, once; never invokes a scorer."""
    c = read(CONTRACT)
    for p in c['identity']['source_pins']+[c['identity']['execution_identity'],c['bank']]+c['reviews']:
        verify_pin(p)
    release = read(root_release)
    require(release['status'] == 'ROOT_AUTHORIZED_RESOURCE_ONLY' and release['owner'] == OWNER and release['epoch'] == 7
            and release['contract_sha256'] == pin(CONTRACT)['sha256'] and release['admission_sha256'] == pin(ADMISSION)['sha256']
            and release['driver_sha256'] == pin(SELF)['sha256'], 'exact root resource-only release required')
    E, identity = runtime()
    identity(c['identity'])
    admission = read(ADMISSION)
    graph = E.ScientificGraph(path('coordination/research_hub_20261016/scientific_loop'))
    attempt = graph.read()['attempts'][admission['attempt']['id']]
    require(admission['dispatch_allowed'] and attempt['status'] == 'RESERVED' and attempt['node_id'] == NODE
            and attempt['job']['card_sha'] == pin(CONTRACT)['sha256'], 'fresh same graph reservation, never replay')
    out = path(c['output'])
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    deadline = start+c['total_seconds']
    phases = []
    active = None
    try:
        from work.research_hub_20261016 import d407_rank_minimum_runner_v045 as W
        import numpy as np
        require(callable(W.supervise_phase), 'reviewed parent-owned supervisor integration required')
        W.R.check_sources(c['identity']['source_pins'])
        require(W.Q.host_available_bytes() >= 2*GIB, 'OS2GiB resource admission')
        fold = out/'A1'
        fold.mkdir()
        for arm in c['arms']:
            for phase in ('fit','query'):
                (fold/(arm['id']+'_'+phase)).mkdir()
        packet = dict(panel=np.asarray(c['panel']))
        for j,patient in enumerate(c['train']):
            row = np.arange(36)[:,None]
            gene = np.arange(256)[None,:]
            y = ((row*(gene%3+1)+gene+j*3)%13).astype(float)
            mask = np.ones((36,256),dtype=bool)
            mask[::7,0] = False
            packet.update({patient+'_ids':np.asarray(c['ids'][patient]),patient+'_y':y,patient+'_mask':mask})
        packetfile = out/'invented_source_packet.npz'
        record = W.R.save_npz(packetfile,**packet)
        packetpin = dict(path=packetfile.relative_to(ROOT).as_posix(),sha256=record['sha256'])
        del packet,row,gene,y,mask
        for arm in c['arms']:
            aid = arm['id']
            for phase in ('fit','query'):
                identity(c['identity'])
                W.R.check_sources(c['identity']['source_pins'])
                directory = fold/(aid+'_'+phase)
                end = min(deadline,time.monotonic()+c['fit_seconds' if phase == 'fit' else 'query_seconds'])
                spec = dict(c['identity'],ids=c['ids'],panel=c['panel'],bank=str(path(c['bank']['path'])),arm=arm,
                            case='A1',phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=pin(CONTRACT)['sha256'])
                if aid == 'G0':
                    spec.update(C_fit_result=W._pin(fold/'C_fit'/'fit_result.json'),C_arm=c['arms'][0])
                elif phase == 'fit':
                    spec.update(train=c['train'],packet=packetpin)
                else:
                    result = W.R.read_json(fold/(aid+'_fit')/'fit_result.json')
                    require(result['status'] == 'QUALIFIED_RETURNED_MODEL' and result['panel'] == c['panel'] and result['arm'] == aid
                            and result['card_sha256'] == spec['card_sha256'], 'own current qualified fit before query')
                    W.qualified_new(result['report'],arm)
                    spec.update(qualified_state=result['qualified_state'],model_pointers=result['model_pointers'],query_transaction=uuid.uuid4().hex)
                active = dict(case='A1',arm=aid,phase=phase)
                ticket = directory/'worker_spec.json'
                W.small_json(ticket,spec)
                status = W.supervise_phase(ticket,spec,end)
                if phase == 'fit':
                    fit = W.R.read_json(directory/'fit_result.json')
                    require(fit['status'] == 'QUALIFIED_RETURNED_MODEL', 'qualified fit receipt required')
                    W.qualified_new(fit['report'],arm) if aid != 'G0' else W.R.qualified(fit['report'],arm)
                    if aid != 'G0':
                        require(fit['report']['accepted_publications'] <= c['publication_counts'][aid], 'exact20/19 whole publication ledger')
                elif aid == 'G0':
                    require(W.R.read_json(directory/'derived_query_check.json')['status'] == 'VERIFIED_EXISTING_JOINT_QUERY_NO_RECOMPUTATION', 'derivedG0 own saved-only query check')
                phases.append(dict(active,**status))
                write_new((directory/'resource_phase_receipt.json').relative_to(ROOT).as_posix(),phases[-1])
                active = None
        audits = W.audit_inner_equivalence(fold)
        seals = []
        for arm in c['arms']:
            aid = arm['id']
            sealfile = fold/(aid+'_query')/'prediction_seal.json'
            seal = W.R.read_json(sealfile)
            require(seal['status'] == 'H_ONLY_SEALED' and seal['card_sha256'] == pin(CONTRACT)['sha256']
                    and seal['case'] == 'A1' and seal['arm'] == aid, 'own five sealed resource outputs')
            require(W.Q.sha(fold/(aid+'_query')/'prediction.npz') == seal['artifact']['sha256'], 'sealed resource prediction bytes')
            seals.append(dict(arm=aid,seal_sha256=W.Q.sha(sealfile),prediction_sha256=seal['artifact']['sha256']))
        require(len(phases) == 10 and len(seals) == 5 and time.monotonic() < deadline, 'all10 phases/five outputs within1650s')
        terminal = dict(status='PASS',scope=c['scope'],phases=phases,seals=seals,inner_equivalence=audits,source_learning_calls=4,
                        derived_G0_fit_wrappers=1,worker_phases=10,scientific_real_data_fits=0)
    except BaseException as error:
        if active is not None:
            failure_receipt = directory/'resource_phase_receipt.json'
            if not failure_receipt.exists():
                failure = dict(active,status='COMPUTATIONAL_INCOMPLETE',error=repr(error),retry=False)
                supervisor = directory/'supervisor.json'
                if supervisor.is_file():
                    failure['supervisor'] = read(supervisor.relative_to(ROOT).as_posix())
                write_new(failure_receipt.relative_to(ROOT).as_posix(),failure)
        terminal = dict(status='COMPUTATIONAL_INCOMPLETE_NO_SCIENTIFIC_NEGATIVE',error=repr(error),failed_phase=active,phases=phases,
                        scientific_real_data_fits=0,retry=False)
    terminal.update(seconds=time.monotonic()-start,real_RNA_read=False,scientific_scoring=False,full_goals='BOTH_ACTIVE_UNPROVEN',
                    graph_attempt_id=admission['attempt']['id'],contract_sha256=pin(CONTRACT)['sha256'],root_release=pin(root_release))
    write_new(c['output']+'/receipt.json',terminal)
    return terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode',required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--runner-review',required=True)
    p.add_argument('--driver-review',required=True)
    p = sub.add_parser('run')
    p.add_argument('--root-release',required=True)
    args = parser.parse_args()
    result = prepare(args.runner_review,args.driver_review) if args.mode == 'prepare' else run(args.root_release)
    print(json.dumps(result,allow_nan=False))
    return 2 if result['status'] == 'COMPUTATIONAL_INCOMPLETE_NO_SCIENTIFIC_NEGATIVE' else 0


if __name__ == '__main__':
    raise SystemExit(main())
