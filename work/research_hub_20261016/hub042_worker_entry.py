"""Selected staged worker: check-only by default; explicit pinned remote grant required."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
from work.research_hub_20261016 import d406_worker_contract_v042 as W


def pin(path):
    p=Q.owned(path);return dict(path=p.relative_to(Q.ROOT).as_posix(),sha256=Q.sha(p),bytes=p.stat().st_size)

def check(manifest, expected):
    p=Q.owned(manifest)
    if Q.sha(p)!=expected:raise ValueError('external transport manifest SHA differs')
    m=json.loads(p.read_text(encoding='utf-8'))
    if m['status']!='ACTUAL_HASHED_SELECTED_EXECUTION_CLOSURE' or m['cases']!=['A1','B1','D1'] or m['original14_count']!=14:raise ValueError('selected complete F3 closure required')
    if m['total_bytes']!=sum(x['bytes'] for x in m['records']) or m['total_files']!=len(m['records']):raise ValueError('transport accounting differs')
    seen=set()
    for x in m['records']:
        if x['path']!=x['target_relative_path'] or x.get('case_id') not in (None,'A1','B1','D1') or x['path'] in seen:raise ValueError('ambiguous/sealed transport member')
        W.verify_pin(Q.ROOT,x);seen.add(x['path'])
    for a in m['aliases']:
        if a['case_id'] not in m['cases'] or a['physical_path'] not in seen:raise ValueError('unresolved H alias')
        row=next(x for x in m['records'] if x['path']==a['physical_path'])
        if (row['sha256'],row['bytes'])!=(a['sha256'],a['bytes']):raise ValueError('alias content differs')
    cert=pin('manifests/d406_worker_execution_identity_v042.json');v=json.loads(Q.owned(cert['path']).read_text())
    identity=W.validate_identity(Q.ROOT,dict(owner=v['owner'],epoch=v['epoch'],execution_identity=cert))
    runtime={}
    for name in ('torch','numpy'):
        try:runtime[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:runtime[name]=None
    return dict(status='PREFLIGHT_BYTES_IDENTITY_ONLY',transport_bytes=m['total_bytes'],identity=identity,runtime_distribution_versions=runtime,runtime_compatibility='NOT_RUNTIME_TESTED',torch_imported='torch' in sys.modules)


def execute(manifest,expected,authorization,authorization_sha):
    report=check(manifest,expected)
    p=Q.owned(authorization)
    if Q.sha(p)!=authorization_sha:raise ValueError('external user grant SHA differs')
    grant=json.loads(p.read_text())
    if any(grant.get(k) is not True for k in ('user_authorized_server_connection','user_authorized_selected_transfer','user_authorized_server_computation')):raise ValueError('server remains unauthorized')
    if grant.get('transport_manifest_sha256')!=expected or grant.get('worker_namespace')!=str(Q.ROOT) or grant.get('goal_scope')!='F3_FITTING_QUALIFICATION_ONLY':raise ValueError('specific server scope/namespace differs')
    if not grant.get('user_authorization_reference'):raise ValueError('actual direct-user authorization evidence required')
    if any(v is None for v in report['runtime_distribution_versions'].values()):raise ValueError('required existing runtime unavailable; no install')
    cert=pin('manifests/d406_worker_execution_identity_v042.json');identity=report['identity']
    base=Q.owned(grant['output_directory'])
    if base.exists():raise ValueError('fresh unique job output required; no restart/resume')
    # Preparation, actual primitive pricing and fit each get a newly frozen card.
    # The user grant alone is not resource evidence. This fixed controller freezes
    # the fit card only after inspecting successful same-source fresh receipts.
    base.mkdir(parents=True);Q.atomic_json(base/'preflight.json',report)
    template=json.loads(Q.owned('protocols/d406_collective_H_prep03_v041.json').read_text())
    template.update(owner=identity['owner'],epoch=identity['epoch'],execution_identity=cert,source_hashes=Q.source_hashes(),source_pins=[dict(path=x['path'],sha256=x['sha256']) for x in json.loads(Q.owned(manifest).read_text())['records'] if x['role']=='EXECUTION_SOURCE'],execution_admission_ref=dict(path=p.relative_to(Q.ROOT).as_posix(),sha256=authorization_sha),qualification_id='D406_CURRENT_STREAMED_F3_V042_FRESH')
    relative=lambda p:p.relative_to(Q.ROOT).as_posix()
    prep=base/'prepare';card=base/'prepare_card.json';Q.atomic_json(card,template)
    outcome=Q.execute(relative(card),Q.sha(card),'prepare-h-only',relative(prep))
    if outcome['status']!='RETURNED_FITTING_ONLY':return dict(status='PREPARE_TERMINAL',result=outcome)
    prepared=prep/'prepared.json';resource=base/'resource';resource_card=base/'resource_card.json'
    rc=dict(owner=identity['owner'],epoch=identity['epoch'],execution_identity=cert,status='ROOT_FROZEN',mode='RESOURCE_ONLY_SYNTHETIC_COUNTS',source_hashes=Q.source_hashes(),wrapper_sha256=Q.sha(Q.HERE/'d406_current_resource_worker_v041.py'),prepared_directory=relative(prep),prepared_manifest_sha256=Q.sha(prepared),output_directory=relative(resource),real_RNA_reads=0,optimizer_updates=0,fit_admission=False)
    Q.atomic_json(resource_card,rc)
    result=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d406_current_resource_worker_v041','--card',relative(resource_card),'--sha',Q.sha(resource_card)],cwd=Q.ROOT)
    if result.returncode:return dict(status='RESOURCE_TERMINAL',returncode=result.returncode)
    price=json.loads((resource/'result.json').read_text())
    if price.get('status')!='RESOURCE_PRIMITIVES_ONLY' or price['source_hashes']!=Q.source_hashes() or price['prepared_manifest_sha256']!=Q.sha(prepared) or price['H_supports']!=952 or price['synthetic_count_shape']!=[952,13538] or price['real_RNA_reads']!=0 or price['optimizer_updates']!=0 or price['fit_admission'] is not False:raise ValueError('current actual resource receipt contract differs')
    fit_template=json.loads(Q.owned('protocols/d406_collective_actual_F3_fit02_v041.json').read_text())
    fit_template.update({k:template[k] for k in ('owner','epoch','execution_identity','source_hashes','source_pins','execution_admission_ref','qualification_id')})
    fit_template.update(prepared_manifest_sha256=Q.sha(prepared),startup_gate_rationale=None,template_provenance='Immutable fit02 configuration; this is a NEW current-source cold run, no trainer resume')
    fit_template['teacher_optimizer_contract'].update(source_module_sha256=Q.source_hashes()['d406_teacher_H_solver_v041.py'],status='NEW_CURRENT_SOURCE_FROZEN')
    fit_template['budget']['startup_available_bytes']=5*Q.GIB
    card=base/'fit_card.json';Q.atomic_json(card,fit_template)
    return Q.execute(relative(card),Q.sha(card),'fit',relative(base/'fit'),relative(prep))


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--sha',required=True);p.add_argument('--execute',action='store_true');p.add_argument('--authorization');p.add_argument('--authorization-sha');args=p.parse_args()
    result=execute(args.manifest,args.sha,args.authorization,args.authorization_sha) if args.execute else check(args.manifest,args.sha)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
