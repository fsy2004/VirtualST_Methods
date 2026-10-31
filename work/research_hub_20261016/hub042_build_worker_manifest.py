"""Explicit F3 worker closure; hashes only named existing files, no tensor loads."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CASES=('A1','B1','D1')

def build():
    start=time.monotonic(); records={};aliases=[];external=set();seen=set();nodes=[]
    def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
    def add(p,role,expected=None,case=None):
        p=Path(p).as_posix()
        if p in records:
            if expected and records[p]['sha256']!=expected:raise ValueError('conflicting expected content')
            return
        f=ROOT/p
        if f.is_symlink() or not f.resolve().is_relative_to(ROOT):raise ValueError('closure escape')
        before=f.stat();h=hashlib.sha256()
        with f.open('rb') as stream:
            for b in iter(lambda:stream.read(65536),b''):h.update(b)
        after=f.stat()
        if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise ValueError('mutating transport member')
        if expected and h.hexdigest()!=expected:raise ValueError('prior provenance hash mismatch '+p)
        records[p]=dict(path=p,target_relative_path=p,bytes=after.st_size,sha256=h.hexdigest(),role=role,case_id=case,prior_hash_matched=bool(expected),verification='ACTUAL_STREAMED_SHA256_NO_PAYLOAD_PARSE')
    def resolve(mod):
        for p in [Path(*mod.split('.')).with_suffix('.py'),Path(*mod.split('.'))/'__init__.py']:
            if (ROOT/p).is_file():return p.as_posix()
    def source(p):
        if p in seen:return
        seen.add(p);add(p,'EXECUTION_SOURCE');tree=ast.parse((ROOT/p).read_text(encoding='utf-8-sig'))
        package=Path(p).parent.parts
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.Import):modules=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom):
                base='.'.join(package[:len(package)-node.level+1]) if node.level else ''
                mod='.'.join(x for x in (base,node.module or '') if x)
                modules=[mod]+[mod+'.'+x.name for x in node.names if x.name!='*']
            for mod in modules:
                q=resolve(mod)
                if q:source(q)
                elif mod.split('.')[0] not in ('src','work','tools'):external.add(mod.split('.')[0])
                elif len(mod.split('.'))<=2:pass
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__' and node.args and isinstance(node.args[0],ast.Constant):external.add(str(node.args[0].value).split('.')[0])
        # Include package initializers that Python executes implicitly.
        for parent in Path(p).parents:
            if str(parent)=='.':break
            q=(parent/'__init__.py').as_posix()
            if (ROOT/q).is_file():source(q)
    source('work/research_hub_20261016/d406_count_context_qualification_v041.py')
    source('work/research_hub_20261016/d406_current_resource_worker_v041.py')
    source('work/research_hub_20261016/hub042_worker_entry.py')
    for path in ('protocols/d406_collective_H_prep03_v041.json','protocols/d406_collective_actual_F3_fit02_v041.json'):add(path,'IMMUTABLE_TEMPLATE_NOT_EXECUTION_AUTHORITY')
    card=read('protocols/d406_collective_H_prep03_v041.json')
    for x in card['metadata'].values():add(x['path'],'REQUIRED_METADATA',x['sha256'])
    add(card['target_bank_manifest'],'TARGET_BANK_METADATA')
    rec=read(card['metadata']['recovery']['path']);audit=read(card['metadata']['F_audit']['path'])
    selected=[x for x in rec['bindings'] if x['target_manifest']==card['target_bank_manifest'] and x['case_id'] in CASES and x['role'] in ('local','context','weights','geometry','rgb')]
    for x in selected:
        add(x['physical_path'],'F3_H_ROLE',x['sha256'],x['case_id'])
        aliases.append({k:x[k] for k in ('logical_path','physical_path','target_manifest','case_id','role','start','stop','sha256','bytes')})
    bankpaths={card['target_bank_manifest']}|{x['path'] for x in rec['bank_metadata'] if x['path'] in {p.get('bank_manifest') for p in rec['physical_byte_proofs'] if p['case_id'] in CASES}}
    for p in bankpaths:
        x=next(x for x in rec['bank_metadata'] if x['path']==p);add(p,'H_BANK_METADATA',x['sha256'])
    for c in audit['cases']:
        if c['case_id'] not in CASES:continue
        for role in ('features','counts','selection'):
            x=c['files'][role];add(x['path'],'F3_PROVENANCE_'+role,x['sha256'],c['case_id'])
        x=c['converted_assay']['metadata'];add(x['path'],'F3_ASSAY_METADATA',x['sha256'],c['case_id'])
        for role in ('counts','observed'):
            x=c['converted_assay']['files'][role];add(x['path'],'F3_ASSAY_'+role,x['sha256'],c['case_id'])
    bp=card['metadata']['original_ancestry_bundle']['path'];bundle=read(bp)
    tree=ast.parse((ROOT/'src/virtualst/native_image_learning/pretrained_tail.py').read_text(encoding='utf-8'))
    shapes=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TAIL_SHAPES' for t in n.targets))
    for key,shape in shapes.items():
        key='blocks.11.'+key[len('block.'):] if key.startswith('block.') else key
        x=bundle['inventory']['ancestry'][key]
        if tuple(x['shape'])!=shape:raise ValueError('original14 shape mismatch')
        add((Path(bp).parent/x['file']).as_posix(),'ORIGINAL14_IMAGE_ONLY',x['sha256'])
    base=bundle['image_spec']['base_reference'];add(base['license_path'],'ORIGINAL_LICENSE',base['license_sha256'])
    add('manifests/d406_worker_execution_identity_v042.json','EXECUTION_IDENTITY')
    add('manifests/d406_graph_owner_transfer_v041_v042.json','ACTUAL_ACK_TRANSFER_RECEIPT')
    output=dict(schema='virtualst.selected_worker_transport.v042',status='ACTUAL_HASHED_SELECTED_EXECUTION_CLOSURE',root=str(ROOT),namespace='External bounded worker only; no canonical graph copied or second scientific checkout',cases=list(CASES),records=list(records.values()),aliases=aliases,total_files=len(records),total_bytes=sum(x['bytes'] for x in records.values()),original14_count=sum(x['role']=='ORIGINAL14_IMAGE_ONLY' for x in records.values()),external_import_names=sorted(external),runtime='Not transported; inspect existing host Python/PyTorch/CUDA compatibility before runtime import. No installer.',completion_scope='Fresh Hprep + resource + F3 fitting selected inputs and static local import closure; no historical work tree or full base weights required by selected original14 loader',sealed_numeric_payloads_included=False,prepared_cache_migration='NOT_USED; fresh current-source producer required',seconds=time.monotonic()-start,real_fits=0,payloads_parsed=0)
    if output['original14_count']!=14:raise ValueError('14 ancestry members required')
    (HERE/'hub042_worker_transport_manifest.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:output[k] for k in ('status','total_files','total_bytes','original14_count','seconds')}))
    return output
if __name__=='__main__':build()
