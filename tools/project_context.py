"""Lean source-linked current context and decision locators; stdlib only."""
from pathlib import Path
import argparse
import hashlib
import json
import re
ROOT=Path(__file__).resolve().parents[1]
INDEX='knowledge/decision_index.jsonl'
POINTERS=('PLAN.md','STATE.md','PROJECT_MAP.md','knowledge/methods/stagewise_native_risk/METHOD.md','knowledge/research_hub_20261016/project_reset_20261024/failure_reassessment_v001.md','knowledge/model_policy.json','docs/PROJECT_RETENTION.md')
PATTERN=re.compile(r'^## (D\d+) / ([^/\n]+) / (.+)$',re.M)
POLICY='Locator only; read original decision and latest supersession.'
def path(root,name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Relative source required')
    p=(root/p).resolve()
    if not p.is_relative_to(root.resolve()): raise ValueError('Source escape')
    return p
def project(root):
    return json.loads((root/'knowledge/project.json').read_text(encoding='utf-8-sig'))
def pin(name,root=ROOT):
    raw=path(root,name).read_bytes()
    return dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def sections(root,name):
    raw=path(root,name).read_bytes(); text=raw.decode('utf-8-sig'); matches=list(PATTERN.finditer(text))
    for i,m in enumerate(matches):
        end=matches[i+1].start() if i+1<len(matches) else len(text); section=text[m.start():end]
        yield dict(id=m[1],date=m[2].strip(),title=m[3].strip(),path=name,line=text.count('\n',0,m.start())+1,end_line=text.count('\n',0,end)+1,source_sha256=hashlib.sha256(raw).hexdigest(),section_text_sha256=hashlib.sha256(section.encode('utf-8')).hexdigest(),derived_by='project_context.v1',policy=POLICY),section
def index_rows(root):
    p=root/INDEX
    if not p.exists(): return []
    rows=[json.loads(line) for line in p.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if any(not isinstance(row,dict) for row in rows): raise ValueError('Index rows must be objects')
    return rows
def refresh_decisions(root=ROOT):
    old=index_rows(root)
    history=project(root).get('history',{}).get('decision_sources',[])
    sources=['DECISIONS.md']+[x if isinstance(x,str) else x['path'] for x in history]
    fresh={}
    for name in dict.fromkeys(sources):
        if path(root,name).is_file():
            for row,_ in sections(root,name): fresh[(row['path'],row['id'])]=row
    rows=[]; used=set()
    for row in old:
        key=(row.get('path'),row.get('id'))
        derived=row.get('derived_by')=='project_context.v1' or (row.get('policy')==POLICY and 'section_text_sha256' in row and 'line' in row)
        if derived and key in fresh:
            row=dict(row,**fresh[key]); used.add(key)
        rows.append(row)
    rows.extend(row for key,row in fresh.items() if key not in used)
    unique={}
    for row in rows: unique.setdefault(json.dumps(row,sort_keys=True,ensure_ascii=False),row)
    out=root/INDEX; out.parent.mkdir(parents=True,exist_ok=True); pending=out.with_suffix('.jsonl.pending')
    with pending.open('x',encoding='utf-8',newline='\n') as stream:
        for row in unique.values(): stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    pending.replace(out)
    return len(unique)
def decision(identifier,root=ROOT,max_chars=6000):
    if not re.fullmatch(r'D\d+',identifier) or not 1<=max_chars<=100000: raise ValueError('Invalid decision or character bound')
    hits=[]; grouped={}; remaining=max_chars
    for locator in index_rows(root):
        if locator.get('id')!=identifier or not locator.get('path'): continue
        actual=path(root,locator['path'])
        grouped.setdefault(actual,[]).append(locator)
    for locators in grouped.values():
        name=next((r['path'] for r in locators if r.get('section_text_sha256')),locators[0]['path'])
        for row,text in sections(root,name):
            if row['id']==identifier:
                declared=[r['section_text_sha256'] for r in locators if r.get('section_text_sha256')]
                matches=any(h==row['section_text_sha256'] for h in declared) if declared else None
                hits.append(dict(row,text=text[:remaining],truncated=len(text)>remaining,
                    indexed_section_matches=matches,
                    stale_hash_count=sum(h!=row['section_text_sha256'] for h in declared),
                    manual_locator_count=sum(not r.get('section_text_sha256') for r in locators)))
                remaining=max(0,remaining-len(text)); break
    return dict(decision=identifier,matches=hits,text_character_limit=max_chars)
def context_packet(root=ROOT,refreshed=None):
    p=project(root); names=list(POINTERS)
    current=p.get('current_recommendation') or {}
    if not isinstance(current,dict): raise ValueError('Current recommendation must be an object')
    for key in ('spec','manifest'):
        name=current.get(key)
        if name is not None:
            if not isinstance(name,str) or not name.strip(): raise ValueError('Current method pointer must be a nonempty relative path')
            path(root,name)  # Validate before probing or reading the active source.
            names.append(name)
    names=list(dict.fromkeys(names)); present=[name for name in names if path(root,name).is_file()]
    return dict(phase=p.get('phase'),status=p.get('status'),model=p.get('model'),current_method=p.get('current_recommendation'),next=p.get('immediate_next'),pins=[pin(name,root) for name in present],missing_pointers=[name for name in names if name not in present],decision_index=INDEX,decision_index_refreshed=refreshed,scientific_execution=False)
def component(identifier,root=ROOT,max_chars=6000):
    if not isinstance(identifier,str) or not identifier or len(identifier)>256 or not 1<=max_chars<=100000:
        raise ValueError('Invalid component or character bound')
    source=project(root).get('canonical_indexes',{}).get('components','knowledge/project_components.json')
    registry=json.loads(path(root,source).read_text(encoding='utf-8-sig'))
    matches=[]; remaining=max_chars; total=0
    for section in ('active','resources','source_components','area_routes'):
        for row in registry.get(section,[]):
            if isinstance(row,dict) and row.get('id')==identifier:
                total+=1
                encoded=json.dumps(row,ensure_ascii=False)
                if len(encoded)<=remaining:
                    matches.append(dict(source=source,section=section,row=row)); remaining-=len(encoded)
                elif remaining:
                    matches.append(dict(source=source,section=section,row_text=encoded[:remaining],truncated=True)); remaining=0
    return dict(component=identifier,matches=matches,total_matches=total,
                duplicate_id=total>1,truncated=total>len(matches) or any(m.get('truncated') for m in matches),
                row_character_limit=max_chars,policy='Return every matching stable ID across declared sections; duplicates remain explicit.')

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--refresh-decisions',action='store_true'); parser.add_argument('--decision'); parser.add_argument('--component'); parser.add_argument('--max-chars',type=int,default=6000); args=parser.parse_args()
    if args.decision and args.component: parser.error('Choose --decision or --component')
    count=refresh_decisions() if args.refresh_decisions else None
    result=component(args.component,max_chars=args.max_chars) if args.component else decision(args.decision,max_chars=args.max_chars) if args.decision else context_packet(refreshed=count)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
