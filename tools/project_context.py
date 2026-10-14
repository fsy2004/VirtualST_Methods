"""Small source-linked project context packet; no model/scientific imports."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def pin(relative):
    data=(ROOT/relative).read_bytes()
    return {'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}


def refresh_decisions():
    text=(ROOT/'DECISIONS.md').read_text(encoding='utf-8')
    matches=list(re.finditer(r'^## (D\d+) / ([^/\n]+) / (.+)$',text,re.M))
    records=[]
    for i,m in enumerate(matches):
        end=matches[i+1].start() if i+1<len(matches) else len(text)
        records.append({'id':m[1],'date':m[2].strip(),'title':m[3].strip(),
            'path':'DECISIONS.md','line':text.count('\n',0,m.start())+1,
            'section_text_sha256':hashlib.sha256(text[m.start():end].encode('utf-8')).hexdigest(),
            'policy':'Locator only; read original decision and latest supersession.'})
    out=ROOT/'knowledge/decision_index.jsonl'
    out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf-8')
    return len(records)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh-decisions',action='store_true')
    args=parser.parse_args()
    count=refresh_decisions() if args.refresh_decisions else None
    project=json.loads((ROOT/'knowledge/project.json').read_text(encoding='utf-8'))
    paths=['protocols/RESEARCH_PRINCIPLES_20261014.md','knowledge/PROJECT_MEMORY.md',
           'PLAN.md','STATE.md','knowledge/project.json','docs/agents/context.md',
           'docs/agents/innovation.md','knowledge/tissue_state_model_20261014.md',
           'literature/coverage_expansion_20261014/COVERAGE_FRONTIER.md']
    packet={'phase':project['phase'],'status':project['status'],'model':project['model'],
        'goal':'Useful VirtualST improvement; improving existing methods is innovation.',
        'current_method':project['current_recommendation'],
        'next':'Construct observation-tied count operator/direct control; read exact source gaps alongside it.',
        'recovery':'Full mandate/current PLAN after compaction; current principles then live STATE/Git/original source.',
        'pins':[pin(p) for p in paths],
        'head':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        'decision_index_refreshed':count,'scientific_execution':False}
    print(json.dumps(packet,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
