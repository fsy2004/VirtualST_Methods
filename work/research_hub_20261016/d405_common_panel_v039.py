"""Header-only common exported-symbol target namespace; not a run freeze."""
import csv
import gzip
import hashlib
import json
from pathlib import Path


def run():
    root=Path(__file__).resolve().parents[2];folder=Path(__file__).resolve().parent
    audit=json.loads((folder/'d405_fitting_payload_v039.json').read_text(encoding='utf-8-sig'))
    sets=[];headers=[]
    for case in audit['cases']:
        # Use the already audited actual author count file, never Ensembl-row indices.
        record=case['files']['counts'] if 'counts' in case['files'] else case['files']['raw_counts']
        path=root/record['path']
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        if h!=record['sha256']:raise ValueError('actual count-header ancestor differs')
        with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as stream:
            genes=next(csv.reader(stream,delimiter='\t'))[1:]
        if len(set(genes))!=len(genes):raise ValueError('ambiguous exported gene symbols')
        sets.append(set(genes));headers.append(dict(case_id=case['case_id'],path=record['path'],sha256=h,
            genes=len(genes),ordered_symbols_sha256=hashlib.sha256(json.dumps(genes,separators=(',',':')).encode()).hexdigest()))
    genes=sorted(set.intersection(*sets))
    digest=hashlib.sha256(json.dumps(genes,separators=(',',':')).encode()).hexdigest()
    if len(genes)!=13538 or digest!='51901c71ceb80d1f7dbffaf7c68ebe1ae6230be92299063591d917b6b50bf4b8':
        raise ValueError('declared complete common target universe changed')
    result=dict(schema='d405.common_exported_panel.v039',status='DRAFT_NAMESPACE_NOT_EXPERIMENT_FREEZE',
        namespace='exact retained author symbols/locus labels; case sensitive; no Ensembl numeric index substitution',
        eligibility='intersection of all four existing F exported headers; no expression/performance filter',
        limitation='historical export/QC availability may depend on RNA; conditional retained-panel endpoint, not full genome or RNA-independent assay coverage',
        historically_adaptive=True,headers=headers,gene_count=len(genes),ordered_symbols_sha256=digest,genes=genes,
        new_RNA_values_parsed=False,H_payloads_read=False,scientific_run=False)
    (folder/'d405_common_panel_v039.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='genes'},indent=2))


if __name__=='__main__':run()
