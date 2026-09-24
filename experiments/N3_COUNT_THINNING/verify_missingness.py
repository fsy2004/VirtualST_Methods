from pathlib import Path
import json,datetime,hashlib,statistics
h=Path('experiments/N3_COUNT_THINNING'); rows=[json.loads(l) for l in (h/'run01_sections.jsonl').read_text().splitlines()]
full_unknown=0; new_unknown=0; no_pair_sections=[]
for r in rows:
 full_unknown+=sum(x is None for q in r['full_delta'] for x in q)
 available=0
 for i in range(32):
  for j in range(3):
   for g in range(8):
    ok=r['half_a_delta'][i][j][g] is not None and r['half_b_delta'][i][j][g] is not None
    available+=ok
    new_unknown+=r['full_delta'][j][g] is not None and not ok
 if available==0:no_pair_sections.append({'section':r['section'],'patient':r['patient']})
d={'verified_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'raw_sections_sha256':hashlib.sha256((h/'run01_sections.jsonl').read_bytes()).hexdigest(),'original_full_unavailable_contrasts':full_unknown,'new_half_unavailable_pairs_with_full_available':new_unknown,'sections_without_any_available_pair':no_pair_sections,'affected_patient_groups_no_available_section_pairs':len(set(x['patient'] for x in no_pair_sections)),'scientific_reruns':0,'count_arrays_read':0}
with (h/'missingness_verification.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(d,f,indent=2);f.write('\n')
print(json.dumps(d,indent=2))
