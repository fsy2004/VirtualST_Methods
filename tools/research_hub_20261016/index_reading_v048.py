"""Recover every existing reading observation; never promote a reading-depth claim."""
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def rows(path):
    return [json.loads(line) for line in (ROOT/path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def main():
    index='knowledge/reading_index.jsonl';observations=rows(index)
    queue=[]
    for i,row in enumerate(observations,1):
        queue.append(dict(id=row.get('id',f'INDEX_LINE_{i}'),source=dict(path=index,line=i),
                          kind='title_group' if 'title_variants' in row else 'reading_observation',
                          status='RECOVERED_REFERENCE_DEPTH_UNCHANGED'))
    domain=[]
    for path in ['literature/studies.jsonl','literature/paradigm_reset_20261012/cs_sources.jsonl',
                 'literature/paradigm_reset_20261012/vst_sources.jsonl',
                 'literature/method_increment_20261016/design_sources.jsonl']:
        for i,row in enumerate(rows(path),1):
            domain.append(dict(id=row.get('id',row.get('study_id',f'{path}:{i}')),title=row.get('title',''),
                               source=dict(path=path,line=i),depth=row.get('reading_depth',row.get('read_depth','SEE_ORIGINAL_RECORD')),
                               status='DEEP_READING_RECONCILIATION_PENDING'))
    coverage=dict(schema='virtualst.full_reading_continuation.v1',date='2026-11-08',
                  authority='Latest user: full previously requested multidisciplinary reading, not a selected-paper quota',
                  policy='Counts are retrieval records, not independent studies or completed reads. Exact-title groups may contain unresolved version aliases. Metadata noise is retained for explicit scope review.',
                  index_pin=dict(path=index,sha256=hashlib.sha256((ROOT/index).read_bytes()).hexdigest()),
                  observations=queue,domain_reading_frontier=domain,
                  narrative_source_ledgers=[
                      'knowledge/methods/molecular_grounded_virtualst/reconstruction_20261025/molecular_foundation.md',
                      'knowledge/methods/molecular_grounded_virtualst/reconstruction_20261025/theory_transfer.md',
                      'knowledge/methods/molecular_grounded_virtualst/math_ai_transfer.md',
                      'knowledge/methods/molecular_grounded_virtualst/LEARNING_SYNTHESIS.md',
                      'literature/direction_discovery_20261103/root_sources.json'],
                  current_new_reading='literature/direction_discovery_20261103/morphology_count_v048.md',
                  work_order='Reconcile inherited versions/depth for all domain records; read original Methods, results, supplements and operative code; connect each applicable mechanism to training/query construction. No fixed-paper stopping quota.')
    target=ROOT/'literature/direction_discovery_20261103/reading_coverage_v048.json'
    target.write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(index_observations=len(queue),domain_records=len(domain),complete_full_reads_claimed=False)))

if __name__=='__main__':main()
