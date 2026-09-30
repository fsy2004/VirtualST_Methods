"""Reconcile bounded source reads; raw sources remain ignored and v001 frozen."""
import collections, copy, hashlib, json, pathlib, re, subprocess

BASE = pathlib.Path(__file__).resolve().parents[1]
DEST = BASE / 'literature/refresh_20260929'
def rows(fn):
    return [json.loads(x) for x in (DEST / fn).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()
def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values(): yield from walk(v)
    elif isinstance(obj, list):
        for v in obj: yield from walk(v)
def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
data = {x['canonical_family_id']: copy.deepcopy(x) for x in rows('master_2026_sources.jsonl')}
for x in data.values():
    x['schema'] = 'virtualst.master_2026_audit.v2'
    x['audit_cut'] = '2026-09-30'
    x['pdf_evidence'] = x.get('pdf_evidence', [])
    x.setdefault('access_notes', [])
    for e in x['pdf_evidence']:
        if 'path' not in e: e['path'] = e['paths'][0]
aliases = {'coastmiccai2026': 'COAST_2026', 'hexsticml2026': 'HEXST_2026', 'stpbench260905956': 'STP_BENCH_2026',
           'stamparxiv2606036442026': 'STAMP_2026'}
rank = {'prior_registry_not_re_read': 0, 'title_metadata_only': 1, 'abstract_only': 2,
        'abstract_methods_results_scan': 3, 'methods_results_or_key_sections': 4, 'full_article': 5}
inputs = ['full_read_biomed_2026_sources.jsonl', 'full_read_prior_2026_sources.jsonl',
          'full_read_cs_2026_sources.jsonl', 'incremental_methods_full_read_sources.jsonl',
          'root_supplemental_full_read_sources.jsonl', 'stp_bench_full_read_sources.jsonl',
          'stamp_full_read_sources.jsonl', 'concept_vst_full_read_sources.jsonl']
screen = rows('arxiv_incremental_search_20260930.jsonl')
feed = {x['arxiv']: x for x in screen if x.get('record_type') == 'screened_arxiv_family'}
arxiv_to_new = {k: x['family_id'] for k, x in feed.items() if x.get('screening') == 'new_in_scope_candidate'}
verified = {}; pdfs = {}; new_ids = []; merges = []
def identify(r):
    candidate = r.get('canonical_family_id') or r.get('family_id') or r.get('study_id')
    if candidate in arxiv_to_new: candidate = arxiv_to_new[candidate]
    n = norm(candidate)
    if n in aliases: return aliases[n]
    known = {norm(k): k for k in data}
    if n in known: return known[n]
    identifiers = r.get('identifiers', {})
    vals = {str(v).lower() for vs in identifiers.values() for v in (vs if isinstance(vs,list) else [vs])}
    matches = []
    for k, x in data.items():
        old = {str(v).lower() for vs in x.get('identifiers',{}).values() for v in (vs if isinstance(vs,list) else [vs])}
        if vals & old or norm(r.get('title')) == norm(x.get('title')): matches.append(k)
    if len(matches) > 1: raise ValueError(('Ambiguous family', candidate, matches))
    return matches[0] if matches else candidate
def classify(r, fn):
    if fn in ['full_read_prior_2026_sources.jsonl']:
        return 'full_article' if r['reading_class_this_refresh'].startswith('substantive_full') else 'abstract_only'
    if fn == 'full_read_biomed_2026_sources.jsonl':
        s = r['reading_depth_this_pass']
        return 'methods_results_or_key_sections' if ('main_key' in s or 'full_supplement' in s) else 'abstract_only'
    if fn == 'root_supplemental_full_read_sources.jsonl':
        return 'full_article' if r['reading_depth_this_pass'].startswith('substantive_full') else 'abstract_only'
    return 'full_article'
for fn in inputs:
    for line, r in enumerate(rows(fn), 1):
        if 'recovery' in r.get('record_type', ''): continue
        key = identify(r)
        if not key: raise ValueError(('No family identity', fn, line))
        depth = classify(r, fn)
        if key not in data:
            title = r.get('title', '')
            data[key] = {'record_type': 'paper_family', 'schema': 'virtualst.master_2026_audit.v2',
                'canonical_family_id': key, 'title': title[0] if isinstance(title,list) else title,
                'identifiers': {k:(v if isinstance(v,list) else [v]) for k,v in r.get('identifiers',{}).items()}, 'documented_2026_version': True,
                'first_public': {'status': 'unresolved', 'date_or_bound': None, 'basis': 'No first-public lineage verified'},
                'reading_class_this_refresh': 'title_metadata_only', 'source_refs': [], 'task_contract_raw': [],
                'task_group': 'not_yet_harmonized', 'pdf_evidence': [], 'access_notes': [], 'audit_cut': '2026-09-30'}
            new_ids.append(key)
        x = data[key]
        rawdepth = r.get('reading_depth_this_pass') or r.get('reading_depth') or r.get('depth') or r.get('reading', {}).get('depth')
        x['source_refs'].append({'ledger': fn, 'line': line, 'input_id': r.get('canonical_family_id') or r.get('family_id') or r.get('study_id'),
            'primary_url': r.get('source_url') or r.get('primary_url') or r.get('official_abs_url'), 'reading_depth_raw': rawdepth,
            'report': r.get('report') or r.get('report_path') or r.get('narrative')})
        if rank[depth] > rank[x['reading_class_this_refresh']]: x['reading_class_this_refresh'] = depth
        if isinstance(r.get('first_public'),dict): x['first_public'] = r['first_public']
        elif 'first_public_status' in r:
            x['first_public'] = {'status': r['first_public_status'], 'date_or_bound': r.get('first_public_date'),
                'basis': r.get('first_public_basis'), 'evidence_tier': 'original_host_rechecked', 'precision': 'day' if r.get('first_public_date') else 'unresolved'}
        elif r.get('earliest_observed_or_verified_v1_date') and not r.get('version_lineage_status','').startswith('formal_'):
            d = r['earliest_observed_or_verified_v1_date']
            x['first_public'] = {'status': 'before_2026' if d < '2026' else '2026', 'date_or_bound': d,
                'basis': 'original-host version metadata in '+fn, 'evidence_tier': 'original_host_rechecked', 'precision':'day'}
        if r.get('version_lineage_status','').startswith('formal_'):
            x.setdefault('observed_formal_dates',[]).append({'date':r.get('earliest_observed_or_verified_v1_date'),
                'basis':fn, 'earlier_public_unresolved':True})
        # Exact arXiv host date, preserving known older lineages and explicit unresolved cases.
        ident = r.get('study_id')
        if ident in feed and x['first_public']['status'] != 'before_2026':
            x['identifiers'].setdefault('arxiv',[])
            if ident not in x['identifiers']['arxiv']: x['identifiers']['arxiv'].append(ident)
            x['first_public'] = {'status':'2026','date_or_bound':feed[ident]['first_public_observed'][:10],
                'basis':'original arXiv Atom published field; any earlier non-arXiv lineage not globally excluded', 'evidence_tier':'original_host_rechecked','precision':'day'}
        if r.get('first_submitted_utc'):
            x['first_public'] = {'status':'2026','date_or_bound':r['first_submitted_utc'][:10], 'basis':'original arXiv history rechecked','evidence_tier':'original_host_rechecked','precision':'day'}
        if r.get('first_public_verified'):
            x['first_public'] = {'status':'2026','date_or_bound':r['first_public_verified'][:10], 'basis':'original arXiv history rechecked','evidence_tier':'original_host_rechecked','precision':'day'}
        contract = r.get('task_contract') or r.get('training_inference_information') or r.get('training_test_information')
        if contract and contract not in x['task_contract_raw']: x['task_contract_raw'].append(contract)
        x['access_notes'].extend(r.get('access_notes',[]) + r.get('access_failures',[]) + r.get('missing_material',[]))
        artifacts = list(walk(r))
        if isinstance(r.get('local_pdf'),str):
            artifacts.append({'path':r['local_pdf'], 'sha256':r['sha256'], 'bytes':r['bytes'], 'pages':r.get('pages')})
        for e in artifacts:
            if not (e.get('path') and e.get('sha256')): continue
            if not (str(e['path']).replace('\\','/').startswith('work/') or pathlib.Path(e['path']).is_absolute()):
                continue  # Remote repository-relative code paths and historical core-read hashes are not local source artifacts.
            p = BASE / e['path']
            if not p.is_file(): raise ValueError(('Missing evidence', fn, line, str(p)))
            if e['path'] not in verified:
                h = digest(p); size = p.stat().st_size
                verified[e['path']] = {'sha256':h, 'bytes':size}
            actual = verified[e['path']]
            if actual['sha256'].lower()!=e['sha256'].lower() or (e.get('bytes') is not None and actual['bytes']!=e['bytes']):
                raise ValueError(('Receipt mismatch', fn, line, e['path']))
            if p.suffix.lower()!='.pdf': continue
            with p.open('rb') as f: magic=f.read(5)
            if magic!=b'%PDF-': continue
            ev = dict(e); ev.setdefault('pages',r.get('pages')); ev['valid_pdf_magic']=True
            if not ev.get('pages'):
                info=subprocess.run(['pdfinfo',str(p)],capture_output=True,text=True,encoding='utf-8',errors='replace')
                m=re.search(r'^Pages:\s+(\d+)', info.stdout,re.M)
                if not m: raise ValueError(('Unreadable PDF',e['path']))
                ev['pages']=int(m[1])
            if not any(z.get('sha256','').lower()==e['sha256'].lower() for z in x['pdf_evidence']): x['pdf_evidence'].append(ev)
        merges.append({'ledger':fn,'line':line,'canonical_family_id':key,'depth':depth})

task_overrides = {'C2L_ST_2026':'M2_target_slide_partial_assay_augmentation', 'SNR_ST_MIX_2026':'M2_target_slide_partial_assay_augmentation',
 'BIOKERN_2026':'reference_assisted_neighborhood_retrieval', 'MINT_LATENT_2026':'M2_same_sample_cellular_reconstruction',
 'HIERARCHICALDAEW_2026':'M1_claim_with_target_RNA_domain_assignment_unresolved'}
for k,t in task_overrides.items(): data[k]['task_group']=t
for k,x in data.items():
    if x['task_group']=='not_yet_harmonized':
        ids=x['identifiers'].get('arxiv',[])
        s=next((feed[i] for i in ids if i in feed),{})
        x['task_group']=s.get('task_group') or 'M1_candidate_contract_in_source_report'
    x['access_notes']=list(dict.fromkeys(str(z) for z in x['access_notes']))
    for e in x['pdf_evidence']:
        for path in dict.fromkeys([e['path']]+e.get('paths',[])):
            p=BASE/path; h=digest(p)
            if h.lower()!=e['sha256'].lower(): raise ValueError(('Frozen PDF mismatch',k,path))
        if p.read_bytes()[:5]==b'%PDF-': pdfs[h]={'path':e['path'],'bytes':p.stat().st_size,'pages':e.get('pages')}
out=list(data.values())
(DEST/'master_2026_sources_v002.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in out),encoding='utf-8')
candidates=[x for x in out if x['record_type']=='paper_family']
summary={'candidate_families':len(candidates), 'review_families':len(out)-len(candidates),
 'source_generator':{'path':'src/reconcile_literature_refresh_v002.py','sha256':digest(pathlib.Path(__file__))},
 'first_public':dict(collections.Counter(x['first_public']['status'] for x in candidates)),
 'reading':dict(collections.Counter(x['reading_class_this_refresh'] for x in candidates)),
 'new_ids':new_ids, 'merged_input_rows':len(merges), 'verified_receipt_paths':len(verified),
 'unique_pdf_sha256':len(pdfs), 'unique_pdf_bytes':sum(e['bytes'] for e in pdfs.values()),
 'inherited_2026_dates':sum(x['first_public']['status']=='2026' and 'prior_registry' in x['first_public'].get('evidence_tier','') for x in candidates),
 'input_sha256':{fn:digest(DEST/fn) for fn in inputs+['master_2026_sources.jsonl','arxiv_incremental_search_20260930.jsonl']},
 'output_sha256':digest(DEST/'master_2026_sources_v002.jsonl'), 'merges':merges}
(DEST/'master_v002_reconciliation_receipt.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['merges','input_sha256']},ensure_ascii=True,indent=2))
