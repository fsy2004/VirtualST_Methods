"""Independent D054 summaries from saved contrasts; never reads count/prediction arrays."""
from pathlib import Path
import json, math, statistics, hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):
    x=[v for v in x if v is not None]
    return sum(x)/len(x) if x else None

def label(x):return 1 if x>0.5 else -1 if x<-.5 else 0

def finite(x):return x is not None and isinstance(x,(int,float)) and math.isfinite(x)

def binary(values, requested):
    known=[v for v in values if v is not None]
    count=sum(known); unknown=requested-len(known)
    return {'count':count,'requested':requested,'available':len(known),'unknown':unknown,
            'available_rate':count/len(known) if known else None,
            'lower':count/requested if requested else None,
            'upper':(count+unknown)/requested if requested else None}

def aggregate_sections(rows):
    bypatient={}
    for row in rows:bypatient.setdefault(row['patient'],[]).append(row)
    patients={}
    for p,rr in sorted(bypatient.items()):
        patients[p]={'sections':len(rr)}
        for subset in ['all','full_above_threshold']:
            patients[p][subset]={'included_sections':sum(x[subset]['requested']>0 for x in rr)}
            for endpoint in ['opposing','discordant','threshold_to_zero']:
                patients[p][subset][endpoint]={k:mean([v[subset][endpoint][k] for v in rr]) for k in ['available_rate','lower','upper']}
            for k in ['absolute_pair_difference','absolute_half_a_full','absolute_half_b_full','mean_half_bias']:
                patients[p][subset][k]=mean([v[subset][k] for v in rr])
            patients[p][subset]['requested']=sum(v[subset]['requested'] for v in rr)
            patients[p][subset]['available']=sum(v[subset]['opposing']['available'] for v in rr)
            patients[p][subset]['unknown']=sum(v[subset]['opposing']['unknown'] for v in rr)
        lower=[];upper=[]
        for rep in range(32):
            any_seen=any(v['allocation_any'][rep]['lower'] for v in rr)
            any_unknown=any(v['allocation_any'][rep]['unknown'] for v in rr)
            lower.append(int(any_seen));upper.append(int(any_seen or any_unknown))
        patients[p]['any_conflict']={'lower':mean(lower),'upper':mean(upper),'allocations':32}
    cohort={}
    for subset in ['all','full_above_threshold']:
        cohort[subset]={}
        for ep in ['opposing','discordant','threshold_to_zero']:
            cohort[subset][ep]={k:mean([p[subset][ep][k] for p in patients.values()]) for k in ['available_rate','lower','upper']}
        for k in ['absolute_pair_difference','absolute_half_a_full','absolute_half_b_full','mean_half_bias']:
            vals=[p[subset][k] for p in patients.values()]
            cohort[subset][k]=mean(vals);cohort[subset][k+'_available_patients']=sum(v is not None for v in vals)
        for k in ['requested','available','unknown']:cohort[subset][k]=sum(p[subset][k] for p in patients.values())
    cohort['any_conflict']={k:mean([p['any_conflict'][k] for p in patients.values()]) for k in ['lower','upper']}
    return patients,cohort

def section_summary(row):
    assert len(row['gene_ids'])==8 and len(set(row['gene_ids']))==8
    full=row['full_delta']; aa=row['half_a_delta'];bb=row['half_b_delta']
    assert len(full)==3 and all(len(v)==8 for v in full)
    assert len(aa)==len(bb)==32
    for group in [aa,bb]:
        assert all(len(v)==3 and all(len(z)==8 for z in v) for v in group)
    data=[]; witnesses=[]; alloc=[]
    for rep in range(32):
        observed_any=False;unknown_any=False
        for j in range(3):
            for g in range(8):
                a,b,f=aa[rep][j][g],bb[rep][j][g],full[j][g]
                for v in [a,b,f]:assert v is None or finite(v)
                ok=finite(a) and finite(b)
                opp=(label(a)*label(b)==-1) if ok else None
                if opp:
                    witnesses.append({'allocation':rep,'region':j+1,'gene':row['gene_ids'][g],'a':a,'b':b})
                    observed_any=True
                if not ok:unknown_any=True
                data.append({'subset':finite(f) and abs(f)>.5,'opposing':int(opp) if ok else None,
                             'discordant':int(label(a)!=label(b)) if ok else None,
                             'threshold_to_zero':int((label(a)==0)!=(label(b)==0)) if ok else None,
                             'absolute_pair_difference':abs(a-b) if ok else None,
                             'absolute_half_a_full':abs(a-f) if finite(a) and finite(f) else None,
                             'absolute_half_b_full':abs(b-f) if finite(b) and finite(f) else None,
                             'mean_half_bias':(a+b)/2-f if ok and finite(f) else None})
        alloc.append({'lower':int(observed_any),'unknown':int(unknown_any)})
    out={'section':row['section'],'patient':row['patient'],'allocation_any':alloc,'opposing_witnesses':witnesses}
    for name,chosen in [('all',data),('full_above_threshold',[v for v in data if v['subset']])]:
        out[name]={'requested':len(chosen)}
        for ep in ['opposing','discordant','threshold_to_zero']:out[name][ep]=binary([v[ep] for v in chosen],len(chosen))
        for ep in ['absolute_pair_difference','absolute_half_a_full','absolute_half_b_full','mean_half_bias']:
            out[name][ep]=mean([v[ep] for v in chosen]);out[name][ep+'_available']=sum(v[ep] is not None for v in chosen)
    return out

def main():
    source=HERE/'run01_sections.jsonl'
    raw=[json.loads(line,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x))) for line in source.read_text(encoding='utf-8').splitlines()]
    assert len(raw)==67 and len({v['section'] for v in raw})==67
    result=[section_summary(v) for v in raw]
    patients,cohort=aggregate_sections(result)
    assert len(patients)==23 and cohort['all']['requested']==67*32*24
    doc={'status':'independent_recomputation_complete_pending_comparison_to_runner','verified_at_utc':datetime.now(timezone.utc).isoformat(),
         'method':'Python stdlib recomputation directly from saved raw half contrasts, equal sections within patient and equal patients',
         'sections_sha256':sha(source),'verifier_sha256':sha(Path(__file__)),
         'scientific_reruns':0,'count_arrays_read':0,'prediction_arrays_read':0,'patients':patients,'cohort':cohort,
         'opposing_witness_count':sum(len(v['opposing_witnesses']) for v in result),'sections':result}
    with (HERE/'independent_recomputation.json').open('x',encoding='utf-8',newline='\n') as stream:json.dump(doc,stream,indent=2,allow_nan=False)
    print(json.dumps({'cohort':cohort,'opposing_witness_count':doc['opposing_witness_count']},allow_nan=False))
if __name__=='__main__':main()
