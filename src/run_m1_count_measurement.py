"""One prospective fit-only measurement invocation; no model fitting."""
from pathlib import Path
from datetime import datetime, timezone
import json, time
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_her2st_encoder import ROOT, digest
from src.m1_her2st_geometry import load_geometry
from src.m1_her2st_data import read_truth
from src.m1_count_measurement import compartment_operator, measured_fraction, report_observation


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n',encoding='utf-8')


def run(card_path):
    start,cpu=time.perf_counter(),time.process_time()
    card_path=Path(card_path).resolve()
    card=json.loads(card_path.read_text(encoding='utf-8-sig'))
    for path,expected in card['source_sha256'].items():
        if digest(ROOT/path)!=expected:
            raise ValueError(f'source mismatch: {path}')
    if card['sections']!=['A1','B1','C1','D1'] or card['kind']!='FIT_ONLY_NEW_ESTIMAND_MEASUREMENT':
        raise ValueError('role contract differs')
    out=ROOT/card['output_dir']
    out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'card_sha256':digest(card_path),'started_utc':datetime.now(timezone.utc).isoformat()},f)
    results=[]
    process=psutil.Process()
    with threadpool_limits(limits=1):
        for section in card['sections']:
            g=load_geometry(ROOT,section)
            a=compartment_operator(g)
            fingerprint=None if a is None else digest_bytes(a.astype('<f8').tobytes())
            if fingerprint!=card['operator_sha256'][section]:
                raise ValueError('pre-RNA operator changed')
            truth=read_truth(section,g['spot_ids'],frozen_card=card_path)
            z,v=measured_fraction(truth['marker_counts'][:,:2],truth['library_totals'])
            r=report_observation(a,z,v)
            r.update(section=section,operator_sha256=fingerprint,
                     unmeasured_source_slots=len(g['selection_without_count_row']),
                     unknown_annotation_slots=sum(x not in ('connective tissue','invasive cancer','breast glands','adipose tissue','cancer in situ','immune infiltrate') for x in g['compartments']))
            results.append(r)
            guard(start,cpu,process,card)
    available=[r for r in results if r['available']]
    corrected=float(np.mean([r['noise_corrected_zero_squared_error'] for r in available])) if available else None
    margin_count=sum(r['above_operational_margin'] for r in available)
    entry=len(available)>=2 and corrected is not None and corrected>0 and margin_count>=2
    mem=process.memory_info()
    summary={'schema':'virtualst.count_measurement.v1','decision':'MEASUREMENT_ENTRY_ONLY' if entry else 'STOP_MEASUREMENT_ENTRY',
      'card_sha256':digest(card_path),'sections_opened':card['sections'],'new_target_development_opened':[],
      'available_fit_reports':len(available),'above_prespecified_operational_margin':margin_count,
      'mean_noise_corrected_zero_error':corrected,'fit_reports':results,
      'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
      'peak_process_bytes':getattr(mem,'peak_wset',mem.rss),
      'limits':'Working conditional binomial/capture-independence sampling model; new adaptive-development estimand; no candidate fit, efficacy, biological/patient risk/calibration or independent confirmation.'}
    guard(start,cpu,process,card)
    dump(out/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))


def digest_bytes(payload):
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def guard(start,cpu,process,card):
    mem=process.memory_info()
    if time.perf_counter()-start>card['wall_ceiling_seconds'] or time.process_time()-cpu>card['cpu_ceiling_seconds'] or getattr(mem,'peak_wset',mem.rss)>card['peak_ceiling_bytes']:
        raise RuntimeError('measurement resource ceiling reached; retain failed invocation')


if __name__=='__main__':
    import sys
    run(sys.argv[1])
