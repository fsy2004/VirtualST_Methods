"""One prospective A-D relative tumor-depth marker measurement; zero models."""
import time
START=time.monotonic();CPU_START=time.process_time()
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,traceback
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_her2st_geometry import load_geometry
from src.m1_her2st_data import read_truth
from src.m1_count_measurement import measured_fraction,report_observation
from src.m1_tumor_distance import tumor_distance_operator

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def operator_sha(a):return None if a is None else hashlib.sha256(a.astype('<f8').tobytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def run(card_arg):
    path=Path(card_arg).resolve();card=json.loads(path.read_text(encoding='utf-8-sig'))
    if card['status']!='FROZEN_BEFORE_RNA' or card['sections']!=['A1','B1','C1','D1'] or card['kind']!='FIT_ONLY_TUMOR_GRADIENT_MEASUREMENT':
        raise ValueError('Prospective exact fitting-role card required')
    if card['scale']!=5000 or card['markers']!=['CD3D','TRAC'] or card['invocations']!=1 or card['models']!=0:
        raise ValueError('Fixed scale/panel/opportunity differs')
    for rel,expected in card['source_locks'].items():
        if sha(ROOT/rel)!=expected:raise ValueError('Source lock mismatch:'+rel)
    out=ROOT/card['output_dir'];out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'card_sha256':sha(path),'started_utc':datetime.now(timezone.utc).isoformat(),'models':0},f)
    proc=psutil.Process();sampled=0;reports=[]
    def guard():
        nonlocal sampled
        mem=proc.memory_info();sampled=max(sampled,mem.rss)
        peak=getattr(mem,'peak_wset',None)
        if time.monotonic()-START>card['wall_cap_seconds'] or time.process_time()-CPU_START>card['cpu_cap_seconds'] or (peak if peak is not None else sampled)>card['memory_cap_bytes']:
            raise RuntimeError('Measurement resource cap exceeded')
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>card['output_cap_bytes']:
            raise RuntimeError('Measurement output cap exceeded')
    try:
        with threadpool_limits(limits=1):
            for section in card['sections']:
                guard();g=load_geometry(ROOT,section);r=tumor_distance_operator(g);a=r['operator']
                if operator_sha(a)!=card['operator_sha256'][section]:raise ValueError('Pre-RNA operator changed')
                truth=read_truth(section,g['spot_ids'],frozen_card=path)
                z,v=measured_fraction(truth['marker_counts'][:,:2],truth['library_totals'])
                needed=np.zeros(len(z),bool) if a is None else r['measured_support']
                # Every frozen measured-support site must have L>1, including
                # any exactly zero coefficient; numeric validity cannot change S.
                if not np.isfinite(z[needed]).all() or not np.isfinite(v[needed]).all():
                    obs={'available':False,'reason':'invalid_required_marker_or_library'}
                else:obs=report_observation(a,z,v)
                if 'contrast' in obs:obs['relative_depth_gradient']=obs.pop('contrast')
                obs.update(section=section,operator_sha256=operator_sha(a),geometry_audit=r['audit'],count_source_sha256=truth['source_sha256'],published_feature_catalog_size=truth['ordered_gene_count'])
                reports.append(obs);save(out/'measurement_journal.json',reports);guard()
        available=[r for r in reports if r['available']]
        corrected=float(np.mean([r['noise_corrected_zero_squared_error'] for r in available])) if available else None
        margin_count=sum(r['above_operational_margin'] for r in available)
        entry=len(available)>=2 and margin_count>=2 and corrected is not None and corrected>0
        mem=proc.memory_info();peak=getattr(mem,'peak_wset',None)
        result={'schema':'virtualst.tumor_gradient_measurement.v1','status':'COMPLETE','decision':'MEASUREMENT_ENTRY_ONLY' if entry else 'STOP_MEASUREMENT_ENTRY','card_sha256':sha(path),'requested_fit_sections':card['sections'],'reports':reports,'available_fit_reports':len(available),'above_operational_margin':margin_count,'mean_noise_corrected_zero_error':corrected,'model_fits':0,'E_H_numeric_reads':0,'startup_inclusive_wall_seconds':time.monotonic()-START,'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,'max_sampled_rss_bytes':sampled,'windows_peak_working_set_bytes':peak,'memory_note':'OS process peak working set when available; otherwise boundary sampled RSS','calibrated_claims':0,'real_efficacy':False,'limits':'Adaptive one-source fitting measurement under conditional Binomial/independent sampling assumptions; relative RNA slope with external H&E pathology, no cell abundance/clinical immune exclusion/causal invasion/confirmed transfer.'}
        guard();save(out/'summary.json',result);guard();print(json.dumps(result,allow_nan=False))
    except Exception as e:
        save(out/'failure.json',{'status':'UNCERTAIN_COMPUTATION_NOT_MEASUREMENT','completed_sections':len(reports),'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':run(sys.argv[1])
