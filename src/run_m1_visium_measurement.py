"""One frozen targeted-probe measurement read, with zero model fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import datetime,hashlib,json,sys,time
import numpy as np,psutil
from src.m1_visium_measurement import summarize_marker_fraction
from src.m1_count_field import build_hierarchy
from src.m1_visium_reader import read_joined_counts

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(argument):
    start=time.monotonic();process=psutil.Process();cpu=sum(process.cpu_times()[:2]);sampled=process.memory_info().rss
    path=ROOT/argument;card=json.loads(path.read_text(encoding='utf-8-sig'))
    for name,expected in card['source_locks'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Source lock mismatch: '+name)
    directory=path.parent/'run01';directory.mkdir(exist_ok=True)
    with (directory/'invocation.json').open('x',encoding='utf-8') as f:json.dump(dict(card_sha256=sha(path),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),attempt=1,models_fit=0,patient='LUAD_No2_A'),f,indent=2)
    try:
        bank=np.load(ROOT/card['geometry_bank'],allow_pickle=False)
        names=bank['barcodes'].astype(str);g=bank['geometry_fullres_xy'];mass=bank['equal_site_mass'];a=bank['operators']
        if len(names)!=2575 or a.shape!=(2,2575) or len(set(names))!=2575:raise ValueError('Frozen support invalid')
        # This geometry-only projection is built before actual count arrays.
        tree=build_hierarchy(np.zeros((len(names),1)),g,mass,max_depth=4)
        projection=np.zeros((len(names),len(names)))
        leaves=[n for n in tree['nodes'] if n['left'] is None]
        for node in leaves:
            ids=node['ids'];weights=mass[ids]/mass[ids].sum()
            projection[np.ix_(ids,ids)]=np.broadcast_to(weights,(len(ids),len(ids)))
        c,l=read_joined_counts(ROOT/card['filtered_matrix'],card['marker_ensembl'],names,expected_shape=(17943,2575))
        measurement=summarize_marker_fraction(c,l,a,mass,projection=projection)
        # Per-site measured arrays remain ignored, never inside tracked summary.
        field=measurement.pop('field');variance=measurement.pop('native_variance');measurement.pop('normalized_mass')
        invalid=measurement.pop('invalid_site_indices');reasons=measurement.pop('unavailable_reasons')
        measurement['invalid_site_count']=len(invalid);measurement['unavailable_reason_counts']={name:len(values) for name,values in reasons.items()}
        sampled=max(sampled,process.memory_info().rss)
        result=dict(schema='virtualst.visium_no2a_measurement.v1',decision='MEASUREMENT_CONTRACT_HEADROOM_ONLY' if measurement['technical_entry_eligible'] else 'STOP_MEASUREMENT_ENTRY',measurement=measurement,card_sha256=sha(path),patient_count=1,native_sites=len(names),projection_leaves=len(leaves),models_fit=0,other_patient_outcomes_opened=False,numeric_real_RNA_read=True,source_join_exact=True,interpretation='Onepatient technical geometry-defined targeted-probe measured localization and conditional-count noise only; no biology/independentpatient efficacy/calibration')
        local_arrays=dict(counts=c,library=l,operators=a,mass=mass,geometry=g,barcodes=names,field=np.array([] if field is None else field,dtype=float),native_variance=np.array([] if variance is None else variance,dtype=float),invalid_site_indices=np.array(invalid,dtype=int),leaf_index=np.array([next(j for j,node in enumerate(leaves) if i in node['ids']) for i in range(len(names))]))
        local_arrays.update({f'invalid_reason_{name}':np.array(values,dtype=int) for name,values in reasons.items()})
        np.savez_compressed(directory/'measurement_arrays.npz',**local_arrays)
        result['array_sha256']=sha(directory/'measurement_arrays.npz')
        if (directory/'measurement_arrays.npz').stat().st_size>card['ignored_array_cap_bytes']:raise RuntimeError('Frozen array output cap exceeded')
    except Exception as exc:
        result=dict(schema='virtualst.visium_no2a_measurement.v1',decision='COMPUTATIONAL_STOP_NOT_EVALUATED',card_sha256=sha(path),error=type(exc).__name__+': '+str(exc),models_fit=0)
    result.update(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),internal_wall_seconds=time.monotonic()-start,cpu_seconds=sum(process.cpu_times()[:2])-cpu,sampled_rss_max_bytes=sampled,continuous_peak_verified=False)
    if result['internal_wall_seconds']>card['wall_cap_seconds'] or result['cpu_seconds']>card['cpu_cap_seconds'] or sampled>card['memory_cap_bytes']:
        result['decision']='COMPUTATIONAL_STOP_NOT_EVALUATED';result['resource_failure']=True
    with (directory/'summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ['decision','models_fit','internal_wall_seconds','cpu_seconds','sampled_rss_max_bytes']}))
    if result['decision']=='COMPUTATIONAL_STOP_NOT_EVALUATED':raise SystemExit(1)

if __name__=='__main__':main(sys.argv[1])
