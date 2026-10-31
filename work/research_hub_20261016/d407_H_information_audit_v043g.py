"""Read-only H scalar information audit, no Torch/model/RNA imports or writes."""
import os,sys,json,math,hashlib,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
CASES=('A1','B1','D1');ROLES=('weights','geometry','rgb')
BANK=HERE/'d407_whole_histology_local_v043d/run01/H_bank/bank.json'
RECOVERY=HERE/'d405_full_information_recovery_v039.json';AUDIT=HERE/'d405_fitting_payload_v039.json'
TARGET='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json'
OUTPUT=HERE/'d407_H_information_audit_v043g.json'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def safe(relative):
    assert isinstance(relative,str) and ':' not in relative and '\\' not in relative and '..' not in Path(relative).parts
    p=ROOT/relative;assert p.resolve().is_relative_to(ROOT)
    for v in (p,*p.parents):
        if v==ROOT.parent:break
        info=v.lstat();assert not v.is_symlink() and not (getattr(info,'st_file_attributes',0)&0x400)
    return p

def stats(a):
    a=np.asarray(a,float);variance=float(np.var(a));low=float(a.min());high=float(a.max())
    return dict(n=len(a),minimum=low,maximum=high,mean=float(a.mean()),population_variance=variance,population_std=float(np.sqrt(variance)),range=high-low,unique_exact=int(len(np.unique(a))),unique_rounded12=int(len(np.unique(np.round(a,12)))),nonconstant_above_1e_minus10_relative=(high-low)>1e-10*max(1.,abs(low),abs(high)))

def main():
    start=time.monotonic();assert not OUTPUT.exists(),'exclusive audit receipt only'
    frozen=[HERE/name for name in ('d407_patient_operator_v043f.py','d407_patient_operator_runner_v043f.py','d407_joint_native_v043e.py','d407_joint_native_runner_v043e.py','d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py')]
    before={str(p.relative_to(ROOT)):sha(p) for p in frozen}
    recovery=read(RECOVERY);audit=read(AUDIT);bank=read(BANK);assert bank['status']=='H_ONLY_BANK_SEALED' and set(bank['cases'])==set(CASES) and len(bank['ids'])==108
    target=next(r for r in recovery['bank_metadata'] if r['path']==TARGET);assert sha(safe(TARGET))==target['sha256']
    render=target['image_spec']['render_recipe'];assert render['recipe']=='native_support_centered_patch14_clipped_average_bilinear_geometry_v002' and render['weight_recipe']=='cell_intersection_clipped_bag_divided_by_clipped_bag_area_no_post_normalization'
    assert render['normalization']=='(rgb/255-.5)/.5' and render['physical_capture_claim'] is False and render['capture_kernel']=='UNKNOWN'
    bankbefore={name:sha(BANK.parent/bank[name]['file']) for name in ('tokens','weights','positions')}
    assert all(bankbefore[name]==bank[name]['sha256'] for name in bankbefore)
    normalized=np.load(BANK.parent/bank['weights']['file'],mmap_mode='r',allow_pickle=False)
    member_proofs={};feature_proofs=[];case_results={};arrays={r:[] for r in ROLES};all_sums=[]
    for case in CASES:
        positions=[i for i,c in enumerate(bank['cases']) if c==case];selected=[bank['ids'][i] for i in positions];assert len(selected)==36 and len(set(selected))==36
        f=next(c for c in audit['cases'] if c['case_id']==case)['files']['features'];fp=safe(f['path']);assert sha(fp)==f['sha256']
        with np.load(fp,allow_pickle=False) as z:ids=z['spot_ids'].tolist()
        assert len(ids)==len(set(ids));index={sid:i for i,sid in enumerate(ids)};ix=[index[s] for s in selected];feature_proofs.append(dict(case=case,path=f['path'],sha256=f['sha256'],read_members=['spot_ids'],embeddings_read=False))
        values={}
        for role in ROLES:
            members=[r for r in recovery['bindings'] if r['target_manifest']==TARGET and r['case_id']==case and r['role']==role]
            by_index={}
            for row in members:
                wanted=[i for i in ix if row['start']<=i<row['stop']]
                if not wanted:continue
                assert row['status']=='VERIFIED_RETAINED_INPLACE_ALIAS' and (row['same_case'] or (row['exact_content_cross_case_alias'] and row['alias_does_not_merge_sources'])) and row['role_match'] and row['canonical_case'] in CASES and row['canonical_role']==role and all(row['recipe_matches'].values())
                p=safe(row['physical_path']);stamp=(p.stat().st_size,p.stat().st_mtime_ns);digest=sha(p);assert digest==row['sha256'] and stamp[0]==row['bytes']
                a=np.load(p,mmap_mode='r',allow_pickle=False);assert list(a.shape)==row['shape'] and a.dtype.str==row['dtype']=='<f8'
                for i in wanted:
                    assert i not in by_index;by_index[i]=np.array(a[i-row['start']],copy=True)
                del a
                assert stamp==(p.stat().st_size,p.stat().st_mtime_ns)
                member_proofs[row['physical_path']]=dict(case=case,role=role,path=row['physical_path'],sha256=digest,bytes=stamp[0],start=row['start'],stop=row['stop'],selected_rows_read=len(wanted),recipe_all_matches=True,physical_holder_case=row['canonical_case'],logical_case_identity_retained=True,exact_content_cross_case_alias=row['exact_content_cross_case_alias'])
            assert len(by_index)==36;values[role]=np.stack([by_index[i] for i in ix]);assert np.isfinite(values[role]).all();arrays[role].append(values[role])
        w=values['weights'];geo=values['geometry'];rgb=values['rgb'];assert w.shape==(36,196) and geo.shape==(36,2) and rgb.shape==(36,6) and (w>=0).all()
        sums=np.sum(w,axis=1);accurate=np.array([math.fsum(row.tolist()) for row in w]);assert (sums>0).all();all_sums.extend(sums.tolist())
        normalized_difference=float(np.max(np.abs(w/sums[:,None]-normalized[positions])))
        names=['local_normalized_RGB_mean_R','local_normalized_RGB_mean_G','local_normalized_RGB_mean_B','context_normalized_RGB_mean_R','context_normalized_RGB_mean_G','context_normalized_RGB_mean_B']
        case_results[case]=dict(selected_supports=36,ordered_ids=selected,ordered_original_rows=ix,raw_weight_sum=stats(sums),fsum_weight_sum=stats(accurate),max_weight_sum_distance_from_one=float(np.max(np.abs(sums-1))),weights_already_unit_sum_at_1e12=bool(np.all(np.abs(sums-1)<=1e-12)),normalized_bank_weights_max_difference=normalized_difference,geometry=dict(log_normalized_image_bag_mass=stats(geo[:,0]),valid_local_image_intersection_fraction=stats(geo[:,1])),geometry_log_vs_log_numpy_weight_sum_max_difference=float(np.max(np.abs(geo[:,0]-np.log(sums)))),RGB={n:stats(rgb[:,j]) for j,n in enumerate(names)})
    after={str(p.relative_to(ROOT)):sha(p) for p in frozen};assert before==after
    bankafter={name:sha(BANK.parent/bank[name]['file']) for name in ('tokens','weights','positions')};assert bankbefore==bankafter
    for relative,proof in member_proofs.items():assert sha(safe(relative))==proof['sha256']
    pooled_geo=np.concatenate(arrays['geometry']);pooled_rgb=np.concatenate(arrays['rgb'])
    result=dict(schema='d407.H_information_audit.v043g',status='READ_ONLY_SCALAR_H_AUDIT_COMPLETE',cases=list(CASES),supports=108,scientific_evidence=False,RNA_reads=0,model_imports=0,torch_imported='torch' in sys.modules,forwards=0,fits=0,source_changes=0,metadata_inputs=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in (RECOVERY,AUDIT,BANK)],target_bank=dict(path=TARGET,sha256=target['sha256'],image_spec=target['image_spec']),producer_source_evidence=[dict(path='src/virtualst/native_response_optimized_v001/imaging.py',sha256=sha(ROOT/'src/virtualst/native_response_optimized_v001/imaging.py'),lines='29-40 render recipe;115-134 weights/geometry/RGB means;506-509 persisted roles'),dict(path='src/virtualst/native_image_learning/cache_io.py',sha256=sha(ROOT/'src/virtualst/native_image_learning/cache_io.py'),lines='274-279 explicit side channel names;375-387 geometry is not XY')],field_definitions=dict(weights='196 raster patch intersection areas divided by CLIPPED local image bag area; sum constrained to1, no post-normalization at original rendering. Quadrature weights, not physical capture/cell counts.',geometry0='log of actual sum of already area-normalized image-bag weights; named log_native_mass/log_native_crop_mass by producer/consumer. Not log absolute area or inferred capture exposure.',geometry1='local nominal square intersection fraction with source image fx*fy; image validity, not physical assay/capture fraction.',RGB='Six channel means of rendered local/context 224x224 views AFTER (rgb/255-.5)/.5 normalization, bilinear sampling and declared white padding. Means of normalized RGB, not raw pixels, cells or nucleic density.',positions='Separately supplied native support pixel XY, not geometry2.'),per_case=case_results,pooled=dict(raw_weight_sum=stats(np.asarray(all_sums)),geometry=[stats(pooled_geo[:,j]) for j in range(2)],RGB=[stats(pooled_rgb[:,j]) for j in range(6)]),feature_ID_inputs=feature_proofs,verified_selected_physical_members=list(member_proofs.values()),selected_raw_roles_only=list(ROLES),local_context_raw_prefix_payloads_read=False,discarded_explicit_channels=['geometry2','RGB6','raw scalar local weight sum (after original area normalization)'],current_bank_contract='ORIGINAL14 late local/context197-token subset + normalized196localweights + supportXY; not the complete original five-role provider information.',interpretation='Explicit omitted scalar channels may be redundant with retained tokens; this audit does not establish information-theoretic irrecoverability, usefulness, native-count association or a reason to change ongoing F. Same-input F comparison remains valid within its declared subset.',frozen_source_sha256_before=before,frozen_source_sha256_after=after,bank_member_sha256_before=bankbefore,bank_member_sha256_after=bankafter,scalar_members_unchanged=True,audit_development_note='Initial stricter same-physical-case assertion stopped before final receipt; inspected recovery exact-content aliases and aligned guard with frozen provider (verified SHA/recipe, logical identity retained). Selected ROI touches only A1/B1/D1 physical holders, no C1/EH. No source/input mutation.',seconds=time.monotonic()-start)
    assert not result['torch_imported']
    with OUTPUT.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],supports=108,per_case={c:dict(weight_sum=case_results[c]['raw_weight_sum'],geometry=case_results[c]['geometry'],RGB_ranges={k:[v['minimum'],v['maximum']] for k,v in case_results[c]['RGB'].items()}) for c in CASES},members_verified=len(member_proofs),output=str(OUTPUT.relative_to(ROOT)))))
if __name__=='__main__':main()
