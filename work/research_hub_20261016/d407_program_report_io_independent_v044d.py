"""Independent report-I/O check. Synthetic2181-coordinate/100-step JSON only.
No model, H bank, RNA, optimizer, recovered model or scientific score is opened.
"""
import os,sys,time,json,gzip,hashlib,traceback
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def synthetic_report():
    def vector(i):return [((j*37+i*13)%10007)/10007 for j in range(2181)]
    vectors=[vector(i) for i in range(101)]
    return dict(status='QUALIFIED',learning_complete=True,accepted_steps=100,maximum_accepted_steps=100,
        stop_reason='ALL_PHASES_COMPLETE',seconds=177.125,total_wall_seconds=240.,probe_reserve_seconds=30.,outer_worker_watchdog_seconds=300,
        complete_evaluations_attempted=217,complete_evaluations_returned_qualified=217,complete_evaluations_failed=0,
        selected_J=1.25,selected_R=2.,selected_evaluation=204,unit=vectors[100],final_gradient_J_unit=vector(102),final_gradient_R_unit=vector(103),
        final_projected_gradient_J_infinity=2e-5,gamma_model_parameter=False,scientific_evidence=False,
        trajectory=[dict(accepted_total=i+1,u=vectors[i+1],F=2-i*.001,J=2-i*.001,R=3-i*.001) for i in range(100)],
        step_receipts=[dict(evaluation=i+2,old_u=vectors[i],new_u=vectors[i+1],old_F=2-i*.001,new_F=2-(i+1)*.001,
                            slope=-.01,armijo_bound=2-i*.001-1e-6,new_full_trials=2,new_trial_evaluation_ids=[i+1,i+2]) for i in range(100)],
        stage=dict(status='ACCEPTED_CAP',accepted_steps=100,maximum_steps=100,
            FG_requests=[dict(status='NEW_FULL_EVALUATION',u=vector(i),evaluation=i+1,new_trials_since_commit=1) for i in range(200)],
            callback_receipts=[dict(status='COMMITTED',u=vectors[i+1],evaluation=i+2,accepted_total=i+1) for i in range(100)]),
        evaluation_receipts=[dict(index=i+1,status='QUALIFIED',role='SCIPY_FG_TRIAL',J=2-i*.001,R=3-i*.001,
            gradient_computed=i<205,numerics=dict(maximum_Decimal_precision=108,maximum_score_agreement=1e-95,maximum_logP_agreement=1e-99)) for i in range(217)],
        probe=dict(planned_trials=12,completed_trials=12,feasible_trials=12,all_trials_completed=True,training_update=False,
            threshold=1e-4,maximum_relative_selection_decrease=2e-7,maximum_relative_raw_risk_decrease_descriptive=3e-7,
            steps=[dict(k=k,step=256*2.**(-k),u=vector(k+200),J=1.25+k*1e-6,R=2+k*1e-6,
                relative_decrease=-k*1e-6,raw_relative_decrease_descriptive=-k*1e-6,evaluation=206+k) for k in range(12)]),
        unknown_future_record=dict(unicode_marker='完整诊断 / synthetic ONLY',signed_zero=-0.0,heterogeneous=[None,True,0,1e-250,{'kept':'exact'}]))

def perform(directory):
    import copy,math
    from work.research_hub_20261016 import d407_program_report_io_v044d as I
    from work.research_hub_20261016 import d407_minimum_runner_v043b as R
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    begin=time.monotonic();before=memory();sha=hashlib.sha256(Path(I.__file__).read_bytes()).hexdigest()
    report=synthetic_report();raw=I.encode(report)
    assert len(raw)>2*1024**2
    paths=['accepted_steps','probe.completed_trials','probe.feasible_trials','probe.maximum_relative_selection_decrease']
    archive=directory/'full_fit_report.json.gz'
    compact=I.persist_report(report,archive,private_root=directory,required_paths=paths,
        provenance=dict(test_only=True,source='SYNTHETIC_2181_COORDINATES_100_STEPS',historical_trace_completeness='NOT_APPLICABLE_NO_REAL_MODEL'))
    record=compact['full_report_archive'];expanded=gzip.decompress(archive.read_bytes())
    assert expanded==raw and hashlib.sha256(expanded).hexdigest()==record['json_sha256']
    loaded=I.load_archive(archive,record,private_root=directory)
    assert loaded==report and math.copysign(1.,loaded['unknown_future_record']['signed_zero'])==-1.
    assert record['private'] and record['Git_ignored'] and not record['Git_tracked']
    assert record['scope']=='EXACT_REPORT_OBJECT_SUPPLIED' and record['original_iterative_trace_completeness']=='NOT_INFERRED'
    assert compact['accepted_steps']==100 and compact['stage']['FG_requests_item_count']==200
    assert len(compact['probe']['steps'])==12 and 'unit' not in compact
    for original,small in zip(report['probe']['steps'],compact['probe']['steps']):
        assert 'u' not in small
        for key in ('k','step','J','R','relative_decrease','raw_relative_decrease_descriptive','evaluation'):
            assert type(small[key]) is type(original[key]) and small[key]==original[key]
    arm=dict(accepted_statuses=['QUALIFIED'],diagnostic_bounds=[dict(path='accepted_steps',max=100),
        dict(path='probe.completed_trials',min=12,max=12),dict(path='probe.feasible_trials',min=12,max=12),
        dict(path='probe.maximum_relative_selection_decrease',max=1e-4)])
    R.qualified(compact,arm)
    envelope=dict(status='QUALIFIED_RETURNED_MODEL',report=compact,arrays=dict(path='synthetic_only.npz',sha256='0'*64),meta_sha256='1'*64)
    R.Q.atomic_json(directory/'compact_fit_result.json',envelope)
    compact_bytes=(directory/'compact_fit_result.json').stat().st_size
    assert compact_bytes<2*1024**2 and json.loads((directory/'compact_fit_result.json').read_text())['report']==compact
    negatives=[]
    def rejects(name,fn,allowed=(ValueError,TypeError,OSError)):
        try:fn()
        except allowed as error:negatives.append(dict(test=name,error=type(error).__name__))
        else:raise AssertionError('invalid IO accepted: '+name)
    rejects('UNCHANGED_original2MiB_writer',lambda:R.Q.atomic_json(directory/'too_large_result.json',dict(report=report)))
    assert not (directory/'too_large_result.json').exists()
    oldbytes=archive.read_bytes()
    rejects('exclusive_archive_no_overwrite',lambda:I.write_archive(dict(other='never replace'),archive,private_root=directory),(FileExistsError,))
    assert archive.read_bytes()==oldbytes
    bad=copy.deepcopy(record);bad['sha256']='0'*64
    rejects('compressed_digest_mismatch',lambda:I.load_archive(archive,bad,private_root=directory))
    badraw=copy.deepcopy(record);badraw['json_sha256']='0'*64
    rejects('uncompressed_digest_mismatch',lambda:I.load_archive(archive,badraw,private_root=directory))
    badlen=copy.deepcopy(record);badlen['uncompressed_bytes']=len(raw)-1
    rejects('expanded_length_mismatch',lambda:I.load_archive(archive,badlen,private_root=directory))
    rejects('trusted_expansion_cap',lambda:I.load_archive(archive,record,private_root=directory,max_uncompressed_bytes=1024))
    rejects('path_escape_before_write',lambda:I.write_archive({},'../outside.json.gz',private_root=directory))
    rejects('nonfinite_before_archive',lambda:I.persist_report(dict(status=float('nan')),directory/'nan.json.gz',private_root=directory))
    rejects('nonJSON_before_archive',lambda:I.persist_report(dict(value=set()),directory/'object.json.gz',private_root=directory))
    assert not (directory/'nan.json.gz').exists() and not (directory/'object.json.gz').exists()
    rejects('required_certificate_not_retyped',lambda:I.compact_report(dict(report,accepted_steps=True),required_paths=paths))
    rejects('compact_bound_no_silent_threshold_raise',lambda:I.compact_report(report,required_paths=paths,max_bytes=64))
    # Cap failure leaves private partial evidence; no successful archive manifest
    # or compact publication is returned. Preserve that partial, never delete it.
    rejects('archive_cap_partial_never_published',lambda:I.persist_report(report,directory/'partial.json.gz',private_root=directory,max_uncompressed_bytes=128))
    assert (directory/'partial.json.gz').exists()
    assert sha==hashlib.sha256(Path(I.__file__).read_bytes()).hexdigest()
    return dict(status='PASS',helper_sha256=sha,checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        synthetic_only=True,H_RNA_model_arrays_opened=False,scientific_evidence=False,
        dimensions=dict(parameters=2181,accepted_steps=100,FG_vectors=200,probe_vectors=12),
        uncompressed_bytes=len(raw),gzip_bytes=archive.stat().st_size,compact_fit_result_bytes=compact_bytes,
        full_report_lossless_byte_and_tree_roundtrip=True,original2MiB_writer_unchanged=True,controller_numeric_qualification_paths_exact=True,
        all12_probe_VALUES_exact_private_vectors_omitted=True,unknown_fields_unicode_and_negative_zero_preserved=True,
        private_untracked_ignored_boundary_verified=True,negative_checks=negatives,
        seconds=time.monotonic()-begin,memory_before=before,memory_after=memory(),
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,worker_timeout_seconds=180),
        limitations=['Synthetic serialization only; no actual model qualification/recovery performed',
            'Archive represents exactly the supplied report, never reconstructs missing historical fit trace'])

def main():
    import subprocess,uuid
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:result=perform(p)
        except BaseException as error:result=dict(status='FAIL',error=repr(error),traceback=traceback.format_exc(),synthetic_only=True)
        (p/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');return 0 if result['status']=='PASS' else 2
    p=ROOT/'work/d407_program_report_io_independent_v044d'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        worker=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_program_report_io_independent_v044d','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(worker.stdout+worker.stderr);result=json.loads((p/'result.json').read_text());result['returncode']=worker.returncode
    except subprocess.TimeoutExpired:result=dict(status='FAIL',error='180-second IO worker cap',returncode=3,synthetic_only=True)
    result['output']=p.relative_to(ROOT).as_posix();(p/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],output=result['output'],error=result.get('error'))));return result['returncode']

if __name__=='__main__':raise SystemExit(main())
