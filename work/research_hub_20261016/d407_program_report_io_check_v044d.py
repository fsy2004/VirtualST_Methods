"""Named synthetic2181-dimensional report IO checks; no model/H/RNA/fits."""
import copy,gzip,hashlib,json,math,os,time,uuid
from pathlib import Path
from work.research_hub_20261016 import d407_program_report_io_v044d as I
from work.research_hub_20261016 import d407_minimum_runner_v043b as R


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    start=time.monotonic();root=Path(__file__).resolve().parents[2]
    output=Path(__file__).with_suffix('')/('check_'+uuid.uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    report_path=Path(__file__).with_suffix('.json');assert not report_path.exists()
    atomic_source=Path(R.Q.__file__);atomic_before=sha(atomic_source)
    dimension=2181;history=[];FG=[];steps=[]
    for iteration in range(100):
        u=[math.sin((iteration+1)*(j+1)/2181)/2+.5 for j in range(dimension)]
        g=[math.cos((iteration+1)*(j+1)/2181)*.01 for j in range(dimension)]
        history.append(dict(iteration=iteration,u=u,theta=[8*x-4 for x in u],g_J=g,J=2-iteration*.001))
        FG.append(dict(request=iteration+1,status='NEW_FULL_EVALUATION',u=u,evaluation=iteration+1))
        steps.append(dict(old_u=u,new_u=[min(1.,x+.0001) for x in u],old_F=3.,new_F=2.,slope=-1.,armijo_bound=2.9999))
    vector=[.25]*dimension
    original=dict(status='QUALIFIED',accepted_steps=100,maximum_accepted_steps=100,seconds=211.1,learning_complete=True,
        complete_evaluations_attempted=141,complete_evaluations_returned_qualified=141,complete_evaluations_failed=0,
        full_gradient_evaluations=129,value_only_probe_evaluations=12,rejected_trials=28,
        initial_mean=dict(actual_initial_mean_shape=[72,256],maximum_abs_mean_error_vs_mplus=.003,rms_mean_error_vs_mplus=.001,
            actual_initial_mean_sha256='1'*64,RNG_order=['w','context_u','cls_q','field_r','epsilon_free','xi_free']),
        numerics=dict(maximum_Decimal_precision=102,maximum_score_agreement=1e-80,maximum_logP_agreement=1e-81),
        initial_theta=vector,theta=vector,unit=vector,final_gradient_J_unit=vector,final_gradient_R_unit=vector,
        trajectory=history,step_receipts=steps,evaluation_receipts=FG,
        stage=dict(accepted_steps=100,status='ACCEPTED_CAP',cache_entries=141,cache_hits=1,FG_requests=FG,
            callback_receipts=history,library=dict(status=99,success=False,message='callbackcap',nit=100,nfev=141)),
        probe=dict(planned_trials=12,completed_trials=12,feasible_trials=12,all_trials_completed=True,training_update=False,
            maximum_relative_selection_decrease=1e-6,maximum_relative_raw_risk_decrease_descriptive=2e-6,
            steps=[dict(k=k,step=256*2.**(-k),u=vector,J=1.1+k*.001,R=2.+k*.001,relative_decrease=-k*.001,
                raw_relative_decrease_descriptive=-k*.002,evaluation=130+k) for k in range(12)]))
    original_tree=copy.deepcopy(original)
    full_indented_bytes=len(json.dumps(original,indent=2,allow_nan=False).encode())
    assert full_indented_bytes>2*1024**2
    try:R.Q.atomic_json(output/'full_report_guard_must_fail.json',original);raise AssertionError('2MiB guard changed')
    except ValueError as error:assert '2MiB' in str(error)
    required=['accepted_steps','probe.completed_trials','probe.feasible_trials','probe.maximum_relative_selection_decrease',
        'full_gradient_evaluations','value_only_probe_evaluations','initial_mean.maximum_abs_mean_error_vs_mplus','numerics.maximum_Decimal_precision']
    archive=output/'synthetic_full_report.json.gz'
    compact=I.persist_report(original,archive,private_root=output,required_paths=required,
        provenance=dict(kind='SYNTHETIC_IO_CHECK',no_actual_model_or_RNA=True))
    assert original==original_tree
    restored=I.load_archive(archive,compact['full_report_archive'],private_root=output)
    assert restored==original
    assert compact['stage']['library']==original['stage']['library']
    assert compact['initial_mean']==original['initial_mean'] and compact['numerics']==original['numerics']
    assert len(compact['probe']['steps'])==12 and all('u' not in r for r in compact['probe']['steps'])
    assert all(s['J']==c['J'] and s['R']==c['R'] for s,c in zip(original['probe']['steps'],compact['probe']['steps']))
    for key in ('theta','unit','initial_theta','final_gradient_J_unit','final_gradient_R_unit','trajectory','FG_requests'):assert key not in compact
    arm=dict(accepted_statuses=['QUALIFIED'],diagnostic_bounds=[dict(path=p,min=I._get(original,p),max=I._get(original,p)) for p in required])
    R.qualified(compact,arm)
    wrapper=dict(status='QUALIFIED_RETURNED_MODEL',report=compact,arrays=dict(sha256='2'*64,bytes=324462),meta_sha256='3'*64)
    compact_bytes=len(json.dumps(wrapper,indent=2,allow_nan=False).encode());assert compact_bytes<2*1024**2
    R.Q.atomic_json(output/'compact_fit_result.json',wrapper)
    before=sha(archive)
    try:I.persist_report(dict(status='CHANGED'),archive,private_root=output);raise AssertionError('existing archive overwritten')
    except FileExistsError:pass
    assert sha(archive)==before
    tamper=output/'tampered_report.json.gz';data=bytearray(archive.read_bytes());data[len(data)//2]^=1
    with tamper.open('xb') as f:f.write(data)
    seal=copy.deepcopy(compact['full_report_archive']);seal.update(file=tamper.name,path=tamper.relative_to(root).as_posix())
    try:I.load_archive(tamper,seal,private_root=output);raise AssertionError('tamper accepted')
    except ValueError:pass
    forged=copy.deepcopy(compact['full_report_archive']);forged['uncompressed_bytes']=64
    try:I.load_archive(archive,forged,private_root=output,max_uncompressed_bytes=1024);raise AssertionError('expandedgzip exceeds cap')
    except ValueError:pass
    for index,bad in enumerate([float('nan'),float('inf'),float('-inf')]):
        path=output/('nonfinite'+str(index)+'.json.gz')
        try:I.persist_report(dict(J=bad),path,private_root=output);raise AssertionError('nonfinite accepted')
        except ValueError:pass
        assert not path.exists()
    # Requalification need not invent lost original history. The archive claims
    # only the supplied object, with explicit missing-history caller provenance.
    requal=dict(status='QUALIFIED',accepted_steps=100,probe=original['probe'])
    q=I.persist_report(requal,output/'synthetic_requalification_only.json.gz',private_root=output,
        provenance=dict(kind='FIXED_SAVED_MODEL_REQUALIFICATION',original_iterative_trace='MISSING_NOT_RECONSTRUCTED'))
    assert q['full_report_archive']['original_iterative_trace_completeness']=='NOT_INFERRED'
    assert q['full_report_archive']['provenance']['original_iterative_trace']=='MISSING_NOT_RECONSTRUCTED'
    assert sha(atomic_source)==atomic_before
    assert 'torch' not in __import__('sys').modules
    result=dict(schema='d407.program_report_io.check.v044d',status='PASS',source=dict(path=str(Path(I.__file__).relative_to(root)),sha256=sha(I.__file__)),
        checker=dict(path=str(Path(__file__).relative_to(root)),sha256=sha(__file__)),output=str(output.relative_to(root)),
        fixture=dict(optimizer_dimension=2181,iterations=100,full_indented_json_bytes=full_indented_bytes,compressed_bytes=archive.stat().st_size,
            uncompressed_archive_bytes=compact['full_report_archive']['uncompressed_bytes'],compact_fit_result_bytes=compact_bytes),
        checks=dict(full_lossless_gzip_roundtrip=True,raw_and_compressed_SHA_lengths=True,unchanged_Q_2MiB_guard=True,
            exact_Rqualified_numeric_paths=True,stage_library_summary_and_initialmean_preserved=True,all12probe_values_preserved_no_vectors=True,
            source_report_unmodified=True,unknown_existing_archive_not_overwritten=True,tamper_rejected=True,bounded_expansion_rejected=True,
            finite_JSON_rejected_before_write=True,archive_private_untracked_ignored=True,lost_original_trace_never_regenerated=True),
        io_scope='Only synthetic JSON/gzip in OWNnewcheck outputdir. No model/H/RNA/realstates/fitting/oldoutput reads or writes; Gitchecks READONLY.',
        atomic_json_source_sha256_before=atomic_before,atomic_json_source_sha256_after=sha(atomic_source),seconds=time.monotonic()-start,scientific_evidence=False)
    report_path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
