"""Saved-only native error geometry on the already opened adaptive R5 result.
No fitting/model/H/count-source access. Scalar diagnostic is target-visible G only.
"""
import hashlib,json,math,time,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'work/research_hub_20261016/d407_scene_transfer_local_v044c/run01/score'
OUTPUT=Path(__file__).with_suffix('.json')
CASES=('A1','B1','D1')
ARMS=('C','G','C0','P','R','M')
CARD_SHA='368cd2ec44c35b67d0aaf9c0e0dfd38a58c72f4076dbad1c22d6d90b3b8c8f3b'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def list_hash(values):return hashlib.sha256(json.dumps(list(values),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def fs(values):return math.fsum(float(x) for x in values)


def decomposition(pred,y,mask,scalar=1.):
    """Empirical within-patient per-gene centering, retaining every observed zero."""
    N=int(mask.sum());level=[];centered=[];cross=[];direct=[];gene_n=[]
    for g in range(y.shape[1]):
        observed=mask[:,g];p=[scalar*float(v) for v in pred[observed,g]];t=[float(v) for v in y[observed,g]]
        n=len(t);gene_n.append(n)
        if n==0:continue
        pm=fs(p)/n;ym=fs(t)/n;difference=pm-ym
        level.append(n*difference*difference)
        for a,b in zip(p,t):
            spatial=(a-pm)-(b-ym)
            centered.append(spatial*spatial);cross.append(2*difference*spatial);direct.append((a-b)*(a-b))
    mse=fs(direct)/N;offset=fs(level)/N;spatial=fs(centered)/N;cross_term=fs(cross)/N
    error=mse-offset-spatial-cross_term
    assert abs(error)<=1e-11*max(1.,mse) and abs(cross_term)<=1e-11*max(1.,mse)
    return dict(raw_mse=mse,empirical_gene_mean_offset_mse=offset,jointly_centered_site_residual_mse=spatial,
        cross_term_mse=cross_term,identity_error=error,identity_error_omitting_theoretical_zero_cross=mse-offset-spatial,
        mean_offset_fraction_of_total=offset/mse if mse else None,centered_fraction_of_total=spatial/mse if mse else None,
        observed_entries=N,genes_with_observations=sum(n>0 for n in gene_n),minimum_observed_sites_per_gene=min(gene_n),maximum_observed_sites_per_gene=max(gene_n))


def main():
    start=time.monotonic();assert not OUTPUT.exists(),'exclusive new named diagnostic'
    result_path=BASE/'result.json';before=sha(result_path);result=json.loads(result_path.read_text())
    assert result['card_sha256']==CARD_SHA and result['status']=='ADAPTIVE_SMALL_ROI_PATIENT_GROUPED_RESULT'
    assert [a['id'] for a in result['arms']]==list(ARMS) and set(result['saved'])==set(CASES)
    inputs=[dict(path=str(result_path.relative_to(ROOT)),sha256=before)];per_case={};scalar_records={};panel_hash=None;identity_max=0.;risk_max=0.;cross_max=0.
    for case in CASES:
        seal=result['saved'][case];assert seal['file']==case+'_saved.npz'
        p=BASE/seal['file'];digest=sha(p);assert digest==seal['sha256']
        expected={'y','mask','ids','panel'}|{'pred_'+a for a in ARMS}
        with zipfile.ZipFile(p) as archive:
            assert {i.filename for i in archive.infolist()}=={k+'.npy' for k in expected}
            assert sum(i.file_size for i in archive.infolist())<4*1024**2
        with np.load(p,allow_pickle=False) as archive:
            assert set(archive.files)==expected
            y=archive['y'];mask=archive['mask'];ids=archive['ids'];panel=archive['panel']
            assert y.shape==mask.shape==(36,256) and mask.dtype==np.bool_
            assert ids.shape==(36,) and panel.shape==(256,) and ids.dtype.kind=='U' and panel.dtype.kind=='U'
            assert len(set(ids.tolist()))==36 and len(set(panel.tolist()))==256
            current_panel_hash=list_hash(panel.tolist())
            if panel_hash is None:panel_hash=current_panel_hash
            assert panel_hash==current_panel_hash
            observed=y[mask];assert np.isfinite(observed).all() and (observed>=0).all() and np.equal(observed,np.floor(observed)).all()
            assert int(mask.sum())==seal['observed'] and int((observed==0).sum())==seal['measured_zeros']
            metadata=dict(shape=[36,256],observed_entries=int(mask.sum()),measured_zeros=int((observed==0).sum()),
                missing_entries=int((~mask).sum()),ordered_ids=ids.tolist(),ordered_ID_sha256=list_hash(ids.tolist()),
                ordered_panel_sha256=current_panel_hash,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),mask_dtype=str(mask.dtype),
                all256genes_retained=True,source_risks_unchanged=result['risks'][case])
            reports={}
            for arm in ARMS:
                pred=archive['pred_'+arm];assert pred.shape==y.shape and np.isfinite(pred).all() and (pred>=0).all()
                report=decomposition(pred,y,mask);error=abs(report['raw_mse']-result['risks'][case][arm])
                assert error<=1e-12*max(1.,report['raw_mse']);report['saved_risk_absolute_reproduction_error']=error
                risk_max=max(risk_max,error);identity_max=max(identity_max,abs(report['identity_error']));cross_max=max(cross_max,abs(report['cross_term_mse']))
                reports[arm]=report
            # PRESELECTED current strongest arm G only; one scalar per patient,
            # across ALL observed sites/genes, never gene/subgroup-specific.
            pred=archive['pred_G'];pv=[float(v) for v in pred[mask]];yv=[float(v) for v in observed]
            numerator=fs(a*b for a,b in zip(pv,yv));denominator=fs(a*a for a in pv)
            assert denominator>0 and numerator>0
            c=numerator/denominator;scaled=decomposition(pred,y,mask,c)
            formula=(fs(a*a for a in yv)-numerator*numerator/denominator)/len(yv)
            assert abs(formula-scaled['raw_mse'])<=1e-11*max(1.,scaled['raw_mse'])
            original=reports['G'];scalar_records[case]=dict(scalar=c,unscaled_raw_mse=original['raw_mse'],target_visible_scaled_raw_mse=scaled['raw_mse'],
                absolute_risk_reduction=original['raw_mse']-scaled['raw_mse'],fractional_reduction_vs_fixed_G=1-scaled['raw_mse']/original['raw_mse'],
                analytic_numerator=numerator,analytic_denominator=denominator,analytic_formula_mse=formula,
                scaled_mean_offset_mse=scaled['empirical_gene_mean_offset_mse'],scaled_centered_residual_mse=scaled['jointly_centered_site_residual_mse'],
                mean_offset_reduction=original['empirical_gene_mean_offset_mse']-scaled['empirical_gene_mean_offset_mse'],
                centered_residual_change=scaled['jointly_centered_site_residual_mse']-original['jointly_centered_site_residual_mse'])
            per_case[case]=dict(metadata=metadata,arms=reports)
        assert sha(p)==digest;inputs.append(dict(path=str(p.relative_to(ROOT)),sha256=digest,expected_saved_sha256=seal['sha256']))
    aggregate={}
    for arm in ARMS:
        aggregate[arm]={key:fs(per_case[c]['arms'][arm][key] for c in CASES)/3 for key in
            ('raw_mse','empirical_gene_mean_offset_mse','jointly_centered_site_residual_mse','cross_term_mse')}
        a=aggregate[arm];a['mean_offset_fraction_of_total']=a['empirical_gene_mean_offset_mse']/a['raw_mse']
        a['centered_fraction_of_total']=a['jointly_centered_site_residual_mse']/a['raw_mse']
        assert abs(a['raw_mse']-result['patient_mean_risks'][arm])<1e-12*max(1.,a['raw_mse'])
    scalar_aggregate={key:fs(scalar_records[c][key] for c in CASES)/3 for key in
        ('unscaled_raw_mse','target_visible_scaled_raw_mse','absolute_risk_reduction','scaled_mean_offset_mse','scaled_centered_residual_mse','mean_offset_reduction','centered_residual_change')}
    scalar_aggregate['fractional_reduction_of_patient_mean_fixed_G']=1-scalar_aggregate['target_visible_scaled_raw_mse']/scalar_aggregate['unscaled_raw_mse']
    assert sha(result_path)==before and all(sha(ROOT/r['path'])==r['sha256'] for r in inputs)
    output=dict(schema='d407.native_error_geometry.v044d',status='SAVED_ONLY_TARGET_VISIBLE_POSTHOC_DIAGNOSTIC',
        inputs=inputs,reader=dict(path=str(Path(__file__).relative_to(ROOT)),sha256=sha(Path(__file__))),
        card_sha256_recorded_in_frozen_result=CARD_SHA,card_content_reopened=False,
        identity_verification='NPZ SHA matches frozen result; card hash retained, same ordered256 panel across cases,36 unique savedIDs/case, masks/observedzeros matchresult. Actualcard file outside allowedinputs was NOTopened, so no independent card-ID/panel revalidation claimed.',
        scope=dict(cases=list(CASES),arms=list(ARMS),genes=256,all_genes_and_observed_true_zeros_included=True,unit='raw_count_squared',
            primary_aggregation='arithmetic mean of three patient observed-entry MSEs; no pooled-entry weighting or per-case reference oracle',independent_inference_unit='patient, not spots/genes; adaptive3patient sample gives no independent confirmation'),
        algebra='For each gene use its OBSERVED mask: sum_g n_g/N*(mean(pred_g)-mean(y_g))^2 + sum_observed[((pred-mean_pred_g)-(y-mean_y_g))^2]/N; cross term theoretically0. Means are empirical withinpatient values, not true conditional means.',
        per_case=per_case,equal_patient_aggregate=aggregate,
        fixed_C_minus_G_components={key:aggregate['C'][key]-aggregate['G'][key] for key in ('raw_mse','empirical_gene_mean_offset_mse','jointly_centered_site_residual_mse')},
        fixed_C_minus_M_components={key:aggregate['C'][key]-aggregate['M'][key] for key in ('raw_mse','empirical_gene_mean_offset_mse','jointly_centered_site_residual_mse')},
        target_visible_scalar_diagnostic=dict(label='TARGET_VISIBLE_POSTHOC_FIXED_PREDICTOR',arm='G',selection='current frozen strongest R5localG fixed BEFORE this diagnostic; no otherarm scalars',
            freedom='EXACTLY3 scalars: ONE perpatient across ALLobserved36x256entries; no gene/site/subgroup tuning',formula='c_p=sum_observed(y*pred_G)/sum_observed(pred_G^2)>0; exact leastsquares along this ONE frozen allgene/spatial prediction field',
            per_case=scalar_records,equal_patient_aggregate=scalar_aggregate,
            interpretation='These scalars measure how far along each fixed prediction ray targetRNA can improve squared error. They are not lawful H-only forecasts, technicalcapture estimates, biologicalcauses, H-information bounds, newmodel gains, validation or20percent success. No scaled prediction/calibration array is published or reused.'),
        numerical_audit=dict(arithmetic='math.fsum for all gene means/SSE/cross/aggregate and scalar formulas',maximum_saved_rawrisk_reproduction_error=risk_max,
            maximum_identity_error=identity_max,maximum_abs_cross_term=cross_max,all_input_file_bytes_unchanged=True),
        original_scientific_result=dict(patient_mean_risks=result['patient_mean_risks'],strongest_reference=result['strongest_reference'],gain=result['gain'],full_goals=result['full_goals']),
        limitations=['Mean-offset term includes empirical gene-level mismatch, countnoise and tissue-composition effects; it does not identify nuisance versus biology.','Jointly centered term includes observed count noise and misspecifiedspatialcontrast; no noise floor or true conditionalmean is identified from one observed RNA matrix.','A common scalar explanatory fit cannot prove that H predicts thatscalar or that its cause istechnicalcapture. Residual gene-level mismatch after it is descriptive, not proof of H-predictable programs.','No per-gene rankings, selections, exclusions, threshold/panel changes or newfit/prediction/release follow from this diagnostic.','All source outputs are immutable/adaptive; this diagnostic is not independent validation, a positive minsignal, or a way to rescue the R5 scientificnegative.'],
        actions=dict(allowed_saved_archives=3,source_count_arrays_or_othercases=0,Harrays=0,model_imports=0,fits=0,new_model_predictions=0,
            score_alterations=0,prediction_array_writes=0,gene_correlations_or_rankings=0,canonical_Git_or_oldsource_changes=0),scientific_evidence=False,seconds=time.monotonic()-start)
    OUTPUT.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(OUTPUT.relative_to(ROOT)),sha256=sha(OUTPUT),seconds=output['seconds'],aggregate=aggregate,scalar_G_percase=scalar_records,scalar_G_aggregate=scalar_aggregate,numerical_audit=output['numerical_audit']),indent=2))

if __name__=='__main__':main()
