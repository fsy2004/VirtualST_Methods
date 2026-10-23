"""Saved-only algebraic residual decomposition. Never a causal or selection endpoint."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path('C:/Users/fsy/Desktop/VirtualST_Methods')
BASE = ROOT/'work/research_hub_20261016'
STUDY = BASE/'image_study_grouped_local_v003/run01/study'
CHECKER = BASE/'hub030_grouped_saved_audit_v004.py'
AUDIT = BASE/'hub030_grouped_saved_audit_v004.json'
PACKET = ROOT/'knowledge/research_hub_20261016/image_context_study_v001/grouped_v003_failure_evidence_v001.json'
CARD = ROOT/'protocols/IMAGE_STUDY_GROUPED_F4H4_LOCAL_20261024_v003.json'
ARMS = ('dynamic', 'fixed_smallK', 'fixed_wideK', 'local_dynamic', 'flexible_context_direct', 'frozen_image_direct')
CASES = ('E1', 'F1', 'G2', 'H1')
REF = 'frozen_image_direct'
PINS = {"work/research_hub_20261016/hub030_grouped_saved_audit_v004.py":{"sha256":"8d00baf232db8e1654f149544ff6294d78dfae9c8acc08c9827390c0d0cf8909","bytes":83585},"work/research_hub_20261016/hub030_grouped_saved_audit_v004.json":{"sha256":"dec2150462d1215a2476035fae426ac5ce89c49a33822c2f8b0bee76077b047e","bytes":8078131},"knowledge/research_hub_20261016/image_context_study_v001/grouped_v003_failure_evidence_v001.json":{"sha256":"2b4443692ef78082d0c96ec6f95fe7150c7be7e3f6e3919fc75b783468224063","bytes":8036},"protocols/IMAGE_STUDY_GROUPED_F4H4_LOCAL_20261024_v003.json":{"sha256":"982c4b4d9f641a5e364068e663281c2d2ee4ecb23f30c57c5d3f2b75fe0e5eaa","bytes":103430},"work/research_hub_20261016/image_study_grouped_local_v003/run01/study/plan.json":{"sha256":"12bc80a003b659d8c89270c1d33e295b25c8d3be9d37fb0ba6003b7991a06494","bytes":40536},"work/research_hub_20261016/image_study_grouped_local_v003/run01/study/predictions_sealed.json":{"sha256":"14c2bcf49bc76752eb87e85d96c13b198197aaa2b145cc032e639ead28d34590","bytes":27646},"work/research_hub_20261016/image_study_grouped_local_v003/run01/study/truth_sealed.json":{"sha256":"f2b587d4220927f6c54ad7ac50a3cfbf739486a14fbd39667a3d63ddeab44ac8","bytes":763}}


def pin(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16*1024**2:
        raise ValueError('Nonregular or oversized input')
    raw = path.read_bytes()
    return raw, dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).absolute()
    if out.exists() or out.is_symlink() or out == STUDY or STUDY in out.parents:
        raise ValueError('Existing/immutable output refused')
    started = time.monotonic()
    def guard():
        if time.monotonic()-started > 30:
            raise ValueError('30-second wall bound')
    inputs = {}
    def checked(path):
        guard()
        raw, actual = pin(path)
        if actual != PINS[str(path.relative_to(ROOT)).replace(chr(92), '/')]:
            raise ValueError('Frozen metadata pin mismatch')
        inputs[str(path.relative_to(ROOT))] = actual
        return raw
    checked(CHECKER)
    audit = json.loads(checked(AUDIT))
    packet = json.loads(checked(PACKET))
    checked(CARD)
    if audit['status'] != 'PASS_SAVED_GROUPED_AUDIT' or audit['audit_check_counts'] != dict(PASS=10061, FAIL=0, INCONCLUSIVE=0):
        raise ValueError('Accepted audit required')
    # Authenticated exact standard-library checker; guarded main is not invoked.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('saved_npy_reader', CHECKER)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    plan = json.loads(checked(STUDY/'plan.json'))
    seal = json.loads(checked(STUDY/'predictions_sealed.json'))
    expected = {arm+'__'+cid+'.npy' for arm in ARMS for cid in CASES}
    if set(seal['files']) != expected or seal['plan_sha256'] != pin(STUDY/'plan.json')[1]['sha256']:
        raise ValueError('Prediction seal inventory/plan')
    # Authenticate all 24 predictions before inspecting any saved truth.
    for name in sorted(expected):
        actual = pin(STUDY/name)[1]
        if actual['sha256'] != seal['files'][name]:
            raise ValueError('Prediction SHA mismatch')
        inputs['study/'+name] = actual
    truth = json.loads(checked(STUDY/'truth_sealed.json'))
    expected_truth = {'truth__'+cid+'__'+kind+'.npy' for cid in CASES for kind in ('counts', 'observed')}
    if set(truth['files']) != expected_truth:
        raise ValueError('Truth inventory')
    for name in sorted(expected_truth):
        actual = pin(STUDY/name)[1]
        if actual['sha256'] != truth['files'][name]:
            raise ValueError('Truth SHA mismatch')
        inputs['study/'+name] = actual
    scores = audit['evidence']['saved_only_scores']['scores']
    result = {arm: {} for arm in ARMS}
    for cid in CASES:
        rows, width = len(plan['identity'][cid]['support_ids']), len(plan['genes'])
        _, y = reader.read_values(STUDY/('truth__'+cid+'__counts.npy'), expected_shape=[rows,width])
        _, mask = reader.read_values(STUDY/('truth__'+cid+'__observed.npy'), boolean=True, expected_shape=[rows,width])
        nobs = sum(mask)
        if not nobs or any((not math.isfinite(v) or v < 0 or not v.is_integer()) if m else not math.isnan(v) for v,m in zip(y,mask)):
            raise ValueError('Native truth/missing contract')
        for arm in ARMS:
            guard()
            _, pred = reader.read_values(STUDY/(arm+'__'+cid+'.npy'), expected_shape=[rows,width])
            if any(not math.isfinite(v) or v <= 0 for v in pred):
                raise ValueError('Prediction positivity')
            residuals = [[pred[i]-y[i] for i in range(g,rows*width,width) if mask[i]] for g in range(width)]
            means = [math.fsum(v)/len(v) if v else 0.0 for v in residuals]
            raw = math.fsum(e*e for v in residuals for e in v)/nobs
            bias = math.fsum(len(v)*mu*mu for v,mu in zip(residuals,means))/nobs
            centered = math.fsum((e-mu)**2 for v,mu in zip(residuals,means) for e in v)/nobs
            if not math.isclose(raw,bias+centered,rel_tol=1e-10,abs_tol=1e-12) or not math.isclose(raw,scores['raw_mse'][arm][cid],rel_tol=1e-10,abs_tol=1e-12):
                raise ValueError('Independent MSE decomposition/audit mismatch')
            result[arm][cid] = dict(observed_n=nobs,raw_mse=raw,gene_mean_bias=bias,centered=centered,
                per_gene=[dict(gene=gene,observed_n=len(v),mean_residual=mu if v else None)
                          for gene,v,mu in zip(plan["genes"],residuals,means)])
    aggregates = {}
    for arm in ARMS:
        values = []
        for cid in CASES:
            row, ref = result[arm][cid], result[REF][cid]
            row.update(relative_improvement=1-row['raw_mse']/ref['raw_mse'],
                       excess_bias=row['gene_mean_bias']-ref['gene_mean_bias'],
                       excess_centered=row['centered']-ref['centered'])
            values.append(row['relative_improvement'])
        # Confirm this frozen dataset has one source and four distinct patients.
        if len({plan['identity'][c]['source_id'] for c in CASES}) != 1 or len({plan['identity'][c]['patient_id'] for c in CASES}) != 4:
            raise ValueError('Mean-case equivalence no longer applies')
        aggregates[arm] = math.fsum(values)/4
        if not math.isclose(aggregates[arm],scores['source_patient_equal_mean_case_relative_improvement'][arm],rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Primary aggregate differs')
    report = dict(schema='virtualst.saved_grouped_diagnosis.v001',status='PASS_SAVED_ALGEBRAIC_DECOMPOSITION',
                  interpretation='Exploratory algebraic contributions, not causal; unchanged primary and no model selection',
                  cases=result,mean_case_relative=aggregates,input_pins=inputs,
                  limits=dict(wall_seconds=30,external_memory_limit_bytes=268435456,output_bytes=4194304),
                  scope='Only frozen metadata and sealed prediction/panel truth; no original assays/images/weights/models',
                  elapsed_seconds=time.monotonic()-started)
    encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    guard()
    if len(encoded)>4194304:
        raise ValueError('Output bound')
    with out.open('xb') as stream:
        stream.write(encoded)
    print(json.dumps(dict(status=report['status'],bytes=len(encoded),sha256=hashlib.sha256(encoded).hexdigest())))


if __name__ == '__main__':
    main()