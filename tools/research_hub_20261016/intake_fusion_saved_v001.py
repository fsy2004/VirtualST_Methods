"""Independent arithmetic on saved outputs; never opens original data or models."""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import zipfile
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    archive = Path(args.archive)
    data = archive.read_bytes()
    assert len(data) < 10*1024**2 and hashlib.sha256(data).hexdigest() == args.sha256
    output = archive.parent/'saved_small_v001'
    output.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        assert len({i.filename for i in members}) == len(members)
        assert sum(i.file_size for i in members) < 12*1024**2
        assert z.testzip() is None
        for i in members:
            path = PurePosixPath(i.filename)
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in i.filename
            assert not i.is_dir() and ((i.external_attr >> 16) & 0o170000) != 0o120000
            dest = output/path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(z.read(i))
    read = lambda p: json.loads((output/p).read_text(encoding='utf-8'))
    for pin in read('saved_transfer_manifest.json')['files']:
        b = (output/pin['path']).read_bytes()
        assert len(b) == pin['bytes'] and hashlib.sha256(b).hexdigest() == pin['sha256']
    checker = read('saved_verification.json')
    assert checker['status'] == 'PASS' and checker['mode'] == 'actual'
    assert checker['original_inputs_opened'] == checker['models_constructed'] == checker['fits'] == 0
    card = read('card.json')
    frozen = root/'work/research_hub_20261016/fusion_native_server_v001/run01/prepared_card.json'
    assert (output/'card.json').read_bytes() == frozen.read_bytes()
    for pin in card['source_pins']:
        b = (root/pin['path']).read_bytes()
        assert len(b) == pin['bytes'] and hashlib.sha256(b).hexdigest() == pin['sha256']
    arms = card['arm_ids']
    cases = card['held_case_ids']
    aggregate = read('aggregate.json')
    recomputed = {}
    for case in cases:
        with np.load(output/'truth'/(case+'.npz'), allow_pickle=False) as t:
            y, mask = t['counts'], t['observed']
            assert mask.dtype == np.bool_ and mask.any()
            scores = {}
            for arm in arms:
                with np.load(output/'predictions'/(arm+'__'+case+'.npz'), allow_pickle=False) as p:
                    assert np.array_equal(p['support_ids'], t['support_ids'])
                    assert np.array_equal(p['gene_ids'], t['gene_ids'])
                    pred = p['mean']
                    assert pred.shape == y.shape and np.isfinite(pred).all() and (pred >= 0).all()
                    sse = float(np.square(pred[mask]-y[mask]).sum(dtype=np.float64))
                    mse = sse/int(mask.sum())
                saved = read('scores/'+arm+'__'+case+'.json')
                assert math.isclose(mse, saved['mse'], rel_tol=1e-12, abs_tol=1e-12)
                scores[arm] = mse
            recomputed[case] = scores
    gains = {c:100*(1-recomputed[c]['fused_joint']/recomputed[c]['direct_mean']) for c in cases}
    primary = float(np.mean(list(gains.values())))
    assert math.isclose(primary, aggregate['primary']['mean_case_relative_reduction_percent'], rel_tol=1e-12, abs_tol=1e-12)
    for row in aggregate['per_case']:
        assert row['mse'] == recomputed[row['case_id']]
    events = [json.loads(s) for s in (output/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    seal = [e['seq'] for e in events if e['event'] == 'PREDICTION_SEALED']
    preds = [e['seq'] for e in events if e['event'] == 'PREDICTION_SAVED']
    held = [e for e in events if e['event'] == 'COUNT_GZIP_TRAVERSAL' and e['role'] == 'held']
    assert len(seal) == 1 and len(preds) == 12 and max(preds) < seal[0]
    assert len(held) == 4 and {e['case_id'] for e in held} == set(cases) and min(e['seq'] for e in held) > seal[0]
    selection = read('selection.json')
    finals = {}
    for arm in arms:
        report = read(selection[arm]['final_fit_report'])['report']
        metadata = read('models/'+arm+'/metadata.json')
        saved_model_scalars = sum(math.prod(row['shape']) for key,row in metadata['arrays'].items() if key.startswith('model.'))
        finals[arm] = dict(selected_index=selection[arm]['selected_index'], control=selection[arm]['selected_control'],
            candidate_risks=selection[arm]['candidate_risks'], status=report['status'],
            optimizer_attempts=report['optimizer_attempts'], optimizer_executed=report['optimizer_executed'],
            optimizer_committed=report['optimizer_committed'], final_patient_mse=report['final_patient_mse'],
            final_patient_mse_status=report['final_patient_mse_status'], latest_metrics=report['latest_metrics'],
            latest_metrics_reference_enabled_by_case=report['latest_metrics_reference_enabled_by_case'],
            elapsed_seconds=report['elapsed_seconds'], loading_initialization=report['loading_initialization'],
            joint_training_enabled=report['joint_training_enabled'], reference_enabled=report['reference_enabled'],
            saved_model_state_scalars=saved_model_scalars, saved_flags=metadata['flags'], saved_model_config=metadata['config'])
    fits = [json.loads(p.read_text(encoding='utf-8'))['report'] for p in (output/'fit_runs').glob('*.json')]
    assert len(fits) == 27
    receipt = dict(schema='virtualst.fusion.actual_result.v001', created_utc=datetime.now(timezone.utc).isoformat(),
        status='COMPLETE_INDEPENDENT_SAVED_VERIFIED', card_id=card['card_id'], source_digest=card['source_digest'],
        source_commit=card['source_commit'], source_pins_reverified=197, supervisor=read('supervisor_result.json'),
        independent_server_saved_checker=checker, independent_local_saved_arithmetic=dict(status='PASS',
            per_case_mse=recomputed, primary_mean_case_relative_reduction_percent=primary, case_gains_percent=gains,
            original_RNA_reads=0, model_constructions=0, fits=0, prediction_before_truth_barrier=True),
        aggregate=aggregate, selection_final=finals, fitting_summary=read('fitting_summary.json'),
        fit_status_counts={s:sum(f['status']==s for f in fits) for s in sorted({f['status'] for f in fits})},
        runtime=read('runtime.json'), event_count=len(events), saved_small_archive=dict(bytes=len(data),sha256=args.sha256),
        actual_scientific_invocations=1, scientific_confirmation=False,
        joint_branch_selected=selection['fused_joint']['selected_control']['gamma']>0,
        limits=['One repeatedly adaptive HER2ST cohort, eight cases, sampled16fit/32score supports, train-only128 genes, one seed.',
            'Frozen backbone; no full pixel/late-backbone adaptation, independent confirmation, fine/cell truth or data-efficiency curve.',
            'Primary comparison fixed before outcomes; reference and joint explanations separate.',
            'No EM/global optimum, identified biological factors, calibrated OOD/distributional or cross-version superiority claim.',
            'Patient/source aliases, clinical F-H mapping conflict, assay capture/QC and pretraining-overlap uncertainty retained.'])
    dest = root/'knowledge/research_hub_20261016/fusion_actual_result_v001.json'
    with dest.open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
