"""Prospectively register one uniform local extraction after actual cohort QC."""
from pathlib import Path
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    qc_path = ROOT / 'manifests/r0_cohort_qc.json'
    qc = json.loads(qc_path.read_bytes())
    assert qc['schema'] == 'virtualst.r0_cohort_qc.v1'
    assert len(qc['sections']) == 68
    allowed = [r for r in qc['sections'] if r['review_status'] == 'pass_coarse_structural_plausibility']
    assert allowed and all(r['structural_status'] == 'eligible_pending_visual_review' for r in allowed)
    assert all(not r['border_excluded_ids'] for r in allowed), 'Current encoder consumes the exact joined support; a border filter would require explicit integration.'
    assert max(r['image_pixels'] for r in allowed) <= 100_000_000
    assert max(len(r['retained_spot_ids']) * r['assay_gene_count'] * 8 for r in allowed) <= 128 * 1024**2
    resource = json.loads((ROOT / 'manifests/encoder_pilot_b13.json').read_bytes())
    resource.update(registered_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        phase='R0 uniform frozen cohort extraction',
        allowed_sections=[r['section'] for r in allowed],
        pilot_input='All eligible sections fixed by the actual RNA-blind cohort QC ledger',
        maximum_pilot_wall_seconds=3600,
        maximum_dependency_download_bytes=0, maximum_weight_download_bytes=0,
        maximum_derived_embedding_bytes=160 * 1024**2,
        outputs='data/derived/R0_frozen_kaiko_v1 and experiments/R0_STNET receipts',
        cohort_qc_path=qc_path.relative_to(ROOT).as_posix(), cohort_qc_sha256=digest(qc_path),
        protocol_sha256=digest(ROOT / 'protocols/R0_STNET_DESCRIPTIVE.md'),
        expected_weight_local_sha256='a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78',
        prospective_spots=sum(len(r['retained_spot_ids']) for r in allowed),
        prospective_feature_float32_bytes=sum(len(r['retained_spot_ids']) for r in allowed) * 768 * 4,
        measured_pilot='experiments/B13_encoder_probe/pilot.json',
        measured_pilot_sha256=digest(ROOT / 'experiments/B13_encoder_probe/pilot.json'),
        source_sha256={p:digest(ROOT / p) for p in ['src/stnet_input.py', 'src/frozen_kaiko_encoder.py']},
        scientific_limit='Frozen H&E representation extraction, no RNA readout training or efficacy conclusion',
        continuation_rule='Preserve partial outputs/failed receipt. Do not mix old pilot features or silently restart. Diagnose any resource failure before registering a bounded continuation.',
        server=False)
    path = ROOT / 'manifests/r0_encoder_resources.json'
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(resource, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'resource_manifest': path.relative_to(ROOT).as_posix(),
        'sha256': digest(path), 'sections': len(allowed), 'spots': resource['prospective_spots'],
        'float32_bytes': resource['prospective_feature_float32_bytes']}))


if __name__ == '__main__':
    main()
