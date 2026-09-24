"""Bind completed uniform features to one prospectively bounded R0 readout."""
from pathlib import Path
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    receipt_path = ROOT / 'experiments/R0_STNET/encoder_run01.json'
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt['status'] == 'complete', 'Preserve failures; register a diagnosed continuation separately.'
    resource_path = ROOT / 'manifests/r0_encoder_resources.json'
    qc_path = ROOT / 'manifests/r0_cohort_qc.json'
    qc = json.loads(qc_path.read_bytes())
    allowed = {s['section'] for s in qc['sections'] if s['review_status'] == 'pass_coarse_structural_plausibility'}
    assert {s['section'] for s in receipt['sections']} == allowed
    artifacts = []
    for row in receipt['sections']:
        path = ROOT / row['output']
        assert digest(path) == row['output_sha256']
        artifacts.append(dict(section=row['section'], embedding_path=row['output'],
            embedding_sha256=row['output_sha256'],
            encoder_receipt_path=receipt_path.relative_to(ROOT).as_posix(),
            encoder_receipt_sha256=digest(receipt_path),
            resource_manifest_path=resource_path.relative_to(ROOT).as_posix(),
            resource_manifest_sha256=digest(resource_path)))
    config = dict(schema='virtualst.r0_run_config.v1',
        registered_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        seed=20260924, max_readout_cpu_seconds=1800, max_derived_output_bytes=1024**3,
        max_count_cache_bytes=6 * 1024**3, min_available_memory_bytes=512 * 1024**2,
        max_rss_bytes=6 * 1024**3,
        catalog_manifest_path='manifests/public_data_b11.json',
        catalog_manifest_sha256=digest(ROOT / 'manifests/public_data_b11.json'),
        protocol_sha256=digest(ROOT / 'protocols/R0_STNET_DESCRIPTIVE.md'),
        cohort_qc_path=qc_path.relative_to(ROOT).as_posix(), cohort_qc_sha256=digest(qc_path),
        count_cache_dir='data/derived/R0_counts',
        output_dir='data/derived/R0_STNET/run01', summary_path='experiments/R0_STNET/run01.json',
        encoder_artifacts=artifacts,
        max_image_pixels=100000000, max_selected_count_bytes=128 * 1024**2,
        scientific_limit='Adaptive descriptive development; no final confirmation, finite coverage guarantee or clinical efficacy.',
        server=False)
    path = ROOT / 'manifests/r0_run_config.json'
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(config, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'config': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
                      'eligible_sections': len(artifacts), 'next': 'read-only preflight before --run'}))


if __name__ == '__main__':
    main()
