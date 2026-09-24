"""Bind actual image reviews to source-ordered ID-only cohort eligibility."""
from pathlib import Path
import csv
import datetime
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')


def main():
    inventory_path = ROOT / 'experiments/R0_STNET/structural_inventory_v3.json'
    inventory = json.loads(inventory_path.read_bytes())
    review_paths = [ROOT / 'manifests/r0_visual_review_sol.json',
                    ROOT / 'manifests/r0_visual_review_sol_tail.json']
    reviews = {}
    for path in review_paths:
        ledger = json.loads(path.read_bytes())
        for original in ledger['sections']:
            row = dict(original)
            for key in ['reviewer', 'reviewed_at_utc']:
                if key not in row and key in ledger:
                    row[key] = ledger[key]
            if row['section'] in reviews:
                raise ValueError('Overlapping primary visual-review assignments')
            reviews[row['section']] = row
    assert set(reviews) == {r['section'] for r in inventory['sections']}
    output = []
    patients = {}
    for item in inventory['sections']:
        section = item['section']
        review = reviews[section]
        assert review['panel_sha256'] == item['panel_sha256'] == digest(ROOT / item['panel'])
        assert review['review_status'] in {'pass_coarse_structural_plausibility', 'questionable', 'gross_mismatch'}
        assert review.get('reason') and review.get('reviewer') and review.get('reviewed_at_utc')
        files = {f['role']: f for f in item['source_files']}
        with gzip.open(ROOT / files['spot_coordinates']['destination'], 'rt', encoding='utf-8-sig') as handle:
            rows = csv.reader(handle)
            next(rows)
            coordinate_ids = [r[0] for r in rows]
        with gzip.open(ROOT / files['count_matrix']['destination'], 'rt', encoding='utf-8-sig') as handle:
            genes = handle.readline().rstrip('\r\n').split('\t')[1:]
            count_ids = [line.split('\t', 1)[0] for line in handle]
        assert len(set(coordinate_ids)) == len(coordinate_ids) and len(set(count_ids)) == len(count_ids)
        coord_set, count_set = set(coordinate_ids), set(count_ids)
        common = [x for x in coordinate_ids if x in count_set]
        coordinate_only = [x for x in coordinate_ids if x not in count_set]
        count_only = [x for x in count_ids if x not in coord_set]
        assert coordinate_only == item['excluded_coordinate_ids']
        assert [x for x in common if x not in item['border_excluded_ids']] == item['retained_spot_ids']
        assert len(genes) == item['assay_gene_count']
        row = dict(item)
        row.update({k: review[k] for k in ['reviewer', 'reviewed_at_utc', 'review_status', 'reason']})
        row.update(excluded_count_ids=count_only, coordinate_id_count=len(coordinate_ids),
                   count_id_count=len(count_ids), intersection_id_count=len(common),
                   coordinate_missing_count_fraction=len(coordinate_only) / len(coordinate_ids),
                   count_missing_coordinate_fraction=len(count_only) / len(count_ids),
                   region_mask_area_px2=item['regionmask_area_px2'],
                   region_mask_nominal_area_um2=item['regionmask_nominal_area_um2'],
                   region_mask_spot_counts=[sum(item['region_spot_counts'][j] for j in range(4) if mask & (1 << j)) for mask in range(16)])
        for old_key in ['regionmask_area_px2', 'regionmask_nominal_area_um2']:
            row.pop(old_key)
        assert row['structural_status'] == 'eligible_pending_visual_review'
        output.append(row)
        group = patients.setdefault(item['patient'], dict(coordinate_ids=0, count_ids=0,
                                    intersection_ids=0, coordinate_only=0, count_only=0, retained_spots=0, sections=0))
        for key, value in [('coordinate_ids', len(coordinate_ids)), ('count_ids', len(count_ids)),
                           ('intersection_ids', len(common)), ('coordinate_only', len(coordinate_only)),
                           ('count_only', len(count_only)), ('retained_spots', len(item['retained_spot_ids'])), ('sections', 1)]:
            group[key] += value
    cohort = {key: sum(v[key] for v in patients.values()) for key in next(iter(patients.values()))}
    eligible_patients = {}
    for row in output:
        if row['review_status'] != 'pass_coarse_structural_plausibility':
            continue
        group = eligible_patients.setdefault(row['patient'], {key: 0 for key in cohort})
        for key, value in [('coordinate_ids', row['coordinate_id_count']), ('count_ids', row['count_id_count']),
                           ('intersection_ids', row['intersection_id_count']), ('coordinate_only', len(row['excluded_coordinate_ids'])),
                           ('count_only', len(row['excluded_count_ids'])), ('retained_spots', row['retained_spot_count']), ('sections', 1)]:
            group[key] += value
    eligible_cohort = {key: sum(v[key] for v in eligible_patients.values()) for key in cohort}
    for group in [*patients.values(), cohort, *eligible_patients.values(), eligible_cohort]:
        group['coordinate_missing_count_fraction'] = group['coordinate_only'] / group['coordinate_ids']
        group['count_missing_coordinate_fraction'] = group['count_only'] / group['count_ids']
    result = {'schema': 'virtualst.r0_cohort_qc.v1',
              'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'inventory_sha256': digest(inventory_path), 'script_sha256': digest(Path(__file__)),
              'primary_reviews': {p.relative_to(ROOT).as_posix(): digest(p) for p in review_paths},
              'additional_root_review': 'manifests/r0_visual_review_root.json',
              'additional_root_review_sha256': digest(ROOT / 'manifests/r0_visual_review_root.json'),
              'catalog_sha256': inventory['catalog_sha256'], 'sections': output,
              'catalog_patient_id_missingness': patients, 'catalog_cohort_id_missingness': cohort,
              'eligible_patient_id_missingness': eligible_patients, 'eligible_cohort_id_missingness': eligible_cohort,
              'limits': 'ID-only paired support and RNA-blind coarse plausibility; unknown source registration, scanner calibration and patient/block independence remain. Missingness totals count section-specific spots, not independent patients.'}
    write_new(ROOT / 'manifests/r0_cohort_qc.json', result)
    print(json.dumps({'sections': len(output), 'patients': len(patients), 'status_counts':
                      {s: sum(r['review_status'] == s for r in output) for s in set(r['review_status'] for r in output)},
                      'cohort': cohort}))


if __name__ == '__main__':
    main()
