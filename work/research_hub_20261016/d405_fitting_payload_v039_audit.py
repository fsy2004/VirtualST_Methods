"""PLAN21.8 bounded READ_ONLY existing F payload audit; no model imports/fits.

Only A1/B1/C1/D1 numeric files below are allowed. Outputs audit JSON only;
original payloads remain unchanged. H case payloads/images/weights stay closed.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import zipfile
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name('d405_fitting_payload_v039.json')
F = ('A1', 'B1', 'C1', 'D1')
MAX_READ = 512*1024**2
BLOCK = 1024**2


def digest(path):
    sha = hashlib.sha256()
    git = hashlib.sha1()
    git.update(('blob '+str(path.stat().st_size)+'\0').encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(BLOCK), b''):
            sha.update(block)
            git.update(block)
    return sha.hexdigest(), git.hexdigest()


def pin(path, expected=None):
    path = ROOT/path
    sha, git = digest(path)
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=sha, git_blob_sha1=git, expected_sha256=expected,
                expected_match=(sha == expected) if expected else None)


def load_json(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def ordered_hash(values):
    return hashlib.sha256(json.dumps(list(values), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def npy_header(path):
    # Header only: does not decode any token values, including F alternatives.
    with path.open('rb') as handle:
        version = np.lib.format.read_magic(handle)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, order, dtype = reader(handle)
        return dict(shape=list(shape), dtype=dtype.str, fortran_order=order,
                    header_bytes=handle.tell(), file_bytes=path.stat().st_size)


def run():
    intake = load_json('knowledge/methods/molecular_grounded_virtualst/h_image_intake.json')
    opportunity = load_json('work/research_hub_20261016/d405_existing_opportunity.json')
    panel_path = opportunity['input_contract']['wide_historical_panel_metadata_provenance']['path']
    panel_metadata = load_json(panel_path)
    panels = {'IFN15': opportunity['input_contract']['IFN_panel_symbols'],
              'retained128': panel_metadata['bundle']['preparation']['gene_ids']}
    result = dict(schema='d405.fitting_payload.v039', created_utc=datetime.now(timezone.utc).isoformat(),
                  status='READ_ONLY_F_PAYLOAD_AUDIT_NO_SCIENTIFIC_RELEASE',
                  authority='PLAN21.8 L3 scoped existingF read-only input closure',
                  audit_source_sha256=digest(Path(__file__))[0],
                  read_limits=dict(maximum_per_read_bytes=MAX_READ, hash_block_bytes=BLOCK,
                                   counts='gzip one row at a time; converted NPY readonly mmap row chunks',
                                   features='only F compressed NPZ members after uncompressed-size check',
                                   token_alternatives='F metadata/stat/NPY headers ONLY, no token values'),
                  access=dict(F_original_count_payloads=[], F_converted_count_payloads=[], F_descriptor_payloads=[],
                              held_H_payloads_opened=0, images_opened=0, weights_opened=0,
                              fits=0, model_imports=0, downloads=0, installs=0, server=0,
                              actual_F_label_values_accessed=True,
                              adaptive='F A-D historically adaptive; this audit adds direct F value access; no pristine validation claim'),
                  panels=dict(symbols=panels, panel128_provenance=pin(panel_path, opportunity['input_contract']['wide_historical_panel_metadata_provenance']['sha256']),
                              panel128_metadata_pointer='/bundle/preparation/gene_ids',
                              selection_ancestry=panel_metadata['bundle']['preparation'].get('B_case_ids'),
                              selection_recipe=panel_metadata['bundle']['preparation']['fit']['panel_recipe'],
                              IFN15_external_mapping=opportunity['input_contract']['IFN_panel_namespace_mapping'],
                              namespace_warning='external Ensembl row indices are NOT retained-author symbol TSV columns; map by exact symbol anew'),
                  cases=[], source_metadata_pins=[], token_alternatives=[])
    result['read_only_software_failure_preserved'] = dict(
        attempt1='All four F raw/converted/descriptor value scans completed, then token-header reader used unavailable private numpy API and raised AttributeError; no final JSON written',
        repair='public read_array_header_1_0/read_array_header_2_0, no data or scientific method changed',
        completed_numeric_passes_including_current=2,
        actual_raw_F_file_value_open_events=8, actual_converted_F_assay_value_open_events=8,
        actual_F_descriptor_value_open_events=8, held_H_numeric_reads=0,
        interpretation='read-only software completion; all F value access remains adaptive, no scientific result')
    for name in ('PLAN.md', 'knowledge/methods/molecular_grounded_virtualst/h_image_intake.json',
                 'work/research_hub_20261016/d405_existing_opportunity.json',
                 'manifests/m1_encoder_resource_full_v001.json', 'work/m1_encoder_full_v001/receipt.json',
                 'src/m1_her2st_encoder.py', 'src/frozen_kaiko_encoder.py',
                 'data/runtime/b13_pkgs/timm/models/vision_transformer.py',
                 'work/research_20260930/her2st_metadata/README.md',
                 'work/research_20260929/endpoint/HER2ST_original_PMC8516894.xml',
                 'manifests/native_response_optimized_local_20261020_inputs_v001.json'):
        result['source_metadata_pins'].append(pin(name))
    gene_sets, id_sets = {}, {}
    for case in F:
        c = next(x for x in intake['cases'] if x['case_id'] == case)
        o = next(x for x in opportunity['cases'] if x['case_id'] == case)
        files = {kind: pin(meta['path'], meta['sha256']) for kind, meta in c['fresh_identity']['pins'].items()}
        case_result = dict(case_id=case, patient_isolation_key=c['patient_id'], reported_patient=o['paper_reported_individual'],
                           catalogue_id_not_independence_key=o['source_id_recorded'], files=files)
        feature_path = ROOT/c['feature_path']
        with zipfile.ZipFile(feature_path) as zipped:
            members = [dict(name=x.filename, bytes=x.file_size, compressed_bytes=x.compress_size) for x in zipped.infolist()]
            if any(x['bytes'] > MAX_READ for x in members):
                raise ValueError('NPZ member exceeds per-read cap')
        with np.load(feature_path, allow_pickle=False) as arrays:
            features, ids, pixel, grid = (arrays[k] for k in ('embeddings', 'spot_ids', 'pixel_xy', 'grid_xy'))
            ids = ids.tolist()
            case_result['features'] = dict(members=members, shape=list(features.shape), dtype=features.dtype.str,
                finite_values=int(np.isfinite(features).sum()), total_values=int(features.size),
                minimum=float(np.min(features)), maximum=float(np.max(features)),
                supports=len(ids), unique_support_ids=len(set(ids)), ordered_ids_sha256=ordered_hash(ids),
                descriptor_recipe='frozen Kaiko 0.0.1 final token-pooled768; one lattice-pitch square resized224; image-only; not complete197 prefix bank')
            result['access']['F_descriptor_payloads'].append(c['feature_path'])
            with (ROOT/c['selection']['path']).open(encoding='utf-8-sig', newline='') as handle:
                selection = list(csv.DictReader(handle, delimiter='\t'))
            selected_ids = [str(int(float(r['x'])))+'x'+str(int(float(r['y']))) for r in selection]
            selected_pixel = np.array([[float(r['pixel_x']), float(r['pixel_y'])] for r in selection])
            selected_grid = np.array([[int(float(r['x'])), int(float(r['y']))] for r in selection])
            case_result['coordinates'] = dict(pixel_dtype=pixel.dtype.str, grid_dtype=grid.dtype.str,
                pixel_shape=list(pixel.shape), finite_pixel=bool(np.isfinite(pixel).all()),
                pixel_min=pixel.min(0).tolist(), pixel_max=pixel.max(0).tolist(),
                grid_min=grid.min(0).tolist(), grid_max=grid.max(0).tolist(),
                grid_ids_equal_features=[str(int(g[0]))+'x'+str(int(g[1])) for g in grid] == ids,
                selection_order_equals_features=selected_ids == ids,
                grid_equals_selection=bool(np.array_equal(grid, selected_grid)),
                maximum_pixel_selection_difference=float(np.max(np.abs(pixel-selected_pixel))),
                selection_selected_values=sorted(set(r['selected'] for r in selection)),
                unit='recorded JPEG pixels and array-grid integers; scanner mpp/capture diameter/physical registration UNKNOWN')
        assay_path = 'work/research_hub_20261016/native_response_optimized_local_actual_v002/run01/original_assays/'+case+'/assay.json'
        assay = load_json(assay_path)
        count_path = ROOT/assay_path
        converted_files = {}
        converted = {}
        for member in ('counts', 'observed'):
            path = count_path.parent/assay['members'][member]['file']
            converted_files[member] = pin(path.relative_to(ROOT), assay['members'][member]['sha256'])
            converted[member] = np.load(path, mmap_mode='r', allow_pickle=False)
        assay_ids, assay_genes = assay['support_ids'], assay['gene_ids']
        lookup = {key: i for i, key in enumerate(assay_ids)}
        count_ids, malformed = [], []
        stats = dict(entries=0, finite=0, NaN=0, infinite=0, negative=0, fractional=0, zeros=0,
                     minimum=None, maximum=None, all_zero_rows=0, row_total_minimum=None, row_total_maximum=None)
        converted_mismatch, mask_mismatch = 0, 0
        result['access']['F_original_count_payloads'].append(c['count_source']['path'])
        result['access']['F_converted_count_payloads'].append(assay_path)
        with gzip.open(ROOT/c['count_source']['path'], 'rt', encoding='utf-8', newline='') as handle:
            reader = csv.reader(handle, delimiter='\t')
            header = next(reader)
            genes = header[1:]
            for row in reader:
                if sum(len(x) for x in row) > MAX_READ:
                    raise ValueError('count TSV row exceeds per-read cap')
                if len(row) != len(header):
                    malformed.append(dict(row=len(count_ids), observed_columns=len(row), expected=len(header)))
                    continue
                key = row[0]
                values = np.asarray([x if x else 'nan' for x in row[1:]], dtype=np.float64)
                finite = np.isfinite(values)
                count_ids.append(key)
                stats['entries'] += int(values.size)
                stats['finite'] += int(finite.sum())
                stats['NaN'] += int(np.isnan(values).sum())
                stats['infinite'] += int(np.isinf(values).sum())
                stats['negative'] += int((values[finite] < 0).sum())
                stats['fractional'] += int((values[finite] != np.floor(values[finite])).sum())
                stats['zeros'] += int((values == 0).sum())
                stats['all_zero_rows'] += int(bool((values == 0).all()))
                lo, hi = float(values[finite].min()), float(values[finite].max())
                stats['minimum'] = lo if stats['minimum'] is None else min(stats['minimum'], lo)
                stats['maximum'] = hi if stats['maximum'] is None else max(stats['maximum'], hi)
                total = float(values[finite].sum())
                stats['row_total_minimum'] = total if stats['row_total_minimum'] is None else min(stats['row_total_minimum'], total)
                stats['row_total_maximum'] = total if stats['row_total_maximum'] is None else max(stats['row_total_maximum'], total)
                if key in lookup and genes == assay_genes:
                    ix = lookup[key]
                    cached = converted['counts'][ix]
                    converted_mismatch += int((~((values == cached) | (np.isnan(values) & np.isnan(cached)))).sum())
                    mask_mismatch += int((converted['observed'][ix] != finite).sum())
        missing_ids = [key for key in ids if key not in set(count_ids)]
        missing_cache = dict(rows=missing_ids, NaN_cells=0, false_mask_cells=0, total_cells=0)
        for key in missing_ids:
            ix = lookup[key]
            missing_cache['NaN_cells'] += int(np.isnan(converted['counts'][ix]).sum())
            missing_cache['false_mask_cells'] += int((~converted['observed'][ix]).sum())
            missing_cache['total_cells'] += len(genes)
        stats['zero_fraction'] = stats['zeros']/stats['entries'] if stats['entries'] else None
        case_result['counts'] = dict(header_index_column=header[0], namespace='retained-author gene symbols, including locus/alias-style labels; not Ensembl IDs',
            gene_columns=len(genes), unique_gene_columns=len(set(genes)), first_gene_symbols=genes[:8],
            ordered_gene_ids_sha256=ordered_hash(genes), rows=len(count_ids), unique_rows=len(set(count_ids)),
            malformed_rows=malformed, statistics=stats,
            header_order_matches_recorded_digest=ordered_hash(genes) == c['fresh_identity']['ordered_gene_ids_sha256'],
            ordered_row_ids_sha256=ordered_hash(count_ids), count_order_equals_features=count_ids == ids,
            missing_feature_rows=missing_ids, count_rows_outside_features=sorted(set(count_ids)-set(ids)),
            integerity_does_not_prove_UMI_or_export_stage=True)
        case_result['panel_maps'] = {name: dict(gene_only_indices=[genes.index(g) if g in genes else None for g in symbols],
            missing=[g for g in symbols if g not in genes], nonunique=[g for g in symbols if genes.count(g) > 1],
            observed_rows=len(count_ids), absent_feature_rows=missing_ids) for name, symbols in panels.items()}
        case_result['converted_assay'] = dict(metadata=pin(assay_path), files=converted_files,
            support_order_equals_features=assay_ids == ids, gene_order_equals_raw=assay_genes == genes,
            numeric_mismatch_cells=converted_mismatch, mask_mismatch_cells=mask_mismatch,
            missing_rows=missing_cache, measurement=assay['measurement'], missing_rule=assay['missing'],
            recorded_export_QC_stage=assay['provenance'].get('QC_export_stage'),
            source_version_in_conversion=assay['provenance'].get('source_version'))
        expected_git = next((x.get('expected_git_blob_sha') for x in o['source_mapping_evidence']['author_pairs'] if x['kind'] == 'native_count'), None)
        case_result['author_git_blob'] = dict(expected=expected_git, actual=files['counts']['git_blob_sha1'], matches=files['counts']['git_blob_sha1'] == expected_git if expected_git else None)
        # Rehash originals and converted members after reads: no writes allowed.
        case_result['payload_bytes_unchanged_after_read'] = all(digest(ROOT/p['path'])[0] == p['sha256'] for p in list(files.values())+list(converted_files.values()))
        result['cases'].append(case_result)
        gene_sets[case], id_sets[case] = set(genes), set(ids)
        print(json.dumps(dict(case=case, raw_counts=stats, missing_rows=missing_ids, cache_mismatch=converted_mismatch, all_hashes_match=all(p['expected_match'] for p in list(files.values())+list(converted_files.values())))), flush=True)
        del converted
    result['cross_source'] = dict(isolation_keys=[x['patient_isolation_key'] for x in result['cases']],
        all_same_catalogue_id=True, common_gene_header_count=len(set.intersection(*gene_sets.values())),
        gene_union_count=len(set.union(*gene_sets.values())),
        shared_unqualified_spot_ID_counts={a+'|'+b: len(id_sets[a]&id_sets[b]) for a, b in __import__('itertools').combinations(F, 2)},
        interpretation='spot IDs are field-local; patient key and case namespace required; four reported people within ONE HER2ST cohort, no independent-rehost inflation')
    # Existing F-only 197-token alternatives: metadata/stat/header only, never values.
    for directory in ('work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank',
                      'work/research_hub_20261016/native_response_optimized_local_actual_v002/run01/study/image_bank'):
        bank = load_json(directory+'/bank.json')
        entry = dict(metadata=pin(directory+'/bank.json'), case_ids=bank['case_ids'],
                     image_spec=bank['image_spec'], scalar_descriptor_not_equivalent=True,
                     payload_values_opened=0, F_shard_headers=[], missing_F_shard_files=[],
                     F_referenced_member_count=0, F_existing_member_bytes=0, F_member_size_mismatches=[])
        keyed_shards = [(case_id, shard) for case_id in F for shard in bank['shards'].get(case_id, [])]
        header_seen = set()
        for case_id, shard in keyed_shards:
            for name, member in shard.get('members', {}).items():
                file = (ROOT/directory/member['file'])
                entry['F_referenced_member_count'] += 1
                if not file.is_file():
                    entry['missing_F_shard_files'].append(member['file'])
                    continue
                entry['F_existing_member_bytes'] += file.stat().st_size
                if file.stat().st_size != member['bytes']:
                    entry['F_member_size_mismatches'].append(member['file'])
                if name in ('local', 'context') and (case_id, name) not in header_seen:
                    entry['F_shard_headers'].append(dict(case_id=case_id, member=name, path=file.relative_to(ROOT).as_posix(), header=npy_header(file)))
                    header_seen.add((case_id, name))
        result['token_alternatives'].append(entry)
    result['scientific_status'] = dict(fit='NONE', panel_or_threshold_selection='NONE', rank_or_spectral_admission='NOT_TESTED',
        mainline='UNSELECTED', held_H='SEALED, numeric payloads untouched',
        source_or_assay_truth='original assay methods establish UMI-filtered processing definition, but integer values alone do not certify exact retained export QC stage or STNet numeric equivalence')
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('READ_ONLY_F_AUDIT_WRITTEN', OUT.name, flush=True)


if __name__ == '__main__':
    run()
