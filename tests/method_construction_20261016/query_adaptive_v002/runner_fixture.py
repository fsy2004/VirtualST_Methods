"""Wholly invented actual-format inputs and cached-control metadata.

No real archive is opened. The small fields contain a noncensus ROI, a census
ROI and an isolated H row whose RNA is absent in C1/E1. Historical-control
values below are invented schema fixtures and have no scientific meaning.
"""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from virtualst.method_construction_20261016.query_adaptive_v002 import release
from virtualst.method_construction_20261016.query_pilot_v001.learning import (
    WeightedPCAProjection, source_balanced_weights,
)
from virtualst.method_construction_20261016.query_pilot_v001.real_adapter import _input_identity


OWNED_WORK = release.REPOSITORY / 'work/research_hub_20261016/adaptive_runner_v002'
POINTS = tuple((x, y) for y in range(2) for x in range(3)) + ((3, 3),) + (
    (4, 0), (5, 0), (4, 1), (5, 1))


def pin(path, root):
    payload = Path(path).read_bytes()
    return {'path': Path(path).relative_to(root).as_posix(), 'bytes': len(payload),
            'sha256': sha256(payload).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf-8')


def invented_count(case, ident, gene):
    x, y = map(int, ident.split('x'))
    return (release.ALL_CASE_IDS.index(case) + 3 * x + 2 * y + release.SIX_GENE_IDS.index(gene)) % 7


def edge_values(case, identifiers):
    rows = {v: np.asarray([invented_count(case, v, g) for g in release.SIX_GENE_IDS], float)
            for v in identifiers}
    edges = [(u, v) for i, u in enumerate(identifiers) for v in identifiers[i + 1:]
             if sum(abs(a - b) for a, b in zip(map(int, u.split('x')), map(int, v.split('x')))) == 1]
    return [(rows[u][:2].sum() * rows[v][2:].sum() + rows[v][:2].sum() * rows[u][2:].sum()) / 2
            for u, v in edges]


def write_inputs(root):
    root = Path(root).resolve()
    if root == OWNED_WORK.resolve() or not root.is_relative_to(OWNED_WORK.resolve()):
        raise ValueError('Invented runner fixtures must stay in their owned ignored work child')
    directory = root / 'invented'
    directory.mkdir()
    grid = np.asarray(POINTS, np.int64)
    ids = tuple(f'{x}x{y}' for x, y in POINTS)
    cases, H = {}, {}
    rng = np.random.default_rng(20261017)
    for case_index, case in enumerate(release.ALL_CASE_IDS):
        values = rng.normal(size=(len(grid), 768)) / 10
        pixel = grid.astype(float) * 40.25 + case_index
        order = np.roll(np.arange(len(grid))[::-1], case_index)
        cache = directory / (case + '.npz')
        with cache.open('xb') as stream:
            np.savez_compressed(stream, embeddings=values[order], spot_ids=np.asarray(ids)[order],
                                pixel_xy=pixel[order], grid_xy=grid[order])
        H[case] = values[order]
        selection = directory / (case + '.tsv')
        selection.write_text('x\ty\tpixel_x\tpixel_y\n' + ''.join(
            f'{x}\t{y}\t{px}\t{py}\n' for (x, y), (px, py) in zip(grid, pixel)), encoding='utf-8')
        coverage_ids = tuple(v for v in reversed(ids) if not (v == '3x3' and case in ('C1', 'E1')))
        count_pin = None
        if case != 'A1':
            genes = ('CD8B', 'INVENTED_UNUSED', 'CD3D', 'CXCL10', 'CD3E', 'CXCL9', 'CD8A')
            content = 'spot\t' + '\t'.join(genes) + '\n'
            for ident in np.roll(np.asarray(coverage_ids), 1):
                content += str(ident) + '\t' + '\t'.join('unused' if g == 'INVENTED_UNUSED'
                    else str(invented_count(case, str(ident), g)) for g in genes) + '\n'
            path = directory / (case + '.counts.gz')
            path.write_bytes(gzip.compress(content.encode(), mtime=0))
            count_pin = {**pin(path, root), 'header_columns': len(genes),
                'ordered_gene_ids_sha256': sha256(json.dumps(genes, separators=(',', ':')).encode()).hexdigest()}
        cases[case] = {'section': case, 'source_group': release.CASE_SOURCE_GROUPS[case],
            'role': release.CASE_ROLES[case], 'features': {**pin(cache, root), 'n_support': len(ids), 'width': 768},
            'selection': pin(selection, root), 'counts': count_pin,
            'coverage': {'support_ids': list(coverage_ids), 'gene_ids': [g for g in release.SIX_GENE_IDS
                if not (case == 'A1' and g == 'CD3E')]}, 'image_producer_identity': 'wholly-invented-runner-768D'}
    fitting = ('B1', 'C1', 'D1')
    input_ids = {c: _input_identity(None, c, 'H+C', {'features': cases[c]['features'],
                'selection': cases[c]['selection']}) for c in fitting}
    fit_cases = tuple(c for c in fitting for _ in grid)
    projection = WeightedPCAProjection.fit(np.concatenate([H[c] for c in fitting]),
        source_balanced_weights(fit_cases), fit_row_ids=tuple(c + ':' + str(i) for c in fitting for i in range(len(grid))),
        fit_case_ids=fit_cases, feature_producer_identity='wholly-invented-runner-768D',
        fit_boundary='invented B-D historical fixture only',
        ancestry={'H_inputs': ','.join(input_ids[c] for c in fitting)}, n_components=8, rank_rtol=1e-12)
    projection.save(directory / 'projection')
    return cases, {'metadata': pin(directory / 'projection.json', root),
        'arrays': pin(directory / 'projection.npz', root), 'expected_identity': projection.identity}


def _cached_baseline(root, cases, projection):
    config = root / 'invented_baseline_config.json'
    write_json(config, {'schema': 'virtualst.query_joint_design.actual_release.v1',
        'genes': list(release.SIX_GENE_IDS), 'programs': release._plain(release.FIXED_PROGRAMS),
        'query': release._plain(release.FIXED_QUERY), 'cases': cases, 'projection': projection,
        'options': {'endpoint_budget': 4}, 'fixture': 'invented prior-format metadata, no old fit'})
    config_pin = pin(config, root)
    coverage = {}
    # Exact tile query IDs are read from the source contract through the same
    # image-free format convention. They do not depend on RNA values.
    from virtualst.method_construction_20261016.query_pilot_v001.contract import PilotImageCase, build_tile_queries
    for case in release.ALL_CASE_IDS:
        grid = np.asarray(POINTS, np.int64)
        image = PilotImageCase(case, release.CASE_SOURCE_GROUPS[case], tuple(f'{x}x{y}' for x, y in POINTS),
            grid, np.zeros((len(grid), 768)), 'invented', 'invented',
            provenance={'execution_kind': 'actual_scientific'})
        plan = build_tile_queries(image, tile_width=4, tile_origin=(0, 0))
        eligible = [case != 'A1'] * len(plan.queries)
        coverage[case] = {'case_id': case, 'source_group': release.CASE_SOURCE_GROUPS[case],
            'query_ids': list(plan.query_ids), 'eligible': eligible, 'n_occupied': len(plan.queries),
            'n_eligible': sum(eligible)}
    rows, source_risks = [], {}
    for case in ('E1', 'F1', 'G2', 'H1'):
        source_risks[case] = {}
        for index, query in enumerate(coverage[case]['query_ids']):
            ids = tuple(f'{x}x{y}' for x, y in POINTS if (x < 4) == (index == 0))
            truth = edge_values(case, ids)
            arms = {a: {'design_expected_mse': 3. + j + index,
                'design_bias': 0., 'design_variance': 3. + j + index}
                    for j, a in enumerate(release.CACHED_ARMS)}
            rows.append({'case_id': case, 'query_id': query, 'n_edges': len(truth),
                'endpoint_budget': 4, 'target': float(np.mean(truth)), 'arms': arms})
        for arm in release.CACHED_ARMS:
            source_risks[case][arm] = float(np.mean([r['arms'][arm]['design_expected_mse']
                                                  for r in rows if r['case_id'] == case]))
    primary = {a: float(np.mean([source_risks[c][a] for c in source_risks])) for a in release.CACHED_ARMS}
    result_path = root / 'invented_baseline_result.json'
    write_json(result_path, {'status': 'JOINT_ACTUAL_COMPLETE', 'scientific_evidence': True,
        'execution_kind': 'actual_scientific', 'release_identity': {'config_sha256': config_pin['sha256']},
        'coverage': coverage, 'ROI_diagnostics': rows, 'source_risks': source_risks,
        'primary_source_equal_design_MSE': primary, 'fixture': 'invented schema marker, not evidence'})
    result_pin = pin(result_path, root)
    check_path = root / 'invented_baseline_independent_check.json'
    write_json(check_path, {'status': 'INDEPENDENT_JOINT_CHECK_PASSED', 'scientific_evidence': True,
        'config_sha256': config_pin['sha256'], 'result_sha256': result_pin['sha256'],
        'primary_source_equal_design_MSE': primary, 'source_risks': source_risks})
    check_pin = pin(check_path, root)
    summary_path = root / 'invented_baseline_summary.json'
    write_json(summary_path, {'schema': 'virtualst.query_joint_design.actual_summary.v1',
        'status': 'COMPLETE_INDEPENDENTLY_VERIFIED', 'scientific_evidence': True,
        'actual_config': config_pin, 'source_result': result_pin, 'independent_check': check_pin,
        'primary_source_equal_design_MSE': primary, 'source_risks': source_risks,
        'fixed_object_expansion': 'STOP_FIXED_OBJECT_EXPANSION_BY_PROSPECTIVE_SCREEN'})
    return {'config': config_pin, 'result': result_pin, 'independent_check': check_pin,
        'summary': pin(summary_path, root), 'expected_config_sha256': config_pin['sha256'],
        'roi_bank': release._plain(release.ROI_BANK)}


def make_fixture(root):
    root = Path(root).resolve()
    cases, projection = write_inputs(root)
    baseline = _cached_baseline(root, cases, projection)
    config = release.build_configuration(cases=cases, projection=projection, baseline=baseline,
        resource_card={}, output_dir='exclusive_output')
    card = release.build_resource_card(config, constructed_timing={'evidence_kind': 'constructed_only',
        'receipt_sha256': 'a' * 64, 'seconds': .01, 'description': 'invented fixture metadata only'})
    card_path = root / 'invented_resource_card.json'
    write_json(card_path, card)
    config['resource_card'] = pin(card_path, root)
    path = root / 'invented_adaptive_release.json'
    write_json(path, config)
    return path, sha256(path.read_bytes()).hexdigest()
