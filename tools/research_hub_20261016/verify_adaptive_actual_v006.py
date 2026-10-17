"""Independent post-completion arithmetic; SOURCE ONLY until explicitly invoked.

Import is inert and standard-library-only. The two first payload reads in main
are the terminal process receipt and completed adaptive result. Configuration,
NumPy, archives and native RNA are unavailable until that exact-SHA gate passes.
No VirtualST module is imported, no compiler/model is called, and no fit occurs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

REPOSITORY = Path(__file__).resolve().parents[2]
CONFIG_PATH = 'experiments/QUERY_ADAPTIVE_20261017/actual_config_v002.json'
RUN_PATH = 'work/method_construction_20261016/query_adaptive_v002/actual_run01'
PROCESS_PATH = 'work/research_hub_20261016/adaptive_actual01_process.json'
CHECK_PATH = 'experiments/QUERY_ADAPTIVE_20261017/independent_check_v002.json'
BASELINE_SHA = '0d2a9dfdd62295b4722822038cba01e7012a4226d91dc5cd187ded4fffee3f04'
ALL_CASES = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
FIT_CASES = ('B1', 'C1', 'D1')
EVAL_CASES = ('E1', 'F1', 'G2', 'H1')
GENES = ('CXCL9', 'CXCL10', 'CD3D', 'CD3E', 'CD8A', 'CD8B')
NEW_ARMS = ('adaptive_rb', 'no_rna_rb', 'uniform_rb', 'adaptive_direct_raw', 'adaptive_direct_range')
OLD_ARMS = ('reference_molecular', 'diagonal_joint_molecular', 'full_joint_molecular',
            'full_joint_direct', 'packet_assisted_own', 'padded_assisted_own',
            'packet_molecular', 'padded_molecular')
ARMS = NEW_ARMS + OLD_ARMS
MODELS = ('projection', 'feature_scaler', 'moment_adaptive', 'moment_no_rna', 'adaptive_direct')
PREDICTION_STATUS = 'ALL_ADAPTIVE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION'
NATIVE = re.compile(r'(-?(?:0|[1-9][0-9]*))x(-?(?:0|[1-9][0-9]*))\Z')
SHA = re.compile(r'[0-9a-f]{64}\Z')
OPTIONS = dict(execution_kind='actual_scientific', feature_width=768, n_components=8,
    conditional_feature_width=260, direct_feature_width=387, tile_width=4,
    tile_origin=[0, 0], endpoint_budget=4, moment_lambda=.001, moment_radius=10.,
    moment_max_steps=500, moment_max_seconds=60., moment_max_halvings=40,
    moment_gap_relative_tolerance=1e-6, direct_lambda=1., seed=20261017,
    primary_output_policy='positive_convex_RB_unclipped', max_stage_seconds=360.,
    max_total_seconds=3000., max_rss_bytes=3*1024**3, max_output_bytes=256*1024**2,
    cpu_threads=1)
ACQUISITION = dict(rule='uniform-pilot-rna-conditional-second-edge-symmetric-activepad-Bmin4-finalS-rb-v002',
    pilot_rule='uniform_original_edge', conditional_floor='half_uniform',
    padding_rule='uniform_active_remaining', active_only_padding=True,
    support_budget_rule='min(4,n_active)', conditioned_on='final_endpoint_ids_and_six_gene_rows',
    reconstruction='positive_pilot_convex_Rao_Blackwell', census_rule='known_T',
    direct_range_control='observed_edge_min_max_projection_preserving_raw')
SCREEN = dict(primary_arm='adaptive_rb', comparators=list(ARMS[1:]),
    minimum_relative_mse_reduction=.2, each_adaptive_source_strictly_lower=True,
    source_weighting='equal_source_then_original_ROI_mass', scientific_status='prospective_development_screen')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def configuration_bytes(value):
    # Frozen release protocol: sorted compact UTF8 JSON WITH terminal LF.
    # Other model/input identities use encoded() without LF and stay unchanged.
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       allow_nan=False, ensure_ascii=False) + '\n').encode('utf-8')


def json_file(path, cap=32*1024**2):
    require(path.is_file() and 0 < path.stat().st_size <= cap, 'Missing/oversized JSON: ' + str(path))
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, 'Duplicate JSON key')
            value[key] = item
        return value
    with path.open('r', encoding='utf-8-sig') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def contained(root, relative):
    require(isinstance(relative, str) and relative, 'Relative path required')
    pure = PurePosixPath(relative)
    require(not pure.is_absolute() and '\\' not in relative and ':' not in relative
            and pure.as_posix() == relative and all(p not in ('.', '..') for p in pure.parts),
            'Noncanonical relative path')
    path = root.joinpath(*pure.parts)
    require(path.resolve().is_relative_to(root.resolve()), 'Path escaped declared root')
    return path


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def verify_pin(root, record):
    path = contained(root, record.get('relative_path', record.get('path')))
    require(type(record['bytes']) is int and record['bytes'] > 0
            and SHA.fullmatch(record['sha256']) is not None, 'Invalid pin')
    require(path.is_file() and path.stat().st_size == record['bytes']
            and digest(path) == record['sha256'], 'Pinned bytes changed: ' + str(path))
    return path


def completion_gate(root, expected_sha):
    """No NumPy/config/raw/archive reads before BOTH exact terminal attestations."""
    require(isinstance(expected_sha, str) and SHA.fullmatch(expected_sha) is not None,
            '--config-sha requires the future approved lowercase 64-hex SHA')
    process = json_file(root / PROCESS_PATH, 1024**2)
    require(type(process.get('exit_code')) is int and process['exit_code'] == 0
            and process.get('config_sha256') == expected_sha,
            'Process is not exact terminal exit0; numeric verification forbidden')
    result = json_file(root / RUN_PATH / 'result.json')
    release = result.get('release_identity', {})
    require(result.get('status') == 'ADAPTIVE_ACTUAL_COMPLETE'
            and result.get('scientific_evidence') is True
            and result.get('execution_kind') == 'actual_scientific'
            and result.get('input_material_kind') == 'declared_actual_data'
            and release.get('config_sha256') == expected_sha
            and release.get('schema') == 'virtualst.query_adaptive.actual_release.v2'
            and release.get('execution_kind') == 'actual_scientific'
            and release.get('scientific_evidence') is True
            and release.get('fixture_root') is None,
            'No exact completed scientific adaptive result; numeric verification forbidden')
    return process, result


def numeric_archive(path, names=None, cap=256*1024**2):
    """Only post-gate callers may use this; bounded headers before allocation."""
    import numpy as np
    require(path.is_file() and 0 < path.stat().st_size <= cap, 'Archive byte cap')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len({m.filename for m in members}) == len(members)
                and sum(m.file_size for m in members) <= cap, 'Expanded archive cap/uniqueness')
        for member in members:
            require(member.filename.endswith('.npy') and '/' not in member.filename
                    and not member.flag_bits & 1, 'Unexpected archive member')
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                require(version in ((1, 0), (2, 0)), 'Unexpected NPY version')
                header_reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0)
                shape, _, dtype = header_reader(stream, max_header_size=16384)
                require(dtype.kind in 'biufUS' and not dtype.hasobject
                        and math.prod(shape)*dtype.itemsize + stream.tell() == member.file_size,
                        'NPY allocation/dtype differs from bounded member')
    with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
        if names is not None:
            require(set(archive.files) == set(names), 'Unexpected array names')
        arrays = {key: archive[key] for key in archive.files}
    for value in arrays.values():
        require(value.dtype.kind in 'biufUS', 'Unexpected array dtype')
        if value.dtype.kind in 'biuf':
            require(np.isfinite(value).all(), 'Nonfinite numeric array')
    return arrays


def native_coordinates(ids):
    require(len(ids) == len(set(ids)), 'Repeated native ID')
    out = []
    for ident in ids:
        match = NATIVE.fullmatch(ident)
        require(match is not None, 'Noncanonical native ID')
        out.append(tuple(map(int, match.groups())))
    return tuple(out)


def native_population(ids):
    """Native original graph and >=2-induced-edge final support, no compiler."""
    ids = tuple(ids); xy = native_coordinates(ids)
    require(0 < len(ids) <= 16 and len({(x//4, y//4) for x, y in xy}) == 1, 'Original tile escaped')
    positions = dict(zip(ids, xy))
    edges = tuple((a, b) for a, b in combinations(sorted(ids), 2)
                  if sum(abs(x-y) for x, y in zip(positions[a], positions[b])) == 1)
    require(edges, 'Unavailable edge-empty ROI cannot be zero-filled')
    # Frozen acquisition order is local lattice row-major (4*y+x), whereas
    # edge IDs and final typed count rows use lexicographic ID order.
    active = tuple(sorted({v for edge in edges for v in edge}, key=lambda v:(positions[v][1],positions[v][0])))
    B = min(4, len(active))
    census = len(active) <= 4
    states = tuple(s for s in combinations(active, B)
                   if census or sum(set(e) <= set(s) for e in edges) >= 2)
    induced = tuple(tuple(i for i, e in enumerate(edges) if set(e) <= set(s)) for s in states)
    require(states and (census or len(edges) >= 3), 'Invalid adaptive support')
    return dict(ids=ids, xy=xy, edges=edges, active=active, B=B, census=census,
                states=states, induced=induced)


def selection_bank(path, n_support, case, coverage):
    """Metadata coordinates independently preserve occupied/unavailable mass."""
    grid = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        require(reader.fieldnames and {'x', 'y'} <= set(reader.fieldnames), 'Native selection columns')
        for row in reader:
            values = (float(row['x']), float(row['y']))
            require(all(math.isfinite(v) and abs(v) <= 10**9 and v == int(v) for v in values), 'Native selection integrality')
            x, y = map(int, values); ident = f'{x}x{y}'
            require(ident not in grid and len(grid) < n_support, 'Duplicate/excess native selection')
            grid[ident] = (x, y)
    require(len(grid) == n_support, 'Native selection count')
    groups = defaultdict(list)
    for ident, (x, y) in grid.items():
        groups[(x//4, y//4)].append(ident)
    records = []
    for key, ids in sorted(groups.items()):
        edges = [(a, b) for a, b in combinations(ids, 2)
                 if sum(abs(x-y) for x, y in zip(grid[a], grid[b])) == 1]
        active = {v for e in edges for v in e}
        reason = ('missing_required_gene_headers' if set(GENES)-set(coverage['gene_ids'])
                  else 'no_internal_cardinal_edges' if not edges
                  else 'missing_count_rows_fixed_support' if active-set(coverage['support_ids']) else None)
        records.append(dict(query_id=f'{case}:tile:{key[0]},{key[1]}', ids=tuple(ids), eligible=reason is None, reason=reason))
    return records


def read_six_gene_counts(path, spec, coverage_ids):
    """Only six original columns are converted; absent active rows never become0."""
    import numpy as np
    wanted = set(coverage_ids); native_coordinates(tuple(coverage_ids)); out = {}; seen = set()
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        def bounded_lines():
            consumed = 0
            while True:
                line = stream.readline(1024**2+1)
                if not line:
                    return
                size = len(line.encode('utf-8')); consumed += size
                require(size <= 1024**2 and consumed <= 128*1024**2, 'Native raw expanded/line byte cap')
                yield line
        reader = csv.reader(bounded_lines(), delimiter='\t'); header = next(reader); genes = header[1:]
        require(len(genes) == spec['header_columns'] and len(genes) == len(set(genes)), 'Native gene header width')
        require(sha256(json.dumps(tuple(genes), separators=(',', ':')).encode()).hexdigest()
                == spec['ordered_gene_ids_sha256'] and all(g in genes for g in GENES), 'Native ordered gene header SHA')
        columns = [1+genes.index(g) for g in GENES]
        for line, row in enumerate(reader, 2):
            require(line <= 300001 and len(row) == len(header), 'Native raw row bound/width')
            ident = row[0]; native_coordinates((ident,)); require(ident not in seen, 'Duplicate raw native ID'); seen.add(ident)
            if ident not in wanted:
                continue
            values = np.asarray([float(row[k]) for k in columns])
            require(np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all(), 'Invalid raw counts')
            out[ident] = values
    require(set(out) == wanted, 'Missing original count rows; no zero imputation')
    return out


def edge_truth(pop, counts):
    import numpy as np
    out = []
    for a, b in pop['edges']:
        require(a in counts and b in counts, 'Missing active raw endpoint')
        u, v = counts[a], counts[b]
        out.append((math.fsum(u[:2])*math.fsum(v[2:])+math.fsum(v[:2])*math.fsum(u[2:]))/2)
    require(all(math.isfinite(x) for x in out), 'Native captured count product overflow')
    return np.asarray(out)


def validate_q(q, N):
    import numpy as np
    q = np.asarray(q)
    require(q.shape == (N, N) and np.isfinite(q).all(), 'Full N-pilot q matrix missing')
    for i, row in enumerate(q):
        other = np.delete(row, i)
        require(row[i] == 0 and np.min(other) > 0 and np.min(other) >= 1/(2*(N-1))-2e-13
                and abs(math.fsum(row)-1) <= 2e-12, 'Conditional q self/floor/normalization')


def q_from_scores(scores, pilot):
    """Independent scalar-root water filling, not the implementation's active set."""
    values = tuple(float(x) for x in scores); N = len(values)
    require(N >= 2 and 0 <= pilot < N and values[pilot] == 0
            and all(math.isfinite(v) and v >= 0 for v in values), 'Invalid recorded conditional scores')
    positive = [math.sqrt(v) for i, v in enumerate(values) if i != pilot]
    peak = max(positive)
    if peak == 0:
        return tuple(0. if i == pilot else 1/(N-1) for i in range(N))
    roots = [r/peak for r in positive]; floor = 1/(2*(N-1)); lo, hi = 0., 1.
    for _ in range(80):
        mid = (lo+hi)/2
        if math.fsum(max(floor, mid*r) for r in roots) < 1:
            lo = mid
        else:
            hi = mid
    it = iter(max(floor, (lo+hi)/2*r) for r in roots)
    return tuple(0. if i == pilot else next(it) for i in range(N))


def reconstruct_law(pop, q, truth):
    """Enumerate ordered compatible histories and symmetric padding independently."""
    import numpy as np
    N, n = len(pop['edges']), len(pop['active']); k = len(pop['states'])
    if pop['census']:
        t = float(math.fsum(truth)/N)
        return dict(values=np.asarray([t]), p=np.ones(1), a=np.full((1, N), 1/N),
                    mean=np.asarray([t]), second=np.asarray([t*t]), negative=np.zeros(1), histories=[[]])
    validate_q(q, N)
    values, ps, coeffs, means, seconds, negatives, histories = [], [], [], [], [], [], []
    for induced in pop['induced']:
        pairs, r = [], np.zeros(N)
        for i in induced:
            for f in induced:
                if i == f:
                    continue
                union = set(pop['edges'][i]) | set(pop['edges'][f])
                g = 1/(n-3) if len(union) == 3 else 1.
                w = float(q[i, f])*g/N
                z = float(truth[i])+(float(truth[f])-float(truth[i]))/(N*float(q[i, f]))
                pairs.append(dict(pilot_index=i, second_index=f, padding_probability=g,
                                  probability=w, parent_value=z)); r[i] += float(q[i, f])*g
        p = math.fsum(h['probability'] for h in pairs)
        require(p > 0 and math.isfinite(p), 'Final-S positive probability')
        a = r/math.fsum(r); value = math.fsum(float(a[i])*float(truth[i]) for i in induced)
        for h in pairs:
            h['conditional_probability'] = h['probability']/p
        mean = math.fsum(h['conditional_probability']*h['parent_value'] for h in pairs)
        second = math.fsum(h['conditional_probability']*h['parent_value']**2 for h in pairs)
        require(math.isfinite(second) and second+1e-9*(1+second) >= mean**2, 'Parent conditional variance')
        observed = truth[list(induced)]
        require(np.min(a) >= 0 and abs(math.fsum(a)-1) < 2e-12
                and min(observed)-1e-9 <= value <= max(observed)+1e-9,
                'Positive observed-edge convex range')
        values.append(value); ps.append(p); coeffs.append(a); means.append(mean); seconds.append(second)
        negatives.append(math.fsum(h['conditional_probability'] for h in pairs if h['parent_value'] < 0)); histories.append(pairs)
    require(abs(math.fsum(ps)-1) <= 2e-11, 'Complete final-S law normalization')
    return dict(values=np.asarray(values), p=np.asarray(ps), a=np.asarray(coeffs), mean=np.asarray(means),
                second=np.asarray(seconds), negative=np.asarray(negatives), histories=histories)


def risk_statistics(values, p, target):
    import numpy as np
    values, p = np.asarray(values), np.asarray(p)
    require(values.ndim == 1 and values.shape == p.shape and np.isfinite(values).all()
            and np.isfinite(p).all() and np.min(p) > 0 and abs(math.fsum(p)-1) <= 2e-11, 'Risk law')
    mean = math.fsum(float(w)*float(v) for w, v in zip(p, values))
    mse = math.fsum(float(w)*(float(v)-target)**2 for w, v in zip(p, values))
    variance = math.fsum(float(w)*(float(v)-mean)**2 for w, v in zip(p, values))
    require(all(math.isfinite(v) for v in (mean, mse, variance)), 'Risk overflow')
    return dict(design_expected_mse=mse, design_bias=mean-target, design_variance=variance)


class Residuals:
    def __init__(self):
        self.records = {}

    def close(self, name, actual, expected, atol=1e-8, rtol=2e-10):
        import numpy as np
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Comparison shape/finite: '+name)
        error = float(np.max(np.abs(a-b), initial=0))
        row = self.records.setdefault(name, dict(max_abs=0., comparisons=0))
        row['max_abs'] = max(row['max_abs'], error); row['comparisons'] += 1
        require(np.all(np.abs(a-b) <= atol+rtol*np.maximum(np.abs(a), np.abs(b))), 'Independent mismatch: '+name)


def expansion_screen(primary, sources):
    comparisons = {}
    candidate = primary['adaptive_rb']
    for arm in ARMS[1:]:
        other = primary[arm]
        strict = all(sources[c]['adaptive_rb'] < sources[c][arm] for c in EVAL_CASES)
        comparisons[arm] = dict(absolute_mse_reduction=other-candidate,
            relative_mse_reduction=None if other == 0 else 1-candidate/other,
            strictly_lower_all_four_sources=strict,
            passes=bool(other > 0 and candidate <= .8*other and strict))
    return dict(definition=SCREEN, comparisons=comparisons,
                passes_each_of_twelve=all(v['passes'] for v in comparisons.values()),
                interpretation='fixed prospective operational development screen; no significance claim')


def source_closure(root):
    """Parse local imports as text; never import/call the released application."""
    prefix = 'virtualst.method_construction_20261016.query_adaptive_v002'
    def path_for(module):
        base = root/'src'/module.replace('.', '/')
        if base.with_suffix('.py').is_file():
            return base.with_suffix('.py')
        require((base/'__init__.py').is_file(), 'Unresolved local import: '+module)
        return base/'__init__.py'
    pending, visited = [prefix+'.__main__', prefix+'.release'], set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        path = path_for(module); visited.add(module)
        pending.extend('.'.join(module.split('.')[:i]) for i in range(1, len(module.split('.'))))
        require(path.stat().st_size <= 4*1024**2, 'Source text cap')
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(a.name for a in node.names if a.name == 'virtualst' or a.name.startswith('virtualst.'))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split('.'); require(node.level <= len(parts), 'Escaping relative source import')
                    target = '.'.join(parts[:len(parts)-node.level+1])
                    if node.module:
                        target += '.'+node.module
                else:
                    target = node.module or ''
                if target == 'virtualst' or target.startswith('virtualst.'):
                    pending.append(target)
                    if path_for(target).name == '__init__.py':
                        for alias in node.names:
                            candidate = target+'.'+alias.name; base = root/'src'/candidate.replace('.', '/')
                            if base.with_suffix('.py').is_file() or (base/'__init__.py').is_file():
                                pending.append(candidate)
    return {path_for(m).relative_to(root).as_posix() for m in visited}


def verify_configuration(root, expected_sha, result):
    path = root/CONFIG_PATH; require(digest(path) == expected_sha, 'Exact new config SHA')
    config = json_file(path)
    require(config['schema'] == 'virtualst.query_adaptive.actual_release.v2'
            and config['execution_kind'] == 'actual_scientific' and config['output_dir'] == RUN_PATH
            and tuple(config['genes']) == GENES and tuple(config['arms']) == ARMS
            and config['programs'] == {'A2':list(GENES[:2]), 'B4':list(GENES[2:])}
            and config['query'] == dict(tile_width=4, tile_origin=[0,0],
                topology='internal_directed_Manhattan1_both_orientations',
                denominator='fixed_original_edge_count', unavailable_policy='retain_unscored')
            and config['acquisition'] == ACQUISITION, 'New config target/acquisition/arms/output')
    require(set(config['options']) == set(OPTIONS), 'New options keys')
    ceilings = ('max_stage_seconds', 'max_total_seconds', 'max_rss_bytes', 'max_output_bytes', 'cpu_threads')
    for key, value in OPTIONS.items():
        got = config['options'][key]
        require((type(got) in (int, float) and 0 < got <= value) if key in ceilings else got == value,
                'Prospective option changed: '+key)
    require(config['options']['max_stage_seconds'] <= config['options']['max_total_seconds'], 'Stage exceeds total')
    sources = config['source_pins']; paths = [s['path'] for s in sources]
    require(len(paths) == len(set(paths)) and set(paths) == source_closure(root), 'Exact local AST source closure')
    for pin in sources:
        verify_pin(root, pin)
    require(set(config['cases']) == set(ALL_CASES), 'Eight exact cases')
    operational = []
    for case in ALL_CASES:
        spec = config['cases'][case]
        require(spec['section'] == case and spec['role'] == ('unavailable_coverage' if case == 'A1' else 'fitting' if case in FIT_CASES else 'adaptive_evaluation'), 'Case role')
        operational += [spec['features'], spec['selection']]
        if case == 'A1':
            require(spec['counts'] is None and tuple(spec['coverage']['gene_ids']) == tuple(g for g in GENES if g != 'CD3E'), 'A1 unavailable')
        else:
            require(tuple(spec['coverage']['gene_ids']) == GENES, 'Fixed six original columns')
            operational.append(spec['counts'])
    operational += [config['projection']['metadata'], config['projection']['arrays']]
    require(len(operational) == len({s['path'] for s in operational}) == 25, '25 exact operational inputs')
    baseline = config['baseline']
    require(baseline['expected_config_sha256'] == BASELINE_SHA
            and baseline['config']['sha256'] == BASELINE_SHA
            and baseline['roi_bank'] == dict(total=304, fitting=67, adaptive_evaluation=189), 'Exact old baseline/bank')
    metadata = [baseline[k] for k in ('config', 'result', 'independent_check', 'summary')] + [config['resource_card']]
    allpins = sources+operational+metadata
    require(len({p['path'] for p in allpins}) == len(allpins)
            and CONFIG_PATH not in {p['path'] for p in allpins}
            and all(not p['path'].startswith(RUN_PATH+'/') for p in allpins), 'Source/input/metadata separation')
    for pin in operational+metadata:
        verify_pin(root, pin)
    card = json_file(contained(root, config['resource_card']['path']))
    require(card['schema'] == 'virtualst.query_adaptive.resource_card.v2' and card['prospective'] is True
            and card['configuration_binding'] == sha256(configuration_bytes({k:v for k,v in config.items() if k != 'resource_card'})).hexdigest()
            and card['options'] == config['options'] and card['screen'] == SCREEN,
            'Exact prospective card commitment and screen')
    timing = card['constructed_timing']
    require(timing['evidence_kind'] == 'constructed_only' and SHA.fullmatch(timing['receipt_sha256'])
            and math.isfinite(timing['seconds']) and timing['seconds'] >= 0, 'Constructed timing declaration')
    release = result['release_identity']
    require(release['resource_card_sha256'] == config['resource_card']['sha256']
            and release['baseline_config_sha256'] == BASELINE_SHA
            and Path(release['config_path']).resolve() == path.resolve()
            and Path(release['output_dir']).resolve() == (root/RUN_PATH).resolve()
            and Path(release['input_root']).resolve() == root.resolve(), 'Result release path/card identity')
    return config, dict(source_count=len(sources), operational_input_count=25, metadata_pin_count=5)


def verify_workflow(root, config, result):
    run = root/RUN_PATH; barrier = json_file(run/'prediction_barrier.json')
    require(set(barrier['models']) == set(MODELS) and set(barrier['fields']) == {'case_plan:'+c for c in ALL_CASES}, 'Five models/eight plans')
    for records in list(barrier['models'].values())+list(barrier['fields'].values()):
        for pin in records:
            verify_pin(run, pin)
    audit = result['preassay_barrier_audit']; require([e['index'] for e in audit] == list(range(len(audit))), 'Barrier ordered audit')
    seals = [e for e in audit if e['event'] == 'barrier_sealed']
    require(len(seals) == 1 and seals[0]['receipt_sha256'] == digest(run/'prediction_barrier.json'), 'Single byte-bound seal')
    for kind, ids in (('model', MODELS), ('field', tuple('case_plan:'+c for c in ALL_CASES))):
        rows = [e for e in audit if e['event'] == kind+'_registered']
        require(len(rows) == len(ids) and {e['artifact_id'] for e in rows} == set(ids)
                and all(e['index'] < seals[0]['index'] for e in rows), 'Complete pre-seal registration')
    require(result['held_simulator_decoded_once_cases'] == list(EVAL_CASES), 'Exactly one held decode per case')
    events = result['events']; seal = 'ALL_H_MODELS_POLICIES_AND_EIGHT_PLANS_SEALED_BEFORE_HELD_DECODE'
    allsaved = 'ALL_CASE_PREDICTIONS_AND_ACTUAL_LAWS_PERSISTED_BEFORE_ANY_TRUTH_OR_BASELINE_SCORE'
    cached = 'cached_fixed_control_JSON_first_numeric_access_after_all_predictions'
    require(events.count(seal) == events.count(allsaved) == events.count(cached) == 1
            and events.index(seal) < events.index(allsaved) < events.index(cached), 'Seal/persist/cached access event order')
    require([e for e in events if e.startswith('isolated_held_simulator:')] == ['isolated_held_simulator:'+c for c in EVAL_CASES], 'No held decode repetition')
    for case in EVAL_CASES:
        require(events.count('case_predictions_persisted:'+case) == 1
                and events.index(seal) < events.index('isolated_held_simulator:'+case)
                < events.index('case_predictions_persisted:'+case) < events.index(allsaved), 'Case persisted ordering')
    stages = result['costs']['stages']; names = [s['stage'] for s in stages]
    require(all(s['status'] == 'complete' for s in stages), 'Unfinished completed-result stage')
    def once(name):
        require(names.count(name) == 1, 'Missing/repeated stage '+name)
        return names.index(name)
    barrier_index = once('all_H_model_policy_barrier'); baseline_index = once('postprediction_cached_fixed_control_validation')
    for case in EVAL_CASES:
        require(barrier_index < once('held_simulator_decode_once:'+case) < once('persist_all_source_law_predictions:'+case)
                < baseline_index < once('separate_full_truth_scoring:'+case), 'Stage order before scoring')
        sparse = [once('sparse_'+arm+'_predictions:'+case) for arm in NEW_ARMS[:3]]
        require(once('held_simulator_decode_once:'+case) < sparse[0] < sparse[1] < sparse[2]
                < once('persist_all_source_law_predictions:'+case) < baseline_index, 'Named source-law stage accounting')
    lease = json_file(run/'actual_release_lease.json'); start = json_file(run/'invocation_started.json')
    require(lease['one_invocation'] is True and lease['retry_allowed'] is False
            and lease['release'] == result['release_identity'] and start['retry_allowed'] is False
            and start['nonce'] == lease['nonce'] and start['config_sha256'] == result['release_identity']['config_sha256'], 'One consumed new lease')
    require(result['cached_control_pins'] == config['baseline'] and tuple(result['new_arms']) == NEW_ARMS
            and result['raw_unclipped_RB'] is True and result['raw_direct_preserved_with_separate_range_control'] is True, 'Unclipped/output metadata')
    return barrier


def verify_models(root, run, config, result, residuals):
    """Metadata and byte ancestry only. No model arrays or model predictions."""
    fit_sources = {config['cases'][c]['source_group'] for c in FIT_CASES}
    held = {config['cases'][c]['source_group'] for c in EVAL_CASES}
    saved = {}; schemas = {}
    def input_id(case, kind, material):
        return 'actual_scientific:'+case+':'+kind+':'+sha256(encoded(material)).hexdigest()
    ancestry_expected = set()
    h_ids = {}
    for case in FIT_CASES:
        spec = config['cases'][case]
        h_ids[case] = input_id(case, 'H+C', {k:spec[k] for k in ('features','selection')})
        ancestry_expected.add((h_ids[case], spec['source_group'], 'fitting', 'h_only'))
        ancestry_expected.add((input_id(case, 'counts', {k:spec[k] for k in ('counts','coverage')}),
                               spec['source_group'], 'fitting', 'training_truth'))
    fit_plans = {c:json_file(run/'plans'/(c+'_case_plan.json')) for c in FIT_CASES}
    expected_fit = {r['query_id']:r for p in fit_plans.values() for r in p['records']}
    for name in MODELS[1:]:
        path = run/'models'/name/('scaler.json' if name == 'feature_scaler' else 'model.json')
        record = json_file(path); value = dict(record); mh = value.pop('metadata_hash')
        require(mh == sha256(encoded(value)).hexdigest(), 'Model metadata hash '+name)
        require(record['identity'] == result['frozen_model_identities'][name], 'Recorded frozen model identity '+name)
        body = record.get('metadata', record)
        require(set(body['allowed_fit_sources']) == fit_sources and set(body['held_sources']) == held
                and body['evidence_kind'] == 'scientific', 'Training-only model boundary '+name)
        ancestry = body['input_ancestry']
        require(ancestry and all(a['source_group'] in fit_sources and a['role'] == 'fitting' for a in ancestry)
                and {a['modality'] for a in ancestry} == {'h_only', 'training_truth'}, 'Model input ancestry '+name)
        require({(a['input_id'],a['source_group'],a['role'],a['modality']) for a in ancestry} == ancestry_expected,
                'Exact operational input model ancestry '+name)
        require(len(body['fitting_records']) == 67 and {r['source_group'] for r in body['fitting_records']} == fit_sources, 'Original fit ROI mass '+name)
        require(all(r['roi_id'].split(':', 1)[0] in FIT_CASES for r in body['fitting_records']), 'Held fitting ROI forbidden')
        require({r['roi_id'] for r in body['fitting_records']} == set(expected_fit), 'Complete exact fitting ROI identities')
        source_counts = Counter(r['source_group'] for r in body['fitting_records'])
        for r in body['fitting_records']:
            planrow = expected_fit[r['roi_id']]
            require(r['geometry_fingerprint'] == planrow['geometry_fingerprint']
                    and r['H_identity'] == planrow['H_identity'], 'Training geometry/H ancestry')
            weightkey = 'original_ROI_weight' if name == 'adaptive_direct' else 'original_risk_weight'
            residuals.close('fitting_original_ROI_source_weight', r[weightkey], 1/(3*source_counts[r['source_group']]), atol=1e-13)
        source_path = 'src/virtualst/method_construction_20261016/query_adaptive_v002/'+('features' if name == 'feature_scaler' else 'direct' if name == 'adaptive_direct' else 'learning')+'.py'
        source_pin = next(s for s in config['source_pins'] if s['path'] == source_path)
        require(body['implementation_sha256'] == source_pin['sha256'], 'Exact model source ancestry')
        arraypath = path.with_name('scaler.npz' if name == 'feature_scaler' else 'arrays.npz' if name == 'adaptive_direct' else 'theta.npz')
        require(digest(arraypath) == record['arrays_sha256'], 'Saved model array byte ancestry')
        if name.startswith('moment_'):
            require(record['identity'] == sha256(encoded({k:v for k,v in record.items()
                    if k not in ('metadata_hash','identity','arrays_sha256')})).hexdigest(), 'Moment metadata content identity')
            require(record['scaler_identity'] == result['frozen_model_identities']['feature_scaler']
                    and record['no_rna'] == (name == 'moment_no_rna'), 'Moment same-scaler/noRNA binding')
            info = body['fit_info']; require(info['status'] in ('CONVERGED', 'ZERO_CONTRAST_MODEL', 'MAX_STEPS_UNRESOLVED', 'TIME_CAP_UNRESOLVED', 'BACKTRACKING_EXHAUSTED_UNRESOLVED'), 'Preserve explicit unresolved status')
            residuals.close('relative_gap', info['relative_gap'], info['gap_bound']/max(1., abs(info['loss'])))
            saved[name] = {'metadata': body, 'cost': dict(fitting_objects=1, learned_components=2,
                accepted_projected_steps=info['accepted_steps'], objective_gradient_evaluations=info['objective_gradient_evaluations'], closed_form_solves=0)}
        elif name == 'feature_scaler':
            require(record['identity'] == sha256(encoded({k:v for k,v in record.items()
                    if k not in ('metadata_hash','identity','arrays_sha256')})).hexdigest(), 'Scaler metadata content identity')
            saved[name] = {'metadata': body, 'cost': dict(fitting_objects=1, learned_components=2, optimizer_updates=0, closed_form_solves=0)}
        else:
            require(body['policy_identities'] == [result['frozen_model_identities']['moment_adaptive']]
                    and body['lambda'] == 1., 'Direct adaptive-policy/ridge binding')
            saved[name] = {'metadata': body, 'cost': body['cost']}
        schemas[name] = record.get('feature_schema', body.get('feature_schema'))
    projection = json_file(run/'models/projection.json')
    inherited = json_file(contained(root, config['projection']['metadata']['path']))
    require(projection['identity'] == config['projection']['expected_identity'] == result['frozen_model_identities']['projection']
            and projection['projection'] == inherited['projection']
            and projection['projection']['n_components'] == 8
            and set(projection['projection']['fit_case_ids']) == set(FIT_CASES)
            and projection['projection']['ancestry']['H_inputs'] == ','.join(h_ids[c] for c in FIT_CASES)
            and all(row.startswith(case+':') for row,case in zip(projection['projection']['fit_row_ids'],projection['projection']['fit_case_ids'])), 'Inherited PCA8 train-only ancestry')
    costs = result['costs']; fits = costs['fitting_objects']
    require(len({f['fit_object'] for f in fits}) == len(fits) and {f['fit_object'] for f in fits} == set(saved), 'Returned model fits charged exactly once')
    components = steps = pg = gradients = solves = 0
    for fit in fits:
        detail = fit['detail']; expected = saved[fit['fit_object']]['cost']
        require(fit['objects'] == detail['fitting_objects'] == expected['fitting_objects'], 'Fit object metadata accounting')
        for key in expected:
            if key in ('fitting_objects', 'learned_components', 'accepted_projected_steps', 'objective_gradient_evaluations', 'closed_form_solves', 'optimizer_updates'):
                # scaler uses learned_transform_components in its runtime receipt.
                got = detail.get('learned_components', detail.get('learned_transform_components')) if key == 'learned_components' else detail.get(key)
                require(got == expected[key], 'Fit detailed work differs from returned model '+key)
        components += detail.get('learned_components', detail.get('learned_transform_components', 1))
        steps += detail.get('accepted_projected_steps', detail.get('optimizer_updates', 0))
        pg += detail.get('accepted_projected_steps', 0); gradients += detail.get('objective_gradient_evaluations', 0)
        solves += detail.get('closed_form_solves', detail.get('closed_solves', 0))
    require(costs['fit_object_count'] == costs['scientific_fit_count'] == costs['genuine_scientific_fitting_objects'] == len(fits)
            and costs['learned_component_count'] == components and costs['optimizer_updates'] == costs['scientific_optimizer_updates'] == steps
            and costs['projected_gradient_accepted_steps'] == pg and costs['objective_gradient_evaluations'] == gradients
            and costs['closed_solves'] == solves and costs['scientific_calls'] == 1
            and costs['inherited_projection_fitting_objects'] == 2, 'Dynamic scientific ledger')
    old = costs['cached_controls']
    require(old['new_fits'] == old['new_optimizer_steps'] == 0 and old['historical_scientific_invocations'] == 9
            and old['historical_fitting_objects'] == 47, 'Separate frozen historical ledger')
    require(all(costs[k] == 0 for k in ('new_AdamW_updates', 'new_mean_Armijo_steps', 'new_training_FW_iterations', 'new_deployment_FW_iterations')), 'No hidden legacy optimizer work')
    return dict(new_scientific_calls=1, cumulative_scientific_calls=10, new_fitting_objects=len(fits),
                cumulative_fitting_objects=47+len(fits), learned_components=components, projected_gradient_steps=pg,
                objective_gradient_evaluations=gradients, closed_solves=solves, inherited_PCA_objects_separate=2,
                moment_statuses={k:v['metadata']['fit_info'] for k,v in saved.items() if k.startswith('moment_')},
                original_costs=costs)


def cached_baseline(root, config, coverage, residuals):
    """Use pinned old ROI scalar risks only; never reopen old arrays/raw/fits."""
    specs = config['baseline']; records = {k:json_file(verify_pin(root, specs[k])) for k in ('config', 'result', 'independent_check', 'summary')}
    old, check, summary = records['result'], records['independent_check'], records['summary']
    require(old['status'] == 'JOINT_ACTUAL_COMPLETE' and old['scientific_evidence'] is True
            and old['execution_kind'] == 'actual_scientific' and old['release_identity']['config_sha256'] == BASELINE_SHA,
            'Frozen old completed result attestation')
    require(check['status'] == 'INDEPENDENT_JOINT_CHECK_PASSED' and check['scientific_evidence'] is True
            and check.get('config_sha256', check.get('configuration_sha256')) == BASELINE_SHA, 'Frozen independent old attestation')
    require(summary['schema'] == 'virtualst.query_joint_design.actual_summary.v1'
            and summary['status'] == 'COMPLETE_INDEPENDENTLY_VERIFIED' and summary['scientific_evidence'] is True
            and summary['actual_config']['sha256'] == BASELINE_SHA
            and summary['source_result']['sha256'] == specs['result']['sha256']
            and summary['independent_check']['sha256'] == specs['independent_check']['sha256']
            and summary['fixed_object_expansion'] == 'STOP_FIXED_OBJECT_EXPANSION_BY_PROSPECTIVE_SCREEN', 'Exact preserved old failure/summary')
    if 'result_sha256' in check:
        require(check['result_sha256'] == specs['result']['sha256'], 'Old check result pin')
    for key in ('genes', 'programs', 'query', 'cases', 'projection'):
        require(records['config'][key] == config[key], 'Exact target/input/PCA bank versus cached control '+key)
    for c in ALL_CASES:
        for key in ('case_id', 'source_group', 'query_ids', 'eligible', 'n_occupied', 'n_eligible'):
            require(old['coverage'][c][key] == coverage[c][key], 'Original cached ROI bank '+c)
    rows = {(r['case_id'], r['query_id']):r for r in old['ROI_diagnostics']}
    require(len(rows) == len(old['ROI_diagnostics']) == 189
            and set(rows) == {(c,q) for c in EVAL_CASES for q, flag in zip(coverage[c]['query_ids'], coverage[c]['eligible']) if flag}, 'All189old ROI risks')
    for r in rows.values():
        require(set(r['arms']) == set(OLD_ARMS), 'All eight cached controls')
    for arm in OLD_ARMS:
        for c in EVAL_CASES:
            mean = math.fsum(r['arms'][arm]['design_expected_mse'] for (case,_),r in rows.items() if case == c)/sum(case == c for case,_ in rows)
            residuals.close('cached_old_source', mean, old['source_risks'][c][arm])
            for attestation in (check, summary):
                residuals.close('cached_attested_source', attestation['source_risks'][c][arm], mean)
                residuals.close('cached_attested_primary', attestation['primary_source_equal_design_MSE'][arm], old['primary_source_equal_design_MSE'][arm])
    return rows


def verify_journal(path, entries, arrays, plans, residuals):
    """Streaming recorded observation order/q provenance; no learner reconstruction."""
    import numpy as np
    expected = ((record, pop, law, j, arm) for arm in NEW_ARMS[:3]
                for record,pop,law in entries for j in range(len(pop['states'])))
    seen_acquisitions = set(); pilot_seen = defaultdict(set); lines = 0; expanded = 0
    with gzip.open(path, 'rb') as stream:
        for record, pop, laws, ordinal, arm in expected:
            raw = stream.readline(1024**2+1); expanded += len(raw); lines += 1
            require(raw and len(raw) <= 1024**2 and expanded <= 4*1024**3, 'Journal missing/expanded cap')
            row = json.loads(raw); idx = NEW_ARMS.index(arm); law = laws[idx]
            require(row['query_id'] == record['query_id'] and row['S_ordinal'] == ordinal and row['arm'] == arm
                    and row['unique_endpoint_count'] == pop['B'] and row['acquisition_identity'] not in seen_acquisitions,
                    'Every fresh hypothetical acquisition journalled once')
            require(row['probability_used_for_risk'] == 'actual final-S probability, not replay history probability', 'Recorded actual law rather than replay weighting')
            seen_acquisitions.add(row['acquisition_identity'])
            policy = (plans['adaptive_state_identity'], plans['no_rna_state_identity'],
                      next(p for p in plans['allowed_policy_identities'] if p not in (plans['adaptive_state_identity'], plans['no_rna_state_identity'])))[idx]
            require(row['policy_identity'] == policy and row['mode'] == ('random_acquisition' if pop['census'] else 'exact_history_replay'), 'Sealed policy/replay mode')
            events = row['events']; require([e['index'] for e in events] == list(range(len(events))), 'Acquisition event sequence')
            require(events[0]['event'] == 'FROZEN_POLICY_AND_H_BOUND' and events[0]['prepared_identity'] == record['prepared_identity']
                    and events[0]['policy_identity'] == policy and events[-1]['event'] == 'FINAL_RB_RECONSTRUCTED', 'Frozen acquisition context')
            requests = [e for e in events if e['event'] == 'REQUEST_ISSUED']; observed = [e for e in events if e['event'] == 'REQUEST_OBSERVED']
            require(len(requests) == len(observed), 'Request/observation pairing')
            ids = []; requestids = set()
            for request, observation in zip(requests, observed):
                require(request['index']+1 == observation['index'] and request['endpoint_ids'] == observation['endpoint_ids']
                        and request['stage'] == observation['stage'] and request['request_identity'] not in requestids,
                        'Fresh issued request before observation')
                requestids.add(request['request_identity']); ids += request['endpoint_ids']
                require(observation['unique_endpoint_count'] == len(ids), 'Recorded cumulative unique endpoint counter')
            state = pop['states'][ordinal]
            require(len(ids) == len(set(ids)) == pop['B'] and frozenset(ids) == frozenset(state), 'Exactly B distinct active observations')
            final = [e for e in events if e['event'] == 'FINAL_OBSERVATION_SEALED']
            require(len(final) == 1 and tuple(final[0]['endpoint_ids']) == tuple(sorted(state))
                    and final[0]['request_identity'] == row['final_request_identity']
                    and final[0]['index'] > max(e['index'] for e in observed), 'Final typed receipt/order')
            residuals.close('journal_final_probability', events[-1]['final_set_probability'], law['p'][ordinal], atol=2e-12)
            histories = row['compatible_histories']; expectedhist = law['histories'][ordinal]
            require(len(histories) == len(expectedhist), 'Compatible history completeness')
            for got, wanted in zip(histories, expectedhist):
                require(got['pilot_index'] == wanted['pilot_index'] and got['second_index'] == wanted['second_index'], 'Ordered compatible history')
                for key in ('padding_probability', 'probability', 'conditional_probability', 'parent_value'):
                    residuals.close('journal_history_'+key, got[key], wanted[key])
            frozen = [e for e in events if e['event'] == 'CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA']
            if pop['census']:
                require(not frozen and not row['conditional_scores'] and requests[0]['stage'] == 'census', 'Census does not call policy')
                residuals.close('census_history_probability', row['replayed_history_probability'], 1.)
                continue
            induced = pop['induced'][ordinal]; N = len(pop['edges'])
            require(set(map(int, row['conditional_scores'])) == set(induced), 'Every induced pilot fresh score provenance')
            q = np.full((N, N), 1/(N-1)); np.fill_diagonal(q, 0)
            if idx < 2:
                q = arrays['ROI'+str(record['index'])+('_adaptive_q_by_pilot' if idx == 0 else '_no_rna_q_by_pilot')]
            for pilot, scores in row['conditional_scores'].items():
                pilot = int(pilot); fromscores = q_from_scores(scores, pilot)
                residuals.close('recorded_score_to_q', fromscores, q[pilot], atol=2e-13, rtol=2e-12)
                pilot_seen[(record['index'], arm)].add(pilot)
            require(len(frozen) == 1 and requests[0]['stage'] == 'pilot'
                    and requests[0]['endpoint_ids'] == list(pop['edges'][induced[0]])
                    and observed[0]['index'] < frozen[0]['index']
                    and all(r['index'] > frozen[0]['index'] for r in requests[1:]), 'Pilot -> q freeze -> second/padding order')
            pilot = frozen[0]['pilot_index']; residuals.close('frozen_selected_pilot_q', frozen[0]['q'], q[pilot], atol=2e-13, rtol=2e-12)
            require(pilot == induced[0], 'Geometry-only replay pilot')
            second = induced[1]; union = set(pop['edges'][pilot]) | set(pop['edges'][second])
            g = 1/(len(pop['active'])-3) if len(union) == 3 else 1.
            residuals.close('replayed_history_probability', row['replayed_history_probability'], q[pilot, second]*g/N, atol=2e-13)
        require(not stream.read(1), 'Surplus acquisition journal rows')
    for record, pop, _ in entries:
        if not pop['census']:
            for arm in NEW_ARMS[:3]:
                require(pilot_seen[(record['index'], arm)] == set(range(len(pop['edges']))), 'All N pilots represented across final S')
    return dict(rows=lines, uncompressed_bytes=expanded, fresh_acquisitions=len(seen_acquisitions))


def verify_completed(root, expected_sha, process, result):
    """Only main calls after completion_gate; helpers are independently fixture-testable."""
    import numpy as np
    config, pins = verify_configuration(root, expected_sha, result); run = root/RUN_PATH
    residuals = Residuals(); verify_workflow(root, config, result)
    costs = verify_models(root, run, config, result, residuals)
    coverage = result['coverage']; require(set(coverage) == set(ALL_CASES), 'Complete coverage ledger')
    plans = {}; banks = {}
    for case in ALL_CASES:
        spec = config['cases'][case]; plan = json_file(run/'plans'/(case+'_case_plan.json')); plans[case] = plan
        bank = selection_bank(contained(root, spec['selection']['path']), spec['features']['n_support'], case, spec['coverage']); banks[case] = bank
        ledger = coverage[case]
        require(ledger['query_ids'] == [r['query_id'] for r in bank]
                and ledger['eligible'] == [r['eligible'] for r in bank] and ledger['reasons'] == [r['reason'] for r in bank]
                and ledger['n_occupied'] == len(bank) and ledger['n_eligible'] == sum(r['eligible'] for r in bank), 'Independent native coverage '+case)
        require(plan['coverage'] == ledger and plan['case_id'] == case and plan['source_group'] == spec['source_group']
                and [r['index'] for r in plan['records']] == [i for i,r in enumerate(bank) if r['eligible']]
                and plan['allowed_prepared_context_identities'] == sorted(r['prepared_identity'] for r in plan['records'])
                and len(plan['allowed_policy_identities']) == len(set(plan['allowed_policy_identities'])) == 3, 'Case plan exact original contexts')
        require(plan['adaptive_state_identity'] == result['frozen_model_identities']['moment_adaptive']
                and plan['no_rna_state_identity'] == result['frozen_model_identities']['moment_no_rna']
                and plan['direct_state_identity'] == result['frozen_model_identities']['adaptive_direct'], 'Frozen plan policies')
    require(sum(len(v) for v in banks.values()) == 304 and sum(coverage[c]['n_eligible'] for c in FIT_CASES) == 67
            and sum(coverage[c]['n_eligible'] for c in EVAL_CASES) == 189 and coverage['A1']['n_eligible'] == 0, 'Original304/67/189/A1')
    cached = cached_baseline(root, config, coverage, residuals)
    diagnostics = {(r['case_id'], r['query_id']):r for r in result['ROI_diagnostics']}
    require(len(diagnostics) == len(result['ROI_diagnostics']) == 189 and set(diagnostics) == set(cached), 'Exactly189new matched diagnostics')
    checked, source_risks, journals = [], {}, {}
    for case in ALL_CASES:
        if case not in EVAL_CASES:
            # Fitting field arrays are read only for geometry; no fitting RNA/model arrays.
            for record in plans[case]['records']:
                field = numeric_archive(verify_pin(run, record['field']), ('H','support_ids','native_grid_xy','edges','final_endpoint_sets'))
                pop = native_population(tuple(map(str, field['support_ids'])))
                require(set(pop['ids']) == set(banks[case][record['index']]['ids'])
                        and np.array_equal(field['native_grid_xy'], pop['xy'])
                        and tuple(map(tuple, field['final_endpoint_sets'].tolist())) == pop['states'], 'Fitting geometry native support')
            continue
        counts = read_six_gene_counts(contained(root, config['cases'][case]['counts']['path']), config['cases'][case]['counts'], config['cases'][case]['coverage']['support_ids'])
        receipt = json_file(run/'predictions'/(case+'_predictions.json')); plan = plans[case]
        require(receipt['status'] == PREDICTION_STATUS and receipt['case_id'] == case
                and receipt['source_group'] == config['cases'][case]['source_group']
                and receipt['allowed_prepared_context_identities'] == plan['allowed_prepared_context_identities']
                and receipt['allowed_policy_identities'] == plan['allowed_policy_identities']
                and receipt['predictions']['path'] == 'predictions/'+case+'.npz'
                and receipt['acquisition_journal']['path'] == 'predictions/'+case+'_acquisitions.jsonl.gz'
                and receipt['rng_before'] == receipt['rng_after'], 'Prediction receipt/context/law/RNG binding')
        arrays = numeric_archive(verify_pin(run, receipt['predictions'])); require(sorted(arrays) == receipt['arrays'], 'Prediction array manifest')
        expected_keys = set(); entries = []; case_risks = {a:[] for a in ARMS}
        for record in plan['records']:
            prefix = 'ROI'+str(record['index'])+'_'; row = diagnostics[(case, record['query_id'])]; old = cached[(case, record['query_id'])]
            suffixes = list(NEW_ARMS)+[a+'_actual_p' for a in NEW_ARMS]+['final_endpoint_ids','final_counts','native_edge_ids','adaptive_q_by_pilot','no_rna_q_by_pilot','adaptive_coefficients','parent_mean','parent_second','parent_negative_conditional_mass','q_movement_L1','maximum_identity_residual']
            expected_keys.update(prefix+s for s in suffixes)
            field = numeric_archive(verify_pin(run, record['field']), ('H','support_ids','native_grid_xy','edges','final_endpoint_sets'))
            pop = native_population(tuple(map(str, field['support_ids'])))
            require(set(pop['ids']) == set(banks[case][record['index']]['ids'])
                    and np.array_equal(field['native_grid_xy'], pop['xy']) and field['H'].shape == (len(pop['ids']),8), 'Held original geometry/H shape')
            position = {v:i for i,v in enumerate(pop['ids'])}
            require(np.array_equal(field['edges'], [(position[a],position[b]) for a,b in pop['edges']])
                    and tuple(map(tuple, field['final_endpoint_sets'].tolist())) == pop['states']
                    and tuple(map(tuple, arrays[prefix+'final_endpoint_ids'].tolist())) == pop['states']
                    and tuple(map(tuple, arrays[prefix+'native_edge_ids'].tolist())) == pop['edges'], 'Original native edge/final-S order')
            require(record['n_edges'] == len(pop['edges']) and record['support_budget'] == pop['B']
                    and record['is_census'] == pop['census'] and record['n_final_sets'] == len(pop['states']), 'Plan dimensions/census')
            truth = edge_truth(pop, counts); target = float(math.fsum(truth)/len(truth))
            for compared in (row, old):
                require(compared['case_id'] == case and compared['query_id'] == record['query_id']
                        and compared['n_edges'] == len(truth)
                        and compared['endpoint_budget'] == pop['B'], 'Same case/query/N/B cached target')
                residuals.close('native_target', compared['target'], target, atol=2e-12, rtol=2e-12)
            # Frozen ninth-run ROI rows have no per-row source_group. Its byte-
            # pinned coverage/case mapping was checked in cached_baseline above.
            require(row['source_group'] == plan['source_group']
                    == config['cases'][case]['source_group'] == coverage[case]['source_group'],
                    'Exact current and inherited case-level source binding')
            # The archive's S enumeration is native-slot ordered, while the
            # broker seals the final six-count rows in sorted native ID order.
            raw_final = np.asarray([[counts[v] for v in sorted(s)] for s in pop['states']])
            require(np.array_equal(arrays[prefix+'final_counts'], raw_final), 'Exactly observed original six-gene rows')
            q_a, q_n = arrays[prefix+'adaptive_q_by_pilot'], arrays[prefix+'no_rna_q_by_pilot']; N = len(truth)
            if pop['census']:
                require(q_a.shape == q_n.shape == (N,N) and not q_a.any() and not q_n.any(), 'Census q is unused zero audit')
            q_u = np.full((N,N), 1/(N-1)) if N > 1 else np.zeros((1,1)); np.fill_diagonal(q_u,0)
            laws = [reconstruct_law(pop,q,truth) for q in (q_a,q_n,q_u)]; a = laws[0]
            for arm, law in zip(NEW_ARMS[:3], laws):
                residuals.close(arm+'_prediction', arrays[prefix+arm], law['values'])
                residuals.close(arm+'_actual_p', arrays[prefix+arm+'_actual_p'], law['p'], atol=2e-12)
                residuals.close(arm+'_exact_mean', float(law['p']@law['values']), target)
            residuals.close('adaptive_coefficients', arrays[prefix+'adaptive_coefficients'], a['a'], atol=2e-12)
            for suffix,key in (('parent_mean','mean'),('parent_second','second'),('parent_negative_conditional_mass','negative')):
                residuals.close(suffix, arrays[prefix+suffix], a[key])
            residuals.close('parent_RB_conditional_mean', a['mean'], a['values'])
            movement = np.asarray([[sum(np.abs(q_a[i]-q_n[i]).sum() for i in induced), sum(np.abs(q_a[i]-q_u[i]).sum() for i in induced)] for induced in pop['induced']]) if not pop['census'] else np.zeros((1,2))
            residuals.close('q_movement', arrays[prefix+'q_movement_L1'], movement)
            raw = arrays[prefix+'adaptive_direct_raw']; ranged = arrays[prefix+'adaptive_direct_range']
            wantedrange = np.asarray([min(max(float(v),min(truth[list(induced)])),max(truth[list(induced)])) for v,induced in zip(raw,pop['induced'])])
            residuals.close('range_projection_preserves_raw', ranged, wantedrange)
            for arm in NEW_ARMS[3:]:
                residuals.close('direct_uses_adaptive_p', arrays[prefix+arm+'_actual_p'], a['p'], atol=2e-12)
            if pop['census']:
                residuals.close('direct_census_known_T', raw, [target]); residuals.close('range_census_known_T', ranged, [target])
            require(set(row['arms']) == set(ARMS), 'Every13arm retained')
            for arm in NEW_ARMS:
                risk = risk_statistics(arrays[prefix+arm], arrays[prefix+arm+'_actual_p'], target)
                for key,value in risk.items():
                    residuals.close(arm+'_'+key, row['arms'][arm][key], value)
                case_risks[arm].append(risk['design_expected_mse'])
            for arm in OLD_ARMS:
                for key in ('design_expected_mse','design_bias','design_variance'):
                    require(math.isfinite(old['arms'][arm][key]), 'Finite cached scalar risk')
                    residuals.close('preserved_old_'+key, row['arms'][arm][key], old['arms'][arm][key])
                case_risks[arm].append(old['arms'][arm]['design_expected_mse'])
            for key in ('design_expected_mse','design_bias','design_variance'):
                residuals.close('uniform_is_frozen_padded_molecular_'+key,
                                row['arms']['uniform_rb'][key],old['arms']['padded_molecular'][key])
            parent_mse = float(a['p']@(a['second']-2*target*a['mean']+target*target))
            rb_mse = risk_statistics(a['values'],a['p'],target)['design_expected_mse']
            require(parent_mse+2e-8*(1+parent_mse) >= rb_mse, 'Independent parent to RB variance reduction')
            parent = row['parent_RB']; residuals.close('parent_design_mse', parent['parent_expected_mse'], parent_mse)
            residuals.close('parent_negative_probability', parent['parent_negative_output_probability'], float(a['p']@a['negative']))
            residuals.close('RB_design_mse', parent['RB_expected_mse'], rb_mse)
            residuals.close('final_negative_probability', parent['final_negative_output_probability'], 0.)
            residuals.close('mean_pilot_movement', parent['mean_sum_induced_pilot_q_L1_vs_noRNA_uniform'], a['p']@movement)
            require(np.min(arrays[prefix+'maximum_identity_residual']) >= 0 and np.isfinite(arrays[prefix+'maximum_identity_residual']).all(), 'Finite residual diagnostics retained')
            entries.append((record,pop,laws)); checked.append(dict(case_id=case,query_id=record['query_id'],n_edges=N,endpoint_budget=pop['B'],census=pop['census'],target=target,arms=row['arms']))
        require(set(arrays) == expected_keys, 'Exact per-ROI prediction audit schema')
        journal_path = verify_pin(run, receipt['acquisition_journal']); journals[case] = verify_journal(journal_path, entries, arrays, plan, residuals)
        source_risks[case] = {arm:math.fsum(v)/len(v) for arm,v in case_risks.items()}
    primary = {arm:math.fsum(source_risks[c][arm] for c in EVAL_CASES)/4 for arm in ARMS}
    for c in EVAL_CASES:
        require(set(result['source_risks'][c]) == set(ARMS), 'Full source13arm risks')
        for arm in ARMS:
            residuals.close('source_uniform_original_ROI_risk', source_risks[c][arm], result['source_risks'][c][arm])
    require(set(result['primary_source_equal_design_MSE']) == set(ARMS), 'Full primary13arm risks')
    for arm in ARMS:
        residuals.close('equal_four_source_risk', primary[arm], result['primary_source_equal_design_MSE'][arm])
    screen = expansion_screen(primary, source_risks)
    require(result['screen']['definition'] == SCREEN and result['screen']['passes_each_of_twelve'] == screen['passes_each_of_twelve'], 'Prospective each12 operational decision')
    for arm in ARMS[1:]:
        got, wanted = result['screen']['comparisons'][arm], screen['comparisons'][arm]
        for key in ('passes','strictly_lower_all_four_sources'):
            require(got[key] == wanted[key], 'Prospective strict source comparison')
        for key in ('absolute_mse_reduction','relative_mse_reduction'):
            if wanted[key] is None:
                require(got[key] is None, 'Zero comparator has no positive relative gain')
            else:
                residuals.close('screen_'+key, got[key], wanted[key])
    return dict(schema='virtualst.query_adaptive.independent_check.v2', status='INDEPENDENT_ADAPTIVE_CHECK_PASSED',
        scientific_evidence=True, config_sha256=expected_sha, result_sha256=digest(run/'result.json'),
        process_receipt_sha256=digest(root/PROCESS_PATH), checked_at_utc=datetime.now(timezone.utc).isoformat(),
        pins=pins, original_ROI_bank=dict(total=304,fitting=67,adaptive_evaluation=189,A1='unavailable_CD3E'),
        source_risks=source_risks, primary_source_equal_design_MSE=primary, screen=screen,
        ROI_diagnostics=checked, journal_audits=journals, residuals=residuals.records, costs=costs,
        checker_added_scientific_calls=0, checker_added_fits=0,
        limitations=['Recorded byte pins, AST closure, source and ancestry checks establish the saved workflow only; no adversarial filesystem guarantee.',
            'No independent scientific re-fit, full260-feature policy reconstruction, direct compiler replay, reoptimization, or proof of policy Bayes optimality.',
            'Saved direct predictions are risk-checked under actual adaptive probabilities; their model mapping is not independently rederived.',
            'Uniform_rb and frozen padded_molecular are duplicate algorithmic controls at Bmin4: two uniform distinct edges, active uniform padding and final-S RB.',
            'All8sources remain adaptive; patient aliases, QC and encoder pretraining unknown; native source rows are not independent patients.',
            'Prospective operational20percent/strictALL4 screen is not a statistical, clinical, causal, priority, untouched-confirmation or physical-turnaround claim.',
            'All mixed/adverse risks, raw direct values, parent negatives, unresolved optimizer states and full recorded costs retained.'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-sha', required=True)
    args = parser.parse_args(argv)
    try:
        process, result = completion_gate(REPOSITORY, args.config_sha)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps(dict(status='VERIFICATION_NOT_STARTED', reason=str(error)), allow_nan=False))
        return 2
    # Exactly one new output; failed gate never creates directories or files.
    target = REPOSITORY/CHECK_PATH
    if target.exists():
        print(json.dumps(dict(status='VERIFICATION_NOT_STARTED', reason='Independent check output exists; no overwrite')))
        return 2
    try:
        report = verify_completed(REPOSITORY, args.config_sha, process, result)
        with target.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    except Exception as error:
        print(json.dumps(dict(status='INDEPENDENT_ADAPTIVE_CHECK_FAILED', error_type=type(error).__name__, reason=str(error)), allow_nan=False))
        return 1
    print(json.dumps(dict(status=report['status'], output=CHECK_PATH, checker_added_scientific_calls=0, checker_added_fits=0)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
