"""Independent, post-completion arrangement arithmetic; no virtualst imports.

Importing this file uses the standard library only.  The terminal/config/result
gate precedes numerical imports and every source-input payload read.  Invented
mode is an explicitly bounded non-scientific integration test, never a release.
Saved model identities/provenance are checked; model fitting is never replayed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import struct
import sys
from time import perf_counter, process_time
import traceback
import zipfile

CASES = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
FIT = ('B1', 'C1', 'D1')
HELD = ('E1', 'F1', 'G2', 'H1')
GENES = ('CXCL9', 'CXCL10', 'CD3D', 'CD3E', 'CD8A', 'CD8B')
PAIRS = tuple(combinations(range(6), 2))
ARMS = ('field', 'mean_only', 'direct_pair', 'ppml_mean')
SOURCES = dict(zip(CASES, ('HER2ST_2021_A', 'HER2ST_2021_B', 'HER2ST_2021_C',
    'HER2ST_2021_D', 'STNET_HER2ST_BC23567', 'STNET_HER2ST_BC23810',
    'STNET_HER2ST_BC23903', 'STNET_HER2ST_BC24044')))
ADAPTER_WORK = Path('work/method_construction_20261016/h_only_arrangement_adapter_v001')
CHECK_WORK = Path('work/research_hub_20261016/h_only_arrangement_verifier_v001')
ORIGINAL_SHA = '7e986ed778d765e681e7f0a15c4c81087c5fc84ad5c1b13aeca7c203a2da97f5'
PROTOCOL_SHA = '2db82fa8fcfce8fc825ca863aeb2643c756228d54371ac22eb2d09cd59c8cbeb'
CAP = 128 * 1024 ** 2


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value, *, newline=False, ensure_ascii=True):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       allow_nan=False, ensure_ascii=ensure_ascii) + ('\n' if newline else '')).encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def release_digest(value):
    """Release/card canonical JSON deliberately includes its one final LF."""
    return sha256(encoded(value, newline=True, ensure_ascii=False)).hexdigest()


def json_file(path, cap=8 * 1024 ** 2):
    path = Path(path)
    require(path.is_file() and 0 < path.stat().st_size <= cap, 'Bounded JSON required: ' + str(path))
    blob = path.read_bytes()
    require(len(blob) <= cap, 'JSON grew past bound')
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, 'Duplicate JSON key: ' + k)
            out[k] = v
        return out
    return json.loads(blob.decode('utf-8-sig'), object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + x)))


def safe_path(root, relative):
    root = Path(root).absolute()
    require(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
            'Canonical relative POSIX path required')
    rel = PurePosixPath(relative)
    require(not rel.is_absolute() and rel.as_posix() == relative
            and all(p not in ('.', '..') for p in rel.parts), 'Path escape/noncanonical path')
    path = root.joinpath(*rel.parts)
    current = root
    for piece in (None,) + rel.parts:
        if piece is not None:
            current /= piece
        if current.exists() or current.is_symlink():
            info = current.lstat()
            require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                    'Links/reparse paths forbidden')
    require(path.resolve().is_relative_to(root.resolve()), 'Resolved path escapes root')
    return path


def pin_file(path, root):
    path = Path(path)
    return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
            'sha256': sha256(path.read_bytes()).hexdigest()}


def verify_pin(root, pin, cap=CAP):
    path = safe_path(root, pin['path'])
    require(type(pin['bytes']) is int and 0 < pin['bytes'] <= cap
            and path.is_file() and path.stat().st_size == pin['bytes'], 'Pinned byte size/type/cap: ' + str(path))
    h = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 ** 2):
            h.update(chunk)
    require(h.hexdigest() == pin['sha256'], 'Pinned SHA differs: ' + str(path))
    return path


def source_closure(repo):
    """Resolve local imports from AST text without executing any source module."""
    prefix = 'virtualst.method_construction_20261016.h_only_arrangement_adapter_v001'
    folder = repo / 'src' / prefix.replace('.', '/')
    pending = [prefix + ('' if p.stem == '__init__' else '.' + p.stem) for p in folder.glob('*.py')]
    visited, paths = set(), set()
    def locate(module):
        base = repo / 'src' / module.replace('.', '/')
        if base.with_suffix('.py').is_file(): return base.with_suffix('.py')
        if (base / '__init__.py').is_file(): return base / '__init__.py'
        require(base.is_dir(), 'Unresolved local source module: ' + module)
        return None
    while pending:
        module = pending.pop()
        if module in visited: continue
        visited.add(module); path = locate(module)
        pending.extend('.'.join(module.split('.')[:i]) for i in range(1, len(module.split('.'))))
        if path is None: continue
        paths.add(path.relative_to(repo).as_posix())
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node, ast.Import):
                pending.extend(a.name for a in node.names if a.name == 'virtualst' or a.name.startswith('virtualst.'))
            elif isinstance(node, ast.ImportFrom):
                target = node.module or ''
                if node.level:
                    pieces = package.split('.')
                    require(node.level <= len(pieces), 'Relative source import escape')
                    target = '.'.join(pieces[:len(pieces)-node.level+1]) + ('.'+target if target else '')
                if target == 'virtualst' or target.startswith('virtualst.'):
                    pending.append(target)
                    parent = locate(target)
                    if parent is None or parent.name == '__init__.py':
                        for alias in node.names:
                            candidate = target + '.' + alias.name
                            base = repo / 'src' / candidate.replace('.', '/')
                            if base.with_suffix('.py').is_file() or (base / '__init__.py').is_file(): pending.append(candidate)
    return paths


def terminal_gate(repo, config_path, run, process_path, expected_sha, fixture_root=None):
    """Metadata only.  No input hashing, archive access or NumPy before return."""
    repo, run, config_path = Path(repo).resolve(), Path(run).resolve(), Path(config_path).resolve()
    require(len(expected_sha) == 64 and all(c in '0123456789abcdef' for c in expected_sha), 'Exact config SHA required')
    if fixture_root is not None:
        fixture_root = Path(fixture_root).resolve()
        work = (repo / ADAPTER_WORK).resolve()
        require(fixture_root != work and fixture_root.is_relative_to(work), 'Invented root must be a child of NEW adapter work')
        require(run != fixture_root and run.is_relative_to(fixture_root)
                and config_path.is_relative_to(fixture_root), 'Fixture config/run must remain inside declared invented root')
        safe_path(work, fixture_root.relative_to(work).as_posix())
    else:
        require(run != (repo / ADAPTER_WORK).resolve() and run.is_relative_to((repo / ADAPTER_WORK).resolve()), 'Actual run outside NEW adapter work')
        require(config_path.is_relative_to(repo), 'Actual config outside sole repository')
    process = json_file(process_path)
    require(type(process.get('exit_code')) is int and process['exit_code'] == 0,
            'Terminal process integer exit0 required; payload forbidden')
    require(process.get('config_sha256') == expected_sha and Path(process.get('output_dir', '')).resolve() == run,
            'Terminal process config/output binding differs; payload forbidden')
    config = json_file(config_path)
    require(sha256(config_path.read_bytes()).hexdigest() == expected_sha, 'Config exact bytes differ; payload forbidden')
    result = json_file(run / 'result.json')
    fixture = fixture_root is not None
    require(result.get('status') == 'COMPLETE' and result.get('scientific_evidence') is (not fixture),
            'Complete result/evidence gate failed; payload forbidden')
    kind = 'constructed_fixture' if fixture else 'actual_scientific'
    require(config.get('execution_kind') == result.get('execution_kind') == kind
            and result.get('config_sha256') == expected_sha, 'Execution/config result binding differs')
    root = fixture_root if fixture else repo
    require(safe_path(root, config['output_dir']).resolve() == run, 'Config output directory differs')
    # Bound EVERY data path before opening or hashing ANY numerical input.
    for case in CASES:
        for key in ('features', 'selection', 'counts'):
            spec = config['cases'][case][key]
            if spec is not None:
                path = safe_path(root, spec['path'])
                require(not path.is_relative_to(run), 'Data must not overlap output')
    if fixture:
        require(all(config.get(k) is None for k in ('protocol', 'resource_card', 'population_provenance')),
                'Invented mode cannot claim actual metadata release')
        require(result.get('bank_mode') == 'constructed_tiny_not_real_bank', 'Invented bank mislabeled')
    return {'repo': repo, 'root': root, 'run': run, 'config': config, 'result': result,
            'process': process, 'fixture': fixture, 'config_sha256': expected_sha}


def close(actual, expected, label='', atol=2e-10, rtol=2e-10):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), 'Mapping schema differs: ' + label)
        for k in expected:
            close(actual[k], expected[k], label + '.' + k, atol, rtol)
    elif isinstance(expected, (tuple, list)):
        require(isinstance(actual, (tuple, list)) and len(actual) == len(expected), 'Sequence differs: ' + label)
        for i, (a, e) in enumerate(zip(actual, expected)):
            close(a, e, label + '[' + str(i) + ']', atol, rtol)
    elif type(expected) is float:
        require(type(actual) in (int, float) and math.isfinite(actual)
                and math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol), 'Numeric mismatch: ' + label)
    else:
        require(type(actual) is type(expected) and actual == expected, 'Value/type mismatch: ' + label)


def array_hash(array):
    import numpy as np
    array = np.ascontiguousarray(array)
    return digest({'shape': array.shape, 'dtype': array.dtype.str, 'sha256': sha256(array.tobytes()).hexdigest()})


def archive_headers(path, names=None, cap=64 * 1024 ** 2):
    """Stdlib NPY header inspection; no model-weight decoding or allocation."""
    require(path.is_file() and 0 < path.stat().st_size <= cap, 'Archive stored allocation cap')
    out = {}
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        require(len(members) <= 32 and len({m.filename for m in members}) == len(members)
                and sum(m.file_size for m in members) <= cap, 'Archive expanded allocation cap')
        for m in members:
            require(m.filename.endswith('.npy') and '/' not in m.filename and not m.flag_bits & 1, 'Archive member name/encryption')
            with z.open(m) as stream:
                require(stream.read(6) == b'\x93NUMPY', 'NPY magic')
                version = tuple(stream.read(2)); require(version in ((1, 0), (2, 0)), 'NPY version')
                width = 2 if version == (1, 0) else 4
                n = int.from_bytes(stream.read(width), 'little'); require(0 < n <= 16384, 'NPY header cap')
                raw = stream.read(n); require(len(raw) == n, 'Truncated NPY header')
                header = ast.literal_eval(raw.decode('latin1'))
                require(set(header) == {'shape', 'fortran_order', 'descr'} and not header['fortran_order'], 'NPY schema/order')
                require(isinstance(header['shape'], tuple) and len(header['shape']) <= 3
                        and all(type(d) is int and 0 <= d <= 100000000 for d in header['shape']), 'NPY dimensions')
                desc = header['descr']; require(isinstance(desc, str) and len(desc) >= 3 and desc[1] in 'biufUS', 'No-pickle primitive dtype')
                itemsize = int(desc[2:]) * (4 if desc[1] == 'U' else 1)
                require(itemsize > 0 and math.prod(header['shape']) * itemsize + 8 + width + n == m.file_size,
                        'NPY allocation bound differs')
                out[m.filename[:-4]] = header
    if names is not None:
        require(set(out) == set(names), 'Archive member set differs')
    return out


def numeric_archive(path, names=None):
    archive_headers(path, names)
    import numpy as np
    with np.load(path, allow_pickle=False, max_header_size=16384) as z:
        out = {k: z[k] for k in z.files}
    require(all(a.dtype.kind in 'biufUS' and (a.dtype.kind not in 'biuf' or np.isfinite(a).all())
                for a in out.values()), 'Archive finite primitive arrays required')
    return out


def reconstruct_design(case, support_ids, xy, coverage):
    """Independent integer geometry and fixed all15 catalogue; no model/compiler."""
    import numpy as np
    ids = tuple(support_ids); xy = tuple(tuple(map(int, row)) for row in xy)
    require(len(set(ids)) == len(ids) == len(set(xy))
            and all(ident == f'{x}x{y}' for ident, (x, y) in zip(ids, xy)), 'Exact native ID/coordinate binding')
    lookup = {v: i for i, v in enumerate(xy)}
    edges = [(lookup[p], lookup[q]) for p in sorted(lookup)
             for q in ((p[0], p[1] + 1), (p[0] + 1, p[1])) if q in lookup]
    edges.sort(key=lambda ab: (xy[ab[0]], xy[ab[1]]))
    groups = defaultdict(list)
    for i, (x, y) in enumerate(xy):
        groups[(x // 4, y // 4)].append(i)
    rois, quartets, qids, weights = [], [], [], []
    missing = set(GENES) - set(coverage['gene_ids'])
    for tile, members in sorted(groups.items()):
        members = tuple(sorted(members, key=lambda i: xy[i])); selected = set(members)
        local = [e for e in edges if set(e) <= selected]
        required = {ids[i] for e in local for i in e}
        status = ('UNAVAILABLE_GENE_COVERAGE' if missing else 'EDGE_EMPTY' if not local
                  else 'UNAVAILABLE_COUNT_ROWS' if required - set(coverage['support_ids']) else 'AVAILABLE')
        indices = []
        if status == 'AVAILABLE':
            for i, j in local:
                for g, h in PAIRS:
                    indices.append(len(quartets)); quartets.append((i, j, g, h))
                    qids.append(digest({'schema': 'arrangement_quartet.v001', 'i': ids[i], 'j': ids[j], 'g': GENES[g], 'h': GENES[h]}))
        roi_id = f'{case}:tile:{tile[0]},{tile[1]}'
        edge_array = np.asarray(local, dtype=np.int64).reshape(-1, 2)
        identity = digest({'roi_id': roi_id, 'tile_key': tile, 'support_indices': members,
            'edges_hash': array_hash(edge_array), 'quartet_indices': indices, 'status': status})
        rois.append({'roi_id': roi_id, 'status': status, 'n_edges': len(local), 'n_declared_quartets': len(indices),
                     'indices': tuple(indices), 'identity': identity})
    available = [r for r in rois if r['status'] == 'AVAILABLE']
    weights = np.zeros(len(quartets), dtype=np.float64)
    ledger = []
    for r in available:
        for i in r['indices']:
            weights[i] += 1 / (len(available) * len(r['indices']))
        ledger.append({'roi_id': r['roi_id'], 'quartet_indices': r['indices'],
                       'n_declared_quartets': len(r['indices']), 'n_edges': r['n_edges']})
    cov = {'case_id': case, 'source_group': SOURCES[case], 'coverage_support_ids': coverage['support_ids'],
        'coverage_gene_ids': coverage['gene_ids'], 'n_occupied': len(rois), 'n_available': len(available),
        'status_counts': dict(Counter(r['status'] for r in rois)), 'n_declared_quartets': len(quartets),
        'n_available_edges': sum(r['n_edges'] for r in available), 'n_all_geometric_edges': sum(r['n_edges'] for r in rois),
        'tile_width': 4, 'tile_origin': (0, 0), 'gene_pairs': tuple(combinations(GENES, 2)),
        'weight_policy': 'exact_legacy_PREDECLARED_AVAILABLE_ROI_equal_then_original_declared_quartet_uniform',
        'unavailable_roi_mass': 'retained statuses; not part of the frozen available-bank denominator',
        'later_mask_policy': 'keep original quartet/weight; unknown term contributes0 without redistribution; incomplete evaluation blocks screen'}
    return {'case': case, 'ids': ids, 'xy': xy, 'edges': edges, 'rois': rois, 'quartets': quartets,
            'qids': qids, 'weights': weights, 'ledger': ledger, 'coverage': cov}


def image_and_design(ctx, case):
    import numpy as np
    spec = ctx['config']['cases'][case]; root = ctx['root']
    H = numeric_archive(verify_pin(root, spec['features']), ('embeddings', 'spot_ids', 'grid_xy', 'pixel_xy'))
    n = spec['features']['n_support']; require(spec['features']['width'] == 768 and H['embeddings'].shape == (n, 768), 'Complete full768 H')
    selection = {}
    with verify_pin(root, spec['selection']).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
                and {'x', 'y', 'pixel_x', 'pixel_y'} <= set(reader.fieldnames), 'Original selection schema')
        for row in reader:
            nums = [Decimal(row[k]) for k in ('x', 'y')]
            require(all(v.is_finite() and v == v.to_integral_value() and abs(v) <= 10 ** 9 for v in nums), 'Exact original selection coordinates')
            x, y = map(int, nums); ident = f'{x}x{y}'
            require(ident not in selection, 'Duplicate selection ID')
            selection[ident] = ((x, y), (float(row['pixel_x']), float(row['pixel_y'])))
    ids = tuple(H['spot_ids'].tolist())
    require(len(selection) == n == len(set(ids)) and set(ids) == set(selection), 'H/full selection ID coverage')
    grid = np.asarray([selection[i][0] for i in ids], dtype=np.int64)
    pixel = np.asarray([selection[i][1] for i in ids], dtype=np.float64)
    require(np.array_equal(H['grid_xy'], grid) and np.allclose(H['pixel_xy'], pixel, atol=1e-6, rtol=0), 'H/native/pixel selection binding')
    require(set(spec['coverage']['support_ids']) <= set(ids), 'Count coverage outside H')
    design = reconstruct_design(case, ids, grid, spec['coverage'])
    edges = np.asarray(sorted(tuple(sorted(e)) for e in design['edges']), dtype=np.int64).reshape(-1, 2)
    input_id = 'arrangement_full768_H:' + digest({'case_id': case, 'source_group': spec['source_group'],
        'features': spec['features'], 'selection': spec['selection']})
    h_identity = digest({'schema': 'arrangement_h_only_section.v001', 'support_ids': ids,
        'native_xy': array_hash(grid), 'gene_ids': GENES, 'features': array_hash(H['embeddings'].astype(np.float64)),
        'edges': array_hash(edges), 'feature_producer_id': spec['image_producer_identity'], 'input_identity': input_id,
        'source_group': SOURCES[case], 'section_id': case, 'assay': 'HER2ST_original_array_provided_catalogue_counts',
        'patient_id': None, 'graph_rule': 'complete_retained_native_cardinal_graph_no_bridges_v001', 'rna_blind': True})
    design['H_identity'], design['H_input_identity'], design['H_array_hash'] = h_identity, input_id, array_hash(H['embeddings'].astype(np.float64))
    design['identity'] = digest({'schema': 'h_only_arrangement_section_design.v1', 'H': h_identity,
        'case_id': case, 'rois': [r['identity'] for r in design['rois']], 'quartets': design['qids'],
        'weights': array_hash(design['weights']), 'roi_metadata': design['ledger'], 'coverage': design['coverage']})
    return design


def counts_frame(ctx, case, design):
    """Only seven permitted files, each decoded once; A1 never opened."""
    import gzip
    import numpy as np
    require(case in FIT + HELD, 'A1/unregistered count access forbidden')
    spec = ctx['config']['cases'][case]; pin = spec['counts']
    rows, genes = {}, None
    with gzip.open(verify_pin(ctx['root'], pin), 'rt', encoding='utf-8', newline='') as stream:
        consumed = 0
        def lines():
            nonlocal consumed
            while True:
                line = stream.readline(1024 ** 2 + 1)
                if not line:
                    break
                consumed += len(line.encode())
                require(len(line) <= 1024 ** 2 and consumed <= CAP, 'Raw count expanded/line allocation cap')
                yield line
        reader = csv.reader(lines(), delimiter='\t'); header = next(reader); genes = header[1:]
        require(len(genes) == pin['header_columns'] == len(set(genes))
                and sha256(json.dumps(genes, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() == pin['ordered_gene_ids_sha256']
                and tuple(g for g in GENES if g in genes) == tuple(spec['coverage']['gene_ids']), 'Full ordered count header digest/coverage')
        columns = [genes.index(g) + 1 for g in GENES]
        for row in reader:
            require(len(row) == len(header) and row[0] in spec['coverage']['support_ids'] and row[0] not in rows, 'Count row width/coverage/duplicate')
            cells = []
            for col in columns:
                token = row[col]
                if token in ('', 'NA', 'NaN', 'nan'):
                    cells.append(None); continue
                require(len(token) <= 128, 'Count token cap')
                value = Decimal(token)
                require(value.is_finite() and 0 <= value <= 2 ** 53 and value == value.to_integral_value(), 'Exact nonnegative native integer required')
                cells.append(int(value))
            rows[row[0]] = cells
    require(set(rows) == set(spec['coverage']['support_ids']), 'Count rows differ from original metadata coverage')
    counts = np.full((len(design['ids']), 6), np.nan); observed = np.zeros(counts.shape, dtype=bool)
    for i, ident in enumerate(design['ids']):
        for g, value in enumerate(rows.get(ident, [None] * 6)):
            if value is not None:
                counts[i, g] = value; observed[i, g] = True
    return counts, observed


def softplus(value):
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def score_case(design, counts, observed, predictions):
    """Scalar arithmetic independent of NumPy score reductions and fitter."""
    require(set(predictions) == set(ARMS), 'Every comparator required')
    losses = {}; zero = {}; known = {}
    for index, (i, j, g, h) in enumerate(design['quartets']):
        valid = all(bool(observed[a, b]) for a, b in ((i, g), (j, h), (i, h), (j, g)))
        known[index] = valid
        if valid:
            require(all(math.isfinite(float(counts[a, b])) and 0 <= counts[a, b] <= 2 ** 53
                        and float(counts[a, b]).is_integer() for a, b in ((i,g),(j,h),(i,h),(j,g))),
                    'Observed cells must be raw exact nonnegative integers')
            A, B = float(counts[i, g]) * float(counts[j, h]), float(counts[i, h]) * float(counts[j, g])
            require(math.isfinite(A) and math.isfinite(B), 'Raw product overflow')
            zero[index] = A == 0 and B == 0
            for arm in ARMS:
                if predictions[arm] is not None:
                    t = float(predictions[arm][index]); require(math.isfinite(t), 'Finite complete prediction required')
                    loss = A * softplus(-t) + B * softplus(t); require(math.isfinite(loss), 'Product loss overflow')
                    losses[arm, index] = loss
    arms = {}
    for arm in ARMS:
        if predictions[arm] is None:
            arms[arm] = None; continue
        require(len(predictions[arm]) == len(design['quartets']), 'Missing fixed-query prediction')
        rows = []
        for roi in design['rois']:
            if roi['status'] != 'AVAILABLE':
                rows.append({'roi_id': roi['roi_id'], 'status': roi['status'], 'risk': None,
                             'n_declared': 0, 'n_observed': 0, 'n_zero_product': 0}); continue
            positions = roi['indices']; valid = [i for i in positions if known[i]]
            complete = bool(positions) and len(valid) == len(positions)
            partial = math.fsum(losses[arm, i] for i in valid) / len(positions) if positions else None
            rows.append({'roi_id': roi['roi_id'], 'status': 'SCORED' if complete else 'UNOBSERVED',
                'risk': partial if complete else None, 'observed_partial_contribution_original_denominator': partial,
                'n_declared': len(positions), 'n_observed': len(valid), 'n_zero_product': sum(zero[i] for i in valid)})
        available = [r for r in rows if r['status'] in ('SCORED', 'UNOBSERVED')]
        complete = bool(available) and all(r['status'] == 'SCORED' for r in available)
        arms[arm] = {'status': 'SCORED' if complete else 'UNOBSERVED',
            'risk': math.fsum(r['risk'] for r in available) / len(available) if complete else None,
            'rois': rows, 'n_original_available_rois': len(available)}
    positions = [i for r in design['rois'] if r['status'] == 'AVAILABLE' for i in r['indices']]
    return {'case_id': design['case'], 'source_group': SOURCES[design['case']],
        'status': 'SCORED' if all(a is not None and a['status'] == 'SCORED' for a in arms.values()) else 'UNOBSERVED',
        'n_unique_quartets': len(design['quartets']), 'n_declared_quartets': len(positions),
        'n_observed_quartets': sum(known[i] for i in positions), 'n_unobserved_quartets': sum(not known[i] for i in positions),
        'n_observed_zero_product_quartets': sum(zero[i] for i in positions if known[i]), 'arms': arms,
        'risk_units': 'raw_native_count_squared_product_softplus',
        'mask_rule': 'unobserved riskNone; original ROI/quartet denominators retained'}


def summarize(cases):
    complete = (set(cases) == set(HELD) and all(c.get('status') == 'SCORED'
        and set(c.get('arms', {})) == set(ARMS)
        and all(isinstance(c['arms'][a], dict) and c['arms'][a].get('risk') is not None
                and math.isfinite(c['arms'][a]['risk']) and c['arms'][a]['risk'] >= 0 for a in ARMS)
        for c in cases.values()))
    if not complete:
        return {'status': 'FAIL_INCOMPLETE_EVALUATION', 'screen': 'UNASSESSED',
            'primary': {a: None for a in ARMS}, 'source_risks': cases,
            'reason': 'Every declared evaluation source/quartet/comparator must have score'}
    primary = {a: math.fsum(c['arms'][a]['risk'] for c in cases.values()) / 4 for a in ARMS}
    comparisons = {}
    for arm in ARMS[1:]:
        baseline = primary[arm]; gain = (baseline - primary['field']) / baseline if baseline > 0 else None
        strict = all(c['arms']['field']['risk'] < c['arms'][arm]['risk'] for c in cases.values())
        comparisons[arm] = {'relative_reduction': gain, 'all_four_strictly_better': strict,
                            'pass': gain is not None and gain >= .20 and strict}
    return {'status': 'COMPLETE', 'screen': 'PASS' if all(c['pass'] for c in comparisons.values()) else 'FAIL',
        'primary': primary, 'source_risks': cases, 'comparisons': comparisons,
        'threshold_status': 'D203 prospective operational development screen; not clinical/statistical significance'}


def verify_configuration(ctx):
    c, repo = ctx['config'], ctx['repo']
    require(c['schema'] == 'virtualst.h_only_arrangement.release.v1' and tuple(c['genes']) == GENES
            and tuple(map(tuple, c['gene_pairs'])) == PAIRS and tuple(c['arms']) == ARMS, 'Fixed schema/gene/pair/model contract')
    close(c['query'], {'tile_width': 4, 'tile_origin': [0, 0], 'roi_bank': {'total': 304, 'fitting': 67, 'adaptive_evaluation': 189},
        'pair_rule': 'all_unordered_gene_pairs', 'quartet_rule': 'native_cardinal_edges_canonical_orientation'}, 'fixedquery')
    require(set(c['cases']) == set(CASES), 'All eight cases required')
    for case, spec in c['cases'].items():
        require(spec['section'] == case and spec['source_group'] == SOURCES[case]
                and spec['role'] == ('unavailable_coverage' if case == 'A1' else 'fitting' if case in FIT else 'adaptive_evaluation'), 'Exact source/case/role')
        require(spec['coverage']['gene_ids'] == [g for g in GENES if not (case == 'A1' and g == 'CD3E')], 'A1/six-gene coverage')
        require(len(set(spec['coverage']['support_ids'])) == len(spec['coverage']['support_ids']), 'Duplicate coverage ID')
    require(c['cases']['A1']['counts'] is None and len({s['image_producer_identity'] for s in c['cases'].values()}) == 1,
            'A1 unavailable/fixed H producer')
    seen = set()
    for p in c['source_pins']:
        require(p['path'] not in seen and p['path'].startswith('src/virtualst/') and p['path'].endswith('.py'), 'Unique source closure pin')
        seen.add(p['path']); verify_pin(repo, p, 4 * 1024 ** 2)
    require(seen == source_closure(repo), 'Exact complete AST source closure required')
    options = c['options']
    for k, v in {'learning_rate': .001, 'penalty': .001, 'width': 64, 'rank': 4, 'seed': 20261017, 'cpu_threads': 1}.items():
        close(options[k], v, 'fixedoptions.' + k)
    require(type(options['max_steps']) is int and 0 <= options['max_steps'] <= 100
            and type(options['max_seconds']) in (int, float) and 0 <= options['max_seconds'] <= 60, 'Finite schedule')
    if not ctx['fixture']:
        require(options['max_steps'] == 100 and options['max_seconds'] == 60, 'Actual fixed100/60 schedule')
        require(c['protocol']['path'] == 'protocols/H_ONLY_ARRANGEMENT_FALSIFIER_20261017_v001.md'
                and c['protocol']['sha256'] == PROTOCOL_SHA, 'Prospective protocol exact version')
        verify_pin(repo, c['protocol'])
        card = json_file(verify_pin(repo, c['resource_card']))
        require(card['schema'] == 'virtualst.h_only_arrangement.resource_card.v1' and card['prospective'] is True
                and card['configuration_binding'] == release_digest({k: v for k, v in c.items() if k != 'resource_card'}), 'CanonicalLF resource/card binding')
        close(card['options'], options, 'card.options')
        close(card['screen'], {'primary_arm': 'field', 'comparators': list(ARMS[1:]),
            'minimum_relative_raw_product_logscore_reduction': .20, 'each_held_source_strictly_lower': True,
            'weighting': 'source_equal_original_available_ROI_equal_declared_quartet_equal',
            'incomplete_policy': 'UNASSESSED/FAIL_INCOMPLETE'}, 'card.screen')
        ctx['card'] = card


def verify_legacy_population(ctx, designs):
    if ctx['fixture']:
        return {'status': 'NOT_REAL_BANK', 'legacy_actual_data_read': False}
    provenance = ctx['config']['population_provenance']
    require(provenance['original_config']['sha256'] == ORIGINAL_SHA, 'Original population config exact SHA')
    original = json_file(verify_pin(ctx['repo'], provenance['original_config']))
    for case in CASES:
        for key in ('source_group', 'features', 'selection', 'counts', 'coverage'):
            close(ctx['config']['cases'][case][key], original['cases'][case][key], 'originalinput.' + case + '.' + key)
    plans = {}
    for pin in provenance['case_plan_metadata']:
        plan = json_file(verify_pin(ctx['repo'], pin))
        case = plan['case_id']; require(case in CASES and case not in plans and plan['source_group'] == SOURCES[case], 'Legacy case-level source identity')
        plans[case] = plan
    require(set(plans) == set(CASES), 'All eight original case/status plans required')
    for case, plan in plans.items():
        coverage = plan['coverage']; rois = designs[case]['rois']
        require(coverage['case_id'] == case and coverage['source_group'] == SOURCES[case]
                and coverage['query_ids'] == [r['roi_id'] for r in rois]
                and coverage['eligible'] == [r['status'] == 'AVAILABLE' for r in rois]
                and coverage['n_occupied'] == len(rois)
                and coverage['n_eligible'] == sum(r['status'] == 'AVAILABLE' for r in rois), 'Exact legacy AVAILABLE status bank')
        # Legacy ROI rows may omit source_group; byte-pinned case/coverage source
        # is authoritative.  A present per-row source must agree, never default0.
        for row in plan.get('rois', []):
            require(row.get('source_group', plan['source_group']) == SOURCES[case], 'Legacy optional ROI source mismatch')
    return {'status': 'EXACT_ORIGINAL_AVAILABLE_304_67_189', 'legacy_arrays_read': False}


def verify_saved_metadata(ctx, designs):
    run = ctx['run']; result = ctx['result']; sha = ctx['config_sha256']
    lease = json_file(run / 'arrangement_release_lease.json'); invocation = json_file(run / 'arrangement_invocation_started.json')
    barrier = json_file(run / 'global_prediction_barrier.json')
    for record in (lease, invocation, barrier):
        require(record['release_identity'] == result['release_identity'] and record['config_sha256'] == sha, 'Lease/invocation/barrier exact binding')
    require(lease['one_invocation'] is True and lease['retry_allowed'] is False
            and invocation['retry_allowed'] is False and lease['nonce'] == invocation['nonce'], 'One new invocation, no retry')
    require(barrier['all_models_and_predictions_before_held_decode'] is True
            and set(barrier['model_pins']) == set(barrier['prediction_pins']) == set(ARMS), 'Global four-arm barrier')
    close(barrier['geometry_identities'], {c: designs[c]['identity'] for c in HELD}, 'barrier.designs')
    predictions, model_metadata = {}, {}
    unique_predictions = set()
    for arm in ARMS:
        require(set(barrier['prediction_pins'][arm]) == set(HELD), 'All16 predictions')
        wanted_models = {f'models/{arm}/model.json', f'models/{arm}/state.npz', 'shared_scaler/arrays.npz', 'shared_scaler/scaler.json'}
        require({p['path'] for p in barrier['model_pins'][arm]} == wanted_models, 'Exact model/shared scaler persisted artifacts')
        for p in barrier['model_pins'][arm]:
            verify_pin(run, p)
        meta = json_file(run / 'models' / arm / 'model.json'); model_metadata[arm] = meta
        body = {k: v for k, v in meta.items() if k != 'metadata_hash'}
        require(meta['metadata_hash'] == digest(body) and meta['schema'] == 'h_only_arrangement_deployment.v1', 'Model metadata exact digest/schema')
        state = run / 'models' / arm / 'state.npz'
        require(sha256(state.read_bytes()).hexdigest() == meta['npz_sha256'], 'Model NPZ exact hash')
        headers = archive_headers(state, set(meta['array_hashes']))
        require(all(h['descr'] == '<f8' for h in headers.values()), 'Float64 deployment artifacts')
        parameter_hashes = {k: meta['array_hashes']['parameter_' + str(i)] for i, k in enumerate(meta['parameter_keys'])}
        require(meta['identity'] == digest({'parameters': parameter_hashes, 'architecture': meta['architecture'],
            'scaler': meta['scaler_identity'], 'fit_info': meta['fit_info']}) == result['models'][arm], 'Saved model identity; no replay claim')
        count = sum(math.prod(h['shape']) for k, h in headers.items() if k.startswith('parameter_'))
        require(meta['fit_info']['cost']['parameters'] == count, 'Reported parameter count versus saved headers')
        for name, source_sha in meta['source_pins'].items():
            require(Path(name).name == name and name.endswith('.py') and '/' not in name and '\\' not in name,
                    'Saved model source names must be local Python basenames')
            require(sha256((ctx['repo'] / 'src/virtualst/method_construction_20261016/h_only_arrangement_v001' / name).read_bytes()).hexdigest() == source_sha, 'Saved frozen-core source identity')
        arch = meta['architecture']; require(arch['mode'] == ('mean_only' if arm == 'ppml_mean' else arm)
            and arch['rank'] == (4 if arm == 'field' else 0) and arch['input_dim'] == 2304 and arch['n_genes'] == 6
            and arch['width'] == 64 and arch['seed'] == 20261017, 'Declared architecture')
        fit = meta['fit_info']; require(fit == json_file(run / 'fit_receipts' / (arm + '.json')), 'Saved final fit receipt equality')
        require(fit['status'] == 'RESOLVED' if arm == 'ppml_mean' else 'NONFINITE' not in fit['status'] and 'FAIL' not in fit['status'], 'Unresolved/nonfinite model cannot deploy')
        if arm == 'ppml_mean':
            require(fit['no_nuisance_deployment'] is True and fit['final_profiles_recomputed'] is True, 'PPML H-only deployment boundary')
        for case in HELD:
            records = barrier['prediction_pins'][arm][case]
            wanted = {f'predictions/{arm}/{case}.json', f'predictions/{arm}/{case}.npz'}
            require({p['path'] for p in records} == wanted and not (wanted & unique_predictions), 'Distinct exact prediction artifacts')
            unique_predictions.update(wanted)
            for p in records:
                verify_pin(run, p)
            prediction = json_file(run / 'predictions' / arm / (case + '.json'))
            arrays = numeric_archive(run / 'predictions' / arm / (case + '.npz'), ('T', 'p'))
            T, p = arrays['T'], arrays['p']; import numpy as np
            require(T.dtype == p.dtype == np.float64 and T.shape == p.shape == (len(designs[case]['quartets']),), 'Every declared T/p shape/dtype')
            expected_p = np.empty_like(T); positive = T >= 0
            expected_p[positive] = 1 / (1 + np.exp(-T[positive])); e = np.exp(T[~positive]); expected_p[~positive] = e / (1 + e)
            require(np.allclose(p, expected_p, atol=2e-14, rtol=2e-14), 'Sigmoid(T) prediction binding')
            for key, expected in {'arm': arm, 'case_id': case, 'source_group': SOURCES[case], 'patient_id': None,
                'model_identity': meta['identity'], 'scaler_identity': meta['scaler_identity'], 'design_identity': designs[case]['identity'],
                'H_identity': designs[case]['H_identity'], 'n_unique_quartets': len(T), 'quartet_ids_hash': digest(designs[case]['qids']),
                'T_hash': array_hash(T), 'p_hash': array_hash(p), 'all_H_context_prepared_once': True,
                'no_target_counts_or_masks': True}.items():
                close(prediction[key], expected, 'prediction.' + key)
            predictions[arm, case] = T
    shared = json_file(run / 'shared_scaler/scaler.json'); sm = shared['metadata']
    require(shared['identity'] == result['shared_scaler_identity'], 'Shared scaler identity')
    require(all(m['scaler_identity'] == shared['identity'] and m['scaler_metadata'] == sm for m in model_metadata.values()), 'One scaler all four models')
    arrays = numeric_archive(run / 'shared_scaler/arrays.npz', ('mean', 'scale'))
    require(array_hash(arrays['mean']) == shared['mean_hash'] and array_hash(arrays['scale']) == shared['scale_hash']
            and shared['identity'] == digest({'mean': shared['mean_hash'], 'scale': shared['scale_hash'], 'metadata': sm}), 'Scaler array/metadata identity')
    require(sm['input_dim'] == 768 and sm['weight_policy'] == 'source_equal_section_equal_support_uniform', 'Full fitting H scaler contract')
    allowed, held = sorted(SOURCES[c] for c in FIT), sorted(SOURCES[c] for c in HELD)
    evidence = 'constructed' if ctx['fixture'] else 'scientific'
    for metadata in [sm] + [m['fit_info'] for m in model_metadata.values()]:
        require(metadata['allowed_fit_sources'] == allowed and metadata['held_sources'] == held
                and metadata['evidence_kind'] == evidence, 'Fit-only source/held boundary')
        ancestry = metadata['input_ancestry']
        require(ancestry and all(a['source_group'] in allowed and a['role'] == 'fitting' for a in ancestry), 'No held fitting ancestry')
    require({r['section_id'] for r in sm['fitting_records']} == set(FIT) and len(sm['fitting_records']) == 3, 'Exactly complete fitting H sections')
    for r in sm['fitting_records']:
        c = r['section_id']; require(r['H_identity'] == designs[c]['H_identity'] and r['H_input_identity'] == designs[c]['H_input_identity']
            and r['H_array_hash'] == designs[c]['H_array_hash'] and r['n_supports'] == len(designs[c]['ids']), 'Whole-H scaler provenance')
        close(r['source_section_weight'], 1/3, 'scaler.source_mass')
    expected_h_ancestry = [{'input_id': designs[c]['H_input_identity'], 'source_group': SOURCES[c],
                           'role': 'fitting', 'modality': 'h_only'} for c in FIT]
    require(sorted(sm['input_ancestry'], key=lambda a:a['input_id']) == sorted(expected_h_ancestry, key=lambda a:a['input_id']),
            'Scaler exact fitting H-only ancestry')
    return predictions, model_metadata


def verify_fit_metadata(ctx, designs, frames, models):
    import numpy as np
    ancestry = []
    training = {}
    for c in FIT:
        d = designs[c]; spec = ctx['config']['cases'][c]; counts, observed = frames[c]
        raw_id = 'arrangement_raw_counts:' + digest({'case_id': c, 'pin': spec['counts'], 'coverage': spec['coverage']})
        entries = [{'input_id': d['H_input_identity'], 'source_group': SOURCES[c], 'role': 'fitting', 'modality': 'h_only'},
                   {'input_id': raw_id, 'source_group': SOURCES[c], 'role': 'fitting', 'modality': 'training_truth'}]
        ancestry.extend(entries)
        eligible = np.asarray([all(observed[a,b] for a,b in ((i,g),(j,h),(i,h),(j,g))) for i,j,g,h in d['quartets']], dtype=bool)
        train_id = digest({'schema': 'arrangement_training_section.v001', 'image': d['H_identity'],
            'counts': array_hash(counts), 'observed': array_hash(observed), 'quartets': d['qids'],
            'eligible': array_hash(eligible), 'input_ancestry': entries, 'role': 'fitting',
            'count_units': 'raw_native_integer_counts', 'count_transform': 'none'})
        training[c] = (train_id, eligible)
    for arm in ARMS:
        fit = models[arm]['fit_info']; cost = fit['cost']
        require(sorted(fit['input_ancestry'], key=lambda a:a['input_id']) == sorted(ancestry, key=lambda a:a['input_id']),
                'Exact fit-only H/truth ancestry without held inputs')
        options = {k:v for k,v in ctx['config']['options'].items() if k != 'cpu_threads' and (arm != 'ppml_mean' or k != 'rank')}
        if arm == 'ppml_mean': options['profile'] = {'max_sweeps': 1000, 'max_seconds': 5., 'margin_tolerance': 1e-10}
        close(fit['options'], options, 'fit.schedule')
        require(type(fit['actual_scientific_fits']) is int and fit['actual_scientific_fits'] == int(not ctx['fixture']), 'Fit evidence kind accounting')
        require(cost['fitting_objects'] == 1 and cost['scaler_fits'] == 0
                and type(cost['optimizer_updates']) is int and 0 <= cost['optimizer_updates'] <= options['max_steps'], 'Dynamic finite updates and shared scaler')
        require(len(fit['trace']) == cost.get('accepted_updates', cost['optimizer_updates'])
                and all(t['update'] == n+1 for n,t in enumerate(fit['trace'])), 'Accepted AdamW trace ledger')
        rows = fit['section_records']
        require(len(rows) == 3 and {r['section_id'] for r in rows} == set(FIT), 'All original fitting sections')
        for r in rows:
            c = r['section_id']; d=designs[c]; counts, observed=frames[c]; train_id, eligible=training[c]
            require(r['source_group'] == SOURCES[c] and r['patient_id'] is None
                    and r['training_identity'] == train_id and r['H_identity'] == d['H_identity']
                    and r['counts_hash'] == array_hash(counts) and r['observed_hash'] == array_hash(observed), 'Exact training raw/mask/wholeH identity')
            close(r['original_section_weight'], 1/3, 'original.source_mass')
            if arm == 'ppml_mean':
                require(r['n_observed'] == int(observed.sum()), 'PPML original observed-cell population')
                close(r['observed_cell_weight'], 1/(3*int(observed.sum())) if observed.any() else 0., 'PPML.cellweight')
                continue
            require(r['design_identity'] == d['identity'] and r['quartet_weights_hash'] == array_hash(d['weights'])
                    and r['n_eligible'] == int(eligible.sum()), 'Fixed fit query/weights/mask population')
            close(r['quartet_weights'], d['weights'].tolist(), 'fit.queryweights')
            expected_ledger = [dict(entry, original_source_risk_weight=1/(3*len(d['ledger'])),
                n_current_eligible_quartets=int(eligible[list(entry['quartet_indices'])].sum())) for entry in d['ledger']]
            close(r['roi_metadata'], expected_ledger, 'fit.originalROIledger')
            close(r['eligible_original_weight_mass'], float(d['weights'][eligible].sum()/3), 'fit.knownmass')
            close(r['missing_original_weight_mass'], float((1-d['weights'][eligible].sum())/3), 'fit.missingmass')
        if arm == 'ppml_mean':
            profiles = fit['final_profile_receipts']
            require(len(profiles) == 3 and all(p['status'] in ('RESOLVED','NO_SHAPE_INFORMATION') for p in profiles), 'All final PPML profiles resolved')
            require(cost['profile_calls'] == cost['scc_face_preparations'] == 3*(cost['optimizer_updates']+1)
                    and cost['log_ipf_sweeps'] >= sum(p['sweeps'] for p in profiles), 'Dynamic complete profile/sweep ledger')


def verify_costs(ctx, models):
    cost = ctx['result']['cost']; stages = cost['stages']
    names = ['complete_H_geometry_before_counts'] + ['fitting_counts:' + c for c in FIT] + ['shared_train_only_scaler']
    for a in ARMS:
        names += ['fit:' + a, 'persist_model:' + a]
    names += ['persist_H_only_predictions:' + c + ':' + a for c in HELD for a in ARMS]
    names += ['seal_all_models_all_held_predictions']
    names += [n + c for c in HELD for n in ('held_counts_after_global_predictions:', 'score_original_ROI_products:')]
    require([s['name'] for s in stages] == names and all(s['status'] == 'returned' for s in stages), 'Complete exact final named-stage order')
    events = ['H_GEOMETRY_PREPARED:' + c for c in CASES] + ['ALL_EIGHT_H_GEOMETRY_BEFORE_ANY_COUNT_ARRAY']
    events += ['COUNT_DECODE_ATTEMPT:' + c for c in FIT + HELD]
    close(ctx['result']['events'], events, 'onecountdecode.events')
    fits = cost['completed_fits']; require([f['name'] for f in fits] == ['shared_H_scaler'] + list(ARMS), 'Dynamic scaler/all returned fit ledger')
    for f in fits:
        require(f['fit_result_returned'] is True, 'Complete returned fitting object ledger')
        if f['name'] in ARMS:
            require(f['cost'] == models[f['name']]['fit_info']['cost'] and f['status'] == models[f['name']]['fit_info']['status'], 'Fit metadata and cost ledger agree')
    returned = sum(f['cost'].get('fitting_objects', 1) for f in fits if f['fit_result_returned'])
    initialized = sum(f['cost'].get('fitting_objects', 1) for f in fits)
    updates = sum(f['cost'].get('optimizer_updates', 0) for f in fits)
    calls = sum(f['cost'].get('profile_calls', 0) for f in fits)
    for name, value in {'fitting_objects_returned': returned, 'fitting_objects_initialized_including_failed': initialized,
                        'optimizer_updates': updates, 'ppml_profile_calls': calls}.items():
        require(type(cost[name]) is int and cost[name] == value, 'Dynamic cost total: ' + name)
    require(all(type(s[k]) in (int, float) and math.isfinite(s[k]) and s[k] >= 0 for s in stages for k in ('seconds', 'cpu_seconds')),
            'Finite wall/CPU stage receipts')
    require(cost['elapsed_seconds'] >= sum(s['seconds'] for s in stages) and type(cost['sampled_peak_rss_bytes']) is int
            and cost['sampled_peak_rss_bytes'] > 0, 'Time/RSS receipt')
    limits = cost['limits']; require(limits['cpu_threads'] == 1 and cost['elapsed_seconds'] <= limits['max_total_seconds']
        and max(s['seconds'] for s in stages) <= limits['max_stage_seconds']
        and cost['sampled_peak_rss_bytes'] <= limits['max_rss_bytes'], 'Prospective resource limits')
    if not ctx['fixture']:
        close(limits, ctx['card']['runtime_limits'], 'card.runtime_limits')
    size = sum(p.stat().st_size for p in ctx['run'].rglob('*') if p.is_file())
    require(size <= limits['max_output_bytes'], 'Final output disk resource limit')
    return {'returned_fitting_objects': returned, 'initialized_fitting_objects': initialized, 'AdamW_updates': updates,
        'PPML_profile_calls': calls, 'PPML_log_IPF_sweeps': sum(f['cost'].get('log_ipf_sweeps', 0) for f in fits),
        'scientific_fits_reported': sum(m['fit_info']['actual_scientific_fits'] for m in models.values()),
        'elapsed_seconds': cost['elapsed_seconds'], 'stage_wall_seconds': sum(s['seconds'] for s in stages),
        'stage_cpu_seconds': sum(s['cpu_seconds'] for s in stages), 'sampled_peak_rss_bytes': cost['sampled_peak_rss_bytes'],
        'final_output_bytes': size, 'historical_separate': {'scientific_invocations': 10, 'fitting_objects': 51,
            'AdamW_updates': 1540, 'mean_Armijo_steps': 100, 'training_FW_iterations': 16},
        'checker_new_fits': 0, 'checker_scientific_invocations': 0}


def check(ctx):
    verify_configuration(ctx)
    designs = {c: image_and_design(ctx, c) for c in CASES}
    bank = {'total': sum(d['coverage']['n_occupied'] for d in designs.values()),
        'fitting': sum(designs[c]['coverage']['n_available'] for c in FIT),
        'adaptive_evaluation': sum(designs[c]['coverage']['n_available'] for c in HELD)}
    expected_bank = {'total': 8, 'fitting': 3, 'adaptive_evaluation': 4} if ctx['fixture'] else {'total': 304, 'fitting': 67, 'adaptive_evaluation': 189}
    close(bank, expected_bank, 'genuine_declared_bank'); close(ctx['result']['observed_geometry_bank'], bank, 'result.bank')
    geometry = json_file(ctx['run'] / 'H_geometry.json')
    require(geometry['all_eight_H_before_counts'] is True and geometry['bank_mode'] == ctx['result']['bank_mode'], 'Complete H geometry receipt')
    close(geometry['observed_geometry_bank'], bank, 'geometry.bank')
    for c, d in designs.items():
        actual = geometry['cases'][c]
        close(actual, {'design_identity': d['identity'], 'H_identity': d['H_identity'], 'coverage': d['coverage'],
            'quartet_weights_hash': array_hash(d['weights']), 'roi_statuses': [{k: r[k] for k in ('roi_id', 'status', 'n_edges', 'n_declared_quartets')} for r in d['rois']]}, 'geometry.' + c)
    legacy = verify_legacy_population(ctx, designs)
    predictions, models = verify_saved_metadata(ctx, designs)
    # All saved metadata/barriers/16 predictions are checked before count decode.
    frames = {c: counts_frame(ctx, c, designs[c]) for c in FIT + HELD}
    verify_fit_metadata(ctx, designs, frames, models)
    for arm in ARMS[:3]:
        fit = models[arm]['fit_info']; rows = fit['section_records']
        require({r['section_id'] for r in rows} == set(FIT) and len(rows) == 3, 'Exact fitting section ledger')
        for r in rows:
            c = r['section_id']; d = designs[c]; counts, observed = frames[c]
            require(r['design_identity'] == d['identity'] and r['H_identity'] == d['H_identity']
                and r['counts_hash'] == array_hash(counts) and r['observed_hash'] == array_hash(observed)
                and r['quartet_weights_hash'] == array_hash(d['weights']), 'Training count/mask/design original weights')
            close(r['quartet_weights'], d['weights'].tolist(), 'fit.originalweights')
            close(r['original_section_weight'], 1/3, 'fit.originalsourceweight')
            require(r['count_units'] == 'raw_native_integer_counts' and r['count_transform'] == 'none', 'Raw fitting count units')
            require(r['n_original_rois'] == d['coverage']['n_available'] and r['n_declared'] == len(d['quartets']), 'Fit original available population')
    scores = {}
    for c in HELD:
        counts, observed = frames[c]
        score = score_case(designs[c], counts, observed, {a: predictions[a, c] for a in ARMS})
        close(json_file(ctx['run'] / 'scores' / (c + '.json')), score, 'savedscore.' + c)
        scores[c] = score
    summary = summarize(scores)
    for k, v in summary.items():
        close(ctx['result'][k], v, 'result.' + k)
    costs = verify_costs(ctx, models)
    return {'schema': 'virtualst.h_only_arrangement.independent_check.v1', 'status': 'INDEPENDENT_ARRANGEMENT_CHECK_PASSED',
        'scientific_evidence': not ctx['fixture'], 'execution_kind': 'constructed_fixture' if ctx['fixture'] else 'actual_scientific',
        'config_sha256': ctx['config_sha256'], 'result_sha256': sha256((ctx['run'] / 'result.json').read_bytes()).hexdigest(),
        'observed_geometry_bank': bank, 'population_provenance': legacy, 'primary': summary['primary'],
        'source_risks': {c: {a: scores[c]['arms'][a]['risk'] for a in ARMS} for c in HELD},
        'comparisons': summary.get('comparisons'), 'screen': summary['screen'], 'costs': costs,
        'verification_boundary': 'Independent native geometry/raw product arithmetic and saved metadata integrity; no model replay or new fit',
        'raw_arrays_exported': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'config', 'run', 'process', 'config-sha256', 'output'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--invented-fixture-root')
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve(); output = Path(args.output).resolve()
    base = (repo / CHECK_WORK).resolve()
    require(output != base and output.is_relative_to(base), 'Exclusive checker output must stay in checker work scope')
    if args.invented_fixture_root:
        require('actual' not in output.relative_to(base).as_posix().lower(), 'Invented mode cannot create actual-check output')
    output = safe_path(base, output.relative_to(base).as_posix()); output.mkdir(parents=True, exist_ok=False)
    started, cpu = perf_counter(), process_time()
    source = Path(__file__).resolve(); source_sha = sha256(source.read_bytes()).hexdigest()
    shutil.copyfile(source, output / 'checker_source.py')
    try:
        ctx = terminal_gate(repo, args.config, args.run, args.process, args.config_sha256, args.invented_fixture_root)
        report = check(ctx); code = 0
    except Exception as exc:
        report = {'schema': 'virtualst.h_only_arrangement.independent_check.v1', 'status': 'CHECK_FAILED',
            'scientific_evidence': False, 'config_sha256': args.config_sha256,
            'invented_fixture_mode': args.invented_fixture_root is not None,
            'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(),
            'checker_new_fits': 0, 'checker_scientific_invocations': 0}
        code = 1
    report['checker_source_sha256'] = source_sha
    report['checker_wall_seconds'] = perf_counter() - started
    report['checker_cpu_seconds'] = process_time() - cpu
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
    print(json.dumps({'status': report['status'], 'scientific_evidence': report['scientific_evidence'],
                      'report': str(output / 'report.json'), 'seconds': report['checker_wall_seconds']}))
    return code


if __name__ == '__main__':
    sys.exit(main())
