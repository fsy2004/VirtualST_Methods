"""Prospective adaptive runner. No real execution without an externally pinned card.

run seals ALL predictions; score is a separate root-only, saved-prediction phase.
recheck reads only saved arrays/metadata and never imports a model or original input.
This is process/interface isolation, not an adversarial filesystem sandbox.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q

HERE = Path(__file__).resolve().parent
CASES = ('A1', 'B1', 'D1')
OWNER = '01a192cf-2fe8-7b32-b0df-0bfe778c0c84'
CONSTRUCTED = 'work/d407_runner_constructed_v043b'
PACKETS = {
    'A1': 'work/research_hub_20261016/d407_minimum_local_v042/input02_roi6/fold_input.npz',
    'B1': 'work/research_hub_20261016/d407_local_consistency_v042/B1/run01/fold_input.npz',
    'D1': 'work/research_hub_20261016/d407_local_consistency_v042/D1/run01/fold_input.npz'}


def require(value, message):
    if not value:
        raise ValueError(message)


def path(relative):
    require(isinstance(relative, str) and '\\' not in relative and ':' not in relative
            and not relative.startswith('/') and '..' not in Path(relative).parts, 'safe repo-relative path required')
    p = ROOT / relative
    require(p.resolve().is_relative_to(ROOT), 'path escape')
    for parent in (p, *p.parents):
        if parent == ROOT.parent:
            break
        require(not parent.is_symlink(), 'symlink forbidden')
    return p


def pin(record):
    p = path(record['path'])
    require(Q.sha(p) == record['sha256'], 'SHA256 mismatch: ' + record['path'])
    return p


def finite_json(value):
    # Reject NumPy values, NaN/Infinity and report/state objects with hidden data.
    json.dumps(value, allow_nan=False)
    return value


def array_sha(array):
    import numpy as np
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(json.dumps([a.dtype.str, list(a.shape)], separators=(',', ':')).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def load_npz(p):
    import numpy as np
    require(p.stat().st_size <= 512 * 1024**2, '512MiB artifact cap')
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and len(names) <= 256, 'NPZ member inventory')
        require(all(n.endswith('.npy') and '/' not in n and '\\' not in n for n in names), 'NPZ member name')
        require(sum(v.file_size for v in z.infolist()) <= 512 * 1024**2, 'NPZ expanded cap')
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    require(all(a.dtype.kind in 'biufUS' and a.ndim <= 4 for a in arrays.values()), 'NPZ primitive bounded arrays only')
    return arrays


def save_npz(p, **arrays):
    import numpy as np
    with p.open('xb') as f:
        np.savez(f, **arrays)
    return {'file': p.name, 'sha256': Q.sha(p)}


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def identity(card, constructed=False):
    state = read_json(ROOT / 'coordination/research_hub_20261016/scientific_loop/state.json')
    require((state['owner'], state['owner_epoch']) == (OWNER, 4), 'stale current root/epoch')
    require((card['owner'], card['epoch']) == (OWNER, 4), 'card root/epoch')
    if constructed:
        return dict(owner=OWNER, epoch=4, constructed_only=True)
    # V043's actual predecessor receipt preserves the original tool response.
    # Frozen V042 validators expected a later normalized ACK schema, so validate
    # this NEW certificate directly; never rewrite the journal-pinned original.
    engine_relative = 'tools/research_hub_20261016/scientific_loop_graph.py'
    engine_pins = [r for r in card['source_pins'] if r['path'] == engine_relative]
    require(len(engine_pins) == 1, 'pinned canonical graph engine required')
    engine_path = pin(engine_pins[0])
    cert = read_json(pin(card['execution_identity']))
    receipt_path = pin(cert['transfer_receipt'])
    receipt = read_json(receipt_path)
    require(receipt_path == ROOT / 'manifests/d406_graph_owner_transfer_v042_v043.json', 'original V042-to-V043 receipt only')
    require((cert['owner'], cert['epoch']) == (OWNER, 4), 'certificate root/epoch')
    require(receipt.get('schema') == 'd406.scientific_graph.owner_transfer.v1'
            and (receipt['new_actual_owner'], receipt['new_epoch']) == (OWNER, 4)
            and receipt['old_actual_owner'] == '01a1917d-0459-71d1-9e6c-2128341ea36b'
            and receipt['old_epoch'] == 3, 'original transfer ancestry')
    require(all(receipt.get(k) is True for k in ('verified_single_successor', 'successor_verified_ready',
            'final_ack_dispatched', 'predecessor_allstop_after_event')), 'actual transfer/ACK flags')
    graph_directory = ROOT / 'coordination/research_hub_20261016/scientific_loop'
    require(Path(receipt['graph_directory']).resolve() == graph_directory.resolve(), 'same actual graph required')
    ack = receipt['actual_final_ack_dispatch_receipt']
    require(ack.get('isError') is False and isinstance(ack.get('content'), list), 'actual FINAL_ACK dispatch tool failure')
    destinations = []
    for item in ack['content']:
        if item.get('type') == 'text':
            value = json.loads(item['text'])
            if isinstance(value, dict) and 'threadId' in value:
                destinations.append(value['threadId'])
    require(destinations and all(v == OWNER for v in destinations), 'actual FINAL_ACK destination')
    event = cert['owner_transfer_event']
    body = {k:v for k,v in event.items() if k != 'hash'}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'),
                            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    require(event['hash'] == digest and event['event']['op'] == 'OWNER_TRANSFER'
            and event['seq'] == 224 and event['prev_hash'] == receipt['prior_journal_head']
            and event['owner'] == receipt['old_actual_owner'] and event['owner_epoch'] == receipt['old_epoch'], 'actual transfer event digest/chain')
    payload = event['event']['payload']
    require((payload['new_owner'], payload['new_epoch']) == (OWNER, 4), 'actual event destination/epoch')
    event_pin = payload['receipt_pin']
    require(Path(event_pin['path']).resolve() == receipt_path.resolve()
            and event_pin['sha256'] == cert['transfer_receipt']['sha256']
            and event_pin.get('bytes', receipt_path.stat().st_size) == receipt_path.stat().st_size, 'journal original receipt pin')
    from tools.research_hub_20261016 import scientific_loop_graph as engine
    require(Path(engine.__file__).resolve() == engine_path.resolve(), 'canonical graph engine origin')
    replay = engine.ScientificGraph(graph_directory).read()  # read-only deterministic full hash-chain replay
    require((replay['owner'], replay['owner_epoch']) == (OWNER, 4), 'stale journal execution lease')
    require(replay['events'].get(event['event_id']) == engine.digest(event['event']), 'transfer event absent from same journal')
    actual = None
    with (graph_directory / 'events.jsonl').open('rb') as stream:
        for line in stream:
            record = json.loads(line)
            if record['seq'] == 224:
                actual = record
                break
    require(actual == event, 'certificate transfer event differs from original same-journal bytes')
    return dict(owner=OWNER, epoch=4, authority_event_sha256=event['hash'],
                original_receipt_sha256=event_pin['sha256'], actual_ack_destination=destinations[0],
                current_revision=replay['revision'], graph_writes=0)


def check_sources(pins):
    for rec in pins:
        pin(rec)


def read_card(relative, sha, constructed=False):
    p = path(relative)
    require(Q.sha(p) == sha, 'external prospective card SHA')
    c = read_json(p)
    finite_json(c)
    identity(c, constructed)
    require(c['status'] == ('CONSTRUCTED_ONLY' if constructed else 'ROOT_FROZEN_NEW_ADAPTIVE')
            and c['root_execution_approved'] is True, 'card not released')
    out = path(c['output'])
    require(out.is_relative_to(ROOT / 'work'), 'private work output only')
    if constructed:
        require(out.is_relative_to(path(CONSTRUCTED)) and p.is_relative_to(path(CONSTRUCTED)), 'constructed namespace only')
    require(c['cases'] == list(CASES) and set(c['folds']) == set(CASES), 'all3 fixed inventory')
    require(c['seed'] == 405 and c['roi'] == (2 if constructed else 36)
            and len(c['panel']) == (2 if constructed else 256), 'locked seed/ROI/panel')
    require(len(c['panel']) == len(set(c['panel'])), 'unique panel')
    require(0 < c['hard_seconds'] <= 14400 and 0 < c['fit_seconds'] <= c['hard_seconds']
            and 0 < c['query_seconds'] <= c['hard_seconds'], 'finite caps')
    require(set(c['sources']) == set(CASES) and all(isinstance(v, str) and v for v in c['sources'].values()), 'explicit source IDs')
    if not constructed:
        require(c['truth_audit']['path'] == 'work/research_hub_20261016/d405_fitting_payload_v039.json', 'direct frozen truth audit')
    ids = [a['id'] for a in c['arms']]
    require(len(ids) == len(set(ids)) and len(ids) >= 2
            and all(re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}', a) for a in ids), 'arm IDs')
    require(sum(a['role'] == 'candidate' for a in c['arms']) == 1
            and any(a['role'] == 'reference' for a in c['arms'])
            and all(a['role'] in ('candidate', 'reference', 'removal') for a in c['arms']), 'prespecified comparison roles')
    required = {str(Path(__file__).relative_to(ROOT)).replace('\\', '/'),
                'work/research_hub_20261016/d406_count_context_qualification_v041.py',
                'work/research_hub_20261016/d406_worker_contract_v042.py'}
    if not constructed:
        required.add('tools/research_hub_20261016/scientific_loop_graph.py')
    for a in c['arms']:
        require(re.fullmatch('[A-Za-z_]\\w*(\\.[A-Za-z_]\\w*)*', a['module']) is not None, 'canonical module name')
        required.add(a['module'].replace('.', '/') + '.py')
        require(isinstance(a['accepted_statuses'], list) and a['accepted_statuses'] and 'OPTIMIZATION_INCOMPLETE' not in a['accepted_statuses'], 'explicit qualified statuses')
        require(isinstance(a['diagnostic_bounds'], list), 'explicit model diagnostic bounds')
    require(required <= {r['path'] for r in c['source_pins']}, 'incomplete source pins')
    require(len({r['path'] for r in c['source_pins']}) == len(c['source_pins']), 'unique source pins')
    check_sources(c['source_pins'])
    for case in CASES:
        f = c['folds'][case]
        require(f['train'] == [x for x in CASES if x != case], 'patient split')
        if not constructed:
            require(f['packet']['path'] == PACKETS[case], 'immutable packet location')
        else:
            require(path(f['packet']['path']).is_relative_to(path(CONSTRUCTED)), 'constructed packet only')
        pin(f['packet'])
    c['_sha'] = sha
    return c


def packet(card, case):
    import numpy as np
    f = card['folds'][case]
    z = load_npz(pin(f['packet']))
    expected = {'panel', 'mean', 'scale'}
    for c in CASES:
        expected.update(c + '_' + k for k in ('ids', 'x', 'positions'))
        if c != case:
            expected.update((c + '_y', c + '_mask'))
    require(set(z) == expected, 'fold packet inventory / held target exclusion')
    require(z['panel'].tolist() == card['panel'], 'ordered panel')
    require(set(f['array_sha256']) == {'panel', 'mean', 'scale', *(x + '_ids' for x in CASES)}, 'pinned ancestry inventory')
    for k, v in f['array_sha256'].items():
        require(array_sha(z[k]) == v, 'packet ancestor ' + k)
    require(np.isfinite(z['mean']).all() and np.isfinite(z['scale']).all()
            and (z['scale'] > 0).all() and z['mean'].shape == z['scale'].shape, 'train-only scaler')
    require(f['normalization_fitting_cases'] == f['train'], 'scale fitting patients')
    d = None
    for c in CASES:
        ids, x, pos = (z[c + '_' + k] for k in ('ids', 'x', 'positions'))
        require(ids.shape == (card['roi'],) and len(set(ids.tolist())) == len(ids), 'ordered unique H IDs')
        require(ids.dtype.kind in 'US' and x.ndim == 2 and x.shape[0] == len(ids)
                and pos.shape == (len(ids), 2) and np.isfinite(x).all() and np.isfinite(pos).all(), 'H shape/finite')
        d = x.shape[1] if d is None else d
        require(x.shape[1] == d and z['mean'].shape == (d - 2,), 'common H dimension and raw-feature scaler')
        z[c + '_raw_x'] = x[:, :d-2] * z['scale'] + z['mean']
        require(np.isfinite(z[c + '_raw_x']).all(), 'finite reconstructed raw H')
        if c != case:
            y, mask = z[c + '_y'], z[c + '_mask']
            require(y.shape == mask.shape == (len(ids), len(card['panel'])) and mask.dtype == np.bool_, 'counts/mask shape')
            v = y[mask]
            require(len(v) > 0 and np.isfinite(v).all() and (v >= 0).all() and np.equal(v, np.floor(v)).all(), 'native observed counts including zeros')
    return z


def qualified(report, arm):
    finite_json(report)
    require(report.get('status') in arm['accepted_statuses'], 'OPTIMIZATION_INCOMPLETE or unqualified report')
    for bound in arm['diagnostic_bounds']:
        v = report
        for part in bound['path'].split('.'):
            v = v[part]
        require(type(v) in (int, float) and math.isfinite(v), 'finite diagnostic ' + bound['path'])
        require(('max' not in bound or v <= bound['max']) and ('min' not in bound or v >= bound['min']), 'diagnostic failed ' + bound['path'])


def worker(spec_path, spec_sha):
    import numpy as np
    require(Q.sha(spec_path) == spec_sha, 'worker spec SHA')
    s = read_json(spec_path)
    require(s['parent_pid'] == os.getppid(), 'supervised parent')
    identity(s, s['constructed'])
    check_sources(s['source_pins'])
    require(time.monotonic() < s['deadline'] and Q.host_available_bytes() >= 2 * Q.GIB, 'worker admission')
    module = importlib.import_module(s['arm']['module'])
    expected = path(s['arm']['module'].replace('.', '/') + '.py')
    require(Path(module.__file__).resolve() == expected.resolve(), 'canonical module origin')
    directory = spec_path.parent
    inp = load_npz(pin(s['input']))
    if s['phase'] == 'fit':
        fields = []
        for c in s['train']:
            fields.append(dict(case=c, source=s['sources'][c], ids=tuple(inp[c + '_ids'].tolist()),
                               x=inp[c + '_x'], raw_x=inp[c + '_raw_x'], positions=inp[c + '_positions'], y=inp[c + '_y'], mask=inp[c + '_mask']))
        state, report = module.fit(fields, s['arm']['config'])
        qualified(report, s['arm'])
        require(set(state) == {'arrays', 'meta'} and isinstance(state['arrays'], dict), 'deployment state schema')
        finite_json(state['meta'])
        require(all(re.fullmatch('[A-Za-z][A-Za-z0-9_]*', k) for k in state['arrays']), 'safe state keys')
        for a in state['arrays'].values():
            require(isinstance(a, np.ndarray) and a.dtype.kind in 'biuf' and a.ndim <= 4
                    and np.isfinite(a).all(), 'finite numeric deployment arrays')
        rec = save_npz(directory / 'state_arrays.npz', **state['arrays'])
        Q.atomic_json(directory / 'state_meta.json', state['meta'])
        Q.atomic_json(directory / 'fit_result.json', dict(status='QUALIFIED_RETURNED_MODEL', report=report,
                      arrays=rec, meta_sha256=Q.sha(directory / 'state_meta.json'), memory=Q.stdlib_memory()))
    else:
        require(set(inp) == {'ids', 'x', 'raw_x', 'positions'}, 'H-only query file')
        # Replacing fit is an additional accidental-refit tripwire; no training payload is loaded.
        def nofit(*args, **kwargs):
            raise RuntimeError('saved-only query forbids fit')
        module.fit = nofit
        arrays = load_npz(pin(s['state_arrays']))
        meta = read_json(pin(s['state_meta']))
        h = dict(case=s['case'], ids=tuple(inp['ids'].tolist()), x=inp['x'], raw_x=inp['raw_x'], positions=inp['positions'])
        pred = np.asarray(module.predict(dict(arrays=arrays, meta=meta), h, s['arm']['config']))
        require(pred.shape == (len(h['ids']), len(s['panel'])) and pred.dtype.kind in 'fiu'
                and np.isfinite(pred).all() and (pred >= 0).all(), 'finite native nonnegative prediction')
        rec = save_npz(directory / 'prediction.npz', prediction=pred, ids=inp['ids'], panel=np.asarray(s['panel']))
        Q.atomic_json(directory / 'prediction_seal.json', dict(status='H_ONLY_SEALED', case=s['case'], arm=s['arm']['id'],
                      card_sha256=s['card_sha256'], artifact=rec, memory=Q.stdlib_memory()))
    require(time.monotonic() < s['deadline'], 'worker over deadline')
    return 0


def run(card, constructed=False):
    import numpy as np
    out = path(card['output'])
    require(not out.exists(), 'NEW output only; no overwrite/retry')
    require(Q.host_available_bytes() >= 2 * Q.GIB, 'OS reserve')
    out.mkdir(parents=True)
    Q.atomic_json(out / 'card.json', {k: v for k, v in card.items() if k != '_sha'})
    end = time.monotonic() + card['hard_seconds']
    phases = []
    try:
        for case in CASES:
            z = packet(card, case)
            fold = card['folds'][case]
            fd = out / case
            fd.mkdir()
            qpath = fd / 'query_h.npz'
            save_npz(qpath, **{k: z[case + '_' + k] for k in ('ids', 'x', 'raw_x', 'positions')})
            tpath = fd / 'train.npz'
            save_npz(tpath, **{c + '_' + k: z[c + '_' + k] for c in fold['train'] for k in ('ids', 'x', 'raw_x', 'positions', 'y', 'mask')})
            del z
            for arm in card['arms']:
                for phase in ('fit', 'query'):
                    identity(card, constructed)
                    check_sources(card['source_pins'])
                    pd = fd / (arm['id'] + '_' + phase)
                    pd.mkdir()
                    deadline = min(end, time.monotonic() + card[('fit_seconds' if phase == 'fit' else 'query_seconds')])
                    require(deadline > time.monotonic() and Q.host_available_bytes() >= 2 * Q.GIB, 'phase admission')
                    inp = tpath if phase == 'fit' else qpath
                    spec = dict(owner=card['owner'], epoch=card['epoch'], constructed=constructed,
                                parent_pid=os.getpid(), deadline=deadline, phase=phase, case=case,
                                train=fold['train'], sources=card['sources'], panel=card['panel'], arm=arm,
                                source_pins=card['source_pins'], card_sha256=card['_sha'],
                                input=dict(path=inp.relative_to(ROOT).as_posix(), sha256=Q.sha(inp)))
                    if not constructed:
                        spec['execution_identity'] = card['execution_identity']
                    if phase == 'query':
                        fitdir = fd / (arm['id'] + '_fit')
                        fitres = read_json(fitdir / 'fit_result.json')
                        require(fitres['status'] == 'QUALIFIED_RETURNED_MODEL', 'fit qualification')
                        qualified(fitres['report'], arm)
                        spec['state_arrays'] = dict(path=(fitdir / 'state_arrays.npz').relative_to(ROOT).as_posix(), sha256=fitres['arrays']['sha256'])
                        spec['state_meta'] = dict(path=(fitdir / 'state_meta.json').relative_to(ROOT).as_posix(), sha256=fitres['meta_sha256'])
                    sp = pd / 'worker_spec.json'
                    Q.atomic_json(sp, spec)
                    command = [sys.executable, '-B', '-m', 'work.research_hub_20261016.d407_minimum_runner_v043b',
                               '--mode', 'worker', '--spec', sp.relative_to(ROOT).as_posix(), '--sha', Q.sha(sp)]
                    result = Q.supervise(command, pd, deadline, 3 * Q.GIB, 2 * Q.GIB)
                    phases.append(dict(case=case, arm=arm['id'], phase=phase, **result))
                    require(result['status'] == 'CHILD_EXITED' and result['returncode'] == 0, 'child terminal failure; no next phase')
        seals = collect_seals(card)
        Q.atomic_json(out / 'all_predictions_sealed.json', dict(status='ALL_ARMS_ALL3_SEALED', card_sha256=card['_sha'], seals=seals))
        terminal = dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ', phases=phases, constructed_only=constructed,
                        scientific_evidence=False, goal_status='BOTH_ACTIVE_UNPROVEN')
    except BaseException as exc:
        terminal = dict(status='TERMINAL_NO_SCORE', phases=phases, error=repr(exc), constructed_only=constructed, scientific_evidence=False)
    Q.atomic_json(out / 'supervisor_terminal.json', terminal)
    return terminal


def collect_seals(card):
    seals = []
    for case in CASES:
        for arm in card['arms']:
            d = path(card['output']) / case / (arm['id'] + '_query')
            p = d / 'prediction_seal.json'
            s = read_json(p)
            require((s['status'], s['case'], s['arm'], s['card_sha256']) ==
                    ('H_ONLY_SEALED', case, arm['id'], card['_sha']), 'seal identity')
            require(s['artifact']['file'] == 'prediction.npz' and Q.sha(d / 'prediction.npz') == s['artifact']['sha256'], 'prediction bytes')
            z = load_npz(d / 'prediction.npz')
            require(set(z) == {'prediction', 'ids', 'panel'} and z['panel'].tolist() == card['panel']
                    and array_sha(z['ids']) == card['folds'][case]['array_sha256'][case + '_ids'], 'sealed ID/panel order')
            require(z['prediction'].shape == (card['roi'], len(card['panel'])), 'sealed prediction shape')
            seals.append(dict(case=case, arm=arm['id'], seal_sha256=Q.sha(p), prediction_sha256=s['artifact']['sha256']))
    return seals


def aggregate(risks, arms):
    means = {a['id']: math.fsum(risks[c][a['id']] for c in CASES) / len(CASES) for a in arms}
    candidate = next(a['id'] for a in arms if a['role'] == 'candidate')
    refs = [a['id'] for a in arms if a['role'] == 'reference']
    winner = min(refs, key=lambda a: means[a])
    require(means[winner] > 0, 'relative gain undefined at zero reference risk')
    return dict(patient_mean_risks=means, strongest_reference=winner,
                gain=1 - means[candidate] / means[winner], endpoint='1-mean_patient_C/min_reference_mean_patient_R')


def score(card, constructed=False):
    import numpy as np
    out = path(card['output'])
    barrier = read_json(out / 'all_predictions_sealed.json')
    require(barrier == dict(status='ALL_ARMS_ALL3_SEALED', card_sha256=card['_sha'], seals=collect_seals(card)), 'global seal barrier')
    # All seals verified above, before opening ANY original query truth metadata/file.
    sd = out / 'score'
    sd.mkdir()  # once-only; failed score evidence is preserved
    require(Q.host_available_bytes() >= 2 * Q.GIB, 'OS reserve before score')
    audit = read_json(pin(card['truth_audit']))
    risks = {}
    records = {}
    for case in CASES:
        d = out / case / (card['arms'][0]['id'] + '_query')
        first = load_npz(d / 'prediction.npz')
        target = next(x for x in audit['cases'] if x['case_id'] == case)['converted_assay']
        if constructed:
            require(all(path(r['path']).is_relative_to(path(CONSTRUCTED)) for r in [target['metadata'], *target['files'].values()]), 'invented truth only')
        meta = read_json(pin(target['metadata']))
        ri = {v: i for i, v in enumerate(meta['support_ids'])}
        gi = {v: i for i, v in enumerate(meta['gene_ids'])}
        ix = np.ix_([ri[i] for i in first['ids'].tolist()], [gi[g] for g in first['panel'].tolist()])
        values = {}
        for role in ('counts', 'observed'):
            a = np.load(pin(target['files'][role]), mmap_mode='r', allow_pickle=False)
            values[role] = np.array(a[ix], copy=True)
            del a
        y, mask = values['counts'], values['observed']
        require(mask.dtype == np.bool_ and y.shape == mask.shape and mask.any(), 'truth mask')
        v = y[mask]
        require(np.isfinite(v).all() and (v >= 0).all() and np.equal(v, np.floor(v)).all(), 'raw native truth')
        saved = dict(y=y, mask=mask, ids=first['ids'], panel=first['panel'])
        risks[case] = {}
        for arm in card['arms']:
            pred = load_npz(out / case / (arm['id'] + '_query') / 'prediction.npz')['prediction']
            require(np.isfinite(pred).all() and (pred >= 0).all(), 'finite predictions')
            saved['pred_' + arm['id']] = pred
            risks[case][arm['id']] = float(np.mean((pred[mask] - y[mask]) ** 2))
        rec = save_npz(sd / (case + '_saved.npz'), **saved)
        records[case] = dict(**rec, observed=int(mask.sum()), measured_zeros=int((v == 0).sum()))
    result = dict(status='CONSTRUCTED_ONLY' if constructed else 'ADAPTIVE_SMALL_ROI_PATIENT_GROUPED_RESULT',
                  card_sha256=card['_sha'], arms=card['arms'], risks=risks, saved=records,
                  **aggregate(risks, card['arms']), full_goals='BOTH_ACTIVE_UNPROVEN')
    Q.atomic_json(sd / 'result.json', result)
    return result


def recheck(output):
    """Only saved package + result; no cards/original input/model import."""
    import numpy as np
    sd = path(output) / 'score'
    result = read_json(sd / 'result.json')
    risks = {}
    for case in CASES:
        rec = result['saved'][case]
        require(rec['file'] == case + '_saved.npz', 'saved file identity')
        p = sd / rec['file']
        require(Q.sha(p) == rec['sha256'], 'saved bytes')
        z = load_npz(p)
        mask = z['mask']
        require(mask.dtype == np.bool_ and int(mask.sum()) == rec['observed']
                and int((z['y'][mask] == 0).sum()) == rec['measured_zeros'], 'saved mask/zero inventory')
        risks[case] = {}
        for a in result['arms']:
            # Scalar subtraction and fsum are independent of NumPy mean/square reduction.
            pairs = zip(z['pred_' + a['id']][mask].tolist(), z['y'][mask].tolist())
            r = math.fsum((float(p) - float(y)) ** 2 for p, y in pairs) / int(mask.sum())
            require(math.isclose(r, result['risks'][case][a['id']], rel_tol=1e-12, abs_tol=1e-12), 'saved risk arithmetic')
            risks[case][a['id']] = r
    agg = aggregate(risks, result['arms'])
    require(agg['strongest_reference'] == result['strongest_reference']
            and math.isclose(agg['gain'], result['gain'], rel_tol=1e-12, abs_tol=1e-12), 'saved aggregate arithmetic')
    return dict(status='SAVED_ONLY_FSUM_PASS', risks=risks, **agg, refit=False, original_input_reads=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=('run', 'score', 'recheck', 'worker'))
    p.add_argument('--card'); p.add_argument('--sha'); p.add_argument('--spec'); p.add_argument('--output')
    p.add_argument('--constructed-only', action='store_true')
    a = p.parse_args()
    if a.mode == 'worker':
        return worker(path(a.spec), a.sha)
    if a.mode == 'recheck':
        print(json.dumps(recheck(a.output), allow_nan=False)); return 0
    card = read_card(a.card, a.sha, a.constructed_only)
    result = run(card, a.constructed_only) if a.mode == 'run' else score(card, a.constructed_only)
    print(json.dumps(result, allow_nan=False))
    return 0 if a.mode == 'score' or result['status'] == 'ALL_PREDICTIONS_SEALED_NO_TRUTH_READ' else 2


if __name__ == '__main__':
    raise SystemExit(main())
