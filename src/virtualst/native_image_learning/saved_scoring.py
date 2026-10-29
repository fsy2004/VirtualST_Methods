"""Independent saved-artifact arithmetic. No scientific imports or input loaders.

JSON matrices avoid executable pickle/object-array formats. Size, paths, complete
inventories and identities are checked before residual arithmetic. A computational
pass here is only an adaptive-development metric, never independent confirmation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

FAMILIES = ('M', 'F', 'Q', 'K7')
SEEDS = (17, 41, 73)
FIT_IDS = ('A1', 'B1', 'C1', 'D1')
HELD_IDS = ('E1', 'F1', 'G2', 'H1')
MAX_JSON_BYTES = 128 * 1024**2


def read_json(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('saved JSON absent or exceeds bounded byte admission')
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError('duplicate JSON key')
            result[k] = v
        return result
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def resolve_saved(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root or Path(name).is_absolute():
        raise ValueError('artifact must remain within saved study')
    return path


def field_keys():
    return tuple(f'{family}/seed_{seed}/{case}' for family in FAMILIES
                 for seed in SEEDS for case in HELD_IDS) + tuple(
        f'{family}/ensemble/{case}' for family in FAMILIES for case in HELD_IDS) + tuple(
        f'C/constant/{case}' for case in HELD_IDS)


def fit_keys():
    return tuple(f'inner/{f}/{c}/{h}' for f in FAMILIES for c in (0, 1) for h in FIT_IDS) + tuple(
        f'final/{f}/{s}' for f in FAMILIES for s in SEEDS)


def validate_design(d):
    if d['resources'].get('qualification_policy_id')!='family_max11_margin2_v1' or d['resources'].get('qualification_updates')!=12:
        raise ValueError('frozen twelve-update family resource policy required')
    mode = d.get('execution_mode', 'REAL_ADAPTIVE')
    expected_steps = (2, 2) if mode == 'INVENTED_COMPUTATIONAL_ONLY' else (200, 600)
    if mode not in ('REAL_ADAPTIVE', 'INVENTED_COMPUTATIONAL_ONLY') or (d['resources']['inner_steps'], d['resources']['final_steps']) != expected_steps:
        raise ValueError('declared mode and finite fitting steps differ')
    if tuple(d['cohort']['fit_ids']) != FIT_IDS or tuple(d['cohort']['evaluation_ids']) != HELD_IDS:
        raise ValueError('fixed F4/H4 identities changed')
    genes = d['panel']['gene_ids']
    if len(genes) != 128 or len(set(genes)) != 128 or not all(isinstance(g, str) and g for g in genes):
        raise ValueError('fixed ordered 128 gene panel required')
    if tuple(d['tuning']['final_seeds']) != SEEDS or d['tuning']['seed'] != 41 or d['tuning']['configurations_per_family'] != 2:
        raise ValueError('fixed seeds/configuration inventory changed')
    if tuple(d['primary']['eligible_families']) != FAMILIES or d['primary']['threshold_inclusive'] != .2:
        raise ValueError('prospective primary procedures/threshold changed')
    if len(set(d['cohort']['reported_groups'][c] for c in HELD_IDS)) != 4:
        raise ValueError('four distinct reported H groups required')
    if mode == 'INVENTED_COMPUTATIONAL_ONLY':
        expected = {c: 24 if c in FIT_IDS else 2 for c in (*FIT_IDS, *HELD_IDS)}
        if (d['cohort'].get('per_case_supports') != expected or
                (d['cohort'].get('fit_supports'), d['cohort'].get('evaluation_supports'), d['cohort'].get('all_supports')) != (96, 8, 104) or
                any(d['cohort']['reported_groups'][c] != 'INVENTED_REPORTED_GROUP_'+c for c in expected) or
                not d['cohort'].get('case_alias_provenance') or
                d['cohort'].get('source_provenance') != 'GENERATED_INVENTED_TSV_GEOMETRY_COUNTS_AND_PREFIXES_NOT_REAL_COHORT'):
            raise ValueError('invented fixture cohort size/group provenance differs')


def _matrix(value, rows, cols, *, truth=False, mask=None):
    if not isinstance(value, list) or len(value) != rows or any(not isinstance(r, list) or len(r) != cols for r in value):
        raise ValueError('saved matrix shape mismatch')
    for i, row in enumerate(value):
        for j, v in enumerate(row):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError('finite nonnegative numeric storage required')
            if truth and (v != int(v) or (not mask[i][j] and v != 0)):
                raise ValueError('integer raw counts and zero missing storage required')


def _axis(record, design, case):
    if record['case_id'] != case or record['gene_ids'] != design['panel']['gene_ids']:
        raise ValueError('case/panel mismatch')
    ids = record['native_ids']
    if not ids or len(ids) > 1000 or len(set(ids)) != len(ids) or not all(isinstance(x, str) and x for x in ids):
        raise ValueError('ordered unique bounded native IDs required')
    if design.get('execution_mode') == 'INVENTED_COMPUTATIONAL_ONLY' and len(ids) != design['cohort']['per_case_supports'][case]:
        raise ValueError('invented fixture axes differ from declared support inventory')
    if record['group_id'] != design['cohort']['reported_groups'][case] or record['observation_contract'] != design['observation_contract']:
        raise ValueError('group/count observation identity mismatch')
    if not record['full_domain_id'] or not record['canonical_C0_id'] or not record['coordinate_id'] or record['source_kind'] != 'native_index':
        raise ValueError('complete native domain identity required')


def _saved_mse(p):
    mask = p['observed']
    n = len(p['native_ids'])
    if len(mask) != n or any(len(r) != 128 or any(type(v) is not bool for v in r) for r in mask):
        raise ValueError('invalid saved fitting mask')
    _matrix(p['counts'], n, 128, truth=True, mask=mask)
    _matrix(p['mean'], n, 128)
    residuals = [(float(a)-float(b))**2 for pr, yr, mr in zip(p['mean'], p['counts'], mask) for a, b, m in zip(pr, yr, mr) if m]
    if not residuals:
        raise ValueError('empty inner fold')
    return math.fsum(residuals)/len(residuals)


def verify_prediction_seal(root, seal=None):
    """Read only saved files; authenticates the complete pre-truth publication."""
    root = Path(root)
    disk = read_json(root / 'prediction_seal.json')
    if seal is not None and seal != disk:
        raise ValueError('supplied seal differs from immutable disk publication')
    if disk['schema'] != 'virtualst.native_study.prediction_seal.v1':
        raise ValueError('unknown seal schema')
    artifacts = disk['artifacts']
    for name, h in artifacts.items():
        if len(h) != 64 or digest(resolve_saved(root, name)) != h:
            raise ValueError('saved artifact bytes changed: ' + name)
    if artifacts.get('design.json') != disk['design_sha256']:
        raise ValueError('unsealed design')
    design = read_json(root / 'design.json')
    validate_design(design)
    if set(disk['fields']) != set(field_keys()) or set(disk['fits']) != set(fit_keys()):
        raise ValueError('incomplete required 68 fields or 44 fits')
    fields = {}
    axes = {}
    for key, name in disk['fields'].items():
        if name not in artifacts:
            raise ValueError('unsealed field')
        r = read_json(resolve_saved(root, name))
        case = key.split('/')[-1]
        _axis(r, design, case)
        if r['field_key'] != key or not r['model_identity'] or not r['source_identity']:
            raise ValueError('prediction provenance/key absent')
        _matrix(r['mean'], len(r['native_ids']), 128)
        identity = {k: r[k] for k in ('native_ids', 'gene_ids', 'group_id', 'observation_contract', 'full_domain_id', 'canonical_C0_id', 'coordinate_id', 'source_kind')}
        if case in axes and identity != axes[case]:
            raise ValueError('prediction axes/identities differ across arms')
        axes[case] = identity
        fields[key] = r
    for f in FAMILIES:
        for case in HELD_IDS:
            values = [fields[f'{f}/seed_{s}/{case}']['mean'] for s in SEEDS]
            expected = [[math.fsum(float(x[i][j]) for x in values)/3 for j in range(128)] for i in range(len(values[0]))]
            if fields[f'{f}/ensemble/{case}']['mean'] != expected:
                raise ValueError('ensemble is not the fixed float64/fsum seed average')
    for key, name in disk['fits'].items():
        if name not in artifacts:
            raise ValueError('unsealed fit receipt')
        fit = read_json(resolve_saved(root, name))
        receipt, schedule = fit['receipt'], fit['schedule']
        steps = design['resources']['inner_steps' if key.startswith('inner/') else 'final_steps']
        if schedule['steps'] != steps or receipt['status'] != 'completed_finite_schedule' or receipt.get('failure') is not None or receipt['work']['steps_committed'] != steps or len(receipt['history']) != steps:
            raise ValueError('incomplete required finite schedule: ' + key)
        if schedule.get('max_retained_encoder_scenes',0) != design['resources'].get('max_retained_encoder_scenes',0):
            raise ValueError('fit did not use the frozen encoder graph policy')
        qualification=read_json(root/'qualification.json')
        phase='inner' if key.startswith('inner/') else 'final'
        price=qualification.get('family_fit_seconds',{}).get(fit['family'],{}).get(phase)
        if price is not None and schedule['max_seconds']!=price:
            raise ValueError('fit deadline differs from the sealed family resource price')
        if not (receipt.get('terminal_objective') or receipt.get('terminal_accepted_objective')):
            raise ValueError('missing accepted terminal objective')
        for name_key in ('checkpoint', 'training_state'):
            if fit[name_key] not in artifacts:
                raise ValueError('fit state not sealed')
        parts = key.split('/')
        expected_cases = [c for c in FIT_IDS if c != parts[3]] if parts[0] == 'inner' else list(FIT_IDS)
        expected_seed = 41 if parts[0] == 'inner' else int(parts[2])
        if fit['fit_key'] != key or fit['family'] != parts[1] or fit['fit_cases'] != expected_cases or fit['seed'] != expected_seed:
            raise ValueError('fit split/seed identity differs from prescribed scope')
        if set(receipt['fit_scene_ids']) != set(expected_cases):
            raise ValueError('learner fitting membership differs')
        if parts[0] == 'inner' and fit['config'] != int(parts[2]):
            raise ValueError('inner configuration identity differs')
        if schedule['normalization'] != 'identity' or schedule['tail_lr_factor'] != .01 or schedule['learning_rate'] != .001:
            raise ValueError('shared fitted preprocessing/tail learning opportunity differs')
        family = fit['family']
        if family in ('F','Q'):
            expected_tag = 'gaussian_shared_function' if family == 'F' else 'deterministic_quadratic_kernel'
            if receipt['model_family'] != expected_tag or schedule['mean_form'] != ('moments' if family == 'F' else 'quadratic') or schedule['objective'] != 'native' or schedule['eta'] != (.001,.01)[fit['config']]:
                raise ValueError('independent F/Q family/objective identity differs')
        elif schedule['objective'] != ('poisson_mean' if family == 'K7' and fit['config'] == 1 else 'native_mse'):
            raise ValueError('native family objective differs')
    if 'selection.json' not in artifacts or 'constant.json' not in artifacts:
        raise ValueError('selection/constant not sealed')
    selection = read_json(root/'selection.json')
    fitting_truth = {}
    for family in FAMILIES:
        risks = []
        for config in (0, 1):
            fold = []
            for case in FIT_IDS:
                name = f'inner_predictions/inner/{family}/{config}/{case}.json'
                if name not in artifacts:
                    raise ValueError('missing sealed required inner outcome')
                p = read_json(resolve_saved(root, name))
                _axis(p, design, case)
                fold.append(_saved_mse(p))
                signature = {k: p[k] for k in ('counts','observed','native_ids','gene_ids','group_id','observation_contract')}
                if case in fitting_truth and signature != fitting_truth[case]:
                    raise ValueError('fitting truth/mask changed across fits')
                fitting_truth[case] = signature
            risks.append(math.fsum(fold)/4)
        chosen = 1 if risks[1] < risks[0]-1e-12 else 0
        if selection['equal_fold_risks'][family] != risks or selection['configs'][family] != chosen:
            raise ValueError('saved selection does not reproduce F-only rule')
        for seed in SEEDS:
            fit = read_json(resolve_saved(root, disk['fits'][f'final/{family}/{seed}']))
            if fit['config'] != chosen:
                raise ValueError('final fit did not use F-only selected configuration')
    nums, dens = [[] for _ in range(128)], [[] for _ in range(128)]
    for p in fitting_truth.values():
        count = sum(v for r in p['observed'] for v in r)
        if count == 0:
            raise ValueError('empty fitting group')
        weight = 1/(4*count)
        for yr, mr in zip(p['counts'], p['observed']):
            for j, (v, m) in enumerate(zip(yr, mr)):
                if m:
                    nums[j].append(weight*float(v))
                    dens[j].append(weight)
    if any(not v for v in dens):
        raise ValueError('unsupported fixed panel gene')
    constant = [math.fsum(n)/math.fsum(v) for n, v in zip(nums, dens)]
    if read_json(root/'constant.json')['mean'] != constant:
        raise ValueError('saved constant does not reproduce fitting-only calibration')
    for case in HELD_IDS:
        if fields[f'C/constant/{case}']['mean'] != [constant for _ in fields[f'C/constant/{case}']['native_ids']]:
            raise ValueError('constant prediction differs from fitted constant')
    return disk


def saved_score(root):
    """Independent Python binary64 residuals/fsum; no fitting or input reopen."""
    root = Path(root)
    seal = verify_prediction_seal(root)
    d = read_json(root / 'design.json')
    truth_seal = read_json(root / 'truth_seal.json')
    if truth_seal['prediction_seal_sha256'] != digest(root / 'prediction_seal.json') or set(truth_seal['cases']) != set(HELD_IDS):
        raise ValueError('truth not bound to complete prediction seal')
    truths = {}
    for case, entry in truth_seal['cases'].items():
        path = resolve_saved(root, entry['path'])
        if digest(path) != entry['sha256']:
            raise ValueError('truth bytes changed')
        t = read_json(path)
        _axis(t, d, case)
        mask = t['observed']
        if not isinstance(mask, list) or len(mask) != len(t['native_ids']) or any(not isinstance(r, list) or len(r) != 128 or any(type(v) is not bool for v in r) for r in mask):
            raise ValueError('explicit bool mask required')
        _matrix(t['counts'], len(mask), 128, truth=True, mask=mask)
        if not any(v for r in mask for v in r):
            raise ValueError('empty evaluation truth')
        truths[case] = t
    all_risks = {}
    for key, name in seal['fields'].items():
        p = read_json(resolve_saved(root, name))
        t = truths[p['case_id']]
        for k in ('native_ids', 'gene_ids', 'group_id', 'observation_contract', 'full_domain_id', 'canonical_C0_id', 'coordinate_id', 'source_kind'):
            if p[k] != t[k]:
                raise ValueError('truth/prediction identity mismatch: ' + k)
        residuals = [(float(a)-float(b))**2 for pr, tr, mr in zip(p['mean'], t['counts'], t['observed']) for a, b, m in zip(pr, tr, mr) if m]
        risk = math.fsum(residuals)/len(residuals)
        if not math.isfinite(risk):
            raise ValueError('nonfinite binary64 risk')
        all_risks[key] = risk
    groups = {f: {c: all_risks[f'{f}/ensemble/{c}'] for c in HELD_IDS} for f in FAMILIES}
    groups['C'] = {c: all_risks[f'C/constant/{c}'] for c in HELD_IDS}
    risks = {f: math.fsum(row.values())/4 for f, row in groups.items()}
    if d.get('execution_mode') == 'INVENTED_COMPUTATIONAL_ONLY':
        return dict(schema='virtualst.native_study.saved_audit.v1', computational_complete=True,
                    all_field_invented_risks=all_risks,
                    prediction_seal_sha256=digest(root/'prediction_seal.json'),
                    interpretation='INVENTED_COMPUTATIONAL_ONLY_NO_EFFICACY_OR_METRIC_PASS',
                    arithmetic='binary64 residuals; math.fsum observed-entry sums')
    winner = min(FAMILIES, key=lambda f: (risks[f], FAMILIES.index(f)))
    refs = tuple(f for f in (*FAMILIES, 'C') if f != winner)
    reference = min(refs, key=lambda f: (risks[f], (*FAMILIES, 'C').index(f)))
    primary = None if risks[reference] == 0 else 1-risks[winner]/risks[reference]
    secondary = None if any(groups[reference][c] == 0 for c in HELD_IDS) else math.fsum(1-groups[winner][c]/groups[reference][c] for c in HELD_IDS)/4
    return dict(schema='virtualst.native_study.saved_audit.v1', winner=winner, reference=reference,
                primary_improvement=primary, mean_case_relative_improvement=secondary,
                equal_group_risks=risks, per_group_risks=groups, all_field_risks=all_risks,
                prediction_seal_sha256=digest(root/'prediction_seal.json'),
                metric_pass=primary is not None and primary >= .2,
                interpretation='ADAPTIVE_DEVELOPMENT_ONLY_NOT_INDEPENDENT_CONFIRMATION',
                arithmetic='binary64 residuals; math.fsum observed-entry and equal-group sums')
