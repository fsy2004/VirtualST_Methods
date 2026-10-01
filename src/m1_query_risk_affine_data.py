"""Root-owned prospective card validation and immutable historical-control reuse."""
from pathlib import Path
import json
from src.m1_her2st_encoder import ROOT, digest
from src.m1_her2st_geometry import SECTIONS
from src.m1_bounded_partition_data import (
    ARMS as BND_ARMS, OLD_PRIMARY, SQUARE_MENU, CE_MENU, INPUT_CONTRACT,
    OLD_MENU, cached_records, verify_measurement, load_images, load_truths)

QUERY_ARMS = ('QUERY_RISK_AFFINE_OFFSET', 'NORM_REPORT_AFFINE_OFFSET',
              'NATIVE_ONLY_AFFINE_OFFSET', 'REPORT_ONLY_AFFINE_OFFSET',
              'CGL_AFFINE_OFFSET', 'CGL_AFFINE_ZERO_OFFSET')
ARMS = QUERY_ARMS + BND_ARMS
PRIMARY = OLD_PRIMARY + BND_ARMS + QUERY_ARMS[1:]
JOINT_MENU = tuple({'alpha': a, 'component_weight': q}
                  for a in (.01, 1.) for q in (1., 10.))
SINGLE_MENU = tuple({'alpha': a, 'component_weight': None}
                   for a in (.001, .01, .1, 1.))
GATE = {'minimum_available_patients': 5, 'minimum_relative_mse_gain': .1,
        'minimum_win_fraction': .6}
FUTILITY = {'fixed_rival': 'ROW_RESIDUAL', 'valid_patients': ['A1','B1','D1','E1','F1','G2'],
            'patient_order': list(SECTIONS), 'conservative_mse_buffer': 1e-12,
            'uncomputed_slots': 'UNKNOWN', 'numerical_failure_priority': True}


def menu_for(arm):
    if arm in ('NATIVE_ONLY_AFFINE_OFFSET', 'REPORT_ONLY_AFFINE_OFFSET'):
        return SINGLE_MENU
    if arm in QUERY_ARMS:
        return JOINT_MENU
    if arm == 'CE16_NATIVE_ONLY':
        return CE_MENU
    if arm in BND_ARMS:
        return SQUARE_MENU
    raise ValueError('Outside prospective thirteen fresh arms')


def validate_card(card_path):
    path = Path(card_path).resolve()
    expected_dir = (ROOT/'experiments/M1_QUERY_RISK_AFFINE_REAL_V1').resolve()
    if path.parent != expected_dir or path.name != 'card_v001.json':
        raise ValueError('Exact new card path required; no historical card replay')
    card = json.loads(path.read_text(encoding='utf-8-sig'))
    if (card.get('status') != 'FROZEN_BEFORE_RNA' or
        card.get('kind') != 'ADAPTIVE_PATIENT_HELDOUT_QUERY_RISK_AFFINE_COMPARISON' or
        card.get('sections') != list(SECTIONS) or card.get('markers') != ['CD3D','TRAC'] or
        card.get('scale') != 5000 or card.get('invocations') != 1 or
        card.get('scientific_retries') != 0 or
        card.get('output_dir') != 'experiments/M1_QUERY_RISK_AFFINE_REAL_V1/run01'):
        raise ValueError('Exact prospective query-risk card required')
    if tuple(card.get('arms', ())) != ARMS or tuple(card.get('primary_rivals', ())) != PRIMARY:
        raise ValueError('Thirteen fresh arms and nineteen required rivals fixed')
    if card.get('menus') != {a: list(menu_for(a)) for a in ARMS}:
        raise ValueError('Four equal tuning opportunities changed')
    if card.get('tau') != .5 or card.get('report_units') != 'q/c_F; c_F=mean_available_F_operator_squared_norm':
        raise ValueError('Prospective common offset/unit conversion changed')
    if card.get('tuning_recipient') != {p: ('B1' if p=='A1' else 'A1') for p in SECTIONS}:
        raise ValueError('Whole-patient roles changed')
    if card.get('primary_gate') != GATE or card.get('futility') != FUTILITY:
        raise ValueError('Primary gate/patient order/futility changed')
    fixed = {'unique_supervised_fit_cap': 468, 'task_scoped_fit_cap': 520,
             'opportunity_slot_cap': 520, 'inner_option_cap': 416,
             'outer_selection_cap': 104, 'preparation_group_cap': 30}
    if any(card.get(k) != v for k, v in fixed.items()):
        raise ValueError('Fresh finite operation budget changed')
    for rel, expected in card['source_locks'].items():
        if digest(ROOT/rel) != expected:
            raise ValueError('Source/input/result lock mismatch:'+rel)
    required_new = ['src/m1_query_risk_affine.py', 'src/m1_query_risk_affine_data.py',
        'src/run_m1_query_risk_affine_real.py', 'src/m1_bounded_partition_learner_v2.py',
        'protocols/M1_QUERY_RISK_AFFINE_IMPLEMENTATION_v001.md',
        'protocols/M1_QUERY_RISK_AFFINE_REAL_v001.md',
        'workstreams/method_innovation/reconstruction_20261001/QUERY_RISK_AFFINE_SOURCE_REVIEW_v001.json',
        'workstreams/method_innovation/reconstruction_20261001/QUERY_RISK_AFFINE_RESOURCE_BUDGET_v001.json']
    if any(p not in card['source_locks'] for p in required_new):
        raise ValueError('New implementation/review/protocol locks incomplete')
    budget = json.loads((ROOT/required_new[-1]).read_text(encoding='utf-8-sig'))
    for name in ('wall_cap_seconds','cpu_cap_seconds','memory_cap_bytes','output_cap_bytes',
                 'numerical_call_caps'):
        if card.get(name) != budget[name]:
            raise ValueError('Independently reviewed resource budget changed:'+name)
    old_path = ROOT/card['reuse']['old_card']
    old = json.loads(old_path.read_text(encoding='utf-8-sig'))
    required_reuse = [card['reuse']['old_card']] + [card['reuse']['old_output_dir']+'/'+k+'.json'
        for k in ('summary','measurement','patient_losses','selection_journal','prediction_journal','fit_journal')]
    required_reuse += card['reuse']['audit_paths']
    if len(card['reuse']['audit_paths']) != 2 or any(p not in card['source_locks'] for p in required_reuse):
        raise ValueError('Historical card/journal/audit pins incomplete')
    if old.get('kind') != 'ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON' or old.get('status') != 'FROZEN_BEFORE_RNA':
        raise ValueError('Wrong historical complete comparison')
    if any(card[k] != old[k] for k in INPUT_CONTRACT):
        raise ValueError('Cached input/measurement/role semantics changed')
    if old['configurations'] != OLD_MENU or tuple(old['primary_rivals']) != tuple(card['reuse']['original_primary_rivals']):
        raise ValueError('Historical opportunities/requiredness changed')
    if not set(OLD_PRIMARY) <= set(old['primary_rivals']):
        raise ValueError('Missing historical primary floor')
    for rel, h in old['source_locks'].items():
        if card['source_locks'].get(rel) != h:
            raise ValueError('Historical source/input lock missing:'+rel)
    for rel, h in card['reuse']['cached_array_locks'].items():
        if digest(ROOT/rel) != h:
            raise ValueError('Cached field/snapshot bytes changed:'+rel)
    return path, card
