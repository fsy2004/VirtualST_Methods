"""Root-owned prospective joint-metric card and immutable SOFT reuse.

No automatic card construction or execution. Full input arrays remain behind a
separate frozen card; historical partial QR outputs are never reused numerically.
"""
from pathlib import Path
import json
from src.m1_her2st_encoder import ROOT, digest
from src.m1_her2st_geometry import SECTIONS
from src.m1_bounded_partition_data import (
    ARMS as BND_ARMS, OLD_PRIMARY, INPUT_CONTRACT, OLD_MENU,
    cached_records, verify_measurement, load_images, load_truths)
from src.m1_query_risk_affine_data import (
    QUERY_ARMS, menu_for as old_menu_for, GATE, FUTILITY)

FULL_ARMS = ('JOINT_METRIC_FIELD', 'FULL_UNIFORM_RAW',
             'FULL_NORMALIZED_REPORT', 'FULL_NATIVE_ONLY',
             'FULL_REPORT_ONLY', 'FULL_CGL', 'FULL_CENTERED_ALIGNMENT',
             'FULL_SPARSE_ELASTIC', 'FULL_IMAGE_INTERACTION',
             'FULL_IMAGE_GAUSSIAN', 'DIRECT_FULL_REPORT')
JOINT_ARMS = FULL_ARMS[:6]
CONTROL_ARMS = FULL_ARMS[6:]
ARMS = FULL_ARMS + QUERY_ARMS + BND_ARMS
PRIMARY = FULL_ARMS[1:] + OLD_PRIMARY + BND_ARMS + QUERY_ARMS
SINGLE_MENU = tuple({'alpha': a} for a in (.001, .01, .1, 1.))
FIXED_COUNTS = {'unique_supervised_fit_cap': 864,
                'task_scoped_fit_cap': 960, 'opportunity_slot_cap': 960,
                'inner_option_cap': 768, 'outer_selection_cap': 192,
                'preparation_group_cap': 45}


def menu_for(arm):
    if arm in FULL_ARMS:
        return SINGLE_MENU
    if arm in QUERY_ARMS or arm in BND_ARMS:
        return old_menu_for(arm)
    raise ValueError('Outside the new fixed twenty-four fresh arms')


def validate_card(card_path):
    path = Path(card_path).resolve()
    expected = (ROOT/'experiments/M1_JOINT_METRIC_FIELD_REAL_V1').resolve()
    if path.parent != expected or path.name != 'card_v001.json':
        raise ValueError('One exact prospective joint-metric card required')
    card = json.loads(path.read_text(encoding='utf-8-sig'))
    if (card.get('status') != 'FROZEN_BEFORE_RNA' or
        card.get('kind') != 'ADAPTIVE_PATIENT_HELDOUT_JOINT_METRIC_FIELD_COMPARISON' or
        card.get('sections') != list(SECTIONS) or
        card.get('markers') != ['CD3D', 'TRAC'] or card.get('scale') != 5000 or
        card.get('invocations') != 1 or card.get('scientific_retries') != 0 or
        card.get('output_dir') != 'experiments/M1_JOINT_METRIC_FIELD_REAL_V1/run01'):
        raise ValueError('Fixed joint-metric card identity changed')
    if tuple(card.get('arms', ())) != ARMS or tuple(card.get('primary_rivals', ())) != PRIMARY:
        raise ValueError('Twenty-four fresh arms and thirty required rivals fixed')
    if card.get('menus') != {a: list(menu_for(a)) for a in ARMS}:
        raise ValueError('Fixed four opportunities changed')
    if (card.get('tau') != .5 or
        card.get('full_feature_columns') != ['encoder_0_767', 'depth_nan_to_zero',
                                            'anchored_tumor', 'tumor', 'stroma'] or
        card.get('full_feature_preprocessing') != 'F_valid_native_patient_equal_mean_RMS_exact_zero_drop' or
        card.get('kernel_units') != 'Kstar=D*Kc/trace(W*Kc);eta=alpha' or
        card.get('report_units') != 'q/c_F; c_F=mean_available_F_operator_squared_norm'):
        raise ValueError('Fixed full-feature information/units changed')
    if card.get('tuning_recipient') != {p: ('B1' if p == 'A1' else 'A1') for p in SECTIONS}:
        raise ValueError('Whole-patient roles changed')
    if card.get('primary_gate') != GATE or card.get('futility') != FUTILITY:
        raise ValueError('V6 gate/necessary ROW futility changed')
    if any(card.get(k) != v for k, v in FIXED_COUNTS.items()):
        raise ValueError('Independent new finite operation maxima changed')
    for rel, expected_sha in card['source_locks'].items():
        if digest(ROOT/rel) != expected_sha:
            raise ValueError('Source/input/evidence lock mismatch:' + rel)
    required = ['src/m1_joint_metric_field.py', 'src/m1_joint_metric_controls.py',
                'src/m1_joint_metric_field_data.py', 'src/run_m1_joint_metric_field_real.py',
                'src/measure_m1_joint_metric_field_resources.py',
                'protocols/M1_JOINT_METRIC_FIELD_IMPLEMENTATION_v002.md',
                'protocols/M1_JOINT_METRIC_FIELD_REAL_v001.md',
                'workstreams/method_innovation/reconstruction_20261001/JOINT_METRIC_FIELD_SOURCE_REVIEW_v001.json',
                'workstreams/method_innovation/reconstruction_20261001/JOINT_METRIC_FIELD_RESOURCE_BUDGET_v001.json']
    if any(p not in card['source_locks'] for p in required):
        raise ValueError('New source/protocol/review/resource locks incomplete')
    budget = json.loads((ROOT/required[-1]).read_text(encoding='utf-8-sig'))
    for name in ('wall_cap_seconds', 'cpu_cap_seconds', 'memory_cap_bytes',
                 'output_cap_bytes', 'numerical_call_caps'):
        if card.get(name) != budget[name]:
            raise ValueError('Final reviewed resource ceiling changed:' + name)
    old_path = ROOT/card['reuse']['old_card']
    old = json.loads(old_path.read_text(encoding='utf-8-sig'))
    required_reuse = [card['reuse']['old_card']] + [card['reuse']['old_output_dir']+'/'+k+'.json'
        for k in ('summary', 'measurement', 'patient_losses', 'selection_journal',
                  'prediction_journal', 'fit_journal')]
    required_reuse += card['reuse']['audit_paths']
    if len(card['reuse']['audit_paths']) != 2 or any(p not in card['source_locks'] for p in required_reuse):
        raise ValueError('Complete SOFT card/journal/audit pins missing')
    if (old.get('kind') != 'ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON' or
        old.get('status') != 'FROZEN_BEFORE_RNA'):
        raise ValueError('Wrong historical complete comparison')
    if any(card[k] != old[k] for k in INPUT_CONTRACT):
        raise ValueError('Cached input/measurement/role semantics changed')
    if (old['configurations'] != OLD_MENU or
        tuple(old['primary_rivals']) != tuple(card['reuse']['original_primary_rivals']) or
        not set(OLD_PRIMARY) <= set(old['primary_rivals'])):
        raise ValueError('Historical comparison opportunities/requiredness changed')
    for rel, expected_sha in old['source_locks'].items():
        if card['source_locks'].get(rel) != expected_sha:
            raise ValueError('Historical source/input lock missing:' + rel)
    for rel, expected_sha in card['reuse']['cached_array_locks'].items():
        if digest(ROOT/rel) != expected_sha:
            raise ValueError('Immutable SOFT cached bytes changed:' + rel)
    return path, card
