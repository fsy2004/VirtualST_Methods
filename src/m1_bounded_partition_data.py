"""Frozen-card adapter and guarded reuse for a new bounded-field comparison.

The old audited experiment is immutable. Reuse carries its selection and
resource history; a mismatch stops the new card instead of refreshing controls.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from src.m1_her2st_encoder import ROOT,digest
from src.m1_her2st_geometry import SECTIONS
from src.m1_soft_reference_data import load_images as _load_images,load_truths

ARMS=('BOX_NATIVE_REPORT','UNRESTRICTED_NATIVE_REPORT','BOX_NATIVE_ONLY',
      'UNRESTRICTED_NATIVE_ONLY','BOX_REPORT_ONLY','CE16_NATIVE_ONLY','DIRECT_PARTITION_REPORT')
OLD_PRIMARY=('ROW_RESIDUAL','LEARNED_GLOBAL_BIAS','REFERENCE_CONTEXT','HARD_RESIDUAL',
             'PLAIN_CONTEXT','DIRECT_SEMANTIC_REPORT','ZERO')
PRIMARY=OLD_PRIMARY+ARMS[1:]
SQUARE_MENU=({'alpha':.75,'penalty':.001},{'alpha':.75,'penalty':.1},
             {'alpha':1.5,'penalty':.001},{'alpha':1.5,'penalty':.1})
CE_MENU=({'alpha':.75,'penalty':.01},{'alpha':.75,'penalty':1.},
         {'alpha':1.5,'penalty':.01},{'alpha':1.5,'penalty':1.})
INPUT_CONTRACT=('sections','markers','scale','count_sha256','embedding_sha256',
                'encoder_receipt','operator_sha256','geometry_audit','tuning_recipient')
OLD_MENU=[{'tau':.5,'ridge':.01},{'tau':.5,'ridge':1.},{'tau':2.,'ridge':.01},{'tau':2.,'ridge':1.}]


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_images(card):
    images,geometry,reports=_load_images(card)
    for p,image in images.items():
        S=image.anchored_tumor & image.count_present
        if not np.array_equal(S,reports[p]['measured_support']):
            raise ValueError('Complete measured S differs from frozen image/ID metadata:'+p)
        if reports[p]['audit']!=card['geometry_audit'][p]:
            raise ValueError('Historical geometry/support audit changed:'+p)
    return images,geometry,reports


def validate_card(card_path):
    path=Path(card_path).resolve();card=_read(path)
    if (card.get('status')!='FROZEN_BEFORE_RNA' or
        card.get('kind')!='ADAPTIVE_PATIENT_HELDOUT_BOUNDED_PARTITION_COMPARISON' or
        card.get('sections')!=list(SECTIONS) or card.get('markers')!=['CD3D','TRAC'] or
        card.get('scale')!=5000 or card.get('invocations')!=1 or card.get('scientific_retries')!=0):
        raise ValueError('Exact new prospective bounded-partition card required')
    if tuple(card.get('arms',()))!=ARMS or tuple(card.get('primary_rivals',()))!=PRIMARY:
        raise ValueError('Seven fresh arms and thirteen required rivals are fixed')
    if card.get('configurations')!=list(SQUARE_MENU) or card.get('CE_configurations')!=list(CE_MENU):
        raise ValueError('Prospective four-option menus changed')
    if card.get('tuning_recipient')!={p:('B1' if p=='A1' else 'A1') for p in SECTIONS}:
        raise ValueError('Whole-patient roles changed')
    if card.get('primary_gate')!={'minimum_available_patients':5,'minimum_relative_mse_gain':.1,'minimum_win_fraction':.6}:
        raise ValueError('Primary gate changed')
    caps={'unique_supervised_fit_cap':252,'task_scoped_fit_cap':280,'opportunity_slot_cap':280}
    if any(card.get(k)!=v for k,v in caps.items()):raise ValueError('Fresh fit budget changed')
    for rel,expected in card['source_locks'].items():
        if digest(ROOT/rel)!=expected:raise ValueError('Source/input/result lock mismatch:'+rel)
    old=_read(ROOT/card['reuse']['old_card'])
    required_reuse=[card['reuse']['old_card']]+[card['reuse']['old_output_dir']+'/'+k+'.json'
        for k in ('summary','measurement','patient_losses','selection_journal','prediction_journal','fit_journal')]
    required_reuse+=card['reuse']['audit_paths']
    if len(card['reuse']['audit_paths'])!=2 or any(p not in card['source_locks'] for p in required_reuse):
        raise ValueError('Historical card/journal/audit pins incomplete')
    if old.get('kind')!='ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON' or old.get('status')!='FROZEN_BEFORE_RNA':
        raise ValueError('Wrong historical card')
    if any(card[k]!=old[k] for k in INPUT_CONTRACT):raise ValueError('Cached control input/role semantics changed')
    if old['configurations']!=OLD_MENU or tuple(old['primary_rivals'])!=tuple(card['reuse']['original_primary_rivals']):
        raise ValueError('Historical opportunities/requiredness changed')
    if not set(OLD_PRIMARY)<=set(old['primary_rivals']):raise ValueError('Missing old primary control')
    for rel,h in old['source_locks'].items():
        if card['source_locks'].get(rel)!=h:raise ValueError('Incomplete historical source/input locks:'+rel)
    for rel,h in card['reuse']['cached_array_locks'].items():
        if digest(ROOT/rel)!=h:raise ValueError('Cached field/snapshot bytes changed:'+rel)
    return path,card


def cached_records(card):
    """Metadata only, after source locks; never refit or parse native arrays."""
    reuse=card['reuse'];base=ROOT/reuse['old_output_dir']
    if (base/'failure.json').exists():raise ValueError('Historical failure overrides a saved COMPLETE summary')
    old={k:_read(base/(k+'.json')) for k in
         ('summary','measurement','patient_losses','selection_journal','prediction_journal','fit_journal')}
    if old['summary'].get('status')!='COMPLETE' or old['summary'].get('decision')!='STOP_ABSORBED_ADAPTIVE':
        raise ValueError('Historical completed negative identity changed')
    if len(old['fit_journal'])!=310 or any(x['status']!='CONVERGED' for x in old['fit_journal']):
        raise ValueError('Historical310-fit accounting changed')
    signatures={}
    for record in old['fit_journal']:
        key=record['key'];signature=record['signature']
        expected_key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
        if key!=expected_key or key in signatures:raise ValueError('Historical full model signature/key mismatch')
        signatures[key]=signature
    expected_arrays={}
    for record in old['prediction_journal']:
        if record.get('status')!='VALIDATED':raise ValueError('Historical prediction incomplete')
        if record['model_key'] not in signatures or record['recipient'] in signatures[record['model_key']]['fitting']:
            raise ValueError('Historical prediction model/recipient role mismatch')
        expected_arrays[record['fields_path']]=record['fields_sha256']
    for selection in old['selection_journal']:
        held=selection['held'];tuner=card['tuning_recipient'][held]
        if (selection['tune']!=tuner or selection['inner_fitting']!=sorted(set(SECTIONS)-{held,tuner}) or
            selection['outer_fitting']!=sorted(set(SECTIONS)-{held}) or len(selection['options'])!=4):
            raise ValueError('Historical selection roles/opportunities changed')
        for i,opt in enumerate(selection['options']):
            if opt['index']!=i or opt['config']!=OLD_MENU[i]:raise ValueError('Historical menu changed')
            expected={'fitting':selection['inner_fitting'],'arm':selection['arm'],
                'tau':.5 if selection['arm']=='PLAIN_CONTEXT' else OLD_MENU[i]['tau'],'ridge':OLD_MENU[i]['ridge']}
            if signatures.get(opt['model_key'])!=expected or opt['tuning']['recipient']!=tuner:
                raise ValueError('Historical option full signature/recipient mismatch')
        chosen=min(selection['options'],key=lambda x:(x['tuning']['score']['squared_error'],x['index']))
        if selection['selected_index']!=chosen['index']:raise ValueError('Historical tie/selection criterion changed')
        final=selection['final_prediction'];expected={'fitting':selection['outer_fitting'],'arm':selection['arm'],
            'tau':.5 if selection['arm']=='PLAIN_CONTEXT' else OLD_MENU[chosen['index']]['tau'],
            'ridge':OLD_MENU[chosen['index']]['ridge']}
        if signatures.get(final['model_key'])!=expected or final['recipient']!=held:
            raise ValueError('Historical final full signature/recipient mismatch')
        snap=selection['deployment_snapshot'];expected_arrays[snap['path']]=snap['sha256']
    if expected_arrays!=reuse['cached_array_locks']:raise ValueError('Historical native/snapshot inventory incomplete')
    if len(expected_arrays)!=416:raise ValueError('Historical416-array inventory changed')
    if len(old['selection_journal'])!=72 or len(old['prediction_journal'])!=344:
        raise ValueError('Historical outer/prediction history changed')
    for p in SECTIONS:
        for arm in OLD_PRIMARY:
            if arm not in old['patient_losses'][p]['arms']:raise ValueError('Missing cached primary slot')
    return old


def verify_measurement(images,truths,measurement,old):
    """Same complete S and observations; arithmetic-order tolerance only."""
    for p in SECTIONS:
        truth=truths[p];image=images[p];previous=old['measurement'][p]
        if measurement[p]!=previous:raise ValueError('Historical measurement semantics/values changed:'+p)
        if bool(truth.primary_available)!=bool(old['patient_losses'][p]['data_available']):
            raise ValueError('Historical common patient set changed:'+p)
        if truth.primary_available:
            S=image.anchored_tumor & image.count_present
            if not truth.valid_native[S].all() or not np.isfinite(truth.fraction[S]).all():
                raise ValueError('All complete fixed support rows must be valid:'+p)
            beta=5000*float(image.operator[S]@truth.fraction[S])
            for arm in OLD_PRIMARY:
                obs=old['patient_losses'][p]['arms'][arm]['observed_gradient']
                if not np.isclose(beta,obs,rtol=1e-12,atol=1e-12):raise ValueError('Cached truth changed:'+p)
