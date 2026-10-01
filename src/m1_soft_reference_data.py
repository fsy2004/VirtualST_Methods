"""Frozen-card HER2ST inputs for one adaptive soft-reference comparison.

Image/geometry objects are separate from fit/evaluation RNA. No fitting,
selection, support deletion or outcome-dependent feature construction occurs.
"""
from pathlib import Path
import json
import numpy as np
from src.m1_her2st_geometry import SECTIONS,load_geometry
from src.m1_her2st_encoder import ROOT,digest
from src.m1_her2st_data import read_truth
from src.m1_count_measurement import measured_fraction,report_observation
from src.m1_tumor_distance import tumor_distance_operator


def validate_card(card_path):
    path=Path(card_path).resolve()
    card=json.loads(path.read_text(encoding='utf-8-sig'))
    if (card.get('status')!='FROZEN_BEFORE_RNA' or
        card.get('kind')!='ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON' or
        card.get('sections')!=list(SECTIONS) or card.get('markers')!=['CD3D','TRAC'] or
        card.get('scale')!=5000 or card.get('invocations')!=1):
        raise ValueError('Exact prospective real-comparison card required')
    for rel,expected in card['source_locks'].items():
        if digest(ROOT/rel)!=expected:raise ValueError('Source lock mismatch:'+rel)
    return path,card


def _operator_sha(a):
    from hashlib import sha256
    return None if a is None else sha256(a.astype('<f8').tobytes()).hexdigest()


def load_images(card):
    """Finish ALL image/ID/operator identity checks before any numeric RNA."""
    from src.m1_soft_reference_learner import ImagePatient
    receipt=json.loads((ROOT/card['encoder_receipt']).read_text(encoding='utf-8-sig'))
    entries={x['section']:x for x in receipt['sections']}
    images,geometry,reports={},{},{}
    for section in card['sections']:
        g=load_geometry(ROOT,section)
        r=tumor_distance_operator(g)
        if _operator_sha(r['operator'])!=card['operator_sha256'][section]:
            raise ValueError('Pre-RNA operator identity changed:'+section)
        path=ROOT/entries[section]['array_path']
        if digest(path)!=entries[section]['array_sha256'] or digest(path)!=card['embedding_sha256'][section]:
            raise ValueError('Frozen embedding source changed:'+section)
        with np.load(path,allow_pickle=False) as a:
            if (list(a['spot_ids'])!=g['spot_ids'] or
                not np.array_equal(a['grid_xy'],g['grid_xy']) or
                not np.allclose(a['pixel_xy'],g['pixel_xy'],rtol=0,atol=1e-12)):
                raise ValueError('Native image/geometry order differs:'+section)
            x=a['embeddings'].astype(float)
        if x.shape!=(len(g['spot_ids']),768) or not np.isfinite(x).all():
            raise ValueError('Invalid frozen embedding shape/values:'+section)
        labels=np.asarray(g['compartments'])
        images[section]=ImagePatient(
            section,x,r['relative_depth'],r['native_graph_depth']>=0,
            labels=='invasive cancer',labels=='connective tissue',
            g['count_row_present'],operator=r['operator'])
        geometry[section]=g
        reports[section]=r
    return images,geometry,reports


def load_truths(card_path,card,geometry,reports):
    """Read authorized numeric sources once; keep support/availability fixed."""
    from src.m1_soft_reference_learner import FitTruth
    truths,measurement={},{ }
    for section in card['sections']:
        g=geometry[section];r=reports[section];a=r['operator']
        raw=read_truth(section,g['spot_ids'],frozen_card=card_path)
        if not np.array_equal(raw['row_present'],g['count_row_present']):
            raise ValueError('Frozen count-ID presence stale:'+section)
        if not all(raw['marker_headers'][:2]):
            raise ValueError('Fixed marker header absent:'+section)
        z,v=measured_fraction(raw['marker_counts'][:,:2],raw['library_totals'])
        needed=r['measured_support']
        primary_available=(a is not None and np.isfinite(z[needed]).all() and np.isfinite(v[needed]).all())
        if a is None:
            obs={'available':False,'reason':r['audit']['unavailable_reason']}
        elif not primary_available:
            obs={'available':False,'reason':'invalid_required_marker_or_library'}
        else:
            obs=report_observation(a,z,v)
            obs['relative_depth_gradient']=obs.pop('contrast')
        valid=np.isfinite(z)
        truths[section]=FitTruth(section,z/5000,valid,a,bool(primary_available))
        measurement[section]={**obs,'section':section,
            'count_source_sha256':raw['source_sha256'],
            'published_feature_catalog_size':raw['ordered_gene_count'],
            'valid_fitting_native_sites':int(valid.sum()),
            'invalid_fitting_native_sites':int((~valid).sum()),
            'operator_sha256':_operator_sha(a),'geometry_audit':r['audit']}
    return truths,measurement
