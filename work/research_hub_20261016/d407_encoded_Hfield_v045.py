"""Lightweight encoded Hfield contract; no torch, fitting, or data IO on import.

Encoding schema/values and hash law are copied from immutable native-program and
scene-transfer helpers. H is the original sealed-bank NumPy loader unchanged.
"""
import hashlib
import json
from dataclasses import dataclass
import numpy as np
from work.research_hub_20261016 import d407_whole_histology_v043d as H


def array_sha(x):
    x=np.ascontiguousarray(x);h=hashlib.sha256(str((x.shape,x.dtype.str)).encode());h.update(x.tobytes());return h.hexdigest()


def encoding_contract(bank):
    """Compatibility of ENCODED role arrays, separate from a bank's row inventory."""
    meta=bank.meta;spec=next((p.get('image_spec',{}) for p in meta.get('provider_provenance',[]) if p.get('image_spec')), {})
    render=spec.get('render_recipe')
    return dict(schema='d407.program.complete_Hfield.v1',roles=['local','context'],
        feature_level='original14_late_complete197' if meta.get('original14_state_sha256') else 'CONSTRUCTED_ONLY_NO_ENCODER_CLAIM',
        original14_state_sha256=meta.get('original14_state_sha256'),prefix_identity=spec.get('frozen_prefix_identity'),
        foundation_weight_sha256=spec.get('base_reference',{}).get('weight_sha256'),
        render_recipe_sha256=hashlib.sha256(json.dumps(render,sort_keys=True,separators=(',',':')).encode()).hexdigest() if render else None,
        token_order=meta.get('grid','ROWMAJOR_SQUARE_CONSTRUCTED'),CLS=meta.get('CLS','SEPARATE_FIRST_TOKEN'),
        tokens_per_role=int(bank.data['tokens'].shape[2]),channels=int(bank.data['tokens'].shape[3]),
        token_dtype=np.dtype(bank.data['tokens'].dtype).str,weight_dtype=np.dtype(bank.data['weights'].dtype).str,
        weight_convention='normalized_nonnegative_local_patch_weights; uniform_context_patch_weights')


@dataclass(frozen=True)
class HField:
    """Closed H-only complete ROI artifact; caller-provided payload hashes checked."""
    roi_id:str
    ids:tuple
    complete_ids:tuple
    tokens:np.ndarray
    weights:np.ndarray
    encoding:dict
    tokens_sha256:str
    weights_sha256:str


def make_Hfield(*,roi_id,ids,complete_ids,tokens,weights,encoding):
    """Seal already produced legal H arrays, never run an image/encoder extractor."""
    tokens=np.asarray(tokens);weights=np.asarray(weights)
    return HField(str(roi_id),tuple(ids),tuple(complete_ids),tokens,weights,dict(encoding),array_sha(tokens),array_sha(weights))
