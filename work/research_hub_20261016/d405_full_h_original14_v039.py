"""Explicit bounded read of existing ORIGINAL image-only fourteen tensors.

No IO at import. No model forward, RNA, image/token arrays or scientific fit.
This reuses the immutable ancestral namespace, never a fitted role-tail state.
"""
import json
from pathlib import Path


def load_original14(receipt_path=None):
    from src.virtualst.native_image_learning.cache_io import (
        plan_original_tail,load_original_tail_state,CacheLoadAuthorization)
    from src.virtualst.native_image_learning.pretrained_tail import (
        ORIGINAL_PREFIX_IDENTITY,INITIAL_TAIL_IDENTITY)
    root=Path(__file__).resolve().parents[2]
    plan=plan_original_tail(repository_root=root,
        ancestry_bundle='work/research_hub_20261016/image_study_grouped_local_v003/run01/study/fixed_wideK/model/bundle.json',
        prefix_bank_metadata='work/research_hub_20261016/image_study_grouped_local_v003/run01/shared_bank/bank.json',
        expected_prefix_identity=ORIGINAL_PREFIX_IDENTITY,
        expected_initial_tail_identity=INITIAL_TAIL_IDENTITY,
        source_identity='D405_FULL_H_ORIGINAL14_INTERFACE_CONSTRUCTION')
    authorization=CacheLoadAuthorization('D405_EXISTING_ORIGINAL14_BOUNDED_INTERFACE_READ',
        plan.source_identity,plan.admission_digest,('original_image_only',),
        ('original_ancestry_tail',),14,64*1024**2,8_000_000,256*1024**2,True)
    state,origin,receipt=load_original_tail_state(plan,authorization)
    receipt['scope']='existing original14 only; no model forward or raw tokens/RNA/held arrays'
    if receipt_path is not None:
        Path(receipt_path).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return state,origin.to_dict(),receipt


if __name__=='__main__':
    _,_,receipt=load_original14(Path(__file__).with_name('d405_full_h_original14_v039_read.json'))
    print(json.dumps(receipt,indent=2))
