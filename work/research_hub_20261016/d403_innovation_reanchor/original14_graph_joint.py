"""Single new graph learner original14 seam; all H/counts are invented.

No real images/RNA, benchmark restart, pilot release or scientific gain evidence.
"""
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))


def main():
    import torch
    from virtualst.native_image_learning.cache_io import plan_original_tail,load_original_tail_state,CacheLoadAuthorization
    from virtualst.native_image_learning.pretrained_tail import ORIGINAL_PREFIX_IDENTITY,INITIAL_TAIL_IDENTITY
    from virtualst.native_image_learning.native_graph_operation import prepare_graph_production,NativeGraphOperation,operation_source_pins
    from virtualst.native_image_learning.native_graph_persistence import SavedGraphPredictor
    from virtualst.native_image_learning.evidence import EvidenceScaler
    from virtualst.native_image_learning.profile_fit import ProfileSchedule
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out=ROOT/'work/research_hub_20261016/original14_graph_joint/run01'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.mkdir(exist_ok=False)
    sources=operation_source_pins()
    plan=plan_original_tail(repository_root=ROOT,
        ancestry_bundle='work/research_hub_20261016/image_study_grouped_local_v003/run01/study/fixed_wideK/model/bundle.json',
        prefix_bank_metadata='work/research_hub_20261016/image_study_grouped_local_v003/run01/shared_bank/bank.json',
        expected_prefix_identity=ORIGINAL_PREFIX_IDENTITY,expected_initial_tail_identity=INITIAL_TAIL_IDENTITY,
        source_identity='V037_GRAPH_EXISTING_ORIGINAL14_INVENTED_ONLY')
    authorization=CacheLoadAuthorization('V037_GRAPH_ORIGINAL14_ARITHMETIC',plan.source_identity,plan.admission_digest,
        ('original_image_only',),('original_ancestry_tail',),14,64*1024**2,8_000_000,256*1024**2,True)
    original,provenance,read=load_original_tail_state(plan,authorization)
    (out/'original14_read.json').write_text(json.dumps(read,indent=2),encoding='utf-8')
    spec=importlib.util.spec_from_file_location('v037_invented_prefix_fixture',Path(__file__).with_name('original14_learning_joint.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    training,novel,config=helper.fixtures()
    groups=tuple(s.group_id for s in training)
    scaler=EvidenceScaler.fit([s.evidence for s in training],
        fit_scene_ids=tuple(s.evidence.identity.scene_id for s in training),scaler_id='V037_GRAPH_INVENTED_ONLY',fit_group_ids=groups)
    graph_config=dict(encoder=config['encoder'],n_genes=3,graph_recipe_id=config['graph_recipe_id'],
        hidden=4,message_rank=2,gene_width=2,gene_chunk=3,receiver_chunk=1,checkpoint_response=True)
    base=prepare_graph_production(seed=31,config=graph_config,original_state=original,provenance=provenance,
        fit_group_ids=groups,source_identity='V037_GRAPH_FULL_FRESH_ORIGINAL14')
    operation=NativeGraphOperation(base,fit_groups=groups)
    roles=operation.parameter_multipliers()
    assert any(r['role']=='pretrained_tail' and r['multiplier']==.01 for r in roles)
    print(json.dumps(dict(event='START_GRAPH_ORIGINAL14_INVENTED_JOINT')),flush=True)
    state,receipt=operation.fit_finite(training,scaler,schedule=ProfileSchedule(outer_steps=1,
        coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=3,max_seconds=180))
    assert receipt['accepted']>=1
    predictor=SavedGraphPredictor(operation,state,scaler,receipt)
    expected=predictor.predict(novel)
    predictor.save(out/'graph.pt')
    loaded=SavedGraphPredictor.load(out/'graph.pt')
    torch.testing.assert_close(loaded.predict(novel),expected,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(loaded.predict(novel,native_ids=('n1',),gene_ids=('g3',)),expected[1:,2:])
    assert sources==operation_source_pins()
    result=dict(status='GRAPH_ORIGINAL14_FINITE_LEARNING_RELOAD_PASS',receipt=receipt,source_pins=sources,
        initialization='COMPLETE_NEW_GRAPH_STRICT_ORIGINAL14',encoder_dtype='float32',response_dtype='float64',
        tail_direction=.01,query='INVENTED_NEW_H_ONLY_RAW_RESPONSE_AMPLITUDE_RETAINED',real_RNA_images_read=False,
        scientific_gain='UNMEASURED',pilot='HELD_NEVER_LAUNCHED')
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],accepted=receipt['accepted'])),flush=True)


if __name__=='__main__':main()
