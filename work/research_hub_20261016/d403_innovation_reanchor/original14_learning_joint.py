"""Scoped production arithmetic: actual admitted original14 + invented H/counts.

Never reads real images/RNA, starts an old study, or releases a pilot. Output
directory is exclusive. This is not an adequate-fit or scientific efficacy run.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))


def fixtures():
    import torch
    from virtualst.native_image_learning.evidence import (
        EvidenceIdentity,SceneGeometry,NativePrefixAux,assemble_native_prefix_evidence)
    from virtualst.native_image_learning.native_contextual import NativeContextTrainingScene
    from virtualst.native_image_learning.observation import ObservationContract
    from virtualst.native_image_learning.pretrained_tail import ORIGINAL_PREFIX_IDENTITY
    names=('log_native_crop_mass','valid_fraction','local_rgb_mean_r','local_rgb_mean_g',
           'local_rgb_mean_b','context_rgb_mean_r','context_rgb_mean_g','context_rgb_mean_b')
    def evidence(name,seed):
        xy=torch.tensor([[0.,0.],[1.,0.]],dtype=torch.float32)
        ids=('n0','n1')
        geometry=SceneGeometry('native_index',ids,ids,xy,xy,torch.tensor([[0],[1]]),torch.ones(1),
            name+':domain',name+':C0','invented_fixed_native_graph')
        random=torch.Generator().manual_seed(seed)
        local=torch.randn(2,197,768,generator=random)*.01
        context=torch.randn(2,197,768,generator=random)*.01
        weights=torch.full((2,196),1/196,dtype=torch.float64)
        geom=torch.tensor([[0.,1.],[0.,1.]],dtype=torch.float64)
        rgb=torch.full((2,6),.5,dtype=torch.float64)
        identity=EvidenceIdentity(name,name+':INVENTED','INVENTED_EXPECTED_PREFIX='+ORIGINAL_PREFIX_IDENTITY,
            'INVENTED_NO_EXTRACTION','ACTUAL_ORIGINAL14_SEPARATE','identity','all','invented',
            ('INVENTED_INTERFACE_ONLY',),token_layout='cls_then_row_major',supervision_ancestry='image_only')
        return assemble_native_prefix_evidence(local_prefix=local,context_prefix=context,
            geometry=geometry,identity=identity,grid_shape=(14,14),local_patch_weights=weights.float(),
            side_features=torch.cat((geom,rgb),-1).float(),side_feature_names=names,
            exact_prefix_auxiliary=NativePrefixAux(ids,weights,geom,rgb))
    fit=[evidence('invented_A',5),evidence('invented_B',8)]
    contract=ObservationContract('invented_assay','invented_raw_count','native_index_no_physical_kernel')
    training=[NativeContextTrainingScene(e,torch.tensor([[2.,3.,1.],[4.,2.,3.]],dtype=torch.float64),
        torch.ones((2,3),dtype=torch.bool),'group_'+str(i),('g1','g2','g3'),e.geometry.native_ids,contract)
        for i,e in enumerate(fit)]
    config=dict(encoder=dict(mode='native_prefix',input_width=778,hidden=4,heads=1,
        local_layers=1,context_layers=1,use_halo=True,unit_batch_size=2,input_staging=True,
        checkpoint_local=True,prefix_backbone='kaiko_block11',context_policy='shared_tail',
        proper_tail_origin=None,tail_attention_backend='sdpa'),n_genes=3,components=2,basis_count=2,
        n_states=2,n_channels=2,component_width=2,hidden=5,recurrence_steps=1,response_rank=1,
        gene_chunk=3,native_chunk=2,checkpoint_response=True,graph_recipe_id='invented_fixed_native_graph')
    return training,evidence('invented_NEW_H_NO_RNA',11),config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output).resolve()
    allowed=(ROOT/'work/research_hub_20261016').resolve()
    if not out.is_relative_to(allowed): raise ValueError('scoped work output required')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.mkdir(exist_ok=False)
    import torch
    from virtualst.native_image_learning.cache_io import plan_original_tail,load_original_tail_state,CacheLoadAuthorization
    from virtualst.native_image_learning.pretrained_tail import ORIGINAL_PREFIX_IDENTITY,INITIAL_TAIL_IDENTITY
    from virtualst.native_image_learning.native_contextual import prepare_native_production,MODEL_FAMILY,GENERIC_FAMILY
    from virtualst.native_image_learning.native_amplitude_operation import NativeAmplitudeOperation,operation_source_pins
    from virtualst.native_image_learning.native_amplitude_persistence import SavedAmplitudePredictor
    from virtualst.native_image_learning.evidence import EvidenceScaler
    from virtualst.native_image_learning.profile_fit import ProfileSchedule
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source=operation_source_pins()
    plan=plan_original_tail(repository_root=ROOT,
        ancestry_bundle='work/research_hub_20261016/image_study_grouped_local_v003/run01/study/fixed_wideK/model/bundle.json',
        prefix_bank_metadata='work/research_hub_20261016/image_study_grouped_local_v003/run01/shared_bank/bank.json',
        expected_prefix_identity=ORIGINAL_PREFIX_IDENTITY,expected_initial_tail_identity=INITIAL_TAIL_IDENTITY,
        source_identity='V037_EXISTING_ORIGINAL14_INVENTED_LEARNING_JOINT')
    authorization=CacheLoadAuthorization('V037_EXISTING_ORIGINAL14_INVENTED_JOINT',plan.source_identity,
        plan.admission_digest,('original_image_only',),('original_ancestry_tail',),14,
        64*1024**2,8_000_000,256*1024**2,True)
    original,provenance,read=load_original_tail_state(plan,authorization)
    (out/'original14_read.json').write_text(json.dumps(read,indent=2),encoding='utf-8')
    training,novel,config=fixtures()
    groups=tuple(s.group_id for s in training)
    scaler=EvidenceScaler.fit([s.evidence for s in training],
        fit_scene_ids=tuple(s.evidence.identity.scene_id for s in training),scaler_id='V037_INVENTED_ONLY',fit_group_ids=groups)
    cases=[]
    for family in (MODEL_FAMILY,GENERIC_FAMILY):
        print(json.dumps(dict(event='START',family=family)),flush=True)
        model=prepare_native_production(seed=19,config=dict(config,model_family=family),
            original_state=original,provenance=provenance,fit_group_ids=groups,
            source_identity='V037_ACTUAL14_INVENTED_ONLY')
        operation=NativeAmplitudeOperation(model,rank=1,seed=23,fit_groups=groups)
        roles=operation.parameter_multipliers()
        assert any(r['role']=='pretrained_tail' and r['multiplier']==.01 for r in roles)
        state,receipt=operation.fit_finite(training,scaler,schedule=ProfileSchedule(outer_steps=1,
            coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=3,max_seconds=180))
        assert receipt['accepted']>=1
        prediction=SavedAmplitudePredictor(operation,state,scaler,receipt)
        expected=prediction.predict(novel)
        filename=out/(family+'.pt')
        prediction.save(filename)
        restored=SavedAmplitudePredictor.load(filename)
        torch.testing.assert_close(restored.predict(novel),expected,rtol=1e-8,atol=1e-10)
        torch.testing.assert_close(restored.predict(novel,native_ids=('n1',),gene_ids=('g3',)),expected[1:,2:])
        record=dict(family=family,status='PASS_ORIGINAL14_INVENTED_ONLY',receipt=receipt,
            encoder_precision='float32',response_precision='float64',tail_direction=.01,
            query_inputs='INVENTED_H_ONLY_NO_RNA',reload='PASS_NEW_H',source_pins=source)
        cases.append(record)
        (out/(family+'.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps(dict(event='PASS',family=family,accepted=receipt['accepted'])),flush=True)
        del model,operation,state,receipt,prediction,restored
        gc.collect()
    assert source==operation_source_pins()
    result=dict(status='PASS_SCOPED_ORIGINAL14_LEARNING_RELOAD',cases=cases,
        real_RNA_or_images=False,scientific_gain='UNMEASURED',pilot='HELD_NEVER_LAUNCHED',
        initializer_scope='EXISTING_ADMITTED_ORIGINAL14_ONLY_NO_DOWNLOAD')
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],cases=len(cases))),flush=True)


if __name__=='__main__': main()
