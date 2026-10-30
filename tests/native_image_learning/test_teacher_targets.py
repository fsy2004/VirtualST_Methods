"""Invented checks of target identity/exclusion/learning, not scientific benefit."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import torch

from virtualst.native_image_learning.training_targets import FrozenTrainingTargets
from virtualst.native_image_learning.crossfit_teacher import (
    ImageOnlyTeacherFeatures,TeacherSchedule,generate_crossfit_targets,features_from_fresh_student)
from virtualst.native_image_learning.evidence import SceneGeometry,EvidenceIdentity,SceneEvidence,EvidenceScaler
from virtualst.native_image_learning.native_contextual import NativeContextTrainingScene,prepare_native_fixture
from virtualst.native_image_learning.native_amplitude_operation import NativeAmplitudeOperation
from virtualst.native_image_learning.native_amplitude_persistence import SavedAmplitudePredictor
from virtualst.native_image_learning.observation import ObservationContract
from virtualst.native_image_learning.profile_fit import ProfileSchedule


def fixtures():
    scenes=[]
    for d in range(3):
        xy=torch.tensor([[0.,0.],[1.,0.],[2.,0.]])
        ids=('0','1','2')
        geo=SceneGeometry('native_index',ids,ids,xy,xy,torch.tensor([[0,1],[1,2]]),torch.ones(2),
            f'D{d}',f'C{d}','invented_graph')
        identity=EvidenceIdentity(f's{d}',f'invented{d}','invented_descriptor','invented',
            'none','identity','all','fixed',('INVENTED_NOT_REAL',),supervision_ancestry='image_only')
        evidence=SceneEvidence('native_descriptor',torch.arange(12,dtype=torch.float32).reshape(3,4)*.1+d,
            torch.ones(3),geo,identity)
        scenes.append(NativeContextTrainingScene(evidence,
            torch.tensor([[1.,2.],[3.,1.],[2.,4.]],dtype=torch.float64)+d,
            torch.ones((3,2),dtype=torch.bool),f'g{d}',('a','b'),ids,
            ObservationContract('invented','raw_native','native_index_no_atoms')))
    return tuple(scenes)


def features(scenes):
    return {s.evidence.identity.scene_id:ImageOnlyTeacherFeatures(s.evidence.identity.scene_id,
        s.group_id,s.native_ids,s.gene_ids,s.evidence.values.double(),'INVENTED_IMAGE_ONLY') for s in scenes}


def operation(scenes,provider=None,family=None):
    groups=tuple(s.group_id for s in scenes)
    config=dict(encoder=dict(mode='native_descriptor',input_width=4,hidden=4,heads=1,
        local_layers=1,context_layers=1),n_genes=2,components=1,basis_count=2,n_states=2,
        n_channels=2,component_width=2,hidden=4,recurrence_steps=1,response_rank=1,
        gene_chunk=2,graph_recipe_id='invented_graph')
    if family is not None: config['model_family']=family
    base=prepare_native_fixture(seed=9,config=config,fit_group_ids=groups,source_identity='INVENTED_TARGET_JOINT')
    return NativeAmplitudeOperation(base,rank=1,seed=14,fit_groups=groups,training_targets=provider)


class TeacherTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_alpha_zero_skips_teacher_and_matches_raw_finite_learner_exactly(self):
        scenes=fixtures()
        class Forbidden:
            def __getattribute__(self,name): raise AssertionError('alpha0 touched teacher configuration')
        provider=generate_crossfit_targets(scenes,alpha=0,features=Forbidden(),gene_blocks=Forbidden(),
            schedule=Forbidden(),fit_group_ids=Forbidden())
        self.assertTrue(provider.is_raw)
        scaler=EvidenceScaler.fit([s.evidence for s in scenes],fit_scene_ids=('s0','s1','s2'),
            scaler_id='invented',fit_group_ids=('g0','g1','g2'))
        results=[]
        for targets in (None,provider):
            op=operation(scenes,targets)
            state,receipt=op.fit_finite(scenes,scaler,schedule=ProfileSchedule(
                outer_steps=1,coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=1))
            results.append((op,state,receipt))
        torch.testing.assert_close(results[0][1].coefficients,results[1][1].coefficients,atol=0,rtol=0)
        self.assertEqual(results[0][2]['history'],results[1][2]['history'])
        for key,value in results[0][0].state_dict().items():
            torch.testing.assert_close(value,results[1][0].state_dict()[key],atol=0,rtol=0)

    def test_group_and_target_block_exclusion_by_target_perturbation(self):
        scenes=fixtures()
        options=dict(alpha=1.,features=features(scenes),gene_blocks=(('a',),('b',)),
            schedule=TeacherSchedule(steps=2,hidden=4,rank=2,backtracking_trials=3),fit_group_ids=('g0','g1','g2'))
        provider=generate_crossfit_targets(scenes,**options)
        changed=scenes[0].counts.clone();changed[:,0]+=50
        changed_scenes=(replace(scenes[0],counts=changed),)+scenes[1:]
        second=generate_crossfit_targets(changed_scenes,**options)
        # The held group's target a is excluded from BOTH fitted teacher groups
        # and its own RNA covariates, including any library normalization.
        torch.testing.assert_close(provider.target(scenes[0])[:,0],second.target(changed_scenes[0])[:,0],atol=0,rtol=0)
        receipts=provider.training_receipts()
        self.assertEqual(len(receipts),6)
        for row in receipts:
            self.assertNotIn(row['held_group_id'],row['fit_group_ids'])
            self.assertFalse(set(row['target_gene_ids'])&set(row['input_gene_ids']))

    def test_frozen_signed_Z_used_for_initial_calibration_and_outer_saved_query(self):
        scenes=fixtures()
        targets={s.evidence.identity.scene_id:torch.stack((-.5-s.counts[:,0],s.counts[:,1]+.25),-1) for s in scenes}
        provider=FrozenTrainingTargets(scenes,targets,metadata=dict(target_space='signed_surrogate',source='INVENTED'))
        # Public returned storage cannot mutate the frozen target.
        copy=provider.target(scenes[0]);copy.add_(100)
        torch.testing.assert_close(provider.target(scenes[0]),targets['s0'])
        scaler=EvidenceScaler.fit([s.evidence for s in scenes],fit_scene_ids=('s0','s1','s2'),
            scaler_id='invented',fit_group_ids=('g0','g1','g2'))
        op=operation(scenes,provider)
        state,receipt=op.fit_finite(scenes,scaler,schedule=ProfileSchedule(
            outer_steps=1,coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=1))
        self.assertEqual(state.training_target_provenance['target_space'],'signed_surrogate')
        torch.testing.assert_close(state.coefficients[0],torch.zeros_like(state.coefficients[0]))
        torch.testing.assert_close(state.initial_coefficients[0],torch.full_like(state.initial_coefficients[0],1e-6))
        self.assertNotEqual(receipt['diagnostic_raw_native_group_mse'],receipt['diagnostic_training_target_group_mse'])
        self.assertEqual(receipt['endpoint'],'original_Y')
        for s in scenes: self.assertTrue(bool((s.counts==s.counts.round()).all()))
        predictor=SavedAmplitudePredictor(op,state,scaler,receipt)
        expected=predictor.predict(scenes[0].evidence)
        class NoTrainingDependency:
            def __getattribute__(self,key): raise AssertionError('query touched teacher/targets')
        object.__setattr__(op,'_training_targets',NoTrainingDependency())
        torch.testing.assert_close(predictor.predict(scenes[0].evidence),expected)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'student.pt';predictor.save(path)
            payload=torch.load(path,weights_only=True)
            self.assertNotIn('teacher',payload)
            self.assertNotIn('targets',payload)
            torch.testing.assert_close(SavedAmplitudePredictor.load(path).predict(scenes[0].evidence),expected)

    def test_positive_crossfit_provider_consumed_by_candidate_generic_and_graph(self):
        from virtualst.native_image_learning.native_contextual import MODEL_FAMILY,GENERIC_FAMILY
        from virtualst.native_image_learning.native_graph_operation import prepare_graph_fixture,NativeGraphOperation
        from virtualst.native_image_learning.native_graph_persistence import SavedGraphPredictor
        scenes=fixtures()
        scaler=EvidenceScaler.fit([s.evidence for s in scenes],fit_scene_ids=('s0','s1','s2'),
            scaler_id='invented',fit_group_ids=('g0','g1','g2'))
        first_student=operation(scenes)
        class NoRNAInput:
            def __init__(self,scene):
                for name in ('evidence','group_id','native_ids','gene_ids'): setattr(self,name,getattr(scene,name))
            @property
            def counts(self): raise AssertionError('H feature builder read RNA')
        frozen_H=features_from_fresh_student(first_student,[NoRNAInput(s) for s in scenes],scaler)
        provider=generate_crossfit_targets(scenes,alpha=.5,features=frozen_H,
            gene_blocks=(('a',),('b',)),schedule=TeacherSchedule(steps=2,hidden=4,rank=2),
            fit_group_ids=('g0','g1','g2'))
        first_student.bind_training_targets(provider,scenes)
        graph=prepare_graph_fixture(seed=9,config=dict(encoder=dict(mode='native_descriptor',
            input_width=4,hidden=4,heads=1,local_layers=1,context_layers=1),n_genes=2,
            graph_recipe_id='invented_graph',hidden=4,message_rank=2,gene_width=2,
            receiver_chunk=1,gene_chunk=1),fit_group_ids=('g0','g1','g2'),source_identity='INVENTED_TEACHER_GRAPH')
        operations=[first_student,operation(scenes,provider,GENERIC_FAMILY),
                    NativeGraphOperation(graph,fit_groups=('g0','g1','g2'),training_targets=provider)]
        expected_mean=torch.cat([provider.target(s) for s in scenes]).mean(0)
        for op in operations:
            state,receipt=op.fit_finite(scenes,scaler,schedule=ProfileSchedule(outer_steps=1,
                coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=1))
            torch.testing.assert_close(state.initial_coefficients[:,0],expected_mean)
            self.assertEqual(state.training_target_provenance['identity'],provider.identity())
            self.assertEqual(receipt['diagnostics_status'],'COMPLETE')
            saved=(SavedGraphPredictor if isinstance(op,NativeGraphOperation) else SavedAmplitudePredictor)(op,state,scaler,receipt)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'student.pt';saved.save(path)
                loaded=type(saved).load(path)
                torch.testing.assert_close(loaded.predict(scenes[0].evidence),saved.predict(scenes[0].evidence))
                with self.assertRaisesRegex(ValueError,'fresh'):
                    loaded.operation.bind_training_targets(provider,scenes)

    def test_teacher_rejects_misaligned_panel_and_nonnegative_space_negative_Z(self):
        scenes=fixtures()
        with self.assertRaisesRegex(ValueError,'space'):
            FrozenTrainingTargets(scenes,{s.evidence.identity.scene_id:-torch.ones_like(s.counts) for s in scenes},
                metadata=dict(target_space='nonnegative_surrogate'))
        changed=(replace(scenes[0],gene_ids=('b','a')),)+scenes[1:]
        with self.assertRaisesRegex(ValueError,'panel'):
            generate_crossfit_targets(changed,alpha=.5,features=features(changed),gene_blocks=(('a',),('b',)),
                schedule=TeacherSchedule(steps=1,hidden=4,rank=2),fit_group_ids=('g0','g1','g2'))


if __name__=='__main__': unittest.main()
