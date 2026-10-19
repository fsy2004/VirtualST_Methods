"""Invented RGB/native counts and genuine no-neural-fit leaves for NEW modules."""
import numpy as np
import torch

from joint_fixture import BASE_REFERENCE, backbone_factory, make_compiled_joint
from control_fixture import make_control
from virtualst.native_paradigm_v001.contracts import (
    NativeTrainingCase, JointOperatorConfig, identity, fitting_case_record,
    ARM_IDS, COMPOSITION_RECIPE, SCENARIO_RECIPE,
)
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe, make_h_only_views

VIEW_RECIPE = NativeViewRecipe(side_pixels=32)
INPUT_RECIPE = VIEW_RECIPE.metadata()


def joint_config():
    return JointOperatorConfig(width=8, heads=2, probe_width=2, code_width=4,
        seed=37, mode='query', operator_ridge=.1, operator_pooling=1.)


def make_batch(case_id='case_H', patient_id='patient_H', n=3, offset=0.):
    yy, xx = np.indices((96, 128)); shift = int(offset * 1000)
    rgb = np.stack(((xx * 3 + yy + shift) % 256,
        (yy * 5 + 2 * xx + shift) % 256, (xx + 3 * yy + shift + 17) % 256), axis=-1).astype(np.uint8)
    centers = np.array([[16 + i * 28, 16 + i * 20] for i in range(n)], dtype=np.float64)
    result = make_h_only_views(rgb, case_id=case_id, patient_id=patient_id,
        support_ids=tuple('s' + str(i) for i in range(n)), centers_xy=centers,
        recipe=VIEW_RECIPE, source_identity=identity(dict(kind='invented_RGB', case_id=case_id)),
        coordinate_transform_id='identity_origin0_xy_pixels', max_work_bytes=32 * 1024**2)
    return result.image


def cases_three_patients():
    values = [
        [[0., 1., 3., 2.], [2., 0., np.nan, 4.], [1., 3., 2., 1.]],
        [[3., 2., 1., 5.], [1., np.nan, 4., 0.], [0., 1., 2., 3.]],
        [[2., 2., 1., 4.], [0., 4., 2., 1.], [3., 1., 0., 2.]],
    ]
    return tuple(NativeTrainingCase(make_batch('c' + str(i + 1), 'p' + str(i + 1), offset=.02 * i),
        ('g0', 'g1', 'g2', 'g3'), torch.tensor(y, dtype=torch.float64),
        ~torch.isnan(torch.tensor(y, dtype=torch.float64))) for i, y in enumerate(values))


def make_cases(): return cases_three_patients()[:2]


def block_manifest(cases):
    """Fixture centers increase in x with support index; split into left/right."""
    return {case.case_id: tuple('left' if i < (case.image.n_supports + 1) // 2 else 'right'
        for i in range(case.image.n_supports)) for case in cases}


def make_dictionary(arm_id, cases=None):
    cases = make_cases() if cases is None else tuple(cases)
    if arm_id == 'joint_regression': return make_control('joint_regression', cases)
    if arm_id in ('jco_query', 'jco_readout'):
        return make_compiled_joint('query' if arm_id == 'jco_query' else 'readout', cases)
    raise ValueError('Reference dictionary fixture requires one of first3 arms')


def _ancestry(cases, base):
    return dict(schema='virtualst.native_paradigm.fit_ancestry.v001',
        original_F_inputs=[fitting_case_record(case) for case in sorted(cases, key=lambda c: (c.patient_id, c.case_id))],
        restricted_preprocessing_identity=base.preprocessing.identity,
        training_recipe_identity=identity(dict(kind='CONSTRUCTED_NO_NEURAL_FIT', seed=37)),
        composition_identity=identity(dict(recipe=COMPOSITION_RECIPE, scenario_recipe=SCENARIO_RECIPE)))


def make_handles():
    from virtualst.native_joint_operator_v001.basis import fit_h_basis
    from virtualst.native_joint_operator_v001.model import NativeJointOperatorPredictor
    from virtualst.native_joint_controls_v001.calibration import fit_control_basis
    from virtualst.native_joint_controls_v001.controls import NativeExplanationPredictor
    from virtualst.native_relation_v002.preprocessing import fit_preprocessing
    from virtualst.native_paradigm_v001.deployment import FullFDirectPredictor, predictor_handle
    F = cases_three_patients(); B = F[:2]; C = F[2:]
    panel = fit_preprocessing(B, panel_size=4).gene_ids
    panel_id = identity(dict(B_case_ids=[c.case_id for c in B], panel_gene_ids=list(panel)))
    study_id = identity(dict(kind='CONSTRUCTED_NO_FIT_DEPLOYMENT', input_recipe=INPUT_RECIPE))
    handles = []
    for arm_id in ARM_IDS:
        if arm_id in ('jco_query', 'jco_readout'):
            base = make_dictionary(arm_id, B)
            basis = fit_h_basis(base, [c.image for c in B], anchors=1)
            predictor = NativeJointOperatorPredictor(base, basis, np.full((1, 1, len(panel)), .125),
                provenance=dict(mode='REFERENCE_ENVELOPE', B_patient_ids=['p1', 'p2'], C_patient_ids=['p3'],
                    B_case_ids=[c.case_id for c in B], C_case_ids=[c.case_id for c in C], calibration_receipt_id='0' * 64))
        elif arm_id in ('joint_regression', 'fixed_extra_read'):
            actual = B if arm_id == 'joint_regression' else F
            dictionary = make_control(arm_id, actual); base = dictionary.base_model
            basis = fit_control_basis(dictionary, [c.image for c in actual], anchors=1)
            predictor = NativeExplanationPredictor(dictionary, basis,
                np.full((1, 1, len(panel)), .125 if arm_id == 'joint_regression' else 1.),
                provenance=dict(mode='REFERENCE_ENVELOPE' if arm_id == 'joint_regression' else 'FULL_F_FIXED_EXTRA_READ',
                    B_patient_ids=['p1', 'p2'], C_patient_ids=['p3'] if arm_id == 'joint_regression' else [],
                    F_patient_ids=['p1', 'p2', 'p3'], B_case_ids=[c.case_id for c in B],
                    C_case_ids=[c.case_id for c in C] if arm_id == 'joint_regression' else [],
                    F_case_ids=[c.case_id for c in F], panel_gene_ids=list(panel),
                    panel_B_patient_ids=['p1', 'p2'], calibration_receipt_id='0' * 64))
        else:
            base = make_compiled_joint('direct', F)
            ancestry = _ancestry(F, base)
            predictor = FullFDirectPredictor(base, provenance=dict(mode='FULL_F_DIRECT',
                F_patient_ids=['p1', 'p2', 'p3'], F_case_ids=[c.case_id for c in F],
                panel_B_patient_ids=['p1', 'p2'], panel_B_case_ids=[c.case_id for c in B],
                panel_gene_ids=list(panel), panel_identity=panel_id, study_identity=study_id,
                arm_id=arm_id, fit_ancestry_identity=identity(ancestry)))
        ancestry = _ancestry(F, base)
        provenance = dict(study_identity=study_id, panel_identity=panel_id,
            panel_B_patient_ids=['p1', 'p2'], panel_B_case_ids=[c.case_id for c in B],
            F_patient_ids=['p1', 'p2', 'p3'], F_case_ids=[c.case_id for c in F],
            composition_identity=ancestry['composition_identity'],
            training_recipe_identity=ancestry['training_recipe_identity'], fit_ancestry=ancestry)
        handles.append(predictor_handle(arm_id, arm_id, predictor, panel_gene_ids=panel, provenance=provenance))
    return tuple(handles)
