"""Invented CPU inputs; no-fit control fixtures, never scientific evidence."""
import numpy as np
import torch

from joint_fixture import (BASE_REFERENCE, backbone_factory, make_batch,
    make_cases, cases_three_patients, block_manifest, make_joint_model)
from virtualst.native_joint_operator_v001.contracts import JointOperatorConfig


def joint_config():
    return JointOperatorConfig(width=8, heads=2, probe_width=2, code_width=4,
        seed=37, mode='query', operator_ridge=.1, operator_pooling=1.)


def make_control(kind='joint_regression', cases=None):
    from virtualst.native_joint_controls_v001.controls import (
        compile_control_dictionary, initialize_fixed_codes)
    if cases is None:
        cases = make_cases() if kind == 'joint_regression' else cases_three_patients()
    cases = tuple(sorted(cases, key=lambda c: (c.patient_id, c.case_id)))
    base = make_joint_model(cases=cases)
    # Explicit no-optimization state, distinct from the initialized image/heads.
    with torch.no_grad():
        for i, p in enumerate(base.new_parameters()): p.add_(.0001 * (i + 1))
        for i, p in enumerate(base.image_parameters()): p.add_(.001 * (i + 1))
    base.eval()
    fixed = initialize_fixed_codes(base) if kind == 'fixed_extra_read' else None
    return compile_control_dictionary(base, cases, kind=kind, fixed_codes=fixed)


def make_control_predictor(kind='joint_regression'):
    from virtualst.native_joint_controls_v001.controls import NativeExplanationPredictor
    from virtualst.native_joint_controls_v001.calibration import fit_control_basis
    cases = tuple(sorted(cases_three_patients(), key=lambda c: (c.patient_id, c.case_id)))
    B = tuple(c for c in cases if c.patient_id in ('p1', 'p2'))
    C = tuple(c for c in cases if c.patient_id == 'p3')
    actual = B if kind == 'joint_regression' else cases
    dictionary = make_control(kind, actual)
    basis = fit_control_basis(dictionary, [c.image for c in actual], anchors=1)
    coefficients = np.full((1, 1, len(dictionary.gene_ids)),
        .125 if kind == 'joint_regression' else 1., dtype=np.float64)
    provenance = dict(mode='REFERENCE_ENVELOPE' if kind == 'joint_regression' else 'FULL_F_FIXED_EXTRA_READ',
        B_patient_ids=['p1', 'p2'], C_patient_ids=['p3'] if kind == 'joint_regression' else [],
        F_patient_ids=['p1', 'p2', 'p3'], B_case_ids=[c.case_id for c in B],
        C_case_ids=[c.case_id for c in C] if kind == 'joint_regression' else [],
        F_case_ids=[c.case_id for c in cases], panel_gene_ids=list(dictionary.gene_ids),
        panel_B_patient_ids=['p1', 'p2'], calibration_receipt_id='0' * 64)
    return NativeExplanationPredictor(dictionary, basis, coefficients, provenance=provenance)
