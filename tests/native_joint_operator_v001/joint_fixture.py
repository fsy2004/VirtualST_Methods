"""Invented CPU fixture; actual joint compilers run only under ROOT checks."""
import math
import numpy as np
import torch

from envelope_fixture import (BASE_REFERENCE,backbone_factory,make_batch,
                              make_cases,cases_three_patients,block_manifest)
from virtualst.native_joint_operator_v001.contracts import (
    NativeImageEncoder,JointOperatorConfig,
)
from virtualst.native_joint_operator_v001.model import NativeJointOperatorModel
from virtualst.native_relation_v002.preprocessing import fit_preprocessing


def make_joint_model(mode='query',cases=None,seed=37):
    cases=make_cases() if cases is None else tuple(cases)
    pp=fit_preprocessing(cases,panel_size=4)
    encoder=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,device='cpu')
    return NativeJointOperatorModel(encoder,pp,config=JointOperatorConfig(
        width=8,heads=2,probe_width=2,code_width=4,seed=seed,mode=mode,
        operator_ridge=.1,operator_pooling=1.))


def make_compiled_joint(mode='query',cases=None):
    from virtualst.native_joint_operator_v001.training import compile_joint_codes
    cases=make_cases() if cases is None else tuple(cases)
    model=make_joint_model(mode,cases)
    with torch.no_grad():
        for index,p in enumerate(model.new_parameters()):p.add_(.0001*(index+1))
        for index,p in enumerate(model.image_parameters()):p.add_(.001*(index+1))
    model.eval()
    cases=tuple(sorted(cases,key=lambda c:(c.patient_id,c.case_id)))
    caches={case.case_id:model.encoder.prefix_cache(case.image) for case in cases}
    compile_joint_codes(model,cases,model.preprocessing,caches,deadline=math.inf)
    return model


def make_joint_envelope(mode='query'):
    from virtualst.native_joint_operator_v001.basis import fit_h_basis
    from virtualst.native_joint_operator_v001.model import NativeJointOperatorPredictor
    cases=make_cases();base=make_compiled_joint(mode,cases)
    basis=fit_h_basis(base,[c.image for c in cases],anchors=1)
    operators=base.compiled_state.operator_ids
    coefficients=np.full((basis.K,len(operators),len(base.gene_ids)),.125,dtype=np.float64)
    provenance=dict(mode='REFERENCE_ENVELOPE' if operators else 'DIRECT_LOW_PATIENT_MODE',
        B_patient_ids=list(base.preprocessing.metadata['training_patient_ids']),
        C_patient_ids=['calibration_p3'] if operators else [],
        B_case_ids=[c.case_id for c in cases],C_case_ids=['calibration_c3'] if operators else [],
        calibration_receipt_id='0'*64)
    return NativeJointOperatorPredictor(base,basis,coefficients,provenance=provenance)
