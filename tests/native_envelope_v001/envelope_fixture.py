"""Invented CPU inputs and explicit no-fit compiled states for NEW contracts."""
import numpy as np
import torch

from relation_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases
from test_training import cases_three_patients
from virtualst.native_relation_v002.contracts import CompiledRelationState, NativeImageEncoder
from virtualst.native_relation_v002.model import NativeRelationModel, RelationConfig
from virtualst.native_relation_v002.preprocessing import fit_preprocessing


def block_manifest(cases):
    """Predetermined geometric x-coordinate macroblocks; never accesses targets."""
    result={}
    for case in cases:
        image=case.image
        column=image.geometry_feature_names.index("x_coordinate")
        result[case.case_id]=tuple("x_"+str(int(value))
            for value in image.geometry[:,column].tolist())
    return result


def make_compiled_base(mode="query",cases=None):
    cases=make_cases() if cases is None else tuple(cases)
    pp=fit_preprocessing(cases,panel_size=4)
    encoder=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,device="cpu")
    model=NativeRelationModel(encoder,pp,
        config=RelationConfig(width=8,heads=2,probe_width=2,code_width=4,seed=37,mode=mode))
    # A saved state distinct from initialization, with no optimization or fit.
    with torch.no_grad():
        for index,parameter in enumerate(model.new_parameters()):parameter.add_(.0001*(index+1))
        for index,parameter in enumerate(model.image_parameters()):parameter.add_(.001*(index+1))
    patients=() if mode=="direct" else tuple(pp.metadata["training_patient_ids"])
    p,g,r=len(patients),len(pp.gene_ids),model.config.code_width
    codes=torch.arange(p*g*r,dtype=torch.float64).reshape(p,g,r)/100
    available=torch.ones((p,g),dtype=torch.bool)
    if p:
        available[0,0]=False;codes[~available]=0
    model.install_codes(CompiledRelationState(patients,pp.gene_ids,codes,available,
        model.prediction_identity(),{"kind":"constructed_only","compiler":"no_fit"}))
    model.eval()
    return model


def make_envelope(mode="query"):
    from virtualst.native_envelope_v001.basis import fit_basis
    from virtualst.native_envelope_v001.model import NativeEnvelopePredictor
    base=make_compiled_base(mode)
    basis=fit_basis(base,[case.image for case in make_cases()],anchors=1)
    patients=base.compiled_state.patient_ids
    coefficients=np.zeros((basis.K,len(patients),len(base.gene_ids)),dtype=np.float64)
    if patients:
        coefficients[:,0,:]=.125
        if len(patients)>1:coefficients[:,1,:]=.25
    provenance=dict(mode="REFERENCE_ENVELOPE" if patients else "DIRECT_LOW_PATIENT_MODE",
        B_patient_ids=list(base.preprocessing.metadata["training_patient_ids"]),
        C_patient_ids=["calibration_p3"] if patients else [],
        B_case_ids=[case.case_id for case in make_cases()],
        C_case_ids=["calibration_c3"] if patients else [],
        calibration_receipt_id="0"*64)
    return NativeEnvelopePredictor(base,basis,coefficients,provenance=provenance)
