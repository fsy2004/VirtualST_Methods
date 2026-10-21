"""Invented RGB/native fixtures for NEW field contracts, authored UNEXECUTED.

Only test code is loaded under a private alias. Production modules always use
their canonical virtualst imports. VIRTUALST_OPT_TEST_OUTPUT must be set by ROOT
to a NEW exclusive work directory before any eventual execution.
"""
import importlib.util
from pathlib import Path
import time
import torch

from virtualst.native_response_field_v001.contracts import FieldSpec,FieldTrainingConfig
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H,positive_qr
from virtualst.native_response_optimized_v001.model import DirectPredictor

_path=Path(__file__).resolve().parents[1]/'native_response_optimized_v001'/'_fixtures.py'
_spec=importlib.util.spec_from_file_location('_virtualst_field_frozen_fixture',_path)
original=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(original)
factory=original.factory


def field_fixture(name,*,model=True):
    directory,session,stores,config,limits,ledger=original.make_session(name)
    deadline=time.monotonic()+240
    engine=ImageEngine(factory,device='cpu',base_reference=original.BASE,limits=limits,ledger=ledger)
    bank=engine.prepare(session.H_only(),tuple(session.cases),directory/'imagebank',deadline)
    B=('b0','b1','b2');C=('c0',)
    spec=FieldSpec(config.panel_size,2,config.rank,config.morphotypes,config.m,max_array_bytes=limits.max_array_bytes)
    field_config=FieldTrainingConfig(1,.01,.01,.1,.01,.1)
    result=dict(directory=directory,session=session,stores=stores,config=config,limits=limits,ledger=ledger,
        deadline=deadline,engine=engine,bank=bank,B=B,C=C,field_spec=spec,field_config=field_config)
    if model:
        prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=deadline)
        prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in B}
        baseline=DirectPredictor(prep,config,engine).freeze()
        generator=torch.Generator(device='cpu').manual_seed(2301)
        W=positive_qr(torch.randn((spec.gene_count,spec.global_dim),dtype=torch.float64,generator=generator))
        S=torch.tensor([[[.2]],[[-.3]]],dtype=torch.float64)
        predictor=FieldResidualPredictor(prep,config,engine,baseline,W,S,.7,field_spec=spec,field_config=field_config)
        result.update(prep=prep,prepared=prepared,baseline=baseline,model=predictor)
    return result
