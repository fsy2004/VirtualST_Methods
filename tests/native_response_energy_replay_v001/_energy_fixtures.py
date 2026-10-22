"""Invented RGB/count fixtures and unique process-ledger accounting."""
from dataclasses import replace
import time
import torch

from _tensor_fixtures import original,LEDGERS,new_ledger,factory
from virtualst.native_response_energy_replay_v001.contracts import EnergyReplayConfig
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_field_v001.contracts import FieldSpec,FieldTrainingConfig
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_optimized_v001.source import SourceSession,write_assay
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H,positive_qr
from virtualst.native_response_optimized_v001.model import DirectPredictor

DESCENDANT_LEDGER_SNAPSHOTS=[]


def energy_fixture(name,*,model=True,config_changes=None,max_array_bytes=None,zero_loss_case=False):
    directory,session,stores,config,limits,ledger=original.make_session(name,**(config_changes or {}))
    LEDGERS.append(ledger)
    if max_array_bytes is not None:
        limits=replace(limits,max_array_bytes=max_array_bytes)
    assays=dict(session.assays)
    if zero_loss_case:
        old=stores['b1'];shape=(len(old.support_ids),len(old.gene_ids))
        missing=torch.full(shape,float('nan'),dtype=torch.float64)
        masks=torch.zeros(shape,dtype=torch.bool)
        stores=dict(stores)
        stores['b1']=write_assay(directory/'b1z',missing,masks,
            old.support_ids,old.gene_ids,limits,ledger)
        assays['b1']=stores['b1']
    session=SourceSession(dict(session.cases),assays,limits=limits,ledger=ledger)
    deadline=time.monotonic()+300
    engine=ImageEngine(factory,device='cpu',base_reference=original.BASE,limits=limits,ledger=ledger)
    bank=engine.prepare(session.H_only(),tuple(session.cases),directory/'ib',deadline)
    B,C=('b0','b1','b2'),('c0',)
    spec=FieldSpec(config.panel_size,max(2,config.rank+1),config.rank,config.morphotypes,
        config.m,max_array_bytes=limits.max_array_bytes)
    fc=FieldTrainingConfig(1,.01,.01,.1,.01,.1)
    tc=TensorMetricConfig(536870912,100000000,67108864)
    ec=EnergyReplayConfig(268435456,1024)
    x=dict(directory=directory,session=session,stores=stores,config=config,limits=limits,
        ledger=ledger,deadline=deadline,engine=engine,bank=bank,B=B,C=C,
        field_spec=spec,field_config=fc,tensor_config=tc,energy_config=ec)
    if model:
        prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=deadline)
        prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,
            limits=limits,ledger=ledger,deadline=deadline) for cid in B}
        baseline=DirectPredictor(prep,config,engine).freeze()
        generator=torch.Generator(device='cpu').manual_seed(2301)
        W=positive_qr(torch.randn((spec.gene_count,spec.global_dim),
            dtype=torch.float64,generator=generator))
        S=torch.linspace(.2,-.3,spec.morphotypes*(spec.global_dim-spec.local_dim)*spec.local_dim,
            dtype=torch.float64).reshape(spec.morphotypes,spec.global_dim-spec.local_dim,spec.local_dim)
        predictor=FieldResidualPredictor(prep,config,engine,baseline,W,S,.7,
            field_spec=spec,field_config=fc)
        x.update(prep=prep,prepared=prepared,baseline=baseline,model=predictor)
    return x
