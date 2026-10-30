"""Distinct saved-only amplitude predictor; never a training-resume schema."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import copy
import hashlib
import os
import uuid

import torch
from torch import nn

from .amplitude_calibration import SharedLogAmplitude
from .evidence import EvidenceScaler
from .native_amplitude_operation import (NativeAmplitudeOperation, NativeAmplitudeState,
    parameter_identity,scaler_identity,runtime_scalars,operation_source_pins)
from .native_contextual import model_from_config
from .profile_fit import _source_pins, _cpu


SCHEMA='virtualst.native_amplitude.saved_predictor.v2'


def source_pins():
    return operation_source_pins()


def validate_state(operation,state,scaler):
    import json
    if not isinstance(state.training_target_provenance,dict):
        raise ValueError('saved training target provenance required')
    json.dumps(state.training_target_provenance,allow_nan=False)
    if state.training_target_provenance.get('endpoint')!='original_Y' or state.training_target_provenance.get('target_space') not in ('original_raw_counts','nonnegative_surrogate','signed_surrogate'):
        raise ValueError('saved target provenance must retain original Y endpoint and explicit target space')
    teacher_pins=state.training_target_provenance.get('metadata',{}).get('teacher_execution_source_pins',{})
    provider_pins=state.training_target_provenance.get('provider_execution_source_pins',{})
    for name,pin in dict(provider_pins,**teacher_pins).items():
        if state.execution_source_pins.get(name)!=pin:
            raise ValueError('saved teacher/provider executed source differs from student provenance')
    if state.execution_source_pins!=operation.execution_source_pins or state.execution_source_pins!=operation._operation_source_pins():
        raise ValueError('execution source changed since the actual calibration')
    if parameter_identity(operation)!=state.parameter_identity or scaler_identity(scaler)!=state.scaler_identity:
        raise ValueError('saved terminal model/scaler/calibration state mismatch')
    g,p=operation.base.n_genes,operation.base.coefficient_count
    if len(state.gene_ids)!=g or len(set(state.gene_ids))!=g or state.coefficients.shape!=(g,p):
        raise ValueError('saved full ordered panel/coefficient shape mismatch')
    if state.log_rms.shape!=(g,) or state.bypass.shape!=(g,) or state.bypass.dtype!=torch.bool:
        raise ValueError('saved RMS/bypass shape mismatch')
    if state.initial_coefficients.shape!=(g,p) or state.eligibility_weights.ndim!=2 or state.eligibility_weights.shape[1]!=g:
        raise ValueError('saved initialization/availability shape mismatch')
    if scaler.fit_group_ids!=state.fit_groups or operation.fit_groups!=state.fit_groups:
        raise ValueError('saved complete fitting ancestry mismatch')
    for value in (state.coefficients,state.log_rms,state.initial_coefficients,state.eligibility_weights):
        if value.requires_grad or not bool(torch.isfinite(value).all()):
            raise ValueError('finite detached prediction/calibration state required')
    if bool((state.coefficients<0).any()) or bool((state.initial_coefficients<0).any()):
        raise ValueError('nonnegative saved calibration required')
    weights=state.eligibility_weights
    if bool((weights<0).any()) or not torch.equal(state.bypass,(weights>0).sum(0)<2):
        raise ValueError('saved bypass must match fixed eligible scenes')
    if bool(((weights.sum(0)-1).abs()>1e-12).any()):
        raise ValueError('saved per-gene eligible weights must sum to one')
    if state.metric_mode not in ('coefficient','design_diagonal','prediction_energy') or not 0<state.ridge<float('inf') or not isinstance(state.sweeps,int) or state.sweeps<1:
        raise ValueError('saved finite metric/ridge/sweep rule required')
    if state.metric_mode!='coefficient' and bool((state.initial_coefficients!=0).any()):
        raise ValueError('energy learner requires saved zero initialization')


class SavedAmplitudePredictor:
    def __init__(self,operation,state,scaler,receipt):
        from .native_contextual import NativeContextModel
        if not isinstance(operation,NativeAmplitudeOperation) or not isinstance(operation.base,NativeContextModel) or not isinstance(getattr(operation,'amplitude',None),SharedLogAmplitude):
            raise ValueError('distinct A-CAL operation required for this saved predictor schema')
        validate_state(operation,state,scaler)
        self.operation,self.state,self.scaler=operation,state,scaler
        self.receipt=copy.deepcopy(receipt)
        self.source_pins=copy.deepcopy(state.execution_source_pins)

    def predict(self,evidence,**kwargs):
        validate_state(self.operation,self.state,self.scaler)
        return self.operation.predict(evidence,self.scaler,self.state,**kwargs)

    def save(self,path):
        validate_state(self.operation,self.state,self.scaler)
        if self.source_pins!=self.operation._operation_source_pins():
            raise ValueError('source changed after this prediction state was bound')
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        payload=dict(schema=SCHEMA,source_pins=self.source_pins,
            base_config=copy.deepcopy(self.operation.base.config),
            operation_config=dict(rank=self.operation.amplitude.loadings.shape[1],
                rho_max=self.operation.amplitude.rho_max,seed=self.operation.head_seed,
                fit_groups=self.operation.fit_groups,
                initial_parameter_identity=self.operation.initial_parameter_identity,
                base_initialization=copy.deepcopy(self.operation.base_initialization)),
            model=_cpu(self.operation.state_dict()),numeric_state=runtime_scalars(self.operation),
            calibration=_cpu({f.name:getattr(self.state,f.name) for f in fields(self.state)}),
            scaler=self.scaler.to_dict(),receipt=copy.deepcopy(self.receipt))
        temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
        try:
            with temporary.open('xb') as stream:
                torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
            os.link(temporary,path) # atomic exclusive publication, never overwrite
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls,path,*,device='cpu',max_bytes=1_000_000_000):
        path=Path(path)
        if not path.is_file() or path.stat().st_size>max_bytes:
            raise ValueError('saved predictor absent or above explicit byte cap')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        expected={'schema','source_pins','base_config','operation_config','model','numeric_state','calibration','scaler','receipt'}
        if not isinstance(saved,dict) or set(saved)!=expected or saved['schema']!=SCHEMA or saved['source_pins']!=source_pins():
            raise ValueError('distinct saved-only schema and exact source identity required')
        cfg=saved['operation_config']
        with torch.random.fork_rng(devices=[]):
            base=model_from_config(saved['base_config']).apply_precision_policy(device)
            # Loading a verified terminal predictor is NOT fresh fitting. Do not
            # forge a clean initializer receipt or call the fitting constructor.
            operation=NativeAmplitudeOperation.__new__(NativeAmplitudeOperation)
            nn.Module.__init__(operation)
            operation.base=base
            operation.amplitude=SharedLogAmplitude(2*base.encoder.hidden,base.n_genes,cfg['rank'],rho_max=cfg['rho_max']).to(device)
        operation.fit_groups=tuple(cfg['fit_groups'])
        operation.head_seed=cfg['seed']
        operation.initial_parameter_identity=cfg['initial_parameter_identity']
        operation.base_initialization=cfg['base_initialization']
        operation.execution_source_pins=copy.deepcopy(saved['source_pins'])
        operation._prediction_only=True
        modules=dict(operation.named_modules())
        allowed=runtime_scalars(operation)
        if set(saved['numeric_state'])!=set(allowed) or any(set(values)!=set(allowed[name]) for name,values in saved['numeric_state'].items()):
            raise ValueError('saved operative scalar whitelist mismatch')
        for name,scalars in saved['numeric_state'].items():
            if name not in modules: raise ValueError('saved scalar module path mismatch')
            for key,value in scalars.items():
                if not hasattr(modules[name],key) or not isinstance(value,(str,int,float,bool,type(None))):
                    raise ValueError('saved operative scalar mismatch')
                setattr(modules[name],key,value)
        operation._prediction_only=True
        expected_dtypes={name:value.dtype for name,value in operation.state_dict().items()}
        if set(saved['model'])!=set(expected_dtypes) or any(value.dtype!=expected_dtypes[name] for name,value in saved['model'].items()):
            raise ValueError('exact mixed encoder32/context64 state required')
        operation.load_state_dict(saved['model'],strict=True)
        if not all(bool(torch.isfinite(value).all()) for value in operation.state_dict().values()):
            raise ValueError('nonfinite saved predictor tensors')
        calibration={key:(value.to(device) if isinstance(value,torch.Tensor) else value)
                     for key,value in saved['calibration'].items()}
        state=NativeAmplitudeState(**calibration)
        scaler=EvidenceScaler.from_dict(saved['scaler'])
        return cls(operation,state,scaler,saved['receipt'])
