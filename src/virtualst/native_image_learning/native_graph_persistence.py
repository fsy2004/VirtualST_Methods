"""Distinct saved-only raw graph predictor. No material/fit execution on import."""
from __future__ import annotations

import copy
from dataclasses import fields
import math
import os
from pathlib import Path
import uuid

import torch
from torch import nn

from .evidence import EvidenceScaler
from .graph_response import model_from_config
from .native_amplitude_operation import NativeAmplitudeState, runtime_scalars
from .native_amplitude_persistence import validate_state as validate_common_state
from .native_graph_operation import NativeGraphOperation, operation_source_pins
from .native_fit import NativeInitialization
from .profile_fit import _cpu


SCHEMA = 'virtualst.native_graph_raw_response.saved_predictor.v2'


def validate_state(operation, state, scaler):
    if not isinstance(operation, NativeGraphOperation) or not isinstance(state, NativeAmplitudeState):
        raise ValueError('distinct graph operation and finite calibration state required')
    validate_common_state(operation, state, scaler)
    operation.base.precision_state()
    if (operation.base.coefficient_count != 1 or state.metric_mode != 'coefficient'
            or not math.isfinite(state.objective) or not bool((state.log_rms == 0).all())):
        raise ValueError('raw f, P1 physical coefficient state and zero auxiliary log RMS required')
    if not isinstance(operation.base_initialization, dict) or not operation.base_initialization.get('construction'):
        raise ValueError('saved actual complete initial graph ancestry required')
    ancestry = operation.base_initialization
    binding = NativeInitialization(**ancestry['binding'])
    binding.validate(state.fit_groups)
    original = operation.base.encoder.prefix_backbone == 'kaiko_block11'
    expected = ('new_seeded_graph_strict_original14_then_rolecast_then_complete_bind' if original
                else 'new_seeded_graph_fixture_then_rolecast_then_complete_bind')
    if (tuple(ancestry['fit_scope']) != state.fit_groups
            or ancestry['construction'].get('operation') != expected
            or ancestry['construction'].get('state_sha256') != binding.state_sha256
            or ancestry['construction'].get('operative_scalars') != runtime_scalars(operation.base)
            or binding.supervision_ancestry != ('image_only' if original else 'fresh')
            or ancestry['precision'] != operation.base.precision_state()
            or ancestry['material'] != operation.base.encoder.require_material_ready()):
        raise ValueError('saved complete initial graph origin/scope/role precision disagree')


class SavedGraphPredictor:
    """A terminal H-only model, explicitly ineligible for fresh fitting."""
    def __init__(self, operation, state, scaler, receipt):
        validate_state(operation, state, scaler)
        self.operation, self.state, self.scaler = operation, state, scaler
        self.receipt = copy.deepcopy(receipt)
        self.source_pins = copy.deepcopy(state.execution_source_pins)

    def predict(self, evidence, **kwargs):
        validate_state(self.operation, self.state, self.scaler)
        return self.operation.predict(evidence, self.scaler, self.state, **kwargs)

    def save(self, path):
        validate_state(self.operation, self.state, self.scaler)
        if self.source_pins != operation_source_pins():
            raise ValueError('saved graph source differs from executed learner')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(schema=SCHEMA, source_pins=self.source_pins,
            base_config=copy.deepcopy(self.operation.base.config),
            operation_config=dict(fit_groups=self.operation.fit_groups,
                initial_parameter_identity=self.operation.initial_parameter_identity,
                base_initialization=copy.deepcopy(self.operation.base_initialization)),
            model=_cpu(self.operation.state_dict()), numeric_state=runtime_scalars(self.operation),
            calibration=_cpu({f.name: getattr(self.state, f.name) for f in fields(self.state)}),
            scaler=self.scaler.to_dict(), receipt=copy.deepcopy(self.receipt))
        temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
        try:
            with temporary.open('xb') as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, device='cpu', max_bytes=1_000_000_000):
        path = Path(path)
        if not path.is_file() or path.stat().st_size > max_bytes:
            raise ValueError('saved graph absent or above declared byte cap')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        expected = {'schema', 'source_pins', 'base_config', 'operation_config', 'model',
                    'numeric_state', 'calibration', 'scaler', 'receipt'}
        if (not isinstance(saved, dict) or set(saved) != expected or saved['schema'] != SCHEMA
                or saved['source_pins'] != operation_source_pins()):
            raise ValueError('distinct saved-only graph schema and complete source union required')
        cfg = saved['operation_config']
        if set(cfg) != {'fit_groups', 'initial_parameter_identity', 'base_initialization'}:
            raise ValueError('exact graph operation config required')
        with torch.random.fork_rng(devices=[]):
            base = model_from_config(saved['base_config']).apply_precision_policy(device)
        # This reconstructs terminal prediction state, never calls fresh factory,
        # original14 initializer, complete binding or any fitting method.
        operation = NativeGraphOperation.__new__(NativeGraphOperation)
        nn.Module.__init__(operation)
        operation.base = base
        operation.fit_groups = tuple(cfg['fit_groups'])
        operation.initial_parameter_identity = cfg['initial_parameter_identity']
        operation.base_initialization = copy.deepcopy(cfg['base_initialization'])
        operation.execution_source_pins = copy.deepcopy(saved['source_pins'])
        operation._prediction_only = True
        if saved['numeric_state'] != runtime_scalars(operation):
            raise ValueError('saved operative scalars must equal exact graph constructor roles')
        expected_state = operation.state_dict()
        if (set(saved['model']) != set(expected_state)
                or any(not isinstance(value, torch.Tensor) or value.dtype != expected_state[name].dtype
                       or value.shape != expected_state[name].shape for name, value in saved['model'].items())):
            raise ValueError('exact complete mixed encoder32/context64 graph tensor schema required')
        operation.load_state_dict(saved['model'], strict=True)
        if not all(bool(torch.isfinite(value).all()) for value in operation.state_dict().values()):
            raise ValueError('nonfinite saved graph tensors')
        calibration = {key: (value.to(device) if isinstance(value, torch.Tensor) else value)
                       for key, value in saved['calibration'].items()}
        state = NativeAmplitudeState(**calibration)
        scaler = EvidenceScaler.from_dict(saved['scaler'])
        return cls(operation, state, scaler, saved['receipt'])
