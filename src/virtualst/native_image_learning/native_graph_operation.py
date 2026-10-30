"""Raw graph-response finite learner, using the shared calibration transaction.

Construction source only: import performs source-byte bookkeeping, never material
loading, encoding or fitting. Raw f is the design, with one physical coefficient
per gene. There is no additional trainable amplitude or normalized-only decoder.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import torch
from torch import nn

from .amplitude_calibration import native_statistics
from .encoder import _indices
from .graph_response import GraphResponseModel, model_from_config
from .native_amplitude_operation import (
    NativeAmplitudeOperation, parameter_identity, scaler_identity, runtime_scalars,
    operation_source_pins as amplitude_source_pins,
    _IMPORTED_SOURCE_PINS as _AMPLITUDE_EXECUTION_PINS,
)
from .native_contextual import NativeContextTrainingScene
from .native_fit import NativeInitialization, bind_native_initialization, _model_fingerprint
from .profile_fit import _contract


def operation_source_pins():
    pins = amplitude_source_pins()
    if pins != _AMPLITUDE_EXECUTION_PINS:
        raise ValueError('loaded inherited finite learner differs from current source bytes')
    for name in ('graph_response.py', 'native_graph_operation.py', 'native_graph_persistence.py'):
        raw = Path(__file__).with_name(name).read_bytes()
        pins['native_image_learning/'+name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return pins


_IMPORTED_SOURCE_PINS = operation_source_pins()
_CLEAN_OPERATION = 'new_seeded_graph_strict_original14_then_rolecast_then_complete_bind'
_FIXTURE_OPERATION = 'new_seeded_graph_fixture_then_rolecast_then_complete_bind'


def _validate_initialization(base, groups):
    base.precision_state()
    binding = getattr(base, 'initialization_binding', None)
    receipt = getattr(base, 'clean_initialization_receipt', None)
    if not isinstance(binding, NativeInitialization) or not isinstance(receipt, dict):
        raise ValueError('initializer-created complete fresh graph ancestry required')
    binding.validate(groups)
    original = base.encoder.prefix_backbone == 'kaiko_block11'
    expected = _CLEAN_OPERATION if original else _FIXTURE_OPERATION
    if (receipt.get('operation') != expected or receipt.get('state_sha256') != binding.state_sha256
            or receipt.get('operative_scalars') != runtime_scalars(base)
            or tuple(groups) != getattr(base, 'initialization_fit_scope', None)
            or binding.state_sha256 != _model_fingerprint(base)
            or binding.supervision_ancestry != ('image_only' if original else 'fresh')):
        raise ValueError('complete graph model changed or initialization ancestry disagrees')
    if original:
        base.encoder.require_original_initial_tail()
    return dict(binding=asdict(binding), construction=copy.deepcopy(receipt),
                fit_scope=list(groups), precision=base.precision_state(),
                material=base.encoder.require_material_ready())


def _prepare(*, seed, config, fit_group_ids, source_identity, device,
             original_state=None, provenance=None, production):
    if (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63
            or not isinstance(config.get('encoder'), dict)
            or not isinstance(fit_group_ids, tuple) or not fit_group_ids
            or len(set(fit_group_ids)) != len(fit_group_ids)
            or not all(isinstance(g, str) and g for g in fit_group_ids)):
        raise ValueError('seed, encoder CONFIG and ordered fitting groups required; no borrowed encoder')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = model_from_config(copy.deepcopy(config)).to(device=device, dtype=torch.float32)
    if production:
        if base.encoder.prefix_backbone != 'kaiko_block11':
            raise ValueError('strict original14 route required for production')
        base.encoder.initialize_original_tail(original_state, provenance)
        base.encoder.require_original_initial_tail()
    elif base.encoder.prefix_backbone == 'kaiko_block11':
        raise ValueError('random proper tail cannot be qualified as a fixture')
    base.apply_precision_policy(device)
    base.initialization_seed = seed
    base.initialization_binding = bind_native_initialization(base,
        supervision_ancestry='image_only' if production else 'fresh',
        source_identity=source_identity, seed=seed)
    base.clean_initialization_receipt = dict(operation=_CLEAN_OPERATION if production else _FIXTURE_OPERATION,
        state_sha256=base.initialization_binding.state_sha256,
        operative_scalars=runtime_scalars(base),
        material=base.encoder.require_material_ready())
    base.initialization_fit_scope = fit_group_ids
    _validate_initialization(base, fit_group_ids)
    return base


def prepare_graph_production(*, seed, config, original_state, provenance,
                             fit_group_ids, source_identity, device='cpu'):
    """Construct NEW whole graph, install actual original14, then bind all state."""
    return _prepare(seed=seed, config=config, original_state=original_state, provenance=provenance,
        fit_group_ids=fit_group_ids, source_identity=source_identity, device=device, production=True)


def prepare_graph_fixture(*, seed, config, fit_group_ids, source_identity, device='cpu'):
    return _prepare(seed=seed, config=config, fit_group_ids=fit_group_ids,
                    source_identity=source_identity, device=device, production=False)


class NativeGraphOperation(NativeAmplitudeOperation):
    """Same literal finite-J adjoint/rollback as A-CAL; distinct raw design.

    The shared learner's four narrow protocol hooks keep source/initialization
    and coefficient-template semantics explicit. No copied outer optimizer.
    """
    def __init__(self, base: GraphResponseModel, *, fit_groups: tuple[str, ...],training_targets=None):
        nn.Module.__init__(self)
        if not isinstance(base, GraphResponseModel):
            raise ValueError('actual complete graph response model required')
        self.base_initialization = _validate_initialization(base, fit_groups)
        self.base = base
        self.fit_groups = fit_groups
        self._training_targets=training_targets
        self.initial_parameter_identity = parameter_identity(self)
        self.execution_source_pins = copy.deepcopy(_IMPORTED_SOURCE_PINS)
        if self.execution_source_pins != operation_source_pins():
            raise ValueError('loaded graph consumer differs from source bytes')

    def _calibration_identity(self):
        return 'raw_f_P1_physical_count_per_response_v1'

    def _calibration_template(self):
        return self.base.gene_embeddings

    def _operation_source_pins(self):
        return operation_source_pins()

    def _fixed_initial(self, scenes, weights, schedule, metric_mode, prediction_penalty):
        if metric_mode != 'coefficient' or prediction_penalty is not None:
            raise ValueError('raw graph operation requires physical coefficient ridge')
        if not math.isfinite(schedule.initialization_floor) or schedule.initialization_floor <= 0:
            raise ValueError('positive finite coefficient initialization floor required')
        numerator = torch.zeros(self.base.n_genes, dtype=torch.float64)
        denominator = torch.zeros_like(numerator)
        for scene in scenes:
            scene.validate()
            mask = scene.observed.to(device='cpu', dtype=torch.float64)
            y = self._training_target(scene).to(device='cpu', dtype=torch.float64)
            numerator += weights[scene.group_id]*(mask*y).sum(0)
            denominator += weights[scene.group_id]*mask.sum(0)
        if bool((denominator <= 0).any()):
            raise ValueError('every graph coefficient requires observed fitting counts')
        raw = numerator/denominator
        if not bool(torch.isfinite(raw).all()):
            raise FloatingPointError('nonfinite graph fitting mean')
        initialized = raw.clamp_min(schedule.initialization_floor)
        receipt = dict(definition='group_weighted_observed_native_training_target_mean_numeric_initializer',
            raw_mean=raw.tolist(), initialized_coefficients=initialized.tolist(),
            positive_floor=schedule.initialization_floor,
            coefficient_unit='count_per_raw_response_unit', response_unit='bounded_dimensionless_model_response',
            interpretation='fixed numeric initializer in declared coefficient units; no homogeneous-count identity',
            ridge_unit='native_weighted_count_squared_per_coefficient_squared',
            target_provenance=self._target_provenance())
        return initialized.to(self._calibration_template())[:, None], receipt, schedule.coefficient_penalty

    def parameter_multipliers(self):
        aliases = list(self.named_parameters(remove_duplicate=False))
        if len({id(p) for _, p in aliases}) != len(aliases) or any(not p.requires_grad for _, p in aliases):
            raise ValueError('exhaustive disjoint trainable graph role partition required')
        roles = []
        for name, value in self.named_parameters():
            role = (self.base.encoder.parameter_role(name[len('base.encoder.'):])
                    if name.startswith('base.encoder.') else 'graph_response')
            roles.append(dict(name=name, role=role, multiplier=.01 if role == 'pretrained_tail' else 1.,
                              dtype=str(value.dtype), values=value.numel()))
        return roles

    def statistics(self, scene, scaler, raw_weight, first=0, last=None):
        scene.validate()
        context = self.base.encoder(scene.evidence, scaler)
        raw = self.base.native_design(context, first, last)
        # basis=1 and ell=0 are constants: calibration sees RAW f, never f/sum f.
        return native_statistics(raw, raw.new_ones(1), raw.new_zeros(raw.shape[1]),
                                 self._training_target(scene,first,last), scene.observed[:, first:last], raw_weight)

    def fit_finite(self, scenes, scaler, *, schedule, metric_mode='coefficient', prediction_penalty=None):
        if not scenes or not all(isinstance(s, NativeContextTrainingScene) for s in scenes):
            raise ValueError('complete typed native fitting scenes required')
        for scene in scenes:
            scene.validate()
        if tuple(dict.fromkeys(s.group_id for s in scenes)) != self.fit_groups:
            raise ValueError('exact ordered graph fitting scope required')
        return super().fit_finite(scenes, scaler, schedule=schedule,
                                 metric_mode=metric_mode, prediction_penalty=prediction_penalty)

    def calibration_and_gradient(self, scenes, scaler, *, metric_mode, **kwargs):
        if (metric_mode != 'coefficient' or not scenes
                or not all(isinstance(s, NativeContextTrainingScene) for s in scenes)):
            raise ValueError('typed native scenes and physical graph coefficient objective required')
        self.base.precision_state()
        return super().calibration_and_gradient(scenes, scaler, metric_mode=metric_mode, **kwargs)

    def predict(self, evidence, scaler, state, *, native_ids=None, gene_ids=None, requested_contract=None):
        if (parameter_identity(self) != state.parameter_identity
                or state.execution_source_pins != self.execution_source_pins
                or state.execution_source_pins != operation_source_pins()):
            raise ValueError('stale graph theta/calibration/source rejected')
        evidence.validate()
        evidence.identity.require_fitting_ancestry(state.fit_groups)
        if (scaler_identity(scaler) != state.scaler_identity or scaler.fit_group_ids != state.fit_groups
                or _contract(evidence) != state.evidence_contract or self.fit_groups != state.fit_groups):
            raise ValueError('saved fitting scaler, groups and evidence convention required')
        from .observation import ObservationContract
        ObservationContract.from_dict(state.observation_contract).validate_request(requested_contract)
        if gene_ids is not None and (not gene_ids or len(set(gene_ids)) != len(gene_ids)
                                     or any(g not in state.gene_ids for g in gene_ids)):
            raise ValueError('ordered calibrated gene subset required')
        self.base.precision_state()
        with torch.enable_grad():
            context = self.base.encoder(evidence, scaler)
            outputs = []
            for first in range(0, self.base.n_genes, self.base.gene_chunk):
                last = min(first+self.base.gene_chunk, self.base.n_genes)
                raw = self.base.native_design(context, first, last)
                outputs.append((raw*state.coefficients[first:last, 0][None]).detach())
        mean = torch.cat(outputs, -1)
        if gene_ids is not None:
            mean = mean[:, [state.gene_ids.index(g) for g in gene_ids]]
        return mean[_indices(evidence.geometry.native_ids, native_ids, mean.device)]
