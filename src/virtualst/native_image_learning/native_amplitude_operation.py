"""Construction consumer for actual native contextual AND generic shape models.

This supplies full-scene calibration, all-parameter VJPs and H-only query. It is
not wired to the production CLI or its saved-predictor schema. No run on import.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import copy
import time

import torch
from torch import Tensor, nn

from .amplitude_calibration import (
    SharedLogAmplitude, eligible_scene_weights, native_statistics,
    replay_calibration, query_amplitude,
)
from .encoder import _indices
from .native_contextual import NativeContextModel
from .profile_fit import _group_weights, _contract


def operation_source_pins():
    from .profile_fit import _source_pins
    pins=_source_pins()
    for name in ('amplitude_calibration.py','native_amplitude_operation.py','native_amplitude_persistence.py',
                 'training_targets.py','crossfit_teacher.py'):
        raw=Path(__file__).with_name(name).read_bytes()
        pins['native_image_learning/'+name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return pins


_IMPORTED_SOURCE_PINS=operation_source_pins() # source metadata only, no input/model material


def runtime_scalars(module):
    return {path:{key:value for key,value in vars(child).items()
             if not key.startswith('_') and key not in ('training','initial_parameter_identity','initialization_seed')
             and isinstance(value,(str,int,float,bool,type(None)))} for path,child in module.named_modules()}


def parameter_identity(module):
    """Bind parameters AND prediction buffers/config, excluding work counters."""
    digest = hashlib.sha256()
    digest.update(json.dumps(module.base.config,sort_keys=True,allow_nan=False).encode())
    digest.update(module._calibration_identity().encode())
    # Public scalar bounds can otherwise drift independently of copied configs.
    for path,scalars in runtime_scalars(module).items():
        digest.update(json.dumps([path,scalars],sort_keys=True,allow_nan=False).encode())
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def scaler_identity(scaler):
    return hashlib.sha256(json.dumps(scaler.to_dict(),sort_keys=True,allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class NativeAmplitudeState:
    coefficients: Tensor
    log_rms: Tensor
    bypass: Tensor
    parameter_identity: str
    scaler_identity: str
    fit_groups: tuple[str, ...]
    gene_ids: tuple[str, ...]
    observation_contract: dict
    evidence_contract: dict
    eligibility_weights: Tensor
    metric_mode: str
    ridge: float
    sweeps: int
    objective: float
    initial_coefficients: Tensor
    execution_source_pins: dict
    training_target_provenance: dict


class NativeAmplitudeOperation(nn.Module):
    """Shared calibrator; molecular versus generic difference stays in base."""
    def __init__(self, base: NativeContextModel, *, rank: int, seed: int,
                 fit_groups: tuple[str, ...], rho_max: float = 1.,training_targets=None):
        super().__init__()
        if not isinstance(base, NativeContextModel):
            raise ValueError("actual contextual or contextual-generic native base required")
        # Validate actual complete clean base before adding the fresh amplitude
        # head. Production original14 ancestry is not synthesized by this bridge.
        self.base_initialization = base.validate_fit_initialization(fit_groups)
        self.base = base
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.amplitude = SharedLogAmplitude(2*base.encoder.hidden, base.n_genes, rank,
                                               rho_max=rho_max)
        self.amplitude.to(device=next(base.parameters()).device)
        self.fit_groups = fit_groups
        self.head_seed = seed
        self._training_targets=training_targets
        self.initial_parameter_identity = parameter_identity(self)
        self.execution_source_pins=copy.deepcopy(_IMPORTED_SOURCE_PINS)
        if self.execution_source_pins!=self._operation_source_pins():
            raise ValueError('loaded operation source differs from current file bytes')

    def parameter_multipliers(self):
        base_roles = self.base.parameter_multipliers(.01)
        return [dict(role, name='base.'+role['name']) for role in base_roles] + [
            dict(name='amplitude.'+name, role='shared_log_amplitude', multiplier=1.,
                 dtype=str(value.dtype), values=value.numel())
            for name, value in self.amplitude.named_parameters()]

    def _calibration_identity(self):
        return str(self.amplitude.rho_max)

    def _calibration_template(self):
        return next(self.amplitude.parameters())

    def _operation_source_pins(self):
        return operation_source_pins()

    def _training_target(self,scene,first=0,last=None):
        provider=getattr(self,'_training_targets',None)
        if provider is None or provider.is_raw:
            return scene.counts[:,first:last]
        target=provider.target(scene,first,last)
        expected=scene.counts[:,first:last]
        observed=scene.observed[:,first:last]
        space=provider.provenance().get('target_space')
        if space not in ('nonnegative_surrogate','signed_surrogate'):
            raise ValueError('explicit frozen surrogate target space required')
        if not isinstance(target,Tensor) or target.requires_grad or target.shape!=expected.shape or not target.is_floating_point() or not bool(torch.isfinite(target).all()) or bool((target[~observed]!=0).any()):
            raise ValueError('fixed finite real native-scale targets with original missingness required')
        if space!='signed_surrogate' and bool((target<0).any()):
            raise ValueError('negative training target needs explicit signed surrogate provenance')
        return target

    def bind_training_targets(self,provider,scenes):
        if getattr(self,'_prediction_only',False) or parameter_identity(self)!=self.initial_parameter_identity:
            raise ValueError('training targets bind only to a complete fresh student')
        if tuple(dict.fromkeys(scene.group_id for scene in scenes))!=self.fit_groups:
            raise ValueError('target provider and student fitting groups disagree')
        provider.validate(scenes)
        provenance=provider.provenance()
        if provenance.get('endpoint')!='original_Y': raise ValueError('raw original Y endpoint required')
        self._training_targets=provider

    def _target_provenance(self):
        provider=getattr(self,'_training_targets',None)
        if provider is None:
            return dict(kind='raw_native_counts',training_target='original_Y',endpoint='original_Y',target_space='original_raw_counts')
        return copy.deepcopy(provider.provenance())

    def _validate_training_targets(self,scenes):
        provider=getattr(self,'_training_targets',None)
        if provider is not None:
            provider.validate(scenes)

    def _target_mean_initialization(self,scenes,weights,floor):
        numerator=torch.zeros(self.base.n_genes,dtype=torch.float64)
        denominator=torch.zeros_like(numerator)
        for scene in scenes:
            scene.validate()
            mask=scene.observed.to(device='cpu',dtype=torch.float64)
            target=self._training_target(scene).to(device='cpu',dtype=torch.float64)
            numerator+=weights[scene.group_id]*(mask*target).sum(0)
            denominator+=weights[scene.group_id]*mask.sum(0)
        if bool((denominator<=0).any()): raise ValueError('every gene requires observed fitting target')
        raw=numerator/denominator
        return raw.clamp_min(floor),dict(definition='group_weighted_frozen_Z_mean',unfloored_target_mean=raw.tolist(),
            positive_floor=floor,target_provenance=self._target_provenance())

    def _fixed_initial(self,scenes,weights,schedule,metric_mode,prediction_penalty):
        if metric_mode=='coefficient':
            if prediction_penalty is not None:
                raise ValueError('physical coefficient prior has its own units')
            provider=getattr(self,'_training_targets',None)
            if provider is None or provider.is_raw:
                mean,receipt=self.base.calibration_initialization(scenes,weights,floor=schedule.initialization_floor)
            else:
                mean,receipt=self._target_mean_initialization(scenes,weights,schedule.initialization_floor)
            initial=mean.to(self._calibration_template())[:,None].repeat(1,self.base.coefficient_count)
            return initial,receipt,schedule.coefficient_penalty/self.base.coefficient_count
        if prediction_penalty is None or not 0<prediction_penalty<float('inf'):
            raise ValueError('separately declared positive dimensionless prediction penalty required')
        initial=self._calibration_template().new_zeros(self.base.n_genes,self.base.coefficient_count)
        return initial,{'definition':'explicit_zero_c0_changed_learning_opportunity'},prediction_penalty

    def statistics(self, scene, scaler, raw_weight, first=0, last=None):
        scene.validate()
        shape = self.base.shapes(scene.evidence, scaler, gene_start=first, gene_stop=last)
        qbar = (shape.mixture[:, None, None]*shape.q).sum(0)
        ell = self.amplitude(shape.context.full_summary, first, last)
        return native_statistics(qbar, shape.basis, ell, self._training_target(scene,first,last),
                                 scene.observed[:, first:last], raw_weight)

    def calibration_and_gradient(self, scenes, scaler, *, metric_mode: str,
                                 ridge: float, sweeps: int, gene_chunk: int = 64,
                                 initial_coefficients: Tensor | None = None,
                                 max_statistic_values=20_000_000,max_profile_tape_values=80_000_000):
        """No parameter update; return a matched complete calibration state/VJP.

        Zero c0 is the default. Physical coefficient mode also accepts a fixed
        fitting-only c0; the outer learner obtains it from the actual base's
        native calibration initializer. Covariant energy modes require zero.
        ridge is lambda_c/P for coefficient mode, dimensionless lambda_pred for
        prediction_energy; these are different priors, not the same tuning unit.
        """
        if not scenes or gene_chunk < 1:
            raise ValueError("full fitting scenes and positive gene block required")
        self._validate_training_targets(scenes)
        target_provenance=self._target_provenance()
        if self.execution_source_pins!=self._operation_source_pins():
            raise ValueError('source changed since complete operation construction')
        g=min(gene_chunk,self.base.n_genes);p=self.base.coefficient_count;d=len(scenes)
        if g*p*p>max_statistic_values or g*p*p*(d+sweeps+3)+4*d*g+d*p>max_profile_tape_values:
            raise ValueError('declared finite statistic/profile tape budget exceeded')
        groups = tuple(dict.fromkeys(scene.group_id for scene in scenes))
        if groups != self.fit_groups or scaler.fit_group_ids != groups:
            raise ValueError("exact fitting ancestry and scaler membership required")
        genes = scenes[0].gene_ids
        if len(genes) != self.base.n_genes:
            raise ValueError("ordered panel width must equal the actual model gene width")
        contract = scenes[0].observation_contract
        evidence_contract = _contract(scenes[0].evidence)
        for scene in scenes:
            scene.validate()
            scene.evidence.identity.require_fitting_ancestry(groups)
            if scene.gene_ids != genes or scene.observation_contract != contract or _contract(scene.evidence) != evidence_contract:
                raise ValueError("matched panel, assay and lawful evidence contract required")
        if scaler.fit_scene_ids != tuple(scene.evidence.identity.scene_id for scene in scenes):
            raise ValueError("scaler must use exactly these ordered fitting scenes")
        stamp = parameter_identity(self)
        weights = _group_weights(scenes)
        eligibility = torch.stack([scene.observed.any(0) for scene in scenes])
        if not bool(eligibility.any(0).all()):
            raise ValueError("every admitted panel gene requires fitting observations")
        amplitude_weights = eligible_scene_weights(eligibility, [s.group_id for s in scenes])
        parameters = list(self.parameters())
        if initial_coefficients is None:
            initial_coefficients=self._calibration_template().new_zeros(self.base.n_genes,self.base.coefficient_count)
        if initial_coefficients.shape!=(self.base.n_genes,self.base.coefficient_count) or initial_coefficients.requires_grad:
            raise ValueError("fixed full-panel coefficient initialization required")
        gradients = [torch.zeros_like(p) for p in parameters]
        results = []
        for first in range(0, self.base.n_genes, gene_chunk):
            last = min(first+gene_chunk, self.base.n_genes)
            c0 = initial_coefficients[first:last]
            result, partial = replay_calibration(
                lambda d: self.statistics(scenes[d], scaler, weights[scenes[d].group_id], first, last),
                len(scenes), amplitude_weights[:, first:last].to(c0), c0,
                ridge=ridge, sweeps=sweeps, parameters=parameters, metric_mode=metric_mode)
            gradients = [g+v for g,v in zip(gradients,partial)]
            # Retain prediction state only, not every gene block's Gram/metric
            # or D-by-G amplitude diagnostics under a per-block tape budget.
            results.append((result.coefficients,result.log_rms,result.bypass,float(result.objective)))
            del result,partial
        # Existing molecular/generic regularizers retain all finite paths. No
        # trainable parameter is updated between global blocks or this gradient.
        regularizer = self.base.regularization_loss()
        local = (torch.autograd.grad(regularizer, parameters, allow_unused=True)
                 if regularizer.requires_grad else [None]*len(parameters))
        gradients = [g+(torch.zeros_like(p) if v is None else v.detach())
                     for g,p,v in zip(gradients,parameters,local)]
        if stamp != parameter_identity(self):
            raise ValueError("parameters changed during full calibration")
        self._validate_training_targets(scenes)
        if target_provenance!=self._target_provenance():
            raise ValueError('frozen training target identity changed during finite calibration')
        state = NativeAmplitudeState(torch.cat([r[0] for r in results]),
            torch.cat([r[1] for r in results]),torch.cat([r[2] for r in results]),
            stamp,scaler_identity(scaler),groups,genes,contract.to_dict(),evidence_contract,amplitude_weights,
            metric_mode,ridge,sweeps,sum(r[3] for r in results)+float(regularizer.detach()),
            initial_coefficients.detach().clone(),copy.deepcopy(self.execution_source_pins),target_provenance)
        return state, gradients

    def fit_finite(self, scenes, scaler, *, schedule, metric_mode='coefficient',
                   prediction_penalty=None):
        """Finite full-objective transactions; no experiment or CLI is launched.

        Coefficient mode retains original physical lambda_c/P, fit-mean c0,
        exact finite J and proper-tail .01 direction. Energy modes use zero c0
        and a separately specified dimensionless penalty with no /P.
        """
        from .profile_fit import ProfileSchedule, apply_profile_direction
        if getattr(self,'_prediction_only',False):
            raise ValueError('saved-only predictor cannot be relabeled as fresh fitting initialization')
        if not isinstance(schedule,ProfileSchedule) or schedule.theta_penalty!=0:
            raise ValueError("explicit schedule; this operation has model penalty only, no extra theta penalty")
        if parameter_identity(self)!=self.initial_parameter_identity:
            raise ValueError("outer fitting requires the complete fresh bound initialization")
        weights=_group_weights(scenes)
        self._validate_training_targets(scenes)
        target_provenance=self._target_provenance()
        initial,initial_receipt,ridge=self._fixed_initial(scenes,weights,schedule,metric_mode,prediction_penalty)
        started=time.perf_counter()
        deadline=None if schedule.max_seconds is None else started+schedule.max_seconds
        calls=0
        def supervision_identity():
            digest=hashlib.sha256()
            for scene in scenes:
                digest.update(json.dumps([scene.group_id,scene.gene_ids,scene.native_ids]).encode())
                for value in (scene.counts,scene.observed,self._training_target(scene)):
                    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()
        supervision_stamp=supervision_identity()
        from dataclasses import fields,is_dataclass
        def evidence_versions(value):
            if isinstance(value,Tensor): return (id(value),value._version,str(value.dtype),tuple(value.shape))
            if is_dataclass(value): return tuple((f.name,evidence_versions(getattr(value,f.name))) for f in fields(value))
            if isinstance(value,(tuple,list)): return tuple(evidence_versions(v) for v in value)
            if isinstance(value,dict): return tuple((key,evidence_versions(v)) for key,v in sorted(value.items()))
            return value
        evidence_stamp=tuple(evidence_versions(scene.evidence) for scene in scenes)
        def evaluate():
            nonlocal calls
            self._validate_training_targets(scenes)
            if target_provenance!=self._target_provenance():
                raise ValueError('frozen target provenance changed within fixed outer objective')
            if deadline is not None and time.perf_counter()>=deadline:
                raise TimeoutError('whole finite learner deadline')
            if supervision_identity()!=supervision_stamp:
                raise ValueError('fitting supervision changed within the fixed finite objective')
            if tuple(evidence_versions(scene.evidence) for scene in scenes)!=evidence_stamp:
                raise ValueError('fixed fitting H/design object or tensor version changed')
            calls+=1
            state,gradients=self.calibration_and_gradient(scenes,scaler,metric_mode=metric_mode,
                ridge=ridge,sweeps=schedule.coordinate_sweeps,gene_chunk=schedule.profile_gene_chunk,
                initial_coefficients=initial,max_statistic_values=schedule.max_statistic_values,
                max_profile_tape_values=schedule.max_profile_tape_values)
            if supervision_identity()!=supervision_stamp:
                raise ValueError('fitting supervision changed during objective evaluation')
            if tuple(evidence_versions(scene.evidence) for scene in scenes)!=evidence_stamp:
                raise ValueError('fixed fitting H/design changed during objective evaluation')
            if deadline is not None and time.perf_counter()>=deadline:
                raise TimeoutError('completed evaluation exceeded original deadline; not accepted')
            if not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError('nonfinite complete finite-calibration gradient')
            return state,gradients
        accepted,gradients=evaluate() # failure here returns no invented fitted state
        history=[dict(event='initial',objective=accepted.objective)]
        parameters=list(self.parameters())
        roles=self.parameter_multipliers()
        if [role['name'] for role in roles]!=[name for name,_ in self.named_parameters()]:
            raise ValueError('complete ordered disjoint parameter-role partition required')
        status='FINITE_STEPS_COMPLETE'
        attempted=0;committed=0
        for step in range(schedule.outer_steps):
            snapshot=copy.deepcopy(self.state_dict())
            before=[p.detach().clone() for p in parameters]
            succeeded=False
            for trial in range(schedule.backtracks):
                attempted+=1
                rate=schedule.learning_rate*schedule.shrink**trial
                self.load_state_dict(snapshot)
                try:
                    changed=apply_profile_direction(parameters,before,gradients,roles,rate)
                    if not changed:
                        history.append(dict(event='rounded_zero_direction',step=step,trial=trial));break
                    proposed,new_gradients=evaluate()
                except (TimeoutError,FloatingPointError) as error:
                    history.append(dict(event=type(error).__name__,step=step,trial=trial,reason=str(error)))
                    if isinstance(error,TimeoutError):
                        status='TIMEOUT_LAST_ACCEPTED';break
                    continue
                except BaseException:
                    self.load_state_dict(snapshot)
                    raise
                if proposed.objective<accepted.objective-schedule.min_decrease:
                    history.append(dict(event='accepted',step=step,trial=trial,objective=proposed.objective,
                                        previous_objective=accepted.objective))
                    accepted,gradients=proposed,new_gradients
                    committed+=1;succeeded=True;break
                history.append(dict(event='rejected',step=step,trial=trial,objective=proposed.objective))
            if not succeeded:
                self.load_state_dict(snapshot)
                if status!='TIMEOUT_LAST_ACCEPTED': status='STALLED_NOT_CONVERGENCE'
                break
        if parameter_identity(self)!=accepted.parameter_identity:
            raise ValueError('terminal theta/coefficient/RMS transaction mismatch')
        # Same-state diagnostics preserve original Y as the native endpoint.
        # These H-only passes do not select or refit an accepted surrogate step.
        raw_mse=None;target_mse=None;diagnostics_status='SKIPPED_DEADLINE';diagnostic_visits=0
        if deadline is None or time.perf_counter()<deadline:
            try:
                self._validate_training_targets(scenes)
                raw_total=0.;target_total=0.
                for scene in scenes:
                    if deadline is not None and time.perf_counter()>=deadline: break
                    diagnostic_visits+=1
                    prediction=self.predict(scene.evidence,scaler,accepted,
                        requested_contract=scene.observation_contract)
                    if deadline is not None and time.perf_counter()>=deadline: break
                    mask=scene.observed.to(prediction.device)
                    y=scene.counts.to(prediction)
                    z=self._training_target(scene).to(prediction)
                    raw_total+=weights[scene.group_id]*float((prediction-y)[mask].square().sum())
                    target_total+=weights[scene.group_id]*float((prediction-z)[mask].square().sum())
                else:
                    raw_mse=raw_total;target_mse=target_total;diagnostics_status='COMPLETE'
            except Exception as error:
                diagnostics_status='FAILED_'+type(error).__name__
        return accepted,dict(status=status,attempted=attempted,accepted=committed,
            full_calibration_gradient_evaluations=calls,history=history,initialization=initial_receipt,
            metric_mode=metric_mode,ridge=ridge,finite_sweeps=schedule.coordinate_sweeps,
            supervision_identity=supervision_stamp,
            training_target_provenance=target_provenance,
            objective_semantics=('original native-unit half-risk + penalties' if getattr(self,'_training_targets',None) is None or self._training_targets.is_raw else 'frozen surrogate native-unit half-risk + penalties'),
            endpoint='original_Y',
            diagnostic_raw_native_group_mse=raw_mse,diagnostic_training_target_group_mse=target_mse,
            diagnostics_status=diagnostics_status,diagnostic_H_only_query_visits=diagnostic_visits,
            elapsed_seconds=time.perf_counter()-started,scientific_efficacy='UNMEASURED',pilot_released=False)

    def predict(self, evidence, scaler, state: NativeAmplitudeState, *, native_ids=None,
                gene_ids=None, requested_contract=None):
        """H-only full-universe query; no target totals or query calibration."""
        if parameter_identity(self) != state.parameter_identity:
            raise ValueError("stale theta/coefficient/amplitude state rejected")
        evidence.validate()
        evidence.identity.require_fitting_ancestry(state.fit_groups)
        if scaler_identity(scaler) != state.scaler_identity or scaler.fit_group_ids != state.fit_groups or _contract(evidence) != state.evidence_contract:
            raise ValueError("saved fitting scaler/evidence convention required")
        from .observation import ObservationContract
        ObservationContract.from_dict(state.observation_contract).validate_request(requested_contract)
        if gene_ids is not None and (not gene_ids or len(set(gene_ids)) != len(gene_ids) or any(g not in state.gene_ids for g in gene_ids)):
            raise ValueError("ordered calibrated query gene subset required")
        with torch.enable_grad():
            context = self.base.encoder(evidence, scaler)
            outputs = []
            for first in range(0,self.base.n_genes,self.base.gene_chunk):
                last=min(first+self.base.gene_chunk,self.base.n_genes)
                shape=self.base.shape_from_context(context,gene_start=first,gene_stop=last)
                qbar=(shape.mixture[:,None,None]*shape.q).sum(0)
                ell=self.amplitude(shape.context.full_summary,first,last)
                a=query_amplitude(ell,state.log_rms[first:last],state.bypass[first:last])
                outputs.append((qbar*a[None]*(state.coefficients[first:last]@shape.basis)[None]).detach())
        mean=torch.cat(outputs,-1)
        if gene_ids is not None:
            mean=mean[:,[state.gene_ids.index(g) for g in gene_ids]]
        return mean[_indices(evidence.geometry.native_ids,native_ids,mean.device)]
