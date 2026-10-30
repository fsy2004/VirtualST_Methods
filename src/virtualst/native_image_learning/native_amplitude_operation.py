"""Construction consumer for actual native contextual AND generic shape models.

This supplies full-scene calibration, all-parameter VJPs and H-only query. It is
not wired to the production CLI or its saved-predictor schema. No run on import.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import torch
from torch import Tensor, nn

from .amplitude_calibration import (
    SharedLogAmplitude, eligible_scene_weights, native_statistics,
    replay_calibration, query_amplitude,
)
from .encoder import _indices
from .native_contextual import NativeContextModel
from .profile_fit import _group_weights, _contract


def parameter_identity(module):
    """Bind parameters AND prediction buffers/config, excluding work counters."""
    digest = hashlib.sha256()
    digest.update(json.dumps(module.base.config,sort_keys=True,allow_nan=False).encode())
    digest.update(str(module.amplitude.rho_max).encode())
    # Public scalar bounds can otherwise drift independently of copied configs.
    for path, child in module.named_modules():
        scalars={key:value for key,value in vars(child).items()
                 if not key.startswith('_') and key!='training'
                 and isinstance(value,(str,int,float,bool,type(None)))}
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


class NativeAmplitudeOperation(nn.Module):
    """Shared calibrator; molecular versus generic difference stays in base."""
    def __init__(self, base: NativeContextModel, *, rank: int, seed: int,
                 fit_groups: tuple[str, ...], rho_max: float = 1.):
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
        self.initial_parameter_identity = parameter_identity(self)

    def parameter_multipliers(self):
        base_roles = self.base.parameter_multipliers(.01)
        return [dict(role, name='base.'+role['name']) for role in base_roles] + [
            dict(name='amplitude.'+name, role='shared_log_amplitude', multiplier=1.,
                 dtype=str(value.dtype), values=value.numel())
            for name, value in self.amplitude.named_parameters()]

    def statistics(self, scene, scaler, raw_weight, first=0, last=None):
        scene.validate()
        shape = self.base.shapes(scene.evidence, scaler, gene_start=first, gene_stop=last)
        qbar = (shape.mixture[:, None, None]*shape.q).sum(0)
        ell = self.amplitude(shape.context.full_summary, first, last)
        return native_statistics(qbar, shape.basis, ell, scene.counts[:, first:last],
                                 scene.observed[:, first:last], raw_weight)

    def calibration_and_gradient(self, scenes, scaler, *, metric_mode: str,
                                 ridge: float, sweeps: int, gene_chunk: int = 64):
        """No parameter update; return a matched complete calibration state/VJP.

        All branches currently use explicit zero c0. Coefficient-mode callers
        wanting historical nonzero c0 must keep the historical learner; this
        bridge does not silently claim that trajectory or its opportunity.
        ridge is lambda_c/P for coefficient mode, dimensionless lambda_pred for
        prediction_energy; these are different priors, not the same tuning unit.
        """
        if not scenes or gene_chunk < 1:
            raise ValueError("full fitting scenes and positive gene block required")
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
        gradients = [torch.zeros_like(p) for p in parameters]
        results = []
        for first in range(0, self.base.n_genes, gene_chunk):
            last = min(first+gene_chunk, self.base.n_genes)
            c0 = next(self.amplitude.parameters()).new_zeros(last-first, self.base.coefficient_count)
            result, partial = replay_calibration(
                lambda d: self.statistics(scenes[d], scaler, weights[scenes[d].group_id], first, last),
                len(scenes), amplitude_weights[:, first:last].to(c0), c0,
                ridge=ridge, sweeps=sweeps, parameters=parameters, metric_mode=metric_mode)
            gradients = [g+v for g,v in zip(gradients,partial)]
            results.append(result)
        # Existing molecular/generic regularizers retain all finite paths. No
        # trainable parameter is updated between global blocks or this gradient.
        regularizer = self.base.regularization_loss()
        local = (torch.autograd.grad(regularizer, parameters, allow_unused=True)
                 if regularizer.requires_grad else [None]*len(parameters))
        gradients = [g+(torch.zeros_like(p) if v is None else v.detach())
                     for g,p,v in zip(gradients,parameters,local)]
        if stamp != parameter_identity(self):
            raise ValueError("parameters changed during full calibration")
        state = NativeAmplitudeState(torch.cat([r.coefficients for r in results]),
            torch.cat([r.log_rms for r in results]),torch.cat([r.bypass for r in results]),
            stamp,scaler_identity(scaler),groups,genes,contract.to_dict(),evidence_contract,amplitude_weights,
            metric_mode,ridge,sweeps,sum(float(r.objective) for r in results)+float(regularizer.detach()))
        return state, gradients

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
