"""R-C contextual effective-stock shape; authored, not scientifically executed.

The finite CD learner in profile_fit is reused through TotalShapeModel's shape
interface. This module never loads data/weights or fits on import. E1 production
is a separate, presently unmet dependency. The field derivative is an inexact
implicit equation VJP, NOT the derivative of the finite PCG trajectory.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoder import EncodedScene, _indices
from .total_shape import TotalShapeModel, ShapeOutput, _contact
from ..formation_capture.cooperative import CooperativeFormationCapture
from ..formation_capture.core import (
    NumericalFailure, _FiniteVolume, _finite, _laplacian, sparse_project,
)


MODEL_FAMILY = "contextual_response_rc_v1"


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _bound(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


class _ContextualFormation(CooperativeFormationCapture):
    """Full formation with a response depending on atom H, shared across genes.

    The response is shared across components; capacities, states, sender,
    receiver, fields and occupancy retain the component axis throughout.
    No inherited static-table path may silently evaluate this new model.
    """

    def __init__(self, *, n_features, n_genes, n_states, n_channels, hidden,
                 occupancy, interaction_bound, solver, gene_chunk, perturbation,
                 response_rank, response_bound, modulation_bound, gain_log_bound,
                 tau_bound, atom_chunk, max_response_block_values,
                 checkpoint_response, loading_norm_min):
        super().__init__(n_features, n_genes, n_states, n_channels, hidden,
                         occupancy=occupancy, prior_mode="external",
                         interaction_bound=interaction_bound, solver=solver,
                         gene_chunk=gene_chunk)
        del self.profile_base, self.profile_main, self.profile_pair
        self.response_rank = response_rank
        self.response_bound, self.modulation_bound = response_bound, modulation_bound
        self.gain_log_bound, self.tau_bound = gain_log_bound, tau_bound
        self.atom_chunk = atom_chunk
        self.max_response_block_values = max_response_block_values
        self.checkpoint_response = checkpoint_response
        self.loading_norm_min = loading_norm_min
        self.raw_beta = nn.Parameter(perturbation * torch.randn(n_states, self.n_configurations, n_genes))
        if response_rank:
            self.context_net = nn.Linear(3*n_features, response_rank)
            self.raw_modulation = nn.Parameter(perturbation * torch.randn(n_states, self.n_configurations, response_rank))
            self.raw_loadings = nn.Parameter(torch.randn(n_genes, response_rank))
        else:
            self.context_net = None
            self.register_parameter("raw_modulation", None)
            self.register_parameter("raw_loadings", None)
        self.reset_work()

    def reset_work(self):
        super().reset_work()
        self.work.update(response_blocks=0, response_values=0,
                         response_checkpoint_calls=0, response_context_values=0,
                         formed_values=0, residual_matvecs=0,
                         residual_edge_rhs_visits=0, minimum_area=None,
                         primal_state_error_estimate=0.)

    def profiles(self):
        raise RuntimeError("contextual responses require complete atom H; no global profiles table")

    def _coefficients(self, *args, **kwargs):
        raise RuntimeError("use contextual_rates; static coeff@profiles is not this estimator")

    def response_parameters(self):
        beta = self.response_bound * torch.tanh(self.raw_beta)
        if not self.response_rank:
            return beta, None, None
        norm = torch.linalg.vector_norm(self.raw_loadings, dim=0, keepdim=True)
        _finite("response loading norms", norm)
        if bool((norm <= self.loading_norm_min).any()):
            raise NumericalFailure("response loading column lost declared nonzero norm; no silent flooring")
        return beta, self.modulation_bound * torch.tanh(self.raw_modulation), self.raw_loadings/norm

    def modulation_penalty(self):
        if not self.response_rank:
            return self.raw_beta.new_zeros(())
        modulation = self.modulation_bound * torch.tanh(self.raw_modulation)
        return .5 * modulation.square().mean()

    def formation_operands(self, w, *, features, areas, edge_index, edge_weight, contact):
        if w.ndim != 3 or w.shape[1:] != (features.shape[0], self.n_states):
            raise ValueError("complete [components,atoms,states] required")
        if features.ndim != 2 or features.shape[1] != self.n_features or w.shape[0] < 1:
            raise ValueError("formation feature/component axes changed")
        if any(t.requires_grad for t in (areas, edge_weight, contact)):
            raise ValueError("areas/topology/contact must remain fixed")
        _finite("contextual latent", w)
        self.work["formation_calls"] += 1
        self.work["joint_draws"] += w.shape[0]
        z = w[..., 0].exp()
        p = torch.cat((w[..., 1:], torch.zeros_like(w[..., :1])), -1).softmax(-1)
        sender, receiver = self._positive(self.raw_sender), self._positive(self.raw_receiver)
        sender, receiver = sender/sender.sum(0, keepdim=True), receiver/receiver.sum(0, keepdim=True)
        t, r = z[..., None]*(p@sender), p@receiver
        weights = self.conductances(features, edge_index, edge_weight)
        tau = self.tau_bound * torch.sigmoid(self.raw_tau)
        eta = torch.sigmoid(self.raw_eta)
        gamma = torch.exp(self.gain_log_bound * torch.tanh(self.log_gamma))
        for name, value in (("capacity", z), ("emission", t), ("conductance", weights), ("tau", tau), ("gamma", gamma)):
            _finite(name, value)
        if bool((areas <= 0).any()) or bool((z <= 0).any()):
            raise NumericalFailure("positive admitted areas/capacities required")
        u = _FiniteVolume.apply(t, areas, edge_index, weights, tau, self.solver, self.work)
        if bool((u < 0).any()):
            raise NumericalFailure("negative finite field; no clipping")
        # Independent true-residual summary; local equation-state error only.
        with torch.no_grad():
            residual = t - areas[None, :, None]*u - tau[None, None, :]*_laplacian(u, edge_index, weights)
            minimum = float(areas.min())
            _finite("contextual field true residual", residual)
            estimate = float(torch.linalg.vector_norm(residual, dim=1).max())/minimum
            previous = self.work["minimum_area"]
            self.work["minimum_area"] = minimum if previous is None else min(previous, minimum)
            self.work["primal_state_error_estimate"] = max(self.work["primal_state_error_estimate"], estimate)
            self.work["residual_matvecs"] += 1
            self.work["residual_edge_rhs_visits"] += edge_index.shape[1]*w.shape[0]*self.n_channels
        exposure = eta*sparse_project(contact, t/areas[None, :, None])+(1-eta)*u
        omega = self.occupancy_probabilities(gamma*r*exposure, p)
        coefficients = z[..., None, None]*p[..., :, None]*omega[..., None, :]
        _finite("contextual formation coefficients", coefficients)
        return coefficients

    def _response_block(self, coefficients, context_values, beta, modulation, loadings):
        # beta [S,Q,Gb]; one fixed scene-wide shift is a genuine R-C gauge.
        # Bounds keep exp representable without any local normalization/clipping.
        # Count visits before any op: nonreentrant checkpoint may stop replay
        # early once saved intermediates are regenerated. These are attempted
        # block/value visits, not exact allocator/kernel-work measurements.
        self.work["response_blocks"] += 1
        self.work["response_values"] += beta.numel()*(context_values.shape[0] if self.response_rank else 1)
        self.work["formed_values"] += coefficients.shape[0]*coefficients.shape[1]*beta.shape[-1]
        logits = beta[None]
        if self.response_rank:
            logits = logits + torch.einsum("ar,sqr,gr->asqg", context_values, modulation, loadings)
        response = torch.exp(logits - (self.response_bound + self.response_rank*self.modulation_bound))
        formed = torch.einsum("lasq,asqg->lag", coefficients, response)
        _finite("contextual formed measure", formed)
        return formed

    def contextual_rates(self, w, *, full_summary, gene_start, gene_stop,
                         features, areas, edge_index, edge_weight, contact, capture):
        if capture.requires_grad:
            raise ValueError("canonical capture is fixed")
        if not 0 <= gene_start < gene_stop <= self.n_genes:
            raise ValueError("gene block outside full fitted panel")
        coefficients = self.formation_operands(w, features=features, areas=areas,
            edge_index=edge_index, edge_weight=edge_weight, contact=contact)
        a = features.shape[0]
        if full_summary.shape != (2*self.n_features,):
            raise ValueError("complete H-only full-scene summary required")
        if self.response_rank:
            context_values = torch.tanh(self.context_net(torch.cat((features, full_summary.expand(a,-1)), -1)))
            self.work["response_context_values"] += context_values.numel()
        else:
            context_values = features.new_empty((a, 0))
        beta, modulation, loadings = self.response_parameters()
        outputs = []
        for start in range(gene_start, gene_stop, self.gene_chunk):
            stop = min(start+self.gene_chunk, gene_stop)
            values = min(a, self.atom_chunk)*self.n_states*self.n_configurations*(stop-start)
            if values > self.max_response_block_values:
                raise ValueError("response block cap exceeded; reduce atom/gene chunks without changing domain")
            formed_blocks = []
            for first in range(0, a, self.atom_chunk):
                last = min(first+self.atom_chunk, a)
                args = (coefficients[:,first:last], context_values[first:last], beta[...,start:stop],
                        modulation, None if loadings is None else loadings[start:stop])
                if self.checkpoint_response and torch.is_grad_enabled():
                    formed = checkpoint(self._response_block, *args, use_reentrant=False)
                    self.work["response_checkpoint_calls"] += 1
                else:
                    formed = self._response_block(*args)
                formed_blocks.append(formed)
            outputs.append(sparse_project(capture, torch.cat(formed_blocks, dim=1)))
            self.work["capture_blocks"] += 1
        return torch.cat(outputs, -1)


class ContextualResponseModel(TotalShapeModel):
    """R-C, compatible with existing exact Kronecker/finite-CD profiling.

    Rank zero is the bounded static S response family. All R-C instances retain
    the existing global total/prototype block. R-U is intentionally not aliased
    to this class: it needs a distinct non-profiled learner and initialization.
    """

    def __init__(self, *, response_rank=4, response_bound=4., modulation_bound=1.,
                 modulation_penalty=1e-3, capacity_log_bound=6., gain_log_bound=4.,
                 tau_bound=10., area_lower_bound=1e-10, atom_chunk=128,
                 max_response_block_values=8_000_000, checkpoint_response=True,
                 loading_norm_min=1e-10, minimum_normalization=1e-30,
                 model_family=MODEL_FAMILY, **config):
        if model_family != MODEL_FAMILY:
            raise ValueError("explicit R-C family identity required")
        if isinstance(response_rank,bool) or not isinstance(response_rank,int) or not 0 <= response_rank <= 64:
            raise ValueError("finite response rank in [0,64] required")
        for name,value in dict(response_bound=response_bound, modulation_bound=modulation_bound,
                modulation_penalty=modulation_penalty, capacity_log_bound=capacity_log_bound,
                gain_log_bound=gain_log_bound, tau_bound=tau_bound, area_lower_bound=area_lower_bound,
                loading_norm_min=loading_norm_min, minimum_normalization=minimum_normalization).items():
            _bound(name,value)
        _positive_integer("atom_chunk",atom_chunk)
        _positive_integer("max_response_block_values",max_response_block_values)
        if not isinstance(checkpoint_response,bool):
            raise ValueError("explicit response checkpoint choice required")
        if response_bound + response_rank*modulation_bound > 30 or capacity_log_bound > 30 or gain_log_bound > 30:
            raise ValueError("finite exponential bounds must remain safe for supported float32/64")
        if config.get("shape_kind","molecular") != "molecular":
            raise ValueError("contextual response requires the complete molecular formation chain")
        config["shape_kind"] = "molecular"
        super().__init__(**config)
        # Replace the static formation object; no static-table parameters persist.
        self.formation = _ContextualFormation(n_features=self.encoder.hidden,
            n_genes=self.n_genes,n_states=self.n_states,n_channels=self.config["n_channels"],
            hidden=self.config["shape_width"],occupancy=self.config["occupancy"],
            interaction_bound=self.config["interaction_bound"],solver=self.config["solver"],
            gene_chunk=self.config["gene_chunk"],perturbation=self.config["perturbation"],
            response_rank=response_rank,response_bound=response_bound,modulation_bound=modulation_bound,
            gain_log_bound=gain_log_bound,tau_bound=tau_bound,atom_chunk=atom_chunk,
            max_response_block_values=max_response_block_values,checkpoint_response=checkpoint_response,
            loading_norm_min=loading_norm_min)
        self.capacity_log_bound = capacity_log_bound
        self.area_lower_bound = area_lower_bound
        self.minimum_normalization = minimum_normalization
        self.modulation_penalty_weight = modulation_penalty
        # New bounded log-capacity starts at density one, with distinct weights.
        with torch.no_grad():
            self.state_or_shape[-1].bias[0] = 0.
        self.config.update(model_family=model_family,response_rank=response_rank,
            response_bound=response_bound,modulation_bound=modulation_bound,
            modulation_penalty=modulation_penalty,capacity_log_bound=capacity_log_bound,
            gain_log_bound=gain_log_bound,tau_bound=tau_bound,area_lower_bound=area_lower_bound,
            atom_chunk=atom_chunk,max_response_block_values=max_response_block_values,
            checkpoint_response=checkpoint_response,loading_norm_min=loading_norm_min,
            minimum_normalization=minimum_normalization)
        # Persist the actual numerical stage even when caller selected defaults.
        self.config["solver"] = copy.deepcopy(self.formation.config["solver"])
        self.reset_work()

    def regularization_loss(self):
        """Add ONCE per full objective/gradient, not per replayed gene block."""
        return self.modulation_penalty_weight*self.formation.modulation_penalty()

    def work_snapshot(self):
        result = super().work_snapshot()
        minimum = self.formation.work["minimum_area"]
        result["field_derivative"] = dict(
            algorithm="residual_qualified_inexact_implicit_equation_vjp",
            finite_pcg_trajectory_derivative=False,
            complete_gradient_certificate=False,
            local_primal_state_error_estimate=self.formation.work["primal_state_error_estimate"],
            local_adjoint_same_covector_error_estimate=None if minimum is None else self.formation.work["adjoint_max_residual"]/minimum,
            numerical_estimates_not_roundoff_certificates=True,
            refinement="single_saved_solver_stage; bounded rollback/backtracking supplied by profile_fit")
        return result

    def shape_from_context(self, context: EncodedScene, *, gene_start=0, gene_stop=None):
        self.encoder.assert_current(context)
        x = context.require_atoms()
        g = context.geometry
        gene_stop = self.n_genes if gene_stop is None else gene_stop
        if not 0 <= gene_start < gene_stop <= self.n_genes:
            raise ValueError("gene block outside saved panel")
        if g.source_kind != "microdomain" or bool((g.areas < self.area_lower_bound).any()):
            raise ValueError("genuine E1 with declared positive minimum area required")
        l,a,n = self.components,x.shape[0],gene_stop-gene_start
        source_width = 3*x.shape[1]+self.component_embeddings.shape[1]
        largest = max(self.n_states*self.formation.n_configurations,n,source_width,self.state_or_shape[0].out_features)
        if l*a*largest > self.max_component_atom_values or l*len(g.native_ids)*n > self.max_component_native_values:
            raise ValueError("full-domain state/native cap exceeded; no domain truncation")
        self.work["shape_attempts"] += 1
        self.work["component_atom_visits"] += l*a
        features = torch.cat((x[None].expand(l,-1,-1),context.full_summary[None,None].expand(l,a,-1),
                              self.component_embeddings[:,None].expand(-1,a,-1)),-1)
        output = self.state_or_shape(features)
        self.work["source_decoder_values"] += output.numel()
        log_density = self.capacity_log_bound*torch.tanh(output[...,0])
        w = torch.cat(((g.areas.log()[None]+log_density)[...,None],output[...,1:]),-1)
        self.work["contact_edge_visits"] += 2*g.edge_index.shape[1]
        raw = self.formation.contextual_rates(w,full_summary=context.full_summary,
            gene_start=gene_start,gene_stop=gene_stop,features=x,areas=g.areas,
            edge_index=g.edge_index,edge_weight=g.edge_weight,contact=_contact(g),capture=g.capture)
        normalization = raw.sum(1)
        _finite("R-C captured response",raw)
        if bool((raw<=0).any()) or bool((normalization<self.minimum_normalization).any()):
            raise NumericalFailure("positive R-C capture/denominator admission failed; no denominator clipping")
        q = raw/normalization[:,None,:]
        mixture = self.mixture_net(context.summary_features).softmax(-1) if self.mixture_net is not None else x.new_ones(1)
        basis = g.covered_area*(self.basis_net(context.summary_features).softmax(-1) if self.basis_net is not None else x.new_ones(1))
        for name,value in (("contextual shape",q),("mixture",mixture),("basis",basis)):
            _finite(name,value)
        self.work["component_native_values"] += raw.numel()
        self.work["normalization_values"] += normalization.numel()
        self.work["shape_returns"] += 1
        return ShapeOutput(q,mixture,basis,normalization,context)

    def forward(self, scene, scaler, *, native_ids=None, gene_indices=None,
                _detach_blocks=False):
        """Encode one full scene; stream genes; subset native rows only afterward."""
        if scene.geometry.source_kind != "microdomain":
            raise ValueError("E0 native rows cannot become contextual tissue atoms")
        if not bool(self.coefficients_ready):
            raise ValueError("fitted global R-C coefficients required")
        context = self.encoder(scene,scaler)
        c = self.density_coefficients
        if not bool(torch.isfinite(c).all()) or bool((c<0).any()):
            raise ValueError("finite nonnegative fitted R-C coefficient matrix required")
        outputs = []
        for start in range(0,self.n_genes,self.formation.gene_chunk):
            stop = min(start+self.formation.gene_chunk,self.n_genes)
            shapes = self.shape_from_context(context,gene_start=start,gene_stop=stop)
            if self.total_mode == "shared":
                total = c[start:stop]@shapes.basis
                mean = (shapes.mixture[:,None,None]*shapes.q).sum(0)*total[None,:]
            else:
                total = torch.einsum("glm,m->lg",c[start:stop].reshape(stop-start,self.components,self.basis_count),shapes.basis)
                mean = (shapes.mixture[:,None,None]*shapes.q*total[:,None,:]).sum(0)
            outputs.append(mean.detach() if _detach_blocks else mean)
            # Prediction retains only the common encoder graph. Training uses
            # shapes; differentiable forward remains an explicitly larger tape.
            if _detach_blocks:
                del shapes, mean, total
            self.work["mean_calls"] += 1
        mean = torch.cat(outputs,-1)
        _finite("R-C mean",mean)
        rows = _indices(scene.geometry.native_ids,native_ids,mean.device)
        if gene_indices is not None:
            if gene_indices.dtype != torch.long or gene_indices.ndim != 1 or gene_indices.device != mean.device or gene_indices.numel()<1 or gene_indices.unique().numel()!=gene_indices.numel() or bool((gene_indices<0).any()) or bool((gene_indices>=self.n_genes).any()):
                raise ValueError("ordered unique saved-panel gene indices required")
            mean = mean[:,gene_indices]
        return mean[rows]

    def predict_mean(self, scene, scaler, *, native_ids=None, gene_indices=None):
        """Deployment-only gene replay with no retained response/field tapes.

        Match the fitter's enabled-grad forward dispatch before detaching each
        output block. No backward/optimization is performed on a query.
        """
        with torch.enable_grad():
            return self.forward(scene,scaler,native_ids=native_ids,
                                gene_indices=gene_indices,_detach_blocks=True).detach()


def model_from_config(config):
    """Persistence factory seam; unknown family identities fail closed."""
    config = copy.deepcopy(config)
    family = config.get("model_family")
    if family is None:
        return TotalShapeModel(**config)
    if family == MODEL_FAMILY:
        return ContextualResponseModel(**config)
    raise ValueError("unknown total/shape model family")


def initialize_contextual_response(*, seed, config, dtype=torch.float64, device="cpu"):
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0 <= seed < 2**63:
        raise ValueError("explicit initialization seed required")
    if dtype not in (torch.float32,torch.float64):
        raise ValueError("float32/64 required")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ContextualResponseModel(**config).to(dtype=dtype,device=device)
    model.initialization_seed = seed
    return model
