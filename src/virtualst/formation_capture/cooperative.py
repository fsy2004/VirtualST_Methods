"""Exact finite multi-site formation before fixed native capture.

Predictive configuration states are not identified promoters/receptors.  The
independent multi-site representative already expresses coactivation; pairwise
state-dependent interactions are an explicit alternative.  Existing core.py is
unchanged.  Its sparse field/adjoint, prior, capture and finite-failure primitives
are reused, including their first-order-only approximation boundaries.
"""
from __future__ import annotations

import math
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .core import FormationCapture, NumericalFailure, _FiniteVolume, _finite, sparse_project


class CooperativeFormationCapture(FormationCapture):
    """Full joint state -> sender/field/receiver -> exact configurations -> C.

    ``config`` reconstructs this class, not FormationCapture.  Wrappers persist
    the class identity separately.  External-prior mode owns no dormant prior
    parameters; its caller supplies every joint w and differentiable features.
    """

    def __init__(self, n_features: int, n_genes: int, n_states: int = 4,
                 n_channels: int = 3, hidden: int = 32, *,
                 occupancy: str = "independent", prior_mode: str = "independent",
                 max_configurations: int = 256, interaction_bound: float = 4.,
                 **core_kwargs):
        if occupancy not in {"independent", "pairwise", "exclusive"}:
            raise ValueError("occupancy must be independent, pairwise or exclusive")
        if prior_mode not in {"independent", "external"}:
            raise ValueError("prior_mode must be independent or external")
        if isinstance(n_channels, bool) or not isinstance(n_channels, int) or not 2 <= n_channels <= 8:
            raise ValueError("finite representative requires 2 <= n_channels <= 8")
        if (isinstance(max_configurations, bool) or not isinstance(max_configurations, int)
                or not 1 <= max_configurations <= 256):
            raise ValueError("max_configurations must be an integer in [1,256]")
        count = n_channels + 1 if occupancy == "exclusive" else 2 ** n_channels
        if count > max_configurations:
            raise ValueError("declared configuration cap is smaller than legal state space")
        if not math.isfinite(interaction_bound) or interaction_bound <= 0:
            raise ValueError("interaction_bound must be finite and positive")
        super().__init__(n_features, n_genes, n_states, n_channels, hidden, **core_kwargs)
        # Replace the old table, rather than retaining an unused parameter bank.
        del self.raw_profiles
        if prior_mode == "external":
            del self.prior_net
        self.occupancy, self.prior_mode = occupancy, prior_mode
        self.interaction_bound = float(interaction_bound)
        if occupancy == "exclusive":
            q = torch.cat((torch.zeros(1, n_channels), torch.eye(n_channels)))
            pairs = []
        else:
            q = torch.tensor([[float((mask >> k) & 1) for k in range(n_channels)]
                              for mask in range(count)])
            pairs = list(combinations(range(n_channels), 2))
        pair_features = (torch.stack([q[:, i] * q[:, j] for i, j in pairs], -1)
                         if pairs else torch.empty(count, 0))
        self.register_buffer("configurations", q)
        self.register_buffer("configuration_pairs", pair_features)
        self.register_buffer("pair_indices", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
        self.n_configurations = count
        self.profile_base = nn.Parameter(.2 * torch.randn(n_states, n_genes))
        self.profile_main = nn.Parameter(.2 * torch.randn(n_states, n_channels, n_genes))
        if pairs:
            self.profile_pair = nn.Parameter(.2 * torch.randn(n_states, len(pairs), n_genes))
        else:
            self.register_parameter("profile_pair", None)
        if occupancy == "pairwise":
            self.raw_interactions = nn.Parameter(.05 * torch.randn(n_states, len(pairs)))
        else:
            self.register_parameter("raw_interactions", None)
        self.config.update(occupancy=occupancy, prior_mode=prior_mode,
                           max_configurations=max_configurations,
                           interaction_bound=self.interaction_bound)
        self.reset_work()

    def reset_work(self):
        super().reset_work()
        self.work.update(configuration_visits=0, configuration_pair_visits=0,
                         structured_profile_calls=0, structured_profile_values=0)

    def prior(self, features: Tensor, areas: Tensor):
        if self.prior_mode == "external":
            raise ValueError("external prior: wrapper must supply complete joint latent states")
        return super().prior(features, areas)

    def profiles(self):
        """Positive S x Q x G profiles with one exact common scale gauge.

        Main/pair effects are signed *pre-softplus* coordinates.  This restricted
        profile family is not an exact compression of an arbitrary full table.
        Exclusive mode has neither pair effects nor pair interaction parameters.
        """
        sender = self._positive(self.raw_sender)
        receiver = self._positive(self.raw_receiver)
        self.work["structured_profile_calls"] += 1
        self.work["structured_profile_values"] += self.n_states * self.n_configurations * self.n_genes
        raw = self.profile_base[:, None, :] + torch.einsum(
            "qk,skg->sqg", self.configurations, self.profile_main)
        if self.profile_pair is not None:
            raw = raw + torch.einsum("qp,spg->sqg", self.configuration_pairs, self.profile_pair)
        positive = self._positive(raw)
        profiles = positive / positive.sum(-1).mean()
        _finite("cooperative profiles", profiles)
        return sender / sender.sum(0, keepdim=True), receiver / receiver.sum(0, keepdim=True), profiles

    def occupancy_probabilities(self, x: Tensor, p: Tensor) -> Tensor:
        """Exactly sum legal configurations; no categorical draws/relaxation.

        x [...,K] and p [...,S] must have identical leading axes.  The full
        inherited field has strictly positive exposure; numeric underflow fails.
        A zero-exposure/contact-only model would require a separate boundary
        derivative definition and is not silently approximated with a floor.
        """
        if x.shape[:-1] != p.shape[:-1] or x.shape[-1] != self.n_channels or p.shape[-1] != self.n_states:
            raise ValueError("x/p leading shapes or channel/state dimensions differ")
        _finite("cooperative exposure", x)
        _finite("cooperative composition", p)
        if bool((x <= 0).any()):
            raise NumericalFailure("full-field cooperative exposure must be strictly positive")
        visits = x.numel() // self.n_channels
        self.work["configuration_visits"] += visits * self.n_configurations
        log_weight = torch.einsum("...k,qk->...q", x.log(), self.configurations)
        if self.raw_interactions is not None:
            interactions = self.interaction_bound * torch.tanh(self.raw_interactions)
            state_interactions = p @ interactions
            self.work["configuration_pair_visits"] += visits * self.n_configurations * self.configuration_pairs.shape[1]
            log_weight = log_weight + torch.einsum("...p,qp->...q", state_interactions, self.configuration_pairs)
        _finite("configuration log weights", log_weight)
        omega = torch.softmax(log_weight, -1)
        _finite("configuration probabilities", omega)
        return omega

    def _coefficients(self, w, *, features, areas, edge_index, edge_weight, contact):
        # This short nonlinear chain intentionally mirrors the current core's
        # state/field contract while reusing its solver and capture primitives.
        # It cannot recover x from old coefficients without computing a dormant
        # old profile table and losing stable exposure information.
        if w.ndim != 3 or w.shape[1:] != (features.shape[0], self.n_states) or w.shape[0] < 1:
            raise ValueError("w must have shape [positive draws, atoms, states]")
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("features must have shape [atoms,n_features]")
        if any(t.requires_grad for t in (areas, edge_weight, contact)):
            raise ValueError("geometry/contact are fixed; image modulation remains differentiable")
        self.work["formation_calls"] += 1
        self.work["joint_draws"] += w.shape[0]
        _finite("latent", w)
        z = w[:, :, 0].exp()
        if bool((z <= 0).any()):
            raise NumericalFailure("capacity underflowed to zero")
        p = torch.softmax(torch.cat((w[:, :, 1:], torch.zeros_like(w[:, :, :1])), -1), -1)
        sender, receiver, profiles = self.profiles()
        t, r = z[:, :, None] * (p @ sender), p @ receiver
        weights = self.conductances(features, edge_index, edge_weight)
        tau, eta, gamma = F.softplus(self.raw_tau), torch.sigmoid(self.raw_eta), self.log_gamma.exp()
        for name, value in (("capacity", z), ("emission", t), ("conductance", weights),
                            ("tau", tau), ("gamma", gamma)):
            _finite(name, value)
        u = _FiniteVolume.apply(t, areas, edge_index, weights, tau, self.solver, self.work)
        if bool((u < 0).any()):
            raise NumericalFailure("negative field from finite solve; do not clip")
        exposure = eta * sparse_project(contact, t / areas[None, :, None]) + (1 - eta) * u
        omega = self.occupancy_probabilities(gamma * r * exposure, p)
        coefficients = z[:, :, None, None] * p[:, :, :, None] * omega[:, :, None, :]
        _finite("cooperative formation coefficients", coefficients)
        return coefficients.flatten(-2), profiles.flatten(0, 1)
