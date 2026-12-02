"""HELIX-A and matched-information spatial expression baselines."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class TissueGraph(NamedTuple):
    edges: torch.Tensor  # One arbitrarily oriented incidence row per physical edge
    left: torch.Tensor   # [E, 4, 64], common tangential order
    right: torch.Tensor
    jump: torch.Tensor
    mmd: torch.Tensor
    distance: torch.Tensor
    node_jump: torch.Tensor
    max_degree: int

    def directed(self):
        i, j = self.edges
        return torch.cat((i, j)), torch.cat((j, i))


def neighbor_mean(x, source, destination, weights=None):
    weights = x.new_ones(len(source)) if weights is None else weights.to(x.dtype)
    total = x.new_zeros(x.shape).index_add_(0, destination, x[source] * weights[:, None])
    mass = x.new_zeros(len(x)).index_add_(0, destination, weights)
    return total / mass.clamp_min(1)[:, None]


def center(x):
    return x - x.mean(dim=0, keepdim=True)


def givens_blocks(angles):
    """Materialize SO(8) blocks for inspection. Transport uses paired rotations."""
    basis = torch.eye(4, device=angles.device, dtype=angles.dtype)
    c, s = angles.cos(), angles.sin()
    pairs = torch.stack((c, -s, s, c), dim=-1).unflatten(-1, (2, 2))
    return torch.einsum("...kab,kj->...kajb", pairs, basis).reshape(*angles.shape[:-1], 8, 8)


def rotate_pairs(x, angles, transpose=False):
    a, b = x.unflatten(-1, (4, 2)).unbind(-1)
    c, s = angles.cos(), angles.sin()
    if transpose:
        s = -s
    return torch.stack((c * a - s * b, s * a + c * b), dim=-1).flatten(-2)


class SheafPeronaMalikTransport(nn.Module):
    """Apply a positive semidefinite incidence Gram operator without forming it.

    Each unit-weight edge contributes at most twice the squared endpoint norms.
    Therefore the Gram norm is at most 2*d_max and the chosen residual update has
    eigenvalues in (0, 1], preserving any zero modes.
    """
    def __init__(self, steps=3, use_orthogonal_maps=True, use_pm_gate=True,
                 program_selective_gate=True):
        super().__init__()
        if steps not in (2, 3):
            raise ValueError("Use two or three diffusion steps")
        self.use_orthogonal_maps = use_orthogonal_maps
        self.use_pm_gate = use_pm_gate
        self.program_selective_gate = program_selective_gate
        gates = 8 if program_selective_gate else 1
        self.edge_net = nn.Sequential(nn.Linear(4 * 64 * 2 + 2 + 16, 64), nn.GELU(),
                                      nn.Linear(64, gates))
        self.restriction = (nn.Sequential(nn.Linear(4 * 64 + 16, 48), nn.GELU(),
                                          nn.Linear(48, 32)) if use_orthogonal_maps else None)
        if self.restriction is not None:
            nn.init.zeros_(self.restriction[-1].weight)
            nn.init.zeros_(self.restriction[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(gates)) if use_pm_gate else None
        self.step_logits = nn.Parameter(torch.zeros(steps))

    def geometry(self, graph, z):
        left, right = graph.left.flatten(1), graph.right.flatten(1)
        context = z.expand(len(left), -1)
        descriptors = torch.cat((left + right, (left - right).abs(), graph.distance[:, None],
                                 graph.mmd[:, None], context), dim=-1)
        gate = self.edge_net(descriptors).float().sigmoid()
        if self.use_pm_gate:
            gate = gate * torch.exp(-F.softplus(self.alpha) * graph.jump[:, None])
        if not self.program_selective_gate:
            gate = gate.expand(-1, 8)
        if self.restriction is None:
            return gate, None, None
        angles = [
            self.restriction(torch.cat((side, context), dim=-1)).float().tanh().reshape(-1, 8, 4)
            for side in (left, right)
        ]
        return gate, *angles

    @staticmethod
    def laplacian(h, edges, gate, left_angles=None, right_angles=None):
        i, j = edges
        fiber = h.reshape(-1, 8, 8)
        left, right = fiber[i], fiber[j]
        if left_angles is not None:
            left = rotate_pairs(left, left_angles)
            right = rotate_pairs(right, right_angles)
        flux = gate[..., None] * (left - right)
        if left_angles is not None:
            left = rotate_pairs(flux, left_angles, transpose=True)
            right = rotate_pairs(flux, right_angles, transpose=True)
        else:
            left = right = flux
        result = torch.zeros_like(fiber).index_add_(0, i, left).index_add_(0, j, -right)
        return result.reshape_as(h)

    def forward(self, h, graph, z):
        h = h.float()
        gate, left, right = self.geometry(graph, z)
        for tau in self.step_logits.sigmoid() / (2 * graph.max_degree + 1):
            h = h - tau * self.laplacian(h, graph.edges, gate, left, right)
        return h


class PerceiverSpotEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Linear(64, 32)
        self.queries = nn.Parameter(torch.randn(8, 32) * .2)
        self.cls = nn.Linear(768, 32)
        self.fuse = nn.Sequential(nn.Linear(8 * 32 + 32, 64), nn.LayerNorm(64), nn.GELU())

    def _chunk(self, tokens, cls):
        value = self.tokens(tokens.to(self.tokens.weight.dtype))
        attention = F.scaled_dot_product_attention(self.queries.to(value.dtype)[None],
                                                   value, value)
        return self.fuse(torch.cat((attention.reshape(len(cls), -1), self.cls(cls)), dim=-1))

    def forward(self, tokens, cls):
        return torch.cat([
            checkpoint(self._chunk, t, c, use_reentrant=False) if self.training
            else self._chunk(t, c)
            for t, c in zip(tokens.split(128), cls.split(128))
        ])


class DeepSetsSpotEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.cls = nn.Linear(768, 64)
        self.fuse = nn.Sequential(nn.Linear(192, 128), nn.GELU())

    def _chunk(self, tokens, cls):
        embedded = self.embed(tokens.to(self.embed[0].weight.dtype))
        variance, mean = torch.var_mean(embedded.float(), dim=1, correction=0)
        return self.fuse(torch.cat((mean, variance.clamp_min(1e-8).sqrt(), self.cls(cls)), dim=-1))

    def forward(self, tokens, cls):
        return torch.cat([
            checkpoint(self._chunk, t, c, use_reentrant=False) if self.training
            else self._chunk(t, c)
            for t, c in zip(tokens.split(128), cls.split(128))
        ])


class SlideTTTFiLMAdapter(nn.Module):
    """Functional slide adaptation. The inner loop updates only a 16-vector."""
    def __init__(self, steps=2, inner_lr=.5, penalty=.1):
        super().__init__()
        self.steps, self.inner_lr, self.penalty = steps, inner_lr, penalty
        self.keys = nn.Linear(65, 32)
        self.queries = nn.Parameter(torch.randn(4, 32) * .2)
        self.code = nn.Linear(128, 16)
        self.reconstruction = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 64))

    def initialize(self, h, jump):
        keys = self.keys(torch.cat((h, jump[:, None]), -1))
        pooled = (self.queries @ keys.T / keys.shape[1] ** .5).softmax(-1) @ keys
        return self.code(pooled.flatten()).float()

    def prepare_reconstruction(self, h, frozen, graph, masked):
        source, destination = graph.directed()
        visible = ~masked
        local = neighbor_mean(h * visible[:, None], source, destination, visible[source])
        return local[masked], frozen[masked]

    def reconstruction_loss(self, context, target, z):
        if len(context) == 0:
            return z.square().sum() * 0
        readout = self.reconstruction(torch.cat((context, z.expand(len(context), -1)), -1))
        return F.mse_loss(readout.float(), target.float())

    def adapt(self, h, frozen, graph, masked, *, enabled=True, create_graph=False,
              auxiliary=False):
        z0 = self.initialize(h, graph.node_jump)
        if not enabled and not auxiliary:
            return z0, z0.new_zeros(())
        context, target = self.prepare_reconstruction(h, frozen.detach(), graph, masked)
        z = z0
        if enabled and len(context):
            with torch.enable_grad():
                if not z.requires_grad:
                    z = z.detach().requires_grad_(True)
                for _ in range(self.steps):
                    loss = (self.reconstruction_loss(context, target, z)
                            + self.penalty * (z - z0).square().sum())
                    gradient, = torch.autograd.grad(loss, z, create_graph=create_graph)
                    z = z - self.inner_lr * gradient
            if not self.training:
                z = z.detach()
        # Train the reconstruction map even when the adaptation gradient is first order.
        # The training-only auxiliary path encodes only visible nodes.
        aux = z0.new_zeros(())
        if auxiliary and len(context):
            source, destination = graph.directed()
            joint = ~masked[source] & ~masked[destination]
            visible_jump = graph.node_jump.new_zeros(len(h))
            degree = torch.zeros_like(visible_jump)
            visible_jump.index_add_(0, destination[joint], graph.jump.repeat(2)[joint])
            degree.index_add_(0, destination[joint], torch.ones_like(visible_jump[destination[joint]]))
            visible_code = self.initialize(h[~masked], (visible_jump / degree.clamp_min(1))[~masked])
            aux = self.reconstruction_loss(context, target, visible_code)
        return z, aux

class AdaLNZero(nn.Module):
    def __init__(self):
        super().__init__()
        self.modulation = nn.Linear(16, 3 * 64)
        self.ttt_mlp = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64, elementwise_affine=False)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, p, z):
        gamma, beta, alpha = self.modulation(z).chunk(3)
        update = F.gelu(self.ttt_mlp(self.norm(p) * (1 + gamma) + beta))
        return p + alpha * update


class Expression(NamedTuple):
    log_cpm: torch.Tensor  # Seen columns followed by optional open-vocabulary columns
    native: torch.Tensor   # Independent count head, trained on the seen panel
    dispersion: torch.Tensor


class KRRFit(NamedTuple):
    support: torch.Tensor
    dual: torch.Tensor
    ridge: torch.Tensor
    loo_mse: torch.Tensor


class OpenGeneTransfer(nn.Module):
    """One-way transfer of detached, packed local/level/bias readouts."""
    RIDGES = (.01, .1, 1., 10., 100.)
    BANDWIDTHS = (.25, 1., 4.)

    def __init__(self, prior_dim, weight_dim, mode="bridge"):
        super().__init__()
        if mode not in ("bridge", "krr", "hyper"):
            raise ValueError(f"Unknown open-gene transfer mode: {mode}")
        self.mode = mode
        if mode != "krr":
            self.project = nn.Linear(prior_dim, 32)
            self.hyper = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, weight_dim))
            nn.init.normal_(self.hyper[-1].weight, std=1e-3)
            nn.init.zeros_(self.hyper[-1].bias)
        if mode == "bridge":
            self.query = nn.Linear(32, 32)
            self.key = nn.Linear(32, 32)
            self.gamma_open = nn.Parameter(torch.tensor(.05).logit())

    @classmethod
    def kernel(cls, left, right):
        cosine = left @ right.T
        distance = (left.square().sum(1, keepdim=True)
                    + right.square().sum(1) - 2 * cosine).clamp_min(0)
        return ((1 + cosine) / 2 + sum(
            (-distance / (2 * bandwidth ** 2)).exp() for bandwidth in cls.BANDWIDTHS
        )) / (1 + len(cls.BANDWIDTHS))

    @classmethod
    @torch.no_grad()
    def fit_krr(cls, e_seen, w_seen):
        """Use only support genes for both analytical LOO selection and the final fit."""
        with torch.autocast(e_seen.device.type, enabled=False):
            support = F.normalize(e_seen.double(), dim=-1)
            eig, basis = torch.linalg.eigh(cls.kernel(support, support))
            ridge = eig.new_tensor(cls.RIDGES)
            inverse = (eig[None, :] + ridge[:, None]).reciprocal()
            # y-Hy = lambda*dual and 1-H_ii = lambda*diag(K+lambda*I)^(-1).
            dual = basis @ (inverse[..., None] * (basis.T @ w_seen.detach().double()))
            loo_residual = dual / (inverse @ basis.square().T)[..., None]
            loo_mse = loo_residual.square().mean(dim=(1, 2))
            best = loo_mse.argmin().reshape(1)
            return KRRFit(support, dual.index_select(0, best)[0],
                          ridge.index_select(0, best)[0], loo_mse)

    @classmethod
    @torch.no_grad()
    def predict_krr(cls, e_query, fit):
        with torch.autocast(e_query.device.type, enabled=False):
            return (cls.kernel(F.normalize(e_query.double(), dim=-1), fit.support) @ fit.dual).float()

    def forward(self, e_query, e_seen, w_seen, *, krr_fit=None):
        if self.mode != "hyper":
            fit = self.fit_krr(e_seen, w_seen) if krr_fit is None else krr_fit
            krr = self.predict_krr(e_query, fit)
            if self.mode == "krr":
                return krr
        query = F.gelu(self.project(e_query.detach()))
        hyper = self.hyper(query).float()
        if self.mode == "hyper":
            return hyper
        support = F.gelu(self.project(e_seen.detach()))
        q = F.normalize(self.query(query).float(), dim=-1)
        k = F.normalize(self.key(support).float(), dim=-1)
        attention = (5 * (q @ k.T).float()).softmax(-1)
        semantic = (attention @ w_seen.detach()).float() + hyper
        return torch.lerp(krr, semantic, self.gamma_open.sigmoid())

    def episode(self, public, w_seen, query, support):
        return self(public[query], public[support], w_seen.detach()[support])


class HELIX_A(nn.Module):
    def __init__(self, prior_dim, n_seen=200, *, use_orthogonal_maps=True, use_pm_gate=True,
                 program_selective_gate=True, use_ttt=True, steps=2, n_heads=3,
                 open_mode="bridge"):
        super().__init__()
        if n_heads not in (1, 3):
            raise ValueError("HELIX-A uses one or three seen readout members")
        self.n_seen, self.n_heads = n_seen, n_heads
        self.use_ttt, self.use_sheaf = use_ttt, True
        self.encoder = DeepSetsSpotEncoder()
        self.to_fiber = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64))
        self.adapter = SlideTTTFiLMAdapter()
        self.transport = SheafPeronaMalikTransport(
            steps, use_orthogonal_maps, use_pm_gate, program_selective_gate)
        self.global_attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.sheaf_residual = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 256))
        nn.init.zeros_(self.sheaf_residual[-1].weight)
        nn.init.zeros_(self.sheaf_residual[-1].bias)
        self.sheaf_scale = nn.Parameter(torch.ones(()))
        self.members = nn.ModuleList([
            nn.ModuleList((nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 64)),
                           AdaLNZero(), DecoupledLinearHead(64, n_seen)))
            for _ in range(n_heads)
        ])
        self.program_dim = n_heads * 64
        self.native_head = nn.Linear(self.program_dim, n_seen)
        self.phi = nn.Parameter(torch.zeros(n_seen))
        self.open_transfer = OpenGeneTransfer(prior_dim, 2 * self.program_dim + 1, open_mode)

    def slide_state(self, tokens, cls, graph, masked, create_graph=False):
        h = self.encoder(tokens, cls).float()
        if not self.use_ttt:
            return h, h.new_zeros(16), h.new_zeros(())
        z, aux = self.adapter.adapt(self.to_fiber(h).float(), tokens.mean(1, dtype=torch.float32),
                                    graph, masked, create_graph=create_graph, auxiliary=self.training)
        return h, z, aux

    def spatial_features(self, h_spot, z, graph):
        h_nbr = neighbor_mean(h_spot, *graph.directed())
        f_base = torch.cat((h_spot, h_nbr), dim=-1)
        if not self.use_sheaf:
            return f_base
        s0 = self.to_fiber(h_spot).float()
        sheaf = self.transport(s0, graph, z if self.use_ttt else torch.zeros_like(z))
        slide = sheaf[None]
        global_context = self.global_attention(slide, slide, slide, need_weights=False)[0][0]
        residual = self.sheaf_residual(torch.cat((
            sheaf, s0 - sheaf, global_context, global_context.mean(0).expand_as(sheaf)
        ), dim=-1))
        return f_base + self.sheaf_scale * residual

    def seen_weights(self):
        """Pack the exact ensemble readout for the concatenated, averaged programs."""
        heads = [head for _, _, head in self.members]
        local = torch.cat([head.local.weight for head in heads], dim=1)
        level = torch.cat([head.level.weight for head in heads], dim=1)
        bias = torch.stack([head.level.bias for head in heads]).mean(0)
        return torch.cat((local, level, bias[:, None]), dim=1)

    def read_seen(self, h, z, graph):
        spatial = self.spatial_features(h, z, graph)
        programs, predictions = [], []
        for features, modulation, head in self.members:
            p = features(spatial)
            p = modulation(p, z) if self.use_ttt else p
            programs.append(p.float())
            predictions.append(head(p).float())
        log_cpm = torch.stack(predictions).mean(0)
        p_all = torch.cat(programs, dim=-1) / self.n_heads
        native = F.softplus(self.native_head(p_all.detach()).float()) + 1e-5
        return Expression(log_cpm, native, F.softplus(self.phi) + .05), p_all

    def decode_open(self, p_all, weights):
        local, level, bias = weights.split((self.program_dim, self.program_dim, 1), dim=-1)
        with torch.autocast(p_all.device.type, enabled=False):
            p = p_all.detach().float()
            return center(p @ local.float().T) + p.mean(0) @ level.float().T + bias[:, 0]

    def read_state(self, h, z, graph, prior):
        if len(prior) < self.n_seen:
            raise ValueError("Expected the complete, ordered training-gene panel")
        seen, p_all = self.read_seen(h, z, graph)
        if len(prior) == self.n_seen:
            return seen
        weights = self.open_transfer(prior[self.n_seen:], prior[:self.n_seen], self.seen_weights())
        return seen._replace(log_cpm=torch.cat((seen.log_cpm, self.decode_open(p_all, weights)), dim=-1))

    def forward(self, tokens, cls, graph, prior, masked, *, create_graph=False, z_override=None):
        h, z, aux = self.slide_state(tokens, cls, graph, masked, create_graph)
        return self.read_state(h, z if z_override is None else z_override, graph, prior), aux


def sparse_softmax(logits, destination, nodes):
    """Segmented softmax over incoming edges (each column is an attention head)."""
    index = destination[:, None].expand_as(logits)
    maximum = logits.new_full((nodes, logits.shape[1]), -torch.inf)
    maximum.scatter_reduce_(0, index, logits.detach(), reduce="amax", include_self=True)
    exp = (logits - maximum[destination]).exp()
    normalizer = logits.new_zeros(maximum.shape).index_add_(0, destination, exp)
    return exp / normalizer[destination].clamp_min(1e-12)


class SpatialAttention(nn.Module):
    def __init__(self, width=64, heads=4, gat=False):
        super().__init__()
        self.heads, self.gat = heads, gat
        self.maps = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        if gat:
            self.attention = nn.Parameter(torch.randn(heads, width // heads) / (width // heads) ** .5)

    def forward(self, x, graph):
        src, dst = graph.directed()
        self_idx = torch.arange(len(x), device=x.device)
        src, dst = torch.cat((src, self_idx)), torch.cat((dst, self_idx))
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in self.maps(x).chunk(3, dim=-1))
        if self.gat:
            score = (F.leaky_relu(q[dst] + k[src], .2) * self.attention).sum(-1)
        else:
            score = (q[dst] * k[src]).sum(-1) / q.shape[-1] ** .5
        weights = sparse_softmax(score.float(), dst, len(x))
        values = v[src].float() * weights[..., None]
        out = values.new_zeros(v.shape).index_add_(0, dst, values).flatten(1)
        teacher_loss = score.new_zeros(())
        if self.gat:
            jump = torch.cat((graph.jump, graph.jump, graph.jump.new_zeros(len(x))))
            teacher = sparse_softmax((-2 * jump[:, None]).expand_as(weights), dst, len(x))
            teacher_loss = (teacher * (teacher.clamp_min(1e-12).log()
                                       - weights.clamp_min(1e-12).log())).sum() / (len(x) * self.heads)
        return self.norm(x + self.output(out)), teacher_loss


class DecoupledLinearHead(nn.Module):
    def __init__(self, width, genes):
        super().__init__()
        self.level = nn.Linear(width, genes)
        self.local = nn.Linear(width, genes, bias=False)

    def forward(self, h):
        return self.level(h.mean(0)) + center(self.local(h))


class MIST_Style_Transformer(nn.Module):
    """Matched-input local attention, full-slide attention and broadcast control."""
    def __init__(self, genes):
        super().__init__()
        self.encoder = PerceiverSpotEncoder()
        self.local = SpatialAttention()
        self.global_attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 64), nn.LayerNorm(64))
        self.readout = DecoupledLinearHead(64, genes)

    def forward(self, tokens, cls, graph):
        h, _ = self.local(self.encoder(tokens, cls), graph)
        global_h = self.global_attention(h[None], h[None], h[None], need_weights=False)[0][0]
        h = self.fuse(torch.cat((h, global_h, global_h.mean(0).expand_as(h)), dim=-1))
        return self.readout(h)


class TIGEM_Style_GAT_GeneFiLM(nn.Module):
    """Topology-supervised GATv2 with a shared, gene-conditioned FiLM head."""
    def __init__(self, prior_dim):
        super().__init__()
        self.encoder = PerceiverSpotEncoder()
        self.layers = nn.ModuleList([SpatialAttention(gat=True) for _ in range(2)])
        self.program = nn.Linear(64, 32)
        self.film = nn.Sequential(nn.Linear(prior_dim, 96), nn.GELU(), nn.Linear(96, 65))
        self.level = nn.Linear(32, 32)

    def forward(self, tokens, cls, graph, prior):
        h = self.encoder(tokens, cls)
        losses = []
        for layer in self.layers:
            h, kl = layer(h, graph)
            losses.append(kl)
        p = F.gelu(self.program(h))
        scale, shift, bias = self.film(prior).split((32, 32, 1), dim=-1)
        local_slope = torch.sigmoid(scale) * torch.tanh(shift)
        prediction = (center(p) @ local_slope.T + self.level(p.mean(0)) @ scale.T) / 32 ** .5
        return prediction + bias.T, torch.stack(losses).mean()


class DeepSpot_Style_SubSpot(nn.Module):
    """Subspot DeepSets with local context and a three-member MLP ensemble."""
    def __init__(self, genes):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.cls = nn.Linear(768, 64)
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 64),
                          DecoupledLinearHead(64, genes))
            for _ in range(3)
        ])

    def _pool(self, tokens):
        return self.embed(tokens.to(self.embed[0].weight.dtype)).mean(1)

    def forward(self, tokens, cls, graph):
        spots = torch.cat([checkpoint(self._pool, t, use_reentrant=False)
                           if self.training else self._pool(t) for t in tokens.split(128)])
        src, dst = graph.directed()
        h = torch.cat((spots, self.cls(cls)), dim=-1)
        features = torch.cat((h, neighbor_mean(h, src, dst)), dim=-1)
        return torch.stack([model(features) for model in self.members]).mean(0)


def linear_design(tokens, cls, graph):
    tokens = tokens.astype(np.float32, copy=False)
    local = np.column_stack((cls, tokens.mean(1), tokens.std(1)))
    i, j = graph.edges
    adjacent = np.zeros_like(local)
    np.add.at(adjacent, i, local[j])
    np.add.at(adjacent, j, local[i])
    degree = np.bincount(np.r_[i, j], minlength=len(local))
    adjacent /= np.maximum(degree, 1)[:, None]
    # Keep full frozen CLS locally and let the nonlinear controls learn their own projection.
    spatial = np.column_stack((local, adjacent[:, 768:], graph.node_jump))
    slide = np.r_[local.mean(0), local.std(0), graph.jump.mean() if len(i) else 0.]
    return spatial, slide


class CGL_Linear:
    """Equal-patient, decoupled ridge with strictly centered spatial contributions."""
    def __init__(self, penalty=.3):
        self.penalty = penalty

    def fit(self, features, responses, patients):
        from virtualst.pilots.p4_poststrat_count import WeightedRidge, slide_weights

        weight = slide_weights(patients)
        levels = np.stack([slide for _, slide in features])
        means = np.stack([y.mean(0) for y in responses])
        self.level = next(WeightedRidge(levels, means, weight).path((self.penalty,)))
        rows = [local - local.mean(0) for local, _ in features]
        values = [y - y.mean(0) for y in responses]
        spot_weight = np.concatenate([np.full(len(y), w / len(y))
                                      for y, w in zip(responses, weight)])
        self.local = WeightedRidge(np.concatenate(rows), np.concatenate(values), spot_weight,
                                   intercept=False).grouped(self.penalty)
        return self

    def predict(self, features):
        local, level = features
        return level @ self.level[0] + self.level[1] + (local - local.mean(0)) @ self.local[0]


class StrongDecoupledRidge(CGL_Linear):
    """Ridge with a training-standardized slide-context varying slope."""
    def __init__(self, penalty=.1):
        super().__init__(penalty)

    def _design(self, features):
        x, context = features
        z = ((context[self.context_columns] - self.context_mean) / self.context_scale).clip(-3, 3)
        # Vary slopes on compact token descriptors and retain the full CLS as a main effect.
        interaction = (x[:, 768:832, None] * z[None, None, :]).reshape(len(x), -1)
        return np.column_stack((x, interaction)), context

    def fit(self, features, responses, patients):
        rows = np.stack([context for _, context in features])[:, 768:832]
        std = rows.std(0)
        selected = np.argsort(-std, kind="stable")[:4]
        self.context_columns = selected + 768
        self.context_mean = rows[:, selected].mean(0)
        self.context_scale = std[selected].clip(1e-6)
        return super().fit([self._design(f) for f in features], responses, patients)

    def predict(self, features):
        return super().predict(self._design(features))


class Semantic_kNN_Impute:
    """Zero-shot open decoder using only external semantic similarity."""
    def __init__(self, neighbors=8, temperature=.15):
        self.neighbors, self.temperature = neighbors, temperature

    def predict(self, seen_prediction, seen_prior, unseen_prior):
        norm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        sim = norm(unseen_prior) @ norm(seen_prior).T
        idx = np.argsort(-sim, axis=1, kind="stable")[:, :self.neighbors]
        values = np.take_along_axis(sim, idx, axis=1)
        weights = np.exp((values - values.max(1, keepdims=True)) / self.temperature)
        weights /= weights.sum(1, keepdims=True)
        return (seen_prediction[:, idx] * weights).sum(-1)


def cgl_loss(prediction, target):
    delta = prediction.float() - target
    return delta.mean(0).square().mean() + center(delta).square().mean()


def nb_loss(mean, dispersion, count):
    mean, phi = mean.float(), dispersion.float()
    log_denom = (mean + phi).log()
    ll = (torch.lgamma(count + phi) - torch.lgamma(phi) - torch.lgamma(count + 1)
          + phi * (phi.log() - log_denom) + count * (mean.log() - log_denom))
    return -ll.mean()
