"""Shared morphology, capture, and molecular readout for the HELIX lock-in."""
from __future__ import annotations

import numpy as np

from .helix_b import reallocate_amplitude

E5_NEURAL = (
    "iStar_Style_SumMIL", "DeepSpot_Style_CoarseAgg",
    "HELIX_BA_FreeHead", "HELIX_BA_OrthProto",
)
E6_NEURAL = (
    "Naive_Neural_Matched", "Unprojected_ExpState_Matched",
    "HELIX_B_Projective_Matched", "HELIX_B_SNRProjective_Matched",
)


def sketch_axes(width=32):
    """Use one fixed orthonormal basis, independent of assay data and split."""
    return np.linalg.qr(np.random.default_rng(42).normal(size=(768, width)), mode="reduced")[0].astype("f")


def sketch_tokens(raw, axes):
    projected = raw.astype(np.float32) @ axes
    rms = np.sqrt(np.mean(projected ** 2, axis=-1, keepdims=True))
    if not np.all(np.isfinite(rms) & (rms > 0)):
        raise ValueError("Invalid frozen patch token RMS")
    return (projected / rms).astype(np.float16)


def sentinel_free_rank(genes, means, measurable, sentinels, limit=250):
    allowed = [(float(score), gene) for gene, score in zip(genes, means, strict=True)
               if gene in measurable and gene not in sentinels and score > 0]
    return tuple(gene for _, gene in sorted(allowed, key=lambda x: (-x[0], x[1]))[:limit])


def capture_counts(rates, quadrature):
    return (rates * quadrature[None, :, None]).sum(axis=1)


def calibrate_rates(rates, quadrature, group_width, tau):
    """Rescale the actual FP64 token field, preserving each predicted parent mass."""
    rates = np.asarray(rates, dtype=np.float64)
    quadrature = np.asarray(quadrature, dtype=np.float64)
    raw = capture_counts(rates, quadrature).reshape(-1, group_width, rates.shape[-1])
    area = np.full(raw.shape[:2], quadrature.sum())
    desired = reallocate_amplitude(raw, area, tau)
    if np.any((raw == 0) & (desired > 0)):
        raise ValueError("Positive calibration requires a positive captured field")
    gain = np.divide(desired, raw, out=np.ones_like(raw), where=raw > 0)
    result = rates * gain.reshape(len(rates), 1, -1)
    native = capture_counts(result, quadrature)
    nested = native.reshape(raw.shape).sum(axis=1)
    direct = np.einsum("angt,n->at", result.reshape(len(raw), group_width, *rates.shape[1:])
                       .transpose(0, 2, 1, 3), quadrature, optimize=False)
    parent = raw.sum(axis=1)
    error = float(max(np.max(np.abs(nested - direct) / np.maximum(1, np.abs(parent))),
                      np.max(np.abs(nested - parent) / np.maximum(1, np.abs(parent))),
                      np.max(np.abs(native.reshape(raw.shape) - desired) / np.maximum(1, np.abs(desired)))))
    if not np.isfinite(error) or error >= 1e-12:
        raise ValueError(f"Capture conservation violated: {error:.3g}")
    return result, native, error


def nuisance_null(profiles, target, anchors):
    nuisance = np.vstack((np.delete(profiles, target, axis=1).reshape(-1, profiles.shape[-1]),
                          np.delete(anchors, target, axis=0).reshape(-1, profiles.shape[-1])))
    _, singular, vh = np.linalg.svd(nuisance, full_matrices=True)
    tolerance = np.finfo(np.float64).eps * max(nuisance.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    null = vh[rank:].T
    endpoints = anchors[target] @ null
    endpoint_rank = int(np.linalg.matrix_rank(endpoints))
    condition = float(np.linalg.cond(endpoints)) if endpoint_rank == 2 else None
    audit = dict(nuisance_rank=rank, null_space_dim=null.shape[1],
                 target_endpoint_rank=endpoint_rank, condition_number=condition)
    return nuisance, null, audit


def endpoint_contrasts(basis, nuisance, endpoints):
    reduced = endpoints @ basis
    rhs = [[0., 1.], [1., 1.]]
    fit, _, rank, _ = np.linalg.lstsq(reduced, rhs, rcond=None)
    contrasts = basis @ fit
    error = max(np.max(np.abs(nuisance @ basis)), np.max(np.abs(nuisance @ contrasts)),
                np.max(np.abs(endpoints @ contrasts - rhs)))
    if rank != 2 or not np.isfinite(error) or error >= 1e-12:
        raise ValueError(f"Two exact projective endpoints are required: rank={rank}, error={error}")
    return contrasts


def snr_basis(null, profiles, target, noise, size=12):
    """Select generalized target-signal / noise eigenvectors within the exact nullspace."""
    target_profiles = profiles[:, target].reshape(-1, profiles.shape[-1]) @ null
    signal = target_profiles.T @ target_profiles / len(target_profiles)
    covariance = null.T @ (np.asarray(noise, dtype=np.float64).clip(1e-12)[:, None] * null)
    cholesky = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(cholesky, signal)
    whitened = np.linalg.solve(cholesky, whitened.T).T
    _, vectors = np.linalg.eigh((whitened + whitened.T) * .5)
    vectors = np.linalg.solve(cholesky.T, vectors)
    basis, _ = np.linalg.qr(null @ vectors[:, -size:][:, ::-1])
    return basis


# Keep the real-data audit usable on hosts with NumPy and SciPy but no PyTorch.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    from .helix_a import HELIX_A, SheafPeronaMalikTransport, neighbor_mean
    from .helix_b import ExactDoubleContrastStateField, OrthogonalPrototypeResidualDecoder

    class UnifiedBAMorphologyEngine(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.cls = nn.Linear(768, 64)
            self.spot = nn.Sequential(nn.Linear(192, 128), nn.GELU())
            self.fiber = nn.Linear(128, 64)
            self.transport = SheafPeronaMalikTransport(steps=2)
            self.residual = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(.15), nn.Linear(128, 256))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
            self.context = nn.Sequential(nn.Linear(256, 128), nn.GELU())

        def encode(self, tokens, cls):
            variance, mean = torch.var_mean(self.embed(tokens.float()).float(), dim=1, correction=0)
            return self.spot(torch.cat((mean, variance.clamp_min(1e-8).sqrt(), self.cls(cls)), dim=-1))

        def forward(self, tokens, cls, graph, selected):
            h = checkpoint(self.encode, tokens, cls, use_reentrant=False) if self.training else self.encode(tokens, cls)
            nbr = neighbor_mean(h, *graph.directed())
            base = torch.cat((h, nbr), dim=-1)[:selected]
            s0 = self.fiber(h).float()
            sheaf = self.transport(s0, graph, s0.new_zeros(16))
            residual = self.residual(torch.cat((sheaf[:selected], (s0 - sheaf)[:selected]), dim=-1))
            return self.context(base + residual)

    class SpatialRateField(nn.Module):
        """Every arm evaluates the same token/CLS interface through its own field."""
        def __init__(self, arm, scale, prototypes=None):
            super().__init__()
            self.contextual = arm in E5_NEURAL[2:]
            self.pool = arm == E5_NEURAL[1]
            self.factorized = arm == E5_NEURAL[3]
            self.engine = UnifiedBAMorphologyEngine() if self.contextual else None
            self.cls = None if self.contextual else nn.Linear(768, 64)
            width = 32 + 32 + (128 if self.contextual else 64 + 32 * self.pool)
            self.patch = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU())
            self.head = (OrthogonalPrototypeResidualDecoder(64, prototypes) if self.factorized
                         else nn.Linear(64, len(scale)))
            self.register_buffer("rate_scale", torch.as_tensor(np.sum(scale) if self.factorized else scale,
                                                              dtype=torch.float32))
            self.log_phi = nn.Parameter(torch.full((len(scale),), np.log(5.), dtype=torch.float32))

        def forward(self, tokens, cls, xy, graph, selected):
            patches = tokens[:selected].float()
            if self.contextual:
                context = self.engine(tokens, cls, graph, selected)
            else:
                context = self.cls(cls[:selected])
                if self.pool:
                    context = torch.cat((context, patches.mean(1)), dim=-1)
            features = torch.cat((patches, xy, context[:, None].expand(-1, 196, -1)), dim=-1)
            output = self.patch(features).flatten(0, 1)
            if self.factorized:
                with torch.autocast(output.device.type, enabled=False):
                    chunks = output.float().split(1024)
                    if self.training:
                        rates = torch.cat([checkpoint(self.head, h, use_reentrant=False) for h in chunks])
                    else:
                        rates = torch.cat([self.head(h, audit=True) for h in chunks])
            else:
                rates = F.softplus(self.head(output).float())
            return (self.rate_scale * rates).reshape(selected, 196, -1)

    class LockInHELIXA(HELIX_A):
        def __init__(self, prior_dim, dropout, identity_maps, **kwargs):
            super().__init__(prior_dim, **kwargs)
            # Delete the restriction map after initialization so all common weights
            # and their random streams start identically in the spatial ablation.
            if identity_maps:
                self.transport.restriction = None
                self.transport.use_orthogonal_maps = False
            self.sheaf_residual.insert(-1, nn.Dropout(dropout))

    class MatchedStateField(nn.Module):
        def __init__(self, arm, anchors, contrasts, target, basis=None):
            super().__init__()
            ctrl, stim = anchors.transpose(1, 0, 2)
            genes = ctrl.shape[-1]
            self.arm, self.target = arm, target
            self.register_buffer("contrasts", torch.as_tensor(contrasts, dtype=torch.float64))
            self.register_buffer("basis", None if basis is None else torch.as_tensor(basis, dtype=torch.float64))
            state_width = genes if basis is None else basis.shape[1] + 3
            self.encoder = nn.Sequential(nn.Linear(genes, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
            self.share = nn.Linear(64, len(ctrl))
            self.other_state = None if arm == E6_NEURAL[0] else nn.Linear(64, len(ctrl) - 1)
            self.decoder = (nn.Linear(64, genes) if arm == E6_NEURAL[0]
                            else ExactDoubleContrastStateField(64, ctrl, stim, *contrasts.T, amplitude=2,
                                                               conditional_only=True))
            self.state_ensemble = nn.ModuleList([
                nn.Sequential(nn.Linear(state_width, 64), nn.SiLU(), nn.Linear(64, 64),
                              nn.SiLU(), nn.Linear(64, 1)) for _ in range(3)
            ])

        def state_features(self, x):
            if self.basis is None:
                return (1000 * x.float()).log1p()
            projected = x.double() @ self.basis
            unit = projected / projected.norm(dim=-1, keepdim=True).clamp_min(1e-15)
            c, d = (unit @ (self.basis.T @ self.contrasts)).unbind(-1)
            angle = torch.atan2(c, d)
            sin, cos = angle.sin(), angle.cos()
            ratio = (sin / cos.clamp_min(1e-6)).clamp(-50, 50).asinh()
            return torch.cat((unit, torch.stack((sin, cos, ratio), dim=-1)), dim=-1)

        def forward(self, x, diagnostics=False):
            h = self.encoder((1000 * x.float()).log1p())
            features = self.state_features(x).float()
            state = torch.stack([head(features).sigmoid()
                                 for head in self.state_ensemble]).mean(0)
            share_logits = self.share(h)
            if self.arm == E6_NEURAL[0]:
                return self.decoder(h).softmax(-1), state[:, 0], share_logits.softmax(-1)[:, self.target], None
            precision = torch.float64 if diagnostics or not self.training else torch.float32
            share = share_logits.to(precision).softmax(-1)
            other = self.other_state(h).to(precision).sigmoid()
            states = torch.cat((other[:, :self.target], state.to(precision), other[:, self.target:]), dim=-1)
            mode = "exp" if self.basis is None else "exact"
            rate, error = self.decoder.decode(h, share, states, mode=mode, diagnostics=diagnostics)
            if diagnostics:
                base = self.decoder.ctrl + states[..., None] * (self.decoder.stim - self.decoder.ctrl)
                base = (share[..., None] * base).sum(dim=1)
                error = torch.maximum(error, ((rate - base) @ self.decoder.constraints).abs().amax())
            return rate, state[:, 0], share[:, self.target], error
