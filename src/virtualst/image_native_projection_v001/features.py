"""Differentiable full-scene image dictionaries with fold-initial scaling."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ..native_response_optimized_v001.contracts import stable_id


class ProjectionFeatures(nn.Module):
    def __init__(self, block, norm, config, ledger=None, image_spec=None):
        super().__init__()
        self.config = config.validate()
        self.ledger, self.image_spec = ledger, image_spec
        self.frozen_block, self.frozen_norm = deepcopy(block), deepcopy(norm)
        self.tail_block, self.tail_norm = deepcopy(block), deepcopy(norm)
        self.frozen_block.requires_grad_(False)
        self.frozen_norm.requires_grad_(False)
        self.tail_block.requires_grad_(True)
        self.tail_norm.requires_grad_(True)
        self.feature_dim = 4 * config.embedding_dim
        self.dictionary_dim = 1 + 6 * self.feature_dim
        self.phi_dim = 1 + config.frozen_width + config.learned_width
        self.output_dim = self.phi_dim
        generator = torch.Generator(device='cpu').manual_seed(config.seed)
        def paired(width):
            half = (width + 1) // 2
            directions = torch.randn(half, self.dictionary_dim, generator=generator, dtype=torch.float64) / self.dictionary_dim ** .5
            return torch.stack((directions, -directions), dim=1).reshape(-1, self.dictionary_dim)[:width]
        self.register_buffer('C', paired(config.frozen_width))
        self.register_buffer('d', torch.zeros(config.frozen_width, dtype=torch.float64))
        self.E = nn.Parameter(paired(config.learned_width))
        self.b = nn.Parameter(torch.zeros(config.learned_width, dtype=torch.float64))
        self.eval()

    def train(self, mode=True):
        # Backbone evaluation mode is part of the deterministic feature contract.
        super().train(False)
        return self

    def _count(self, key, amount):
        if self.ledger is not None:
            if isinstance(self.ledger, dict):
                self.ledger[key] = self.ledger.get(key, 0) + amount
            elif hasattr(self.ledger, 'add'):
                self.ledger.add(key, amount)

    def _branch(self, chunk, block, norm):
        parameter = next(block.parameters(), None)
        outputs = []
        for tokens in (chunk.local, chunk.context):
            if tokens.ndim != 3 or tokens.shape[1:] != (197, self.config.embedding_dim):
                raise ValueError('Expected [N,197,embedding_dim] tokens')
            if not bool(torch.isfinite(tokens).all()):
                raise ValueError('Nonfinite input tokens')
            if parameter is not None:
                tokens = tokens.to(device=parameter.device, dtype=parameter.dtype)
            transformed = block(tokens)
            if transformed.shape != tokens.shape or not bool(torch.isfinite(transformed).all()):
                raise ValueError('Block must preserve finite [N,197,D] tokens')
            transformed = norm(transformed)
            if transformed.shape != tokens.shape or not bool(torch.isfinite(transformed).all()):
                raise ValueError('Norm must preserve finite [N,197,D] tokens')
            outputs.append(transformed[:, 0].to(device='cpu', dtype=torch.float64))
            self._count('branch_view_rows', tokens.shape[0])
        return torch.cat(outputs, dim=1)

    def descriptors(self, scene, initial=False):
        scene.validate()
        parts = []
        with scene.bank.lease([scene.case_id]):
            for start in range(0, len(scene.support_ids), self.config.row_block):
                end = min(start + self.config.row_block, len(scene.support_ids))
                chunk = scene.bank.rows(scene.case_id, start, end)
                chunk.validate(self.config.embedding_dim)
                if self.image_spec is not None and chunk.image_identity != stable_id(self.image_spec):
                    raise ValueError('Image encoder identity mismatch')
                frozen = self._branch(chunk, self.frozen_block, self.frozen_norm)
                tail = self._branch(chunk, self.frozen_block if initial else self.tail_block,
                                    self.frozen_norm if initial else self.tail_norm)
                parts.append(torch.cat((frozen, tail), dim=1))
                self._count('materialized_rows', end - start)
        result = torch.cat(parts, dim=0)
        if not bool(torch.isfinite(result).all()):
            raise ValueError('Nonfinite descriptors')
        return result

    def scaler(self, scenes):
        with torch.no_grad():
            values = [self.descriptors(scene, initial=True) for scene in scenes]
            if not values:
                raise ValueError('At least one fit scene required')
            joined = torch.cat(values, dim=0)
            return (joined.mean(0).detach(), joined.std(0, unbiased=False).clamp_min(self.config.scale_floor).detach())

    def basis(self, scene, scaler):
        mean, scale = scaler
        if mean.shape != (self.feature_dim,) or scale.shape != mean.shape or mean.requires_grad or scale.requires_grad:
            raise ValueError('Fixed descriptor scaler required')
        if not bool(torch.isfinite(mean).all() & torch.isfinite(scale).all()) or bool((scale < self.config.scale_floor).any()):
            raise ValueError('Invalid scaler')
        u = (self.descriptors(scene) - mean) / scale
        graph = scene.graph
        c = (u[graph.indices] * graph.weights[..., None]).sum(1)
        if not bool(torch.isfinite(u).all() & torch.isfinite(c).all()):
            raise ValueError('Nonfinite scaled descriptors')
        ones = torch.ones((len(u), 1), dtype=u.dtype, device=u.device)
        v = torch.cat((ones, u, c, u-c, u*c, u.mean(0).expand_as(u), u.square().mean(0).expand_as(u)), dim=1)
        if not bool(torch.isfinite(v).all()):
            raise ValueError('Nonfinite scene moments')
        phi = torch.cat((ones, F.softplus(v @ self.C.T + self.d), F.softplus(v @ self.E.T + self.b)), dim=1)
        if not bool(torch.isfinite(phi).all()):
            raise ValueError('Nonfinite basis')
        return phi
