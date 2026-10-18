"""Tiny invented pixels/backbone only; these fixtures contain no scientific data."""
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.native_query_v001.contracts import NativeHOnlyBatch, NativeTrainingCase

BASE_REFERENCE = {"kind": "constructed_fake", "name": "tiny_native_query", "seed": 123}


class _Patch(nn.Module):
    num_patches = 196

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 8)

    def forward(self, x):
        return self.proj(F.avg_pool2d(x, 16).flatten(2).transpose(1, 2))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x):
        return x + .05 * torch.tanh(self.linear(x))


class TinyBackbone(nn.Module):
    constructed_fake = True
    embed_dim = 8
    num_prefix_tokens = 1

    def __init__(self):
        super().__init__()
        self.patch_embed = _Patch()
        self.cls_token = nn.Parameter(torch.randn(1, 1, 8) * .03)
        self.pos_embed = nn.Parameter(torch.randn(1, 197, 8) * .03)
        self.patch_drop = nn.Identity()
        self.norm_pre = nn.LayerNorm(8)
        self.blocks = nn.ModuleList([_Block() for _ in range(12)])
        self.norm = nn.LayerNorm(8)

    def _pos_embed(self, x):
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), 1) + self.pos_embed


def backbone_factory(base_reference):
    if base_reference != BASE_REFERENCE:
        raise ValueError("Only the declared constructed fake base is available")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(BASE_REFERENCE["seed"])
        return TinyBackbone()


def make_batch(case_id="c1", patient_id="p1", n=2, offset=0.):
    pixels = torch.arange(n * 3 * 224 * 224, dtype=torch.float32).reshape(n, 3, 224, 224)
    local = (pixels.remainder(509) / 509 + offset).contiguous()
    context = (pixels.remainder(337) / 337 + .1 + offset).contiguous()
    axis = torch.linspace(-1, 1, 14, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    positions = torch.stack((xx.flatten(), yy.flatten()), 1).expand(n, -1, -1).clone()
    weights = torch.ones(n, 196, dtype=torch.float64)
    weights[:, ::7] = 0
    geometry = torch.stack((weights.sum(1).log(), torch.arange(n, dtype=torch.float64)), 1)
    return NativeHOnlyBatch(case_id, patient_id, tuple(f"s{i}" for i in range(n)),
        local, context, weights, positions, geometry, "constructed_native224",
        ("log_native_mass", "x_coordinate"))


def make_cases():
    genes = ("g0", "g1", "g2", "g3")
    values = ([[0., 1., 3., 2.], [2., 0., float("nan"), 4.]],
              [[3., 2., 1., 5.], [1., float("nan"), 4., 0.]])
    return tuple(NativeTrainingCase(make_batch(f"c{i+1}", f"p{i+1}", offset=.02*i),
        genes, torch.tensor(y, dtype=torch.float64), ~torch.isnan(torch.tensor(y, dtype=torch.float64)))
        for i, y in enumerate(values))


def make_preprocessing():
    from virtualst.native_query_v001.preprocessing import fit_preprocessing
    return fit_preprocessing(make_cases(), panel_size=4)
