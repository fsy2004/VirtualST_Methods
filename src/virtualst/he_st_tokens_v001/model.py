"""One-forward local/context adapter with an explicit differentiable CPU64 bridge."""
import math
import time
import torch
from torch import nn
from .contract import TokenHOnlyInputs
from .geometry import TokenGeometry


class _SeededLinear(nn.Module):
    """A linear layer initialized only from the caller's private CPU generator."""
    def __init__(self, input_dim, output_dim, generator):
        super().__init__()
        bound = 1. / math.sqrt(input_dim)
        self.weight = nn.Parameter(torch.empty((output_dim, input_dim), dtype=torch.float32, device="cpu").uniform_(-bound, bound, generator=generator))
        self.bias = nn.Parameter(torch.empty(output_dim, dtype=torch.float32, device="cpu").uniform_(-bound, bound, generator=generator))

    def forward(self, value):
        return torch.nn.functional.linear(value, self.weight, self.bias)


class NativeTokenAdapter(nn.Module):
    def __init__(self, backbone, embedding_dim=768, hidden=32, geometry=None,
                 device="cuda:0", seed=20261017, B_init=((.70, .20, .10), (.10, .25, .65))):
        super().__init__()
        if not isinstance(backbone, nn.Module) or not callable(getattr(backbone, "forward_features", None)):
            raise TypeError("backbone must be an nn.Module with forward_features")
        if not isinstance(embedding_dim, int) or embedding_dim <= 0 or not isinstance(hidden, int) or hidden <= 0:
            raise ValueError("embedding_dim and hidden must be positive integers")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.geometry = TokenGeometry.standard448() if geometry is None else geometry
        if not isinstance(self.geometry, TokenGeometry):
            raise TypeError("geometry must be TokenGeometry")
        self.embedding_dim, self.hidden, self.seed = embedding_dim, hidden, seed
        self.compute_device = torch.device(device)
        if self.compute_device.type not in ("cpu", "cuda"):
            raise ValueError("v001 supports explicit cpu (fake checks) or cuda devices")
        self.backbone = backbone.to(device=self.compute_device, dtype=torch.float32)
        late, norm = [], []
        for name, parameter in self.backbone.named_parameters():
            allowed = name.startswith("blocks.11.") or name.startswith("norm.")
            parameter.requires_grad_(allowed)
            if name.startswith("blocks.11."):
                late.append(name)
            if name.startswith("norm."):
                norm.append(name)
        if not late or not norm:
            raise ValueError("backbone must expose blocks.11.* and final norm.* parameters")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.fusion = _SeededLinear(2*embedding_dim, hidden, generator).to(device=self.compute_device, dtype=torch.float32)
        self.amplitude = _SeededLinear(hidden, 1, generator).to(device=self.compute_device, dtype=torch.float32)
        self.gate = _SeededLinear(hidden, 2, generator).to(device=self.compute_device, dtype=torch.float32)
        b = torch.as_tensor(B_init, dtype=torch.float64, device="cpu").clone()
        if tuple(b.shape) != (2, 3) or not bool(torch.isfinite(b).all()) or bool((b <= 0).any()) or not torch.allclose(b.sum(1), torch.ones(2, dtype=torch.float64), atol=1e-12, rtol=0):
            raise ValueError("B_init must contain two strictly positive simplex rows over three genes")
        if torch.allclose(b[0], b[1], atol=1e-12, rtol=0):
            raise ValueError("the two initial profiles must be distinct")
        self.profile_logits = nn.Parameter(b.log())
        self.forward_calls = 0
        self.last_cost = {}
        self.eval()

    def train(self, mode=True):
        # The probe always has deterministic eval behavior while gradients stay enabled.
        super().train(False)
        return self

    def architecture(self):
        return {"schema": "virtualst.he_st_tokens.native_adapter.v001", "embedding_dim": self.embedding_dim,
                "hidden": self.hidden, "seed": self.seed, "K": 2, "G": 3,
                "geometry_identity": self.geometry.identity,
                "backbone_dtype": "float32", "head_dtype": "float32", "native_dtype": "float64",
                "native_device": "cpu", "profile_parameterization": "CPU_float64_softmax_logits",
                "trainable_backbone_prefixes": ["blocks.11.", "norm."],
                "new_head_prefixes": ["fusion.", "amplitude.", "gate.", "profile_logits"],
                "fusion": "SiLU(Linear(concat(local,mapped_context)))",
                "amplitude": "exp", "gate": "softmax", "eval_mode": True}

    def _selected_names(self):
        return tuple(name for name, _ in self.named_parameters()
                     if not name.startswith("backbone.") or name.startswith("backbone.blocks.11.") or name.startswith("backbone.norm."))

    def selected_state_dict(self):
        state = self.state_dict()
        return {name: state[name].detach().to("cpu").clone() for name in self._selected_names()}

    def load_selected_state_dict(self, state):
        expected = {name: self.state_dict()[name] for name in self._selected_names()}
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("selected tensor names do not match exact late/head/profile state")
        for name, target in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != target.dtype or value.shape != target.shape or not bool(torch.isfinite(value).all()):
                raise ValueError(f"invalid selected tensor {name}")
        with torch.no_grad():
            for name, target in expected.items():
                target.copy_(state[name].to(target.device))
        self.eval()
        return self

    def parameter_report(self):
        return {"trainable": [{"name": n, "numel": p.numel(), "dtype": str(p.dtype), "device": str(p.device)}
                              for n, p in self.named_parameters() if p.requires_grad],
                "frozen": [{"name": n, "numel": p.numel(), "dtype": str(p.dtype), "device": str(p.device)}
                           for n, p in self.named_parameters() if not p.requires_grad],
                "trainable_numel": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "frozen_numel": sum(p.numel() for p in self.parameters() if not p.requires_grad)}

    def forward(self, image, retain_branches=True):
        if not isinstance(image, TokenHOnlyInputs):
            raise TypeError("adapter accepts only count-free TokenHOnlyInputs")
        image.validate()
        if image.geometry.identity != self.geometry.identity or len(image.gene_ids) != 3:
            raise ValueError("image geometry/panel does not match adapter")
        if self.profile_logits.device.type != "cpu" or self.profile_logits.dtype != torch.float64:
            raise ValueError("profile_logits must remain on CPU float64; do not move the whole adapter")
        start = time.perf_counter()
        views_cpu = self.geometry.views(image.canvas)
        transfer_start = time.perf_counter()
        views = views_cpu.to(device=self.compute_device, dtype=torch.float32)
        input_transfer_seconds = time.perf_counter() - transfer_start
        self.backbone.eval()
        sequence = self.backbone.forward_features(views)
        self.forward_calls += 1
        if not isinstance(sequence, torch.Tensor) or tuple(sequence.shape) != (2, 197, self.embedding_dim):
            raise ValueError("forward_features must return Tensor[2,197,embedding_dim], CLS then row-major grid")
        if sequence.dtype != torch.float32 or sequence.device != views.device or not bool(torch.isfinite(sequence).all()):
            raise ValueError("backbone sequence must remain finite float32 on the explicit compute device")
        local, context = sequence[0, 1:], sequence[1, 1:]
        mapping = torch.tensor(self.geometry.local_to_context, dtype=torch.int64, device=self.compute_device)
        mapped = context.index_select(0, mapping)
        if retain_branches and torch.is_grad_enabled():
            for branch in (sequence, local, context, mapped):
                if branch.requires_grad:
                    branch.retain_grad()
        hidden = torch.nn.functional.silu(self.fusion(torch.cat((local, mapped), dim=1)))
        amplitude = self.amplitude(hidden).exp()
        gate = self.gate(hidden).softmax(dim=1)
        V_device = amplitude * gate
        valid_field = (torch.isfinite(amplitude).all() & (amplitude > 0).all()
                       & torch.isfinite(gate).all() & (gate > 0).all()
                       & torch.isfinite(V_device).all() & (V_device > 0).all())
        if not bool(valid_field):
            raise ValueError("amplitude, gates and V must remain finite and strictly positive; underflow is invalid")
        bridge_start = time.perf_counter()
        V_cpu = V_device.to(device="cpu", dtype=torch.float64)
        bridge_seconds = time.perf_counter() - bridge_start
        B_cpu = self.profile_logits.softmax(dim=1)
        if not bool(torch.isfinite(B_cpu).all()) or bool((B_cpu <= 0).any()):
            raise ValueError("CPU64 B profiles must remain finite and strictly positive; underflow is invalid")
        mu = self.geometry.operator.forward(V_cpu) @ B_cpu
        if not bool(torch.isfinite(mu).all()) or bool((mu <= 0).any()):
            raise ValueError("native means must be finite and strictly positive")
        is_cuda = self.compute_device.type == "cuda"
        self.last_cost = {"backbone_forward_calls": 1, "input_to_device_calls": 1,
                          "input_h2d_bytes": views_cpu.numel()*views_cpu.element_size() if is_cuda else 0,
                          "V_to_cpu64_calls": 1, "V_d2h_source_bytes": V_device.numel()*V_device.element_size() if is_cuda else 0,
                          "mapping_to_device_calls": 1, "mapping_h2d_bytes": mapping.numel()*mapping.element_size() if is_cuda else 0,
                          "V_cpu64_bytes": V_cpu.numel()*V_cpu.element_size(),
                          "input_transfer_host_seconds": input_transfer_seconds,
                          "V_bridge_host_seconds": bridge_seconds,
                          "forward_host_seconds": time.perf_counter()-start,
                          "explicit_cuda_synchronize_calls": 0,
                          "cuda_scalar_validation_sync_points": 2 if is_cuda else 0,
                          "backward_transfer_charged_by_caller": True,
                          "timing_note": "Host elapsed; Tensor.to CPU is blocking; no claim of CUDA kernel-only timing"}
        return {"mu": mu, "V_device": V_device, "V_cpu": V_cpu, "B_cpu": B_cpu,
                "sequence": sequence, "local_tokens": local, "context_tokens": context,
                "mapped_context_tokens": mapped, "local_cls": sequence[0, 0], "context_cls": sequence[1, 0]}
