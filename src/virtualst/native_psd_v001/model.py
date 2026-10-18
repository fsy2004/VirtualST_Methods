"""H-only positive-quadratic native means with a fixed reference coordinate."""
from __future__ import annotations

import copy
import json
import math
from typing import Any, Sequence

import torch
from torch import nn

from virtualst.fused_native_v001.contracts import AtomicCase, _identifier, _ids
from virtualst.fused_native_v001.reference import ReferenceBank

from .reference import reference_values


# Match strict persistence checks; accepted roundoff never truncates Q's rank.
PSD_ROUNDOFF_TOLERANCE_BY_DTYPE = {torch.float64: 1e-10, torch.float32: 1e-5}
QUADRATIC_ROUNDOFF_TOLERANCE_BY_DTYPE = dict(PSD_ROUNDOFF_TOLERANCE_BY_DTYPE)
MAX_FIT_METADATA_BYTES = 65536
MAX_FIT_METADATA_DEPTH = 8


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _dtype(value: torch.dtype | str) -> torch.dtype:
    if isinstance(value, str):
        value = {"float64": torch.float64, "float32": torch.float32}.get(value)
    if value not in PSD_ROUNDOFF_TOLERANCE_BY_DTYPE:
        raise ValueError("dtype must be float32 or float64")
    return value


def _validate_json(value: object, depth: int = 0) -> None:
    if depth > MAX_FIT_METADATA_DEPTH:
        raise ValueError("fit_metadata exceeds maximum nesting depth")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("fit_metadata numbers must be finite")
        return
    if type(value) is list:
        for item in value:
            _validate_json(item, depth + 1)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _validate_json(item, depth + 1)
        return
    raise TypeError("fit_metadata must contain only JSON objects, lists and finite primitives")


class NativePSDModel(nn.Module):
    """Persisted affine adapter and one complete symmetric PSD matrix per gene.

    The reference-capable off mode keeps a zero final coordinate.  It therefore
    differs from an independently fitted model with a smaller direct head.
    """

    def __init__(
        self, input_dim: int, gene_ids: Sequence[str], hidden: int = 32,
        seed: int = 20261017, epsilon_m: float = 1e-8,
        reference_enabled: bool = True, dtype: torch.dtype | str = torch.float64,
    ) -> None:
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.hidden = _positive_integer(hidden, "hidden")
        if isinstance(gene_ids, (str, bytes)):
            raise ValueError("gene_ids must be an ordered sequence")
        self.gene_ids = _ids(gene_ids, len(gene_ids), "gene_ids")
        if not self.gene_ids:
            raise ValueError("gene_ids must be nonempty")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        self.seed = seed
        if type(reference_enabled) is not bool:
            raise TypeError("reference_enabled must be bool")
        self.reference_enabled = reference_enabled
        parameter_dtype = _dtype(dtype)
        if isinstance(epsilon_m, bool) or not isinstance(epsilon_m, (int, float)) or not math.isfinite(float(epsilon_m)) or epsilon_m <= 0:
            raise ValueError("epsilon_m must be finite and positive")
        self.epsilon_m = float(epsilon_m)
        represented_floor = torch.tensor(self.epsilon_m, dtype=parameter_dtype)
        if not bool(torch.isfinite(represented_floor)) or represented_floor.item() <= 0:
            raise ValueError("epsilon_m must stay finite and positive in the model dtype")
        self._expected_feature_identity: str | None = None
        self._fit_metadata: dict[str, Any] = {}
        self.k = self.hidden + 1 + int(reference_enabled)
        # Preserve the caller RNG; direct/profile/factor controls share theta0.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.adapter = nn.Linear(self.input_dim, self.hidden, dtype=parameter_dtype)
        self.register_buffer("Q", torch.zeros((len(self.gene_ids), self.k, self.k), dtype=parameter_dtype))

    @property
    def expected_feature_identity(self) -> str | None:
        return self._expected_feature_identity

    @expected_feature_identity.setter
    def expected_feature_identity(self, value: str | None) -> None:
        self._expected_feature_identity = None if value is None else _identifier(value, "expected_feature_identity")

    @property
    def fit_metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self._fit_metadata)

    @fit_metadata.setter
    def fit_metadata(self, value: dict[str, Any]) -> None:
        if type(value) is not dict:
            raise TypeError("fit_metadata must be a JSON object")
        _validate_json(value)
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_FIT_METADATA_BYTES:
            raise ValueError("fit_metadata exceeds the 64 KiB storage bound")
        self._fit_metadata = json.loads(encoded)

    def config(self) -> dict[str, Any]:
        return {"input_dim": self.input_dim, "gene_ids": list(self.gene_ids),
                "hidden": self.hidden, "seed": self.seed, "epsilon_m": self.epsilon_m,
                "reference_enabled": self.reference_enabled,
                "dtype": str(self.Q.dtype).removeprefix("torch.")}

    def encode(self, case: AtomicCase) -> torch.Tensor:
        """Return [1,tanh(adapter(H))/sqrt(hidden)] with its adapter graph."""
        if self.expected_feature_identity is not None and case.feature_identity != self.expected_feature_identity:
            raise ValueError("query feature_identity does not match the declared common basis")
        h = case.features
        if not isinstance(h, torch.Tensor) or h.dtype not in PSD_ROUNDOFF_TOLERANCE_BY_DTYPE:
            raise TypeError("case.features must be float32 or float64")
        if h.ndim != 2 or h.shape[0] < 1 or h.shape[1] != self.input_dim or not bool(torch.isfinite(h).all()):
            raise ValueError("case.features must be finite nonempty [J,input_dim]")
        h = h.to(dtype=self.adapter.weight.dtype, device=self.adapter.weight.device)
        if not bool(torch.isfinite(h).all()):
            raise ValueError("features must remain finite in the adapter dtype")
        if not bool(torch.isfinite(self.adapter.weight).all()) or not bool(torch.isfinite(self.adapter.bias).all()):
            raise ValueError("adapter state must be finite; nonfinite state is invalid even if tanh saturates")
        adapted = torch.tanh(self.adapter(h)) / math.sqrt(self.hidden)
        if not bool(torch.isfinite(adapted).all()):
            raise ValueError("adapter produced nonfinite features")
        return torch.cat((adapted.new_ones((h.shape[0], 1)), adapted), dim=1)

    def _validated_Q(self, Q: torch.Tensor) -> torch.Tensor:
        if not isinstance(Q, torch.Tensor) or Q.shape != (len(self.gene_ids), self.k, self.k):
            raise ValueError("Q must have shape [G,k,k]")
        if Q.dtype != self.Q.dtype or Q.device != self.Q.device:
            raise ValueError("Q dtype/device must exactly match the model")
        if Q.dtype not in PSD_ROUNDOFF_TOLERANCE_BY_DTYPE or not bool(torch.isfinite(Q).all()):
            raise ValueError("Q must be finite float32/float64")
        symmetric = 0.5 * Q + 0.5 * Q.transpose(-1, -2)
        eigenvalues = torch.linalg.eigvalsh(symmetric)
        if not bool(torch.isfinite(eigenvalues).all()):
            raise ValueError("Q eigenspectrum must be finite")
        scale = eigenvalues.abs().amax(dim=1).clamp_min(1.0)
        tolerance = PSD_ROUNDOFF_TOLERANCE_BY_DTYPE[Q.dtype] * scale
        asymmetry = (Q - Q.transpose(-1, -2)).abs().amax(dim=(-1, -2))
        if bool((asymmetry > tolerance).any()):
            raise ValueError("Q must be symmetric within the declared dtype tolerance")
        if bool((eigenvalues[:, 0] < -tolerance).any()):
            raise ValueError("Q must be PSD within the declared dtype tolerance")
        return symmetric

    @torch.no_grad()
    def set_Q(self, Q: torch.Tensor) -> None:
        """Own a validated symmetric copy; never silently drop eigenvalues."""
        self.Q.copy_(self._validated_Q(Q))

    @torch.no_grad()
    def predict_mean(
        self, case: AtomicCase, bank: ReferenceBank | None = None,
        *, reference_enabled: bool = True,
    ) -> torch.Tensor:
        """Compute native [N,G] H-only means with no target or optimizer reads."""
        # Local import keeps model/reference independent of operator construction.
        from .moments import compile_moments

        if type(reference_enabled) is not bool or type(self.reference_enabled) is not bool:
            raise TypeError("reference_enabled must be bool")
        if self.k != self.hidden + 1 + int(self.reference_enabled):
            raise ValueError("saved reference mode cannot change the head dimension")
        Q = self._validated_Q(self.Q)
        phi = self.encode(case)
        use_reference = self.reference_enabled and reference_enabled
        v = reference_values(case, bank, self.gene_ids, self.hidden,
                             enabled=use_reference, dtype=phi.dtype, device=phi.device) if use_reference else None
        moments = compile_moments(case, phi, v, gene_count=len(self.gene_ids),
                                  reference_enabled=self.reference_enabled)
        quadratic = moments.predict(Q)
        p = self.hidden + 1
        # Absolute contraction supplies a scale without resident [G,N,k,k].
        scale = torch.einsum("nij,gij->gn", moments.C.abs(), Q[:, :p, :p].abs())
        if self.reference_enabled:
            scale = scale + 2.0 * torch.einsum("ngp,gp->gn", moments.t.abs(), Q[:, :p, p].abs())
            scale = scale + moments.u.T.abs() * Q[:, p, p, None].abs()
        tolerance = QUADRATIC_ROUNDOFF_TOLERANCE_BY_DTYPE[Q.dtype] * scale.clamp_min(1.0)
        if not bool(torch.isfinite(quadratic).all()) or not bool(torch.isfinite(scale).all()):
            raise ValueError("native quadratic mean must be finite")
        if bool((quadratic < -tolerance).any()):
            raise ValueError("native quadratic mean is materially negative")
        quadratic = quadratic.clamp_min(0.0)
        mass = case.row_mass.to(dtype=Q.dtype, device=Q.device)
        floor = self.epsilon_m * mass
        prediction = quadratic.T + floor[:, None]
        if not bool(torch.isfinite(prediction).all()) or bool((floor <= 0).any()):
            raise ValueError("native means/floor must be finite and strictly positive")
        return prediction
