"""Fixed geometry, local pixel support, and scoring-space projection."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def as_coo(matrix: Tensor) -> Tensor:
    """Canonicalize a dense or sparse 2-D geometry tensor."""
    return matrix.to_sparse_coo().coalesce()


@dataclass(frozen=True)
class TissueGeometry:
    """Atom, capture, and barrier geometry in one consistent system of units.

    P maps atom mass to grid nodes. J_c rows receive from columns. D_e is the
    oriented grid incidence, B_e is face conductance, and M_A is grid area.
    Geometry is fixed in the V4 Core.
    """

    n: Tensor
    A_cap: Tensor | dict[str, Tensor]
    P: Tensor
    J_c: Tensor
    D_e: Tensor
    B_e: Tensor
    M_A: Tensor
    m_ecm: Tensor
    mode: str
    contact_calibrated: bool

    def __post_init__(self):
        if self.mode not in {"self_contained_grid", "enhanced_instance"}:
            raise ValueError("Unknown geometry mode")
        n_atoms, n_nodes = self.n.numel(), self.M_A.numel()
        if (
            self.n.shape != (n_atoms,) or self.M_A.shape != (n_nodes,)
            or self.B_e.ndim != 1 or self.m_ecm.shape != (n_atoms, 2)
            or self.P.shape != (n_nodes, n_atoms)
            or self.J_c.shape != (n_atoms, n_atoms)
            or self.D_e.shape != (self.B_e.numel(), n_nodes)
        ):
            raise ValueError("Inconsistent geometry shapes")
        for name in ("n", "M_A", "B_e", "m_ecm"):
            value = getattr(self, name)
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"{name} must be finite and nonnegative")
        if (self.M_A <= 0).any():
            raise ValueError("Grid areas must be positive")

        footprints = as_coo(self.P)
        capture = self.A_cap if isinstance(self.A_cap, dict) else {"": self.A_cap}
        if not capture or len({cap.shape[0] for cap in capture.values()}) != 1:
            raise ValueError("Capture classes must share a common window axis")
        if any(cap.ndim != 2 or cap.shape[1] != n_atoms for cap in capture.values()):
            raise ValueError("Capture classes must share the geometry atom axis")
        capture = {key: as_coo(cap) for key, cap in capture.items()}
        contact = as_coo(self.J_c)
        if not self.contact_calibrated:
            contact = torch.sparse_coo_tensor(
                contact.indices()[:, :0], contact.values()[:0], contact.shape,
            ).coalesce()
        diagonal = contact.indices()[0] == contact.indices()[1]
        if (contact.values()[diagonal] != 0).any():
            raise ValueError("Membrane contact must have a zero diagonal")
        for matrix in (footprints, contact, *capture.values()):
            if not torch.isfinite(matrix.values()).all() or (matrix.values() < 0).any():
                raise ValueError("Footprint, capture, and contact values must be nonnegative")
        totals = footprints.values().new_zeros(n_atoms).scatter_add(
            0, footprints.indices()[1], footprints.values(),
        )
        active = (totals != 0) | (self.n.to(totals.device) > 0)
        tolerance = 16 * torch.finfo(totals.dtype).eps if totals.is_floating_point() else 0.
        if not torch.allclose(totals[active], torch.ones_like(totals[active]),
                              rtol=0, atol=tolerance):
            raise ValueError("Each active footprint must sum to one")
        incidence = as_coo(self.D_e)
        if not torch.isfinite(incidence.values()).all():
            raise ValueError("Barrier incidence must be finite")
        object.__setattr__(self, "A_cap", capture if isinstance(self.A_cap, dict) else capture[""])
        object.__setattr__(self, "P", footprints)
        object.__setattr__(self, "J_c", contact)
        object.__setattr__(self, "D_e", incidence)


def crop_mask_pad_1x(image: Tensor, center_xy, half_size: int, pad_value=255.0) -> Tensor:
    """Read the half-open square [x-h,x+h) × [y-h,y+h) before any encoding.

    The image uses [..., height, width] with integer pixel coordinates. Pixels
    outside the image contribute a constant pad; no full-image statistics enter.
    """
    x, y = center_xy
    if not all(isinstance(value, int) for value in (x, y, half_size)) or half_size <= 0:
        raise ValueError("Integer center and positive integer half_size required")
    height, width = image.shape[-2:]
    left, top = x - half_size, y - half_size
    x0, x1 = max(0, left), min(width, x + half_size)
    y0, y1 = max(0, top), min(height, y + half_size)
    patch = image.new_full((*image.shape[:-2], 2 * half_size, 2 * half_size), pad_value)
    if x0 < x1 and y0 < y1:
        patch[..., y0-top:y1-top, x0-left:x1-left] = image[..., y0:y1, x0:x1]
    return patch


class BoundedLineageCalibration(nn.Module):
    """Calibrate frozen simplex weights using per-atom raw log corrections."""

    def __init__(self, eps_q: float = 0.25):
        super().__init__()
        if not 0 <= eps_q <= 0.25:
            raise ValueError("V4 lineage log deviations are bounded by 0.25")
        self.eps_q = eps_q

    def forward(self, q0: Tensor, delta: Tensor) -> Tensor:
        q0 = q0.detach()
        if (q0.shape != delta.shape or not torch.isfinite(q0).all()
                or (q0 < 0).any() or not torch.allclose(
                    q0.sum(-1), torch.ones_like(q0[..., 0]), rtol=0,
                    atol=16 * torch.finfo(q0.dtype).eps)):
            raise ValueError("q0 must be a row-normalized nonnegative simplex")
        weighted = q0 * delta.clamp(-self.eps_q, self.eps_q).exp()
        return weighted / weighted.sum(dim=-1, keepdim=True)


class OrthogonalSlideProjection:
    """Weighted projection of a window-first residual onto slide constants."""

    def __init__(self, window_weights: Tensor):
        if (window_weights.ndim != 1 or not torch.isfinite(window_weights).all()
                or (window_weights < 0).any() or not (window_weights.sum() > 0)):
            raise ValueError("Projection requires nonnegative window weights of positive mass")
        scaled = window_weights / window_weights.max()
        self.omega_s = scaled / scaled.sum()

    def _weights(self, error: Tensor) -> Tensor:
        if error.shape[0] != self.omega_s.numel():
            raise ValueError("The scoring windows must match the projection support")
        return self.omega_s.to(error).reshape(-1, *([1] * (error.ndim - 1)))

    def __call__(self, error: Tensor) -> tuple[Tensor, Tensor]:
        slide = (self._weights(error) * error).sum(dim=0, keepdim=True).expand_as(error)
        return slide, error - slide

    def squared_norm(self, error: Tensor) -> Tensor:
        return (self._weights(error) * error.square()).sum()

