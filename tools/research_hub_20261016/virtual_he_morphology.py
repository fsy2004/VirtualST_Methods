"""Dense H&E-only scalar fields and covariant directional cues.

The physical-scale Gaussian moment bank and pointwise learned maps consume the
whole registered image/tissue context, independently of capture windows. Soft
compartments are latent stain/texture classes, not supervised cell or lumen
segmentations. Source density denotes candidate effective units per square um;
its scale must be identified by the consuming molecular model, not interpreted
as an observed cell count. Evaluate a fixed context before querying capture masks.

Square-grid D4 transformations act on scalar outputs by pixel permutation and
on polarity by the corresponding x,y vector transformation. No coordinate
channels, oriented learned kernels, or vector biases are present. This discrete
covariance does not assert arbitrary-angle interpolation equivariance.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class HistologyFields(nn.Module):
    """Learnable local morphology on unbatched HWC RGB images in [0, 1].

    ``tissue`` is a registered HW Boolean or fractional valid-tissue mask.
    ``pixel_size_um`` is one positive scalar for isotropic physical pixels.
    Inputs are converted to the module's device/dtype without detaching their
    gradients. Kernels are differentiable in pixel spacing within their finite
    support; the integer support radius is selected without a gradient. Calling
    ``.double()`` supplies double-precision geometry and learned maps together.
    """

    def __init__(self, channels: int,
                 scales_um: tuple[float, ...] = (2., 6., 16.),
                 anatomy_cue: bool = False):
        super().__init__()
        if channels < 1 or not scales_um or any(s <= 0 or not math.isfinite(s) for s in scales_um):
            raise ValueError("Positive channels and finite positive scales are required")
        self.channels = channels
        self.scales_um = tuple(float(s) for s in scales_um)
        self.anatomy_cue = anatomy_cue
        self.register_buffer("physical_scales", torch.tensor(self.scales_um))
        hidden = max(16, 2 * channels)
        # Five primitive scalars plus mean/variance/gradient-energy and tissue
        # coverage for each scale. All mixing is pointwise scalar arithmetic.
        self.scalar_map = nn.Sequential(
            nn.Conv2d(5 + 16 * len(scales_um), hidden, 1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 1), nn.SiLU())
        self.compartment_map = nn.Conv2d(hidden, 3, 1)
        self.feature_map = nn.Conv2d(hidden + 3, channels, 1)
        self.source_map = nn.Conv2d(hidden + 3, 1, 1)
        self.permeability_map = nn.Conv2d(hidden + 3, 1, 1)
        self.axis_mix = nn.Conv2d(hidden + 3, 6 * len(scales_um), 1)
        self.axis_softness = nn.Parameter(torch.tensor(-3.))
        with torch.no_grad():
            self.axis_mix.weight.mul_(0.1)
            self.axis_mix.bias.zero_()
            # The brightness gradient is an anatomical cue; its sign can be
            # reversed/combined during learning without choosing a screen axis.
            self.axis_mix.bias[3::6] = 1. / len(scales_um)
        if anatomy_cue:
            # Zero-input has exactly zero contribution. Base parameter shapes
            # and initialization remain identical when this option is enabled.
            self.anatomy_map = nn.Conv2d(3, hidden, 1, bias=False)
            self.anatomy_gain = nn.Parameter(torch.tensor(0.))

    @staticmethod
    def _filter(value: Tensor, kx: Tensor, ky: Tensor) -> Tensor:
        channels = value.shape[1]
        value = F.conv2d(value, kx[None, None, None, :].expand(channels, 1, 1, -1),
                         padding=(0, kx.numel() // 2), groups=channels)
        return F.conv2d(value, ky[None, None, :, None].expand(channels, 1, -1, 1),
                        padding=(ky.numel() // 2, 0), groups=channels)

    def _moments(self, primitive: Tensor, mask: Tensor, spacing: Tensor,
                 scale: Tensor) -> tuple[Tensor, Tensor]:
        height, width = primitive.shape[-2:]
        # Beyond max(H,W)-1 offsets cannot overlap this finite image. The same
        # radius on x/y preserves D4 even for rectangular images.
        radius = min(max(height, width) - 1,
                     max(1, math.ceil(float((3 * scale / spacing).detach()))))
        offset = torch.arange(-radius, radius + 1, device=primitive.device,
                              dtype=primitive.dtype) * spacing
        kernel = torch.exp(-0.5 * (offset / scale).square())
        kernel = kernel / kernel.sum()
        # conv2d performs cross-correlation: positive offsets give +d/dx.
        derivative = kernel * offset / scale.square()
        packed = torch.cat((mask, torch.ones_like(mask), primitive * mask,
                            primitive.square() * mask), dim=1)
        smooth = self._filter(packed, kernel, kernel)
        dx = self._filter(packed[:, :7], derivative, kernel)
        dy = self._filter(packed[:, :7], kernel, derivative)
        eps = torch.finfo(primitive.dtype).eps
        mass, valid = smooth[:, :1], smooth[:, 1:2]
        denominator = mass.clamp_min(eps)
        mean = smooth[:, 2:7] / denominator
        variance = (smooth[:, 7:] / denominator - mean.square()).clamp_min(0)
        gx = (dx[:, 2:] - mean * dx[:, :1]) / denominator
        gy = (dy[:, 2:] - mean * dy[:, :1]) / denominator
        # Normalize tissue coverage by actual image support, so exterior image
        # padding is missing context rather than an invented biological lumen.
        coverage = mass / valid.clamp_min(eps)
        tx = (dx[:, :1] - coverage * dx[:, 1:2]) / valid.clamp_min(eps)
        ty = (dy[:, :1] - coverage * dy[:, 1:2]) / valid.clamp_min(eps)
        gx, gy = gx * scale, gy * scale
        # Squared magnitude is smooth at exact symmetry and D4 invariant.
        scalars = torch.cat((mean, variance, gx.square() + gy.square(), coverage), 1)
        vectors = torch.stack((torch.cat((gx, tx * scale), 1),
                               torch.cat((gy, ty * scale), 1)), dim=2)
        return scalars, vectors

    def forward(self, image: Tensor, tissue: Tensor,
                pixel_size_um: float | Tensor) -> dict[str, Tensor]:
        """Return features CHW, polarity 2HW (x,y), density HW, permeability HW.

        All fields vanish outside tissue. A smooth confidence is built into the
        polarity norm (<1): exact cancellation/symmetry gives zero direction.
        No local threshold selects/discards source candidates: every valid tissue
        pixel can carry source density and learned latent compartment membership.
        """
        if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
            raise ValueError("image must be nonempty HWC RGB")
        if tissue.shape != image.shape[:2]:
            raise ValueError("tissue must match the image HW grid")
        reference = self.physical_scales
        image = image.to(device=reference.device, dtype=reference.dtype)
        mask = tissue.to(device=reference.device, dtype=reference.dtype)[None, None]
        spacing = torch.as_tensor(pixel_size_um, device=reference.device,
                                  dtype=reference.dtype)
        if spacing.numel() != 1 or not bool(torch.isfinite(spacing).all()) or bool((spacing <= 0).any()):
            raise ValueError("pixel_size_um must be a finite positive scalar")
        spacing = spacing.reshape(())
        rgb = image.permute(2, 0, 1)[None]
        # The finite optical-density floor defines black-pixel handling.
        od = -torch.log(rgb.clamp_min(1e-4))
        brightness = rgb.mean(1, keepdim=True)
        chroma = (rgb - brightness).square().mean(1, keepdim=True)
        primitive = torch.cat((od, brightness, chroma), 1)
        scalars, vectors = [primitive], []
        for scale in self.physical_scales:
            scalar, vector = self._moments(primitive, mask, spacing, scale)
            scalars.append(scalar)
            vectors.append(vector)
        hidden = self.scalar_map(torch.cat(scalars, 1))
        anatomy = None
        if self.anatomy_cue:
            from tools.research_hub_20261016.virtual_he_anatomy import enclosed_cavity_cue
            anatomy = enclosed_cavity_cue(image, mask[0, 0], spacing,
                                          range_um=self.scales_um[-1])
            anatomy_scalars = torch.stack((anatomy["cavity_mask"].to(image.dtype),
                anatomy["proximity"],
                torch.tanh(anatomy["signed_distance_um"] / self.physical_scales[-1])
                * anatomy["proximity"]))[None]
            hidden = hidden + self.anatomy_map(anatomy_scalars)
        compartments = self.compartment_map(hidden).softmax(1)
        context = torch.cat((hidden, compartments), 1)
        coefficients = self.axis_mix(context).tanh()
        vector = (coefficients[:, :, None] * torch.cat(vectors, 1)).sum(1)
        if anatomy is not None:
            vector = vector + F.softplus(self.anatomy_gain) * anatomy["polarity"][None]
        softness = F.softplus(self.axis_softness) + torch.finfo(image.dtype).eps
        polarity = vector / (vector.square().sum(1, keepdim=True) + softness.square()).sqrt()
        return {
            "features": (self.feature_map(context) * mask)[0],
            "polarity": (polarity * mask[:, 0:1])[0],
            "source_density": (F.softplus(self.source_map(context)) * mask
                               / self.physical_scales[0].square())[0, 0],
            "permeability": (self.permeability_map(context).sigmoid() * mask)[0, 0],
        }
