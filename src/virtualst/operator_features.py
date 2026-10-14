"""Fitting-only full-image dictionary for a direct count operator.

Every standardized encoder coordinate retains a linear local, whole-section
and graph-neighbor path. Fixed random Fourier features add nonlinear image
functions without a learned RNA-derived bottleneck. No genes or counts enter
this module; compute one dictionary for the complete image support and reuse
it for every requested gene subset.
"""
from dataclasses import replace
import math

import torch

from .observation import FeatureScaler


class FullImageDictionary(torch.nn.Module):
    def __init__(self, feature_width, *, fourier_width=64, bandwidth=1.,
                 seed=20261014, dtype=torch.float64):
        super().__init__()
        if isinstance(feature_width, bool) or not isinstance(feature_width, int) or feature_width < 1:
            raise ValueError('positive integer image feature width required')
        if isinstance(fourier_width, bool) or not isinstance(fourier_width, int) or fourier_width < 0:
            raise ValueError('nonnegative integer Fourier width required')
        if isinstance(bandwidth, bool) or not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('finite positive Fourier bandwidth required')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**63-1:
            raise ValueError('nonnegative int64 dictionary seed required')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError('float32 or float64 dictionary dtype required')
        self.feature_width = feature_width
        self.fourier_width = fourier_width
        self.bandwidth = float(bandwidth)
        self.seed = seed
        self.scaler = FeatureScaler(feature_width, dtype=dtype)
        self.fit_case_ids = ()
        generator = torch.Generator(device='cpu').manual_seed(seed)
        omega = torch.randn((3*feature_width, fourier_width), generator=generator, dtype=dtype) / bandwidth
        phase = 2*math.pi*torch.rand((fourier_width,), generator=generator, dtype=dtype)
        if not torch.isfinite(omega).all():
            raise ValueError('Fourier bandwidth outside representable dtype range')
        self.register_buffer('omega', omega)
        self.register_buffer('phase', phase)

    @property
    def output_width(self):
        return 1 + 3*self.feature_width + self.fourier_width

    @property
    def fit_groups(self):
        return self.scaler.fit_groups

    def configuration(self):
        """JSON-safe constructor choices and immutable dictionary conventions.

        Persist numerical buffers with state_dict. Fit ancestry is separate
        metadata: restore it with set_fit_ancestry after loading those buffers.
        """
        return dict(feature_width=self.feature_width, fourier_width=self.fourier_width,
                    bandwidth=self.bandwidth, seed=self.seed,
                    dtype=str(self.scaler.center.dtype).removeprefix('torch.'),
                    context='standardized local, whole-section mean, undirected-neighbor mean',
                    normalization='concatenate three full-width contexts / sqrt(3*feature_width)',
                    isolated_node='self', fourier='sqrt(2/M)*cos(normalized_context @ omega + phase)')

    def set_fit_ancestry(self, groups, case_ids=()):
        """Restore explicit fitting metadata after a no-pickle buffer load."""
        if isinstance(groups, (str, bytes)) or isinstance(case_ids, (str, bytes)):
            raise ValueError('explicit fitting group/case sequences required')
        groups, case_ids = tuple(groups), tuple(case_ids)
        if (not groups or any(not isinstance(x, str) or not x for x in (*groups, *case_ids))
                or len(set(groups)) != len(groups) or len(set(case_ids)) != len(case_ids)):
            raise ValueError('nonempty unique fitting groups and unique case IDs required')
        self.scaler.fit_groups = tuple(sorted(groups))
        self.fit_case_ids = case_ids
        return self

    @torch.no_grad()
    def fit(self, training_images):
        images = tuple(training_images)
        if not images:
            raise ValueError('declared training images required')
        prepared = []
        for image in images:
            image.validate()
            if image.features.shape[1] != self.feature_width:
                raise ValueError('image/dictionary feature width differs')
            prepared.append(replace(image,
                features=image.features.to(self.scaler.center),
                edges=image.edges.to(device=self.scaler.center.device)))
        self.scaler.fit(prepared)
        if not torch.isfinite(self.scaler.center).all() or not torch.isfinite(self.scaler.scale).all():
            self.scaler.fit_groups = ()
            raise FloatingPointError('nonfinite fitting-only image standardization')
        self.fit_case_ids = tuple(image.case_id for image in images)
        return self

    def forward(self, image):
        image.validate()
        if image.features.shape[1] != self.feature_width:
            raise ValueError('image/dictionary feature width differs')
        h = self.scaler(image.features.to(self.scaler.center))
        neighbor = torch.zeros_like(h)
        degree = h.new_zeros((len(h), 1))
        edges = image.edges.to(device=h.device)
        if edges.numel():
            i, j = edges.unbind(1)
            neighbor.index_add_(0, i, h[j])
            neighbor.index_add_(0, j, h[i])
            ones = h.new_ones((len(i), 1))
            degree.index_add_(0, i, ones)
            degree.index_add_(0, j, ones)
        neighbor = torch.where(degree > 0, neighbor / degree.clamp_min(1), h)
        section = h.mean(0, keepdim=True).expand_as(h)
        context = torch.cat((h, section, neighbor), dim=1) / math.sqrt(3*self.feature_width)
        parts = [h.new_ones((len(h), 1)), context]
        if self.fourier_width:
            parts.append(math.sqrt(2/self.fourier_width) * torch.cos(context @ self.omega + self.phase))
        result = torch.cat(parts, dim=1)
        if not torch.isfinite(result).all():
            raise FloatingPointError('nonfinite complete image dictionary')
        return result
