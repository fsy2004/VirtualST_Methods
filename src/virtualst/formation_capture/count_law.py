"""Native mean and analytically Poisson-marginalized PGF learning algebra.

No target preprocessing, posterior, Poisson sampling, or model factory lives here.
The finite probe distribution is explicit; probes do not count as patient samples.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Sequence

import torch
from torch import Tensor


FAMILIES = ('singleton', 'within_bin', 'across_bins_same_gene',
            'across_bins_cross_gene', 'full')


@dataclass(frozen=True)
class CountLawSchedule:
    steps: int = 10
    draws: int = 4
    probes: int = 8
    learning_rate: float = .001
    beta: float = 1.
    parameter_l2: float = 0.
    seed: int = 1234
    family_weights: tuple[float, ...] = (1., 1., 1., 1., .1)
    probe_scales: tuple[float, ...] = (.05, .5, 2.)
    scale_probabilities: tuple[float, ...] = (1., 1., 1.)
    v_min: float = .25
    v_max: float = 1.25
    support_power: float = 1.
    max_seconds: float | None = None
    max_probe_entries: int = 1000000

    def __post_init__(self):
        for key in ('steps', 'draws', 'probes', 'max_probe_entries'):
            x = getattr(self, key)
            if isinstance(x, bool) or not isinstance(x, int) or x < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('learning_rate',):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite positive')
        for key in ('beta', 'parameter_l2', 'support_power'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f'{key} must be finite nonnegative')
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or not 0 <= self.seed < 2**63-8:
            raise ValueError('invalid stream seed')
        if len(self.family_weights) != len(FAMILIES):
            raise ValueError('one positive weight per declared probe family required')
        for name in ('family_weights', 'probe_scales', 'scale_probabilities'):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f'{name} must be a nonempty positive finite tuple')
        if len(self.probe_scales) != len(self.scale_probabilities):
            raise ValueError('probe scale probabilities mismatch')
        if not (0 < self.v_min < self.v_max < math.inf):
            raise ValueError('positive open probe-coordinate interval required')
        if self.max_seconds is not None and not (math.isfinite(self.max_seconds) and self.max_seconds > 0):
            raise ValueError('deadline must be finite positive')

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ('family_weights', 'probe_scales', 'scale_probabilities'):
            values[key] = tuple(values[key])
        return cls(**values)


@dataclass(frozen=True)
class ProbeScales:
    gene_ids: tuple[str, ...]
    values: tuple[float, ...]
    fit_scene_ids: tuple[str, ...]
    fit_group_ids: tuple[str, ...]
    definition: str = 'one_plus_equal_observed_group_mean_native_count_per_gene'

    def __post_init__(self):
        if not self.gene_ids or len(self.gene_ids) != len(self.values) or len(set(self.gene_ids)) != len(self.gene_ids):
            raise ValueError('probe gene identity mismatch')
        if not all(math.isfinite(v) and v >= 1 for v in self.values):
            raise ValueError('invalid fitted count-transform scales')
        if not self.fit_scene_ids or len(set(self.fit_scene_ids)) != len(self.fit_scene_ids) or not self.fit_group_ids:
            raise ValueError('explicit unique scale fitting membership required')
        if self.definition != 'one_plus_equal_observed_group_mean_native_count_per_gene':
            raise ValueError('unsupported scale definition')

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ('gene_ids', 'values', 'fit_scene_ids', 'fit_group_ids'):
            values[key] = tuple(values[key])
        return cls(**values)


def fit_probe_scales(scenes: Sequence) -> ProbeScales:
    """Only supplied fitting counts/masks are read. Missing genes are not zeros."""
    if not scenes:
        raise ValueError('empty scale fitting set')
    genes = tuple(scenes[0].query.query.gene_ids)
    totals, numbers, ids = {}, {}, []
    for scene in scenes:
        scene.validate()
        if tuple(scene.query.query.gene_ids) != genes:
            raise ValueError('ordered fitting panel mismatch')
        ids.append(scene.query.query.metadata.scene_id)
        y = scene.counts.detach().to(device='cpu', dtype=torch.float64)
        mask = scene.mask.detach().cpu()
        group = scene.group_id
        if group not in totals:
            totals[group] = torch.zeros(len(genes), dtype=torch.float64)
            numbers[group] = torch.zeros(len(genes), dtype=torch.float64)
        totals[group] += torch.where(mask, y, 0.).sum(0)
        numbers[group] += mask.sum(0)
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate scale fitting scene')
    summed, present = torch.zeros_like(next(iter(totals.values()))), torch.zeros_like(next(iter(totals.values())))
    for group in totals:
        valid = numbers[group] > 0
        summed[valid] += totals[group][valid] / numbers[group][valid]
        present += valid
    if bool((present == 0).any()):
        raise ValueError('each predicted gene needs at least one fitting observation')
    return ProbeScales(genes, tuple((1 + summed / present).tolist()), tuple(ids), tuple(sorted(totals)))


def _rates(a: Tensor, b: Tensor, y: Tensor):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1:] != b.shape[1:] or a.shape[1] != y.numel():
        raise ValueError('rates must be [independent draws, selected native entries]')
    if a.shape[0] < 1 or b.shape[0] < 1 or a.device != b.device or a.dtype != b.dtype or y.device != a.device:
        raise ValueError('branch shape/device/dtype mismatch')
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()) or bool((a < 0).any() or (b < 0).any()):
        raise FloatingPointError('invalid native rates')
    if not bool(torch.isfinite(y).all()) or bool((y < 0).any()) or not bool((y == y.round()).all()):
        raise ValueError('native counts must be nonnegative integers')


def native_mean_score(a: Tensor, b: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
    """Unnormalized native-entry sum; caller supplies original group weight."""
    if mask.dtype != torch.bool or counts.shape != mask.shape or a.shape[1:] != counts.shape or b.shape[1:] != counts.shape:
        raise ValueError('native score dimensions/mask mismatch')
    aa, bb, y = a[:, mask], b[:, mask], counts[mask]
    _rates(aa, bb, y)
    return .5 * ((aa.mean(0) - y) * (bb.mean(0) - y)).sum()


def pgf_score(a: Tensor, b: Tensor, y: Tensor, log_t: Tensor) -> Tensor:
    """Average over probes; caller certifies independent complete latent branches.

    Accepts native-entry vectors only. Both branches retain their full gradients.
    """
    _rates(a, b, y)
    if log_t.ndim != 2 or log_t.shape[1] != y.numel() or log_t.shape[0] < 1:
        raise ValueError('log_t must be [probes,entries]')
    if log_t.device != a.device or log_t.dtype != a.dtype or log_t.requires_grad:
        raise ValueError('fixed probe coordinates must match native rate dtype/device')
    if not bool(torch.isfinite(log_t).all()) or not bool((log_t < 0).all()):
        raise ValueError('finite strictly negative log probes required')
    coefficient = torch.expm1(log_t)
    observed = torch.exp(log_t @ y.to(a.dtype))
    fa = torch.exp(a @ coefficient.T).mean(0)
    fb = torch.exp(b @ coefficient.T).mean(0)
    return ((fa - observed) * (fb - observed)).mean()


def shared_event_pgf_score(a: Tensor, b: Tensor, y: Tensor, log_t: Tensor, union: Tensor) -> Tensor:
    """Score transforms of QY using BASE native events, including overlap.

    A fractional nonnegative Q specifies a weighted-summary Laplace transform.
    A/B are [draws,base entries], Q [summary coordinates,base entries].
    """
    _rates(a, b, y)
    if union.ndim != 2 or union.shape[1] != y.numel() or log_t.ndim != 2 or log_t.shape[1] != union.shape[0]:
        raise ValueError('shared-event transform dimensions mismatch')
    if union.device != a.device or union.dtype != a.dtype or log_t.device != a.device or log_t.dtype != a.dtype:
        raise ValueError('shared-event transform dtype/device mismatch')
    if union.requires_grad or log_t.requires_grad or not bool(torch.isfinite(union).all()) or bool((union < 0).any()):
        raise ValueError('fixed nonnegative finite shared-event operator required')
    if not bool(torch.isfinite(log_t).all()) or not bool((log_t < 0).all()):
        raise ValueError('finite negative summary probes required')
    base_log = log_t @ union
    coefficient = torch.expm1(base_log)
    observed = torch.exp(base_log @ y.to(a.dtype))
    return ((torch.exp(a @ coefficient.T).mean(0) - observed)
            * (torch.exp(b @ coefficient.T).mean(0) - observed)).mean()


class ProbeSampler:
    """Finite observed-mask-only oriented-anchor sampler, O(N) memory.

    Each family selects a uniform eligible anchor then uniform eligible partner.
    Full probes are admitted only within the declared entry cap; exceeding it is
    an explicit preflight failure, never a silent objective change.
    """
    def __init__(self, mask: Tensor, scales: ProbeScales, schedule: CountLawSchedule):
        if mask.ndim != 2 or mask.dtype != torch.bool or mask.shape[1] != len(scales.values) or not bool(mask.any()):
            raise ValueError('invalid observed probe mask')
        self.mask = mask.detach().clone()
        self.coordinates = torch.nonzero(mask, as_tuple=False)
        self.flat = self.coordinates[:, 0] * mask.shape[1] + self.coordinates[:, 1]
        n = self.flat.numel()
        if n > schedule.max_probe_entries:
            raise ValueError('full observed-vector probe exceeds explicit work cap')
        self.scales, self.schedule = scales, schedule
        self.work = {'draw_attempts': 0, 'draw_returns': 0, 'partner_candidate_visits': 0,
                     'probe_coordinates_generated': 0, 'initial_observed_entries': n}
        bins, genes = self.coordinates[:, 0], self.coordinates[:, 1]
        self.anchors = {}
        # O(N*(I+G)) scalar counting rather than materializing an NxN pair matrix.
        bin_n = torch.bincount(bins, minlength=mask.shape[0])
        gene_n = torch.bincount(genes, minlength=mask.shape[1])
        eligible = {
            'singleton': torch.ones(n, dtype=torch.bool, device=mask.device),
            'within_bin': bin_n[bins] > 1,
            'across_bins_same_gene': gene_n[genes] > 1,
            'across_bins_cross_gene': (n - bin_n[bins] - gene_n[genes] + 1) > 0,
            'full': torch.ones(n, dtype=torch.bool, device=mask.device),
        }
        weights = []
        for family, weight in zip(FAMILIES, schedule.family_weights):
            self.anchors[family] = torch.nonzero(eligible[family], as_tuple=False).flatten()
            weights.append(weight if bool(eligible[family].any()) else 0.)
        probability = torch.tensor(weights, dtype=torch.float64, device=mask.device)
        self.probabilities = probability / probability.sum()

    def describe(self):
        return {'family_probabilities': dict(zip(FAMILIES, self.probabilities.cpu().tolist())),
                'eligible_anchor_counts': {k: v.numel() for k, v in self.anchors.items()},
                'observed_entries': self.flat.numel(), 'oriented_pair_law': 'uniform_eligible_anchor_then_uniform_partner',
                'actual_sampler_work': dict(self.work)}

    def draw(self, *, generator: torch.Generator, dtype: torch.dtype):
        self.work['draw_attempts'] += 1
        index = int(torch.multinomial(self.probabilities, 1, generator=generator))
        family = FAMILIES[index]
        if family == 'full':
            selected = torch.arange(self.flat.numel(), device=self.mask.device)
        else:
            candidates = self.anchors[family]
            anchor = candidates[torch.randint(candidates.numel(), (), generator=generator, device=self.mask.device)]
            if family == 'singleton':
                selected = anchor.reshape(1)
            else:
                self.work['partner_candidate_visits'] += self.flat.numel()
                bins, genes = self.coordinates[:, 0], self.coordinates[:, 1]
                if family == 'within_bin':
                    good = (bins == bins[anchor]) & (genes != genes[anchor])
                elif family == 'across_bins_same_gene':
                    good = (bins != bins[anchor]) & (genes == genes[anchor])
                else:
                    good = (bins != bins[anchor]) & (genes != genes[anchor])
                partners = torch.nonzero(good, as_tuple=False).flatten()
                partner = partners[torch.randint(partners.numel(), (), generator=generator, device=self.mask.device)]
                selected = torch.stack((anchor, partner))
        n = selected.numel()
        scale_prob = torch.tensor(self.schedule.scale_probabilities, dtype=dtype, device=self.mask.device)
        component = int(torch.multinomial(scale_prob, 1, generator=generator))
        magnification = self.schedule.probe_scales[component]
        v = torch.rand((1, n), dtype=dtype, device=self.mask.device, generator=generator)
        self.work['probe_coordinates_generated'] += n
        v = self.schedule.v_min + (self.schedule.v_max-self.schedule.v_min)*v
        fitted = torch.tensor(self.scales.values, dtype=dtype, device=self.mask.device)
        log_t = -magnification*v / (fitted[self.coordinates[selected, 1]][None, :] * n**self.schedule.support_power)
        self.work['draw_returns'] += 1
        return self.flat[selected], log_t, family, component

