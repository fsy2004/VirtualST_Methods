"""H&E -> shared molecular programs -> surviving RNA -> native capture counts.

Construction only; no fitted biological kinetics or demonstrated efficacy.
The finite history is a spatially inferred pseudo-history with fixed unit horizon.
Its rate parameters are relative rates, not identified laboratory half-lives.
All inference inputs are H image, registered tissue/capture masks, physical scale,
and externally fixed capture efficiency. RNA belongs exclusively to fit_counts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tools.research_hub_20261016.virtual_he_morphology import HistologyFields
from tools.research_hub_20261016.virtual_he_signaling import HistologySignaling
from tools.research_hub_20261016.virtual_he_transport import route_program_mass
from tools.research_hub_20261016.virtual_he_territories import route_territory_mass
from tools.research_hub_20261016.virtual_he_gene_kinetics import kinetic_factorization, split_birth_and_rates
from tools.research_hub_20261016.virtual_he_bursts import HistologyPromoters
from tools.research_hub_20261016.virtual_he_capture import CaptureEdgeVariation
from tools.research_hub_20261016.virtual_he_compartments import (
    resident_mobile_step, lifecycle_step, tissue_step, arrival_state_fractions)
from tools.research_hub_20261016.molecular_localization_20261118 import grouped_masked_count_mse


@dataclass(frozen=True)
class VirtualTranscriptomeConfig:
    genes: int
    programs: int = 4
    channels: int = 16
    scales_um: tuple[float, ...] = (2., 6., 16.)
    history_steps: int = 8
    history_horizon: float = 1.
    history_distance_um: float = 12.
    max_offset_um: float = 8.
    history_max_step_pixels: float = .5
    anatomy_cue: bool = False
    default_mode: str = "joint"
    orientation_mode: str = "h_weighted"
    orientation_scope: str = "global"
    kinetics_model: str = "two_pool"
    marginalization: str = "exact"
    laplace_panels: int = 128
    precursor_visibility: float = 0.
    kinetic_classes: int = 1
    regulatory_contexts: int = 2
    transit_speed_um: float | None = None
    signaling: str = "direct"
    signal_channels: int = 2
    signal_length_um: float = 2.
    signal_steps: int = 48
    receptor_history: str = "steady"
    signal_phases: int = 4
    burst_mode: str = "off"
    burst_units_per_territory: int = 1


def exact_birth_death_step(mass: Tensor, birth: Tensor, decay: Tensor,
                          duration: float) -> Tensor:
    """Exact constant-coefficient positive ODE step dM/dt=b-d*M (d>0)."""
    survival = torch.exp(-decay * duration)
    return mass * survival + birth * (-torch.expm1(-decay * duration)) / decay


def _sample(field: Tensor, coordinates: Tensor) -> Tensor:
    """Bilinear field sampling, coordinates [H,W,2] in pixel x/y units."""
    h, w = field.shape[-2:]
    scale = field.new_tensor((w, h))
    grid = 2 * (coordinates + .5) / scale - 1
    return F.grid_sample(field[None], grid[None], mode="bilinear",
                         padding_mode="border", align_corners=False)[0]


class VirtualHETranscriptome(nn.Module):
    """Shared-state program production, lifetime filtering and capacity routing.

    Shared H-state drives birth b, release k, resident decay d_R and mobile
    decay d_M. Positive first-order implicit kinetics solve R'=b-(d_R+k)R, M'=kR-d_M*M.
    Resident R stays at its origin; only mobile M requests transport. Rejected
    mobile mass stays at its own origin and is counted exactly once.

    One GLOBAL orientation variable s in {-1,+1}, with an H-only weight,
    controls every history path and every localization axis in each image.
    Each complete hypothesis undergoes nonlinear shared-capacity competition;
    final fields are averaged afterwards. This is a coherent two-hypothesis
    image/connected-ROI mixture, not integration over independent pixelwise signs.
    Pooled H logits are multiplied by geometric confidence, giving a balanced
    prior as geometry vanishes. orientation_mode="symmetric" fixes weights at 1/2.
    A connected ROI may be one gland; an image containing unrelated orientation
    ambiguities needs multiple ROIs or a richer joint orientation model.
    orientation_scope="territory" instead takes an H-derived partition and
    independent H-weighted signs, with exact local capacity marginalization.
    Each origin keeps its sign throughout its path; other territory signs do not
    rotate a traversing path. Hypothesis fields then contain the marginal mean.

    A finite panel defines modeled RNA; unmodeled transcripts are not inferred.
    Birth, source density and capture scaling are not separately identified by
    counts alone. Capture efficiency is external and never learned here.
    """

    def __init__(self, config: VirtualTranscriptomeConfig):
        super().__init__()
        if min(config.genes, config.programs, config.channels, config.history_steps) < 1:
            raise ValueError("Gene/program/channel counts and history steps must be positive")
        if config.history_horizon <= 0 or config.history_distance_um < 0 or config.max_offset_um < 0:
            raise ValueError("Positive horizon and nonnegative distances are required")
        if not 0 < config.history_max_step_pixels <= .5:
            raise ValueError("history_max_step_pixels must lie in (0,.5]")
        if config.default_mode not in {"local", "history", "localization", "joint"}:
            raise ValueError("Unknown saved default mode")
        if config.orientation_mode not in {"h_weighted", "symmetric"}:
            raise ValueError("orientation_mode must be h_weighted or symmetric")
        if config.orientation_scope not in {"global", "territory"}:
            raise ValueError("orientation_scope must be global or territory")
        if config.kinetics_model not in {"two_pool", "lifecycle"}:
            raise ValueError("kinetics_model must be two_pool or lifecycle")
        if config.marginalization not in {"exact", "laplace"}:
            raise ValueError("marginalization must be exact or laplace")
        if config.laplace_panels < 1:
            raise ValueError("laplace_panels must be positive")
        if not 0 <= config.precursor_visibility <= 1:
            raise ValueError("Fixed precursor assay visibility must be in [0,1]")
        if config.kinetic_classes < 1 or config.regulatory_contexts < 1:
            raise ValueError("Positive kinetic classes and context dimensions required")
        if config.kinetic_classes > 1 and config.kinetics_model != "lifecycle":
            raise ValueError("Gene kinetic classes require lifecycle kinetics")
        if config.transit_speed_um is not None and config.transit_speed_um <= 0:
            raise ValueError("Transit speed must be positive in um per relative history time")
        self.config = config
        if config.burst_mode not in {"off","matched_mean","independent","shared","mixture"}:
            raise ValueError("Unknown promoter coupling")
        if type(config.burst_units_per_territory) is not int or config.burst_units_per_territory < 1:
            raise ValueError("Positive integer number of effective promoter units required")
        if config.burst_mode != "off" and config.marginalization != "laplace":
            raise ValueError("Promoter path integration requires marginalization='laplace'")
        if config.signaling not in {"direct", "local_receptor", "diffusion_readout", "paracrine",
                                    "shared_receptor", "graph_context"}:
            raise ValueError("Unknown transcription signaling mode")
        if config.signaling != "direct" and (config.signal_channels < 1 or config.signal_steps < 1
                                             or config.signal_length_um <= 0):
            raise ValueError("Positive signal channels, iterations and length required")
        if config.receptor_history not in {"steady", "fixed", "readout_only", "feedback"}:
            raise ValueError("Unknown receptor history")
        if config.receptor_history != "steady" and (config.signaling not in
                {"paracrine", "local_receptor", "shared_receptor", "graph_context"} or config.signal_phases < 1):
            raise ValueError("Temporal signaling needs a receptor or graph context and positive phase count")
        if config.receptor_history == "readout_only" and config.signaling == "graph_context":
            raise ValueError("Readout-only adaptation requires separate uptake and occupied receptor states")
        c, p = config.channels, config.programs
        self.histology = HistologyFields(c, scales_um=config.scales_um,
                                        anatomy_cue=config.anatomy_cue)
        self.program_map = nn.Conv2d(c, p, 1)
        self.activity_map = nn.Conv2d(c, 1, 1)
        self.orientation_map = nn.Conv2d(c, 1, 1)
        self.decay_map = nn.Conv2d(p, p, 1)
        self.release_map = nn.Conv2d(p, p, 1)
        self.mobile_decay_map = nn.Conv2d(p, p, 1)
        if config.kinetics_model == "lifecycle":
            self.lifecycle_map = nn.Conv2d(p, 5*p, 1)
        self.capacity_map = nn.Conv2d(c, 1, 1)
        self.offset_logits = nn.Parameter(torch.linspace(-.7, .7, p))
        self.gene_logits = nn.Parameter(torch.randn(p, config.genes) * .02)
        if config.kinetic_classes > 1:
            r,j = config.kinetic_classes, config.regulatory_contexts
            self.gene_class_logits = nn.Parameter(torch.randn(config.genes,r)*.02)
            self.kinetic_rate_logits = nn.Parameter(torch.zeros(8,r))
            with torch.no_grad():
                self.kinetic_rate_logits[1].copy_(torch.linspace(-.2,.2,r))
            self.regulatory_context_map = nn.Conv2d(c,j,1)
            self.class_context_response = nn.Parameter(torch.zeros(8,r,j))
        if config.signaling != "direct":
            self.signaling = HistologySignaling(c, config.signal_channels, p, config.signal_length_um,
                                                shared_receptor=config.signaling == "shared_receptor",
                                                history=config.receptor_history)
        if config.burst_mode != "off":
            self.promoters = HistologyPromoters(c,p)

    def _compartment_pools(self, birth: Tensor, resident_decay: Tensor,
                           mobile_decay: Tensor, release: Tensor, polarity: Tensor,
                           permeability: Tensor, tissue: Tensor, pixel_size_um: float,
                           use_history: bool, lifecycle_rates=None, phase_gains=None,
                           trace_birth_phases=False):
        """Return visible resident/mobile and optional [2,4,P,H,W] lifecycle."""
        cfg = self.config
        # Use the same integration resolution in operation-removal modes.
        steps = max(cfg.history_steps, math.ceil(cfg.history_distance_um /
                    (pixel_size_um * cfg.history_max_step_pixels)))
        phases = len(phase_gains) if phase_gains is not None else (steps if trace_birth_phases else 1)
        steps_per_phase = math.ceil(steps / phases)
        steps = phases * steps_per_phase
        if trace_birth_phases:
            labels = torch.arange(phases,device=birth.device).reshape(-1,1,1,1)
        def advance(pools, values, phase):
            source, dr, dm, k = values[:4]
            if trace_birth_phases:
                source = source * (labels == phase)
            if lifecycle_rates is None:
                r,m = resident_mobile_step(*pools, source, dr, dm, k, cfg.history_horizon / steps)
                return torch.stack((r,m))
            maturation, binding, unbinding, du, db = values[4:]
            return lifecycle_step(pools, source, torch.stack((du,dr,dm,db)),
                                  maturation,k,binding,unbinding,cfg.history_horizon/steps)
        base_values = (birth*tissue, resident_decay, mobile_decay, release)
        values = base_values if lifecycle_rates is None else base_values + tuple(lifecycle_rates)
        if phase_gains is not None:
            # Birth and gain are multiplied on the tissue grid before either
            # is sampled. Interpolating the two factors separately changes RNA.
            phased_birth = base_values[0] * phase_gains.repeat_interleave(cfg.kinetic_classes, dim=1)
        def initial():
            tracer_axis = (phases,) if trace_birth_phases else ()
            return birth.new_zeros((2 if lifecycle_rates is None else 4, *tracer_axis, *birth.shape))
        def readout(pools):
            if lifecycle_rates is None:
                return pools[:,0], pools[:,1], None
            return (cfg.precursor_visibility*pools[:,0]+pools[:,1]+pools[:,3],
                    pools[:,2], pools)
        if not use_history:
            pools = initial()
            for index in range(steps):
                local = values if phase_gains is None else (phased_birth[index // steps_per_phase], *values[1:])
                pools = advance(pools, local, index // steps_per_phase)
            return readout(torch.stack((pools,pools)))
        h, w = tissue.shape
        y, x = torch.meshgrid(torch.arange(h, device=birth.device, dtype=birth.dtype),
                              torch.arange(w, device=birth.device, dtype=birth.dtype), indexing="ij")
        origin = torch.stack((x, y), -1)
        # |polarity| and permeability are <=1, so this bounds every step's
        # Euclidean displacement; the tissue supercover also forbids corner leaks.
        step_pixels = cfg.history_distance_um / (steps * pixel_size_um)
        pool_out = []
        static_maps = torch.cat(values if phase_gains is None else values[1:])
        for sign in (-1., 1.):
            position = origin
            coefficients = []
            for index in range(steps):
                velocity = (_sample(polarity, position)
                            * _sample(permeability[None], position)).permute(1, 2, 0)
                proposed = position + sign * step_pixels * velocity
                endpoint = tissue_step(position, proposed, tissue)
                midpoint = (position + endpoint) * .5
                if phase_gains is None:
                    sampled = _sample(static_maps, midpoint).chunk(len(values))
                else:
                    phase = (steps - 1 - index) // steps_per_phase
                    sampled = (_sample(phased_birth[phase], midpoint),
                               *_sample(static_maps, midpoint).chunk(len(values)-1))
                coefficients.append(sampled)
                position = endpoint
            pools = initial()
            for index, coefficients_step in enumerate(reversed(coefficients)):
                pools = advance(pools, coefficients_step, index // steps_per_phase)
            pool_out.append(pools)
        return readout(torch.stack(pool_out))

    def predict(self, image: Tensor, spot_masks: Tensor, pixel_size_um: float,
                tissue: Tensor | None = None, capture_efficiency: float = 1.,
                mode: str | None = None, gene_indices=None,
                tissue_policy: str = "observed", optical_density_threshold: float = .05,
                counts_only: bool = True, territories: Tensor | None = None,
                trace_birth_phases: bool = False, burst_reference: str | None = None,
                physical_shape: Tensor | None = None, pool_readout: bool = False,
                arrival_ages=(), arrival_stages=1):
        """H-only convenience API; masks describe capture geometry, never RNA.

        If tissue is omitted, 'observed' uses the entire image field. The 'od'
        option uses mean optical density > threshold on [0,1] RGB, a declared
        operational stain/background rule. This rule is not cell segmentation.
        An explicit tissue support supersedes the automatic policy.
        trace_birth_phases returns nonnegative counts [phase,spot,gene] from
        the full shared allocation. Phase edges use normalized history time.
        Steady models use one tag per existing integration step.
        pool_readout adds five captured components: common visible resident,
        fixed-drive free and deposited, then burst-drive free and deposited.
        Transit loss has already been removed from the four mobile components.
        burst_reference="matched_mean" compares with the same mean birth and
        capacity. "matched_capacity" reports a diagnostic after matching the
        destination's total accepted supply. Both return signed count contrasts
        and quadrature bounds conditional on the fitted predictor.
        """
        if tissue is None:
            if tissue_policy == "observed":
                tissue = torch.ones(image.shape[:2], dtype=torch.bool, device=image.device)
            elif tissue_policy == "od":
                tissue = -image.clamp_min(torch.finfo(image.dtype).eps).log().mean(-1) > optical_density_threshold
            else:
                raise ValueError("tissue_policy must be observed or od")
        return self(image, tissue, spot_masks, pixel_size_um, capture_efficiency,
                    mode=mode, gene_indices=gene_indices, counts_only=counts_only, territories=territories,
                    trace_birth_phases=trace_birth_phases, burst_reference=burst_reference,
                    physical_shape=physical_shape,pool_readout=pool_readout,
                    arrival_ages=arrival_ages,arrival_stages=arrival_stages)

    def forward(self, image: Tensor, tissue: Tensor, spot_masks: Tensor,
                pixel_size_um: float, capture_efficiency: float = 1.,
                mode: str | None = None, gene_indices=None,
                counts_only: bool = False, territories: Tensor | None = None,
                trace_birth_phases: bool = False, burst_reference: str | None = None,
                physical_shape: Tensor | None = None, pool_readout: bool = False,
                arrival_ages=(), arrival_stages=1) -> dict[str, Tensor]:
        """Predict native counts; query masks/genes never alter molecular context.

        Modes share weights: local; history; localization; joint. These are
        operation removals, not separately fitted performance comparisons.
        Mask entries are fractional physical pixel coverage; no row normalization.
        Overlapping query windows provide marginal expectations, not independent
        training observations. Capture efficiency is a fixed scalar in (0,1].
        spot_masks also accepts a registered sparse CaptureProjector. With
        counts_only=True, capture projects P-program fields before gene mixing
        and no HWG gene tensor is allocated; this is the training default.
        """
        mode = self.config.default_mode if mode is None else mode
        if arrival_ages and (not pool_readout or self.config.kinetics_model!="lifecycle"):
            raise ValueError("Destination binding requires lifecycle kinetics and pool readout")
        if mode not in {"local", "history", "localization", "joint"}:
            raise ValueError("mode must be local, history, localization or joint")
        if pixel_size_um <= 0 or not 0 < capture_efficiency <= 1:
            raise ValueError("Positive pixel size and capture efficiency in (0,1] required")
        param = self.gene_logits
        image = image.to(device=param.device, dtype=param.dtype)
        tissue = tissue.to(device=param.device, dtype=param.dtype)
        dense_capture = isinstance(spot_masks, Tensor)
        if dense_capture:
            spot_masks = spot_masks.to(device=param.device, dtype=param.dtype)
            capture_shape = spot_masks.shape[1:]
        else:
            capture_shape = spot_masks.grid.shape
            if spot_masks.grid.pixel_size_um != pixel_size_um:
                raise ValueError("Capture grid and H image must use the same physical pixel size")
        if image.shape != (*tissue.shape, 3) or capture_shape != tissue.shape:
            raise ValueError("Registered HWC RGB, HW tissue and capture grid required")
        fields = self.histology(image, tissue, pixel_size_um)
        features = fields["features"][None]
        state = self.program_map(features).softmax(1)
        confidence = torch.linalg.vector_norm(fields["polarity"], dim=0)
        pooled_logit = (self.orientation_map(features)[0, 0] * confidence * tissue).sum() / tissue.sum().clamp_min(1)
        positive_weight = (pooled_logit.sigmoid() if self.config.orientation_mode == "h_weighted"
                           else pooled_logit.new_tensor(.5))
        orientation_weights = torch.stack((1 - positive_weight, positive_weight))
        mixture_weights = orientation_weights[:, None, None, None]
        birth = (F.softplus(self.activity_map(features)) * state)[0]
        if physical_shape is not None:
            programs = self.config.programs
            shape = torch.as_tensor(physical_shape, device=param.device, dtype=param.dtype)
            if shape.shape != (2 * programs - 1,):
                raise ValueError("Expected P-1 relative source and P relative capacity coefficients")
            # The last program anchors source strength. A common intensity is
            # profiled separately using joint homogeneity of budgets and capacity.
            log_source = torch.cat((shape[:programs-1], shape.new_zeros(1)))
            birth = birth * log_source.exp()[:, None, None]
        signal_outputs = {}
        phase_gains = None
        if self.config.signaling != "direct":
            signal_outputs = self.signaling(features, tissue, fields["permeability"], pixel_size_um,
                                           self.config.signal_steps, self.config.signaling,
                                           self.config.signal_phases, self.config.history_horizon)
            phase_gains = signal_outputs.get("phase_transcription_gain")
            if phase_gains is None:
                birth = birth * signal_outputs["transcription_gain"]
        decay = F.softplus(self.decay_map(state))[0]
        mobile_decay = F.softplus(self.mobile_decay_map(state))[0]
        release = F.softplus(self.release_map(state))[0]
        lifecycle_rates = (F.softplus(self.lifecycle_map(state))[0].chunk(5)
                           if self.config.kinetics_model == "lifecycle" else None)
        composition = self.gene_logits.softmax(-1)
        class_probability, class_fraction, regulatory_context = None, None, None
        if self.config.kinetic_classes > 1:
            class_probability = self.gene_class_logits.softmax(-1)
            class_fraction, composition = kinetic_factorization(composition, class_probability)
            regulatory_context = self.regulatory_context_map(features)[0].tanh()
            modulation = (self.kinetic_rate_logits[:,:,None,None]
                          + torch.einsum("krj,jhw->krhw",self.class_context_response,regulatory_context))
            all_rates = torch.stack((decay,mobile_decay,release,*lifecycle_rates))
            birth, all_rates = split_birth_and_rates(birth,all_rates,class_fraction,modulation)
            decay,mobile_decay,release = all_rates[:3]
            lifecycle_rates = tuple(all_rates[3:])
        bursting = self.config.burst_mode != "off"
        if burst_reference not in {None,"matched_mean","matched_capacity"}:
            raise ValueError("Unknown burst comparison")
        if burst_reference is not None and not bursting:
            raise ValueError("The paired mean-drive comparison requires an active promoter law")
        variation = CaptureEdgeVariation(spot_masks,tissue,tissue.numel()) if burst_reference is not None else None
        resolve_cohorts = trace_birth_phases or bursting
        resident, mobile, lifecycle_pools = self._compartment_pools(
            birth, decay, mobile_decay, release, fields["polarity"],
            fields["permeability"], tissue, pixel_size_um,
            mode in {"history", "joint"}, lifecycle_rates, phase_gains, resolve_cohorts)
        if phase_gains is not None:
            birth = birth * signal_outputs["transcription_gain"].repeat_interleave(self.config.kinetic_classes, dim=0)
        source_units = fields["source_density"] * pixel_size_um**2
        if resolve_cohorts:
            # Give each birth cohort its own tracer channel. The destination
            # acceptance factor is computed once from demand across all labels.
            n_phases, n_channels = mobile.shape[1:3]
            resident = resident.flatten(1,2)
            mobile = mobile.flatten(1,2)
            if lifecycle_pools is not None:
                lifecycle_pools = lifecycle_pools.sum(2)
        resident, mobile = resident * source_units, mobile * source_units
        directional = resident + mobile
        budgets = (mixture_weights * directional).sum(0)
        capacity_density = F.softplus(self.capacity_map(features))[0, 0]
        if physical_shape is not None:
            log_capacity = shape[programs-1] + (shape[programs:, None, None]
                                                * (state[0, :-1] - state[0, -1:])).sum(0)
            capacity_density = capacity_density * log_capacity.exp()
        offsets = (self.config.max_offset_um * self.offset_logits.tanh()).repeat_interleave(self.config.kinetic_classes)
        transit_survival = None
        if self.config.transit_speed_um is not None:
            duration = offsets.abs()[:,None,None] * confidence / self.config.transit_speed_um
            transit_survival = torch.exp(-mobile_decay * duration)
        routing_offsets = offsets.repeat(n_phases) if resolve_cohorts else offsets
        if resolve_cohorts and transit_survival is not None:
            transit_survival = transit_survival.repeat(n_phases,1,1)
        territory_probability = None
        marginal_diagnostics = {}
        promoter = None
        if bursting or self.config.orientation_scope == "territory":
            if territories is None and self.config.orientation_scope == "global":
                territories = torch.zeros_like(tissue,dtype=torch.long)
            if territories is None or territories.shape != tissue.shape:
                raise ValueError("Territory mode requires an H-derived HW integer partition")
            territories = territories.to(device=param.device, dtype=torch.long)
            ids = territories.unique()
            if not torch.equal(ids, torch.arange(len(ids), device=ids.device)):
                raise ValueError("Territory IDs must be contiguous from zero")
        if bursting:
            gains = phase_gains
            if gains is None:
                gain = signal_outputs.get("transcription_gain")
                if gain is None:
                    gain = tissue.new_ones(1,*tissue.shape)
                gains = gain.unsqueeze(0).expand(n_phases,-1,-1,-1)
            promoter = self.promoters(features,tissue,territories,len(ids),gains,
                                      self.config.history_horizon,self.config.burst_mode,
                                      self.config.burst_units_per_territory)
        if self.config.orientation_scope == "territory":
            logits = self.orientation_map(features)[0, 0] * confidence * tissue
            total = logits.new_zeros(len(ids)).scatter_add(0, territories.flatten(), logits.flatten())
            area = logits.new_zeros(len(ids)).scatter_add(0, territories.flatten(), tissue.flatten())
            territory_probability = ((total / area.clamp_min(1)).sigmoid()
                if self.config.orientation_mode == "h_weighted" else total*0 + .5)
            pixel_weight = territory_probability[territories][None]
            budgets = (1-pixel_weight)*directional[0] + pixel_weight*directional[1]
            mean_resident = (1-pixel_weight)*resident[0] + pixel_weight*resident[1]
            if mode in {"localization", "joint"}:
                routed = route_territory_mass(mobile, territories, territory_probability,
                    routing_offsets, fields["polarity"], fields["permeability"],
                    capacity_density, tissue.bool(), pixel_size_um,
                    method=self.config.marginalization, panels=self.config.laplace_panels,
                    diagnostics=marginal_diagnostics, transit_survival=transit_survival,
                    promoter=promoter,kinetic_classes=self.config.kinetic_classes,capture_contrast=variation,
                    reference_kind=burst_reference,pool_readout=pool_readout)
                routed = {key: value + (mean_resident if key in {"field","retained"} else 0)
                          for key, value in routed.items()}
            else:
                routed = dict(field=budgets, retained=budgets, deposited=torch.zeros_like(budgets), lost=torch.zeros_like(budgets))
            # One already-marginalized field, not a single latent hypothesis.
            hypothesis_fields = routed["field"][None]
            orientation_weights = param.new_ones(1)
            mixture_weights = torch.stack((1-pixel_weight, pixel_weight))
        else:
            hypotheses = []
            for index, sign in enumerate((-1., 1.)):
                if mode in {"localization", "joint"}:
                    if promoter is None:
                        transported = route_program_mass(
                            mobile[index], torch.ones_like(mobile[index]), routing_offsets,
                            sign * fields["polarity"], fields["permeability"],
                            capacity_density, tissue.bool(), pixel_size_um, transit_survival=transit_survival)
                        if pool_readout:
                            pools=torch.stack((transported["retained"],transported["deposited"])*2)
                            key="surviving_mobile_fields"
                            marginal_diagnostics[key]=marginal_diagnostics.get(key,0.)+orientation_weights[index]*pools
                    else:
                        diagnostic = {}
                        transported = route_territory_mass(mobile,territories,tissue.new_full((len(ids),),index),
                            routing_offsets,fields["polarity"],fields["permeability"],capacity_density,
                            tissue.bool(),pixel_size_um,panels=self.config.laplace_panels,
                            diagnostics=diagnostic,transit_survival=transit_survival,
                            promoter=promoter,kinetic_classes=self.config.kinetic_classes,capture_contrast=variation,
                            reference_kind=burst_reference,pool_readout=pool_readout)
                        for key,value in diagnostic.items():
                            marginal_diagnostics[key] = marginal_diagnostics.get(key,0.) + orientation_weights[index]*value
                    hypotheses.append({"field": resident[index] + transported["field"],
                                       "retained": resident[index] + transported["retained"],
                                       "deposited": transported["deposited"], "lost": transported["lost"]})
                else:
                    hypotheses.append({"field": directional[index], "retained": directional[index],
                                       "deposited": torch.zeros_like(mobile[index]), "lost": torch.zeros_like(mobile[index])})
            # Nonlinear capacity acts WITHIN each global orientation hypothesis.
            # Averaging molecular budgets before this step is a different predictor.
            routed = {key: (mixture_weights * torch.stack([value[key] for value in hypotheses])).sum(0)
                      for key in ("field", "retained", "deposited", "lost")}
            hypothesis_fields = torch.stack([value["field"] for value in hypotheses])
        if resolve_cohorts:
            tracer_shape = (n_phases,n_channels)
            phase_fields = routed["field"].unflatten(0,tracer_shape)
            phase_loss = routed["lost"].unflatten(0,tracer_shape).sum((-2,-1))
            routed = {key: value.unflatten(0,tracer_shape).sum(0) for key,value in routed.items()}
            budgets = budgets.unflatten(0,tracer_shape).sum(0)
            resident = resident.unflatten(1,tracer_shape).sum(1)
            mobile = mobile.unflatten(1,tracer_shape).sum(1)
            directional = resident+mobile
            hypothesis_fields = hypothesis_fields.unflatten(1,tracer_shape).sum(1)
        fractions = (mixture_weights * mobile).sum(0) / budgets.clamp_min(torch.finfo(param.dtype).tiny)
        # The full panel normalizer and all program capacity competition precede
        # gene selection. A subset is an exact projection of the same predictor.
        if gene_indices is not None:
            indices = torch.as_tensor(gene_indices, dtype=torch.long, device=param.device)
            composition = composition.index_select(1, indices)
        # Project programs before multiplying genes: no HWG expansion in training.
        if dense_capture:
            captured_programs = torch.einsum("shw,kphw->ksp", spot_masks, hypothesis_fields)
        else:
            captured_programs = torch.stack([spot_masks.project(field) for field in hypothesis_fields])
        hypothesis_counts = capture_efficiency * (captured_programs @ composition)
        result = {"counts": (orientation_weights[:, None, None] * hypothesis_counts).sum(0),
                "orientation_weights": orientation_weights, "orientation_logit": pooled_logit,
                "orientation_confidence": confidence,
                "program_field": routed["field"], "birth_budgets": budgets,
                "retained": routed["retained"], "deposited": routed["deposited"],
                "transport_loss": routed["lost"],
                "program_state": state[0], "birth_rate": birth, "decay_rate": decay,
                "directional_budgets": directional,
                "resident_pools": resident, "mobile_pools": mobile,
                "release_rate": release, "mobile_decay_rate": mobile_decay,
                "hypothesis_program_fields": hypothesis_fields,
                "hypothesis_counts": hypothesis_counts,
                "polarity": fields["polarity"], "source_density": fields["source_density"],
                "permeability": fields["permeability"], "fractions": fractions,
                "capacity_density": capacity_density, "offsets_um": offsets,
                "gene_composition": composition}
        if class_probability is not None:
            result["gene_class_probability"] = class_probability
            result["program_class_birth_fraction"] = class_fraction
            result["regulatory_context"] = regulatory_context
            result["kinetic_channel_program"] = torch.arange(self.config.programs, device=param.device).repeat_interleave(self.config.kinetic_classes)
            result["kinetic_channel_class"] = torch.arange(self.config.kinetic_classes, device=param.device).repeat(self.config.programs)
        if burst_reference is not None:
            contrast = marginal_diagnostics.pop("capture_contrast_programs",None)
            if contrast is None:
                native = torch.zeros_like(result["counts"]).expand(3,-1,-1)
            else:
                native = capture_efficiency * (contrast @ composition)
            control_counts = result["counts"]-native[0]
            if burst_reference == "matched_capacity":
                native = native.detach()
                control_counts = control_counts.detach()
            result["burst_contrast_counts"],result["burst_contrast_lower"],result["burst_contrast_upper"] = native.unbind(0)
            result["burst_reference_counts"] = control_counts
        if pool_readout:
            pools = marginal_diagnostics.pop("surviving_mobile_fields",None)
            if pools is None:
                untransported=(mixture_weights*mobile).sum(0)
                pools=torch.stack((untransported,torch.zeros_like(untransported))*2)
            elif resolve_cohorts:
                pools=pools.unflatten(1,tracer_shape).sum(1)
            resident_field=(mixture_weights*resident).sum(0)
            pools=torch.cat((resident_field[None],pools))
            if dense_capture:
                projected=torch.einsum("shw,kphw->ksp",spot_masks,pools)
            else:
                projected=spot_masks.project(pools.flatten(0,1)).unflatten(1,pools.shape[:2]).transpose(0,1)
            result["pool_counts"]=capture_efficiency*(projected@composition)
            if arrival_ages:
                _,binding,unbinding,_,bound_loss=lifecycle_rates
                deposits=pools[[2,4]]  # mean and burst, already surviving transit
                cohorts=[]
                stages_by_age=((arrival_stages,)*len(arrival_ages) if isinstance(arrival_stages,int)
                               else tuple(arrival_stages))
                if len(stages_by_age)!=len(arrival_ages):
                    raise ValueError("Each arrival age needs its declared Erlang stage count")
                for age,stages in zip(arrival_ages,stages_by_age):
                    available=arrival_state_fractions(binding,unbinding,mobile_decay,bound_loss,
                                                     age,stages)
                    labeled=deposits[:,None]*available[None]
                    if dense_capture:
                        collected=torch.einsum("shw,lkphw->lksp",spot_masks,labeled)
                    else:
                        collected=spot_masks.project(labeled.flatten(0,2)).unflatten(1,labeled.shape[:3]).permute(1,2,0,3)
                    cohorts.append(capture_efficiency*(collected@composition))
                result["arrival_counts"]=torch.stack(cohorts)
        result.update(marginal_diagnostics)
        if promoter is not None:
            result["promoter_on_probability"] = promoter.on_probability
            if promoter.mode == "mixture":
                result["promoter_sharing_probability"] = promoter.sharing
        result.update(signal_outputs)
        if trace_birth_phases:
            if dense_capture:
                captured_phases = torch.einsum("shw,tphw->tsp", spot_masks, phase_fields)
            else:
                captured_phases = spot_masks.project(phase_fields.flatten(0,1)).unflatten(1,tracer_shape).transpose(0,1)
            result["birth_phase_counts"] = capture_efficiency * (captured_phases @ composition)
            result["birth_phase_transport_loss"] = phase_loss
            result["birth_phase_edges"] = torch.linspace(0, self.config.history_horizon, n_phases+1,
                                                         device=param.device,dtype=param.dtype)
        if lifecycle_pools is not None:
            result["lifecycle_pools"] = lifecycle_pools * source_units
        if territory_probability is not None:
            result["territory_positive_probability"] = territory_probability
        if not counts_only:
            result["gene_field"] = torch.einsum("phw,pg->hwg", routed["field"], composition)
        return result



def training_objective(model: VirtualHETranscriptome, specimens: list[dict],
                       mode: str | None = None) -> Tensor:
    """Training-only native MSE, pooled entries within equally weighted patients."""
    predictions = [model(s["image"], s["tissue"], s["spot_masks"], s["pixel_size_um"],
                         s.get("capture_efficiency", 1.), mode=mode, counts_only=True,
                         territories=s.get("territories"))["counts"] for s in specimens]
    return grouped_masked_count_mse(predictions, [s["counts"] for s in specimens],
                                    [s["observed_mask"] for s in specimens],
                                    [s["group_id"] for s in specimens])


def fit_counts(model: VirtualHETranscriptome, specimens: list[dict], steps: int = 100,
               learning_rate: float = 1e-3, mode: str | None = None) -> list[float]:
    """Explicit fitting seam; never called by prediction or module import.

    Caller owns donor splits, panel selection and finite resource allocation.
    This function supplies no validation selection or prospective experiment.
    """
    for s in specimens:
        capture = s["spot_masks"]
        coverage = capture.sum(0) if isinstance(capture, Tensor) else capture.coverage()
        if bool((coverage > 1 + 1e-6).any()):
            raise ValueError("Fitting requires disjoint acquired capture masks")
    if mode is not None:
        model.config = replace(model.config, default_mode=mode)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = training_objective(model, specimens, mode)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def save_predictor(model: VirtualHETranscriptome, destination, metadata: dict,
                   mode: str | None = None):
    """Persist weights, default mode, orientation rule, panel and fit ancestry.

    fit_counts records its explicit mode in model.config. For an external fitting
    loop, set config.default_mode before fitting or supply mode here when freezing.
    Reloaded forward/predict calls with no mode override use that saved mode.
    """
    required = {"gene_ids", "pixel_size_um", "stain_convention", "fitting_group_ids"}
    if not required <= metadata.keys() or len(metadata["gene_ids"]) != model.config.genes:
        raise ValueError("Provide ordered saved-panel genes, pixel size, stain and fitting groups")
    saved_config = model.config if mode is None else replace(model.config, default_mode=mode)
    torch.save({"config": asdict(saved_config), "state_dict": model.state_dict(),
                "metadata": metadata}, destination)


def load_predictor(source):
    """Reload predictor without training RNA, source-specific state or optimizer."""
    payload = torch.load(source, map_location="cpu", weights_only=True)
    model = VirtualHETranscriptome(VirtualTranscriptomeConfig(**payload["config"]))
    dtype = next(iter(payload["state_dict"].values())).dtype
    model.to(dtype=dtype).load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["metadata"]
