"""Steady extracellular fields from H-derived production and recipient capacity."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TissueNeighbors:
    """Four face-sharing neighbors with symmetric edge weights and closed boundaries."""
    def __init__(self, conductivity, scale):
        self.horizontal = scale * torch.minimum(conductivity[:, :-1], conductivity[:, 1:])
        self.vertical = scale * torch.minimum(conductivity[:-1], conductivity[1:])
        self.degree = (F.pad(self.horizontal, (1, 0)) + F.pad(self.horizontal, (0, 1))
                       + F.pad(self.vertical, (0, 0, 1, 0)) + F.pad(self.vertical, (0, 0, 0, 1)))

    def incoming(self, field):
        return (F.pad(self.horizontal * field[..., :-1], (1, 0))
                + F.pad(self.horizontal * field[..., 1:], (0, 1))
                + F.pad(self.vertical * field[..., :-1, :], (0, 0, 1, 0))
                + F.pad(self.vertical * field[..., 1:, :], (0, 0, 0, 1)))


def _local_balance(available: Tensor, linear: Tensor, capacity: Tensor,
                   half_saturation: Tensor | float) -> Tensor:
    """Nonnegative solution of linear*c + capacity*c/(K+c) = available."""
    coefficient = linear * half_saturation + capacity - available
    constant = available * half_saturation
    root = torch.sqrt(coefficient.square() + 4 * linear * constant)
    # Use the rationalized root for nonnegative coefficients. Both evaluated
    # branches have positive denominators, including at zero production.
    positive = coefficient >= 0
    # Match the derivative of the selected rationalized expression at zero.
    stable_coefficient = torch.where(positive, coefficient, -coefficient)
    return torch.where(positive,
                       2 * constant / (root + stable_coefficient),
                       (root - coefficient) / (2 * linear))


def signal_field(source: Tensor, receptor: Tensor, conductivity: Tensor,
                 length_um: Tensor, pixel_size_um: float, steps: int,
                 mechanism: str = "paracrine") -> dict[str, Tensor]:
    """Solve extracellular signal channels on a cell-centered square mesh.

    Source and receptor capacity are [channels,H,W], nonnegative and zero
    outside tissue. In shared_receptor mode receptor has shape [1,H,W].
    Conductivity is [H,W] in [0,1], zero across barriers.
    Each channel's clearance and half-saturation set its time and concentration
    units. length_um is sqrt(diffusivity/clearance) in micrometres.
    """
    if steps < 1 or pixel_size_um <= 0:
        raise ValueError("Signal solve requires positive step count and pixel spacing")
    if mechanism not in {"paracrine", "shared_receptor", "local_receptor", "diffusion_readout"}:
        raise ValueError("Unknown signal mechanism")
    shared = mechanism == "shared_receptor"
    if shared and receptor.size(0) != 1:
        raise ValueError("Competitive channels require one shared receptor field")
    scale = (length_um.reshape(-1, 1, 1) / pixel_size_um).square()
    if mechanism == "local_receptor":
        scale = scale * 0
    graph = TissueNeighbors(conductivity, scale)
    sink = torch.zeros_like(receptor) if mechanism == "diffusion_readout" else receptor
    field = torch.zeros_like(source)
    # Starting at zero gives a monotone lower solution even on disconnected
    # grids. Signal never traverses an absent edge during finite iteration.
    for _ in range(1 if mechanism == "local_receptor" else steps):
        half_saturation = 1 + (field.sum(0, keepdim=True) - field) if shared else 1.
        field = _local_balance(source + graph.incoming(field), 1 + graph.degree, sink, half_saturation)
    denominator = 1 + (field.sum(0, keepdim=True) if shared else field)
    occupancy = receptor * (field / denominator)
    uptake = sink * (field / denominator)
    residual = source + graph.incoming(field) - (1 + graph.degree) * field - uptake
    # At an extremum of the error the graph Laplacian and monotone uptake
    # reinforce the unit clearance term. Thus max|error| <= max|residual|.
    # Shared-site uptake has nonpositive off-diagonal derivatives and
    # nonnegative column sums. Unit clearance bounds the joint inverse in L1.
    joint_error_bound = residual.abs().sum()
    bound = (joint_error_bound.expand(field.shape[0]) if shared else
             residual.abs().amax(dim=(-2,-1)))
    return {"signal_concentration": field, "signal_response": occupancy,
            "signal_uptake": uptake, "signal_source": source, "signal_receptor": receptor,
            "signal_concentration_error_bound": bound,
            "signal_concentration_l1_error_bound": joint_error_bound}


def _neighborhood_context(local, gate, graph, steps):
    context = local
    for _ in range(steps):
        mixed = (local + graph.incoming(context)) / (1 + graph.degree)
        context = torch.lerp(local, mixed, gate)
    return context


def receptor_history(source_phases, terminal_source, baseline, conductivity, length_um,
                     pixel_size_um, steps, mechanism, history, duration,
                     memory_rate, receptor_rate, feedback_gain):
    """Advance receptor capacity and delayed occupancy in the registered tissue frame.

    source_phases contains midpoint secretion on equal intervals. terminal_source
    is a separate endpoint readout. Rates and duration use the RNA history clock.
    """
    if history not in {"fixed", "readout_only", "feedback"}:
        raise ValueError("Unknown receptor history mode")
    shared = mechanism == "shared_receptor"
    feature_graph = (TissueNeighbors(conductivity, (length_um.reshape(-1,1,1)/pixel_size_um).square())
                     if mechanism == "graph_context" else None)
    dt = duration / len(source_phases)
    memory = torch.zeros_like(baseline)
    capacity = baseline
    phase_responses, residual_bounds = [], []

    def solve(source, surface):
        sink_capacity = surface if history == "feedback" else baseline
        if feature_graph is not None:
            gate = sink_capacity / (1-baseline+sink_capacity)
            return {"neighborhood_context": _neighborhood_context(source, gate, feature_graph, steps)}
        return signal_field(source, sink_capacity, conductivity, length_um,
                            pixel_size_um, steps, mechanism)

    def occupied(solution, surface):
        if feature_graph is not None:
            return solution["neighborhood_context"]
        field = solution["signal_concentration"]
        total = field.sum(0, keepdim=True) if shared else field
        return surface * (field / (1 + total))

    def drive(occupancy):
        if feature_graph is not None:
            return occupancy.square()
        total = occupancy.sum(0, keepdim=True) if shared else occupancy
        return total / (1 + total)

    if history != "fixed":
        def weights(rate):
            rate = torch.as_tensor(rate, dtype=baseline.dtype, device=baseline.device)
            return -torch.expm1(-rate * dt / 2), -torch.expm1(-rate * dt)
        memory_half, memory_full = weights(memory_rate)
        receptor_half, receptor_full = weights(receptor_rate)

    for source in source_phases:
        first = solve(source, capacity)
        if history == "fixed":
            response = occupied(first, capacity)
            middle = first
        else:
            # Exponential midpoint: a provisional half-step predicts the
            # receptor that consumes and responds to the phase's midpoint field.
            start_drive = drive(occupied(first, capacity))
            half_memory = torch.lerp(memory, start_drive, memory_half)
            half_capacity = torch.lerp(capacity, baseline * (feedback_gain * memory).exp(),
                                       receptor_half)
            middle = solve(source, half_capacity) if history == "feedback" else first
            response = occupied(middle, half_capacity)
            memory = torch.lerp(memory, drive(response), memory_full)
            capacity = torch.lerp(capacity, baseline * (feedback_gain * half_memory).exp(),
                                  receptor_full)
        if feature_graph is None:
            residual_bounds.append(torch.maximum(first["signal_concentration_l1_error_bound"],
                                                 middle["signal_concentration_l1_error_bound"]))
        phase_responses.append(response)
    terminal = solve(terminal_source, capacity)
    if feature_graph is not None:
        terminal["context_memory"] = memory
        terminal["phase_neighborhood_context"] = torch.stack(phase_responses)
        return terminal
    terminal["signal_response"] = occupied(terminal, capacity)
    terminal["responsive_receptor"] = capacity
    terminal["receptor_memory"] = memory
    terminal["signal_phase_response"] = torch.stack(phase_responses)
    terminal["signal_phase_solve_l1_bound"] = torch.stack(residual_bounds)
    return terminal


class HistologySignaling(nn.Module):
    """Scalar image features generate signals, receptors and transcription gain."""
    def __init__(self, channels: int, signals: int, programs: int, length_um: float,
                 shared_receptor: bool, history="steady"):
        super().__init__()
        self.source_map = nn.Conv2d(channels, signals, 1)
        self.receptor_map = nn.Conv2d(channels, 1 if shared_receptor else signals, 1)
        self.log_length_ratio = nn.Parameter(torch.zeros(signals))
        self.length_um = length_um
        self.response_weights = nn.Parameter(torch.empty(programs, signals))
        nn.init.normal_(self.response_weights, std=0.1)
        self.history = history
        if history != "steady":
            self.secretion_history = nn.Conv2d(channels, 2 * signals, 1)
            receptor_channels = self.receptor_map.out_channels
            if history != "fixed":
                self.log_memory_rate = nn.Parameter(torch.zeros(receptor_channels, 1, 1))
                self.log_receptor_rate = nn.Parameter(torch.zeros(receptor_channels, 1, 1))
                self.feedback_logit = nn.Parameter(torch.full((receptor_channels, 1, 1), .15))

    def forward(self, features, tissue, conductivity, pixel_size_um, steps, mechanism,
                phases=4, duration=1.):
        source_logits = self.source_map(features)[0]
        receptor = torch.sigmoid(self.receptor_map(features)[0]) * tissue
        length = self.length_um * self.log_length_ratio.exp()
        if self.history != "steady":
            # The two smooth contrasts vanish at terminal time. Secretion in
            # each phase is image-derived and common to all RNA direction paths.
            time = (torch.arange(phases, device=features.device, dtype=features.dtype)+.5) / phases
            time = time[:, None, None, None]
            early, pulse = self.secretion_history(features)[0].tanh().chunk(2)
            logits = source_logits + (1-time) * early + 4*time*(1-time) * pulse
            adapted = self.history != "fixed"
            transform = torch.tanh if mechanism == "graph_context" else F.softplus
            output = receptor_history(transform(logits)*tissue, transform(source_logits)*tissue,
                                      receptor, conductivity*tissue.bool(), length, pixel_size_um,
                                      steps, mechanism, self.history, duration,
                                      self.log_memory_rate.exp() if adapted else None,
                                      self.log_receptor_rate.exp() if adapted else None,
                                      2*self.feedback_logit.tanh() if adapted else None)
            if mechanism == "graph_context":
                phase_response = output["phase_neighborhood_context"]
                response = output["neighborhood_context"]
            else:
                phase_response = output["signal_phase_response"]
                response = output["signal_response"]
            log_gain = torch.einsum("pk,tkhw->tphw",self.response_weights,phase_response)
            output["phase_transcription_gain"] = log_gain.tanh().exp()
        elif mechanism == "graph_context":
            # Same parameter shapes, edge support and iteration budget as the
            # independent receptor model. Feature values may have either sign.
            local = source_logits.tanh() * tissue
            graph = TissueNeighbors(conductivity * tissue.bool(), (length[:,None,None]/pixel_size_um).square())
            context = _neighborhood_context(local, receptor, graph, steps)
            output = {"neighborhood_context": context}
            response = context
        else:
            source = F.softplus(source_logits) * tissue
            output = signal_field(source, receptor, conductivity * tissue.bool(),
                                  length, pixel_size_um, steps, mechanism)
            response = output["signal_response"]
        # Each occupied receptor can activate or repress more than one program.
        # Total birth can change even if the predictor has a single program.
        log_gain = torch.einsum("pk,khw->phw", self.response_weights, response)
        output["transcription_gain"] = torch.exp(log_gain.tanh())
        return output
