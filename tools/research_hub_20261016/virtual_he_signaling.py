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
    return torch.where(coefficient >= 0,
                       2 * constant / (root + coefficient.abs()),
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


class HistologySignaling(nn.Module):
    """Scalar image features generate signals, receptors and transcription gain."""
    def __init__(self, channels: int, signals: int, programs: int, length_um: float,
                 shared_receptor: bool):
        super().__init__()
        self.source_map = nn.Conv2d(channels, signals, 1)
        self.receptor_map = nn.Conv2d(channels, 1 if shared_receptor else signals, 1)
        self.log_length_ratio = nn.Parameter(torch.zeros(signals))
        self.length_um = length_um
        self.response_weights = nn.Parameter(torch.empty(programs, signals))
        nn.init.normal_(self.response_weights, std=0.1)

    def forward(self, features, tissue, conductivity, pixel_size_um, steps, mechanism):
        source_logits = self.source_map(features)[0]
        receptor = torch.sigmoid(self.receptor_map(features)[0]) * tissue
        length = self.length_um * self.log_length_ratio.exp()
        if mechanism == "graph_context":
            # Same parameter shapes, edge support and iteration budget as the
            # independent receptor model. Feature values may have either sign.
            local = source_logits.tanh() * tissue
            graph = TissueNeighbors(conductivity * tissue.bool(), (length[:,None,None]/pixel_size_um).square())
            context = local
            for _ in range(steps):
                mixed = (local + graph.incoming(context)) / (1 + graph.degree)
                context = torch.lerp(local, mixed, receptor)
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
