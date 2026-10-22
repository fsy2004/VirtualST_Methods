"""A1 complete native scalar-energy replay with owned H-only provenance."""
from .contracts import EnergyReplayConfig
from .backward import native_backward_replay,capture_scale_tape,preflight_energy_resources
from .learning import fit_native_energy_replay,joint_energy_replay
from .persistence import (EnergyReplayFitResult,CheckedEnergyReplayDeployment,
    save_h_only,preflight_h_only,load_h_only)
__all__=['EnergyReplayConfig','native_backward_replay','capture_scale_tape',
    'preflight_energy_resources','fit_native_energy_replay','joint_energy_replay',
    'EnergyReplayFitResult','CheckedEnergyReplayDeployment','save_h_only',
    'preflight_h_only','load_h_only']
