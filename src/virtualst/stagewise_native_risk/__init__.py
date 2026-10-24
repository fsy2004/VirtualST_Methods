"""Finite fixed-descriptor native-risk learner. Scientific efficacy is unknown."""
from .core import (BaseReference, Config, NativeBatch, FixedFeatures, PositiveExpert,
                   Predictor, FitResult, SelectionResult, initialize_expert,
                   observed_weights, raw_risk, stage_objective_gradient,
                   line_candidate, select_checkpoint, fit_trajectory, fit_grouped)
