"""Native-risk shared-response metric learning with owned training provenance."""
from .contracts import MetricConfig
from .learning import fit_native_metric, joint_metric
from .persistence import (
    MetricFitResult, CheckedMetricDeployment, save_h_only,
    preflight_h_only, load_h_only)

__all__ = ['MetricConfig', 'fit_native_metric', 'joint_metric', 'MetricFitResult',
           'CheckedMetricDeployment', 'save_h_only', 'preflight_h_only', 'load_h_only']
