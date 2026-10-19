"""Shared closed arm identities, finite fitting contract and source provenance."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path

from virtualst.native_joint_operator_v001.contracts import (
    NativeHOnlyBatch, NativeTrainingCase, NativeImageEncoder, FittedPreprocessing,
    JointOperatorConfig, SolverConfig, canonical, identity, checked_sha,
    array_identity, owned_array, clean_metadata, deadline_check,
)
from virtualst.native_relation_v002.training import FitConfig as BaseFitConfig
from virtualst.native_query_v001.encoder import _digest as image_tensor_digest

ARM_IDS = ('jco_query', 'jco_readout', 'joint_regression', 'fixed_extra_read', 'full_F_direct')
REFERENCE_ARMS = ARM_IDS[:3]
NEW_SOURCES = {'__init__.py', 'contracts.py', 'data.py', 'image_views.py',
    'calibration.py', 'fit.py', 'deployment.py', 'evaluation.py', 'resources.py', 'runner.py'}
SCENARIO_RECIPE = 'canonical_wholepatient_patientblock_original_B_v001'
COMPOSITION_RECIPE = 'native_molecular_image_complete_pipeline_v001'
BUNDLE_SCHEMA = 'virtualst.native_paradigm.h_only_bundle.v001'


def checked_ids(values, name, *, empty=False):
    if isinstance(values, (str, bytes)) or type(values) not in (tuple, list):
        raise ValueError('Ordered plain ' + name + ' sequence required')
    values = tuple(values)
    if (not values and not empty or len(set(values)) != len(values)
            or any(type(value) is not str or not value or len(value) > 512 for value in values)):
        raise ValueError('Unique nonempty ' + name + ' IDs required')
    return values


def checked_arm(value):
    if value not in ARM_IDS: raise ValueError('Explicit closed paradigm arm ID required')
    return value


@dataclass(frozen=True)
class ParadigmFitConfig:
    seconds: float
    base_config: BaseFitConfig
    solver_config: SolverConfig = field(default_factory=SolverConfig)
    basis_anchors: int = 1
    finalization_fraction: float = .2
    base_fraction: float = .6

    def __post_init__(self):
        if (type(self.seconds) not in (int, float) or not math.isfinite(self.seconds)
                or self.seconds <= 0 or type(self.base_config) is not BaseFitConfig
                or type(self.solver_config) is not SolverConfig):
            raise ValueError('Explicit positive finite paradigm/base/solver budgets required')
        if type(self.basis_anchors) is not int or not 1 <= self.basis_anchors <= 256:
            raise ValueError('Prospective basis anchor count in [1,256] required')
        for name in ('finalization_fraction', 'base_fraction'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError('Prospective budget fractions in (0,1) required')


@dataclass(frozen=True)
class ArmFitResult:
    """A genuine leaf predictor, truthful work report and fitting-only checkpoint."""
    model: object | None
    report: dict
    checkpoint: object | None = None


def fitting_case_record(case):
    """ID/hash-only original fitting ancestry, never a deployment truth input."""
    if not isinstance(case, NativeTrainingCase):
        raise TypeError('Separate NativeTrainingCase fitting input required')
    case.validate()
    return dict(case_id=case.case_id, patient_id=case.patient_id,
        gene_ids=list(case.gene_ids), support_ids=list(case.image.support_ids),
        counts=array_identity(case.counts.detach().cpu().numpy()),
        observed=array_identity(case.observed.detach().cpu().numpy()),
        image_sha256={name: image_tensor_digest(getattr(case.image, name)) for name in
            ('local_views', 'context_views', 'native_weights', 'token_positions', 'geometry')})


def source_pins():
    """Actual local-import closure, admitted from exactly the TEN new files."""
    package = Path(__file__).absolute().parent
    if {path.name for path in package.glob('*.py')} != NEW_SOURCES:
        raise ValueError('Exact complete ten-file paradigm package required')
    root = package.parents[2]; queue = [package / name for name in sorted(NEW_SOURCES)]; seen = {}
    def enqueue(module):
        if not module or module.split('.')[0] != 'virtualst': return
        parts = module.split('.')
        for length in range(1, len(parts) + 1):
            parent = root.joinpath('src', *parts[:length], '__init__.py')
            if parent.is_file() and parent not in seen: queue.append(parent)
        path = root.joinpath('src', *parts).with_suffix('.py')
        if path.is_file() and path not in seen: queue.append(path)
    while queue:
        path = queue.pop()
        if path in seen: continue
        if path.is_symlink(): raise ValueError('Plain actual source files required')
        raw = path.read_bytes()
        if len(raw) > 16 * 1024**2: raise ValueError('Source byte bound exceeded')
        seen[path] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
        relative = path.relative_to(root / 'src').with_suffix('').parts; parts = relative[:-1]
        for node in ast.walk(ast.parse(raw, filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names: enqueue(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = ('.'.join((*parts[:len(parts) - node.level + 1],
                    *((node.module or '').split('.') if node.module else ())))
                    if node.level else node.module or '')
                enqueue(module)
                for alias in node.names: enqueue(module + '.' + alias.name)
        if len(seen) > 160: raise ValueError('Unexpected unbounded paradigm source closure')
    return {path.relative_to(root).as_posix(): seen[path] for path in sorted(seen)}
