"""Invented RGB/count fixtures; short paths and explicit per-process ledgers."""
from dataclasses import replace
import time
import torch

from _field_fixtures import original
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_field_v001.contracts import FieldSpec, FieldTrainingConfig
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_optimized_v001.contracts import Ledger
from virtualst.native_response_optimized_v001.source import SourceSession
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native, prepare_H, positive_qr
from virtualst.native_response_optimized_v001.model import DirectPredictor

factory = original.factory
LEDGERS = []
DESCENDANT_LEDGER_SNAPSHOTS = []


def new_ledger():
    value = Ledger(); LEDGERS.append(value)
    return value


def tensor_fixture(name, *, model=True, compact=False, config_changes=None, max_array_bytes=None):
    changes = {'morphotypes': 4} if compact else {}
    changes.update(config_changes or {})
    directory, session, stores, config, limits, ledger = original.make_session(name, **changes)
    LEDGERS.append(ledger)
    if compact or max_array_bytes is not None:
        limits = replace(limits, max_array_bytes=81920 if max_array_bytes is None else max_array_bytes)
        session = SourceSession(dict(session.cases), dict(session.assays), limits=limits, ledger=ledger)
    deadline = time.monotonic()+240
    engine = ImageEngine(factory, device='cpu', base_reference=original.BASE, limits=limits, ledger=ledger)
    bank = engine.prepare(session.H_only(), tuple(session.cases), directory/'ib', deadline)
    B, C = ('b0', 'b1', 'b2'), ('c0',)
    spec = FieldSpec(config.panel_size, 2, config.rank, config.morphotypes,
        config.m, max_array_bytes=limits.max_array_bytes)
    field_config = FieldTrainingConfig(1, .01, .01, .1, .01, .1)
    tensor_config = TensorMetricConfig(536870912, 100000000, 67108864)
    result = dict(directory=directory, session=session, stores=stores, config=config,
        limits=limits, ledger=ledger, deadline=deadline, engine=engine, bank=bank,
        B=B, C=C, field_spec=spec, field_config=field_config, tensor_config=tensor_config)
    if model:
        prep = prepare_native(session, bank, B, config=config, limits=limits,
            ledger=ledger, deadline=deadline)
        prepared = {cid:prepare_H(session.case(cid), bank, prep, config=config,
            limits=limits, ledger=ledger, deadline=deadline) for cid in B}
        baseline = DirectPredictor(prep, config, engine).freeze()
        generator = torch.Generator(device='cpu').manual_seed(2301)
        W = positive_qr(torch.randn((spec.gene_count, spec.global_dim),
            dtype=torch.float64, generator=generator))
        S = torch.linspace(.2, -.3, spec.morphotypes, dtype=torch.float64).reshape(-1, 1, 1)
        predictor = FieldResidualPredictor(prep, config, engine, baseline, W, S, .7,
            field_spec=spec, field_config=field_config)
        result.update(prep=prep, prepared=prepared, baseline=baseline, model=predictor)
    return result
