"""Invented CPU-only fixtures; no actual data or foundation weights."""
from _field_fixtures import field_fixture
from virtualst.native_response_metric_v001.contracts import MetricConfig
from virtualst.native_response_optimized_v001.contracts import Ledger

LEDGERS = []
DESCENDANT_LEDGER_SNAPSHOTS = []


def new_ledger():
    value = Ledger()
    LEDGERS.append(value)
    return value


def metric_fixture(name, *, model=True):
    x = field_fixture(name, model=model)
    x['metric_config'] = MetricConfig(.1, 536870912, 100000000, 67108864)
    LEDGERS.append(x['ledger'])
    return x
