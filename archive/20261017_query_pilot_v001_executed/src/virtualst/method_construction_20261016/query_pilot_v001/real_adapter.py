"""Bounded actual-format intake behind the independently verified release.

Importing this module performs no numeric import or file decoding.  The caller
must consume its release invocation before loading H plus the provided catalogue.
Count metadata is fixed in that release; B-D magnitudes remain lazy and E-H
magnitudes additionally require the complete persisted prediction barrier.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import gzip
import json
import math
from pathlib import Path
from types import MappingProxyType


MAX_FILE_BYTES = 16 * 1024**2
MAX_DECOMPRESSED_BYTES = 128 * 1024**2
MAX_ARRAY_BYTES = 32 * 1024**2
MAX_HEADER_BYTES = 1024 * 1024
SUPPORT = "HER2ST_provided_retained_native_catalogue"
_ARMS = ("mean_product", "training_query_constant", "calibration_ridge",
         "additive_image_ridge", "directed_pair_outer_ridge")


def _assert_release(release):
    # This is deliberately before even importing the existing numeric loaders.
    from .release import VerifiedActualRelease

    if not isinstance(release, VerifiedActualRelease):
        raise TypeError("Actual numeric intake requires VerifiedActualRelease")
    release.assert_claimed()
    if release.invocation_started is not True:
        raise PermissionError("Actual numeric intake requires a consumed release invocation")
    if release.options.get("execution_kind") != "actual_scientific":
        raise PermissionError("Actual inputs require the distinct actual_scientific execution kind")


def _input_identity(release, case_id, kind, record):
    return "actual_scientific:" + case_id + ":" + kind + ":" + sha256(
        json.dumps(dict(record), sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")).hexdigest()


def _provenance(release, case_id, record):
    return {"execution_kind": "actual_scientific",
            "approved_config_sha256": release.config_sha256,
            "case_id": case_id,
            "role": record["role"],
            "prediction_input": "H&E plus provided retained catalogue C",
            "provided_catalogue_QC_ancestry": "UNRESOLVED",
            "catalogue_metadata": "prospectively pinned header and count-row IDs",
            "evaluation_status": "repeatedly adaptive; no independent-patient claim"}


def _selection_grid(record, root):
    """Check exact integrality in source selection, beyond cache truncation."""
    from ...cohort import _pinned_bytes

    payload, _ = _pinned_bytes(record["selection"], root, MAX_FILE_BYTES)
    reader = csv.DictReader(StringIO(payload.decode("utf-8")), delimiter="\t")
    if not reader.fieldnames or not {"x", "y"} <= set(reader.fieldnames):
        raise ValueError("Selection requires exact original integer x/y coordinates")
    grid = {}
    expected = record["features"]["n_support"]
    for row in reader:
        try:
            x, y = float(row["x"]), float(row["y"])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError("Selection requires exact original integer x/y coordinates") from error
        if (not math.isfinite(x) or not math.isfinite(y)
                or abs(x) > 10**9 or abs(y) > 10**9
                or x != int(x) or y != int(y)):
            raise ValueError("Selection requires exact original integer x/y coordinates")
        xy = (int(x), int(y))
        ident = f"{xy[0]}x{xy[1]}"
        if ident in grid:
            raise ValueError("Duplicate exact native selection ID")
        grid[ident] = xy
        if len(grid) > expected:
            raise ValueError("Selection exceeds pinned native support allocation")
    if len(grid) != expected:
        raise ValueError("Selection differs from pinned native support count")
    return grid


def _verify_count_metadata(record, root):
    """Bounded ID/header scan; interpret no count token or count array shape.

    Called only inside a permitted count provider.  In particular the held
    files are never opened/decompressed by load_actual_inputs.
    """
    from ...cohort import _pinned_bytes
    from .contract import SIX_GENE_IDS

    spec = record["counts"]
    payload, _ = _pinned_bytes(spec, root, MAX_FILE_BYTES)
    consumed = 0

    def line(stream, *, header=False):
        nonlocal consumed
        limit = min(MAX_DECOMPRESSED_BYTES - consumed,
                    MAX_HEADER_BYTES if header else MAX_DECOMPRESSED_BYTES - consumed)
        raw = stream.readline(limit + 1)
        consumed += len(raw)
        if len(raw) > limit or consumed > MAX_DECOMPRESSED_BYTES:
            raise ValueError("Count metadata stream exceeds byte cap")
        return raw.decode("utf-8").rstrip("\r\n") if raw else None

    try:
        with gzip.GzipFile(fileobj=BytesIO(payload), mode="rb") as stream:
            header = line(stream, header=True)
            if header is None:
                raise ValueError("Missing pinned count header")
            fields = header.split("\t")
            genes = tuple(fields[1:])
            if (len(fields) < 2 or not genes or any(not g for g in genes)
                    or len(genes) != len(set(genes))
                    or len(genes) != spec["header_columns"]):
                raise ValueError("Actual count header differs from pinned metadata")
            digest = sha256(json.dumps(genes, ensure_ascii=False,
                separators=(",", ":")).encode("utf-8")).hexdigest()
            if digest != spec["ordered_gene_ids_sha256"]:
                raise ValueError("Actual ordered count header differs from pinned metadata")
            required = tuple(g for g in SIX_GENE_IDS if g in genes)
            if required != tuple(record["coverage"]["gene_ids"]):
                raise ValueError("Actual six-gene header differs from fixed coverage")
            expected = set(record["coverage"]["support_ids"])
            rows = set()
            while True:
                stored = line(stream)
                if stored is None:
                    break
                # Splitting tokens here checks only width and literal row ID.
                # Numeric strings are neither converted nor selected.
                tokens = stored.split("\t")
                ident = tokens[0]
                if len(tokens) != len(fields) or not ident:
                    raise ValueError("Actual count row width or ID is invalid")
                if ident in rows or ident not in expected:
                    raise ValueError("Actual count-row IDs differ from fixed coverage")
                rows.add(ident)
                if len(rows) > len(expected):
                    raise ValueError("Count-row metadata exceeds fixed allocation")
            if rows != expected:
                raise ValueError("Actual count-row IDs differ from fixed coverage")
    except (OSError, EOFError, UnicodeError) as error:
        raise ValueError("Invalid pinned count metadata gzip stream") from error


class _FitCountProvider:
    def __init__(self, release, coverage):
        self._release, self._coverage = release, coverage
        self._attempted = set()

    def _read(self, case_id):
        from ...cohort import _path
        from ...data import load_her2st_counts
        from .contract import SixGeneCounts, NATIVE_ASSAY

        release = self._release
        record = release.cases[case_id]
        _verify_count_metadata(record, release.input_root)
        path, _ = _path(release.input_root, record["counts"]["path"])
        meta = self._coverage[case_id]
        observed = load_her2st_counts(path, support_ids=meta.support_ids,
            gene_ids=meta.gene_ids, expected_sha256=record["counts"]["sha256"],
            assay=NATIVE_ASSAY, support=SUPPORT, source=meta.input_identity,
            max_compressed_bytes=MAX_FILE_BYTES,
            max_decompressed_bytes=MAX_DECOMPRESSED_BYTES)
        result = SixGeneCounts(case_id, record["source_group"], observed.support_ids,
            observed.gene_ids, observed.counts.detach().cpu().numpy(),
            observed.observed.detach().cpu().numpy(), meta.input_identity,
            dict(meta.provenance))
        # Recheck release and pins before returning values to any consumer.
        _assert_release(release)
        return result

    def __call__(self, case_id):
        _assert_release(self._release)
        from .contract import FIT_CASE_IDS

        if case_id not in FIT_CASE_IDS:
            raise PermissionError("Fitting count provider permits only B1/C1/D1; A1 is never opened")
        if case_id in self._attempted:
            raise PermissionError("Count provider is one invocation per case, including failed attempts")
        self._attempted.add(case_id)
        return self._read(case_id)


class _HeldCountProvider(_FitCountProvider):
    def __init__(self, release, coverage):
        super().__init__(release, coverage)
        self._barrier = None

    def bind_barrier(self, barrier):
        _assert_release(self._release)
        from .barrier import PredictionBarrier, BarrierViolation
        from .contract import ALL_CASE_IDS

        models = ("projection", "common_program_mean", "training_query_constant") + _ARMS[2:]
        fields = tuple("means:" + c for c in ALL_CASE_IDS) + tuple(
            arm + ":" + c for arm in _ARMS for c in ALL_CASE_IDS)
        if not isinstance(barrier, PredictionBarrier):
            raise TypeError("Held actual intake requires a typed PredictionBarrier")
        if (self._barrier is not None
                or barrier.output_root != Path(self._release.output_dir).resolve()
                or set(barrier.required_model_ids) != set(models)
                or set(barrier.required_field_ids) != set(fields)
                or not barrier.sealed):
            raise BarrierViolation("Held actual intake requires its exact sealed six-model/48-field barrier")
        barrier.verify()
        self._barrier = barrier

    def __call__(self, case_id):
        _assert_release(self._release)
        from .barrier import BarrierViolation
        from .contract import EVAL_CASE_IDS

        if case_id not in EVAL_CASE_IDS:
            raise PermissionError("Held count provider permits only E1/F1/G2/H1; A1 is never opened")
        if self._barrier is None:
            raise BarrierViolation("Held numeric intake is denied before persisted barrier binding")
        self._barrier.verify()
        if case_id in self._attempted:
            raise PermissionError("Count provider is one invocation per case, including failed attempts")
        self._attempted.add(case_id)
        result = self._read(case_id)
        self._barrier.verify()
        return result


@dataclass(frozen=True)
class ActualInputs:
    images: object
    coverage: object
    fit_count_provider: object
    held_count_provider: object


def load_actual_inputs(release):
    """Load all eight legal H+C cases, leaving every count magnitude lazy."""
    _assert_release(release)
    import numpy as np
    from ...cohort import load_cached_image
    from .contract import ALL_CASE_IDS, PilotImageCase, CountCoverage, NATIVE_ASSAY

    images, coverage = {}, {}
    for case_id in ALL_CASE_IDS:
        _assert_release(release)
        record = release.cases[case_id]
        native = _selection_grid(record, release.input_root)
        cached = load_cached_image(record, release.input_root,
            assay=NATIVE_ASSAY, support=SUPPORT, max_bytes=MAX_FILE_BYTES,
            max_uncompressed_bytes=64 * 1024**2, max_array_bytes=MAX_ARRAY_BYTES,
            max_header_bytes=16384, graph_radius=1.)
        grid = np.asarray([native[ident] for ident in cached.support_ids], dtype=np.int64)
        provenance = _provenance(release, case_id, record)
        images[case_id] = PilotImageCase(case_id, record["source_group"],
            cached.support_ids, grid, cached.features.detach().cpu().numpy(),
            _input_identity(release, case_id, "H+C", {
                "features": dict(record["features"]), "selection": dict(record["selection"])}),
            record["image_producer_identity"], provenance)
        # CountCoverage never touches or decompresses the raw count source.
        coverage[case_id] = CountCoverage(case_id, record["source_group"],
            tuple(record["coverage"]["support_ids"]), tuple(record["coverage"]["gene_ids"]),
            _input_identity(release, case_id, "counts", {
                "counts": None if record["counts"] is None else dict(record["counts"]),
                "coverage": {k: list(v) for k, v in record["coverage"].items()}}), provenance)
    _assert_release(release)
    images, coverage = MappingProxyType(images), MappingProxyType(coverage)
    return ActualInputs(images, coverage, _FitCountProvider(release, coverage),
                        _HeldCountProvider(release, coverage))
