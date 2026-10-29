"""Selected original counts and pure H geometry; material reads are explicit.

Planning reads metadata/stat only. Count payload access is deferred to a scoped
authorization. Prefix/ancestry loaders reuse cache_io and are injected rather
than reimplemented. No numpy/torch/scientific imports at module import time.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from io import BytesIO, StringIO
from types import MappingProxyType
import csv
import gzip
import hashlib
import json
import math
import re
import statistics

from .observation import ObservationContract
from .study_identity import identity_digest, ordered_ids

F_CASES = ("A1", "B1", "C1", "D1")
H_CASES = ("E1", "F1", "G2", "H1")
OBSERVATION = ObservationContract("HER2ST_AUTHOR_RETAINED_ST_NATIVE_V1",
    "author_retained_native_integer_captured_counts",
    "native_index_author_support_identity_no_physical_kernel_v1")
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


def _inside(root, relative):
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ValueError("repository-relative source path required")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("source missing or outside repository")
    return path


@dataclass(frozen=True)
class SourcePin:
    path: str
    bytes: int
    sha256: str

    def __post_init__(self):
        if not self.path or type(self.bytes) is not int or self.bytes < 1 or not isinstance(self.sha256, str) or re.fullmatch('[0-9a-f]{64}', self.sha256) is None:
            raise ValueError("explicit path/positive bytes/lowercase SHA256 required")


@dataclass(frozen=True)
class CaseInputPlan:
    repository_root: str
    case_id: str
    group_id: str
    source_id: str
    selection: SourcePin
    counts: SourcePin
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    observation_contract: ObservationContract = OBSERVATION
    metadata_sha256: str = ""

    def __post_init__(self):
        ordered_ids(self.native_ids, "native IDs")
        ordered_ids(self.gene_ids, "gene panel")
        if not all(isinstance(v, str) and v for v in (self.case_id, self.group_id, self.source_id, self.repository_root)):
            raise ValueError("explicit case/source/group/root required")
        object.__setattr__(self, "observation_contract", ObservationContract.from_dict(self.observation_contract))

    @property
    def admission_digest(self):
        return identity_digest(asdict(self))


def plan_case_inputs(*, repository_root, interfaces_metadata: str,
                     native_ids: dict[str, tuple[str, ...]], metadata_cap=4_000_000):
    """Bind all F4/H4 sources before fitting; no geometry/count/image payloads.

    Ordered native axes come from existing cache_io PrefixPlan.native_ids.
    Source metadata supplies the inherited G128 panel, group aliases and pins.
    """
    if set(native_ids) != set(F_CASES + H_CASES):
        raise ValueError("complete prospective F4/H4 native axes required")
    path = _inside(repository_root, interfaces_metadata)
    if path.stat().st_size > metadata_cap:
        raise ValueError("interfaces metadata byte cap exceeded")
    with path.open("rb") as stream:
        raw = stream.read(metadata_cap + 1)
    if len(raw) > metadata_cap:
        raise ValueError("interfaces metadata changed beyond cap")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate source metadata key")
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError("nonfinite source metadata value: " + value)
    metadata = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=nonfinite)
    if metadata.get("schema") != "virtualst.local_data_interfaces.v001":
        raise ValueError("unknown selected source metadata schema")
    genes = ordered_ids(tuple(metadata["panel"]["genes"]), "inherited panel")
    if len(genes) != 128:
        raise ValueError("prospective ordered G128 required")
    rows = metadata["cases"]
    if len(rows) != 8 or len({r["source"]["case_id"] for r in rows}) != 8:
        raise ValueError("exact eight unique source records required")
    result = {}
    for row in rows:
        source = row["source"]
        case = source["case_id"]
        if case not in native_ids or len(native_ids[case]) != source["original_selection_rows"]:
            raise ValueError("source native inventory mismatch")
        pins = {kind: SourcePin(**source["files"][kind]) for kind in ("counts", "selection")}
        for pin in pins.values():
            if _inside(repository_root, pin.path).stat().st_size != pin.bytes:
                raise ValueError("source stat differs from frozen metadata")
        result[case] = CaseInputPlan(str(Path(repository_root).resolve()), case,
            source["patient_id"], source["source_id"], pins["selection"], pins["counts"], native_ids[case], genes,
            metadata_sha256=hashlib.sha256(raw).hexdigest())
    return MappingProxyType(result)


def _pinned_bytes(plan, pin, cap):
    if type(cap) is not int or cap < 1 or pin.bytes > cap:
        raise ValueError("source byte cap exceeded before open")
    path = _inside(plan.repository_root, pin.path)
    if path.stat().st_size != pin.bytes:
        raise ValueError("source changed after metadata plan")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    if len(raw) != pin.bytes or hashlib.sha256(raw).hexdigest() != pin.sha256:
        raise ValueError("original source byte/hash mismatch")
    return raw


@dataclass(frozen=True)
class GeometryRecord:
    case_id: str
    native_ids: tuple[str, ...]
    grid_xy: tuple[tuple[int, int], ...]
    pixel_xy: tuple[tuple[float, float], ...]
    edges: tuple[tuple[int, int], ...]
    nominal_pitch_pixels: float
    coordinate_scale: float
    full_domain_id: str
    canonical_C0_id: str
    coordinate_id: str
    receipt_json: str

    def as_scene_geometry(self):
        import torch
        from .evidence import SceneGeometry
        xy = torch.tensor(self.pixel_xy, dtype=torch.float64)
        edges = torch.tensor(self.edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
        return SceneGeometry("native_index", self.native_ids, self.native_ids, xy, xy,
            edges, torch.ones(len(self.edges), dtype=torch.float64), self.full_domain_id,
            self.canonical_C0_id, self.coordinate_id, coordinate_scale=self.coordinate_scale)


def read_native_geometry(plan: CaseInputPlan, *, max_bytes=1_000_000, max_native=1000):
    """Read ONLY authenticated selection TSV. Never opens JPEG or assay.

    Uses original int(float(x/y)) producer IDs/order; nominal scale is existing
    +x/+y lattice-distance median rounded ties-even, as original adapters.py.
    8NN union is symmetric, no self edges, ties by literal native ID. All scene
    rows survive missing RNA. Graph and identity are never subset-recomputed.
    """
    if len(plan.native_ids) > max_native:
        raise ValueError("geometry support cap exceeded")
    raw = _pinned_bytes(plan, plan.selection, max_bytes)
    reader = csv.reader(StringIO(raw.decode("utf-8")), delimiter="\t")
    fields = next(reader, [])
    if len(fields) != len(set(fields)) or not {"x", "y", "pixel_x", "pixel_y"}.issubset(fields):
        raise ValueError("unique original selection grid/pixel columns required")
    indices = [fields.index(k) for k in ("x", "y", "pixel_x", "pixel_y")]
    ids, grid, pixel = [], [], []
    for values in reader:
        if len(values) != len(fields):
            raise ValueError("selection row width mismatch")
        x, y, px, py = (float(values[j]) for j in indices)
        if not all(math.isfinite(v) for v in (x, y, px, py)) or max(abs(x), abs(y), abs(px), abs(py)) > 1e9:
            raise ValueError("finite bounded original selection required")
        g = (int(x), int(y))
        ids.append(f"{g[0]}x{g[1]}")
        grid.append(g)
        pixel.append((px, py))
        if len(ids) > len(plan.native_ids):
            raise ValueError("selection exceeds planned inventory")
    if tuple(ids) != plan.native_ids:
        raise ValueError("selection native IDs/order differ from prefix inventory")
    lookup = {g: i for i, g in enumerate(grid)}
    lengths = []
    for i, (x, y) in enumerate(grid):
        for dx, dy in ((1, 0), (0, 1)):
            j = lookup.get((x + dx, y + dy))
            if j is not None:
                lengths.append(math.dist(pixel[i], pixel[j]))
    if not lengths:
        raise ValueError("no original lattice pairs for nominal pitch")
    pitch = statistics.median(lengths)
    scale = round(pitch)
    if scale < 1:
        raise ValueError("invalid nominal pixel scale")
    edges = set()
    for i, center in enumerate(pixel):
        nearest = sorted((math.dist(center, point), ids[j], j) for j, point in enumerate(pixel) if i != j)[:8]
        for _, _, j in nearest:
            edges.add((min(i, j), max(i, j)))
    edges = tuple(sorted(edges))
    degree = [0] * len(ids)
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    if max(degree) > 64:
        raise ValueError("symmetric 8NN exceeds unchanged degree cap64")
    domain = identity_digest(dict(case_id=plan.case_id, native_ids=ids, selection=asdict(plan.selection)))
    coordinate = identity_digest(dict(domain=domain, pixel_xy=pixel, scale=scale,
        rule="original_positive_xy_neighbor_median_round_ties_even", graph="symmetric_union_pixel_8NN_tie_native_ID", edges=edges))
    receipt = dict(selection=asdict(plan.selection), actual_sha256_verified=True,
        source_kind="native_index", graph="symmetric_union_pixel_8NN_tie_native_ID", edge_weight=1,
        nominal_pitch_pixels=pitch, coordinate_scale=scale, jpeg_reads=0, assay_reads=0,
        physical_capture="UNKNOWN", jpeg_mpp="UNKNOWN", full_scene_rows=len(ids))
    return GeometryRecord(plan.case_id, tuple(ids), tuple(grid), tuple(pixel), edges, pitch, float(scale),
        "native-domain:" + domain, "native-index-identity:" + domain, "native-coordinates:" + coordinate,
        json.dumps(receipt, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class CountReadAuthorization:
    authorization_id: str
    admission_digests: tuple[tuple[str, str], ...]
    phase: str
    max_compressed_bytes: int = 16 * 1024**2
    max_decompressed_bytes: int = 128 * 1024**2
    max_entries: int = 2_000_000
    max_source_rows: int = 100_000

    def __post_init__(self):
        if not self.authorization_id or self.phase not in ("fitting", "sealed_truth") or not self.admission_digests or len(dict(self.admission_digests)) != len(self.admission_digests):
            raise ValueError("explicit unique case/admission/phase authorization required")
        for case, digest in self.admission_digests:
            if not isinstance(case, str) or not case or not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None:
                raise ValueError("explicit case and SHA256 admission digest required")
        for name in ("max_compressed_bytes", "max_decompressed_bytes", "max_entries", "max_source_rows"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("positive finite count read caps required")


@dataclass(frozen=True)
class NativeSupervision:
    counts: object
    observed: object
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    group_id: str
    observation_contract: ObservationContract
    receipt_json: str

    def as_training_scene(self, family, evidence):
        if evidence.geometry.native_ids != self.native_ids:
            raise ValueError("full evidence axis differs from native supervision")
        common = dict(evidence=evidence, counts=self.counts, observed=self.observed,
                      group_id=self.group_id, gene_ids=self.gene_ids, observation_contract=self.observation_contract)
        if family in ("M", "K7"):
            from .native_fit import NativeTrainingScene
            return NativeTrainingScene(**common, native_ids=self.native_ids)
        if family in ("F", "Q"):
            from .function_fit import FunctionTrainingScene
            return FunctionTrainingScene(**common, native_ids=self.native_ids)
        if family == "S":
            if evidence.geometry.source_kind != "microdomain":
                raise ValueError("E0 is not a source measure for Family S")
            from .profile_fit import STrainingScene
            return STrainingScene(**common)
        raise ValueError("unknown learner family")


def _native_integer(token):
    # Exact original data.py semantics, without importing that scientific module.
    if len(token) > 128 or _NUMBER.fullmatch(token) is None:
        raise ValueError("invalid native integer token")
    try:
        value = Decimal(token)
        if not value.is_finite() or value < 0 or value > 2**53 or value != value.to_integral_value():
            raise ValueError("finite nonnegative exactly represented integer required")
        return int(value)
    except InvalidOperation as exc:
        raise ValueError("invalid native integer") from exc


def read_native_counts(plan: CaseInputPlan, authorization: CountReadAuthorization):
    """Deferred selected-column original gzip parser. No JPEG/encoder access.

    All stream bytes authenticate; only exact selected rows/genes parse numeric
    tokens. Stored zeros are observed; absent rows/columns are zero/False. Blank,
    NaN, fractional, negative or duplicate native rows fail rather than impute.
    """
    allowed = F_CASES if authorization.phase == "fitting" else H_CASES
    if plan.case_id not in allowed or dict(authorization.admission_digests).get(plan.case_id) != plan.admission_digest:
        raise ValueError("count case/phase/admission outside authorization")
    n, g = len(plan.native_ids), len(plan.gene_ids)
    if n * g > authorization.max_entries:
        raise ValueError("selected count allocation cap exceeded")
    raw = _pinned_bytes(plan, plan.counts, authorization.max_compressed_bytes)
    counts = [[0] * g for _ in range(n)]
    observed = [[False] * g for _ in range(n)]
    row_lookup = {ident: i for i, ident in enumerate(plan.native_ids)}
    found, all_rows, consumed, parsed = set(), set(), 0, 0
    def line(stream):
        nonlocal consumed
        data = stream.readline(authorization.max_decompressed_bytes - consumed + 1)
        consumed += len(data)
        if consumed > authorization.max_decompressed_bytes:
            raise ValueError("decompressed count byte cap exceeded")
        return None if not data else data.decode("utf-8").rstrip("\r\n")
    try:
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            header = line(stream)
            if header is None:
                raise ValueError("missing native count header")
            columns = header.split("\t")
            stored = ordered_ids(tuple(columns[1:]), "stored gene header")
            col_lookup = {gene: j + 1 for j, gene in enumerate(stored)}
            selected = [(j, col_lookup[gene]) for j, gene in enumerate(plan.gene_ids) if gene in col_lookup]
            while True:
                row = line(stream)
                if row is None:
                    break
                fields = row.split("\t")
                if len(fields) != len(columns) or not fields[0] or fields[0] in all_rows:
                    raise ValueError("count row width/empty/duplicate native ID")
                all_rows.add(fields[0])
                if len(all_rows) > authorization.max_source_rows:
                    raise ValueError("original count row traversal cap exceeded")
                if fields[0] not in row_lookup:
                    continue
                found.add(fields[0])
                i = row_lookup[fields[0]]
                for j, source_col in selected:
                    counts[i][j] = _native_integer(fields[source_col])
                    observed[i][j] = True
                    parsed += 1
    except (OSError, EOFError, UnicodeError) as exc:
        raise ValueError("invalid/truncated/non-UTF8 original count stream") from exc
    import torch
    receipt = dict(authorization_id=authorization.authorization_id, phase=authorization.phase,
        admission_digest=plan.admission_digest, source_pin=asdict(plan.counts), actual_sha256_verified=True,
        compressed_bytes=len(raw), hash_bytes=len(raw), decompressed_bytes=consumed, parsed_selected_entries=parsed,
        missing_native_ids=[ident for ident in plan.native_ids if ident not in found],
        missing_genes=[gene for gene in plan.gene_ids if gene not in col_lookup],
        observed_zero_entries=sum(1 for row, mask in zip(counts, observed) for v, m in zip(row, mask) if m and v == 0),
        zero_storage_missing=True, transformation="none_raw_captured_integer_counts")
    return NativeSupervision(torch.tensor(counts, dtype=torch.float64), torch.tensor(observed, dtype=torch.bool),
        plan.native_ids, plan.gene_ids, plan.group_id, plan.observation_contract,
        json.dumps(receipt, sort_keys=True, allow_nan=False))


class StudyInputs:
    """Cooperative H/RNA boundary with one irreversible truth attempt.

    evidence_loader and tail_loader must be existing cache_io admitted closures.
    seal_verifier must independently verify disk hashes/complete required union;
    callback supplied by saved_scoring, never a boolean supplied by the model.
    This is an orchestration contract, not a hostile-code security sandbox.
    """
    def __init__(self, *, plans, fitting_authorization, truth_authorization,
                 evidence_loader, tail_loader, seal_verifier):
        if set(plans) != set(F_CASES + H_CASES) or fitting_authorization.phase != "fitting" or truth_authorization.phase != "sealed_truth":
            raise ValueError("complete F4/H4 plans and separate phase authorizations required")
        if not all(callable(v) for v in (evidence_loader, tail_loader, seal_verifier)):
            raise ValueError("explicit admitted evidence/tail/seal callbacks required")
        self._plans = MappingProxyType(dict(plans))
        self._fitting_authorization, self._truth_authorization = fitting_authorization, truth_authorization
        self._evidence_loader, self._tail_loader, self._seal_verifier = evidence_loader, tail_loader, seal_verifier
        self._truth_attempted = False
        self._tail_attempted = False
        self._attempt_receipts = []

    @property
    def attempt_receipts(self):
        return tuple(self._attempt_receipts)

    def _read(self, case, authorization):
        try:
            result = read_native_counts(self._plans[case], authorization)
        except Exception as exc:
            self._attempt_receipts.append(json.dumps(dict(case_id=case, phase=authorization.phase,
                status="FAILED", error_type=type(exc).__name__, error=str(exc),
                source_path=self._plans[case].counts.path,
                failed_read_work="UNKNOWN_UNLESS_CALLER_SUPERVISOR_RECORDED",
                admission_digest=self._plans[case].admission_digest), sort_keys=True))
            raise
        self._attempt_receipts.append(result.receipt_json)
        return result

    def evidence(self, case_id):
        plan = self._plans[case_id]
        evidence = self._evidence_loader(case_id)
        evidence.validate()
        if evidence.identity.scene_id != case_id or evidence.geometry.native_ids != plan.native_ids or evidence.geometry.source_kind != "native_index":
            raise ValueError("admitted E0 evidence scene/axis/source mismatch")
        evidence.identity.require_fitting_ancestry(())
        return evidence

    def supervision(self, case_id):
        if case_id not in F_CASES:
            raise ValueError("ordinary supervision is F-only")
        return self._read(case_id, self._fitting_authorization)

    def original_tail(self):
        if self._tail_attempted:
            raise RuntimeError("original ancestry load already attempted")
        self._tail_attempted = True
        return self._tail_loader()

    def release_truth_once(self, seal):
        if self._truth_attempted:
            raise RuntimeError("held truth release already attempted")
        self._seal_verifier(seal)
        self._truth_attempted = True
        return {case: self._read(case, self._truth_authorization) for case in H_CASES}
