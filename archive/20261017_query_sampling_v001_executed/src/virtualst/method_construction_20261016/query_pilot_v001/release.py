"""Standard-library-only prospective actual-run release and single-use lease.

This module hashes bytes and parses configuration/source text. It never imports
numerical libraries, decompresses counts, or decodes cached arrays. A fixture
root is an explicit separate on-disk test boundary, not a change of execution
kind or permission to label actual inputs as constructed.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
from threading import RLock
from types import MappingProxyType


REPOSITORY = Path(__file__).resolve().parents[4]
WORK_ROOT = REPOSITORY / "work/method_construction_20261016/query_pilot_v001"
SCHEMA = "virtualst.query_pilot.actual_release.v1"
EXECUTION_KIND = "actual_scientific"
SIX_GENE_IDS = ("CXCL9", "CXCL10", "CD3D", "CD3E", "CD8A", "CD8B")
ALL_CASE_IDS = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
CASE_SOURCE_GROUPS = MappingProxyType(dict(zip(ALL_CASE_IDS, (
    "HER2ST_2021_A", "HER2ST_2021_B", "HER2ST_2021_C", "HER2ST_2021_D",
    "STNET_HER2ST_BC23567", "STNET_HER2ST_BC23810",
    "STNET_HER2ST_BC23903", "STNET_HER2ST_BC24044"))))
CASE_ROLES = MappingProxyType({case: "unavailable_coverage" if case == "A1"
    else "fitting" if case in ("B1", "C1", "D1") else "adaptive_evaluation"
    for case in ALL_CASE_IDS})
ARMS = ("mean_product", "training_query_constant", "calibration_ridge",
        "additive_image_ridge", "directed_pair_outer_ridge")
FIXED_PROGRAMS = MappingProxyType({"A2": SIX_GENE_IDS[:2], "B4": SIX_GENE_IDS[2:]})
FIXED_QUERY = MappingProxyType({"tile_width": 4, "tile_origin": (0, 0),
    "topology": "internal_directed_Manhattan1_both_orientations",
    "denominator": "fixed_original_edge_count", "unavailable_policy": "retain_unscored"})
FIXED_OPTIONS = MappingProxyType({
    "execution_kind": EXECUTION_KIND, "feature_width": 768, "n_components": 8,
    "tile_width": 4, "tile_origin": (0, 0), "seed": 20261017,
    "mean_l2_lambda": 1., "ridge_lambda": 1., "mean_max_steps": 100,
    "mean_max_halvings": 50, "mean_initial_step_size": 1., "mean_armijo_c": 1e-4,
    "mean_gradient_tolerance": 1e-6, "mean_initialization_floor": 1e-6,
    "pca_rank_rtol": 1e-12, "ridge_rank_rtol": 1e-12, "max_abs_logit": 700.,
    "max_stage_seconds": 300., "max_total_seconds": 1800.,
    "max_rss_bytes": 3*1024**3, "max_output_bytes": 256*1024**2,
    "primary_output_policy": "nonnegative_projection"})
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_NATIVE = re.compile(r"(-?(?:0|[1-9][0-9]*))x(-?(?:0|[1-9][0-9]*))\Z")
_CONFIG_CAP = 4*1024**2
_INPUT_CAP = 16*1024**2
_SOURCE_CAP = 4*1024**2
_LEASE_NAME = "actual_release_lease.json"
_INVOCATION_NAME = "invocation_started.json"
_TOKEN = object()


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _encoded(value):
    return (json.dumps(_plain(value), sort_keys=True, separators=(",", ":"),
                       allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")


def _keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(label + " requires exactly the declared schema keys")


def _text(value, label):
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(c in value for c in "\x00\t\r\n")):
        raise ValueError(label + " requires an exact nonempty trimmed string")
    return value


def _positive_int(value, label, maximum):
    if type(value) is not int or not 0 < value <= maximum:
        raise ValueError(label + " requires a bounded positive integer")
    return value


def _digest(value, label):
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(label + " requires a lowercase SHA-256")
    return value


def _fixed(value, expected, label):
    if isinstance(expected, Mapping):
        _keys(value, expected, label)
        for key, item in expected.items():
            _fixed(value[key], item, label + "." + key)
    elif isinstance(expected, tuple):
        if not isinstance(value, list) or len(value) != len(expected):
            raise ValueError(label + " differs from the fixed pilot")
        for item, wanted in zip(value, expected):
            _fixed(item, wanted, label)
    elif type(expected) is float:
        if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
            raise ValueError(label + " differs from the fixed pilot")
    elif type(value) is not type(expected) or value != expected:
        raise ValueError(label + " differs from the fixed pilot")


def _relative(value, label):
    _text(value, label)
    relative = PurePosixPath(value)
    if ("\\" in value or ":" in value or relative.is_absolute()
            or relative.as_posix() != value
            or any(part in (".", "..") or part.startswith(".") for part in relative.parts)):
        raise ValueError(label + " requires a canonical visible relative POSIX path")
    return relative


def _no_links(path, root):
    """Reject path aliases/reparse points, including before an output exists."""
    root = Path(root)
    path = Path(path)
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("path escapes its declared root") from exc
    current = root
    for part in (None,) + relative.parts:
        if part is not None:
            current = current / part
        if current.exists() or current.is_symlink():
            info = current.lstat()
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & 0x400):
                raise ValueError("symlink/junction/reparse paths are not release inputs")
            if current != path and not stat.S_ISDIR(info.st_mode):
                raise ValueError("release path has an existing non-directory ancestor")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("resolved path escapes its declared root")


def _path(root, value, label):
    relative = _relative(value, label)
    result = Path(root).joinpath(*relative.parts)
    _no_links(result, root)
    return result


def _hash_file(path, expected_bytes, maximum):
    if not path.is_file() or path.stat().st_size != expected_bytes or expected_bytes > maximum:
        raise ValueError("pinned file size/type/cap mismatch: " + str(path))
    digest = sha256()
    consumed = 0
    with path.open("rb") as stream:
        while chunk := stream.read(min(1024**2, maximum - consumed + 1)):
            consumed += len(chunk)
            if consumed > maximum or consumed > expected_bytes:
                raise ValueError("pinned file grew beyond its declared size: " + str(path))
            digest.update(chunk)
    if consumed != expected_bytes or path.stat().st_size != expected_bytes:
        raise ValueError("pinned file changed size while hashing: " + str(path))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FilePin:
    path: Path
    relative_path: str
    bytes: int
    sha256: str
    root: Path
    maximum: int

    def verify(self):
        _no_links(self.path, self.root)
        if _hash_file(self.path, self.bytes, self.maximum) != self.sha256:
            raise ValueError("pinned file SHA-256 mismatch: " + self.relative_path)


def _pin(spec, root, maximum, extras=()):
    _keys(spec, ("path", "bytes", "sha256") + tuple(extras), "file pin")
    path = _path(root, spec["path"], "pinned path")
    size = _positive_int(spec["bytes"], "pinned bytes", maximum)
    digest = _digest(spec["sha256"], "file pin")
    return FilePin(path, spec["path"], size, digest, Path(root), maximum)


def _module_path(module):
    parts = module.split(".")
    base = REPOSITORY / "src"
    file = base.joinpath(*parts).with_suffix(".py")
    package = base.joinpath(*parts) / "__init__.py"
    if file.is_file():
        return file
    if package.is_file():
        return package
    raise ValueError("unresolved local Python import in release closure: " + module)


def required_source_paths():
    """Return the exact static local import closure, including package inits.

    Both CLI entry and verifier seed the graph. Imports inside functions and
    conditional blocks count as dependencies even before numerical import.
    """
    prefix = "virtualst.method_construction_20261016.query_pilot_v001"
    pending = [prefix + ".__main__", prefix + ".release"]
    visited = set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        path = _module_path(module)
        visited.add(module)
        for index in range(1, len(module.split("."))):
            pending.append(".".join(module.split(".")[:index]))
        _no_links(path, REPOSITORY)
        if path.stat().st_size > _SOURCE_CAP:
            raise ValueError("local source exceeds release source-text cap")
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names
                               if alias.name == "virtualst" or alias.name.startswith("virtualst."))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    if node.level > len(parts):
                        raise ValueError("relative import escapes local package")
                    target = ".".join(parts[:len(parts)-node.level+1])
                    if node.module:
                        target += "." + node.module
                else:
                    target = node.module or ""
                if target == "virtualst" or target.startswith("virtualst."):
                    pending.append(target)
                    target_path = _module_path(target)
                    if target_path.name == "__init__.py":
                        for alias in node.names:
                            candidate = target + "." + alias.name
                            base = REPOSITORY / "src" / candidate.replace(".", "/")
                            if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                                pending.append(candidate)
    return tuple(sorted({_module_path(module).relative_to(REPOSITORY).as_posix()
                         for module in visited}))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON configuration key")
        result[key] = value
    return result


def _load_config(path, expected):
    if not path.is_file() or not 0 < path.stat().st_size <= _CONFIG_CAP:
        raise ValueError("configuration must be a bounded existing JSON file")
    with path.open("rb") as stream:
        payload = stream.read(_CONFIG_CAP + 1)
    if len(payload) > _CONFIG_CAP or sha256(payload).hexdigest() != expected:
        raise ValueError("approved configuration SHA-256 mismatch")
    try:
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON number")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid release JSON configuration") from exc
    return value, len(payload)


def _native_ids(value):
    if not isinstance(value, list) or not value or len(value) > 100000:
        raise ValueError("coverage requires bounded nonempty native count-row IDs")
    for item in value:
        _text(item, "native support ID")
        match = _NATIVE.fullmatch(item)
        if match is None or item != f"{int(match[1])}x{int(match[2])}":
            raise ValueError("coverage native IDs require exact integer coordinates")
    if len(value) != len(set(value)):
        raise ValueError("duplicate coverage support ID")


@dataclass(slots=True)
class _LeaseState:
    lock: object
    claimed: bool = False
    started: bool = False
    lease_hash: str | None = None
    invocation_hash: str | None = None
    output_identity: tuple | None = None


def _exclusive_json(path, value):
    payload = _encoded(value)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class VerifiedActualRelease:
    config_path: Path
    config_sha256: str
    input_root: Path
    output_dir: Path
    configuration: Mapping
    cases: Mapping
    options: Mapping
    source_pins: tuple[FilePin, ...]
    input_pins: tuple[FilePin, ...]
    identity: Mapping
    is_fixture: bool
    _config_pin: FilePin
    _nonce: str
    _state: _LeaseState

    def __init__(self, token, **values):
        if token is not _TOKEN:
            raise TypeError("VerifiedActualRelease can only be obtained by verification")
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def invocation_started(self):
        return self._state.started

    def _assert_pins(self):
        self._config_pin.verify()
        for pin in self.source_pins + self.input_pins:
            pin.verify()

    def claim_output(self):
        """Exclusively create the approved fresh output and durable lease."""
        with self._state.lock:
            if self._state.claimed:
                raise RuntimeError("output already claimed; no retry/reuse")
            self._assert_pins()
            _no_links(self.output_dir, self.input_root)
            self.output_dir.mkdir(parents=True, exist_ok=False)
            lease_hash = _exclusive_json(self.output_dir / _LEASE_NAME, {
                "schema": "virtualst.query_pilot.actual_lease.v1", "nonce": self._nonce,
                "release": self.identity, "one_invocation": True, "retry_allowed": False})
            info = self.output_dir.stat()
            self._state.output_identity = (info.st_dev, info.st_ino)
            self._state.lease_hash = lease_hash
            self._state.claimed = True
        return self

    def assert_claimed(self):
        """Rehash configuration, all source/input bytes, lease and start marker."""
        with self._state.lock:
            if not self._state.claimed:
                raise RuntimeError("actual output must be exclusively claimed before numerical execution")
            _no_links(self.output_dir, self.input_root)
            if not self.output_dir.is_dir():
                raise RuntimeError("claimed output directory disappeared")
            info = self.output_dir.stat()
            if (info.st_dev, info.st_ino) != self._state.output_identity:
                raise RuntimeError("claimed output directory identity changed")
            self._assert_pins()
            lease = self.output_dir / _LEASE_NAME
            _no_links(lease, self.input_root)
            if (not lease.is_file() or lease.stat().st_size > _CONFIG_CAP
                    or _hash_file(lease, lease.stat().st_size, _CONFIG_CAP) != self._state.lease_hash):
                raise RuntimeError("actual release lease changed")
            marker = self.output_dir / _INVOCATION_NAME
            if self._state.started:
                _no_links(marker, self.input_root)
                if (not marker.is_file() or marker.stat().st_size > _CONFIG_CAP
                        or _hash_file(marker, marker.stat().st_size, _CONFIG_CAP) != self._state.invocation_hash):
                    raise RuntimeError("actual invocation marker changed; no retry")
            elif marker.exists() or marker.is_symlink():
                raise RuntimeError("invocation marker already exists; no retry")

    def begin_invocation(self):
        """Consume exactly one attempt before importing any numerical adapter."""
        with self._state.lock:
            if self._state.started:
                raise RuntimeError("actual invocation already consumed; no retry")
            self.assert_claimed()
            # Mark consumed before writing: an I/O failure cannot permit retry.
            self._state.started = True
            self._state.invocation_hash = _exclusive_json(self.output_dir / _INVOCATION_NAME, {
                "schema": "virtualst.query_pilot.actual_invocation.v1", "nonce": self._nonce,
                "config_sha256": self.config_sha256, "retry_allowed": False})


def verify_actual_release(config_path, expected_config_sha256, *, fixture_root=None):
    """Verify an explicitly approved exact prospective configuration, without decoding.

    Production roots are fixed to this repository. Tests may explicitly choose
    a distinct existing child of the pilot's ignored work root; all fixture
    inputs/config/output remain inside that child, while source pins bind the
    actual repository source closure. Verification itself claims no output and
    never freezes, launches or retries a scientific run.
    """
    expected = _digest(expected_config_sha256, "approved config")
    repository = REPOSITORY.resolve(strict=True)
    if fixture_root is None:
        root = repository
    else:
        candidate = Path(fixture_root).absolute()
        work = WORK_ROOT.resolve(strict=True)
        _no_links(candidate, work)
        root = candidate.resolve(strict=True)
        if not root.is_dir() or root == work or not root.is_relative_to(work):
            raise ValueError("fixture_root must be a distinct existing child of owned ignored work")
    config = Path(config_path).absolute()
    _no_links(config, root)
    config = config.resolve(strict=True)
    data, size = _load_config(config, expected)
    _keys(data, ("schema", "execution_kind", "cases", "genes", "programs", "query",
                 "arms", "options", "output_dir", "source_pins"), "actual release")
    _fixed(data["schema"], SCHEMA, "schema")
    _fixed(data["execution_kind"], EXECUTION_KIND, "execution_kind")
    for key, wanted in (("genes", SIX_GENE_IDS), ("programs", FIXED_PROGRAMS),
                        ("query", FIXED_QUERY), ("arms", ARMS), ("options", FIXED_OPTIONS)):
        _fixed(data[key], wanted, key)
    output = _path(root, data["output_dir"], "output_dir")
    allowed_output_root = WORK_ROOT.resolve() if fixture_root is None else root
    if output == allowed_output_root or not output.is_relative_to(allowed_output_root):
        raise ValueError("output must be a fresh child of the owned pilot work root")
    if output.exists():
        raise FileExistsError("actual output already exists; no retry/reuse")
    if config == output or config.is_relative_to(output):
        raise ValueError("configuration cannot be inside claimed output")
    if not isinstance(data["source_pins"], list):
        raise ValueError("source_pins must explicitly list every transitive local source")
    sources = tuple(_pin(spec, repository, _SOURCE_CAP) for spec in data["source_pins"])
    source_paths = tuple(pin.relative_path for pin in sources)
    if len(source_paths) != len(set(source_paths)) or set(source_paths) != set(required_source_paths()):
        raise ValueError("source pins must exactly cover local transitive imports and package inits")
    _keys(data["cases"], ALL_CASE_IDS, "cases")
    inputs = []
    for case_id in ALL_CASE_IDS:
        case = data["cases"][case_id]
        _keys(case, ("section", "source_group", "role", "features", "selection", "counts",
                     "coverage", "image_producer_identity"), "case " + case_id)
        for key, wanted in (("section", case_id), ("source_group", CASE_SOURCE_GROUPS[case_id]),
                            ("role", CASE_ROLES[case_id])):
            _fixed(case[key], wanted, case_id + "." + key)
        _text(case["image_producer_identity"], "image_producer_identity")
        feature = _pin(case["features"], root, _INPUT_CAP, ("n_support", "width"))
        _positive_int(case["features"]["n_support"], "n_support", 100000)
        _fixed(case["features"]["width"], 768, "feature width")
        selection = _pin(case["selection"], root, _INPUT_CAP)
        inputs.extend((feature, selection))
        _keys(case["coverage"], ("support_ids", "gene_ids"), "coverage")
        _native_ids(case["coverage"]["support_ids"])
        genes = tuple(gene for gene in SIX_GENE_IDS if not (case_id == "A1" and gene == "CD3E"))
        _fixed(case["coverage"]["gene_ids"], genes, case_id + ".coverage.gene_ids")
        if case_id == "A1":
            if case["counts"] is not None:
                raise ValueError("A1 remains unavailable and must have no count-file provider")
        else:
            count = _pin(case["counts"], root, _INPUT_CAP,
                         ("header_columns", "ordered_gene_ids_sha256"))
            columns = _positive_int(case["counts"]["header_columns"], "header_columns", 100000)
            if columns < len(SIX_GENE_IDS):
                raise ValueError("declared count header cannot omit required genes")
            _digest(case["counts"]["ordered_gene_ids_sha256"], "ordered gene header")
            inputs.append(count)
    input_paths = tuple(pin.path for pin in inputs)
    if len(input_paths) != len(set(input_paths)):
        raise ValueError("case input paths must be explicit and distinct across roles")
    source_files = {pin.path for pin in sources}
    if any(path == config or path in source_files or path == output or path.is_relative_to(output)
           for path in input_paths):
        raise ValueError("input/source/config/output paths must not overlap")
    config_pin = FilePin(config, config.relative_to(root).as_posix(), size, expected, root, _CONFIG_CAP)
    for pin in (config_pin,) + sources + tuple(inputs):
        pin.verify()
    frozen = _freeze(data)
    identity = _freeze({"config_path": str(config), "config_sha256": expected,
        "execution_kind": EXECUTION_KIND, "input_root": str(root), "output_dir": str(output),
        "fixture_root": str(root) if fixture_root is not None else None})
    return VerifiedActualRelease(_TOKEN, config_path=config, config_sha256=expected,
        input_root=root, output_dir=output, configuration=frozen, cases=frozen["cases"],
        options=frozen["options"], source_pins=sources, input_pins=tuple(inputs), identity=identity,
        is_fixture=fixture_root is not None, _config_pin=config_pin, _nonce=secrets.token_hex(32),
        _state=_LeaseState(RLock()))
