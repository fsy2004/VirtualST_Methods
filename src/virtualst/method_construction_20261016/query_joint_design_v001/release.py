"""Standard-library-only verification of one NEW joint-method invocation.

This new release never approves itself. An independently supplied exact config
SHA, the complete local AST source closure and all 25 operational input byte pins
precede the exclusive output lease and every numerical decoder.
"""
from __future__ import annotations

import ast
from pathlib import Path
import secrets
from threading import RLock
from types import MappingProxyType

from ..query_pilot_v001 import release as _guard
from ..query_sampling_v001.release import VerifiedSamplingRelease

FilePin = _guard.FilePin
_plain = _guard._plain
_freeze = _guard._freeze
REPOSITORY = Path(__file__).resolve().parents[4]
WORK_ROOT = REPOSITORY / "work/method_construction_20261016/query_joint_design_v001"
SCHEMA = "virtualst.query_joint_design.actual_release.v1"
FIXTURE_ROOT = REPOSITORY / "work/research_hub_20261016/joint_adapter_v001"
EXECUTION_KIND = "actual_scientific"
ALL_CASE_IDS = _guard.ALL_CASE_IDS
SIX_GENE_IDS = _guard.SIX_GENE_IDS
CASE_SOURCE_GROUPS = _guard.CASE_SOURCE_GROUPS
CASE_ROLES = _guard.CASE_ROLES
FIXED_PROGRAMS = _guard.FIXED_PROGRAMS
FIXED_QUERY = _guard.FIXED_QUERY
ARMS = ("reference_molecular", "diagonal_joint_molecular", "full_joint_molecular",
        "full_joint_direct", "packet_assisted_own", "padded_assisted_own",
        "packet_molecular", "padded_molecular")
FIXED_ACQUISITION = MappingProxyType({
    "packet_rule": "native4x4-fivecycles-else-greedy-induced-edges-activepad-Bmin4-finalS-rb-v001",
    "padded_srs_rule": "native4x4-srswor-mmin2-activepad-Bmin4-finalS-rb-v001",
    "active_only_padding": True, "support_budget_rule": "min(4,n_active)",
    "conditioned_on": "final_padded_endpoint_set",
    "joint_population_rule": "all-lex-active-Bmin4-nonempty-induced-edge-fixed-uniform-mass-v001",
    "joint_reference_rule": "eta-cover-plus-one-minus-eta-half-packet-half-padded-finalS",
    "joint_estimator": "b0-fixed-pre-RNA-joint-q-over-p"})
FIXED_OPTIONS = MappingProxyType({"execution_kind": EXECUTION_KIND,
    "feature_width": 768, "n_components": 8, "edge_feature_width": 52,
    "direct_feature_width": 363, "tile_width": 4, "tile_origin": (0, 0),
    "m": 2, "endpoint_budget": 4, "helper_lambda": 1., "direct_lambda": 1.,
    "solve_relative_tolerance": 1e-8, "moment_lambda": 1.,
    "eta": .05, "delta": .01, "kappa": 2., "tau": 1e-5,
    "moment_max_steps": 2000, "moment_max_seconds": 60.,
    "moment_gap_relative_tolerance": 1e-6,
    "design_max_steps": 2000, "design_max_seconds": 2.,
    "design_gap_absolute_tolerance": 1e-3,
    "seed": 20261017, "max_stage_seconds": 300., "max_total_seconds": 3000.,
    "max_rss_bytes": 3*1024**3, "max_output_bytes": 256*1024**2,
    "cpu_threads": 1, "primary_output_policy": "raw_unclipped"})


class VerifiedJointRelease(VerifiedSamplingRelease):
    """New marker/schema, inheriting audited pin/stat and immutable lease state.

    The two creation operations use NEW joint receipt schemas; the inherited
    assert_claimed checks the exact resulting hashes and complete input pins.
    """
    __slots__ = ()

    def claim_output(self):
        with self._state.lock:
            if self._state.claimed:
                raise RuntimeError("output already claimed; no retry/reuse")
            self._assert_pins()
            _guard._no_links(self.output_dir, self.input_root)
            self.output_dir.mkdir(parents=True, exist_ok=False)
            digest = _guard._exclusive_json(self.output_dir / _guard._LEASE_NAME, {
                "schema": "virtualst.query_joint_design.actual_lease.v1", "nonce": self._nonce,
                "release": self.identity, "one_invocation": True, "retry_allowed": False})
            info = self.output_dir.stat()
            self._state.output_identity = (info.st_dev, info.st_ino)
            self._state.lease_hash = digest
            self._state.claimed = True
        return self

    def begin_invocation(self):
        with self._state.lock:
            if self._state.started:
                raise RuntimeError("actual invocation already consumed; no retry")
            self.assert_claimed()
            self._state.started = True
            self._state.invocation_hash = _guard._exclusive_json(
                self.output_dir / _guard._INVOCATION_NAME, {
                    "schema": "virtualst.query_joint_design.actual_invocation.v1", "nonce": self._nonce,
                    "config_sha256": self.config_sha256, "retry_allowed": False})


def _module_path(module):
    base = REPOSITORY / "src" / module.replace(".", "/")
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    raise ValueError("unresolved local Python import in release closure: " + module)


def required_source_paths():
    """Exact static local closure, including lazy imports and package inits."""
    prefix = "virtualst.method_construction_20261016.query_joint_design_v001"
    pending, visited = [prefix + ".__main__", prefix + ".release"], set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        path = _module_path(module)
        visited.add(module)
        pending.extend(".".join(module.split(".")[:i])
                       for i in range(1, len(module.split("."))))
        _guard._no_links(path, REPOSITORY)
        if path.stat().st_size > _guard._SOURCE_CAP:
            raise ValueError("local source exceeds release source-text cap")
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(a.name for a in node.names
                               if a.name == "virtualst" or a.name.startswith("virtualst."))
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
                    if _module_path(target).name == "__init__.py":
                        for alias in node.names:
                            base = REPOSITORY / "src" / (target + "." + alias.name).replace(".", "/")
                            if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                                pending.append(target + "." + alias.name)
    return tuple(sorted({_module_path(m).relative_to(REPOSITORY).as_posix() for m in visited}))


def verify_joint_release(config_path, expected_config_sha256, *, fixture_root=None):
    """Hash/parse only; no output claim, array/archive decode or scientific fit."""
    expected = _guard._digest(expected_config_sha256, "approved config")
    repository = REPOSITORY.resolve(strict=True)
    if fixture_root is None:
        root = repository
    else:
        candidate = Path(fixture_root).absolute()
        work = FIXTURE_ROOT.resolve(strict=True)
        _guard._no_links(candidate, work)
        root = candidate.resolve(strict=True)
        if not root.is_dir() or root == work or not root.is_relative_to(work):
            raise ValueError("fixture_root must be a distinct existing child of owned ignored work")
    config = Path(config_path).absolute()
    _guard._no_links(config, root)
    config = config.resolve(strict=True)
    data, size = _guard._load_config(config, expected)
    _guard._keys(data, ("schema", "execution_kind", "cases", "genes", "programs", "query",
        "arms", "options", "acquisition", "projection", "output_dir", "source_pins"), "joint release")
    for key, wanted in (("schema", SCHEMA), ("execution_kind", EXECUTION_KIND),
            ("genes", SIX_GENE_IDS), ("programs", FIXED_PROGRAMS), ("query", FIXED_QUERY),
            ("arms", ARMS), ("options", FIXED_OPTIONS), ("acquisition", FIXED_ACQUISITION)):
        _guard._fixed(data[key], wanted, key)
    output = _guard._path(root, data["output_dir"], "output_dir")
    allowed = WORK_ROOT.resolve() if fixture_root is None else root
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("output must be a fresh child of the owned joint work root")
    if output.exists():
        raise FileExistsError("joint output already exists; no retry/reuse")
    if config == output or config.is_relative_to(output):
        raise ValueError("configuration cannot be inside claimed output")
    if not isinstance(data["source_pins"], list):
        raise ValueError("source_pins must explicitly list every transitive local source")
    sources = tuple(_guard._pin(s, repository, _guard._SOURCE_CAP) for s in data["source_pins"])
    paths = tuple(p.relative_path for p in sources)
    if len(set(paths)) != len(paths) or set(paths) != set(required_source_paths()):
        raise ValueError("source pins must exactly cover local transitive imports and package inits")
    _guard._keys(data["cases"], ALL_CASE_IDS, "cases")
    inputs = []
    for case_id in ALL_CASE_IDS:
        case = data["cases"][case_id]
        _guard._keys(case, ("section", "source_group", "role", "features", "selection", "counts",
            "coverage", "image_producer_identity"), "case " + case_id)
        for key, wanted in (("section", case_id), ("source_group", CASE_SOURCE_GROUPS[case_id]),
                            ("role", CASE_ROLES[case_id])):
            _guard._fixed(case[key], wanted, case_id + "." + key)
        _guard._text(case["image_producer_identity"], "image_producer_identity")
        inputs.append(_guard._pin(case["features"], root, _guard._INPUT_CAP, ("n_support", "width")))
        _guard._positive_int(case["features"]["n_support"], "n_support", 100000)
        _guard._fixed(case["features"]["width"], 768, "feature width")
        inputs.append(_guard._pin(case["selection"], root, _guard._INPUT_CAP))
        _guard._keys(case["coverage"], ("support_ids", "gene_ids"), "coverage")
        _guard._native_ids(case["coverage"]["support_ids"])
        genes = tuple(g for g in SIX_GENE_IDS if not (case_id == "A1" and g == "CD3E"))
        _guard._fixed(case["coverage"]["gene_ids"], genes, case_id + ".coverage.gene_ids")
        if case_id == "A1":
            if case["counts"] is not None:
                raise ValueError("A1 remains unavailable and must have no count-file provider")
        else:
            inputs.append(_guard._pin(case["counts"], root, _guard._INPUT_CAP,
                                     ("header_columns", "ordered_gene_ids_sha256")))
            if _guard._positive_int(case["counts"]["header_columns"], "header_columns", 100000) < 6:
                raise ValueError("declared count header cannot omit required genes")
            _guard._digest(case["counts"]["ordered_gene_ids_sha256"], "ordered gene header")
    projection = data["projection"]
    _guard._keys(projection, ("metadata", "arrays", "expected_identity"), "projection")
    _guard._digest(projection["expected_identity"], "expected PCA identity")
    meta = _guard._pin(projection["metadata"], root, _guard._INPUT_CAP)
    arrays = _guard._pin(projection["arrays"], root, _guard._INPUT_CAP)
    if meta.path.suffix != ".json" or arrays.path != meta.path.with_suffix(".npz"):
        raise ValueError("projection must pin the same-stem historical JSON and NPZ")
    inputs.extend((meta, arrays))
    paths = tuple(p.path for p in inputs)
    if len(paths) != 25 or len(set(paths)) != 25:
        raise ValueError("all 25 operational input paths must be explicit and distinct")
    source_files = {p.path for p in sources}
    if any(p == config or p in source_files or p == output or p.is_relative_to(output) for p in paths):
        raise ValueError("input/source/config/output paths must not overlap")
    config_pin = FilePin(config, config.relative_to(root).as_posix(), size, expected, root, _guard._CONFIG_CAP)
    for pin in (config_pin,) + sources + tuple(inputs):
        pin.verify()
    frozen = _freeze(data)
    identity = _freeze({"config_path": str(config), "config_sha256": expected,
        "schema": SCHEMA, "execution_kind": EXECUTION_KIND, "scientific_evidence": fixture_root is None, "input_root": str(root),
        "output_dir": str(output), "fixture_root": str(root) if fixture_root is not None else None})
    return VerifiedJointRelease(_guard._TOKEN, config_path=config, config_sha256=expected,
        input_root=root, output_dir=output, configuration=frozen, cases=frozen["cases"],
        options=frozen["options"], source_pins=sources, input_pins=tuple(inputs), identity=identity,
        is_fixture=fixture_root is not None, _config_pin=config_pin,
        _nonce=secrets.token_hex(32), _state=_guard._LeaseState(RLock()))
