"""Metadata-only, exact-byte release for one NEW adaptive invocation.

The prospective resource card binds the complete configuration metadata.  The
25 numerical inputs remain separate from the card and four cached-control JSON
pins.  Verification hashes bytes; it never imports a numerical library, decodes
an input, or reads cached numerical outcomes into a Python object.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import secrets
from threading import RLock
from types import MappingProxyType

from ..query_pilot_v001 import release as _guard
from ..query_sampling_v001.release import VerifiedSamplingRelease

FilePin = _guard.FilePin
_plain, _freeze = _guard._plain, _guard._freeze
REPOSITORY = Path(__file__).resolve().parents[4]
WORK_ROOT = REPOSITORY / "work/method_construction_20261016/query_adaptive_v002"
FIXTURE_ROOT = REPOSITORY / "work/research_hub_20261016/adaptive_release_v002"
SCHEMA = "virtualst.query_adaptive.actual_release.v2"
CARD_SCHEMA = "virtualst.query_adaptive.resource_card.v2"
EXECUTION_KIND = "actual_scientific"
ALL_CASE_IDS, SIX_GENE_IDS = _guard.ALL_CASE_IDS, _guard.SIX_GENE_IDS
CASE_SOURCE_GROUPS, CASE_ROLES = _guard.CASE_SOURCE_GROUPS, _guard.CASE_ROLES
FIXED_PROGRAMS, FIXED_QUERY = _guard.FIXED_PROGRAMS, _guard.FIXED_QUERY
NEW_ARMS = ("adaptive_rb", "no_rna_rb", "uniform_rb", "adaptive_direct_raw",
            "adaptive_direct_range")
CACHED_ARMS = ("reference_molecular", "diagonal_joint_molecular", "full_joint_molecular",
               "full_joint_direct", "packet_assisted_own", "padded_assisted_own",
               "packet_molecular", "padded_molecular")
ARMS = NEW_ARMS + CACHED_ARMS
BASELINE_CONFIG_SHA256 = "0d2a9dfdd62295b4722822038cba01e7012a4226d91dc5cd187ded4fffee3f04"
BASELINE_KEYS = ("config", "result", "independent_check", "summary")
ROI_BANK = MappingProxyType({"total": 304, "fitting": 67, "adaptive_evaluation": 189})
FIXED_ACQUISITION = MappingProxyType({
    "rule": "uniform-pilot-rna-conditional-second-edge-symmetric-activepad-Bmin4-finalS-rb-v002",
    "pilot_rule": "uniform_original_edge", "conditional_floor": "half_uniform",
    "padding_rule": "uniform_active_remaining", "active_only_padding": True,
    "support_budget_rule": "min(4,n_active)", "conditioned_on": "final_endpoint_ids_and_six_gene_rows",
    "reconstruction": "positive_pilot_convex_Rao_Blackwell", "census_rule": "known_T",
    "direct_range_control": "observed_edge_min_max_projection_preserving_raw"})
RESOURCE_CEILINGS = MappingProxyType({"max_stage_seconds": 360., "max_total_seconds": 3000.,
    "max_rss_bytes": 3*1024**3, "max_output_bytes": 256*1024**2, "cpu_threads": 1})
FIXED_OPTIONS = MappingProxyType({"execution_kind": EXECUTION_KIND,
    "feature_width": 768, "n_components": 8, "conditional_feature_width": 260,
    "direct_feature_width": 387, "tile_width": 4, "tile_origin": (0, 0),
    "endpoint_budget": 4, "moment_lambda": .001, "moment_radius": 10.,
    "moment_max_steps": 500, "moment_max_seconds": 60., "moment_max_halvings": 40,
    "moment_gap_relative_tolerance": 1e-6, "direct_lambda": 1.,
    "seed": 20261017, "primary_output_policy": "positive_convex_RB_unclipped",
    **RESOURCE_CEILINGS})
FIXED_SCREEN = MappingProxyType({"primary_arm": NEW_ARMS[0],
    "comparators": NEW_ARMS[1:] + CACHED_ARMS, "minimum_relative_mse_reduction": .20,
    "each_adaptive_source_strictly_lower": True,
    "source_weighting": "equal_source_then_original_ROI_mass",
    "scientific_status": "prospective_development_screen"})


@dataclass(frozen=True, slots=True, init=False)
class VerifiedAdaptiveRelease(VerifiedSamplingRelease):
    """Distinct marker and namespace, retaining the audited immutable lease."""
    metadata_pins: tuple[FilePin, ...]

    @property
    def genes(self):
        return self.configuration["genes"]

    @property
    def programs(self):
        return self.configuration["programs"]

    @property
    def projection(self):
        return self.configuration["projection"]

    def _assert_pins(self):
        super(VerifiedAdaptiveRelease, self)._assert_pins()
        for pin in self.metadata_pins:
            pin.verify()

    def claim_output(self):
        with self._state.lock:
            if self._state.claimed:
                raise RuntimeError("output already claimed; no retry/reuse")
            self._assert_pins()
            _guard._no_links(self.output_dir, self.input_root)
            self.output_dir.mkdir(parents=True, exist_ok=False)
            digest = _guard._exclusive_json(self.output_dir / _guard._LEASE_NAME, {
                "schema": "virtualst.query_adaptive.actual_lease.v2", "nonce": self._nonce,
                "release": self.identity, "one_invocation": True, "retry_allowed": False})
            info = self.output_dir.stat()
            self._state.output_identity = (info.st_dev, info.st_ino)
            self._state.lease_hash, self._state.claimed = digest, True
        return self

    def begin_invocation(self):
        with self._state.lock:
            if self._state.started:
                raise RuntimeError("actual invocation already consumed; no retry")
            self.assert_claimed()
            self._state.started = True  # A failed marker write also consumes it.
            self._state.invocation_hash = _guard._exclusive_json(
                self.output_dir / _guard._INVOCATION_NAME, {
                    "schema": "virtualst.query_adaptive.actual_invocation.v2", "nonce": self._nonce,
                    "config_sha256": self.config_sha256, "retry_allowed": False})


def _module_path(module):
    base = REPOSITORY / "src" / module.replace(".", "/")
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    raise ValueError("unresolved local Python import in release closure: " + module)


def required_source_paths():
    """Exact local AST closure, including lazy imports and package init files."""
    prefix = "virtualst.method_construction_20261016.query_adaptive_v002"
    pending, visited = [prefix + ".__main__", prefix + ".release"], set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        path = _module_path(module)
        visited.add(module)
        pending.extend(".".join(module.split(".")[:i]) for i in range(1, len(module.split("."))))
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
                            candidate = target + "." + alias.name
                            base = REPOSITORY / "src" / candidate.replace(".", "/")
                            if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                                pending.append(candidate)
    return tuple(sorted({_module_path(m).relative_to(REPOSITORY).as_posix() for m in visited}))


def _options(options):
    _guard._keys(options, FIXED_OPTIONS, "adaptive options")
    for key, value in FIXED_OPTIONS.items():
        if key not in RESOURCE_CEILINGS:
            _guard._fixed(options[key], value, key)
    for key, ceiling in RESOURCE_CEILINGS.items():
        value = options[key]
        if key.endswith("bytes") or key == "cpu_threads":
            _guard._positive_int(value, key, ceiling)
        elif (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not 0 < value <= ceiling):
            raise ValueError(key + " exceeds the prospective resource ceiling")
    if options["max_stage_seconds"] > options["max_total_seconds"]:
        raise ValueError("stage budget exceeds total budget")


def configuration_binding(data):
    """Stable metadata commitment excluding only the card's own byte pin."""
    return sha256(_guard._encoded({k: v for k, v in data.items() if k != "resource_card"})).hexdigest()


def build_configuration(*, cases, projection, baseline, resource_card, options=None,
                        source_pins=None, output_dir=None):
    """Return JSON-ready metadata; no writes, numerical input access or claim.

    Source pins must be supplied explicitly, or are computed from Python source
    text only.  The hub writes and independently approves the final config SHA.
    """
    selected = _plain(FIXED_OPTIONS if options is None else options)
    _options(selected)
    if source_pins is None:
        source_pins = []
        for name in required_source_paths():
            path = REPOSITORY / name
            size = path.stat().st_size
            source_pins.append({"path": name, "bytes": size,
                "sha256": _guard._hash_file(path, size, _guard._SOURCE_CAP)})
    return _plain({"schema": SCHEMA, "execution_kind": EXECUTION_KIND,
        "cases": cases, "genes": SIX_GENE_IDS, "programs": FIXED_PROGRAMS,
        "query": FIXED_QUERY, "arms": ARMS, "options": selected,
        "acquisition": FIXED_ACQUISITION, "projection": projection,
        "output_dir": output_dir or WORK_ROOT.relative_to(REPOSITORY).as_posix() + "/actual_run01",
        "source_pins": source_pins, "baseline": baseline, "resource_card": resource_card})


def build_resource_card(configuration, *, constructed_timing):
    """Prepare the hub's prospective card after constructed timing, without I/O."""
    _options(configuration["options"])
    _timing(constructed_timing)
    return {"schema": CARD_SCHEMA, "prospective": True,
        "configuration_binding": configuration_binding(configuration),
        "options": _plain(configuration["options"]), "screen": _plain(FIXED_SCREEN),
        "constructed_timing": _plain(constructed_timing)}


def _timing(record):
    _guard._keys(record, ("evidence_kind", "receipt_sha256", "seconds", "description"),
                 "constructed timing")
    _guard._fixed(record["evidence_kind"], "constructed_only", "timing evidence kind")
    _guard._digest(record["receipt_sha256"], "constructed timing receipt")
    _guard._text(record["description"], "constructed timing description")
    value = record["seconds"]
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < 0):
        raise ValueError("constructed timing must be finite and nonnegative")


def verify_adaptive_release(config_path, expected_config_sha256, *, fixture_root=None):
    """Hash and parse metadata only, before any exclusive claim or numeric intake."""
    expected = _guard._digest(expected_config_sha256, "approved config")
    repository = REPOSITORY.resolve(strict=True)
    if fixture_root is None:
        root = repository
    else:
        candidate = Path(fixture_root).absolute()
        roots = (FIXTURE_ROOT, REPOSITORY / "work/research_hub_20261016/adaptive_runner_v002")
        root = None
        for allowed_fixture in roots:
            if not candidate.is_relative_to(allowed_fixture.absolute()):
                continue
            work = allowed_fixture.resolve(strict=True)
            _guard._no_links(candidate, work)
            resolved = candidate.resolve(strict=True)
            if resolved.is_dir() and resolved != work and resolved.is_relative_to(work):
                root = resolved
                break
        if root is None:
            raise ValueError("fixture_root must be a distinct existing child of release or runner owned ignored work")
    config = Path(config_path).absolute()
    _guard._no_links(config, root)
    config = config.resolve(strict=True)
    data, size = _guard._load_config(config, expected)
    _guard._keys(data, ("schema", "execution_kind", "cases", "genes", "programs", "query",
        "arms", "options", "acquisition", "projection", "output_dir", "source_pins",
        "baseline", "resource_card"), "adaptive release")
    for key, wanted in (("schema", SCHEMA), ("execution_kind", EXECUTION_KIND),
            ("genes", SIX_GENE_IDS), ("programs", FIXED_PROGRAMS), ("query", FIXED_QUERY),
            ("arms", ARMS), ("acquisition", FIXED_ACQUISITION)):
        _guard._fixed(data[key], wanted, key)
    _options(data["options"])
    output = _guard._path(root, data["output_dir"], "output_dir")
    allowed = WORK_ROOT.resolve() if fixture_root is None else root
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("output must be a fresh child of the owned adaptive work root")
    if fixture_root is None and output != allowed / "actual_run01":
        raise ValueError("the NEW prospective output is exactly adaptive actual_run01")
    if output.exists():
        raise FileExistsError("adaptive output already exists; no retry/reuse")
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
        raise ValueError("projection must pin same-stem historical JSON and NPZ")
    inputs.extend((meta, arrays))
    if len(inputs) != 25 or len({p.path for p in inputs}) != 25:
        raise ValueError("all 25 operational input paths must be explicit and distinct")
    baseline = data["baseline"]
    _guard._keys(baseline, BASELINE_KEYS + ("expected_config_sha256", "roi_bank"), "cached baseline")
    _guard._fixed(baseline["roi_bank"], ROI_BANK, "unchanged original ROI bank")
    old_sha = _guard._digest(baseline["expected_config_sha256"], "baseline config")
    if fixture_root is None and old_sha != BASELINE_CONFIG_SHA256:
        raise ValueError("cached controls require the frozen ninth config identity")
    metadata = tuple(_guard._pin(baseline[key], root, _guard._CONFIG_CAP) for key in BASELINE_KEYS)
    if metadata[0].sha256 != old_sha:
        raise ValueError("baseline config pin differs from its declared exact identity")
    if any(p.path.suffix != ".json" for p in metadata):
        raise ValueError("cached baseline bindings require compact JSON metadata files")
    card_pin = _guard._pin(data["resource_card"], root, _guard._CONFIG_CAP)
    if card_pin.path.suffix != ".json":
        raise ValueError("prospective resource card must be pinned JSON metadata")
    card, _ = _guard._load_config(card_pin.path, card_pin.sha256)
    _guard._keys(card, ("schema", "prospective", "configuration_binding", "options", "screen",
                       "constructed_timing"), "adaptive resource card")
    for key, wanted in (("schema", CARD_SCHEMA), ("prospective", True),
                        ("options", data["options"]), ("screen", FIXED_SCREEN),
                        ("configuration_binding", configuration_binding(data))):
        _guard._fixed(card[key], wanted, "resource card " + key)
    _timing(card["constructed_timing"])
    metadata = metadata + (card_pin,)
    all_paths = [p.path for p in tuple(inputs) + metadata]
    source_files = {p.path for p in sources}
    if (len(set(all_paths)) != len(all_paths)
            or any(p == config or p in source_files or p == output or p.is_relative_to(output) for p in all_paths)):
        raise ValueError("input/metadata/source/config/output paths must not overlap")
    config_pin = FilePin(config, config.relative_to(root).as_posix(), size, expected, root, _guard._CONFIG_CAP)
    for pin in (config_pin,) + sources + tuple(inputs) + metadata:
        pin.verify()
    frozen = _freeze(data)
    identity = _freeze({"config_path": str(config), "config_sha256": expected,
        "schema": SCHEMA, "execution_kind": EXECUTION_KIND, "scientific_evidence": fixture_root is None,
        "input_root": str(root), "output_dir": str(output),
        "resource_card_sha256": card_pin.sha256, "baseline_config_sha256": old_sha,
        "fixture_root": str(root) if fixture_root is not None else None})
    return VerifiedAdaptiveRelease(_guard._TOKEN, config_path=config, config_sha256=expected,
        input_root=root, output_dir=output, configuration=frozen, cases=frozen["cases"],
        options=frozen["options"], source_pins=sources, input_pins=tuple(inputs),
        metadata_pins=metadata, identity=identity, is_fixture=fixture_root is not None,
        _config_pin=config_pin, _nonce=secrets.token_hex(32), _state=_guard._LeaseState(RLock()))
