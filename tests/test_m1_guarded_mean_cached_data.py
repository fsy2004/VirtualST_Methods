"""One bounded synthetic cache validation; no real NPZ, truth or fits."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json

import numpy as np
import unittest

from src import m1_guarded_mean_cached_data as cache

HERE = Path(__file__).resolve().parents[1]
JOURNAL = HERE / "work/research_20261002/guarded_cache/SYNTHETIC_VALIDATION_v001.json"
COUNTS = {"NPZ_open_attempts": 0, "array_key_read_attempts": 0, "NPZ_events": [],
          "fit_callbacks": 0, "real_payload_reads": 0}


def _write_journal(status="RUNNING"):
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    JOURNAL.write_text(json.dumps(dict(COUNTS, status=status), indent=2) + "\n", encoding="utf-8")


def _save_json(root, rel, value):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return _pin(p)


def _pin(p):
    value = p.read_bytes()
    return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}


def _write_npz(root, rel, arrays):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return _pin(p)


ORIGINAL_LOAD = None


def setUpModule():
    global ORIGINAL_LOAD
    if JOURNAL.exists():
        raise AssertionError("preserved initial synthetic attempt already exists; no silent replay")
    ORIGINAL_LOAD = np.load
    _write_journal()

    class ChargedPayload:
        def __init__(self, payload):
            self.payload = payload
            self.files = payload.files

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.payload.close()

        def __getitem__(self, key):
            if COUNTS["array_key_read_attempts"] >= 96:
                raise AssertionError("96-key synthetic budget exhausted")
            COUNTS["array_key_read_attempts"] += 1
            COUNTS["NPZ_events"][-1]["keys"].append(key)
            _write_journal()
            return self.payload[key]

    def charged(*args, **kwargs):
        if COUNTS["NPZ_open_attempts"] >= 12:
            raise AssertionError("12-open synthetic budget exhausted")
        COUNTS["NPZ_open_attempts"] += 1
        COUNTS["NPZ_events"].append({"attempt": COUNTS["NPZ_open_attempts"], "keys": []})
        _write_journal()
        return ChargedPayload(ORIGINAL_LOAD(*args, **kwargs))

    np.load = charged


def tearDownModule():
    np.load = ORIGINAL_LOAD
    _write_journal("FINISHED_ONE_SYNTHETIC_ATTEMPT")


def _synthetic(root):
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    contract = {"schema": 1, "status": cache.STATUS, "roles": cache._roles(),
                "native_N": {p: 4 for p in cache.SECTIONS},
                "observations": {p: .125 if p in cache.VALID_REPORTS else None for p in cache.SECTIONS},
                "target_contract": {"scale": 5000},
                "prospective_numeric_opens": {"statistics_NPZ": 15, "baseline_NPZ": 16,
                    "encoder_NPZ": 8, "unique_total_NPZ": 39, "geometry_JSON": 8},
                "input_locks": {}, "statistics_catalog": [],
                "required_baseline_catalog": [], "image_only_sources": [], "report_pins": {}}
    source_pins = {}
    for rel in cache.BASELINE_SOURCES + ("src/m1_relative_risk_learner_v2.py",):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((HERE / rel).read_bytes())  # source bytes only
        source_pins[rel] = _pin(p)
    config = cache._digest(cache._compact({
        "policy": ["ROW_RESIDUAL", .5, .01],
        "sources": {Path(rel).name: source_pins[rel]["sha256"] for rel in cache.BASELINE_SOURCES}}).encode())
    contract["baseline_source_config"] = {"policy": cache.POLICY, "key": config}
    operator_hashes, embedding_hashes = {}, {}
    for p in cache.SECTIONS:
        ids = [p + ":" + str(i) for i in range(4)]
        grid = [[i, 0] for i in range(4)]
        geometry = {"section": p, "spot_ids": ids, "grid_xy": grid, "pixel_xy": grid,
                    "compartments": ["invasive cancer"] * 3 + ["connective tissue"]
                        if p != "H1" else ["connective tissue"] * 4,
                    "count_row_present": [True] * 4,
                    "cardinal_edges": [[0, 1], [1, 2], [2, 3]]}
        operator = cache._geometry_image_only(geometry, 4)[-1]
        operator_hashes[p] = None if operator is None else cache._digest(operator.astype("<f8").tobytes())
        enc_rel = "work/m1_encoder_full_v001/" + p + ".npz"
        arrays = {"embeddings": np.arange(4 * 768, dtype=np.float32).reshape(4, 768) / 1000,
                  "spot_ids": np.array(ids), "grid_xy": np.array(grid), "pixel_xy": np.array(grid, float)}
        epin = _write_npz(root, enc_rel, arrays)
        geometry_rel = "work/m1_geometry/" + p + "_geometry.json"
        gpin = _save_json(root, geometry_rel, geometry)
        contract["input_locks"][enc_rel] = epin
        contract["input_locks"][geometry_rel] = gpin
        embedding_hashes[p] = epin["sha256"]
        contract["image_only_sources"].append({"patient": p, "complete_native_N": 4,
            "encoder": {"path": enc_rel, "sha256": epin["sha256"]},
            "geometry_ID_JSON": {"path": geometry_rel, **gpin}})
    roles = cache._roles()
    stat_sets = sorted({tuple(row[k]) for row in roles for k in ("inner", "outer")})
    for F in stat_sets:
        stem = cache.RUN + "statistics_" + cache._digest("|".join(F).encode())[:16]
        report_patients = [p for p in F if p in cache.VALID_REPORTS]
        row = {"fitting": list(F), "report_patients": report_patients, "native_counts": [4] * len(F),
               "sigma": .1, "c_F": 1., "N0": 1., "json": stem + ".json", "npz": stem + ".npz"}
        contract["statistics_catalog"].append(row)
        meta = {k: row[k] for k in ("report_patients", "native_counts", "sigma", "c_F", "N0")}
        meta["patients"] = list(F)
        contract["input_locks"][row["json"]] = _save_json(root, row["json"], meta)
        contract["input_locks"][row["npz"]] = {"sha256": "0" * 64, "bytes": 0}
    stat = contract["statistics_catalog"][0]
    arrays = {"H": np.eye(773), "h": np.zeros(773),
              "T": np.zeros((len(stat["report_patients"]), 773)), "r": np.zeros(len(stat["report_patients"])),
              "feature_mean": np.zeros(773), "feature_sd": np.ones(773)}
    contract["input_locks"][stat["npz"]] = _write_npz(root, stat["npz"], arrays)
    pairs = sorted({(tuple(row[k]), row["tuner"] if k == "inner" else row["held"])
                    for row in roles for k in ("inner", "outer")})
    for F, p in pairs:
        stem = cache.RUN + "baseline_prediction_" + cache._digest(repr((F, p)).encode())[:20]
        row = {"fitting": list(F), "recipient": p, "npz": stem + ".npz", "json": stem + ".json"}
        contract["required_baseline_catalog"].append(row)
        contract["input_locks"][row["json"]] = _save_json(root, row["json"], {"diagnostics": {"status": "CONVERGED"}})
        contract["input_locks"][row["npz"]] = {"sha256": "0" * 64, "bytes": 0}
    base = contract["required_baseline_catalog"][0]
    field = np.array([0., .25, .75, 1.])
    contract["input_locks"][base["npz"]] = _write_npz(root, base["npz"], {"field": field})
    fitting = set(stat_sets) | {tuple(x for x in F if x != p) for F in stat_sets for p in F}
    strict = {(tuple(x for x in F if x != p), p) for F in stat_sets for p in F}
    held = {(tuple(row["outer"]), row["held"]) for row in roles}
    journal = {}
    for kind, keys in (("preparations", sorted(fitting)), ("fits", sorted(fitting)),
                       ("predictions", sorted(strict | held))):
        journal[kind] = []
        for value in keys:
            F, recipient = value if kind == "predictions" else (value, None)
            journal[kind].append({"fitting": list(F), "recipient": recipient,
                "source_config_key": config, "policy": cache.POLICY,
                "fitting_sha256": cache._digest(cache._compact(list(F)).encode()),
                "status": "RETURNED" if kind == "preparations" else "ACCEPTED",
                "called": True,
                "model_status": "CONVERGED", "prediction_status": "CONVERGED"})
    for accepted in journal["predictions"][:8]:
        hit = deepcopy(accepted)
        hit.update(status="CACHE_HIT", called=False)
        hit.pop("prediction_status", None)
        journal["predictions"].append(hit)
    contract["input_locks"][cache.RUN + "baseline_journal.json"] = _save_json(root, cache.RUN + "baseline_journal.json", journal)
    contract["input_locks"][cache.RUN + "measurement.json"] = _save_json(root, cache.RUN + "measurement.json",
        {p: {"primary_available": p in cache.VALID_REPORTS, "valid_native_rows": 4} for p in cache.SECTIONS})
    historical = {"operator_sha256": operator_hashes, "embedding_sha256": embedding_hashes,
                  "source_locks": {rel: pin["sha256"] for rel, pin in source_pins.items()}}
    card_pin = _save_json(root, cache.HISTORICAL_CARD, historical)
    report = {"JSON_exposure_pins": {cache.HISTORICAL_CARD: card_pin}, "source_exposure_pins": source_pins}
    report_rel = cache.REPORT_DIR + "CACHE_REUSE_FEASIBILITY_v001.json"
    contract["report_pins"]["CACHE_REUSE_FEASIBILITY_v001.json"] = _save_json(root, report_rel, report)
    provider = cache.CachedProvider(root, contract)
    return {"root": root, "contract": contract, "provider": provider, "stat": stat,
            "arrays": arrays, "base": base, "field": field}


class CachedProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _synthetic(HERE / "work/research_20261002/guarded_cache/fixture_v001")

    def test_01_explicit_lazy_gate(self):
        synthetic = self.data
        p = synthetic["provider"]
        assert p.stats()["NPZ_open_attempts"] == 0
        assert p.stats()["geometry_JSON_reads"] == 0
        for operation in (lambda: p.images, lambda: p.prepare(synthetic["stat"]["fitting"]),
                          lambda: p.baseline(synthetic["base"]["fitting"], synthetic["base"]["recipient"])):
            with self.assertRaises(cache.CacheNotLoaded):
                operation()
        assert p.observations["C1"] is None and p.observations["H1"] is None
        with self.assertRaises(TypeError):
            p.observations["A1"] = 0.
        p.load()
        assert tuple(p.images) == cache.SECTIONS
        assert all(len(x.embeddings) == 4 for x in p.images.values())
        assert p.stats()["NPZ_open_attempts"] == 8
        assert p.stats()["array_key_read_attempts"] == 32
        assert p.stats()["geometry_JSON_reads"] == 8
        assert all("tsv.gz" not in x["path"] for x in p.byte_journal)

    def test_02_exact_feature_geometry_and_unavailable_fields(self):
        synthetic = self.data
        p = synthetic["provider"]
        a = p.images["A1"]
        assert np.array_equal(a.relative_depth[:3], [1., .5, 0.])
        assert np.isnan(a.relative_depth[3])
        assert np.array_equal(a.operator, [1., 0., -1., 0.])
        assert p.images["C1"].operator is not None and p.observations["C1"] is None
        assert p.images["H1"].operator is None
        assert not hasattr(a, "fraction") and not hasattr(a, "valid_native")
        with self.assertRaises(ValueError):
            a.embeddings[0, 0] = 1.

    def test_03_prepare_cache_full773_and_signed_eigensystem(self):
        synthetic = self.data
        p = synthetic["provider"]
        prep = p.prepare(synthetic["stat"]["fitting"])
        assert isinstance(prep, cache.FittingPreparation)
        assert prep.H.shape == (773, 773) and len(prep.eigenvalues) == 773
        assert np.array_equal(prep.eigenvalues, np.ones(773))
        assert p.prepare(synthetic["stat"]["fitting"]) is prep
        assert p.stats()["preparation_decomposition_attempts"] == 1
        with self.assertRaises(ValueError):
            prep.H[0, 0] = 2.
        assert prep.feature_map.transform(p.images["A1"]).shape == (4, 773)

    def test_04_complete_baseline_cache_and_no_recomputation(self):
        synthetic = self.data
        p, row = synthetic["provider"], synthetic["base"]
        got = p.baseline(row["fitting"], row["recipient"])
        assert np.array_equal(got, synthetic["field"])
        assert p.baseline(row["fitting"], row["recipient"]) is got
        p.load()
        assert p.stats()["NPZ_open_attempts"] == 10
        assert p.stats()["array_key_read_attempts"] == 39
        assert p.stats()["fit_callbacks"] == p.stats()["RNA_reads"] == p.stats()["PCA_fits"] == 0
        with self.assertRaises(ValueError):
            got[0] = 1.

    def test_05_role_order_and_recipient_guards_without_payload(self):
        synthetic = self.data
        p = synthetic["provider"]
        before = p.stats()["NPZ_open_attempts"]
        with self.assertRaises(cache.CacheContractError):
            p.prepare(list(reversed(synthetic["stat"]["fitting"])))
        with self.assertRaises(cache.CacheContractError):
            p.prepare(["A1"])
        with self.assertRaises(cache.CacheContractError):
            p.baseline(synthetic["base"]["fitting"], synthetic["base"]["fitting"][0])
        assert p.stats()["NPZ_open_attempts"] == before

    def test_06_measurement_and_source_snapshot_are_detached(self):
        synthetic = self.data
        p = synthetic["provider"]
        metadata = p.measurement_metadata
        metadata["A1"]["valid_native_rows"] = 0
        assert p.measurement_metadata["A1"]["valid_native_rows"] == 4
        snap = p.snapshot()
        assert snap["source_joins"]["strict_nuisance_counts"] == {
            "fitting": 57, "crossfit_pairs": 98, "all_prediction_pairs": 106,
            "preparation_requests": 57, "fit_requests": 57,
            "prediction_requests": 114, "prediction_cache_hits": 8}
        assert len(snap["statistics_roles"]) == 15 and len(snap["baseline_roles"]) == 16

    def test_07_contract_and_source_errors_precede_payload(self):
        synthetic = self.data
        for mutation in ('role', 'source_key', 'root', 'missing_pair', 'unavailable'):
            c = deepcopy(synthetic["contract"])
            if mutation == "role":
                c["roles"][0]["tuner"] = "A1"
            elif mutation == "source_key":
                c["baseline_source_config"]["key"] = "0" * 64
            elif mutation == "root":
                c["input_locks"]["../outside.npz"] = {"sha256": "0" * 64, "bytes": 0}
            elif mutation == "missing_pair":
                c["required_baseline_catalog"].pop()
            else:
                c["observations"]["C1"] = 0.
            before = COUNTS["NPZ_open_attempts"]
            with self.assertRaises(cache.CacheContractError):
                cache.CachedProvider(synthetic["root"], c)
            assert COUNTS["NPZ_open_attempts"] == before

    def test_08_baseline_shape_clipping_and_geometry_schema(self):
        synthetic = self.data
        for value in (np.zeros(3), np.array([0., .5, .5, 1.1]), np.array([0., .5, np.nan, 1.]),
                      np.zeros(4, dtype=np.float32)):
            with self.assertRaises(cache.CacheContractError):
                cache._bounded_field(value, 4)
        malformed = {"compartments": ["invasive cancer"] * 4, "count_row_present": [1] * 4,
                     "cardinal_edges": [[0, 1]]}
        with self.assertRaises(cache.CacheContractError):
            cache._geometry_image_only(malformed, 4)

    def test_09_bad_statistic_shape_failure_is_preserved(self):
        synthetic = self.data
        c = deepcopy(synthetic["contract"])
        entry = c["statistics_catalog"][0]
        badrel = entry["npz"]
        saved = (synthetic["root"] / badrel).read_bytes()
        bad = dict(synthetic["arrays"], H=np.eye(772))
        c["input_locks"][badrel] = _write_npz(synthetic["root"], badrel, bad)
        p = cache.CachedProvider(synthetic["root"], c)
        # Reuse already-validated synthetic images; no second image payload parse.
        p._images = dict(synthetic["provider"].images)
        p._loaded = True
        try:
            with self.assertRaisesRegex(cache.CacheContractError, "full773"):
                p.prepare(entry["fitting"])
            assert p.stats()["NPZ_open_attempts"] == 1
            assert p.stats()["preparation_decomposition_attempts"] == 0
            with self.assertRaisesRegex(cache.CacheContractError, "preserved"):
                p.prepare(entry["fitting"])
            assert p.stats()["NPZ_open_attempts"] == 1
            assert all(x["status"] == "FAILED" for x in p.preparation_journal)
        finally:
            (synthetic["root"] / badrel).write_bytes(saved)

    def test_10_bad_first_native_ID_order_failure_is_preserved(self):
        synthetic = self.data
        c = deepcopy(synthetic["contract"])
        row = c["image_only_sources"][0]
        rel = row["encoder"]["path"]
        saved = (synthetic["root"] / rel).read_bytes()
        arrays = {"embeddings": np.zeros((4, 768), dtype=np.float32),
                  "spot_ids": np.array(["A1:1", "A1:0", "A1:2", "A1:3"]),
                  "grid_xy": np.array([[i, 0] for i in range(4)]),
                  "pixel_xy": np.array([[i, 0] for i in range(4)], float)}
        pin = _write_npz(synthetic["root"], rel, arrays)
        c["input_locks"][rel] = pin
        row["encoder"]["sha256"] = pin["sha256"]
        # The small synthetic historical metadata/report chain is re-frozen.
        cardpath = synthetic["root"] / cache.HISTORICAL_CARD
        cardbytes = cardpath.read_bytes()
        historical = json.loads(cardbytes)
        historical["embedding_sha256"]["A1"] = pin["sha256"]
        cardpin = _save_json(synthetic["root"], cache.HISTORICAL_CARD, historical)
        reportrel = cache.REPORT_DIR + "CACHE_REUSE_FEASIBILITY_v001.json"
        reportpath = synthetic["root"] / reportrel
        reportbytes = reportpath.read_bytes()
        report = json.loads(reportbytes)
        report["JSON_exposure_pins"][cache.HISTORICAL_CARD] = cardpin
        c["report_pins"]["CACHE_REUSE_FEASIBILITY_v001.json"] = _save_json(synthetic["root"], reportrel, report)
        try:
            p = cache.CachedProvider(synthetic["root"], c)
            with self.assertRaisesRegex(cache.CacheContractError, "ID/order"):
                p.load()
            with self.assertRaisesRegex(cache.CacheContractError, "retry"):
                p.load()
            assert p.stats()["NPZ_open_attempts"] == 1
            assert p.stats()["load_failed"]
        finally:
            (synthetic["root"] / rel).write_bytes(saved)
            cardpath.write_bytes(cardbytes)
            reportpath.write_bytes(reportbytes)

    def test_11_byte_hash_rejection_precedes_NPZ_parse(self):
        synthetic = self.data
        c = deepcopy(synthetic["contract"])
        rel = c["statistics_catalog"][0]["npz"]
        c["input_locks"][rel]["sha256"] = "1" * 64
        p = cache.CachedProvider(synthetic["root"], c)
        p._images = dict(synthetic["provider"].images)
        p._loaded = True
        before = COUNTS["NPZ_open_attempts"]
        with self.assertRaisesRegex(cache.CacheContractError, "byte identity"):
            p.prepare(c["statistics_catalog"][0]["fitting"])
        assert COUNTS["NPZ_open_attempts"] == before
        assert p.byte_journal[-1]["status"] == "FAILED"

    def test_12_budget_and_no_scientific_actions(self):
        synthetic = self.data
        assert COUNTS["NPZ_open_attempts"] == 12
        assert COUNTS["array_key_read_attempts"] == 49
        assert COUNTS["fit_callbacks"] == COUNTS["real_payload_reads"] == 0
        assert sum(len(x["keys"]) for x in COUNTS["NPZ_events"]) == 49


def run_cache_hit_metadata_checks(root, contract_path):
    """Repair2 only: actual JSON joins and adversaries; no numerical entry."""
    root = Path(root)
    journal = json.loads((root / cache.RUN / "baseline_journal.json").read_text(encoding="utf-8"))
    forbidden = {"attempts": 0}

    def no_numeric(*args, **kwargs):
        forbidden["attempts"] += 1
        raise AssertionError("repair2 metadata checks cannot enter numerical loading")

    original_load = np.load
    methods = {name: getattr(cache.CachedProvider, name)
               for name in ("load", "prepare", "baseline", "_npz")}
    geometry = cache._geometry_image_only
    np.load = no_numeric
    cache._geometry_image_only = no_numeric
    for name in methods:
        setattr(cache.CachedProvider, name, no_numeric)
    checks = []
    try:
        provider = cache.CachedProvider(root, contract_path)
        snapshot = provider.snapshot()
        counts = snapshot["source_joins"]["strict_nuisance_counts"]
        assert counts == {"fitting": 57, "crossfit_pairs": 98, "all_prediction_pairs": 106,
                          "preparation_requests": 57, "fit_requests": 57,
                          "prediction_requests": 114, "prediction_cache_hits": 8}
        requests = snapshot["source_joins"]["strict_nuisance_requests"]
        assert {key: len(value) for key, value in requests.items()} == {
            "preparations": 57, "fits": 57, "predictions": 114}
        assert sum(row["validation"] == "ACCEPTED_CACHE_HIT_AFTER_PRIOR_PACKET"
                   for row in requests["predictions"]) == 8
        stats = provider.stats()
        for key in ("NPZ_open_attempts", "array_key_read_attempts", "load_calls",
                    "geometry_JSON_reads", "image_attempts", "prepare_attempts",
                    "preparation_decomposition_attempts", "baseline_attempts", "fit_callbacks"):
            assert stats[key] == 0
        checks.append({"case": "actual_57_57_106_plus8_metadata_constructor", "status": "PASS"})
        hit = next(i for i, row in enumerate(journal["predictions"]) if row["status"] == "CACHE_HIT")

        def hit_set(name, value):
            return lambda value_journal: value_journal["predictions"][hit].__setitem__(name, value)

        def duplicate_accepted(value_journal):
            value_journal["predictions"][hit].update(
                status="ACCEPTED", called=True, prediction_status="CONVERGED")

        mutations = (
            ("hit_before_accepted_packet", lambda j: j["predictions"].insert(0, j["predictions"].pop(hit))),
            ("duplicate_accepted_packet", duplicate_accepted),
            ("called_cache_hit", hit_set("called", True)),
            ("wrong_hit_policy", hit_set("policy", {"arm": "ROW_RESIDUAL", "tau": .6, "ridge": .01})),
            ("wrong_hit_source_key", hit_set("source_config_key", "0" * 64)),
            ("wrong_hit_F_hash", hit_set("fitting_sha256", "0" * 64)),
            ("unknown_hit_recipient", hit_set("recipient", "UNKNOWN")),
            ("failed_prediction_request", hit_set("status", "FAILED")),
            ("missing_hit_request", lambda j: j["predictions"].pop(hit)),
            ("extra_hit_request", lambda j: j["predictions"].append(deepcopy(j["predictions"][hit]))),
            ("uncalled_accepted_packet", lambda j: j["predictions"][0].__setitem__("called", False)),
            ("failed_preparation", lambda j: j["preparations"][0].__setitem__("status", "FAILED")),
            ("duplicate_preparation", lambda j: j["preparations"].__setitem__(1, deepcopy(j["preparations"][0]))),
            ("missing_strict_fit", lambda j: j["fits"].pop()),
        )
        for name, mutate in mutations:
            altered = deepcopy(journal)
            mutate(altered)
            candidate = cache.CachedProvider.__new__(cache.CachedProvider)
            candidate._stat_catalog = provider._stat_catalog
            candidate._source_config_key = provider._source_config_key
            candidate._joins = {}
            try:
                candidate._check_nuisance_journal(altered)
            except cache.CacheContractError as exc:
                checks.append({"case": name, "status": "PASS_REJECTED", "error": str(exc)})
            else:
                raise AssertionError("metadata adversary accepted: " + name)
        assert forbidden["attempts"] == 0
        return {"status": "PASS_METADATA_ONLY_REPAIR2", "actual_constructor_attempts": 1,
                "pure_adversarial_checks": len(mutations), "checks": checks,
                "request_counts": counts, "provider_stats": stats,
                "preserved_request_receipts": sum(map(len, requests.values())),
                "preserved_request_receipts_sha256": hashlib.sha256(
                    cache._compact(requests).encode()).hexdigest(),
                "forbidden_numeric_entry_attempts": forbidden["attempts"],
                "additional_NPZ_opens": 0, "additional_array_keys": 0,
                "fits_mock_callbacks_oracles": 0, "old_12_case_suite_rerun": False}
    finally:
        np.load = original_load
        cache._geometry_image_only = geometry
        for name, value in methods.items():
            setattr(cache.CachedProvider, name, value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
