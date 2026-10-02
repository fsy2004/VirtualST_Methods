"""Evaluator-only bridge to the original selected SOFT ROW treatment.

Import is standard-library-only.  Original payload access is a separate future
release; metadata validation is not an original-field/order/score certificate.
No training, prediction, clipping, or fixed-cache substitution is provided.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path

PATIENTS = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
AVAILABLE = ("A1", "B1", "D1", "E1", "F1", "G2")
KIND = "HISTORICAL_SELECTED_SOFT_ROW_TREATMENT_V1"
RELEASE_KIND = "ALIGNED_RELATION_HISTORICAL_NEW_CARD_RELEASE_V1"
PREFIX = "experiments/M1_SOFT_REFERENCE_REAL_V1/run01/"
CONFIGS = ({"tau": 0.5, "ridge": 0.01}, {"tau": 0.5, "ridge": 1.0},
           {"tau": 2.0, "ridge": 0.01}, {"tau": 2.0, "ridge": 1.0})
SELECTED = (2, 2, 0, 0, 0, 0, 0, 3)
FLOOR = 0.23006225293258906
ERRORS = (0.00019697599676579689, 0.7188623299116803,
          0.001275191683232155, 0.3308197812555145,
          0.06106777164195666, 0.2681514671063847)
TOLERANCE = 1e-14
COUNTERS = (
    "historical_metadata_validations", "historical_payload_opens",
    "historical_payload_bytes", "historical_payload_hash_checks",
    "historical_npz_decodes", "historical_npz_keys_seen",
    "historical_arrays_decoded", "historical_array_values_decoded",
    "historical_fields_loaded", "historical_native_order_checks",
    "historical_truth_requests", "historical_report_requests",
    "historical_patients_evaluated", "historical_score_checks",
    "historical_cache_hits",
)


def canonical_sha256(manifest):
    """Digest for in-memory binding; the future new card also locks file bytes."""
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _inc(ledger, name, amount=1):
    ledger[name] = ledger.get(name, 0) + amount


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_manifest(manifest, *, expected_canonical_sha256=None,
                      ledger=None, synthetic=False):
    """Validate treatment/role/scalar identity without opening any payload.

    Synthetic mode requires an explicit synthetic manifest and cannot authorize
    the default loader.  This function deliberately returns metadata-only status.
    """
    if ledger is not None:
        _inc(ledger, "historical_metadata_validations")
    _require(manifest.get("synthetic") is bool(synthetic), "Synthetic mode mismatch")
    digest = canonical_sha256(manifest)
    if expected_canonical_sha256 is not None:
        _require(_sha(expected_canonical_sha256) and digest == expected_canonical_sha256,
                 "Historical manifest canonical binding changed")
    _require(manifest.get("kind") == KIND, "Wrong historical treatment kind")
    _require(manifest.get("interpretation") == "HISTORICAL_REUSE_ORIGINAL_SELECTED_SOFT_ROW",
             "Historical interpretation changed")
    _require(manifest.get("purpose") == "EVALUATOR_ONLY_EFFICACY_OPPONENT",
             "Historical fields must remain evaluator-only")
    _require(manifest.get("patients") == list(PATIENTS), "Historical all-eight order changed")
    _require(manifest.get("available_patients") == list(AVAILABLE), "Historical V6 changed")
    _require(manifest.get("ordered_configs") == list(CONFIGS), "Original four-slot ROW policy changed")
    _require(manifest.get("selection_rule") ==
             "FIRST_MINIMUM_ON_DECLARED_TUNER_WITH_INNER_F6_THEN_REFIT_OUTER_F7",
             "Original tuner/first-minimum/refit rule changed")
    _require(manifest.get("score_tolerance") == TOLERANCE, "Historical tolerance changed")
    clip = manifest.get("clipping", {})
    _require(clip.get("producer_field") == "ONCE_CLIPPED_TO_0_1_BY_ORIGINAL_SOFT_PREDICT_ARM"
             and clip.get("consumer_rule") == "CONSUME_FIELD_WITHOUT_RECLIPPING"
             and clip.get("raw_equals_clipped_prohibited") is True,
             "Producer clipping identity changed")
    _require(manifest.get("fixed_nuisance_cache", {}).get("efficacy_opponent") is False,
             "Fixed ROW nuisance cannot masquerade as tuned efficacy opponent")
    _require(manifest.get("fresh_candidate_baseline", {}).get("historical_field_reuse") is False,
             "Historical field cannot become fresh candidate baseline")
    rows = manifest.get("rows", [])
    _require([r.get("held") for r in rows] == list(PATIENTS), "Historical row mapping changed")
    values = []
    for j, r in enumerate(rows):
        held = PATIENTS[j]
        tuner = "B1" if held == "A1" else "A1"
        _require(r.get("tuner") == tuner
                 and r.get("inner") == [p for p in PATIENTS if p not in (held, tuner)]
                 and r.get("outer") == [p for p in PATIENTS if p != held],
                 "Original F6/F7 role separation changed")
        _require(r.get("arm") == "ROW_RESIDUAL", "Wrong historical arm")
        options = r.get("options", [])
        _require(len(options) == 4, "Original four options missing")
        tuning_errors = []
        for index, o in enumerate(options):
            _require(o.get("index") == index and o.get("config") == CONFIGS[index],
                     "Original option order changed")
            t = o.get("tuning", {})
            s = t.get("score", {})
            _require(t.get("recipient") == tuner and t.get("status") == "VALIDATED"
                     and s.get("available") is True and _finite(s.get("squared_error")),
                     "Original tuner score unavailable")
            tuning_errors.append(s["squared_error"])
        chosen = min(range(4), key=tuning_errors.__getitem__)
        _require(r.get("selected_index") == chosen == SELECTED[j]
                 and r.get("selected_config") == CONFIGS[chosen],
                 "Original selected first-minimum treatment changed")
        key = r.get("selected_model_key")
        _require(isinstance(key, str) and len(key) == 20 and all(c in "0123456789abcdef" for c in key),
                 "Original selected model identity missing")
        pin = r.get("selected_payload", {})
        _require(pin.get("path") == f"{PREFIX}{key}__{held}__fields.npz"
                 and _sha(pin.get("sha256"))
                 and type(pin.get("bytes")) is int and pin["bytes"] > 0
                 and pin.get("field_key") == "field"
                 and pin.get("required_id_keys") == [],
                 "Selected original payload identity missing or fixed-cache masquerade")
        _require(r.get("selected_status") == "VALIDATED"
                 and r.get("snapshot", {}).get("metadata", {}).get("arm") == "ROW_RESIDUAL"
                 and r["snapshot"]["metadata"].get("tau") == CONFIGS[chosen]["tau"]
                 and r["snapshot"]["metadata"].get("ridge") == CONFIGS[chosen]["ridge"]
                 and r["snapshot"]["metadata"].get("reference_bank_available") is True,
                 "Original selected outer-refit snapshot changed")
        _require(type(r.get("native", {}).get("native_N")) is int and r["native"]["native_N"] > 0,
                 "Original native size missing")
        score = r.get("saved_score", {})
        _require(score.get("available") is (held in AVAILABLE), "Historical availability changed")
        if held in AVAILABLE:
            _require(all(_finite(score.get(k)) for k in
                         ("predicted_gradient", "observed_gradient", "squared_error")),
                     "Historical scalar vector missing")
            values.append(score["squared_error"])
        else:
            _require(score.get("reason") == "data_defined_primary_unavailable"
                     and score.get("native_field_available") is True,
                     "Unavailable patient field/reason changed")
    if not synthetic:
        _require(manifest.get("historical_floor") == FLOOR,
                 "Immutable stronger historical ROW floor changed")
        _require(all(abs(a-b) <= TOLERANCE for a, b in zip(values, ERRORS)),
                 "Immutable historical per-patient ROW score vector changed")
        target = manifest.get("target", {})
        _require(target.get("markers") == ["CD3D", "TRAC"]
                 and target.get("denominator") == "ENTIRE_PUBLISHED_SECTION_FEATURE_CATALOG"
                 and target.get("arithmetic") == "reportunits=5000*(CD3D+TRAC)/total; y=reportunits/5000"
                 and target.get("validity") == "finite_both_markers_and_total_gt_1",
                 "Native target semantics changed")
        provenance = manifest.get("producer_provenance", {})
        _require(provenance.get("git_head_at_freeze") ==
                 "d92d0b034d52062ef316e0b0f8c47254d27edd3b"
                 and bool(provenance.get("source_identity")),
                 "Original producer software/source provenance missing")
        for r in rows:
            p = r["held"]
            native = r["native"]
            _require(provenance.get("embedding_sha256", {}).get(p) == native["encoder"]["sha256"]
                     and provenance.get("count_sha256", {}).get(p) == native["rna"]["sha256"]
                     and provenance.get("operator_sha256", {}).get(p) == native["operator_sha256"]
                     and native["observation"]["count_source_sha256"] == native["rna"]["sha256"]
                     and native["observation"]["operator_sha256"] == native["operator_sha256"],
                     "Original producer/native source lineage join changed")
            _require(r["selected_payload"].get("sha_evidence") ==
                     "INHERITED_ORIGINAL_SELECTION_JOURNAL_DECLARATION"
                     and r["selected_payload"].get("byte_evidence") ==
                     "D144_METADATA_STAT_ONLY_PAYLOAD_UNOPENED",
                     "Selected SHA/byte evidence origin changed")
    _require(_finite(manifest.get("historical_floor"))
             and abs(sum(values)/len(values)-manifest["historical_floor"]) <= TOLERANCE,
             "Historical vector/mean inconsistency")
    return {"status": "METADATA_VALIDATED_ORIGINAL_PAYLOAD_NOT_CERTIFIED",
            "manifest_canonical_sha256": digest, "synthetic": bool(synthetic),
            "original_field_order_score_certified": False}


def _validate_payload_release(release, manifest, digest):
    _require(isinstance(release, dict) and release.get("kind") == RELEASE_KIND
             and release.get("status") == "RELEASED"
             and release.get("manifest_canonical_sha256") == digest
             and _sha(release.get("new_card_sha256"))
             and release.get("native_order_bridge_accepted") is True,
             "Original historical payload access requires a separate new-card release")
    pins = [r["selected_payload"] for r in manifest["rows"]]
    required = [{k: p[k] for k in ("path", "sha256", "bytes")} for p in pins]
    _require(release.get("historical_inputs") == required,
             "New historical payload release must lock all eight selected inputs")
    table = release.get("new_card_inputs", [])
    _require(isinstance(table, list) and all(p in table for p in required),
             "Selected inputs absent from actual new-card input table")
    _require(type(release.get("max_historical_payload_bytes")) is int
             and release["max_historical_payload_bytes"] >= sum(p["bytes"] for p in required),
             "Historical payload byte cap missing")
    return pins


class HistoricalROWComparator:
    """Private fields/truth stay here; callers receive scores and provenance only."""

    def __init__(self, native_reader, manifest, *, expected_manifest_canonical_sha256,
                 load_selected_field=None, ledger, payload_release=None, synthetic=False):
        self._manifest = copy.deepcopy(manifest)
        self._ledger = ledger
        for name in COUNTERS:
            ledger.setdefault(name, 0)
        self.metadata_receipt = validate_manifest(
            self._manifest, expected_canonical_sha256=expected_manifest_canonical_sha256,
            ledger=ledger, synthetic=synthetic)
        self._digest = self.metadata_receipt["manifest_canonical_sha256"]
        self._reader = native_reader
        self._synthetic = bool(synthetic)
        self._release = copy.deepcopy(payload_release)
        if not synthetic:
            _validate_payload_release(self._release, self._manifest, self._digest)
        _require(not synthetic or load_selected_field is not None,
                 "Synthetic protocol requires an injected tiny loader")
        self._loader = load_selected_field or self._default_loader
        self._scores = {}

    def _default_loader(self, pin, *, held, ledger):
        """Future authorized path only: bytes once, hash once, decode field once."""
        _require(not self._synthetic, "Default loader cannot execute synthetic payload paths")
        _validate_payload_release(self._release, self._manifest, self._digest)
        root = Path(self._release["repository"]).resolve()
        target = (root / pin["path"]).resolve()
        _require(target.is_relative_to(root), "Historical payload escaped released repository")
        _require(ledger["historical_payload_bytes"] + pin["bytes"] <=
                 self._release["max_historical_payload_bytes"], "Historical payload byte cap exceeded")
        _inc(ledger, "historical_payload_opens")
        raw = target.read_bytes()
        _inc(ledger, "historical_payload_bytes", len(raw))
        _require(len(raw) == pin["bytes"], "Original selected payload byte identity changed")
        _inc(ledger, "historical_payload_hash_checks")
        _require(hashlib.sha256(raw).hexdigest() == pin["sha256"],
                 "Original selected payload SHA identity changed")
        import numpy as np  # Lazy: never reached by this source-only implementation scope.
        _inc(ledger, "historical_npz_decodes")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            _inc(ledger, "historical_npz_keys_seen", len(archive.files))
            _require(pin["field_key"] in archive.files, "Original producer field key missing")
            field = archive[pin["field_key"]]
            _inc(ledger, "historical_arrays_decoded")
            _inc(ledger, "historical_array_values_decoded", int(field.size))
            _require(field.ndim == 1 and field.dtype.kind in "fiu",
                     "Original producer field must be a native numeric vector")
            field = field.copy()
        return {"field": field, "field_key": "field", "producer_clipped": True,
                "raw_field_exposed": False, "payload_verified": True,
                "path": pin["path"], "declared_native_order_bridge": True}

    def evaluate(self, held):
        """Evaluate once; no field/raw/truth appears in the returned receipt."""
        _require(held in PATIENTS, "Unknown historical patient")
        if held in self._scores:
            _inc(self._ledger, "historical_cache_hits")
            return copy.deepcopy(self._scores[held])
        row = self._manifest["rows"][PATIENTS.index(held)]
        image = self._reader.image(held)
        _inc(self._ledger, "historical_truth_requests")
        truth = self._reader.evaluation_truth(held)  # Frozen count/target/native joins first.
        _inc(self._ledger, "historical_report_requests")
        report = self._reader.report(held)
        packet = self._loader(copy.deepcopy(row["selected_payload"]), held=held, ledger=self._ledger)
        _require(packet.get("payload_verified") is True
                 and packet.get("path") == row["selected_payload"]["path"]
                 and packet.get("field_key") == "field"
                 and packet.get("producer_clipped") is True
                 and packet.get("raw_field_exposed") is False,
                 "Selected-field packet treatment identity changed")
        field = packet["field"]
        ids = tuple(image["native_ids"])
        _require(tuple(truth["native_ids"]) == ids, "Frozen evaluation truth native order changed")
        _require(len(ids) == row["native"]["native_N"] == len(field),
                 "Original selected field/native length join failed")
        if "native_ids" in packet:
            _require(tuple(packet["native_ids"]) == ids, "Original selected field native ID order changed")
            order = "EXACT_PAYLOAD_NATIVE_IDS"
        else:
            _require(packet.get("declared_native_order_bridge") is True,
                     "Original selected field has no accepted producer native-order bridge")
            order = "DECLARED_PRODUCER_LINEAGE_AND_NATIVE_LENGTH_NO_INDEPENDENT_PAYLOAD_IDS"
        _require(all(_finite(float(x)) and 0 <= float(x) <= 1 for x in field),
                 "Original once-clipped producer field invalid; consumer cannot reclip")
        _inc(self._ledger, "historical_fields_loaded")
        _inc(self._ledger, "historical_native_order_checks")
        score = self._score(field, report, truth)
        saved = row["saved_score"]
        _require(score["available"] == saved["available"], "Historical availability join changed")
        if saved["available"]:
            for name in ("predicted_gradient", "observed_gradient", "squared_error"):
                _inc(self._ledger, "historical_score_checks")
                _require(abs(score[name]-saved[name]) <= TOLERANCE,
                         f"Original historical {held} {name} identity changed")
        else:
            _require(score.get("reason") == saved["reason"], "Historical unavailable reason changed")
        _inc(self._ledger, "historical_patients_evaluated")
        result = {"held": held, "score": score,
                  "metadata": {"interpretation": self._manifest["interpretation"],
                               "selected_index": row["selected_index"],
                               "selected_config": row["selected_config"],
                               "selected_model_key": row["selected_model_key"],
                               "selected_payload": row["selected_payload"],
                               "native_order_check": order,
                               "producer_once_clipped": True, "consumer_clip_calls": 0,
                               "original_raw_exposed": False, "evaluator_only": True}}
        self._scores[held] = copy.deepcopy(result)
        return result

    def _score(self, field, report, truth):
        """Frozen native floating arithmetic; no centering, absolute beta, or reclip."""
        if not report["available"]:
            return {"available": False, "reason": "data_defined_primary_unavailable",
                    "prediction_available": report["operator"] is not None,
                    "native_field_available": True}
        if self._synthetic:
            a = report["operator"]
            predicted = 5000.0*sum(w*x for w, x in zip(a, field))
            observed = 5000.0*sum(w*x for w, x in zip(a, truth["y_fraction"]) if w != 0)
        else:
            import numpy as np
            a = np.asarray(report["operator"], float)
            need = a != 0
            predicted = 5000.0*float(a @ np.asarray(field, float))
            observed = 5000.0*float(a[need] @ np.asarray(truth["y_fraction"], float)[need])
        _require(abs(observed-float(report["observation"]["relative_depth_gradient"])) <= TOLERANCE,
                 "Original target arithmetic/current measurement bridge changed")
        return {"available": True, "predicted_gradient": predicted,
                "observed_gradient": observed, "squared_error": (predicted-observed)**2,
                "prediction_available": True}

    def certify_all(self):
        """Must complete before fresh Engine creation; vector and mean both locked."""
        receipts = {p: self.evaluate(p) for p in PATIENTS}
        scores = {p: receipts[p]["score"] for p in PATIENTS}
        available = [p for p in PATIENTS if scores[p]["available"]]
        _require(available == list(AVAILABLE), "Historical rescored V6 changed")
        mean = sum(scores[p]["squared_error"] for p in available)/len(available)
        _inc(self._ledger, "historical_score_checks")
        _require(abs(mean-self._manifest["historical_floor"]) <= TOLERANCE,
                 "Immutable stronger historical ROW floor changed")
        return {"scores": scores, "available_patients": available, "mean": mean,
                "metadata": {"status": "SYNTHETIC_PROTOCOL_CERTIFIED" if self._synthetic else
                                         "ORIGINAL_HISTORICAL_FIELDS_RESCORED_CERTIFIED",
                             "manifest_canonical_sha256": self._digest,
                             "interpretation": self._manifest["interpretation"],
                             "patient_receipts": {p: receipts[p]["metadata"] for p in PATIENTS},
                             "raw_fields_exposed": False, "evaluator_only": True}}
