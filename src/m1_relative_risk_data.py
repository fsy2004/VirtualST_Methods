"""D133 new-card loading and strict fixed-policy ROW baseline packets.

No scientific input is read at import or provider construction. Numeric loaders
require this module's freshly revalidated new-card receipt. Baseline fitting is
performed only by explicit provider calls, with root guard/observer callbacks.
"""
from pathlib import Path
from hashlib import sha256
import json
import re

import numpy as np
from src import m1_soft_reference_data as old_data
from src.m1_soft_reference_learner import (
    ImagePatient, FitTruth, prepare_fold, fit_arm, predict_arm,
    model_snapshot as old_model_snapshot,
)

ROOT = old_data.ROOT
SECTIONS = tuple(old_data.SECTIONS)
FIXED_POLICY = ("ROW_RESIDUAL", .5, .01)
_SOURCE_PATHS = (Path(__file__).resolve(),
                 Path(old_data.__file__).resolve(),
                 Path(__file__).resolve().with_name("m1_soft_reference_learner.py"))


class BaselineFailure(RuntimeError):
    """A preserved failed slot; callers must not silently retry it."""


class _ValidatedCard(dict):
    def __init__(self, data, path):
        super().__init__(data)
        self._validated_path = path


def validate_card(card_path):
    """Validate only the NEW D133 kind; never change the historical validator."""
    path = Path(card_path).resolve()
    card = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(card, dict) or
            card.get("status") != "FROZEN_BEFORE_RNA" or
            card.get("kind") != "ADAPTIVE_PATIENT_HELDOUT_RELATIVE_RISK_CORRECTION" or
            card.get("sections") != list(SECTIONS) or
            card.get("markers") != ["CD3D", "TRAC"] or
            type(card.get("scale")) is not int or card["scale"] != 5000 or
            type(card.get("invocations")) is not int or card["invocations"] != 1):
        raise ValueError("Exact prospective D133 new card required")
    locks = card.get("source_locks")
    if not isinstance(locks, dict) or not locks:
        raise ValueError("Nonempty exact source_locks required")
    root = Path(ROOT).resolve()
    for rel, expected in locks.items():
        if (not isinstance(rel, str) or not rel or
                not isinstance(expected, str) or
                re.fullmatch(r"[0-9a-f]{64}", expected) is None):
            raise ValueError("Malformed source lock")
        source = (root / rel).resolve()
        if not source.is_relative_to(root):
            raise ValueError("Source lock must stay inside repository:" + rel)
        if old_data.digest(source) != expected:
            raise ValueError("Source lock mismatch:" + rel)
    return path, _ValidatedCard(card, path)


def _revalidate(card, card_path=None):
    if not isinstance(card, _ValidatedCard):
        raise ValueError("Use the card returned by new validate_card first")
    path = card._validated_path
    if card_path is not None and Path(card_path).resolve() != path:
        raise ValueError("Validated card path changed")
    _, current = validate_card(path)
    if current != card:
        raise ValueError("Validated card content changed")
    return path


def load_images(card):
    """Revalidate metadata/locks, then delegate all-eight pre-RNA image joins."""
    _revalidate(card)
    return old_data.load_images(card)


def load_truths(card_path, card, geometry, reports):
    """Root-only numeric release through the same freshly revalidated card."""
    path = _revalidate(card, card_path)
    return old_data.load_truths(path, card, geometry, reports)


def _source_hashes():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in _SOURCE_PATHS}


def _json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


class BaselineProvider:
    """Whole-object, exact-F cache for ROW_RESIDUAL(.5,.01), with no retuning.

    Public caches use sorted fitting tuples; prediction keys are (F, recipient).
    One immutable source/policy fingerprint scopes every cache. A failed slot is
    retained and cannot be executed again by this provider. Callbacks receive
    (event: str, detail: dict), with small journals/counters and no arrays/truth.
    """
    def __init__(self, images, truths, callback=None):
        self.images, self.truths = dict(images), dict(truths)
        if not self.images or not set(self.truths).issubset(self.images):
            raise ValueError("Known fitting truths and image-only recipients required")
        for p, image in self.images.items():
            if not isinstance(image, ImagePatient) or p != image.patient:
                raise ValueError("Image keys must identify stored ImagePatient objects")
        for p, truth in self.truths.items():
            if not isinstance(truth, FitTruth) or p != truth.patient:
                raise ValueError("Truth keys must identify stored FitTruth objects")
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self.callback = callback
        self._source_images, self._source_truths = dict(self.images), dict(self.truths)
        self._source_hashes = _source_hashes()
        self._policy = FIXED_POLICY
        self.source_config_key = _json_hash({"policy": self._policy,
                                             "sources": self._source_hashes})
        self.models, self.preparations, self.predictions = {}, {}, {}
        self.preparation_journal, self.fit_journal, self.prediction_journal = [], [], []
        self.callback_journal = []
        self._failed_models, self._failed_predictions = {}, {}
        self._model_requests = 0

    def _canonical(self, fitting, minimum=3):
        if isinstance(fitting, (str, bytes)):
            raise ValueError("fitting must be distinct patient IDs, not a string")
        values = tuple(fitting)
        if (any(not isinstance(p, str) or not p for p in values) or
                len(set(values)) != len(values) or len(values) < minimum):
            raise ValueError("Distinct fitting patients and minimum size required")
        key = tuple(sorted(values))
        if not set(key).issubset(self._source_truths):
            raise ValueError("Fitting patient lacks its stored truth/image")
        self._guard_identity(key)
        return key

    def _guard_identity(self, fitting=(), recipient=None):
        if (self._policy != ("ROW_RESIDUAL", .5, .01) or
                _source_hashes() != self._source_hashes or
                self.source_config_key != _json_hash({"policy": self._policy,
                                                      "sources": self._source_hashes})):
            raise ValueError("Baseline source/config changed; cache reuse forbidden")
        if set(self.images) != set(self._source_images):
            raise ValueError("Image identity set changed")
        for p, original in self._source_images.items():
            if self.images[p] is not original:
                raise ValueError("Same-ID image substitution forbidden:" + p)
        for p in fitting:
            if self.truths.get(p) is not self._source_truths[p]:
                raise ValueError("Same-ID fitting truth substitution forbidden:" + p)
        if recipient is not None and recipient not in self._source_images:
            raise ValueError("Unknown image-only recipient")

    def _entry(self, operation, fitting=(), recipient=None):
        return {"operation": operation, "fitting": list(fitting),
                "fitting_sha256": _json_hash(list(fitting)),
                "source_config_key": self.source_config_key,
                "policy": {"arm": self._policy[0], "tau": .5, "ridge": .01},
                "recipient": recipient, "status": "STARTED", "called": False}

    def _notify(self, event, entry):
        hook = {"event": event, "status": "STARTED"}
        self.callback_journal.append(hook)
        detail = {**entry, "stats": self.stats()}
        try:
            if self.callback is not None:
                self.callback(event, detail)
            hook["status"] = "RETURNED"
        except Exception as exc:
            hook.update(status="FAILED", error=type(exc).__name__ + ":" + str(exc)[:500])
            raise

    def _failure(self, event, entry, exc):
        entry.update(status="FAILED", error_type=type(exc).__name__,
                     error=str(exc)[:500])
        try:
            self._notify(event, entry)
        except Exception as observer_error:
            entry["failure_callback_error"] = (type(observer_error).__name__ + ":" +
                                               str(observer_error)[:500])

    def model(self, fitting):
        """Prepare/refit ALL baseline nuisances on exactly F, minimum three."""
        self._model_requests += 1
        try:
            key = self._canonical(fitting)
        except Exception as exc:
            entry = self._entry("model_validation")
            self.fit_journal.append(entry)
            self._failure("fit_failed", entry, exc)
            raise
        if key in self._failed_models:
            raise BaselineFailure("Preserved failed baseline slot:" + ",".join(key))
        if key in self.models:
            return self.models[key]
        fit_entry = self._entry("fit", key)
        self.fit_journal.append(fit_entry)  # Before either prepare or fit.
        prep_entry = self._entry("prepare", key)
        prep_entry["maximum_work"] = {"PCA_fits": 1,
            "reference_preparation_attempts": len(key)+1,
            "lloyd_updates": 20*(len(key)+1)}
        self.preparation_journal.append(prep_entry)
        stage = "prepare"
        try:
            self._notify("before_prepare", prep_entry)
            prep_entry["called"] = True
            prep = prepare_fold({p: self._source_images[p] for p in key},
                                {p: self._source_truths[p] for p in key})
            self.preparations[key] = prep
            prep_entry.update(status="RETURNED", counters=dict(prep.counters))
            self._notify("after_prepare", prep_entry)
            stage = "fit"
            fit_entry["maximum_work"] = {"supervised_fits": 1,
                                         "coupling_requests": len(key)}
            self._notify("before_fit", fit_entry)
            fit_entry["called"] = True
            model = fit_arm(prep, *self._policy)
            self.models[key] = model
            fit_entry.update(status="RETURNED", model_status=model.status,
                             counters=dict(prep.counters))
            self._notify("after_fit", fit_entry)
            if (model.status != "CONVERGED" or tuple(model.patients) != key or
                    (model.arm, model.tau, model.ridge) != self._policy):
                raise BaselineFailure("Fixed-policy baseline returned invalid/numerical status:" +
                                      str(model.status))
            fit_entry["status"] = "ACCEPTED"
            return model
        except Exception as exc:
            self._failed_models[key] = fit_entry
            if key in self.preparations:
                fit_entry["counters"] = dict(self.preparations[key].counters)
            if stage == "prepare":
                self._failure("prepare_failed", prep_entry, exc)
            self._failure("fit_failed", fit_entry, exc)
            raise

    def predict(self, fitting, recipient):
        """Complete old packet from stored ImagePatient; no query/target RNA API."""
        entry = self._entry("predict", recipient=recipient if isinstance(recipient, str) else None)
        self.prediction_journal.append(entry)  # Includes cache hits/invalid requests.
        key = None
        try:
            fitting = self._canonical(fitting)
            entry.update(fitting=list(fitting), fitting_sha256=_json_hash(list(fitting)))
            if not isinstance(recipient, str) or recipient in fitting:
                raise ValueError("Prediction recipient must be outside F")
            self._guard_identity(fitting, recipient)
            key = (fitting, recipient)
            if key in self._failed_predictions:
                raise BaselineFailure("Preserved failed baseline prediction slot")
            if key in self.predictions:
                entry["status"] = "CACHE_HIT"
                return self.predictions[key]
            model = self.model(fitting)
            entry["maximum_work"] = {"deployment_coupling_requests": 1}
            self._notify("before_predict", entry)
            entry["called"] = True
            packet = predict_arm(model, self._source_images[recipient])
            self.predictions[key] = packet  # Preserve returned failed diagnostics too.
            entry.update(status="RETURNED", counters=dict(packet.get("diagnostics", {}).get("counters", {})),
                         prediction_status=packet.get("diagnostics", {}).get("status"))
            self._notify("after_predict", entry)
            field = packet.get("field")
            if (not isinstance(field, np.ndarray) or
                    field.shape != (len(self._source_images[recipient].embeddings),) or
                    not np.isfinite(field).all() or np.any((field < 0) | (field > 1)) or
                    entry["prediction_status"] != "CONVERGED"):
                raise BaselineFailure("Complete bounded clipped baseline field unavailable")
            entry["status"] = "ACCEPTED"
            return packet
        except Exception as exc:
            if key is not None and entry["status"] != "CACHE_HIT":
                self._failed_predictions[key] = entry
            self._failure("predict_failed", entry, exc)
            raise

    def crossfit(self, fitting):
        """B_p from separately prepared/fitted F\\p; C/H native roles retained."""
        key = self._canonical(fitting, minimum=4)
        return {p: self.predict(tuple(j for j in key if j != p), p)["field"]
                for p in key}

    def model_snapshot(self, fitting):
        """Use the original deployment-only source function; normal cache rules."""
        return old_model_snapshot(self.model(fitting))

    def stats(self):
        """Aggregate each preparation and unique prediction ONCE, never model deltas."""
        preparation, prediction = {}, {}
        for prep in self.preparations.values():
            for name, value in prep.counters.items():
                preparation[name] = preparation.get(name, 0) + int(value)
        for packet in self.predictions.values():
            for name, value in packet.get("diagnostics", {}).get("counters", {}).items():
                prediction[name] = prediction.get(name, 0) + int(value)
        totals = dict(preparation)
        for name, value in prediction.items():
            totals[name] = totals.get(name, 0) + value
        return {**totals, "model_requests": self._model_requests,
                "baseline_preparation_attempts": len(self.preparation_journal),
                "baseline_preparation_calls": sum(e["called"] for e in self.preparation_journal),
                "baseline_preparations_returned": len(self.preparations),
                "baseline_fit_attempts": len(self.fit_journal),
                "baseline_fit_calls": sum(e["called"] for e in self.fit_journal),
                "baseline_fits_accepted": sum(e["status"] == "ACCEPTED" for e in self.fit_journal),
                "baseline_predictions_requested": len(self.prediction_journal),
                "baseline_prediction_calls": sum(e["called"] for e in self.prediction_journal),
                "baseline_predictions_returned_unique": len(self.predictions),
                "baseline_prediction_cache_hits": sum(e["status"] == "CACHE_HIT" for e in self.prediction_journal),
                "baseline_training_recipient_packets": preparation.get("coupling_requests", 0),
                "baseline_ROW_coupling_requests": (preparation.get("coupling_requests", 0) +
                                                    prediction.get("deployment_coupling_requests", 0)),
                "preparation_counters": preparation, "prediction_counters": prediction,
                "failed_model_slots": len(self._failed_models),
                "failed_prediction_slots": len(self._failed_predictions),
                "callback_events": len(self.callback_journal)}
