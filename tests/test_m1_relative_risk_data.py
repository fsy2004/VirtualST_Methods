"""One bounded D133 adapter check: eight charged mock model attempts, no real data."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from src import m1_relative_risk_data as data


REGISTERED_ATTEMPTS = []
HOOK_CALLS = {"prepare": 0, "fit": 0, "predict": 0, "load_images": 0, "load_truths": 0}


def register(label):
    if len(REGISTERED_ATTEMPTS) >= 8:
        raise AssertionError("D133 C eight-attempt budget exhausted")
    REGISTERED_ATTEMPTS.append(label)


def sources():
    images, truths = {}, {}
    for p in data.SECTIONS:
        images[p] = data.ImagePatient(p, np.zeros((3, 768)), np.full(3, np.nan),
            np.zeros(3, bool), np.zeros(3, bool), np.zeros(3, bool), np.ones(3, bool))
        truths[p] = data.FitTruth(p, np.full(3, .1), np.ones(3, bool), None, False)
    return images, truths


def fake_prepare(images, truths):
    HOOK_CALLS["prepare"] += 1
    if tuple(images) != tuple(sorted(images)) or set(images) != set(truths):
        raise AssertionError("Preparation must receive exact sorted F only")
    n = len(images)
    return SimpleNamespace(images=dict(images), truths=dict(truths), counters={
        "PCA_fits": 1, "reference_preparation_attempts": n+1,
        "image_bank_preparations": n+1, "lloyd_updates": 20*(n+1)})


def fake_fit(prep, arm, tau, ridge):
    HOOK_CALLS["fit"] += 1
    if (arm, tau, ridge) != ("ROW_RESIDUAL", .5, .01):
        raise AssertionError("Fixed baseline policy changed")
    n = len(prep.images)
    prep.counters.update(supervised_fits=1, coupling_requests=n, row_closed_form_calls=n)
    return SimpleNamespace(patients=tuple(prep.images), arm=arm, tau=tau,
        ridge=ridge, status="CONVERGED", counters={"supervised_fits": 999,
        "PCA_fits": 999}, diagnostics={})


def fake_predict(model, image):
    HOOK_CALLS["predict"] += 1
    if not isinstance(image, data.ImagePatient) or image.patient in model.patients:
        raise AssertionError("Only outside stored image may reach prediction")
    return {"field": np.array([.2, .3, .4]), "raw_field": np.array([-1., 2., 3.]),
        "unclipped_field": np.array([-.1, .3, 1.2]), "row_field": np.array([.05]*3),
        "diagnostics": {"status": "CONVERGED", "counters": {
            "deployment_coupling_requests": 1, "row_closed_form_calls": 1}}}


class AdapterTests(unittest.TestCase):
    def test_strict_crossfit_complete_fields_cache_and_input_guards(self):
        images, truths = sources()
        events, prepared = [], []
        def observe(event, detail):
            events.append(event)
            if event == "before_prepare":
                register("strict:" + ",".join(detail["fitting"]))
        def prepare(images_F, truths_F):
            prepared.append(tuple(images_F))
            return fake_prepare(images_F, truths_F)
        provider = data.BaselineProvider(images, truths, observe)
        F = ("H1", "C1", "B1", "A1")  # C/H report-unavailable native rows stay.
        with patch.object(data, "prepare_fold", prepare), patch.object(data, "fit_arm", fake_fit), patch.object(data, "predict_arm", fake_predict):
            fields = provider.crossfit(F)
            self.assertEqual(tuple(fields), tuple(sorted(F)))
            self.assertEqual(set(prepared), {tuple(sorted(set(F)-{p})) for p in F})
            for p, field in fields.items():
                np.testing.assert_array_equal(field, [.2, .3, .4])
                self.assertNotIn(p, next(k for k in provider.models if p not in k))
            full = provider.model(F)
            self.assertEqual(full.patients, tuple(sorted(F)))
            packet = provider.predict(F, "G2")
            self.assertIs(packet, provider.predict(tuple(sorted(F)), "G2"))
            np.testing.assert_array_equal(packet["raw_field"], [-1, 2, 3])
            # Target truth is absent from prediction and cannot change the cached field.
            provider.truths["G2"] = object()
            self.assertIs(packet, provider.predict(F, "G2"))
            before = provider.stats()
            self.assertEqual(before["baseline_fit_attempts"], 5)
            self.assertEqual(before["PCA_fits"], 5)
            self.assertEqual(before["supervised_fits"], 5)  # Never add model's 999 delta.
            self.assertEqual(before["reference_preparation_attempts"], 21)
            self.assertEqual(before["lloyd_updates"], 420)
            self.assertEqual(before["baseline_training_recipient_packets"], 16)
            self.assertEqual(before["baseline_prediction_calls"], 5)
            self.assertEqual(before["baseline_predictions_requested"], 7)
            self.assertEqual(before["baseline_prediction_cache_hits"], 2)
            self.assertEqual(before["row_closed_form_calls"], 21)
            self.assertEqual(events.count("before_fit"), 5)
            self.assertEqual(events.count("before_prepare"), 5)
            self.assertEqual(events.count("before_predict"), 5)
            self.assertEqual(events.count("after_prepare"), 5)
            with self.assertRaises(ValueError):
                provider.predict(F, "A1")
            replacement, _ = sources()
            provider.images["G2"] = replacement["G2"]
            with self.assertRaises(ValueError):
                provider.predict(F, "G2")
            provider.images["G2"] = images["G2"]
            self.assertEqual(provider.stats()["baseline_fit_attempts"], 5)
            def failed_prediction(model, image):
                result = fake_predict(model, image)
                result["field"] = None
                result["diagnostics"]["status"] = "NUMERICAL_UNAVAILABLE"
                return result
            with patch.object(data, "predict_arm", failed_prediction):
                with self.assertRaises(data.BaselineFailure):
                    provider.predict(F, "D1")
                with self.assertRaises(data.BaselineFailure):
                    provider.predict(F, "D1")
            after = provider.stats()
            self.assertEqual(after["baseline_prediction_calls"], 6)
            self.assertEqual(after["baseline_predictions_returned_unique"], 6)
            self.assertEqual(after["row_closed_form_calls"], 22)
            self.assertEqual(after["failed_prediction_slots"], 1)
            self.assertTrue(any(e["status"] == "FAILED" and e["called"]
                                for e in provider.prediction_journal))
            self.assertTrue(all(e["status"] == "ACCEPTED" for e in provider.fit_journal))

    def test_numerical_fit_failure_counted_preserved_and_not_retried(self):
        images, truths = sources()
        def observe(event, detail):
            if event == "before_prepare":
                register("failed_model")
        provider = data.BaselineProvider(images, truths, observe)
        def failed_fit(prep, *policy):
            model = fake_fit(prep, *policy)
            model.status = "NUMERICAL_UNAVAILABLE"
            return model
        with patch.object(data, "prepare_fold", fake_prepare), patch.object(data, "fit_arm", failed_fit):
            with self.assertRaises(data.BaselineFailure):
                provider.model(("A1", "B1", "C1"))
            with self.assertRaises(data.BaselineFailure):
                provider.model(("C1", "B1", "A1"))
        stats = provider.stats()
        self.assertEqual(stats["baseline_fit_attempts"], 1)
        self.assertEqual(stats["baseline_fit_calls"], 1)
        self.assertEqual(stats["supervised_fits"], 1)
        self.assertEqual(stats["baseline_fits_accepted"], 0)
        self.assertEqual(provider.fit_journal[0]["status"], "FAILED")
        self.assertEqual(len(provider.models), 1)
        self.assertEqual(len(provider.preparations), 1)

    def test_prepare_guard_failure_is_journaled_before_any_old_work(self):
        images, truths = sources()
        events = []
        def guard(event, detail):
            events.append(event)
            if event == "before_prepare":
                register("guard_rejected")
                raise RuntimeError("registered guard rejection")
        provider = data.BaselineProvider(images, truths, guard)
        with patch.object(data, "prepare_fold", side_effect=AssertionError("guard bypass")):
            with self.assertRaisesRegex(RuntimeError, "guard rejection"):
                provider.model(("A1", "B1", "C1"))
        self.assertEqual(events, ["before_prepare", "prepare_failed", "fit_failed"])
        self.assertEqual(provider.stats()["baseline_preparation_calls"], 0)
        self.assertEqual(provider.stats()["baseline_fit_calls"], 0)
        self.assertEqual(provider.stats()["baseline_fit_attempts"], 1)
        self.assertEqual(provider.preparation_journal[0]["status"], "FAILED")
        self.assertEqual(provider.fit_journal[0]["status"], "FAILED")

    def test_invalid_model_attempt_is_counted(self):
        images, truths = sources()
        provider = data.BaselineProvider(images, truths)
        register("invalid_size_two")
        with self.assertRaises(ValueError):
            provider.model(("A1", "B1"))
        self.assertEqual(provider.stats()["baseline_fit_attempts"], 1)
        self.assertEqual(provider.stats()["baseline_preparation_calls"], 0)
        self.assertEqual(provider.fit_journal[0]["status"], "FAILED")

    def test_new_card_only_fresh_receipt_and_wrappers_without_numeric_reads(self):
        card = {"status": "FROZEN_BEFORE_RNA", "kind":
            "ADAPTIVE_PATIENT_HELDOUT_RELATIVE_RISK_CORRECTION", "sections": list(data.SECTIONS),
            "markers": ["CD3D", "TRAC"], "scale": 5000, "invocations": 1,
            "source_locks": {"AGENTS.md": "a"*64}}
        fake_path = Path(data.ROOT)/"protocols"/"mock_new_card.json"
        def image_loader(card):
            HOOK_CALLS["load_images"] += 1
            return {}, {}, {}
        def truth_loader(path, card, geometry, reports):
            HOOK_CALLS["load_truths"] += 1
            return {}, {}
        with patch.object(Path, "read_text", return_value=json.dumps(card)), patch.object(data.old_data, "digest", return_value="a"*64), patch.object(data.old_data, "load_images", image_loader), patch.object(data.old_data, "load_truths", truth_loader):
            path, receipt = data.validate_card(fake_path)
            self.assertEqual(data.load_images(receipt), ({}, {}, {}))
            self.assertEqual(data.load_truths(path, receipt, {}, {}), ({}, {}))
            with self.assertRaises(ValueError):
                data.load_images(dict(receipt))
            with self.assertRaises(ValueError):
                data.old_data.validate_card(fake_path)
            receipt["scale"] = 10000
            with self.assertRaises(ValueError):
                data.load_images(receipt)
        for changed in ({"kind": "ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON"},
                        {"invocations": True}, {"source_locks": {}},
                        {"sections": list(reversed(data.SECTIONS))}):
            with patch.object(Path, "read_text", return_value=json.dumps({**card, **changed})):
                with self.assertRaises(ValueError):
                    data.validate_card(fake_path)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AdapterTests))
    print(json.dumps({"registered_mock_baseline_model_attempts": len(REGISTERED_ATTEMPTS),
                      "registered_attempts": REGISTERED_ATTEMPTS, "hook_calls": HOOK_CALLS,
                      "real_scientific_inputs": 0, "real_models": 0}, sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
