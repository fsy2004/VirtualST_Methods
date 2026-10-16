"""Tiny persisted-file/provider fixtures under ignored work; no real truth data."""

import json
from pathlib import Path
import tempfile
import unittest

from virtualst.method_construction_20261016.query_pilot_v001.barrier import (
    BarrierViolation, HeldTruthGate, PredictionBarrier,
)


class OpaqueProviderResult:
    def __repr__(self):
        raise AssertionError("gate must not inspect or display provider data")

    def __iter__(self):
        raise AssertionError("gate must not traverse provider data")


class PersistedBarrierChecks(unittest.TestCase):
    def setUp(self):
        parent = Path("work/method_construction_20261016/query_pilot_v001/barrier_fixtures")
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "exclusive_outputs"
        self.output.mkdir()
        self.paths = {}
        for name, content in (("model.json", b'{"model":"constructed"}'),
                              ("model.npz", b"constructed parameter bytes"),
                              ("mu_A1.npz", b"constructed common mean field"),
                              ("forecast_E1.npz", b"constructed raw and primary field"),
                              ("forecast_H1.npz", b"constructed unrelated field")):
            path = self.output / name
            path.write_bytes(content)
            self.paths[name] = path
        self.calls = []
        self.result = OpaqueProviderResult()

        def provider(case_id):
            self.calls.append(case_id)
            return self.result

        self.barrier = PredictionBarrier(self.output, ("common_mean",),
                                        ("mu:A1", "forecast:E1", "forecast:H1"))
        self.gate = HeldTruthGate(self.barrier, provider)

    def register_complete(self):
        self.barrier.register_model("common_mean", (self.paths["model.json"], self.paths["model.npz"]))
        self.barrier.register_field("mu:A1", (self.paths["mu_A1.npz"],))
        self.barrier.register_field("forecast:E1", (self.paths["forecast_E1.npz"],))
        self.barrier.register_field("forecast:H1", (self.paths["forecast_H1.npz"],))

    def test_constructors_registration_and_sealing_never_call_provider(self):
        self.assertEqual(self.calls, [])
        self.register_complete()
        self.assertEqual(self.calls, [])
        receipt = self.barrier.seal()
        self.assertEqual(self.calls, [])
        self.assertEqual(receipt, self.output / "prediction_barrier.json")
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertEqual(set(payload["models"]), {"common_mean"})
        self.assertEqual(set(payload["fields"]), {"mu:A1", "forecast:E1", "forecast:H1"})
        self.assertEqual(len(payload["models"]["common_mean"]), 2)
        self.assertTrue(payload["limitations"])
        for records in (payload["models"], payload["fields"]):
            for files in records.values():
                for record in files:
                    self.assertGreater(record["bytes"], 0)
                    self.assertEqual(len(record["sha256"]), 64)

    def test_nonexistent_empty_or_incomplete_artifacts_deny_early_truth(self):
        with self.assertRaises(BarrierViolation):
            self.barrier.register_model("common_mean", (self.output / "missing.npz",))
        empty = self.output / "empty.json"
        empty.write_bytes(b"")
        with self.assertRaisesRegex(BarrierViolation, "nonempty"):
            self.barrier.register_model("common_mean", (empty,))
        self.barrier.register_model("common_mean", (self.paths["model.json"],))
        with self.assertRaisesRegex(BarrierViolation, "exact"):
            self.barrier.seal()
        with self.assertRaisesRegex(BarrierViolation, "sealed"):
            self.gate.read("E1")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.gate.actual_provider_reads, 0)
        self.assertFalse((self.output / "prediction_barrier.json").exists())

    def test_registered_file_tamper_or_missing_anywhere_denies_before_provider(self):
        self.register_complete()
        self.barrier.seal()
        original = self.paths["model.json"].read_bytes()
        self.paths["model.json"].write_bytes(b"modified model")
        with self.assertRaisesRegex(BarrierViolation, "changed"):
            self.gate.read("E1")
        self.assertEqual(self.calls, [])
        self.paths["model.json"].write_bytes(original)
        self.assertIs(self.gate.read("E1"), self.result)
        # Missing H1 field blocks even F1 truth: EVERY registered file is checked.
        self.paths["forecast_H1.npz"].unlink()
        with self.assertRaises(BarrierViolation):
            self.gate.read("F1")
        self.assertEqual(self.calls, ["E1"])
        self.assertEqual(self.gate.actual_provider_reads, 1)

    def test_receipt_tamper_itself_denies_truth(self):
        self.register_complete()
        receipt = self.barrier.seal()
        receipt.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(BarrierViolation, "receipt"):
            self.gate.read("E1")
        self.assertEqual(self.calls, [])

    def test_change_between_registration_and_seal_is_not_silently_adopted(self):
        self.register_complete()
        self.paths["forecast_H1.npz"].write_bytes(b"new unregistered forecast version")
        with self.assertRaisesRegex(BarrierViolation, "changed"):
            self.barrier.seal()
        self.assertFalse(self.barrier.sealed)
        self.assertFalse(self.barrier.receipt_path.exists())
        with self.assertRaisesRegex(BarrierViolation, "sealed"):
            self.gate.read("H1")
        self.assertEqual(self.calls, [])

    def test_only_held_roles_allowed_and_audit_orders_seal_verify_before_reads(self):
        self.register_complete()
        self.barrier.seal()
        for case_id in ("A1", "B1", "C1", "D1", "G1", "unknown"):
            with self.assertRaises(PermissionError):
                self.gate.read(case_id)
        self.assertEqual(self.calls, [])
        for case_id in ("E1", "F1", "G2", "H1"):
            self.assertIs(self.gate.read(case_id), self.result)
        self.assertEqual(self.calls, ["E1", "F1", "G2", "H1"])
        self.assertEqual(self.gate.actual_provider_reads, 4)
        events = self.barrier.audit_snapshot()
        sealed = next(event["index"] for event in events if event["event"] == "barrier_sealed")
        starts = [event for event in events if event["event"] == "provider_read_started"]
        verified = [event for event in events if event["event"] == "artifacts_verified"]
        self.assertEqual(len(starts), 4)
        self.assertEqual(len(verified), 8)
        returns = [event for event in events if event['event'] == 'provider_read_returned']
        self.assertEqual(len(returns), 4)
        for index, (start, returned) in enumerate(zip(starts, returns)):
            before, after = verified[2*index:2*index+2]
            self.assertLess(sealed, before['index'])
            self.assertLess(before['index'], start['index'])
            self.assertLess(start['index'], after['index'])
            self.assertLess(after['index'], returned['index'])
            self.assertEqual(start['case_id'], returned['case_id'])
            self.assertEqual(before['files_verified'], 5)
            self.assertEqual(after['files_verified'], 5)
        self.assertEqual(self.gate.provider_read_case_ids, tuple(self.calls))
        self.assertNotIn("provider_result", json.dumps(events))

    def test_output_confinement_and_fixed_required_sets(self):
        outside = self.root / "outside.npz"
        outside.write_bytes(b"constructed outside output namespace")
        with self.assertRaisesRegex(BarrierViolation, "output"):
            self.barrier.register_model("common_mean", (outside,))
        with self.assertRaisesRegex(BarrierViolation, "output"):
            self.barrier.register_model("common_mean", ("../outside.npz",))
        with self.assertRaises(ValueError):
            self.barrier.register_model("not_required", (self.paths["model.json"],))
        with self.assertRaises(AttributeError):
            self.barrier.required_field_ids = ("mu:A1",)
        with self.assertRaises(ValueError):
            PredictionBarrier(self.output, ("model", "model"), ("field",))
        self.assertEqual(self.calls, [])

    def test_seal_and_registration_cannot_overwrite_existing_receipt(self):
        self.register_complete()
        receipt = self.barrier.seal()
        original = receipt.read_bytes()
        with self.assertRaises(FileExistsError):
            self.barrier.seal()
        with self.assertRaisesRegex(BarrierViolation, "sealed"):
            self.barrier.register_field("forecast:E1", (self.paths["forecast_E1.npz"],))
        other = PredictionBarrier(self.output, ("common_mean",), ("field",))
        other.register_model("common_mean", (self.paths["model.json"],))
        other.register_field("field", (self.paths["mu_A1.npz"],))
        with self.assertRaises(FileExistsError):
            other.seal()
        self.assertEqual(receipt.read_bytes(), original)
        self.assertEqual(self.calls, [])

    def test_provider_failure_counts_actual_invocation_and_propagates(self):
        self.register_complete()
        self.barrier.seal()

        def failed_provider(case_id):
            self.calls.append(case_id)
            raise LookupError("constructed provider failure")

        gate = HeldTruthGate(self.barrier, failed_provider)
        with self.assertRaises(LookupError):
            gate.read("E1")
        self.assertEqual(gate.actual_provider_reads, 1)
        self.assertEqual(gate.provider_read_case_ids, ("E1",))
        self.assertEqual(self.calls, ["E1"])
        self.assertEqual(self.barrier.audit_snapshot()[-1]["event"], "provider_read_failed")


if __name__ == "__main__":
    unittest.main()
