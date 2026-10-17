"""One invented grouped-selection/export/new-H integration; no efficacy claim."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.joint import DiagonalPosterior
from virtualst.fused_native_v001.model import FusionModel
from virtualst.fused_native_v001.reference import ReferenceBank
from virtualst.fused_native_v001 import training
from virtualst.fused_native_v001.persistence import load_h_only, save_h_only


GENES = ("invented_g0", "invented_g1")
BASIS = "invented-two-dimensional-H-recipe-v014"


def _case(case_id, patient, offset, counts):
    return AtomicCase(
        case_id, patient,
        torch.tensor([[0.2 + offset, 0.7], [0.8, 0.1 + offset],
                      [0.5 + offset, 0.4]], dtype=torch.float64),
        torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 2]),
        torch.tensor([0.7, 0.3, 0.2, 0.8], dtype=torch.float64), 2,
        torch.tensor(counts, dtype=torch.float64),
        torch.ones((2, 2), dtype=torch.bool), feature_identity=BASIS,
    )


def run_invented_roundtrip(output: Path, evidence: dict) -> None:
    """Execute exactly one 2-control x 2-patient LOPO + final invocation."""
    cases = (_case("invented_fit_a", "invented_patient_a", 0.0, [[0, 2], [1, 3]]),
             _case("invented_fit_b", "invented_patient_b", 0.2, [[2, 1], [3, 0]]))
    controls = (training.Control(gamma=0.0, reference_enabled=False),
                training.Control(gamma=0.1, reference_enabled=True))
    fits = evidence.setdefault("returned_fit_reports", [])
    objects = evidence.setdefault("actual_constructor_calls", {
        "model": 0, "bank": 0, "posterior": 0})
    original_fit = training.fit_model

    def fit_recorded(*args, **kwargs):
        evidence["fit_calls_started"] = evidence.get("fit_calls_started", 0) + 1
        fit = original_fit(*args, **kwargs)
        fits.append(fit.report)
        return fit

    def counted(original, key):
        def invoke(instance, *args, **kwargs):
            objects[key] += 1
            return original(instance, *args, **kwargs)
        return invoke

    with patch.object(training, "fit_model", fit_recorded), \
         patch.object(FusionModel, "__init__", counted(FusionModel.__init__, "model")), \
         patch.object(ReferenceBank, "__init__", counted(ReferenceBank.__init__, "bank")), \
         patch.object(DiagonalPosterior, "__init__", counted(DiagonalPosterior.__init__, "posterior")):
        result = training.select_and_refit(
            cases, GENES, controls, model_kwargs={"hidden": 3, "shared_rank": 2,
                                                   "latent_dim": 1},
            max_steps=2, seconds_per_fit=5.0, total_seconds=30.0, lr=0.003,
            seed=20261018,
        )
        evidence["selection_report"] = result.report
        assert result.report["status"] == "complete", result.report["status"]
        assert len(fits) == 5
        assert result.report["costs"]["inner_fit_count"] == 4
        assert result.report["costs"]["final_fit_count"] == 1
        for item in result.report["inner_fits"]:
            held = item["held_patient_id"]
            assert held not in item["fit"]["patient_ids"]
            assert item["fit"]["patient_ids"] == item["boundary"]["fitted_patient_ids"]
        model, bank = result.model, result.bank
        assert model is not None and bank is not None
        selected = result.report["selected_control"]
        assert model.reference_enabled is selected["reference_enabled"]
        assert model.joint_training_enabled is (selected["gamma"] > 0)
        assert set(bank.fitted_patient_ids) == {c.patient_id for c in cases}
        # New H has new case/patient, values, atom count and support geometry,
        # while retaining the declared feature recipe and ordered output panel.
        fresh = AtomicCase(
            "invented_new_h", "invented_unseen_patient",
            torch.tensor([[0.9, 0.2], [0.1, 0.6], [0.3, 0.8], [0.4, 0.5]],
                         dtype=torch.float64),
            torch.tensor([0, 0, 1, 2, 2]), torch.tensor([0, 1, 2, 2, 3]),
            torch.tensor([0.5, 0.5, 1.2, 0.3, 0.7], dtype=torch.float64), 3,
            feature_identity=BASIS,
        )

        class OnlyH:
            features = fresh.features
            feature_identity = fresh.feature_identity
            patient_id = fresh.patient_id
            aggregate = fresh.aggregate

            def __getattr__(self, name):
                raise AssertionError(f"deployment accessed forbidden attribute {name}")

        with torch.no_grad():
            before = model.predict_mean(OnlyH(), bank)
        save_h_only(model, bank, output / "deployment", ancestry={
            "kind": "invented_computational_roundtrip", "seed": 20261018,
            "fixed_gene_panel": list(GENES), "external_transform": False,
            "selected_control": selected,
        })
        reloaded, restored_bank, metadata = load_h_only(output / "deployment")
        assert not reloaded.training
        assert reloaded.reference_enabled is selected["reference_enabled"]
        assert reloaded.joint_training_enabled is (selected["gamma"] > 0)
        assert restored_bank.identity == bank.identity
        assert reloaded.config() == model.config()
        with torch.no_grad():
            after = reloaded.predict_mean(OnlyH(), restored_bank)
            fallback = reloaded.predict_mean(fresh, restored_bank, reference_enabled=False)
            no_bank = reloaded.predict_mean(fresh, None)
        assert torch.equal(before, after)
        assert torch.equal(fallback, no_bank)
        assert bool(torch.isfinite(after).all()) and bool((after > 0).all())
        try:
            reloaded.predict_mean(replace(fresh, feature_identity="wrong-basis"), restored_bank)
        except ValueError as error:
            assert "feature_identity" in str(error)
        else:
            raise AssertionError("incompatible new-H feature basis was accepted")
        np.savez(output / "new_h_prediction.npz", mean=after.numpy())
        evidence["deployment_metadata"] = metadata
        evidence["roundtrip"] = {
            "new_case_id": fresh.case_id, "new_patient_id": fresh.patient_id,
            "input_atoms": 4, "output_shape": list(after.shape),
            "bitwise_equal": True, "exact_no_reference_fallback": True,
            "target_or_posterior_access": 0, "new_fit_on_reload": 0,
            "prediction_sha256": hashlib.sha256(after.numpy().tobytes()).hexdigest(),
        }
    costs = result.report["costs"]
    for key in ("optimizer_attempts", "optimizer_executed", "optimizer_committed"):
        assert costs[key] == sum(item[key] for item in fits)
    assert costs["total_fit_count"] == len(fits) == 5
    assert costs["posterior_constructions"] == sum(r["posterior_constructions"] for r in fits)
    assert objects["posterior"] == costs["posterior_constructions"]
    assert objects["model"] >= costs["model_constructions"] + 1
    assert objects["bank"] >= costs["bank_constructions"] + 1
    evidence["costs"] = costs
    evidence["scientific_payload_reads"] = 0
    evidence["actual_scientific_fits"] = 0
    evidence["computational_only"] = True
    json.dumps(evidence, allow_nan=False)
