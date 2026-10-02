"""Exactly two explicitly synthetic protocol callbacks; no scientific imports."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "src/m1_historical_row_comparator_v1.py"
    spec = importlib.util.spec_from_file_location("new_historical_row_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_fixture(module):
    """Eight patient labels, two artificial sites each; no real payload path opens."""
    rows = []
    for j, p in enumerate(module.PATIENTS):
        selected = module.SELECTED[j]
        tuner = "B1" if p == "A1" else "A1"
        key = f"{j+1:020x}"
        available = p in module.AVAILABLE
        score = ({"available": True, "predicted_gradient": -0.5,
                  "observed_gradient": 0.0, "squared_error": 0.25,
                  "prediction_available": True} if available else
                 {"available": False, "reason": "data_defined_primary_unavailable",
                  "prediction_available": p == "C1", "native_field_available": True})
        options = [{"index": i, "config": dict(module.CONFIGS[i]),
                    "model_key": f"{100+j*4+i:020x}",
                    "tuning": {"recipient": tuner, "status": "VALIDATED",
                               "score": {"available": True,
                                         "squared_error": 0.0 if i == selected else float(i+1)}}}
                   for i in range(4)]
        config = dict(module.CONFIGS[selected])
        rows.append({"held": p, "tuner": tuner,
                     "inner": [x for x in module.PATIENTS if x not in (p, tuner)],
                     "outer": [x for x in module.PATIENTS if x != p],
                     "arm": "ROW_RESIDUAL", "options": options,
                     "selected_index": selected, "selected_config": config,
                     "selected_model_key": key, "selected_status": "VALIDATED",
                     "selected_payload": {"path": f"{module.PREFIX}{key}__{p}__fields.npz",
                                          "sha256": f"{j+1:064x}", "bytes": 16,
                                          "field_key": "field", "required_id_keys": []},
                     "snapshot": {"metadata": {"arm": "ROW_RESIDUAL", **config,
                                                  "reference_bank_available": True}},
                     "native": {"native_N": 2}, "saved_score": score})
    return {"schema": 1, "kind": module.KIND, "synthetic": True,
            "interpretation": "HISTORICAL_REUSE_ORIGINAL_SELECTED_SOFT_ROW",
            "purpose": "EVALUATOR_ONLY_EFFICACY_OPPONENT",
            "patients": list(module.PATIENTS), "available_patients": list(module.AVAILABLE),
            "ordered_configs": [dict(x) for x in module.CONFIGS],
            "selection_rule": "FIRST_MINIMUM_ON_DECLARED_TUNER_WITH_INNER_F6_THEN_REFIT_OUTER_F7",
            "score_tolerance": module.TOLERANCE, "historical_floor": 0.25,
            "clipping": {"producer_field": "ONCE_CLIPPED_TO_0_1_BY_ORIGINAL_SOFT_PREDICT_ARM",
                         "consumer_rule": "CONSUME_FIELD_WITHOUT_RECLIPPING",
                         "raw_equals_clipped_prohibited": True},
            "fixed_nuisance_cache": {"efficacy_opponent": False},
            "fresh_candidate_baseline": {"historical_field_reuse": False}, "rows": rows}


class TinyReader:
    """Protocol spy with artificial ID/operator/target values only."""
    def __init__(self, module):
        self.module = module
        self.events = []

    def image(self, held):
        self.events.append(("image", held))
        return {"native_ids": ("synthetic_site_0", "synthetic_site_1")}

    def evaluation_truth(self, held):
        self.events.append(("evaluation_truth", held))
        return {"native_ids": ("synthetic_site_0", "synthetic_site_1"),
                "y_fraction": (0.0, 0.0), "valid": (True, True)}

    def report(self, held):
        self.events.append(("report", held))
        return {"available": held in self.module.AVAILABLE,
                "operator": None if held == "H1" else (1.0, -1.0),
                "observation": {"relative_depth_gradient": 0.0}}

    def row_field(self, held):
        raise AssertionError("Fixed nuisance cache must remain unused")


def tiny_loader(pin, *, held, ledger):
    return {"field": (0.0, 0.0001), "native_ids": ("synthetic_site_0", "synthetic_site_1"),
            "field_key": "field", "producer_clipped": True, "raw_field_exposed": False,
            "payload_verified": True, "path": pin["path"]}


def callback_selected_metadata_distinct_from_fixed_nuisance():
    module = _module()
    manifest = synthetic_fixture(module)
    ledger = {}
    reader = TinyReader(module)
    comparator = module.HistoricalROWComparator(
        reader, manifest, expected_manifest_canonical_sha256=module.canonical_sha256(manifest),
        load_selected_field=tiny_loader, ledger=ledger, synthetic=True)
    result = comparator.certify_all()
    assert list(result["scores"]) == list(module.PATIENTS)
    assert result["available_patients"] == list(module.AVAILABLE)
    assert result["mean"] == 0.25
    assert result["metadata"]["patient_receipts"]["A1"]["selected_config"]["tau"] == 2.0
    assert result["metadata"]["patient_receipts"]["H1"]["selected_config"]["ridge"] == 1.0
    assert all("field" not in x and "truth" not in x for x in result["scores"].values())
    assert ledger["historical_fields_loaded"] == ledger["historical_patients_evaluated"] == 8
    assert all(ledger[x] == 0 for x in ("historical_payload_opens", "historical_npz_decodes",
                                      "historical_arrays_decoded"))
    for held in module.PATIENTS:
        assert reader.events.index(("evaluation_truth", held)) < reader.events.index(("report", held))
    return {"status": "PASS", "synthetic": True, "callback": "SELECTED_METADATA_DISTINCT_FROM_FIXED_NUISANCE",
            "ledger": ledger, "Engine_creations": 0, "model_fit_forward_solve_eigen_oracle": 0}


def callback_fixed_cache_masquerade_rejects_before_engine():
    module = _module()
    manifest = synthetic_fixture(module)
    adversary = copy.deepcopy(manifest)
    adversary["rows"][0]["selected_payload"]["path"] = (
        "experiments/M1_RELATIVE_RISK_REAL_V2/run01/A1__baseline_prediction.npz")
    ledger = {}
    reader = TinyReader(module)
    try:
        module.HistoricalROWComparator(
            reader, adversary, expected_manifest_canonical_sha256=module.canonical_sha256(adversary),
            load_selected_field=tiny_loader, ledger=ledger, synthetic=True)
    except ValueError as error:
        assert "fixed-cache masquerade" in str(error)
        assert reader.events == []
        assert ledger["historical_payload_opens"] == ledger["historical_fields_loaded"] == 0
        return {"status": "PASS", "synthetic": True,
                "callback": "FIXED_CACHE_MASQUERADE_REJECTS_BEFORE_ENGINE",
                "rejection": str(error), "ledger": ledger, "Engine_creations": 0,
                "model_fit_forward_solve_eigen_oracle": 0}
    raise AssertionError("Fixed cache was incorrectly accepted as original selected ROW")
