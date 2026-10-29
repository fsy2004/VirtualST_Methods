"""Authored only: invented selected-cache -> M fit -> new-process query contract.

DO NOT RUN until root releases the collectively frozen mathematical checks.
All arrays created by this checker are invented. It retains its unique work
directory for audit, performs no downloads/restores and makes no efficacy claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from virtualst.native_image_learning import EvidenceIdentity, SceneGeometry
from virtualst.native_image_learning.cache_io import plan_prefix_admission, CacheLoadAuthorization, iter_loaded_prefix_cases
from virtualst.native_image_learning.native_fit import (
    initialize_native_model, NativeSchedule, NativeTrainingScene, fit_native, NativePredictor, score_native_prediction,
)


BANK = hashlib.sha256(b"invented-bank").hexdigest()
PREFIX = hashlib.sha256(b"invented-prefix").hexdigest()
SOURCE = "invented-only-native-pipeline"


def make_fixtures(root):
    folder = root / "bank"
    folder.mkdir()
    bank = dict(schema="virtualst.native_response_optimized.image_bank.v001", identity=BANK,
                case_ids=["fit", "query"], cases={}, shards={},
                image_spec=dict(frozen_prefix_identity=PREFIX, prefix_boundary="complete197_before_block11",
                    prefix_tokens=1, spatial_tokens=196, embedding_dim=768,
                    recipe="OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001",
                    render_recipe=dict(token_order="row_major_y_then_x", grid_hw=[14, 14], physical_capture_claim=False)))
    study = dict(identity={})
    rng = np.random.default_rng(394)
    for case in ("fit", "query"):
        hid = hashlib.sha256(case.encode()).hexdigest()
        bank["cases"][case] = hid
        study["identity"][case] = dict(H_identity=hid, support_ids=[case + "0", case + "1"])
        members = {}
        for role in ("local", "context"):
            path = folder / f"{case}_{role}.npy"
            value = rng.normal(size=(2, 197, 768)).astype("<f4")
            np.save(path, value, allow_pickle=False)
            members[role] = dict(file=path.name, shape=list(value.shape), dtype=value.dtype.str,
                                 bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        bank["shards"][case] = [dict(start=0, stop=2, members=members)]
    bank["identity"] = hashlib.sha256(json.dumps({k: v for k, v in bank.items() if k != "identity"},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    (folder / "bank.json").write_text(json.dumps(bank), encoding="utf-8")
    (root / "plan.json").write_text(json.dumps(study), encoding="utf-8")


def evidence(root, case):
    bank_identity = json.loads((root / "bank" / "bank.json").read_text(encoding="utf-8"))["identity"]
    plan = plan_prefix_admission(repository_root=root, bank_metadata="bank/bank.json", study_plan="plan.json",
        catalogue=None, case_ids=(case,), roles=("local", "context"), expected_bank_identity=bank_identity,
        expected_prefix_identity=PREFIX, source_identity=SOURCE)
    authorization = CacheLoadAuthorization("released-invented-check-only", SOURCE, plan.admission_digest,
        (case,), ("local", "context"), max_members=2, max_file_bytes=8_000_000,
        max_tensor_elements=2_000_000, max_resident_bytes=32_000_000)
    loaded = next(iter_loaded_prefix_cases(plan, authorization))
    xy = torch.tensor([[0., 0.], [1., 0.]])
    geometry = SceneGeometry("native_index", loaded.native_ids, loaded.native_ids, xy, xy,
        torch.tensor([[0], [1]]), torch.ones(1), "whole-" + case, "native-" + case, "invented-pixels")
    identity = EvidenceIdentity(case, "invented-source", "invented-prefix-view", "invented-only", "none",
        "fitting-channel-moments", "all-prefix-tokens", "relative-pixels", ("invented-only",),
        token_layout="cls_then_row_major", supervision_ancestry="image_only")
    return loaded.as_evidence(geometry, identity)


def main(root=None):
    if root is not None:
        predictor = NativePredictor.load(root / "model.pt")
        prediction = predictor.predict(evidence(root, "query"))
        print(json.dumps(prediction.mean.tolist()))
        return
    root = Path(tempfile.mkdtemp(prefix="native_pipeline_invented_", dir=Path(__file__).parent))
    make_fixtures(root)
    fit_input = evidence(root, "fit")
    query_input = evidence(root, "query")
    model, initialization = initialize_native_model(
        encoder=dict(mode="native_prefix", input_width=fit_input.feature_width, hidden=8, heads=2,
                     local_layers=1, context_layers=1, use_halo=True, unit_batch_size=1, checkpoint_local=True),
        head=dict(hidden=8, n_genes=2, head_width=12), seed=394)
    scene = NativeTrainingScene(fit_input, torch.tensor([[3, 1], [2, 0]]),
        torch.tensor([[True, True], [True, False]]), "invented-group", ("g0", "g1"), fit_input.geometry.native_ids,
        dict(assay_id="invented-assay", count_unit_id="invented-native-integer-count", capture_convention_id="invented-native-index"))
    fit = fit_native(model, [scene], schedule=NativeSchedule(steps=1, parameter_l2=0), initialization=initialization,
                     identity=dict(source_identity=SOURCE, observation_contract=dict(
                         assay_id="invented-assay", count_unit_id="invented-native-integer-count",
                         capture_convention_id="invented-native-index")))
    assert fit.receipt["status"] == "completed_finite_schedule", fit.receipt
    assert fit.receipt["terminal_objective"] is not None
    assert fit.receipt["model_work"]["encoder"]["checkpoint_recomputations"] > 0
    predicted = fit.predictor.predict(query_input)
    bad_contract = predicted.observation_contract.to_dict()
    bad_contract["count_unit_id"] = "different-unit"
    try:
        fit.predictor.predict(query_input, requested_contract=bad_contract)
    except ValueError:
        pass
    else:
        raise AssertionError("query count-unit change accepted")
    score = score_native_prediction(predicted, counts=torch.tensor([[1, 2], [3, 4]]),
        observed=torch.ones((2, 2), dtype=torch.bool), native_ids=predicted.native_ids,
        gene_ids=predicted.gene_ids, scene_id="query", group_id="invented-query-group",
        observation_contract=predicted.observation_contract, full_domain_id=predicted.full_domain_id,
        canonical_C0_id=predicted.canonical_C0_id)
    assert score["observed_entries"] == 4
    subset = fit.predictor.predict(query_input, native_ids=("query1",))
    assert torch.allclose(subset.mean, predicted.mean[1:2], atol=1e-6, rtol=1e-6)
    union = predicted.unions(torch.ones((1, 2)), union_ids=("both",))
    assert torch.allclose(union.mean, predicted.mean.sum(0, keepdim=True))
    fit.predictor.save(root / "model.pt")
    fit.save_training(root / "training.pt")
    try:
        fit.predictor.save(root / "model.pt")
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing deployment checkpoint overwritten")
    try:
        NativePredictor.load(root / "training.pt")
    except ValueError:
        pass
    else:
        raise AssertionError("training state admitted as H-only checkpoint")
    output = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--child", str(root)],
                                     env=os.environ.copy(), text=True)
    restored = torch.tensor(json.loads(output))
    assert torch.allclose(restored, predicted.mean.cpu(), atol=1e-6, rtol=1e-6)
    print(json.dumps(dict(status="passed", scope="invented cache/M contract only", retained_work=str(root),
                          receipt=fit.receipt), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=Path)
    main(parser.parse_args().child)
