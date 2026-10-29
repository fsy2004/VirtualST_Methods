"""AUTHORED UNEXECUTED tiny admission/version and encoder reference checks.

No real arrays, image, weights, counts or file I/O. Root invokes run_check()
inside the next collectively frozen compound computational check only.
"""
from __future__ import annotations


def run_check():
    from dataclasses import replace, fields
    import copy
    from unittest.mock import patch
    import torch
    from virtualst.native_image_learning.evidence import (
        EvidenceIdentity, SceneGeometry, SceneEvidence, NativePrefixAux, EvidenceScaler)
    from virtualst.native_image_learning.encoder import ImageEvidenceEncoder

    def fixture():
        ids = ("n0", "n1", "n2")
        xy = torch.tensor([[0., 0.], [1., 0.], [2., 0.]], dtype=torch.float64)
        geometry = SceneGeometry("native_index", ids, ids, xy, xy,
            torch.tensor([[0, 1], [1, 2]], dtype=torch.long), torch.ones(2, dtype=torch.float64),
            "invented-whole-domain", "invented-native-index-C0", "invented-coordinates")
        identity = EvidenceIdentity("invented-scene", "invented-source", "invented-prefix",
            "invented-extractor", "invented-image-only", "identity", "present", "invented-coordinate-recipe",
            ("INVENTED_COMPUTATIONAL_ONLY",), token_layout="cls_then_row_major", supervision_ancestry="image_only")
        raw = torch.arange(3*197*3, dtype=torch.float64).reshape(3, 197, 3)/1000
        valid = torch.ones((3, 197), dtype=torch.float64)
        aux = NativePrefixAux(ids, torch.full((3, 196), 1/196, dtype=torch.float64),
            torch.tensor([[0., 1.]]*3, dtype=torch.float64), torch.full((3, 6), .5, dtype=torch.float64))
        return raw, SceneEvidence("native_prefix", raw, valid, geometry, identity,
            halo_values=raw*.5, halo_valid=valid, grid_shape=(14, 14), prefix_auxiliary=aux)

    scans = []
    original = SceneEvidence._validate_values
    def scan(self, *args, **kwargs):
        scans.append((id(self), kwargs["halo"]))
        return original(self, *args, **kwargs)
    with patch.object(SceneEvidence, "_validate_values", scan):
        raw, scene = fixture()
        assert len(scans) == 2  # BOTH full views checked on initial admission.
        for _ in range(4):
            assert scene.validate() == "guard"
        assert len(scans) == 2
        expected = scene.values.clone()
        raw.add_(100)  # Source caller buffer cannot mutate the owned clone.
        assert scene.validate() == "guard" and torch.equal(scene.values, expected)
        assert scene.validate(full=True) == "full" and len(scans) == 4
        assert scene.validate() == "guard" and len(scans) == 4

    def rejects(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("mutated admitted evidence was reused")

    mutations = {
        "finite_value_inplace": lambda s: s.values.add_(.01),
        "validity_inplace": lambda s: s.valid.add_(0),
        "halo_inplace": lambda s: s.halo_values.add_(0),
        "position_inplace": lambda s: s.positions.add_(0),
        "geometry_inplace": lambda s: s.geometry.unit_coordinates.add_(0),
        "graph_inplace": lambda s: s.geometry.edge_weight.add_(0),
        "auxiliary_inplace": lambda s: s.prefix_auxiliary.weights.add_(0),
        "requires_grad": lambda s: s.values.requires_grad_(True),
        "tensor_rebind": lambda s: object.__setattr__(s, "values", s.values.clone()),
        "geometry_rebind": lambda s: object.__setattr__(s, "geometry", replace(s.geometry)),
        "identity_mutation": lambda s: object.__setattr__(s.identity, "scene_id", "changed"),
        "auxiliary_rebind": lambda s: object.__setattr__(s, "prefix_auxiliary", replace(s.prefix_auxiliary)),
    }
    for mutate in mutations.values():
        _, candidate = fixture()
        mutate(candidate)
        rejects(candidate.validate)
        rejects(lambda: candidate.validate(full=True))  # No mutation readmission.

    # Nonfinite initial input cannot establish a cached admission.
    _, good = fixture()
    broken = good.values.clone()
    broken[0, 0, 0] = float("nan")
    rejects(lambda: replace(good, values=broken))
    # Explicit construction clones a new coherent object with a fresh full check.
    fresh = replace(good)
    assert fresh.validate() == "guard" and fresh.values.data_ptr() != good.values.data_ptr()
    with torch.inference_mode():
        _, inference_scene = fixture()
    assert inference_scene.validate() == "guard"
    inference_scene.values.add_(0)
    rejects(inference_scene.validate)

    # E1 sparse COO guards include ordinary public indices/values view mutation.
    def measure_geometry():
        xy = torch.tensor([[0., 0.], [1., 0.], [2., 0.]], dtype=torch.float64)
        capture = torch.sparse_coo_tensor(torch.tensor([[0, 0, 1, 1], [0, 1, 1, 2]]),
            torch.full((4,), .5, dtype=torch.float64), (2, 3)).coalesce()
        return SceneGeometry("microdomain", ("u0", "u1", "u2"), ("q0", "q1"), xy, xy[:2],
            torch.tensor([[0, 1], [1, 2]]), torch.ones(2, dtype=torch.float64),
            "invented-E1-domain", "invented-E1-C0", "invented-E1-coordinates",
            areas=torch.ones(3, dtype=torch.float64), capture=capture,
            reference_area_px2=1., capture_kind="probability")
    for member in ("values", "indices"):
        measure = measure_geometry()
        assert measure.validate() == "guard"
        getattr(measure.capture, member)().add_(0)
        rejects(measure.validate)

    # Actual checkpointed encoder: guarded reuse versus explicit full validation,
    # and chunk1 versus chunk3, preserve complete outputs and parameter covectors.
    _, scene = fixture()
    scaler = EvidenceScaler.identity((scene,), fit_scene_ids=(scene.identity.scene_id,), scaler_id="invented-identity")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = ImageEvidenceEncoder(mode="native_prefix", input_width=3, hidden=4, heads=2,
            local_layers=1, context_layers=1, use_halo=True, unit_batch_size=1,
            checkpoint_local=True).double()
    reference = copy.deepcopy(model)
    reference.unit_batch_size = reference.config["unit_batch_size"] = 3
    before = scene.values.clone()
    guarded = model(scene, scaler)
    scene.validate(full=True)
    complete = reference(scene, scaler)
    torch.testing.assert_close(guarded.unit_features, complete.unit_features, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(guarded.native_features, complete.native_features, rtol=1e-8, atol=1e-10)
    guarded.unit_features.square().sum().backward()
    complete.unit_features.square().sum().backward()
    for (name, p), (other, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == other and (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-7, atol=1e-9)
    assert torch.equal(before, scene.values)
    assert model.work["evidence_guard_checks"] == 1 and model.work["checkpoint_recomputations"] > 0
    assert not any(f.name.startswith("_admission") for f in fields(scene))
    return dict(status="INVENTED_EVIDENCE_VALIDATION_CHECK_COMPLETE", mutation_cases=list(mutations),
        initial_both_view_validation=True, guard_no_rescan=True, explicit_full_rescan=True,
        checkpoint_chunk_reference=True, sparse_COO_view_mutation=True, scientific_efficacy="UNMEASURED")
