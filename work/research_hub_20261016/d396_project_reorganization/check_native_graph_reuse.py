"""AUTHORED UNEXECUTED: tiny two-update actual M/K7 graph-reuse comparison."""
from __future__ import annotations


def run_check():
    from dataclasses import replace
    import copy
    import inspect
    from unittest.mock import patch
    import torch
    from virtualst.native_image_learning.evidence import SceneEvidence, SceneGeometry, EvidenceIdentity, EvidenceScaler
    from virtualst.native_image_learning.observation import ObservationContract
    from virtualst.native_image_learning.native_fit import (NativeSchedule, NativeTrainingScene,
        initialize_native_model, fit_native, NativeAcceptedContexts)
    contract = ObservationContract("invented-assay", "invented-count", "invented-native-index")
    scenes = []
    for j in range(4):
        ids = ("a", "b", "c")
        xy = torch.tensor([[0., 0.], [1., 0.], [2., 0.]], dtype=torch.float64)
        geometry = SceneGeometry("native_index", ids, ids, xy, xy, torch.tensor([[0, 1], [1, 2]]),
            torch.ones(2, dtype=torch.float64), "invented-domain", "invented-C0", "invented-coordinates")
        identity = EvidenceIdentity("s"+str(j), "invented-source", "invented-descriptors", "invented-extractor",
            "invented-image-only", "identity", "present", "invented-coordinates", ("INVENTED_ONLY",),
            supervision_ancestry="image_only")
        evidence = SceneEvidence("native_descriptor", torch.tensor([[1., .2], [.3, 1.], [.7, .8]], dtype=torch.float64)+j*.01,
            torch.ones(3, dtype=torch.float64), geometry, identity)
        counts = torch.tensor([[0., 2., 1.], [2., 1., 0.], [1., 3., 2.]], dtype=torch.float64)
        mask = torch.ones_like(counts, dtype=torch.bool)
        if j == 1:
            mask[0, 0] = False
        scenes.append(NativeTrainingScene(evidence, counts, mask, "g"+str(j), ("x", "y", "z"), ids, contract))
    source = dict(source_identity="INVENTED_GRAPH_REUSE", observation_contract=contract.to_dict())
    def close(a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
        elif isinstance(a, dict):
            assert set(a) == set(b)
            for k in a:
                close(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                close(x, y)
        elif isinstance(a, float):
            assert abs(a-b) <= 1e-10+1e-8*abs(a)
        else:
            assert a == b
    reports = []
    for kind, objective in (("generic", "native_mse"), ("fixed_program", "poisson_mean")):
        model, ancestry = initialize_native_model(encoder=dict(mode="native_descriptor", input_width=2, hidden=4,
            heads=2, local_layers=1, context_layers=1, unit_batch_size=2),
            head=dict(hidden=4, n_genes=3, head_width=5, kind=kind, n_programs=7, pooling="moments"),
            seed=41, dtype=torch.float64)
        schedule = NativeSchedule(steps=2, normalization="identity", objective=objective, gradient_clip=2.)
        captures = []
        original_step = torch.optim.Adam.step
        def capture(optimizer, *args, **kwargs):
            captures.append([None if p.grad is None else p.grad.detach().clone()
                for group in optimizer.param_groups for p in group["params"]])
            return original_step(optimizer, *args, **kwargs)
        with patch.object(torch.optim.Adam, "step", capture):
            replay = fit_native(model, scenes, schedule=schedule, initialization=ancestry, identity=source)
        reference_gradients, captures = captures, []
        with patch.object(torch.optim.Adam, "step", capture):
            reused = fit_native(model, scenes, schedule=replace(schedule, max_retained_encoder_scenes=4), initialization=ancestry, identity=source)
        assert replay.receipt["status"] == reused.receipt["status"] == "completed_finite_schedule"
        close(reference_gradients, captures)
        close(replay.receipt["history"], reused.receipt["history"])
        close(replay.training_state["model_state"], reused.training_state["model_state"])
        close(replay.training_state["optimizer_state"], reused.training_state["optimizer_state"])
        novel = replace(scenes[0].evidence, identity=replace(scenes[0].evidence.identity, scene_id="new-query"))
        close(replay.predictor.predict(novel).mean, reused.predictor.predict(novel).mean)
        assert reused.receipt["work"]["accepted_encoder_roots_created"] == 4
        assert reused.receipt["work"]["accepted_encoder_roots_consumed"] == 4
        assert reused.receipt["work"]["live_encoder_roots_terminal"] == 0
        assert replay.receipt["model_work"]["encoder"]["encode_returns"]-reused.receipt["model_work"]["encoder"]["encode_returns"] == 4
        # Fail the second postobjective snapshot after a successful accepted step.
        one = fit_native(model, scenes, schedule=replace(schedule, steps=1), initialization=ancestry, identity=source)
        original_copy = copy.deepcopy
        injected = [False]
        def fail_snapshot(value, *args, **kwargs):
            frame = inspect.currentframe().f_back
            if frame.f_code.co_name == "snapshot" and frame.f_locals.get("metrics") is not None and frame.f_locals["work"]["snapshot_attempts"] == 3:
                injected[0] = True
                raise TimeoutError("invented proposed snapshot deadline")
            return original_copy(value, *args, **kwargs)
        with patch.object(copy, "deepcopy", fail_snapshot):
            failed = fit_native(model, scenes, schedule=replace(schedule, steps=3, max_retained_encoder_scenes=4), initialization=ancestry, identity=source)
        assert injected[0] and failed.receipt["work"]["steps_committed"] == 1
        assert failed.receipt["work"]["live_encoder_roots_terminal"] == 0
        close(one.training_state["model_state"], failed.training_state["model_state"])
        close(one.training_state["optimizer_state"], failed.training_state["optimizer_state"])
        reports.append(kind)
    # Actual once-only root and model-version rejection, without a fit callback.
    scaler = EvidenceScaler.identity([s.evidence for s in scenes], fit_scene_ids=tuple(s.evidence.identity.scene_id for s in scenes), scaler_id="invented")
    def rejects(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("invalid graph reuse accepted")
    cache = NativeAcceptedContexts()
    context = model.encoder(scenes[0].evidence, scaler)
    cache.add(model, scaler, scenes[0].evidence, context)
    cache.consume(model, scaler, scenes[0].evidence)
    rejects(lambda: cache.consume(model, scaler, scenes[0].evidence))
    cache = NativeAcceptedContexts()
    cache.add(model, scaler, scenes[0].evidence, model.encoder(scenes[0].evidence, scaler))
    with torch.no_grad():
        next(model.parameters()).add_(0)
    rejects(lambda: cache.consume(model, scaler, scenes[0].evidence))
    assert not cache.roots
    for mutation in ("buffer", "config", "mode", "scaler", "input", "forward_hook"):
        probe = copy.deepcopy(model)
        evidence = replace(scenes[0].evidence)
        cache = NativeAcceptedContexts()
        cache.add(probe, scaler, evidence, probe.encoder(evidence, scaler))
        requested_scaler = scaler
        if mutation == "buffer":
            probe.register_buffer("invented_new_buffer", torch.zeros(1))
        elif mutation == "config":
            probe.config["invented_change"] = True
        elif mutation == "mode":
            probe.eval()
        elif mutation == "scaler":
            requested_scaler = replace(scaler, scaler_id="changed")
        elif mutation == "forward_hook":
            probe.head.register_forward_hook(lambda module, args, output: output)
        else:
            evidence.values.add_(0)
        rejects(lambda: cache.consume(probe, requested_scaler, evidence))
        assert not cache.roots
    return dict(status="INVENTED_NATIVE_GRAPH_REUSE_CHECK_COMPLETE", families=reports,
        updates=2, every_gradient_model_optimizer_checked=True, failed_snapshot_rollback=True,
        stale_consumed_rejection=True, terminal_roots=0, real_material_reads=0, scientific_efficacy="UNMEASURED")
