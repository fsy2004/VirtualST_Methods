"""New adapter checks and reusable wholly invented actual-format fixtures."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.barrier import BarrierViolation, PredictionBarrier
from virtualst.method_construction_20261016.query_pilot_v001.learning import WeightedPCAProjection, source_balanced_weights
from virtualst.method_construction_20261016.query_pilot_v001.real_adapter import _input_identity
from virtualst.method_construction_20261016.query_joint_design_v001 import release, real_adapter
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.packet import compile_packet_design, compile_padded_srs_design
from virtualst.method_construction_20261016.query_sampling_v001.inference import prepare_acquisition, estimate_query, AcquisitionRequest
from virtualst.method_construction_20261016.query_joint_design_v001.population import compile_joint_population
from virtualst.method_construction_20261016.query_joint_design_v001.optimizer import optimize_joint_design
from virtualst.method_construction_20261016.query_joint_design_v001.inference import (
    prepare_joint_request, estimate_joint_query,
)

OWNED_WORK = release.FIXTURE_ROOT
FIT_IDS = ("B1", "C1", "D1")


def _pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def invented_count(case, ident, gene):
    x, y = map(int, ident.split("x"))
    return (release.ALL_CASE_IDS.index(case)+3*x+2*y+release.SIX_GENE_IDS.index(gene)) % 7


def write_sampling_format_fixture(root, *, full_tile=False, include_missing_isolate=False):
    """New 768D caches/TSVs/gzips and PCA fitted only on these invented H values."""
    root = Path(root).resolve()
    if root == OWNED_WORK.resolve() or not root.is_relative_to(OWNED_WORK.resolve()):
        raise ValueError("Invented fixtures must stay inside the owned new release_adapter work child")
    directory = root / "invented"
    directory.mkdir(parents=True, exist_ok=False)
    points = [(x, y) for y in range(4 if full_tile else 2) for x in range(4 if full_tile else 3)]
    if include_missing_isolate and not full_tile:
        points.append((3, 3))
    grid = np.asarray(points, dtype=np.int64)
    ids = tuple(f"{x}x{y}" for x, y in grid)
    cases, H = {}, {}
    rng = np.random.default_rng(20261017)
    for case_index, case in enumerate(release.ALL_CASE_IDS):
        values = rng.normal(size=(len(grid), 768))/10
        pixel = grid.astype(float)*40.25 + case_index
        order = np.roll(np.arange(len(grid))[::-1], case_index)
        cache = directory / (case+".npz")
        with cache.open("xb") as stream:
            np.savez_compressed(stream, embeddings=values[order], spot_ids=np.asarray(ids)[order],
                                pixel_xy=pixel[order], grid_xy=grid[order])
        H[case] = values[order]
        selection = directory / (case+".tsv")
        selection.write_text("x\ty\tpixel_x\tpixel_y\n"+"".join(
            f"{x}\t{y}\t{px}\t{py}\n" for (x, y), (px, py) in zip(grid, pixel)), encoding="utf-8")
        coverage_ids = tuple(reversed(ids))
        if include_missing_isolate and not full_tile and case in ("C1", "E1"):
            coverage_ids = tuple(ident for ident in coverage_ids if ident != "3x3")
        count_pin = None
        if case != "A1":
            genes = ("CD8B", "INVENTED_UNUSED", "CD3D", "CXCL10", "CD3E", "CXCL9", "CD8A")
            content = "spot\t"+"\t".join(genes)+"\n"
            for ident in np.roll(np.asarray(coverage_ids), 1):
                content += str(ident)+"\t"+"\t".join("unused" if g == "INVENTED_UNUSED"
                    else str(invented_count(case, str(ident), g)) for g in genes)+"\n"
            path = directory / (case+".counts.gz")
            path.write_bytes(gzip.compress(content.encode(), mtime=0))
            count_pin = {**_pin(path, root), "header_columns": len(genes),
                "ordered_gene_ids_sha256": sha256(json.dumps(genes, separators=(",", ":")).encode()).hexdigest()}
        cases[case] = {"section": case, "source_group": release.CASE_SOURCE_GROUPS[case],
            "role": release.CASE_ROLES[case], "features": {**_pin(cache, root), "n_support": len(ids), "width": 768},
            "selection": _pin(selection, root), "counts": count_pin,
            "coverage": {"support_ids": list(coverage_ids), "gene_ids": [g for g in release.SIX_GENE_IDS
                if not (case == "A1" and g == "CD3E")]},
            "image_producer_identity": "wholly-invented-768D-image-producer"}
    input_ids = {case: _input_identity(None, case, "H+C", {
        "features": cases[case]["features"], "selection": cases[case]["selection"]}) for case in FIT_IDS}
    fit_cases = tuple(case for case in FIT_IDS for _ in range(len(grid)))
    row_ids = tuple(case+":"+str(i) for case in FIT_IDS for i in range(len(grid)))
    projection = WeightedPCAProjection.fit(np.concatenate([H[c] for c in FIT_IDS]),
        source_balanced_weights(fit_cases), fit_row_ids=row_ids, fit_case_ids=fit_cases,
        feature_producer_identity="wholly-invented-768D-image-producer",
        fit_boundary="invented B-D historical fixture only", ancestry={"H_inputs": ",".join(input_ids[c] for c in FIT_IDS)},
        n_components=8, rank_rtol=1e-12)
    projection.save(directory / "projection")
    return cases, {"metadata": _pin(directory/"projection.json", root),
        "arrays": _pin(directory/"projection.npz", root), "expected_identity": projection.identity}


def make_fixture(root, *, full_tile=False, include_missing_isolate=False):
    """Return exact new-config path/SHA for the verifier->adapter->runner test."""
    root = Path(root).resolve()
    cases, projection = write_sampling_format_fixture(root, full_tile=full_tile,
        include_missing_isolate=include_missing_isolate)
    data = {"schema": release.SCHEMA, "execution_kind": "actual_scientific", "cases": cases,
        "genes": list(release.SIX_GENE_IDS), "programs": release._plain(release.FIXED_PROGRAMS),
        "query": release._plain(release.FIXED_QUERY), "arms": list(release.ARMS),
        "options": release._plain(release.FIXED_OPTIONS), "acquisition": release._plain(release.FIXED_ACQUISITION),
        "projection": projection, "output_dir": "exclusive_output",
        "source_pins": [_pin(release.REPOSITORY/p, release.REPOSITORY) for p in release.required_source_paths()]}
    config = root / "invented_release.json"
    config.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    return config, sha256(config.read_bytes()).hexdigest()


class _ClaimedFixtureRelease(release.VerifiedJointRelease):
    """Adapter isolation double; the real immutable verifier has separate tests."""
    def __init__(self, root, cases, projection):
        for key, value in {"input_root": root, "output_dir": root/"output", "cases": cases,
            "configuration": {"projection": projection, "schema": release.SCHEMA}, "config_sha256": "1"*64,
            "options": dict(release.FIXED_OPTIONS), "_test_started": True, "_test_claimed": True,
            "_state": SimpleNamespace(claimed=True)}.items():
            object.__setattr__(self, key, value)

    @property
    def invocation_started(self):
        return self._test_started

    def assert_claimed(self):
        if not self._test_claimed:
            raise PermissionError("No exclusive claimed fixture release")


def _laws(inputs, case="E1"):
    image = inputs.images[case]
    # Retain the isolated native row in the base; it is never an active assay.
    base = compile_geometry(image.support_ids, image.native_grid_xy,
        query_id=case+":tile:0,0", source_group=image.source_group, geometry_input_id=image.input_identity)
    population = compile_joint_population(base)
    solution = optimize_joint_design(population, {})
    controls = [compile_packet_design(base), compile_padded_srs_design(base)]
    return {solution.fingerprint: (population, solution)}, {d.fingerprint: d for d in controls}


def _seal(verified, joint_by_case, controls_by_case, *, model_ids=None):
    output = verified.output_dir
    output.mkdir(exist_ok=False)
    (output/"plans").mkdir()
    (output/"actual_release_lease.json").write_text("invented NEW joint exclusive lease", encoding="utf-8")
    (output/"invocation_started.json").write_text("invented NEW joint consumed invocation", encoding="utf-8")
    barrier = PredictionBarrier(output, model_ids or real_adapter.MODEL_IDS,
        tuple("case_plan:"+c for c in release.ALL_CASE_IDS))
    artifact = output/"invented_model.txt"
    artifact.write_text("invented frozen H/model bytes", encoding="utf-8")
    for model in barrier.required_model_ids:
        barrier.register_model(model, artifact)
    for case in release.ALL_CASE_IDS:
        path = output/"plans"/(case+"_case_plan.json")
        path.write_text(json.dumps({"case_id": case, "source_group": release.CASE_SOURCE_GROUPS[case],
            "allowed_joint_solution_fingerprints": sorted(joint_by_case.get(case, {})),
            "allowed_control_design_fingerprints": sorted(controls_by_case.get(case, {}))}), encoding="utf-8")
        barrier.register_field("case_plan:"+case, path)
    barrier.seal()
    return barrier


def _prediction_receipt(verified, joint, controls, case="E1"):
    directory = verified.output_dir/"predictions"
    directory.mkdir(exist_ok=True)
    archive = directory/(case+".npz")
    with archive.open("xb") as stream:
        np.savez(stream, invented_predictions=np.asarray([1.]))
    path = directory/(case+"_predictions.json")
    path.write_text(json.dumps({"case_id": case, "source_group": release.CASE_SOURCE_GROUPS[case],
        "allowed_joint_solution_fingerprints": sorted(joint),
        "allowed_control_design_fingerprints": sorted(controls), "status": real_adapter.PREDICTION_STATUS,
        "predictions": _pin(archive, verified.output_dir)}), encoding="utf-8")
    return path, sha256(path.read_bytes()).hexdigest()


class JointAdapterTests(unittest.TestCase):
    def test_sparse_rows_use_private_cached_native_and_gene_indices(self):
        from virtualst.method_construction_20261016.query_pilot_v001.contract import SixGeneCounts
        inputs,joint,controls,barrier,bank=self.open_case()
        population,solution=next(iter(joint.values()))
        request=prepare_joint_request(population,solution,state_index=0)
        design=next(iter(controls.values()));control=prepare_acquisition(design,draw_index=0)
        with patch.object(SixGeneCounts,'aligned',side_effect=AssertionError('No whole-case index rebuild per sparse request')):
            joint_obs=bank.observe_joint(request);control_obs=bank.observe_control(control)
        for obs in (joint_obs,control_obs):
            for i,ident in enumerate(obs.endpoint_ids):
                for j,gene in enumerate(obs.gene_ids):self.assertEqual(obs.counts[i,j],invented_count('E1',ident,gene))

    def setUp(self):
        OWNED_WORK.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="joint_adapter_", dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        cases, projection = write_sampling_format_fixture(self.root, include_missing_isolate=True)
        self.release = _ClaimedFixtureRelease(self.root, cases, projection)

    def open_case(self):
        inputs = real_adapter.load_joint_inputs(self.release)
        joint, controls = _laws(inputs)
        barrier = _seal(self.release, {"E1": joint}, {"E1": controls})
        bank = inputs.open_held_case("E1", barrier, joint, controls)
        return inputs, joint, controls, barrier, bank

    def test_new_marker_claim_and_consumed_attempt_precede_any_numeric_loader(self):
        with patch("virtualst.cohort.load_cached_image") as loader:
            with self.assertRaisesRegex(TypeError, "VerifiedJointRelease"):
                real_adapter.load_joint_inputs(SimpleNamespace())
            for claimed, started in ((False, True), (True, False)):
                object.__setattr__(self.release, "_test_claimed", claimed)
                object.__setattr__(self.release, "_test_started", started)
                with self.assertRaises(PermissionError):
                    real_adapter.load_joint_inputs(self.release)
            loader.assert_not_called()

    def test_H_projection_and_native_fit_join_are_lazy_source_bound_and_one_attempt(self):
        with patch("gzip.GzipFile") as gzip_reader, patch("virtualst.data.load_her2st_counts") as decoder:
            inputs = real_adapter.load_joint_inputs(self.release)
            gzip_reader.assert_not_called()
            decoder.assert_not_called()
        self.assertEqual(tuple(inputs.images), release.ALL_CASE_IDS)
        self.assertEqual(inputs.projection.n_components, 8)
        self.assertNotIn("CD3E", inputs.coverage["A1"].gene_ids)
        for case, image in inputs.images.items():
            record = self.release.cases[case]
            self.assertEqual(image.input_identity, _input_identity(self.release, case, "H+C",
                {"features": record["features"], "selection": record["selection"]}))
        for forbidden in ("A1", "E1"):
            with self.assertRaises(PermissionError):
                inputs.load_fitting_counts(forbidden)
        counts = inputs.load_fitting_counts("C1")
        self.assertNotIn("3x3", counts.support_ids)
        for i, ident in enumerate(counts.support_ids):
            for j, gene in enumerate(counts.gene_ids):
                self.assertEqual(counts.counts[i, j], invented_count("C1", ident, gene))
        with self.assertRaisesRegex(PermissionError, "already attempted"):
            inputs.load_fitting_counts("C1")

    def test_joint_and_controls_share_one_held_decode_only_after_complete_seal(self):
        inputs = real_adapter.load_joint_inputs(self.release)
        joint, controls = _laws(inputs)
        with patch("virtualst.data.load_her2st_counts") as decoder:
            with self.assertRaises(TypeError):
                inputs.open_held_case("E1", None, joint, controls)
            with self.assertRaises(PermissionError):
                inputs.open_held_case("A1", None, joint, controls)
            decoder.assert_not_called()
        barrier = _seal(self.release, {"E1": joint}, {"E1": controls})
        from virtualst.data import load_her2st_counts
        with patch("virtualst.data.load_her2st_counts", wraps=load_her2st_counts) as decoder:
            bank = inputs.open_held_case("E1", barrier, joint, controls)
            population, solution = next(iter(joint.values()))
            request = prepare_joint_request(population, solution, state_index=0)
            observation = bank.observe_joint(request)
            self.assertEqual(observation.counts.shape, (4, 6))
            self.assertEqual(observation.endpoint_ids, request.endpoint_ids)
            self.assertNotIn("3x3", observation.endpoint_ids)
            self.assertTrue(estimate_joint_query(population, solution, request, observation).available)
            for design in controls.values():
                old_request = prepare_acquisition(design, draw_index=0)
                old_observation = bank.observe_control(old_request)
                self.assertEqual(old_observation.endpoint_ids, old_request.endpoint_ids)
                self.assertTrue(estimate_query(design, old_request, old_observation).available)
            with self.assertRaisesRegex(PermissionError, "already attempted"):
                inputs.open_held_case("E1", barrier, joint, controls)
            self.assertEqual(decoder.call_count, 1)
        self.assertFalse(hasattr(bank, "counts"))
        with self.assertRaises((FrozenInstanceError, AttributeError, TypeError)):
            bank.arbitrary = "no"

    def test_plan_mismatch_and_missing_active_catalogue_fail_before_held_decode(self):
        inputs = real_adapter.load_joint_inputs(self.release)
        joint, controls = _laws(inputs)
        barrier = _seal(self.release, {"E1": joint}, {"E1": controls})
        with patch("virtualst.data.load_her2st_counts") as decoder:
            with self.assertRaises(BarrierViolation):
                inputs.open_held_case("E1", barrier, {}, controls)
            self.release.cases["E1"]["coverage"]["support_ids"].remove("0x0")
            with self.assertRaises(PermissionError):
                inputs.open_held_case("E1", barrier, joint, controls)
            decoder.assert_not_called()

    def test_typed_S_only_one_attempt_and_wrong_source_or_law_rejected(self):
        _, joint, controls, _, bank = self.open_case()
        population, solution = next(iter(joint.values()))
        request = prepare_joint_request(population, solution, state_index=0)
        outside = replace(request, endpoint_ids=("3x3",) + request.endpoint_ids[1:])
        missing = replace(request, endpoint_ids=request.endpoint_ids[:-1])
        for bad in (outside, missing, replace(request, source_group="other-invented-source")):
            with self.assertRaises(ValueError):
                bank.observe_joint(bad)
        with self.assertRaises(PermissionError):
            bank.observe_joint(replace(request, solution_fingerprint="0" * 64))
        design = next(iter(controls.values()))
        old_request = prepare_acquisition(design, draw_index=0)
        with self.assertRaises(TypeError):
            bank.observe_joint(old_request)
        with self.assertRaises(TypeError):
            bank.observe_control(request)
        observation = bank.observe_joint(request)
        self.assertTrue(observation.observed.all())
        self.assertFalse(observation.counts.flags.writeable)
        with self.assertRaisesRegex(PermissionError, "already attempted"):
            bank.observe_joint(request)

    def test_truth_requires_case_law_bound_saved_predictions_and_exact_archive_hash(self):
        _, joint, controls, _, bank = self.open_case()
        population, _ = next(iter(joint.values()))
        with self.assertRaises((ValueError, PermissionError)):
            bank.truth_for_evaluation(population, predictions_path=self.release.output_dir/"missing.json",
                                      expected_sha256="1" * 64)
        path, digest = _prediction_receipt(self.release, joint, controls)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bank.truth_for_evaluation(population, predictions_path=path, expected_sha256="0" * 64)
        truth = bank.truth_for_evaluation(population, predictions_path=path, expected_sha256=digest)
        expected = []
        for a, b in population.edge_ids:
            aa, ab = (sum(invented_count("E1", a, g) for g in genes)
                      for genes in (release.SIX_GENE_IDS[:2], release.SIX_GENE_IDS[2:]))
            ba, bb = (sum(invented_count("E1", b, g) for g in genes)
                      for genes in (release.SIX_GENE_IDS[:2], release.SIX_GENE_IDS[2:]))
            expected.append((aa * bb + ba * ab) / 2)
        np.testing.assert_array_equal(truth, expected)
        self.assertFalse(truth.flags.writeable)
        for design in controls.values():
            np.testing.assert_array_equal(bank.truth_for_evaluation(design, predictions_path=path,
                                            expected_sha256=digest), truth)
        saved = json.loads(path.read_text())
        saved["allowed_joint_solution_fingerprints"] = []
        path.write_text(json.dumps(saved), encoding="utf-8")
        wrong_digest = sha256(path.read_bytes()).hexdigest()
        with self.assertRaises(PermissionError):
            bank.truth_for_evaluation(population, predictions_path=path, expected_sha256=wrong_digest)
        saved["allowed_joint_solution_fingerprints"] = sorted(joint)
        path.write_text(json.dumps(saved), encoding="utf-8")
        digest = sha256(path.read_bytes()).hexdigest()
        (self.release.output_dir/"predictions/E1.npz").write_bytes(b"changed invented predictions")
        with self.assertRaises(ValueError):
            bank.truth_for_evaluation(population, predictions_path=path, expected_sha256=digest)

    def test_sparse_session_uses_exact_lstats_without_ancestry_and_control_tamper_fails(self):
        _, joint, _, _, bank = self.open_case()
        population, solution = next(iter(joint.values()))
        request = prepare_joint_request(population, solution, state_index=0)
        original = Path.lstat
        with patch.object(release._guard, "_no_links", side_effect=AssertionError("ancestry walk per S")), \
             patch.object(Path, "resolve", side_effect=AssertionError("resolve per S")), \
             patch.object(Path, "lstat", autospec=True, side_effect=original) as checks:
            self.assertEqual(bank.observe_joint(request).counts.shape, (4, 6))
        # Two point-in-time verifications, each checking the same four controls.
        self.assertEqual(checks.call_count, 8)
        self.assertEqual(len({call.args[0] for call in checks.call_args_list}), 4)
        (self.release.output_dir/"actual_release_lease.json").write_bytes(b"tampered NEW joint lease")
        with self.assertRaises(RuntimeError):
            bank.observe_joint(prepare_joint_request(population, solution, state_index=1))

    def test_changed_gene_header_or_missing_original_count_row_is_not_repaired(self):
        inputs = real_adapter.load_joint_inputs(self.release)
        for case, transform in (("B1", lambda lines: [lines[0].replace("CXCL9", "MISSING_GENE")] + lines[1:]),
                                ("C1", lambda lines: lines[:1] + lines[2:])):
            spec = self.release.cases[case]["counts"]
            path = self.root/spec["path"]
            lines = gzip.decompress(path.read_bytes()).decode().splitlines()
            path.write_bytes(gzip.compress(("\n".join(transform(lines))+"\n").encode(), mtime=0))
            spec.update(_pin(path, self.root))
            with self.assertRaises(ValueError):
                inputs.load_fitting_counts(case)
            with self.assertRaisesRegex(PermissionError, "already attempted"):
                inputs.load_fitting_counts(case)


if __name__ == "__main__":
    unittest.main()

