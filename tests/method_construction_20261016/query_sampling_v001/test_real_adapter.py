"""New adapter checks and reusable wholly invented actual-format fixtures."""
from dataclasses import FrozenInstanceError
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
from virtualst.method_construction_20261016.query_sampling_v001 import release, real_adapter
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.packet import compile_packet_design, compile_padded_srs_design
from virtualst.method_construction_20261016.query_sampling_v001.inference import prepare_acquisition, estimate_query, AcquisitionRequest

OWNED_WORK = release.WORK_ROOT / "release_adapter"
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


class _ClaimedFixtureRelease(release.VerifiedSamplingRelease):
    """Adapter isolation double; the real immutable verifier has separate tests."""
    def __init__(self, root, cases, projection):
        for key, value in {"input_root": root, "output_dir": root/"output", "cases": cases,
            "configuration": {"projection": projection}, "config_sha256": "1"*64,
            "options": dict(release.FIXED_OPTIONS), "_test_started": True, "_test_claimed": True,
            "_state": SimpleNamespace(claimed=True)}.items():
            object.__setattr__(self, key, value)

    @property
    def invocation_started(self):
        return self._test_started

    def assert_claimed(self):
        if not self._test_claimed:
            raise PermissionError("No exclusive claimed fixture release")


def _designs(inputs, case="E1"):
    image = inputs.images[case]
    rows = [i for i, xy in enumerate(image.native_grid_xy) if tuple(xy) != (3, 3)]
    base = compile_geometry(tuple(image.support_ids[i] for i in rows), image.native_grid_xy[rows],
        query_id=case+":tile:0,0", source_group=image.source_group, geometry_input_id=image.input_identity)
    designs = [compile_packet_design(base), compile_padded_srs_design(base)]
    return {d.fingerprint: d for d in designs}


def _seal(verified, allowed_by_case, *, model_ids=None, fields=None):
    output = verified.output_dir
    output.mkdir(exist_ok=False)
    (output/"plans").mkdir()
    (output/"actual_release_lease.json").write_text("invented exclusive lease", encoding="utf-8")
    (output/"invocation_started.json").write_text("invented consumed invocation", encoding="utf-8")
    barrier = PredictionBarrier(output, model_ids or real_adapter.MODEL_IDS,
        fields or tuple("case_plan:"+c for c in release.ALL_CASE_IDS))
    artifact = output/"invented_model.txt"
    artifact.write_text("invented frozen model bytes", encoding="utf-8")
    for model in barrier.required_model_ids:
        barrier.register_model(model, artifact)
    for case in release.ALL_CASE_IDS:
        if "case_plan:"+case not in barrier.required_field_ids:
            continue
        plan = output/"plans"/(case+"_case_plan.json")
        plan.write_text(json.dumps({"case_id": case, "source_group": release.CASE_SOURCE_GROUPS[case],
            "allowed_design_fingerprints": sorted(allowed_by_case.get(case, {}))}), encoding="utf-8")
        barrier.register_field("case_plan:"+case, plan)
    barrier.seal()
    return barrier


def _prediction_receipt(verified, allowed, case="E1"):
    directory = verified.output_dir/"predictions"
    directory.mkdir(exist_ok=True)
    archive = directory/(case+".npz")
    with archive.open("xb") as stream:
        np.savez(stream, invented_predictions=np.asarray([1.]))
    path = directory/(case+"_predictions.json")
    path.write_text(json.dumps({"case_id": case, "source_group": release.CASE_SOURCE_GROUPS[case],
        "allowed_design_fingerprints": sorted(allowed),
        "status": "ALL_SPARSE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION",
        "predictions": _pin(archive, verified.output_dir), "arrays": ["invented_predictions"]}), encoding="utf-8")
    return path, sha256(path.read_bytes()).hexdigest()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        OWNED_WORK.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="adapter_", dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        cases, projection = write_sampling_format_fixture(self.root, include_missing_isolate=True)
        self.release = _ClaimedFixtureRelease(self.root, cases, projection)

    def test_new_marker_claim_and_consumed_attempt_precede_numeric_loader(self):
        fake = SimpleNamespace(assert_claimed=lambda: None, invocation_started=True,
                               options={"execution_kind": "actual_scientific"})
        with patch("virtualst.cohort.load_cached_image") as loader:
            with self.assertRaisesRegex(TypeError, "VerifiedSamplingRelease"):
                real_adapter.load_sampling_inputs(fake)
            loader.assert_not_called()
        for claimed, started in ((False, True), (True, False)):
            object.__setattr__(self.release, "_test_claimed", claimed)
            object.__setattr__(self.release, "_test_started", started)
            with patch("virtualst.cohort.load_cached_image") as loader:
                with self.assertRaises(PermissionError):
                    real_adapter.load_sampling_inputs(self.release)
                loader.assert_not_called()

    def test_H_projection_intake_keeps_counts_lazy_and_old_H_identity_exact(self):
        with patch("gzip.GzipFile") as gzip_reader, patch("virtualst.data.load_her2st_counts") as loader:
            inputs = real_adapter.load_sampling_inputs(self.release)
            gzip_reader.assert_not_called()
            loader.assert_not_called()
        self.assertEqual(tuple(inputs.images), release.ALL_CASE_IDS)
        self.assertEqual(inputs.projection.n_components, 8)
        for case, image in inputs.images.items():
            record = self.release.cases[case]
            self.assertEqual(image.input_identity, _input_identity(self.release, case, "H+C",
                {"features": record["features"], "selection": record["selection"]}))
            self.assertEqual(image.provenance["execution_kind"], "actual_scientific")
        self.assertNotIn("CD3E", inputs.coverage["A1"].gene_ids)

    def test_B_D_full_fitting_counts_exact_join_and_one_attempt(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        for forbidden in ("A1", "E1"):
            with self.assertRaises(PermissionError):
                inputs.load_fitting_counts(forbidden)
        counts = inputs.load_fitting_counts("C1")
        self.assertNotIn("3x3", counts.support_ids)
        self.assertEqual(counts.gene_ids, release.SIX_GENE_IDS)
        for i, ident in enumerate(counts.support_ids):
            for j, gene in enumerate(counts.gene_ids):
                self.assertEqual(counts.counts[i, j], invented_count("C1", ident, gene))
        with self.assertRaisesRegex(PermissionError, "already attempted"):
            inputs.load_fitting_counts("C1")

    def test_held_decode_only_after_exact_H_seal_and_one_case_open(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        allowed = _designs(inputs)
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(TypeError):
                inputs.open_held_case("E1", None, allowed)
            with self.assertRaises(PermissionError):
                inputs.open_held_case("A1", None, allowed)
            loader.assert_not_called()
        barrier = _seal(self.release, {"E1": allowed})
        from virtualst.data import load_her2st_counts
        with patch("virtualst.data.load_her2st_counts", wraps=load_her2st_counts) as loader:
            bank = inputs.open_held_case("E1", barrier, allowed)
            self.assertEqual(loader.call_count, 1)
            with self.assertRaisesRegex(PermissionError, "already attempted"):
                inputs.open_held_case("E1", barrier, allowed)
            self.assertEqual(loader.call_count, 1)
        with self.assertRaises((FrozenInstanceError, AttributeError, TypeError)):
            bank.arbitrary = "no"
        self.assertFalse(hasattr(bank, "counts"))

    def test_strict_design_plan_and_missing_active_support_denied_before_decode(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        allowed = _designs(inputs)
        barrier = _seal(self.release, {"E1": allowed})
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(BarrierViolation):
                inputs.open_held_case("E1", barrier, {})
            loader.assert_not_called()
        self.release.cases["E1"]["coverage"]["support_ids"].remove("0x0")
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(BarrierViolation):
                inputs.open_held_case("E1", barrier, allowed)
            loader.assert_not_called()

    def test_sparse_observation_exact_S_genes_request_and_truth_postprediction(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        allowed = _designs(inputs)
        barrier = _seal(self.release, {"E1": allowed})
        bank = inputs.open_held_case("E1", barrier, allowed)
        design = next(iter(allowed.values()))
        request = prepare_acquisition(design, draw_index=0)
        observation = bank.observe(request)
        self.assertEqual(observation.endpoint_ids, request.endpoint_ids)
        self.assertEqual(observation.gene_ids, release.SIX_GENE_IDS)
        self.assertEqual(observation.counts.shape, (4, 6))
        self.assertTrue(observation.observed.all())
        self.assertFalse(observation.counts.flags.writeable)
        self.assertTrue(estimate_query(design, request, observation).available)
        with self.assertRaisesRegex(PermissionError, "already attempted"):
            bank.observe(request)
        altered = AcquisitionRequest(request.geometry_fingerprint, request.query_id, request.source_group,
            request.draw_index, request.sampled_edge_ids, ("3x3",)+request.endpoint_ids[1:], ())
        with self.assertRaises(ValueError):
            bank.observe(altered)
        with self.assertRaises(ValueError):
            AcquisitionRequest(request.geometry_fingerprint, request.query_id, request.source_group,
                request.draw_index, request.sampled_edge_ids, request.endpoint_ids, (), gene_ids=("FAKE",)*6)
        with self.assertRaises((ValueError, PermissionError)):
            bank.truth_for_evaluation(design, predictions_path=self.release.output_dir/"missing.json", expected_sha256="1"*64)
        path, digest = _prediction_receipt(self.release, allowed)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bank.truth_for_evaluation(design, predictions_path=path, expected_sha256="0"*64)
        truth = bank.truth_for_evaluation(design, predictions_path=path, expected_sha256=digest)
        expected = []
        for a, b in design.edge_ids:
            aa = sum(invented_count("E1", a, g) for g in release.SIX_GENE_IDS[:2])
            ab = sum(invented_count("E1", a, g) for g in release.SIX_GENE_IDS[2:])
            ba = sum(invented_count("E1", b, g) for g in release.SIX_GENE_IDS[:2])
            bb = sum(invented_count("E1", b, g) for g in release.SIX_GENE_IDS[2:])
            expected.append((aa*bb+ba*ab)/2)
        np.testing.assert_array_equal(truth, expected)
        self.assertFalse(truth.flags.writeable)
        archive = self.release.output_dir/"predictions/E1.npz"
        archive.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            bank.truth_for_evaluation(design, predictions_path=path, expected_sha256=digest)

    def test_projection_wrong_expected_identity_refuses_historical_array_loader(self):
        self.release.configuration["projection"]["expected_identity"] = "0"*64
        with patch.object(WeightedPCAProjection, "load") as loader:
            with self.assertRaisesRegex(ValueError, "approved projection identity"):
                real_adapter.load_sampling_inputs(self.release)
            loader.assert_not_called()

    def test_full_evaluation_gate_rechecks_model_while_sparse_observe_uses_frozen_session(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        allowed = _designs(inputs)
        barrier = _seal(self.release, {"E1": allowed})
        bank = inputs.open_held_case("E1", barrier, allowed)
        (self.release.output_dir/"invented_model.txt").write_bytes(b"tampered")
        design = next(iter(allowed.values()))
        self.assertEqual(bank.observe(prepare_acquisition(design, draw_index=0)).counts.shape, (4, 6))
        path, digest = _prediction_receipt(self.release, allowed)
        with self.assertRaises(BarrierViolation):
            bank.truth_for_evaluation(design, predictions_path=path, expected_sha256=digest)

    def test_sparse_session_rejects_lease_stat_change_without_bulk_rehash(self):
        inputs = real_adapter.load_sampling_inputs(self.release)
        allowed = _designs(inputs)
        barrier = _seal(self.release, {"E1": allowed})
        bank = inputs.open_held_case("E1", barrier, allowed)
        design = next(iter(allowed.values()))
        with patch.object(PredictionBarrier, "verify", side_effect=AssertionError("bulk rehash")), \
                patch.object(_ClaimedFixtureRelease, "assert_claimed", side_effect=AssertionError("input rehash")):
            observation = bank.observe(prepare_acquisition(design, draw_index=0))
            self.assertEqual(observation.counts.shape, (4, 6))
        (self.release.output_dir/"actual_release_lease.json").write_bytes(b"changed lease bytes")
        with self.assertRaisesRegex(RuntimeError, "stat identity changed"):
            bank.observe(prepare_acquisition(design, draw_index=1))


class SessionRuntimeChecks(unittest.TestCase):
    """Control-file-only fixtures, without PCA/model fitting or real payloads."""
    def setUp(self):
        work=release.WORK_ROOT/'runtime_fix_v002'/'tests'
        work.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=work,prefix='session-')
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)

    def session(self,name='output'):
        root=self.root/name;root.mkdir()
        for filename in ('actual_release_lease.json','invocation_started.json','prediction_barrier.json'):
            (root/filename).write_text(json.dumps({'fixture':'invented','control':filename}),encoding='utf-8')
        declared=SimpleNamespace(output_dir=root,_state=SimpleNamespace(claimed=True),invocation_started=True)
        barrier=SimpleNamespace(receipt_path=root/'prediction_barrier.json')
        return declared,barrier,real_adapter._SessionSnapshot.capture(declared,barrier)

    def test_sparse_verify_does_not_repeat_resolve_or_parent_ancestry_after_capture(self):
        with patch.object(release._guard,'_no_links',wraps=release._guard._no_links) as ancestry:
            declared,barrier,snapshot=self.session()
            self.assertEqual(ancestry.call_count,4)
        original=Path.lstat
        with patch.object(release._guard,'_no_links',side_effect=AssertionError('Repeated parent ancestry after capture')), \
                patch.object(Path,'resolve',side_effect=AssertionError('Repeated filesystem resolve after capture')), \
                patch.object(Path,'lstat',autospec=True,side_effect=original) as checks:
            snapshot.verify()
        self.assertEqual(checks.call_count,4)
        self.assertEqual({call.args[0] for call in checks.call_args_list},
            {declared.output_dir,declared.output_dir/'actual_release_lease.json',
             declared.output_dir/'invocation_started.json',barrier.receipt_path})

    def test_every_control_file_change_missing_and_directory_replacement_is_denied(self):
        for i,name in enumerate(('actual_release_lease.json','invocation_started.json','prediction_barrier.json')):
            for change in ('bytes','missing','directory'):
                with self.subTest(name=name,change=change):
                    declared,_,snapshot=self.session(f'case-{i}-{change}')
                    path=declared.output_dir/name
                    if change=='bytes':
                        path.write_bytes(b'changed invented control bytes')
                    else:
                        path.unlink()
                        if change=='directory':
                            path.mkdir()
                    with self.assertRaises((RuntimeError,OSError)):
                        snapshot.verify()

    def test_direct_control_reparse_flag_is_denied_even_with_matching_identity(self):
        declared,_,snapshot=self.session()
        target=declared.output_dir/'actual_release_lease.json';original=Path.lstat
        def reparse(path):
            value=original(path)
            if path!=target:
                return value
            fields={name:getattr(value,name) for name in
                ('st_mode','st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')}
            return SimpleNamespace(**fields,st_file_attributes=0x400)
        with patch.object(Path,'lstat',autospec=True,side_effect=reparse),self.assertRaisesRegex(RuntimeError,'reparse|link'):
            snapshot.verify()

    def test_claim_start_and_output_identity_remain_required(self):
        declared,_,snapshot=self.session();declared._state.claimed=False
        with self.assertRaises(PermissionError):
            snapshot.verify()
        declared._state.claimed=True;declared.invocation_started=False
        with self.assertRaises(PermissionError):
            snapshot.verify()
        declared.invocation_started=True;original=Path.lstat
        def swapped(path):
            value=original(path)
            if path!=declared.output_dir:
                return value
            fields={name:getattr(value,name) for name in
                ('st_mode','st_dev','st_size','st_mtime_ns','st_ctime_ns')}
            return SimpleNamespace(**fields,st_ino=value.st_ino+1,st_file_attributes=0)
        with patch.object(Path,'lstat',autospec=True,side_effect=swapped),self.assertRaises(RuntimeError):
            snapshot.verify()

    def test_legitimate_output_growth_and_initial_ancestry_check_are_preserved(self):
        declared,_,snapshot=self.session()
        (declared.output_dir/'invented_prediction.json').write_text('{}',encoding='utf-8')
        snapshot.verify()
        with patch.object(release._guard,'_no_links',side_effect=ValueError('Rejected invented parent reparse')):
            with self.assertRaisesRegex(ValueError,'parent reparse'):
                real_adapter._SessionSnapshot.capture(declared,SimpleNamespace(receipt_path=declared.output_dir/'prediction_barrier.json'))


if __name__ == "__main__":
    unittest.main()
