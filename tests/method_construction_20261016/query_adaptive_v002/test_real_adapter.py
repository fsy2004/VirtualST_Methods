"""Constructed disk inputs exercise the actual H/count parser and assay bank."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.barrier import BarrierViolation, PredictionBarrier
from virtualst.method_construction_20261016.query_pilot_v001.learning import WeightedPCAProjection, source_balanced_weights
from virtualst.method_construction_20261016.query_pilot_v001.real_adapter import _input_identity
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.features import compile_h_context
from virtualst.method_construction_20261016.query_adaptive_v002 import release, real_adapter
from virtualst.method_construction_20261016.query_adaptive_v002.contract import PreparedContext, AdaptiveCounts

OWNED_WORK = release.FIXTURE_ROOT / "adapter_tests"
FIT_IDS = ("B1", "C1", "D1")
POLICIES = tuple(sorted(("adaptive-fixture", "no-rna-fixture", "uniform-fixture")))


def _pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def invented_count(case, ident, gene):
    x, y = map(int, ident.split("x"))
    return (release.ALL_CASE_IDS.index(case)+3*x+2*y+release.SIX_GENE_IDS.index(gene)) % 7


def write_adaptive_format_fixture(root, *, full_tile=False, include_missing_isolate=False):
    """Invent native TSV/gzip/768D caches and a fixture-only B-D PCA8 artifact."""
    root = Path(root).resolve()
    if root == OWNED_WORK.resolve() or not root.is_relative_to(OWNED_WORK.resolve()):
        raise ValueError("Constructed fixture must stay in its owned distinct work child")
    directory = root/"invented"
    directory.mkdir(parents=True, exist_ok=False)
    points = [(x, y) for y in range(4 if full_tile else 2) for x in range(4 if full_tile else 3)]
    if include_missing_isolate and not full_tile:
        points.append((3, 3))
    grid = np.asarray(points, dtype=np.int64)
    ids = tuple(f"{x}x{y}" for x, y in grid)
    cases, h = {}, {}
    rng = np.random.default_rng(20261017)
    for index, case in enumerate(release.ALL_CASE_IDS):
        values = rng.normal(size=(len(grid), 768))/10
        pixel = grid.astype(float)*40.25+index
        order = np.roll(np.arange(len(grid))[::-1], index)
        cache = directory/(case+".npz")
        with cache.open("xb") as stream:
            np.savez_compressed(stream, embeddings=values[order], spot_ids=np.asarray(ids)[order],
                                pixel_xy=pixel[order], grid_xy=grid[order])
        h[case] = values[order]
        selection = directory/(case+".tsv")
        selection.write_text("x\ty\tpixel_x\tpixel_y\n"+"".join(
            f"{x}\t{y}\t{px}\t{py}\n" for (x,y),(px,py) in zip(grid,pixel)), encoding="utf-8")
        coverage_ids = tuple(reversed(ids))
        if include_missing_isolate and not full_tile and case in ("C1", "E1"):
            coverage_ids = tuple(v for v in coverage_ids if v != "3x3")
        counts = None
        if case != "A1":
            genes = ("CD8B", "INVENTED_UNUSED", "CD3D", "CXCL10", "CD3E", "CXCL9", "CD8A")
            content = "spot\t"+"\t".join(genes)+"\n"
            for ident in np.roll(np.asarray(coverage_ids), 1):
                content += str(ident)+"\t"+"\t".join("unused" if g == "INVENTED_UNUSED"
                    else str(invented_count(case, str(ident), g)) for g in genes)+"\n"
            path = directory/(case+".counts.gz")
            path.write_bytes(gzip.compress(content.encode(), mtime=0))
            counts = {**_pin(path,root), "header_columns": len(genes),
                "ordered_gene_ids_sha256": sha256(json.dumps(genes,separators=(",",":")).encode()).hexdigest()}
        cases[case] = {"section": case, "source_group": release.CASE_SOURCE_GROUPS[case],
            "role": release.CASE_ROLES[case], "features": {**_pin(cache,root), "n_support": len(ids), "width": 768},
            "selection": _pin(selection,root), "counts": counts,
            "coverage": {"support_ids": list(coverage_ids), "gene_ids": [g for g in release.SIX_GENE_IDS
                if not (case == "A1" and g == "CD3E")]}, "image_producer_identity": "wholly-invented-adaptive-image"}
    input_ids = {case: _input_identity(None,case,"H+C",{
        "features": cases[case]["features"], "selection": cases[case]["selection"]}) for case in FIT_IDS}
    fit_cases = tuple(case for case in FIT_IDS for _ in range(len(grid)))
    projection = WeightedPCAProjection.fit(np.concatenate([h[c] for c in FIT_IDS]),
        source_balanced_weights(fit_cases), fit_row_ids=tuple(case+":"+str(i) for case in FIT_IDS for i in range(len(grid))),
        fit_case_ids=fit_cases, feature_producer_identity="wholly-invented-adaptive-image",
        fit_boundary="invented B-D fixture only", ancestry={"H_inputs": ",".join(input_ids[c] for c in FIT_IDS)},
        n_components=8, rank_rtol=1e-12)
    projection.save(directory/"projection")
    return cases, {"metadata": _pin(directory/"projection.json",root),
        "arrays": _pin(directory/"projection.npz",root), "expected_identity": projection.identity}


class _ClaimedFixtureRelease(release.VerifiedAdaptiveRelease):
    """Isolation double; exact release/claim/hash behavior has its own disk tests."""
    def __init__(self, root, cases, projection):
        for name,value in {"input_root": root, "output_dir": root/"output", "cases": cases,
            "configuration": {"projection": projection, "schema": release.SCHEMA}, "config_sha256": "1"*64,
            "options": dict(release.FIXED_OPTIONS), "_test_started": True, "_test_claimed": True,
            "_state": SimpleNamespace(claimed=True)}.items():
            object.__setattr__(self,name,value)

    @property
    def invocation_started(self):
        return self._test_started

    def assert_claimed(self):
        if not self._test_claimed:
            raise PermissionError("No exclusive claimed fixture release")


def _prepared(inputs, case="E1", *, census=False):
    image = inputs.images[case]
    positions = dict(zip(image.support_ids,image.native_grid_xy))
    identifiers = tuple(v for v in image.support_ids if not census or v in ("0x0","0x1","1x0","1x1"))
    design = compile_geometry(identifiers,np.asarray([positions[v] for v in identifiers]),
        query_id=case+":tile:0,0",source_group=image.source_group,geometry_input_id=image.input_identity)
    h = compile_h_context(design,image,inputs.projection,expected_projection_identity=inputs.projection.identity)
    return PreparedContext(design,h)


def seal_fixture(released, inputs, *, census=False, overrides=None, policy_ids=POLICIES):
    output = released.output_dir
    (output/"models").mkdir()
    (output/"plans").mkdir()
    barrier = PredictionBarrier(output,real_adapter.MODEL_IDS,
        tuple(real_adapter.CASE_FIELD_PREFIX+c for c in release.ALL_CASE_IDS))
    contexts = {}
    for name in real_adapter.MODEL_IDS:
        path = output/"models"/(name+".json")
        path.write_text(json.dumps({"invented_frozen_model":name}),encoding="utf-8")
        barrier.register_model(name,(path,))
    for case in release.ALL_CASE_IDS:
        prepared = (overrides or {}).get(case) or _prepared(inputs,case,census=census)
        contexts[case] = {prepared.identity:prepared}
        path = output/"plans"/(case+"_case_plan.json")
        path.write_text(json.dumps({"case_id":case,"source_group":release.CASE_SOURCE_GROUPS[case],
            "allowed_prepared_context_identities":sorted(contexts[case]),
            "allowed_policy_identities":list(policy_ids)}),encoding="utf-8")
        barrier.register_field(real_adapter.CASE_FIELD_PREFIX+case,(path,))
    barrier.seal()
    return barrier,contexts


class RealAdapterTests(unittest.TestCase):
    def setUp(self):
        OWNED_WORK.mkdir(parents=True,exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="adapter_",dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        cases,projection = write_adaptive_format_fixture(self.root,include_missing_isolate=True)
        self.release = _ClaimedFixtureRelease(self.root,cases,projection)
        self.release.output_dir.mkdir()
        for name in ("actual_release_lease.json","invocation_started.json"):
            (self.release.output_dir/name).write_text('{"invented_fixture":true}',encoding="utf-8")

    def open_case(self, *, census=False):
        inputs = real_adapter.load_adaptive_inputs(self.release)
        barrier,contexts = seal_fixture(self.release,inputs,census=census)
        bank = inputs.open_held_case("E1",barrier,contexts["E1"])
        return inputs,barrier,contexts,bank

    @staticmethod
    def scorer(prepared,seen=None):
        def score(index,pilot):
            if type(pilot) is not AdaptiveCounts or pilot.stage != "pilot" or pilot.counts.shape != (2,6):
                raise AssertionError("Only the typed two-row pilot may enter the learner")
            if seen is not None:
                seen.append(pilot.endpoint_ids)
            values = np.ones(prepared.design.n_edges)
            values[index] = 0
            return values
        return score

    def persist(self,contexts, *,case="E1",value=0.):
        directory = self.release.output_dir/"predictions"
        directory.mkdir(exist_ok=True)
        artifact = directory/(case+".npz")
        with artifact.open("xb") as stream:
            np.savez(stream,prediction=np.asarray([value]))
        path = directory/(case+"_predictions.json")
        path.write_text(json.dumps({"case_id":case,"source_group":release.CASE_SOURCE_GROUPS[case],
            "status":real_adapter.PREDICTION_STATUS,
            "allowed_prepared_context_identities":sorted(contexts[case]),
            "allowed_policy_identities":list(POLICIES),"predictions":_pin(artifact,self.release.output_dir)}),encoding="utf-8")
        return path,sha256(path.read_bytes()).hexdigest()

    def test_numeric_intake_requires_new_claim_and_consumed_schema(self):
        with self.assertRaises(TypeError):
            real_adapter.load_adaptive_inputs(object())
        object.__setattr__(self.release,"_test_started",False)
        with self.assertRaises(PermissionError):
            real_adapter.load_adaptive_inputs(self.release)
        object.__setattr__(self.release,"_test_started",True)
        self.release.configuration["schema"] = "old"
        with self.assertRaises(PermissionError):
            real_adapter.load_adaptive_inputs(self.release)

    def test_h_only_load_and_fit_source_once_no_held_counts(self):
        original = real_adapter._FitCountProvider._read
        with patch.object(real_adapter._FitCountProvider,"_read",autospec=True,side_effect=original) as reads:
            inputs = real_adapter.load_adaptive_inputs(self.release)
            self.assertEqual(reads.call_count,0)
            for case in ("A1","E1","UNKNOWN_ALIAS"):
                with self.assertRaises(PermissionError):
                    inputs.load_fitting_counts(case)
            counts = inputs.load_fitting_counts("B1")
            self.assertEqual(counts.case_id,"B1")
            with self.assertRaisesRegex(PermissionError,"already attempted"):
                inputs.load_fitting_counts("B1")
            self.assertEqual(reads.call_count,1)
        self.assertNotIn("CD3E",inputs.coverage["A1"].gene_ids)
        self.assertFalse(inputs.images["E1"].embeddings.flags.writeable)

    def test_all_models_plans_policies_and_H_bound_before_one_held_decode(self):
        inputs = real_adapter.load_adaptive_inputs(self.release)
        unsealed = PredictionBarrier(self.release.output_dir,real_adapter.MODEL_IDS,
            tuple(real_adapter.CASE_FIELD_PREFIX+c for c in release.ALL_CASE_IDS))
        prepared = _prepared(inputs)
        with patch.object(real_adapter._FitCountProvider,"_read",side_effect=AssertionError("premature decode")):
            with self.assertRaises(BarrierViolation):
                inputs.open_held_case("E1",unsealed,{prepared.identity:prepared})
            for case in ("A1","B1","UNKNOWN_ALIAS"):
                with self.assertRaises(PermissionError):
                    inputs.open_held_case(case,unsealed,{prepared.identity:prepared})
        barrier,contexts = seal_fixture(self.release,inputs)
        original = real_adapter._FitCountProvider._read
        with patch.object(real_adapter._FitCountProvider,"_read",autospec=True,side_effect=original) as reads:
            bank = inputs.open_held_case("E1",barrier,contexts["E1"])
            with self.assertRaisesRegex(PermissionError,"already attempted"):
                inputs.open_held_case("E1",barrier,contexts["E1"])
            self.assertEqual(reads.call_count,1)
        self.assertFalse(hasattr(bank,"counts"))
        self.assertFalse(hasattr(bank,"observe"))
        self.assertFalse(hasattr(bank,"full_field"))
        with self.assertRaises((FrozenInstanceError,AttributeError,TypeError)):
            bank.counts = None

    def test_forged_H_rejected_by_frozen_compiler_before_held_decoder(self):
        inputs = real_adapter.load_adaptive_inputs(self.release)
        original = _prepared(inputs)
        altered_h = replace(original.image_context,features=original.image_context.features+.01)
        altered = PreparedContext(original.design,altered_h)
        barrier,contexts = seal_fixture(self.release,inputs,overrides={"E1":altered})
        with patch.object(real_adapter._FitCountProvider,"_read",side_effect=AssertionError("held decode")):
            with self.assertRaisesRegex(BarrierViolation,"frozen training-only PCA8"):
                inputs.open_held_case("E1",barrier,contexts["E1"])

    def test_incomplete_preheld_policy_bank_rejected_before_decoder(self):
        inputs = real_adapter.load_adaptive_inputs(self.release)
        barrier,contexts = seal_fixture(self.release,inputs,policy_ids=POLICIES[:2])
        with patch.object(real_adapter._FitCountProvider,"_read",side_effect=AssertionError("held decode")):
            with self.assertRaisesRegex(BarrierViolation,"exactly three"):
                inputs.open_held_case("E1",barrier,contexts["E1"])

    def test_sparse_stage_order_typed_pilot_only_S_rows_and_single_use(self):
        _,_,contexts,bank = self.open_case()
        prepared = next(iter(contexts["E1"].values()))
        seen = []
        broker = bank.new_acquisition(prepared,self.scorer(prepared,seen),
            policy_identity=POLICIES[0],acquisition_identity="invented-history-01")
        result = broker.run(np.random.default_rng(4),exact_history=(0,1,("1x1",)))
        self.assertEqual(result.unique_endpoints_observed,4)
        self.assertEqual(result.observation.endpoint_ids,("0x0","0x1","1x0","1x1"))
        self.assertTrue(all(set(ids) <= set(result.observation.endpoint_ids) for ids in seen))
        events = list(result.events)
        freeze = next(e["index"] for e in events if e["event"] == "CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA")
        later_reads = [e for e in events if e["event"] == "REQUEST_ISSUED" and e["stage"] != "pilot"]
        self.assertTrue(later_reads and all(e["index"] > freeze for e in later_reads))
        expected = [[invented_count("E1",ident,g) for g in release.SIX_GENE_IDS]
                    for ident in result.observation.endpoint_ids]
        np.testing.assert_array_equal(result.observation.counts,expected)
        with self.assertRaisesRegex(RuntimeError,"consumed"):
            broker.run(np.random.default_rng(4))
        with self.assertRaisesRegex(PermissionError,"consumed"):
            bank.new_acquisition(prepared,self.scorer(prepared),policy_identity=POLICIES[0],
                                 acquisition_identity="invented-history-01")
        with self.assertRaises(PermissionError):
            bank.new_acquisition(prepared,self.scorer(prepared),policy_identity="post-held-new-policy",
                                 acquisition_identity="invented-02")
        with self.assertRaises(PermissionError):
            bank.new_acquisition(replace(prepared),self.scorer(prepared),policy_identity=POLICIES[0],
                                 acquisition_identity="invented-03")
        # Even extracting the private closure cannot turn it into an arbitrary
        # full-truth callback: it needs the broker's just-issued exact event.
        with self.assertRaises(PermissionError):
            broker._observer(("2x0",),stage="padding",request_identity="forged")

    def test_sparse_read_uses_four_nofollow_controls_without_full_rehash(self):
        _,_,contexts,bank = self.open_case()
        prepared = next(iter(contexts["E1"].values()))
        broker = bank.new_acquisition(prepared,self.scorer(prepared),policy_identity=POLICIES[0],
                                      acquisition_identity="invented-lstat")
        original = Path.lstat
        with patch.object(release._guard,"_no_links",side_effect=AssertionError("ancestry per read")), \
             patch.object(Path,"resolve",side_effect=AssertionError("resolve per read")), \
             patch.object(Path,"lstat",autospec=True,side_effect=original) as checks:
            result = broker.run(np.random.default_rng(5),exact_history=(0,1,("1x1",)))
        n_reads = sum(e["event"] == "REQUEST_ISSUED" for e in result.events)
        self.assertEqual(checks.call_count,4*n_reads)
        self.assertEqual(len({call.args[0] for call in checks.call_args_list}),4)
        broker2 = bank.new_acquisition(prepared,self.scorer(prepared),policy_identity=POLICIES[0],
                                       acquisition_identity="invented-tamper")
        (self.release.output_dir/"actual_release_lease.json").write_bytes(b"changed lease")
        with self.assertRaises(RuntimeError):
            broker2.run(np.random.default_rng(5))

    def test_persist_before_truth_same_native_t_and_archive_tamper(self):
        _,_,contexts,bank = self.open_case()
        prepared = next(iter(contexts["E1"].values()))
        absent = self.release.output_dir/"predictions/E1_predictions.json"
        with self.assertRaises(PermissionError):
            bank.truth_for_evaluation(prepared,predictions_path=absent,expected_sha256="0"*64)
        result = bank.new_acquisition(prepared,self.scorer(prepared),policy_identity=POLICIES[0],
            acquisition_identity="persisted-history").run(np.random.default_rng(3),exact_history=(0,1,("1x1",)))
        path,digest = self.persist(contexts,value=result.prediction.value)
        truth = bank.truth_for_evaluation(prepared,predictions_path=path,expected_sha256=digest)
        expected = []
        for a,b in prepared.design.edge_ids:
            aa,ab = (sum(invented_count("E1",a,g) for g in genes)
                     for genes in (release.SIX_GENE_IDS[:2],release.SIX_GENE_IDS[2:]))
            ba,bb = (sum(invented_count("E1",b,g) for g in genes)
                     for genes in (release.SIX_GENE_IDS[:2],release.SIX_GENE_IDS[2:]))
            expected.append((aa*bb+ba*ab)/2)
        np.testing.assert_array_equal(truth,expected)
        self.assertFalse(truth.flags.writeable)
        with self.assertRaises(ValueError):
            bank.truth_for_evaluation(prepared,predictions_path=path,expected_sha256="0"*64)
        saved = json.loads(path.read_text())
        saved["allowed_policy_identities"] = []
        path.write_text(json.dumps(saved),encoding="utf-8")
        with self.assertRaises(PermissionError):
            bank.truth_for_evaluation(prepared,predictions_path=path,expected_sha256=sha256(path.read_bytes()).hexdigest())
        saved["allowed_policy_identities"] = list(POLICIES)
        path.write_text(json.dumps(saved),encoding="utf-8")
        (self.release.output_dir/"predictions/E1.npz").write_bytes(b"changed invented predictions")
        with self.assertRaises(ValueError):
            bank.truth_for_evaluation(prepared,predictions_path=path,expected_sha256=sha256(path.read_bytes()).hexdigest())

    def test_census_known_T_never_calls_policy_and_still_persists_before_truth(self):
        _,_,contexts,bank = self.open_case(census=True)
        prepared = next(iter(contexts["E1"].values()))
        def forbidden(*args):
            raise AssertionError("Census cannot need a pilot policy")
        result = bank.new_acquisition(prepared,forbidden,policy_identity=POLICIES[0],
                                      acquisition_identity="invented-census").run(np.random.default_rng(6))
        self.assertTrue(prepared.is_census)
        self.assertEqual(result.unique_endpoints_observed,4)
        path,digest = self.persist(contexts,value=result.prediction.value)
        truth = bank.truth_for_evaluation(prepared,predictions_path=path,expected_sha256=digest)
        self.assertEqual(result.prediction.value,float(np.mean(truth)))

    def test_changed_required_gene_or_missing_native_row_is_error_never_repaired(self):
        inputs = real_adapter.load_adaptive_inputs(self.release)
        for case,transform in (("B1",lambda rows:[rows[0].replace("CXCL9","MISSING_GENE")]+rows[1:]),
                               ("C1",lambda rows:rows[:1]+rows[2:])):
            spec = self.release.cases[case]["counts"]
            path = self.root/spec["path"]
            rows = gzip.decompress(path.read_bytes()).decode().splitlines()
            path.write_bytes(gzip.compress(("\n".join(transform(rows))+"\n").encode(),mtime=0))
            spec.update(_pin(path,self.root))
            with self.assertRaises(ValueError):
                inputs.load_fitting_counts(case)
            with self.assertRaisesRegex(PermissionError,"already attempted"):
                inputs.load_fitting_counts(case)


if __name__ == "__main__":
    unittest.main()
