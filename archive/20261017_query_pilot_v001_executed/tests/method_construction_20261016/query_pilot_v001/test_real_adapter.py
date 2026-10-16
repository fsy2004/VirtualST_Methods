"""Actual-format adapter checks using solely newly invented on-disk values."""
from __future__ import annotations

from hashlib import sha256
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.barrier import (
    BarrierViolation, HeldTruthGate, PredictionBarrier)
from virtualst.method_construction_20261016.query_pilot_v001.contract import (
    ALL_CASE_IDS, EVAL_CASE_IDS, FIT_CASE_IDS, SIX_GENE_IDS)
from virtualst.method_construction_20261016.query_pilot_v001.real_adapter import (
    load_actual_inputs)
from virtualst.method_construction_20261016.query_pilot_v001.release import (
    VerifiedActualRelease)


WORK_ROOT = Path(__file__).resolve().parents[3] / "work/method_construction_20261016/query_pilot_v001/adapter"
ARMS = ("mean_product", "training_query_constant", "calibration_ridge",
        "additive_image_ridge", "directed_pair_outer_ridge")
SOURCE_GROUPS = {"A1": "HER2ST_2021_A", "B1": "HER2ST_2021_B",
    "C1": "HER2ST_2021_C", "D1": "HER2ST_2021_D",
    "E1": "STNET_HER2ST_BC23567", "F1": "STNET_HER2ST_BC23810",
    "G2": "STNET_HER2ST_BC23903", "H1": "STNET_HER2ST_BC24044"}


def _pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload),
            "sha256": sha256(payload).hexdigest()}


def invented_count(case_index, ident, gene):
    x, y = (int(v) for v in ident.split("x"))
    return (3 * x + y + case_index + SIX_GENE_IDS.index(gene)) % 7


def write_actual_format_fixture(root, *, include_missing_row=True):
    """Write 8 tiny 768D caches/TSVs + 7 gzip count files; return case records.

    This helper never searches for, copies or reads any existing scientific
    payload.  The fixture exercises actual_scientific interfaces using invented
    values, without granting an actual-data release or scientific conclusion.
    Caller supplies an owned temporary root; nothing is overwritten.
    """
    root = Path(root).resolve()
    directory = root / "invented_actual_format"
    directory.mkdir(parents=True, exist_ok=False)
    cases = {}
    grid = np.asarray([(x, y) for x in range(4) for y in range(4)], dtype=np.int64)
    native_ids = tuple(f"{x}x{y}" for x, y in grid)
    rng = np.random.default_rng(20261017)
    for index, case_id in enumerate(ALL_CASE_IDS):
        embeddings = rng.normal(size=(16, 768)).astype(np.float64) / 20
        pixel = grid.astype(np.float64) * 40.25 + (index + 1)
        order = np.roll(np.arange(16)[::-1], index)
        cache = directory / (case_id + ".npz")
        with cache.open("xb") as handle:
            np.savez_compressed(handle, embeddings=embeddings[order],
                spot_ids=np.asarray(native_ids)[order], pixel_xy=pixel[order], grid_xy=grid[order])
        selection = directory / (case_id + ".selection.tsv")
        rows = ["x\ty\tpixel_x\tpixel_y"] + [
            f"{x}\t{y}\t{p[0]}\t{p[1]}" for (x, y), p in zip(grid, pixel)]
        with selection.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(rows) + "\n")
        declared_ids = tuple(reversed(native_ids))
        if case_id == "C1" and include_missing_row:
            declared_ids = tuple(ident for ident in declared_ids if ident != "0x0")
        declared_genes = tuple(g for g in SIX_GENE_IDS if case_id != "A1" or g != "CD3E")
        count_pin = None
        if case_id != "A1":
            # Row, feature and source-selection orders deliberately disagree.
            full_header = ("CD8B", "INVENTED_EXTRA", "CD3D", "CXCL10", "CD3E", "CXCL9", "CD8A")
            count_rows = ["spot\t" + "\t".join(full_header)]
            for ident in np.roll(np.asarray(declared_ids), 3):
                tokens = ["unrequested-token" if gene == "INVENTED_EXTRA"
                          else str(invented_count(index, str(ident), gene)) for gene in full_header]
                count_rows.append(str(ident) + "\t" + "\t".join(tokens))
            count_path = directory / (case_id + ".counts.tsv.gz")
            with count_path.open("xb") as stream:
                stream.write(gzip.compress(("\n".join(count_rows) + "\n").encode(), mtime=0))
            count_pin = {**_pin(count_path, root), "header_columns": len(full_header),
                "ordered_gene_ids_sha256": sha256(json.dumps(full_header,
                    separators=(",", ":")).encode()).hexdigest()}
        cases[case_id] = {"section": case_id, "source_group": SOURCE_GROUPS[case_id],
            "role": "unavailable_coverage" if case_id == "A1" else
                    "fitting" if case_id in FIT_CASE_IDS else "adaptive_evaluation",
            "features": {**_pin(cache, root), "n_support": 16, "width": 768},
            "selection": _pin(selection, root), "counts": count_pin,
            "coverage": {"support_ids": list(declared_ids), "gene_ids": list(declared_genes)},
            "image_producer_identity": "wholly-invented-fixture-768D-encoder"}
    return cases


class _ClaimedFixtureRelease(VerifiedActualRelease):
    """Adapter-isolation double; full release verifier tested independently."""
    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def __init__(self, root, output, cases):
        for key, value in {"input_root": root, "output_dir": output, "cases": cases,
            "config_sha256": "1" * 64, "options": {"execution_kind": "actual_scientific"},
            "_test_started": True, "claimed": True, "checks": 0}.items():
            object.__setattr__(self, key, value)

    @property
    def invocation_started(self):
        return self._test_started

    def assert_claimed(self):
        self.checks += 1
        if not self.claimed:
            raise PermissionError("No claimed release")


def bind_invented_barrier(output, provider, *, complete=True):
    """Persist unmistakably invented byte artifacts for adapter gate checks."""
    output.mkdir(exist_ok=False)
    models = ("projection", "common_program_mean", "training_query_constant") + ARMS[2:]
    fields = tuple("means:" + c for c in ALL_CASE_IDS) + tuple(
        arm + ":" + c for arm in ARMS for c in ALL_CASE_IDS)
    if not complete:
        fields = fields[:-1]
    barrier = PredictionBarrier(output, models, fields)
    for index, name in enumerate(models):
        path = output / (f"model-{index}.txt")
        path.write_text("invented model bytes " + name, encoding="utf-8")
        barrier.register_model(name, (path,))
    for index, name in enumerate(fields):
        path = output / (f"field-{index}.txt")
        path.write_text("invented field bytes " + name, encoding="utf-8")
        barrier.register_field(name, (path,))
    barrier.seal()
    provider.bind_barrier(barrier)
    return barrier


class ActualFormatAdapter(unittest.TestCase):
    def setUp(self):
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=WORK_ROOT, prefix="invented-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cases = write_actual_format_fixture(self.root)
        self.release = _ClaimedFixtureRelease(self.root, self.root / "output", self.cases)

    def test_claim_and_consumed_invocation_precede_any_numeric_loader(self):
        for claimed, begun in ((False, True), (True, False)):
            with self.subTest(claimed=claimed, begun=begun):
                self.release.claimed, self.release._test_started = claimed, begun
                with patch("virtualst.cohort.load_cached_image") as loader:
                    with self.assertRaises(PermissionError):
                        load_actual_inputs(self.release)
                    loader.assert_not_called()

    def test_all_eight_H_cases_load_without_count_decompression_and_keep_actual_kind(self):
        with patch("gzip.GzipFile") as decompressor, patch("virtualst.data.load_her2st_counts") as loader:
            inputs = load_actual_inputs(self.release)
            decompressor.assert_not_called()
            loader.assert_not_called()
        self.assertEqual(tuple(inputs.images), ALL_CASE_IDS)
        self.assertEqual(tuple(inputs.coverage), ALL_CASE_IDS)
        self.assertTrue(all(value.embeddings.shape == (16, 768) for value in inputs.images.values()))
        self.assertTrue(all(value.provenance["execution_kind"] == "actual_scientific"
                            for value in (*inputs.images.values(), *inputs.coverage.values())))
        self.assertNotIn("CD3E", inputs.coverage["A1"].gene_ids)
        self.assertIsNone(self.cases["A1"]["counts"])

    def test_ducktyped_release_is_denied_before_numeric_loader(self):
        fake = SimpleNamespace(assert_claimed=lambda: None, invocation_started=True,
                               options={"execution_kind": "actual_scientific"})
        with patch("virtualst.cohort.load_cached_image") as loader:
            with self.assertRaisesRegex(TypeError, "VerifiedActualRelease"):
                load_actual_inputs(fake)
            loader.assert_not_called()

    def test_fit_counts_use_exact_ids_and_header_reorder_and_never_A1(self):
        inputs = load_actual_inputs(self.release)
        with patch("virtualst.data.load_her2st_counts", wraps=__import__(
            "virtualst.data", fromlist=["load_her2st_counts"]).load_her2st_counts) as loader:
            for forbidden in ("A1", *EVAL_CASE_IDS):
                with self.assertRaises(PermissionError):
                    inputs.fit_count_provider(forbidden)
            self.assertEqual(loader.call_count, 0)
            counts = inputs.fit_count_provider("B1")
        self.assertEqual(counts.support_ids, tuple(self.cases["B1"]["coverage"]["support_ids"]))
        self.assertEqual(counts.gene_ids, SIX_GENE_IDS)
        self.assertNotEqual(counts.support_ids, inputs.images["B1"].support_ids)
        for row, ident in enumerate(counts.support_ids):
            for column, gene in enumerate(SIX_GENE_IDS):
                self.assertEqual(counts.counts[row, column], invented_count(1, ident, gene))
        self.assertTrue(counts.observed.all())
        self.assertEqual(counts.provenance["execution_kind"], "actual_scientific")
        with self.assertRaises(PermissionError):
            inputs.fit_count_provider("B1")

    def test_held_is_denied_until_exact_persisted_barrier_then_read_once(self):
        inputs = load_actual_inputs(self.release)
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(BarrierViolation):
                inputs.held_count_provider("E1")
            loader.assert_not_called()
        barrier = bind_invented_barrier(self.release.output_dir, inputs.held_count_provider)
        gate = HeldTruthGate(barrier, inputs.held_count_provider)
        counts = gate.read("E1")
        self.assertEqual(counts.case_id, "E1")
        self.assertEqual(gate.provider_read_case_ids, ("E1",))
        with self.assertRaises(PermissionError):
            gate.read("E1")
        for forbidden in ("A1", *FIT_CASE_IDS):
            with self.assertRaises(PermissionError):
                inputs.held_count_provider(forbidden)

    def test_omitted_logical_field_cannot_bind_even_selfconsistent_seal(self):
        inputs = load_actual_inputs(self.release)
        with self.assertRaisesRegex(BarrierViolation, "six-model/48-field"):
            bind_invented_barrier(self.release.output_dir, inputs.held_count_provider, complete=False)
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(BarrierViolation):
                inputs.held_count_provider("H1")
            loader.assert_not_called()

    def test_persisted_mutation_denies_held_before_count_decode(self):
        inputs = load_actual_inputs(self.release)
        bind_invented_barrier(self.release.output_dir, inputs.held_count_provider)
        (self.release.output_dir / "field-0.txt").write_text("changed invented bytes", encoding="utf-8")
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(BarrierViolation):
                inputs.held_count_provider("H1")
            loader.assert_not_called()

    def test_metadata_row_mismatch_is_not_silently_hidden_by_requested_ID_subset(self):
        self.cases["B1"]["coverage"]["support_ids"].pop()
        inputs = load_actual_inputs(self.release)
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaisesRegex(ValueError, "count-row IDs"):
                inputs.fit_count_provider("B1")
            loader.assert_not_called()

    def test_full_header_hash_is_checked_only_inside_permitted_provider(self):
        self.cases["E1"]["counts"]["ordered_gene_ids_sha256"] = "0" * 64
        inputs = load_actual_inputs(self.release)
        bind_invented_barrier(self.release.output_dir, inputs.held_count_provider)
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaisesRegex(ValueError, "ordered count header"):
                inputs.held_count_provider("E1")
            loader.assert_not_called()
        # The failed decoding attempt also consumes this case's opportunity.
        with self.assertRaises(PermissionError):
            inputs.held_count_provider("E1")

    def test_blank_index_header_compatible_with_existing_count_loader(self):
        record = self.cases["B1"]
        path = self.root / record["counts"]["path"]
        content = gzip.decompress(path.read_bytes()).decode("utf-8")
        self.assertTrue(content.startswith("spot\t"))
        path.write_bytes(gzip.compress(content.removeprefix("spot").encode(), mtime=0))
        record["counts"].update(_pin(path, self.root))
        counts = load_actual_inputs(self.release).fit_count_provider("B1")
        self.assertTrue(counts.observed.all())

    def test_fractional_source_selection_does_not_inherit_cache_truncation(self):
        path = self.root / self.cases["A1"]["selection"]["path"]
        text = path.read_text(encoding="utf-8").replace("\n0\t0\t", "\n0.25\t0\t", 1)
        path.write_text(text, encoding="utf-8")
        self.cases["A1"]["selection"] = _pin(path, self.root)
        with patch("virtualst.cohort.load_cached_image") as loader:
            with self.assertRaisesRegex(ValueError, "exact original integer"):
                load_actual_inputs(self.release)
            loader.assert_not_called()

    def test_claim_rechecked_before_each_provider(self):
        inputs = load_actual_inputs(self.release)
        self.release.claimed = False
        with patch("virtualst.data.load_her2st_counts") as loader:
            with self.assertRaises(PermissionError):
                inputs.fit_count_provider("B1")
            loader.assert_not_called()

    def test_revoked_claim_during_numeric_loader_prevents_values_return(self):
        from virtualst.data import load_her2st_counts

        inputs = load_actual_inputs(self.release)
        def revoke_after_decode(*args, **kwargs):
            result = load_her2st_counts(*args, **kwargs)
            self.release.claimed = False
            return result
        with patch("virtualst.data.load_her2st_counts", side_effect=revoke_after_decode):
            with self.assertRaisesRegex(PermissionError, "No claimed release"):
                inputs.fit_count_provider("B1")

    def test_artifact_change_during_held_decode_prevents_values_return(self):
        from virtualst.data import load_her2st_counts

        inputs = load_actual_inputs(self.release)
        bind_invented_barrier(self.release.output_dir, inputs.held_count_provider)
        def mutate_after_decode(*args, **kwargs):
            result = load_her2st_counts(*args, **kwargs)
            (self.release.output_dir / "field-47.txt").write_text("last invented field changed", encoding="utf-8")
            return result
        with patch("virtualst.data.load_her2st_counts", side_effect=mutate_after_decode):
            with self.assertRaises(BarrierViolation):
                inputs.held_count_provider("H1")


if __name__ == "__main__":
    unittest.main()
