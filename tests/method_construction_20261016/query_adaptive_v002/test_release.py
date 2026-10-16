"""NEW adaptive release checks; every disk payload here is invented text."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from virtualst.method_construction_20261016.query_adaptive_v002 import release

OWNED_WORK = release.FIXTURE_ROOT / "release_tests"


def pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload),
            "sha256": sha256(payload).hexdigest()}


def complete_fixture_metadata(root, cases, projection, *, sources=None, output_dir="exclusive_output"):
    """Metadata builder shared by NEW tests; never refers to an actual input."""
    baseline = {"expected_config_sha256": None, "roi_bank": release._plain(release.ROI_BANK)}
    for key in release.BASELINE_KEYS:
        path = root / ("invented_baseline_" + key + ".json")
        # Baseline results are opaque byte pins at this boundary, not parsed
        # numerical outcomes. Invalid JSON makes accidental outcome intake fail.
        path.write_bytes(b"invented opaque baseline metadata: " + key.encode())
        baseline[key] = pin(path, root)
    baseline["expected_config_sha256"] = baseline["config"]["sha256"]
    data = release.build_configuration(cases=cases, projection=projection, baseline=baseline,
        resource_card={}, source_pins=sources, output_dir=output_dir)
    card = release.build_resource_card(data, constructed_timing={"evidence_kind": "constructed_only",
        "receipt_sha256": "a"*64, "seconds": .01, "description": "invented disk fixture timing"})
    card_path = root / "invented_resource_card.json"
    card_path.write_text(json.dumps(card, allow_nan=False), encoding="utf-8")
    data["resource_card"] = pin(card_path, root)
    return data


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        OWNED_WORK.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="release_", dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name) / "invented_repository"
        self.work = self.repository / "work/adaptive"
        self.root = self.work / "fixture"
        self.root.mkdir(parents=True)
        patcher = patch.multiple(release, REPOSITORY=self.repository, WORK_ROOT=self.work, FIXTURE_ROOT=self.work)
        patcher.start()
        self.addCleanup(patcher.stop)
        package = "src/virtualst/method_construction_20261016/query_adaptive_v002/"
        self.package = self.repository / package
        self.package.mkdir(parents=True)
        sources = {"src/virtualst/__init__.py": "", "src/virtualst/method_construction_20261016/__init__.py": "",
            package+"__init__.py": "", package+"__main__.py":
                "from .release import verify_adaptive_release\nfrom .runner import run\n",
            package+"release.py": "from . import adapter\n", package+"runner.py":
                "def lazy():\n    from .adapter import thing\n", package+"adapter.py": "thing = 1\n"}
        for name, value in sources.items():
            (self.repository/name).write_text(value or '"""Invented source."""\n', encoding="utf-8")
        cases = {}
        for case in release.ALL_CASE_IDS:
            directory = self.root / case
            directory.mkdir()
            features, selection, counts = (directory/name for name in ("features.bin", "selection.tsv", "counts.gz"))
            for path in (features, selection, counts):
                path.write_bytes(("invented " + case + path.name).encode())
            cases[case] = {"section": case, "source_group": release.CASE_SOURCE_GROUPS[case],
                "role": release.CASE_ROLES[case],
                "features": {**pin(features, self.root), "n_support": 2, "width": 768},
                "selection": pin(selection, self.root), "counts": None if case == "A1" else {
                    **pin(counts, self.root), "header_columns": 6, "ordered_gene_ids_sha256": "1"*64},
                "coverage": {"support_ids": ["0x0", "1x0"], "gene_ids": [g for g in release.SIX_GENE_IDS
                    if not (case == "A1" and g == "CD3E")]}, "image_producer_identity": "invented-encoder"}
        meta, arrays = self.root/"projection.json", self.root/"projection.npz"
        meta.write_bytes(b"invented nonnumeric projection metadata")
        arrays.write_bytes(b"invented nonnumeric archive bytes")
        self.data = complete_fixture_metadata(self.root, cases,
            {"metadata": pin(meta, self.root), "arrays": pin(arrays, self.root), "expected_identity": "2"*64},
            sources=[pin(self.repository/p, self.repository) for p in release.required_source_paths()])
        self.config = self.root/"invented_config.json"
        self.save()

    def save(self, payload=None, *, rebind_card=True):
        if payload is None and rebind_card:
            card = self.root/"invented_resource_card.json"
            record = json.loads(card.read_text())
            record["configuration_binding"] = release.configuration_binding(self.data)
            record["options"] = deepcopy(self.data["options"])
            card.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            self.data["resource_card"] = pin(card, self.root)
        payload = (json.dumps(self.data, allow_nan=False) if payload is None else payload).encode()
        self.config.write_bytes(payload)
        self.digest = sha256(payload).hexdigest()

    def verify(self):
        return release.verify_adaptive_release(self.config, self.digest, fixture_root=self.root)

    def test_exact_25_plus_5_pins_immutable_and_metadata_only(self):
        with patch("gzip.GzipFile", side_effect=AssertionError("numeric decode")):
            verified = self.verify()
        self.assertIsInstance(verified, release.VerifiedAdaptiveRelease)
        self.assertEqual((len(verified.input_pins), len(verified.metadata_pins)), (25, 5))
        self.assertEqual(verified.genes, release.SIX_GENE_IDS)
        self.assertEqual(verified.programs, release.FIXED_PROGRAMS)
        self.assertEqual(verified.projection, verified.configuration["projection"])
        self.assertFalse(verified.output_dir.exists())
        self.assertFalse(verified.identity["scientific_evidence"])
        with self.assertRaises((FrozenInstanceError, AttributeError, TypeError)):
            verified.output_dir = self.root/"changed"
        with self.assertRaises(TypeError):
            verified.options["moment_lambda"] = 2
        with self.assertRaises(TypeError):
            release.VerifiedAdaptiveRelease(None)
        with self.assertRaisesRegex(RuntimeError, "claimed"):
            verified.begin_invocation()

    def test_single_use_new_namespace_and_opaque_baseline_tamper(self):
        verified, second = self.verify(), self.verify()
        verified.claim_output()
        with self.assertRaises(FileExistsError):
            second.claim_output()
        verified.begin_invocation()
        self.assertEqual(json.loads((verified.output_dir/"actual_release_lease.json").read_text())["schema"],
                         "virtualst.query_adaptive.actual_lease.v2")
        self.assertEqual(json.loads((verified.output_dir/"invocation_started.json").read_text())["schema"],
                         "virtualst.query_adaptive.actual_invocation.v2")
        verified.assert_claimed()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()
        target = self.root/self.data["baseline"]["result"]["path"]
        original = target.read_bytes()
        target.write_bytes(b"X"+original[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified.assert_claimed()
        target.write_bytes(original)
        (verified.output_dir/"invocation_started.json").write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "marker changed"):
            verified.assert_claimed()

    def test_sha_before_closure_and_source_tamper_before_claim(self):
        with patch.object(release, "required_source_paths", side_effect=AssertionError("scan")):
            with self.assertRaisesRegex(ValueError, "approved configuration"):
                release.verify_adaptive_release(self.config, "0"*64, fixture_root=self.root)
        verified = self.verify()
        (self.package/"adapter.py").write_text("thing = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified.claim_output()
        self.assertFalse(verified.output_dir.exists())

    def test_ast_closure_is_exact_and_includes_lazy_imports_and_inits(self):
        paths = release.required_source_paths()
        self.assertIn("src/virtualst/__init__.py", paths)
        self.assertIn("src/virtualst/method_construction_20261016/query_adaptive_v002/adapter.py", paths)
        self.data["source_pins"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "transitive"):
            self.verify()

    def test_card_binds_every_metadata_field_before_claim(self):
        self.data["options"]["max_stage_seconds"] = 120.
        self.save(rebind_card=False)
        with self.assertRaisesRegex(ValueError, "resource card"):
            self.verify()
        self.save()
        self.assertEqual(self.verify().options["max_stage_seconds"], 120.)
        # The selected card can lower but cannot extend any prescribed ceiling.
        for key, value in (("max_stage_seconds", 361.), ("max_total_seconds", 3001.),
                           ("max_rss_bytes", 3*1024**3+1), ("cpu_threads", 2)):
            old = self.data["options"][key]
            self.data["options"][key] = value
            self.save()
            with self.assertRaises(ValueError):
                self.verify()
            self.data["options"][key] = old

    def test_strict_fixed_policy_schema_roles_and_no_zero_imputation_metadata(self):
        mutations = [lambda d: d.update(schema="old"), lambda d: d.update(extra=True),
            lambda d: d["cases"]["A1"].update(counts=d["cases"]["B1"]["counts"]),
            lambda d: d["cases"]["B1"].update(role="adaptive_evaluation"),
            lambda d: d["cases"]["E1"].update(source_group=release.CASE_SOURCE_GROUPS["B1"]),
            lambda d: d["genes"].reverse(), lambda d: d["arms"].pop(),
            lambda d: d["options"].update(moment_lambda=.01),
            lambda d: d["options"].update(moment_max_steps=501),
            lambda d: d["options"].update(direct_feature_width=388),
            lambda d: d["acquisition"].update(pilot_rule="learned_pilot"),
            lambda d: d["acquisition"].update(padding_rule="asymmetric"),
            lambda d: d["baseline"].update(expected_config_sha256="0"*64),
            lambda d: d["baseline"]["roi_bank"].update(total=303),
            lambda d: d["baseline"].update(result=d["baseline"]["summary"]),
            lambda d: d["cases"]["B1"]["coverage"].update(support_ids=["00x0"]),
            lambda d: d["cases"]["B1"].update(selection=d["cases"]["C1"]["selection"]),
            lambda d: d.update(output_dir="../escape")]
        original = deepcopy(self.data)
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                self.data = deepcopy(original)
                mutate(self.data)
                self.save()
                with self.assertRaises(ValueError):
                    self.verify()

    def test_card_tamper_input_tamper_and_failed_marker_write_consume(self):
        verified = self.verify()
        target = self.root/self.data["resource_card"]["path"]
        original = target.read_bytes()
        target.write_bytes(b"X"+original[1:])
        with self.assertRaises(ValueError):
            verified.claim_output()
        target.write_bytes(original)
        verified.claim_output()
        with patch.object(release._guard, "_exclusive_json", side_effect=OSError("invented I/O")):
            with self.assertRaises(OSError):
                verified.begin_invocation()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()

    def test_duplicate_nonfinite_json_and_fixture_root_escape(self):
        for payload in ('{"schema":1,"schema":2}', '{"a":NaN}'):
            self.save(payload)
            with self.assertRaises(ValueError):
                self.verify()
        with self.assertRaises(ValueError):
            release.verify_adaptive_release(self.config, self.digest, fixture_root=self.work)

    def test_exact_runner_fixture_root_allowed_but_no_sibling_or_external_pin(self):
        runner_work = self.repository/"work/research_hub_20261016/adaptive_runner_v002"
        runner_root = runner_work/"invented_fixture"
        shutil.copytree(self.root,runner_root)
        runner_config = runner_root/self.config.name
        verified = release.verify_adaptive_release(runner_config,self.digest,fixture_root=runner_root)
        self.assertEqual(verified.input_root,runner_root.resolve())
        with self.assertRaises(ValueError):
            release.verify_adaptive_release(runner_config,self.digest,fixture_root=runner_work)
        unrelated = self.repository/"work/research_hub_20261016/unrelated_fixture"
        unrelated.mkdir()
        with self.assertRaises(ValueError):
            release.verify_adaptive_release(runner_config,self.digest,fixture_root=unrelated)
        # An allowed fixture root still cannot pin a sibling's numerical input.
        data = deepcopy(self.data)
        data["cases"]["B1"]["features"]["path"] = "../other/features.npz"
        payload = json.dumps(data).encode()
        runner_config.write_bytes(payload)
        with self.assertRaises(ValueError):
            release.verify_adaptive_release(runner_config,sha256(payload).hexdigest(),fixture_root=runner_root)

    def test_import_is_inert_without_numeric_library(self):
        script = '''
import builtins
old = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('numpy', 'scipy', 'torch'):
        raise AssertionError('numerical import before explicit execution: '+name)
    return old(name, *args, **kwargs)
builtins.__import__ = guarded
from virtualst.method_construction_20261016.query_adaptive_v002 import release
assert release.SCHEMA == 'virtualst.query_adaptive.actual_release.v2'
'''
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
            timeout=20, env=dict(os.environ, PYTHONPATH=str(Path(release.__file__).resolve().parents[3])))
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
