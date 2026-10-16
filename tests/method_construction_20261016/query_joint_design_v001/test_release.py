"""NEW joint schema and byte-guard checks; all operational inputs are invented."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from virtualst.method_construction_20261016.query_joint_design_v001 import release

OWNED_WORK = release.FIXTURE_ROOT / "release_tests"


def pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload),
            "sha256": sha256(payload).hexdigest()}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        OWNED_WORK.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="release_", dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name) / "invented_repository"
        self.work = self.repository / "work/method_construction_20261016/query_joint_design_v001"
        self.root = self.work / "fixture"
        self.root.mkdir(parents=True)
        patcher = patch.multiple(release, REPOSITORY=self.repository, WORK_ROOT=self.work, FIXTURE_ROOT=self.work)
        patcher.start()
        self.addCleanup(patcher.stop)
        package = self.repository / "src/virtualst/method_construction_20261016/query_joint_design_v001"
        package.mkdir(parents=True)
        self.package = package
        sources = {"src/virtualst/__init__.py": "",
            "src/virtualst/method_construction_20261016/__init__.py": "",
            "src/virtualst/method_construction_20261016/query_joint_design_v001/__init__.py": "",
            "src/virtualst/method_construction_20261016/query_joint_design_v001/__main__.py":
                "from .release import verify_joint_release\nfrom .runner import run_sampling_pilot\n",
            "src/virtualst/method_construction_20261016/query_joint_design_v001/release.py":
                "from . import adapter\n",
            "src/virtualst/method_construction_20261016/query_joint_design_v001/runner.py":
                "def lazy():\n    from .adapter import thing\n",
            "src/virtualst/method_construction_20261016/query_joint_design_v001/adapter.py": "thing = 1\n"}
        for name, text in sources.items():
            (self.repository / name).write_text(text or '"""Invented package."""\n', encoding="utf-8")
        cases = {}
        for case in release.ALL_CASE_IDS:
            directory = self.root / case
            directory.mkdir()
            features, selection, counts = (directory / name for name in ("features.bin", "selection.tsv", "counts.gz"))
            for path in (features, selection, counts):
                path.write_bytes(("invented " + case + path.name).encode())
            counts_pin = None if case == "A1" else {**pin(counts, self.root),
                "header_columns": 6, "ordered_gene_ids_sha256": "1"*64}
            cases[case] = {"section": case, "source_group": release.CASE_SOURCE_GROUPS[case],
                "role": release.CASE_ROLES[case],
                "features": {**pin(features, self.root), "n_support": 2, "width": 768},
                "selection": pin(selection, self.root), "counts": counts_pin,
                "coverage": {"support_ids": ["0x0", "1x0"], "gene_ids": [g for g in release.SIX_GENE_IDS
                    if not (case == "A1" and g == "CD3E")]},
                "image_producer_identity": "invented-encoder"}
        meta, arrays = self.root / "projection.json", self.root / "projection.npz"
        meta.write_text("invented projection metadata", encoding="utf-8")
        arrays.write_bytes(b"invented nonnumeric projection bytes")
        self.data = {"schema": release.SCHEMA, "execution_kind": "actual_scientific",
            "cases": cases, "genes": list(release.SIX_GENE_IDS),
            "programs": release._plain(release.FIXED_PROGRAMS), "query": release._plain(release.FIXED_QUERY),
            "arms": list(release.ARMS), "options": release._plain(release.FIXED_OPTIONS),
            "acquisition": release._plain(release.FIXED_ACQUISITION),
            "projection": {"metadata": pin(meta, self.root), "arrays": pin(arrays, self.root),
                           "expected_identity": "2"*64},
            "output_dir": "exclusive_output", "source_pins": [pin(self.repository/p, self.repository)
                for p in release.required_source_paths()]}
        self.config = self.root / "config.json"
        self.save()

    def save(self, payload=None):
        payload = (json.dumps(self.data, allow_nan=False) if payload is None else payload).encode()
        self.config.write_bytes(payload)
        self.digest = sha256(payload).hexdigest()

    def verify(self):
        return release.verify_joint_release(self.config, self.digest, fixture_root=self.root)

    def test_exact_25_pins_immutable_new_marker_without_decoding_or_claim(self):
        with patch("gzip.GzipFile", side_effect=AssertionError("decode")):
            verified = self.verify()
        self.assertIsInstance(verified, release.VerifiedJointRelease)
        self.assertEqual(len(verified.input_pins), 25)
        self.assertEqual(verified.configuration["schema"], release.SCHEMA)
        self.assertFalse(verified.output_dir.exists())
        self.assertFalse(verified.invocation_started)
        self.assertFalse(verified.identity["scientific_evidence"])
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            verified.output_dir = self.root / "other"
        with self.assertRaises(TypeError):
            verified.options["m"] = 3
        with self.assertRaises(TypeError):
            release.VerifiedJointRelease(None)
        with self.assertRaisesRegex(RuntimeError, "claimed"):
            verified.begin_invocation()

    def test_exclusive_single_use_lease_and_pin_reverification(self):
        verified, second = self.verify(), self.verify()
        verified.claim_output()
        with self.assertRaises(FileExistsError):
            second.claim_output()
        verified.begin_invocation()
        self.assertEqual(json.loads((verified.output_dir / "actual_release_lease.json").read_text())["schema"],
                         "virtualst.query_joint_design.actual_lease.v1")
        self.assertEqual(json.loads((verified.output_dir / "invocation_started.json").read_text())["schema"],
                         "virtualst.query_joint_design.actual_invocation.v1")
        verified.assert_claimed()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()
        target = self.root / "projection.npz"
        original = target.read_bytes()
        target.write_bytes(b"X" + original[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified.assert_claimed()
        target.write_bytes(original)
        marker = verified.output_dir / "invocation_started.json"
        marker.write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "marker changed"):
            verified.assert_claimed()
        with self.assertRaises(FileExistsError):
            self.verify()

    def test_sha_precedes_source_scan_and_mutated_source_blocks_claim(self):
        with patch.object(release, "required_source_paths", side_effect=AssertionError("source scan")):
            with self.assertRaisesRegex(ValueError, "approved configuration"):
                release.verify_joint_release(self.config, "0"*64, fixture_root=self.root)
        verified = self.verify()
        (self.package / "adapter.py").write_text("thing = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified.claim_output()
        self.assertFalse(verified.output_dir.exists())

    def test_complete_ast_closure_includes_lazy_dependency_and_package_inits(self):
        paths = release.required_source_paths()
        self.assertIn("src/virtualst/__init__.py", paths)
        self.assertIn("src/virtualst/method_construction_20261016/query_joint_design_v001/adapter.py", paths)
        self.data["source_pins"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "transitive"):
            self.verify()

    def test_strict_schema_roles_inputs_algorithm_and_caps(self):
        mutations = [lambda d: d.update(schema="virtualst.query_pilot.actual_release.v1"),
            lambda d: d.update(extra=True), lambda d: d["cases"]["A1"].update(counts=d["cases"]["B1"]["counts"]),
            lambda d: d["cases"]["B1"].update(role="adaptive_evaluation"),
            lambda d: d["cases"]["E1"].update(source_group=release.CASE_SOURCE_GROUPS["B1"]),
            lambda d: d["genes"].reverse(), lambda d: d["options"].update(m=3),
            lambda d: d["options"].update(helper_lambda=2),
            lambda d: d["options"].update(eta=.1), lambda d: d["options"].update(moment_max_seconds=61),
            lambda d: d["options"].update(design_gap_absolute_tolerance=.01), lambda d: d["options"].update(cpu_threads=2),
            lambda d: d["options"].update(max_output_bytes=512*1024**2),
            lambda d: d["options"].update(primary_output_policy="nonnegative_projection"),
            lambda d: d["acquisition"].update(active_only_padding=False),
            lambda d: d["arms"].pop(), lambda d: d["projection"].update(expected_identity="bad"),
            lambda d: d["projection"].update(arrays=d["projection"]["metadata"]),
            lambda d: d["cases"]["B1"]["coverage"].update(support_ids=["00x0"]),
            lambda d: d["cases"]["B1"].update(selection=d["cases"]["C1"]["selection"]),
            lambda d: d.update(output_dir="../escaped")]
        original = deepcopy(self.data)
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                self.data = deepcopy(original)
                mutate(self.data)
                self.save()
                with self.assertRaises(ValueError):
                    self.verify()
        self.assertFalse((self.root / "exclusive_output").exists())

    def test_duplicate_and_nonfinite_json_reject(self):
        for payload in ('{"schema":1,"schema":2}', '{"a":NaN}'):
            self.save(payload)
            with self.assertRaises(ValueError):
                self.verify()

    def test_failed_marker_write_still_consumes_invocation(self):
        verified = self.verify().claim_output()
        with patch.object(release._guard, "_exclusive_json", side_effect=OSError("invented failure")):
            with self.assertRaises(OSError):
                verified.begin_invocation()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()

    def test_new_release_import_and_default_help_never_import_numeric_or_start_timer(self):
        script = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('numpy', 'scipy', 'torch'):
        raise AssertionError('numeric import before explicit approved execution: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from virtualst.method_construction_20261016.query_joint_design_v001 import release, __main__
assert release.SCHEMA == 'virtualst.query_joint_design.actual_release.v1'
def forbidden_timer():
    raise AssertionError('default/help started scientific timing')
__main__.perf_counter = forbidden_timer
assert __main__.main([]) == 0
try:
    __main__.main(['--help'])
except SystemExit as error:
    assert error.code == 0
'''
        environment = dict(os.environ, PYTHONPATH=str(release.__file__ and Path(release.__file__).resolve().parents[3]))
        result = subprocess.run([sys.executable, "-c", script], env=environment,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--execute-actual", result.stdout)


if __name__ == "__main__":
    unittest.main()
