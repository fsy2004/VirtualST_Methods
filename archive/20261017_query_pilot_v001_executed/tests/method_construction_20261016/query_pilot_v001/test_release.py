"""Release regressions use only invented text/byte files in owned ignored work."""
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from virtualst.method_construction_20261016.query_pilot_v001 import release


REAL_REPOSITORY = release.REPOSITORY
OWNED_WORK = release.WORK_ROOT / "release"


def plain(value):
    if hasattr(value, "items"):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def pin(path, root):
    payload = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(payload),
            "sha256": sha256(payload).hexdigest()}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        OWNED_WORK.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="guard_", dir=OWNED_WORK)
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name) / "invented_repository"
        self.work = self.repository / "work/method_construction_20261016/query_pilot_v001"
        self.root = self.work / "distinct_fixture_root"
        self.root.mkdir(parents=True)
        replacements = patch.multiple(release, REPOSITORY=self.repository, WORK_ROOT=self.work)
        replacements.start()
        self.addCleanup(replacements.stop)
        self.package = self.repository / "src/virtualst/method_construction_20261016/query_pilot_v001"
        self.package.mkdir(parents=True)
        texts = {
            "src/virtualst/__init__.py": '"""Invented package."""\n',
            "src/virtualst/method_construction_20261016/__init__.py": '"""Invented parent."""\n',
            "src/virtualst/method_construction_20261016/query_pilot_v001/__init__.py": '"""Invented pilot."""\n',
            "src/virtualst/method_construction_20261016/query_pilot_v001/__main__.py":
                "from .release import verify_actual_release\nfrom .runner import run_actual_pilot\n",
            "src/virtualst/method_construction_20261016/query_pilot_v001/release.py":
                "from . import contract\n",
            "src/virtualst/method_construction_20261016/query_pilot_v001/runner.py":
                "def lazy():\n    from .contract import fixed\n",
            "src/virtualst/method_construction_20261016/query_pilot_v001/contract.py": "fixed = 1\n",
        }
        for relative, text in texts.items():
            (self.repository / relative).write_text(text, encoding="utf-8")
        cases = {}
        for case_id in release.ALL_CASE_IDS:
            case_root = self.root / case_id
            case_root.mkdir()
            features, selection, counts = (case_root / name for name in
                                            ("features.invented", "selection.invented", "counts.invented"))
            features.write_bytes(("invented feature bytes " + case_id).encode())
            selection.write_bytes(("invented selection bytes " + case_id).encode())
            counts.write_bytes(("invented count bytes " + case_id).encode())
            feature_pin = pin(features, self.root)
            feature_pin.update(n_support=2, width=768)
            count_pin = None if case_id == "A1" else pin(counts, self.root)
            if count_pin is not None:
                count_pin.update(header_columns=6,
                    ordered_gene_ids_sha256=sha256(json.dumps(list(release.SIX_GENE_IDS),
                        separators=(",", ":")).encode()).hexdigest())
            cases[case_id] = {
                "section": case_id, "source_group": release.CASE_SOURCE_GROUPS[case_id],
                "role": release.CASE_ROLES[case_id], "features": feature_pin,
                "selection": pin(selection, self.root), "counts": count_pin,
                "coverage": {"support_ids": ["0x0", "1x0"],
                    "gene_ids": [gene for gene in release.SIX_GENE_IDS
                                 if not (case_id == "A1" and gene == "CD3E")]},
                "image_producer_identity": "invented-byte-fixture-not-a-real-encoder",
            }
        self.data = {"schema": release.SCHEMA, "execution_kind": "actual_scientific",
            "cases": cases, "genes": list(release.SIX_GENE_IDS),
            "programs": plain(release.FIXED_PROGRAMS), "query": plain(release.FIXED_QUERY),
            "arms": list(release.ARMS), "options": plain(release.FIXED_OPTIONS),
            "output_dir": "exclusive_output", "source_pins": [
                pin(self.repository / relative, self.repository)
                for relative in release.required_source_paths()]}
        self.config = self.root / "invented_config.json"
        self.save()

    def save(self, payload=None):
        encoded = (json.dumps(self.data, allow_nan=False) if payload is None else payload).encode()
        self.config.write_bytes(encoded)
        self.digest = sha256(encoded).hexdigest()

    def verify(self):
        return release.verify_actual_release(self.config, self.digest, fixture_root=self.root)

    def claimed(self):
        verified = self.verify()
        verified.claim_output()
        return verified

    def test_exact_fixed_config_is_immutable_and_does_not_decode_inputs(self):
        verified = self.verify()
        self.assertTrue(verified.is_fixture)
        self.assertEqual(verified.options["execution_kind"], "actual_scientific")
        self.assertFalse(verified.invocation_started)
        self.assertFalse(verified.output_dir.exists())
        self.assertEqual(len(verified.input_pins), 23)
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            verified.output_dir = self.root / "elsewhere"
        with self.assertRaises(TypeError):
            verified.options["seed"] = 7
        with self.assertRaises(TypeError):
            verified.cases["B1"]["features"]["sha256"] = "0" * 64
        with self.assertRaises(TypeError):
            verified.configuration["query"]["tile_origin"][0] = 1
        with self.assertRaises(TypeError):
            release.VerifiedActualRelease(None)
        with self.assertRaisesRegex(RuntimeError, "claimed"):
            verified.begin_invocation()

    def test_exclusive_claim_lease_single_invocation_and_no_second_object_reuse(self):
        verified = self.verify()
        second = self.verify()
        self.assertIs(verified.claim_output(), verified)
        verified.assert_claimed()
        with self.assertRaises(FileExistsError):
            second.claim_output()
        with self.assertRaisesRegex(RuntimeError, "claimed"):
            verified.claim_output()
        verified.begin_invocation()
        self.assertTrue(verified.invocation_started)
        verified.assert_claimed()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()
        with self.assertRaises(FileExistsError):
            self.verify()

    def test_changed_config_source_and_input_are_rehashed_before_and_after_claim(self):
        for target_kind in ("config", "source", "input"):
            with self.subTest(target_kind=target_kind):
                verified = self.verify()
                target = (self.config if target_kind == "config" else
                          self.package / "contract.py" if target_kind == "source" else
                          self.root / "H1/counts.invented")
                original = target.read_bytes()
                target.write_bytes(original + b"changed")
                try:
                    with self.assertRaises(ValueError):
                        verified.claim_output()
                    self.assertFalse(verified.output_dir.exists())
                finally:
                    target.write_bytes(original)
        verified = self.claimed()
        for target in (self.config, self.package / "contract.py", self.root / "H1/counts.invented"):
            with self.subTest(post_claim=str(target)):
                original = target.read_bytes()
                changed = bytes([original[0] ^ 1]) + original[1:]
                target.write_bytes(changed)
                try:
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        verified.assert_claimed()
                finally:
                    target.write_bytes(original)
        verified.assert_claimed()

    def test_lease_and_invocation_marker_tampering_reject(self):
        verified = self.claimed()
        lease = verified.output_dir / "actual_release_lease.json"
        original = lease.read_bytes()
        lease.write_bytes(original.replace(b"false", b"true ", 1))
        with self.assertRaisesRegex(RuntimeError, "lease changed"):
            verified.assert_claimed()
        lease.write_bytes(original)
        marker = verified.output_dir / "invocation_started.json"
        marker.write_text("injected marker", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            verified.begin_invocation()
        marker.unlink()
        verified.begin_invocation()
        marker.write_text("changed marker", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "marker changed"):
            verified.assert_claimed()
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()

    def test_marker_io_failure_still_consumes_invocation(self):
        verified = self.claimed()
        with patch.object(release, "_exclusive_json", side_effect=OSError("invented disk failure")):
            with self.assertRaises(OSError):
                verified.begin_invocation()
        self.assertTrue(verified.invocation_started)
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            verified.begin_invocation()

    def test_approved_sha_is_checked_before_source_or_input_work(self):
        with patch.object(release, "required_source_paths", side_effect=AssertionError("source read")):
            with self.assertRaisesRegex(ValueError, "approved configuration"):
                release.verify_actual_release(self.config, "0" * 64, fixture_root=self.root)

    def test_duplicate_keys_unknown_keys_and_nonfinite_json_reject(self):
        for payload in ('{"schema":1,"schema":2}', '{"value":NaN}'):
            with self.subTest(payload=payload):
                self.save(payload)
                with self.assertRaises(ValueError):
                    self.verify()
        self.data["retry"] = True
        self.save()
        with self.assertRaisesRegex(ValueError, "schema keys"):
            self.verify()

    def test_fixed_roles_groups_genes_programs_arms_query_options_and_budget_reject_changes(self):
        changes = (
            (lambda d: d["cases"]["B1"].update(role="adaptive_evaluation")),
            (lambda d: d["cases"]["E1"].update(source_group=release.CASE_SOURCE_GROUPS["B1"])),
            (lambda d: d["cases"].pop("G2")),
            (lambda d: d["genes"].reverse()),
            (lambda d: d["programs"]["A2"].append("CD3D")),
            (lambda d: d["arms"].pop()),
            (lambda d: d["query"].update(tile_origin=[1, 1])),
            (lambda d: d["query"].update(denominator="available_edges")),
            (lambda d: d["options"].update(execution_kind="constructed_fixture")),
            (lambda d: d["options"].update(mean_max_steps=101)),
            (lambda d: d["options"].update(max_rss_bytes=6*1024**3)),
            (lambda d: d["options"].update(seed=True)),
            (lambda d: d["cases"]["B1"]["features"].update(width=4)),
            (lambda d: d["cases"]["A1"].update(counts=d["cases"]["B1"]["counts"])),
            (lambda d: d["cases"]["A1"]["coverage"]["gene_ids"].append("CD3E")),
            (lambda d: d["cases"]["B1"]["coverage"].update(support_ids=["0x0", "0x0"])),
            (lambda d: d["cases"]["B1"]["coverage"].update(support_ids=["00x0"])),
            (lambda d: d["cases"]["B1"]["counts"].update(header_columns=5)),
        )
        original = json.dumps(self.data)
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                self.data = json.loads(original)
                change(self.data)
                self.save()
                with self.assertRaises(ValueError):
                    self.verify()
                self.assertFalse((self.root / "exclusive_output").exists())

    def test_full_source_closure_includes_parent_inits_and_lazy_imports(self):
        required = release.required_source_paths()
        self.assertEqual(len(required), 7)
        self.assertIn("src/virtualst/__init__.py", required)
        self.assertIn("src/virtualst/method_construction_20261016/__init__.py", required)
        self.assertIn(self.package.joinpath("contract.py").relative_to(self.repository).as_posix(), required)
        for mutate in (lambda pins: pins.pop(0), lambda pins: pins.append(pins[0])):
            original = self.data["source_pins"][:]
            mutate(self.data["source_pins"])
            self.save()
            with self.assertRaisesRegex(ValueError, "transitive"):
                self.verify()
            self.data["source_pins"] = original
        helper = self.package / "unexpected.py"
        helper.write_text("unneeded = True\n", encoding="utf-8")
        self.data["source_pins"].append(pin(helper, self.repository))
        self.save()
        with self.assertRaisesRegex(ValueError, "transitive"):
            self.verify()
        self.data["source_pins"].pop()
        runner = self.package / "runner.py"
        runner.write_text("def lazy():\n    from .unexpected import unneeded\n", encoding="utf-8")
        self.save()
        with self.assertRaisesRegex(ValueError, "transitive"):
            self.verify()

    def test_missing_or_wrong_input_pins_and_shared_input_paths_reject(self):
        original = json.dumps(self.data)
        for change in (
            lambda d: d["cases"]["H1"]["counts"].pop("sha256"),
            lambda d: d["cases"]["H1"]["counts"].update(sha256="0" * 64),
            lambda d: d["cases"]["H1"]["counts"].update(bytes=1),
            lambda d: d["cases"]["H1"].update(selection=d["cases"]["B1"]["selection"]),
        ):
            self.data = json.loads(original)
            change(self.data)
            self.save()
            with self.assertRaises(ValueError):
                self.verify()

    def test_path_traversal_absolute_input_source_escape_output_overlap_and_fixture_root_reject(self):
        original = json.dumps(self.data)
        for path in ("../H1/counts.invented", str(self.root / "H1/counts.invented"),
                     "H1\\counts.invented", "H1/.hidden", "H1/counts.invented:ads"):
            with self.subTest(path=path):
                self.data = json.loads(original)
                self.data["cases"]["H1"]["counts"]["path"] = path
                self.save()
                with self.assertRaises(ValueError):
                    self.verify()
        for output in ("../escaped", "H1", "H1/counts.invented/nested", "invented_config.json/nested"):
            self.data = json.loads(original)
            self.data["output_dir"] = output
            self.save()
            with self.assertRaises((ValueError, FileExistsError)):
                self.verify()
        self.data = json.loads(original)
        self.save()
        for root in (self.work, self.repository, self.repository.parent):
            with self.assertRaises(ValueError):
                release.verify_actual_release(self.config, self.digest, fixture_root=root)

    def test_existing_output_is_never_reused(self):
        output = self.root / "exclusive_output"
        output.mkdir()
        (output / "unrelated.txt").write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.verify()
        self.assertEqual((output / "unrelated.txt").read_text(encoding="utf-8"), "preserve")

    def test_release_import_never_imports_numerical_libraries(self):
        script = """
import sys
class BlockNumerics:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'numpy','torch','psutil'}:
            raise AssertionError('numerical import before release guard: '+name)
sys.meta_path.insert(0, BlockNumerics())
from virtualst.method_construction_20261016.query_pilot_v001.release import verify_actual_release
assert callable(verify_actual_release)
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(REAL_REPOSITORY / "src")
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", script],
            cwd=OWNED_WORK, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
