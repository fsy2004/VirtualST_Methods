"""CLI remains inert until explicit independently pinned execution."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

from virtualst.method_construction_20261016.query_sampling_v001 import __main__ as cli
from virtualst.method_construction_20261016.query_sampling_v001 import release


class CLITests(unittest.TestCase):
    def test_help_and_default_never_import_numeric_adapter_or_runner(self):
        repo = Path(__file__).resolve().parents[3]
        code = """import sys
from virtualst.method_construction_20261016.query_sampling_v001.__main__ import main
assert main([])==0
assert not any(n=='numpy' or n=='torch' or n.endswith('.real_adapter') or n.endswith('.runner') for n in sys.modules)
"""
        env = dict(os.environ, PYTHONPATH=str(repo / "src"))
        result = subprocess.run([sys.executable, "-c", code], cwd=repo,
                                env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--execute-actual", result.stdout)

    def test_missing_explicit_action_or_sha_is_parser_error(self):
        for args in (["--config", "anything"], ["--execute-actual"],
                     ["--execute-actual", "--config", "anything"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), patch.object(release, "verify_sampling_release") as verify:
                with self.assertRaises(SystemExit) as caught:
                    cli.main(args)
                self.assertEqual(caught.exception.code, 2)
                verify.assert_not_called()

    def test_sha_failure_precedes_claim_and_lazy_runner(self):
        errors = StringIO()
        with patch.object(release, "verify_sampling_release", side_effect=ValueError("approved SHA mismatch")), redirect_stderr(errors):
            status = cli.main(["--execute-actual", "--config", "invented.json",
                               "--expected-config-sha256", "0"*64])
        self.assertEqual(status, 1)
        self.assertIn("approved SHA mismatch", errors.getvalue())

    def test_mappingproxy_summary_prints_after_claim_and_one_runner_call(self):
        events = []
        verified = SimpleNamespace(claim_output=lambda: events.append("claimed"))
        def run(received, *, invocation_started):
            self.assertIs(received, verified)
            self.assertGreater(invocation_started, 0)
            self.assertEqual(events, ["verified", "claimed"])
            events.append("run")
            return MappingProxyType({"status": "SAMPLING_ACTUAL_COMPLETE", "release_identity": MappingProxyType({"sha": "invented"}),
                "costs": MappingProxyType({"fit_count": 4, "nested": (MappingProxyType({"value": 1}),)})})
        runner = SimpleNamespace(run_sampling_pilot=run)
        def verify(*args):
            events.append("verified")
            return verified
        output = StringIO()
        with patch.object(release, "verify_sampling_release", side_effect=verify), patch.dict(sys.modules,
                {"virtualst.method_construction_20261016.query_sampling_v001.runner": runner}), redirect_stdout(output):
            status = cli.main(["--execute-actual", "--config", "invented.json",
                               "--expected-config-sha256", "1"*64])
        self.assertEqual(status, 0)
        self.assertEqual(events, ["verified", "claimed", "run"])
        self.assertIn('"nested": [{"value": 1}]', output.getvalue())


if __name__ == "__main__":
    unittest.main()
