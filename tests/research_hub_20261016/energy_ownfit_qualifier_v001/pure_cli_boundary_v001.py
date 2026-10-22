"""Check NEW validation CLI boundaries without importing a scientific runtime."""
from pathlib import Path
import argparse
import importlib.abc
import json
import os
import runpy
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    root = Path("C:/Users/fsy/Desktop/VirtualST_Methods").resolve()
    plan_path = Path(args.plan).resolve()
    plan = json.loads(plan_path.read_bytes())
    original = json.loads((root / plan["input_manifest"]["path"]).read_bytes())
    output = (root / plan["output_directory"]).resolve()
    assert not output.exists(), "Pure validation requires untouched prospective output"
    forbidden = {(root / plan["weight_pin"]["path"]).resolve(),
                 (root / plan["input_manifest"]["path"]).resolve()}
    for row in original["cases"]:
        for item in row["files"].values():
            forbidden.add((root / item["path"]).resolve())
    for row in plan["converted_assays"].values():
        forbidden.add((root / row["source_manifest_pin"]["path"]).resolve())
        forbidden.update((root / item["path"]).resolve() for item in row["members"])
        forbidden.update(Path(item["path"]).resolve() for item in row.get("raw_ancestor_pins", []))
    blocked_names = {"torch", "torchvision", "numpy", "PIL", "psutil", "timm", "virtualst"}
    assert not any(name.split(".")[0] in blocked_names for name in sys.modules)
    attempts = {"scientific_import": 0, "data_weight_read": 0, "write": 0}

    class ImportBoundary(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in blocked_names:
                attempts["scientific_import"] += 1
                raise AssertionError("Pure CLI attempted scientific import: " + fullname)
            return None

    def audit(event, arguments):
        if event == "open":
            name, mode, flags = arguments
            if isinstance(name, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(name)).resolve()
                if path in forbidden:
                    attempts["data_weight_read"] += 1
                    raise AssertionError("Pure CLI attempted input/weight payload read")
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                attempts["write"] += 1
                raise AssertionError("Pure CLI attempted a file write")
        if event in {"os.mkdir", "os.remove", "os.rename", "os.rmdir"}:
            attempts["write"] += 1
            raise AssertionError("Pure CLI attempted filesystem mutation")

    sys.meta_path.insert(0, ImportBoundary())
    sys.addaudithook(audit)
    script = Path(args.script).resolve()
    sys.argv = [str(script), "--repo", str(root), "--plan", str(plan_path),
                "--output", str(output), "--validate-plan-only"]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as error:
        assert error.code in (None, 0), "Pure validation CLI returned nonzero"
    assert attempts == {"scientific_import": 0, "data_weight_read": 0, "write": 0}
    assert not output.exists()
    print(json.dumps({"pure_cli_boundary": "PASS", "script": str(script),
                      "attempts": attempts, "prospective_output_untouched": True}))


if __name__ == "__main__":
    main()
