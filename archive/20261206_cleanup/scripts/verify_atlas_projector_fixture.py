"""Replay local engineering fixtures and save only the compact receipts."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wu-reference", type=Path,
                        help="Optional published four-donor Wu pseudobulk NPZ")
    args = parser.parse_args()
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    scripts = ["paired_fixture.py", "sparse_fixture.py", "roles_fixture.py", "algebra_fixture.py"]
    if args.wu_reference is not None:
        wu_reference = args.wu_reference.resolve(strict=True)
        scripts.extend(["verify_state.py", "verify_gene.py"])
    scratch = root/"work"/"tmp"
    with TemporaryDirectory(dir=scratch, prefix="atlas-projector-") as tmp:
        env = {**os.environ, "ATLAS_FIXTURE_WORK": tmp, "PYTHONDONTWRITEBYTECODE": "1"}
        if args.wu_reference is not None:
            env["ATLAS_FIXTURE_WU_REFERENCE"] = str(wu_reference)
        for script in scripts:
            subprocess.run([sys.executable, "-B", str(root/"tests"/"atlas_projector_fixture"/script)],
                           env=env, cwd=root, check=True)
        for path in Path(tmp).iterdir():
            if path.suffix in {".json", ".csv"}:
                shutil.copyfile(path, destination/path.name)


if __name__ == "__main__":
    main()
