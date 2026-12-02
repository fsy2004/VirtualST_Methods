"""Materialize native count assays on AutoDL."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.data.dualfm_assays import prepare_assays
from virtualst.data.dualfm_cohorts import load_histology_cohort


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    slides = [slide for cohort in ("STNet", "P08", "Meylan")
              for slide in load_histology_cohort(args.root, args.inputs, cohort)]
    prepare_assays(slides, args.output, args.workers)


if __name__ == "__main__":
    main()
