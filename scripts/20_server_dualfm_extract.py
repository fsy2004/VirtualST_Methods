"""Extract full-width, dual-layer features from the four AutoDL cohorts."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.data.dualfm_cohorts import load_histology_cohort
from virtualst.data.dualfm_features import extract


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cohorts", nargs="+", default=("STNet", "HER2ST", "P08", "Meylan"))
    args = parser.parse_args()
    slides = [slide for cohort in args.cohorts for slide in load_histology_cohort(args.root, args.inputs, cohort)]
    extract(slides, args.root / "hf_cache", args.output, args.batch, args.workers)


if __name__ == "__main__":
    main()
