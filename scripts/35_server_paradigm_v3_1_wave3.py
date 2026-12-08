"""Wave 3 matched-backbone benchmarks with an audited optical prediction worker."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pyarrow  # Load before torch on Windows.
import torch


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


front = load_script("virtualst_wave2", "34_server_paradigm_v3_frontier.py")
wave = front.wave
ROOT = front.ROOT

from virtualst.server import wave3_adapters as adapters
from virtualst.server import wave3_highres as highres

STAGES = ("v31_native8um", "v31_highres_e3", "external_sota_highres", "external_sota_spot_and_cell")
ASSUMPTIONS = {
    **front.ASSUMPTIONS,
    **adapters.ASSUMPTIONS,
    "Scale-decoupled halo": "Add a tile-constant cross-tile shift after the local nonlinear optical path. "
                            "Subcell damping is zero. Select tau on the Wave 2 source spatial validation grid.",
    "Hybrid calibration": "Ridge penalties are .1. Fit ridge and the residual on inner training anchors, "
                          "select the two scales on pseudo-unseen source anchors by conditional NLL, then refit on "
                          "all seen source anchors. The Wave 2 affine backbone is shared by all E3 arms.",
    "External high-resolution supervision": "Use the same native dual-FM inputs and measured source apertures. "
                                            "Use parent-sum Poisson for iStar, log1p MSE plus cosine for TRIPLEX, "
                                            "log1p MSE for DeepSpot and source aperture retrieval for BLEEP. "
                                            "Allocation metrics use common optical parent mass. Score raw iStar mass separately.",
    "External high-resolution target": "Use 16 um HD and 13.75 um Xenium. Score log1p mass on the registered 0-32 um band. "
                                       "Pair macro-block metrics within each slide and preserve donor identities.",
    "Prediction boundary": "The optical worker uses a file allowlist, source fit state, and HDF5 denial. "
                           "The controller opens query RNA after prediction.",
}


def configure(device, smoke):
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1 if smoke else min(torch.get_num_threads(), 16))


def prepare_highres(args, directory, v2):
    args.v2 = v2
    if args.smoke_synthetic:
        inventory = front.smoke_fixture(args, directory)
        location = directory / "inventory.json"
        wave.save_json(location, inventory)
        cache = inventory["server_feature_root"]
    else:
        args.catalog = wave.load_json(ROOT / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]
        args.ledger = wave.load_json(args.work_root / "job4/cohort_manifest.json")
        args.crosswalk = wave.load_json(args.work_root / "job4/symbol_to_ensembl.json")
        args.donors = {name: args.ledger["slides"][name]["donor"] for name in (*wave.HD, *wave.XENIUM)}
        cache = args.work_root / "job3/highres"
        location = cache / "inventory.json"
        inventory = wave.load_json(location)
    args.records = inventory["slides"]
    args.job = {"inventory": str(location), "cache": str(cache)}
    args.target_roles = {name: "held_out_donor" for name in (*wave.HD[1:], *wave.XENIUM[1:])}
    if args.donors["visium_hd_crc"] == args.donors["oliveira_p2"]:
        args.target_roles["visium_hd_crc"] = "same_donor_alias"
    if args.donors[wave.XENIUM[1]] == args.donors[wave.XENIUM[0]]:
        args.target_roles[wave.XENIUM[1]] = "same_donor_technical_replicate"
    args.target_roles["visium_hd_11mm_tma"] = "array_donor_id_unresolved"
    for source, references in ((wave.HD[0], wave.HD[1:]), (wave.XENIUM[0], wave.XENIUM[2:])):
        v2.assert_disjoint((args.donors[source],), (args.donors[name] for name in references))


class OpticalWorker:
    def __init__(self, args, device, directory):
        self.args, self.device, self.directory = args, device, directory
        self.audits = []

    def __call__(self, stage, packet, output, *, name=None):
        directory = self.directory / f"predict-{len(self.audits)}"
        directory.mkdir()
        checkpoint = directory / "fitted.pt"
        torch.save(wave._safe_checkpoint(packet), checkpoint)
        plan = dict(stage=stage, checkpoint=str(checkpoint), output=str(output), fit_score_pid=os.getpid(),
                    smoke=self.args.smoke_synthetic, seed=self.args.seed, preload_ram=self.args.preload_ram)
        if name is not None:
            plan.update(name=name, cache=self.args.job["cache"],
                        inventory=wave.optical_inventory(self.args.job, directory))
        location = directory / "plan.json"
        wave.save_json(location, plan)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--predict-only",
                        str(location), "--device", self.device.type], check=True)
        audit = wave.load_json(directory / "prediction_audit.json")
        if audit["predict_pid"] == os.getpid() or audit["rna_files_opened_in_predict"] or audit["blocked_attempts"]:
            raise AssertionError("Optical worker did not satisfy the file access contract")
        self.audits.append(audit)
        checkpoint.unlink()


def predict_only(location, device):
    plan = wave.load_json(location)
    configure(device, plan["smoke"])
    torch.manual_seed(plan["seed"])
    output = Path(plan["output"])
    checkpoint = Path(plan["checkpoint"])
    inputs = {location, checkpoint}
    if "name" in plan:
        job = {**plan, "kind": wave.STAGES[0], "queries": [plan["name"]]}
        inputs.update(wave.prediction_inputs({"jobs": [job]}, location))
    if not output.is_relative_to(location.parent.parent):
        raise ValueError("Prediction output must be inside the private run directory")

    @torch.no_grad()
    def predict():
        output.mkdir(exist_ok=True)
        packet = torch.load(checkpoint, weights_only=True, map_location=device)
        if "name" in plan:
            args = SimpleNamespace(smoke_synthetic=plan["smoke"], seed=plan["seed"],
                                   preload_ram=plan["preload_ram"], started=time.perf_counter(), job=plan)
            highres.predict(front, args, device, plan["name"], packet, output)
        else:
            adapters.predict(wave, packet, output)

    wave.prediction_audit(location, inputs, (plan["stage"],), plan["fit_score_pid"], predict,
                          write_root=output)


def write_report(args, summary):
    wave.save_json(args.output_dir / "summary.json", summary)
    lines = ["# Wave 3 Paradigm v3.1", "", f"Evidence mode **{summary['evidence_mode']}**.", "",
             "## Benchmarks", "", "| Stage | Rows |", "| --- | ---: |"]
    lines.extend(f"| {stage} | {details['rows']} |" for stage, details in summary["stages"].items())
    lines.extend(["", "## Assumptions & Choices", "", "| Choice | Protocol |", "| --- | --- |"])
    lines.extend(f"| {name} | {value} |" for name, value in summary["assumptions"].items())
    lines.extend(["", "## References", "",
                  "- [iStar](https://www.nature.com/articles/s41587-023-02019-9)",
                  "- [TRIPLEX](https://arxiv.org/abs/2403.07592)",
                  "- [DeepSpot and DeepSpot2Cell](https://github.com/ratschlab/DeepSpot)",
                  "- [BLEEP](https://proceedings.neurips.cc/paper_files/paper/2023/hash/df656d6ed77b565e8dcdfbf568aead0a-Abstract.html)",
                  "- [HisToGene](https://doi.org/10.1101/2021.11.28.470212)",
                  "- [GHIST](https://www.nature.com/articles/s41592-025-02795-z)"])
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args, device, directory):
    args.started = time.perf_counter()
    (args.output_dir / "tables").mkdir(parents=True, exist_ok=True)
    worker = OpticalWorker(args, device, directory)
    v2 = wave.repository_v2()
    details = {}
    if selected := set(args.stages) & set(STAGES[:3]):
        prepare_highres(args, directory, v2)
        details.update(highres.run(front, args, device, directory, worker, selected))
    if STAGES[-1] in args.stages:
        details[STAGES[-1]] = adapters.run(wave, v2, args, device, directory, worker)
    summary = dict(status="complete", seed=args.seed, device=str(device), stages=details,
                   evidence_mode="synthetic_contract" if args.smoke_synthetic else "measured",
                   assumptions={**ASSUMPTIONS, "Run seed": args.seed, "Active slide RAM preload": args.preload_ram},
                   prediction_audit={"workers": len(worker.audits), "rna_files_opened_in_predict": 0},
                   elapsed_seconds=time.perf_counter() - args.started)
    wave.save_json(args.output_dir / "zero_rna_leakage_audit.json", worker.audits)
    write_report(args, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out-dir", "--output-dir", dest="output_dir", type=Path)
    parser.add_argument("--work-root", type=Path, default=ROOT / "work/tmp")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent)
    parser.add_argument("--spot-reference", type=Path, default=ROOT / "results/paradigm_v2_4_server/spot_pareto.json")
    parser.add_argument("--cell-mask-dir", type=Path)
    parser.add_argument("--preload-ram", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--predict-only", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    device = torch.device(args.device or ("cpu" if args.smoke_synthetic else "cuda"))
    if args.predict_only:
        predict_only(args.predict_only.resolve(), device)
        return
    configure(device, args.smoke_synthetic)
    torch.manual_seed(args.seed)
    args.work_root, args.data_root = args.work_root.resolve(), args.data_root.resolve()
    suffix = "paradigm_v3_1_wave3_smoke" if args.smoke_synthetic else "paradigm_v3_1_wave3"
    args.output_dir = (args.output_dir or ROOT / "results" / suffix).resolve()
    if any(path.is_relative_to((ROOT / "data").resolve()) for path in (args.work_root, args.output_dir)):
        parser.error("Work and output directories must be outside protected data/")
    args.work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wave3-", dir=args.work_root) as directory:
        run(args, device, Path(directory))


if __name__ == "__main__":
    main()
