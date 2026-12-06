"""Run the resident Job 5 tournament or a six-donor CPU-only dry run."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
from uuid import uuid4

# Disable CUDA before importing PyTorch, including when a smoke test loads plugins.
if "--dry-run-synthetic" in sys.argv[1:]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.data.dualfm_assays import NativeAssay, target
from virtualst.eval.v4_metrics import physical_edges
from virtualst.tournament.harness import (
    ARM_REGISTRY, PANEL_ONLY, SEED, S1, S3, SMOOTH, SUPER, CandidateArm, DomainCodebook, FitSlide,
    FoldBundle, HESlide, MemoryBudget, Partition, Query, ScorePlan, check_ledgers, load_plugins,
    prepare_real, read_json, register_arm, run_tournament, stable_neighbors,
)


def arguments():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--arms", default="all", help="all, tier0, or a comma-delimited list of registered names")
    p.add_argument("--arm-module", action="append", default=[], help="Import a module that calls register_arm")
    p.add_argument("--dry-run-synthetic", action="store_true")
    p.add_argument("--output-prefix", "--out", type=Path, default=Path("results/server_job5_gacha_tournament"))
    p.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    p.add_argument("--job2-work", default="auto")
    p.add_argument("--job3a", default="auto")
    p.add_argument("--job2-report", type=Path, default=ROOT / "results/server_dualfm_multiscale_v1.json")
    p.add_argument("--job3-report", type=Path, default=ROOT / "results/server_copir_dualfm_v2.json")
    p.add_argument("--pathology-labels", type=Path,
                   help="Independent annotations JSON, cohort -> slide -> {source, version, by_spot}")
    p.add_argument("--cache-device", choices=["cuda"], default="cuda")
    p.add_argument("--gpu-cap-mib", type=int, default=97887)
    p.add_argument("--reserve-mib", type=int, default=4096)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--resume-run-id", help="Resume the named run below work/tmp/job5 with matching inputs")
    return p.parse_args()


def resolve_unique(spec, candidates, flag):
    if spec != "auto":
        return Path(spec).resolve(strict=True)
    matches = sorted({p.resolve() for p in candidates})
    if len(matches) != 1:
        raise ValueError(f"{flag} auto needs one matching directory. Found {matches}. Pass an explicit path.")
    return matches[0]


def work_candidates(ledger):
    receipts = sorted((r["cohort"], r["slide"], r["bytes"]) for r in ledger["slides"])
    for path in (ROOT / "work/tmp").rglob("features/extraction.json"):
        bank = path.parent
        parent = bank.parent
        rows = read_json(path).get("slides", [])
        if sorted((r["cohort"], r["slide"], r["bytes"]) for r in rows) != receipts:
            continue
        if ((parent / "alignment").is_dir() and (parent / "assays").is_dir() and
                all((bank / cohort / slide / "receipt.json").is_file() for cohort, slide, _ in receipts)):
            yield parent


def job3a_candidates():
    for path in (ROOT / "work/tmp").rglob("hgnc.tsv"):
        directory = path.parent
        if any((directory / name).is_file() for name in
               ("server_copir_dualfm_v2.json", "fold0_ridge.pt", "external_all_cohorts.pt")):
            yield directory


def choose_arms(spec):
    if spec == "all":
        return list(ARM_REGISTRY)
    if spec == "tier0":
        return [S1, S3, SUPER, SMOOTH]
    names = [name.strip() for name in spec.split(",")]
    if not all(names):
        raise ValueError("--arms contains an empty name")
    return names


def synthetic_inputs():
    """Small repeatable native-count-like fixture, including missing score support."""
    rng = np.random.default_rng(SEED)
    panel = tuple(f"synthetic_gene_{i:03d}" for i in range(250))
    slides, assays, he, outputs, graphs, morphology = [], {}, {}, {}, {}, {}
    for i in range(6):
        n = 24 + i
        xy = np.column_stack((np.arange(n) % 6, np.arange(n) // 6)).astype(np.float64)
        z = rng.standard_normal((n, 4)).astype(np.float32)
        rate = np.exp(z[:, :1] * np.linspace(-1., 1., 250)[None, :] * .5) * (2 + i / 8)
        counts = rng.poisson(rate).astype(np.int32)
        depth = counts.sum(1) + 2000
        available = np.arange(250) != 17 if i == 5 else np.ones(250, dtype=bool)
        if i == 5:
            counts[-1] = 0
            depth[-1] = 0
        name = f"synthetic_slide_{i}"
        slide = SimpleNamespace(name=name, patient=f"synthetic_donor_{i}", xy=xy,
                                ids=np.array([f"{name}_{j}" for j in range(n)]))
        slides.append(slide)
        assays[name] = NativeAssay(slide, csr_matrix(counts[:, available]), np.asarray(panel)[available], depth)
        nn = stable_neighbors(xy, 18)
        morphology[name], graphs[name] = z, physical_edges(nn[:, :6], z)
        token = torch.from_numpy(z[:, :1].copy()).view(n, 1, 1, 1, 1).half()
        he[name] = HESlide(torch.from_numpy(xy), torch.from_numpy(nn), token, token.clone(),
                           torch.from_numpy(z), None, None)
        # H&E-only frozen proxies. The same synthetic coordinates/latent features drive the assay generator.
        s1 = torch.as_tensor(np.log1p(4 * rate), dtype=torch.float32)
        s3 = .8 * s1.double() + .2 * s1.double()[nn[:, :6]].mean(1)
        outputs[name] = s1, s3 - s3.mean(0) + s1.double().mean(0)

    bank = SimpleNamespace(graphs=graphs, morphology=morphology)
    partitions = []
    for i, held in enumerate(slides):
        fit = [s for s in slides[:5] if s is not held]
        examples = tuple(FitSlide(s.patient, he[s.name], torch.from_numpy(target(assays[s.name], panel)[0]))
                         for s in fit)
        bundle = FoldBundle(panel, frozenset(s.donor for s in examples), examples, SEED + i)
        targets = np.concatenate([s.y.numpy() for s in examples])
        center = np.mean([s.y.numpy().mean(0) for s in examples], axis=0)
        dynamic_range = np.maximum(np.diff(np.quantile(targets, [.01, .99], axis=0), axis=0)[0], 1)
        plan = ScorePlan.build(held, assays[held.name], panel, (center, dynamic_range), bank,
                               DomainCodebook.fit(bundle))
        x = he[held.name]
        query_he = HESlide(x.xy_um, x.neighbors, x.midnight, x.phikon, x.z, *outputs[held.name])
        name = f"fold{i}" if i < 5 else "external"
        cohort = "SyntheticSTNet" if i < 5 else "SyntheticExternal"
        receipt = dict(name=name, panel=list(panel), seed=bundle.seed,
                       fit_donors=sorted(bundle.fit_donors), held_donors=[held.patient])
        partitions.append(Partition(name, bundle, (Query(query_he, cohort, plan),), receipt))
    inventory = dict(slides=len(slides), predicted_spots=sum(len(s.ids) for s in slides),
                     scored_spots=sum(q.score.row["spots"] for p in partitions for q in p.query),
                     feature_bytes=sum((s.midnight.numel() + s.phikon.numel()) * 2 for s in he.values()),
                     fixture_choices={
                         "Geometry and features": "Six generated CPU donors with compact features and native-count-like targets.",
                         "Split and panel": "Five synthetic leave-one-donor-out fits plus one synthetic transfer refit; fixed synthetic HVG250.",
                         "Anchor fit": "H&E latent-feature proxies, generated without assay access. Independent synthetic ridge for the second comparator.",
                         "Runtime": "CPU synthetic integration fixture. No real cache, CUDA, or remote access.",
                     })
    return partitions, inventory


def register_synthetic_comparator():
    @register_arm(SUPER, version="synthetic-fixture", stratum=PANEL_ONLY,
                  recipe="CPU fixture comparator. Fit-donor weighted ridge on four H&E features, alpha .1.")
    class SyntheticComparator(CandidateArm):
        def fit_fold(self, fit):
            x = torch.cat([s.he.z for s in fit.slides]).double()
            y = torch.cat([s.y for s in fit.slides]).double()
            w = torch.cat([torch.full((len(s.y),), 1 / (len(s.y) * len(fit.slides)), dtype=torch.float64)
                           for s in fit.slides])
            mx, self.my = w @ x, w @ y
            self.mx = mx
            x = x - mx
            design = x * w.sqrt()[:, None]
            self.coef = torch.linalg.solve(design.T @ design + .1 * torch.eye(x.shape[1], dtype=x.dtype),
                                           x.T @ (w[:, None] * (y - self.my)))

        def predict_slide(self, he):
            return (he.z.double() - self.mx) @ self.coef + self.my


def main():
    args = arguments()
    if args.cpu_threads <= 0 or not 0 <= args.reserve_mib < args.gpu_cap_mib:
        raise SystemExit("Expected positive thread count and 0 <= reserve < GPU cap.")
    if args.resume_run_id and not re.fullmatch(r"[0-9a-f]{32}", args.resume_run_id):
        raise SystemExit("Expected a 32-character run ID.")
    torch.set_num_threads(args.cpu_threads)
    load_plugins(args.arm_module)
    with threadpool_limits(limits=args.cpu_threads):
        if args.dry_run_synthetic:
            if args.resume_run_id:
                raise SystemExit("Synthetic runs are ephemeral.")
            if SUPER not in ARM_REGISTRY:
                register_synthetic_comparator()
            partitions, inventory = synthetic_inputs()
            result = run_tournament(partitions, inventory, choose_arms(args.arms), MemoryBudget("cpu"),
                                    args.output_prefix, mode="synthetic_cpu")
        else:
            job2, job3 = read_json(args.job2_report), read_json(args.job3_report)
            check_ledgers(job2, job3)
            args.work = resolve_unique(args.job2_work, work_candidates(job2["feature_extraction"]), "--job2-work")
            args.job3a = resolve_unique(args.job3a, job3a_candidates(), "--job3a")
            args.root = args.root.resolve(strict=True)
            scratch = ROOT / "work/tmp/job5" / (args.resume_run_id or uuid4().hex)
            if args.resume_run_id and not (scratch / "run.json").is_file():
                raise SystemExit(f"Unknown run ID {args.resume_run_id}")
            legacy = runpy.run_path(str(ROOT / "scripts/25_server_dualfm_job3.py"))
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.set_float32_matmul_precision("high")
            budget = MemoryBudget(args.cache_device, args.gpu_cap_mib, args.reserve_mib)
            partitions, inventory, published, timing = prepare_real(args, legacy, budget, scratch)
            result = run_tournament(partitions, inventory, choose_arms(args.arms), budget,
                                    args.output_prefix, published=published, scratch=scratch,
                                    cold_timings=timing, resume=bool(args.resume_run_id))
    print(f"{result['status']}: {args.output_prefix.with_suffix('.json')} and "
          f"{args.output_prefix.with_suffix('.md')}", flush=True)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
