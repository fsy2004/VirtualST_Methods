
"""Run five bounded MOSAIC checks on CPU and on CUDA when available."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.eval.v4_metrics import corr
from virtualst.models.conservative_spatial_field import ConservativeSpatialField, NativeTokenPyramid
from virtualst.models.physical_bands import CellMaskNiche, OctaveScaleEvaluator, ProtectedSpotLevel
from virtualst.paradigm.observation_and_geometry import ApertureIntegrator, UnifiedObservationLoss
from virtualst.server.highres_token_store import HighResTokenStore

SEED = 2026
ASSUMPTIONS = {
    "Companion fixtures": "Conservation, domain reversal, E3 and cell invariants use fixed constructed fixtures. "
                          "The spot check reads real native counts and Kaiko embeddings.",
    "STNet split": "Lexicographically first six available donors, one complete registered slide per donor. "
                   "First five donors fit, last donor held out.",
    "STNet panel and transform": "32 source-ranked variable genes shared by the selected sections, "
                                  "native log1p(CP10k), complete retained spot-ID joins.",
    "STNet geometry": "Nominal 200 um STNet lattice, 100 um disk diameter, physical cutoffs 32–512 um.",
    "Spot shrinkage and perturbation": "Ridge penalty 0.1, FP64 projection, fixed 0.5 gain on the 0–150 um heat band. "
                                       "Add 1.5 to measured held-slide gene levels as an external offset stress test.",
    "Fixture optimization": "Seed 2026, 100 Adam steps in reversal and 85 steps in each E3 phase. "
                            "E3 identity uses exact conditional NLL and PCC against the known log cross-ratio.",
}


def server_helpers():
    spec = importlib.util.spec_from_file_location("virtualst_v3_runner", ROOT / "scripts/33_server_paradigm_v3.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def as_double(value, device):
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def relative(left, right):
    return float((left - right).abs().max() / right.abs().max().clamp_min(1e-30))


def joint_stencil(integrator, apertures, parents):
    shapes, rows = [], []
    for q, aperture in enumerate(apertures):
        for r, parent in enumerate(parents):
            overlap = aperture.intersection(parent)
            if overlap.area > 0:
                rows.append(q * len(parents) + r)
                shapes.append(overlap)
    block = integrator.weights(shapes).coalesce()
    q, a = block.indices()
    indices = torch.stack((torch.as_tensor(rows, dtype=torch.long)[q], a))
    return torch.sparse_coo_tensor(indices, block.values(),
                                   (len(apertures) * len(parents), len(integrator.cells))).coalesce()


def conservation(device):
    tissue = box(0, 0, 128, 64).difference(Polygon([(0, 0), (25, 0), (0, 21)]))
    cells = [box(x, y, x + 4, y + 4) for y in range(-1, 64, 4) for x in range(-1, 128, 4)]
    cells = [cell for cell in cells if cell.intersection(tissue).area > 0]
    geometry = ApertureIntegrator(cells, tissue=tissue)
    root, middle, fine = ([box(x, y, x + w, y + w) for y in range(0, 64, w) for x in range(0, 128, w)]
                          for w in (64, 16, 8))
    aperture = ApertureIntegrator.square((64., 32.), 55., angle=.37)
    field = ConservativeSpatialField
    parent = as_double([[8.2, 0., 11.], [1.7, 4., 0.]], device)
    u = as_double(np.arange(len(cells)), device)
    contrast = torch.stack((u.cos(), .1 * (u / 7).sin(), u.cos() - u.sin()), dim=-1)
    log_mass = field.log_cell_mass(as_double(geometry.areas, device), .3 * u.sin(), contrast)
    area_root, area_middle, area_fine = (geometry.weights(holes) for holes in (root, middle, fine))
    mid, nested = field.project_nested(log_mass, parent, area_root,
                                       [(area_middle, joint_stencil(geometry, middle, root)),
                                        (area_fine, joint_stencil(geometry, fine, middle))])
    direct = field.project(log_mass, parent, area_root, joint_stencil(geometry, fine, root))
    clipped = field.project(log_mass, parent, area_root, joint_stencil(geometry, [aperture], root))
    clipped_nested = field.project(log_mass, mid, area_middle, joint_stencil(geometry, [aperture], middle))
    root_again = field.project(log_mass, parent, area_root, joint_stencil(geometry, root, root))
    disk = ApertureIntegrator.disk((64., 30.), 55.)
    disk_supported = field.integrate(log_mass.exp(), geometry.weights([disk]))[0]
    full = field.integrate(log_mass.exp(), geometry.weights([box(-1, -1, 130, 66)]))[0]
    cross = int((area_root.to_dense() > 0).all(0).sum())
    errors = dict(nested_relative_error=relative(nested, direct),
                  cross_parent_aperture_relative_error=relative(clipped_nested, clipped),
                  parent_total_relative_error=relative(nested.sum(0), parent.sum(0)),
                  clipped_tissue_relative_error=relative(full, log_mass.exp().sum(0)))
    zero = torch.equal(root_again == 0, parent == 0)
    return dict(**errors, max_relative_error=max(errors.values()), zero_mass_bitwise=zero,
                cross_parent_cells=cross, disk_positive=bool((disk_supported > 0).all()),
                passed=bool(max(errors.values()) <= 1e-10 and zero and cross and (disk_supported > 0).all()))


def orientation_samples(signs, device):
    n = 2 * len(signs)
    arrays = tuple(np.zeros((n, *shape), dtype=np.float16)
                   for shape in ((16, 16, 64), (14, 14, 64), (3,), (2,)))
    grid = []
    for i, sign in enumerate(signs):
        grid.extend(((0, 3 * i), (1, 3 * i)))
        arrays[0][2 * i, :, :, 0] = 5 * sign
        arrays[0][2 * i + 1, :, :8, 0] = 2
        arrays[0][2 * i + 1, :, 8:, 0] = -2
    store = HighResTokenStore.from_arrays(*arrays, np.asarray(grid), footprint_um=16.)
    batch = store.read_window(np.arange(1, n, 2))
    pattern = np.tile([1., 1., -1., -1.], 4)
    counts = as_double(np.where(np.asarray(signs)[:, None] * pattern > 0, 32., 2.), device)
    return batch, counts


def orientation(device):
    torch.manual_seed(SEED)
    source, source_counts = orientation_samples([1] * 9 + [-1] * 3, device)
    query, y = orientation_samples([-1] * 4, device)
    model = NativeTokenPyramid(token_width=4, cls_width=2, cls_dims=(3, 2)).to(device)
    head = nn.Linear(model.out_dim, 1).to(device)
    opt = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=.024)
    train = source_counts / source_counts.sum(1, keepdim=True)
    summary = source.midnight_spatial[source.core_mask[source.tissue_mask], :, :, 0].astype(np.float64)
    identical_summary = bool(np.ptp(summary.mean((1, 2))) == 0 and np.ptp(summary.std((1, 2))) == 0)
    for _ in range(100):
        opt.zero_grad()
        logits = head(model(source).h_a).squeeze(-1).double()
        (-(train * F.log_softmax(logits, 1)).sum(1).mean()).backward()
        opt.step()
    with torch.no_grad():
        test = head(model(query).h_a).squeeze(-1).double().softmax(1)
        native = model(query).h_a
        separated = float((native[:, :2] - native[:, 2:4]).square().mean().sqrt())
    fits = {"Uniform": torch.full_like(y, 1 / y.shape[1]),
            "Mean+SD": train.mean(0).expand_as(y),
            "NativeTokenPyramid+HaloConv": test}
    q = y / y.sum(1, keepdim=True)
    scores = []
    for arm, p in fits.items():
        scores.append(dict(arm=arm, Loss=float((p - q).square().mean()),
                           Within_PCC=float(corr(p.cpu().numpy(), q.cpu().numpy(), axis=1).mean()),
                           Multinomial_NLL=float(UnifiedObservationLoss.multinomial(y, p).mean())))
    a, b, candidate = scores
    win = (candidate["Loss"] < min(a["Loss"], b["Loss"]) and
           candidate["Within_PCC"] > max(a["Within_PCC"], b["Within_PCC"]) and
           candidate["Multinomial_NLL"] < min(a["Multinomial_NLL"], b["Multinomial_NLL"]))
    return dict(scores=scores, mean_std_identical=identical_summary, orientation_rms=separated,
                passed=identical_summary and separated > 0 and win)


def gene_router(device, runner):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    genes = [f"ENSG{i:011d}" for i in range(220)]
    desc = rng.normal(0., .6, (len(genes), 2)).astype(np.float32)
    phi = rng.normal(0., .75, (42, 16, 3)).astype(np.float32)
    effect = np.column_stack((desc, np.zeros(len(desc)))) * np.asarray([1.25, 1.5, 0.])
    b = .45 * phi[..., 2]
    log_means = b[..., None] + phi @ effect.T
    counts = rng.poisson(8 * np.exp(log_means.clip(-3, 3)))
    field, router, tables = runner.fit_router(
        runner.tensor(phi[:32], device, torch.float32),
        as_double(np.ones((32, 16)), device), runner.tensor(counts[:32, :, :100], device),
        genes, runner.tensor(desc, device, torch.float32), 100, seed=SEED, steps=85,
        metadata={"source": "constructed gene descriptors"})
    h = runner.tensor(phi[32:], device, torch.float32)
    area = as_double(np.ones(h.shape[:2]), device)
    seen, held = genes[:100], genes[100:]
    same, delta = runner.insertion(router, h, area, field, seen, held)
    with torch.no_grad():
        pred = runner.query_log_share(router, h, area, field, held)
        # Same descriptor stratum by a fixed abundance-independent label.
        strata = np.searchsorted(np.quantile(desc[100:, 0], [.25, .5, .75]), desc[100:, 0])
        order = np.arange(120)
        for stratum in np.unique(strata):
            ids = np.flatnonzero(strata == stratum)
            order[ids] = rng.permutation(ids)
        permuted = runner.query_log_share(router, h, area, field, [held[i] for i in order])
        shared = field.budget(h)[..., None].expand_as(pred).log_softmax(dim=1)
        obs, picks = runner.e3_tables(counts[32:, :, 100:], rng, 1500)
        tables_y = runner.tensor(obs, device, torch.int64)
        exact_true = runner.cross_ratio(runner.take_tables(as_double(log_means[32:, :, 100:], device), picks))
        odds = runner.take_tables(pred, picks)
        multiply = as_double([[[.52], [9.2]]], device) * as_double([[[1.8, .17]]], device)
        crossed = float((runner.cross_ratio((odds.exp() * multiply).log()) -
                         runner.cross_ratio(odds)).abs().max())
        scores = []
        for arm, value in (("SharedBudgetOnly", shared), ("StratifiedShuffled", permuted),
                           ("ConditionalGeneRouter", pred)):
            log_odds = runner.cross_ratio(runner.take_tables(value, picks))
            result = UnifiedObservationLoss.conditional_odds(tables_y, log_odds=log_odds)
            scores.append(dict(arm=arm, Log_Cross_Ratio_PCC=float(
                corr(log_odds.cpu().numpy(), exact_true.cpu().numpy())),
                               Conditional_NLL=float(result.nll[result.valid].mean())))
    baseline1, baseline2, candidate = scores
    win = (candidate["Conditional_NLL"] < min(baseline1["Conditional_NLL"], baseline2["Conditional_NLL"])
           and candidate["Log_Cross_Ratio_PCC"] > max(baseline1["Log_Cross_Ratio_PCC"],
                                                    baseline2["Log_Cross_Ratio_PCC"]))
    return dict(insertion_torch_equal=same, insertion_delta=delta, max_cross_ratio_error=crossed,
                source_informative_tables=tables, held_informative_tables=len(obs), scores=scores,
                passed=same and delta == 0. and crossed <= 1e-12 and win)


def local_stnet():
    stnet = json.loads((ROOT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))["datasets"]["STNet"]
    count_root, optical_root = (ROOT / stnet[key] for key in ("counts_dir", "kaiko_embeddings_dir"))
    count_names = {path.parent.name for path in count_root.glob("*/counts.json")
                   if (path.parent / "counts.npy").is_file()}
    optical_names = {path.stem for path in optical_root.glob("*.npz")}
    chosen = {}
    for name in sorted(count_names & optical_names):
        meta = json.loads((count_root / name / "counts.json").read_text(encoding="utf-8"))
        chosen.setdefault(meta["patient"], (name, meta))
    if len(chosen) < 6:
        raise FileNotFoundError("The local microcheck requires matching native count and Kaiko caches for six STNet donors")
    result = []
    for name, meta in list(chosen.values())[:6]:
        path = count_root / name / "counts.npy"
        cache = np.load(path, mmap_mode="r", allow_pickle=False)
        with np.load(optical_root / f"{name}.npz", allow_pickle=False) as file:
            if (str(file["patient_id"].item()) != meta["patient"]
                    or str(file["section_id"].item()) != meta["section"]):
                raise ValueError(f"{name}: inconsistent donor/slide identity")
            lookup = {s: i for i, s in enumerate(meta["retained_spot_ids"])}
            rows = np.asarray([lookup.get(s, -1) for s in file["spot_ids"]])
            if ((rows < 0).any() or len(np.unique(rows)) != len(rows)
                    or tuple(meta["shape"]) != cache.shape or np.dtype(meta["dtype"]) != cache.dtype):
                raise ValueError(f"{name}: invalid native count alignment")
            counts = np.asarray(cache[rows])
            grid_xy = file["grid_row_col"][:, ::-1].astype(np.float64) * 200.
            result.append(dict(slide=name, donor=meta["patient"], genes=meta["gene_ids"], counts=counts,
                               xy=grid_xy, x=file["embeddings"], count_file=str(path.relative_to(ROOT)),
                               optical_file=str((optical_root / f"{name}.npz").relative_to(ROOT))))
    return result, {"complete_count_sections": len(count_names), "embedding_sections": len(optical_names),
                    "matched_sections": len(count_names & optical_names), "matched_donors": len(chosen)}


def prepare_stnet(runner):
    slides, assets = local_stnet()
    fit = slides[:-1]
    common = sorted(set.intersection(*(set(s["genes"]) for s in slides)))

    def expression(slide, genes):
        lookup = {g: i for i, g in enumerate(slide["genes"])}
        counts = slide["counts"][:, [lookup[g] for g in genes]].astype(np.float64)
        depth = slide["counts"].sum(1, dtype=np.float64)
        return np.log1p(counts * (1e4 / depth.clip(1))[:, None])

    # The held assay schema is used solely to verify measured coverage of genes chosen from source.
    source_common = sorted(set.intersection(*(set(s["genes"]) for s in fit)))
    variance = np.mean([expression(s, source_common).var(0) for s in fit], axis=0)
    order = np.argsort(-variance, kind="stable")[:32]
    genes = [source_common[i] for i in order]
    if not set(genes) <= set(common):
        raise ValueError("The source-ranked spot panel has incomplete coverage in the held slide")
    for slide in slides:
        slide["target"] = expression(slide, genes)
        slide["distribution"] = runner.summary_counts(slide["counts"])
        slide["positive_library_spots"] = int((slide["counts"].sum(1) > 0).sum())
        slide["feature_shape"] = list(slide["x"].shape)
        slide["feature_rms"] = float(np.sqrt(np.square(slide["x"]).mean()))
    return slides, assets, genes


def spot_level(device, runner, slides, assets, genes):
    train, held = slides[:-1], slides[-1]
    source_x = as_double(np.concatenate([s["x"] for s in train]), device)
    center = source_x.mean(0)
    scale = source_x.std(0, correction=0).clamp_min(.01)
    source_y = as_double(np.concatenate([s["target"] for s in train]), device)
    weights = as_double(np.concatenate([np.full(len(s["x"]), 1 / len(s["x"])) for s in train]), device)
    ridge = runner.ridge((source_x - center) / scale, source_y, .1, weights)
    target = as_double(held["target"], device)
    prediction = runner.ridge_predict(ridge, (as_double(held["x"], device) - center) / scale)
    score = OctaveScaleEvaluator(held["xy"], target.new_full((len(target),), np.pi * 50. ** 2),
                                 held["x"][:, :16], sigma_opt=1.0,
                                 cutoffs_um=(32., 64., 128., 256., 512.),
                                 exact_max_nodes=256)
    level = prediction.mean(0)
    raw = prediction - level
    operator = score.operator
    first_band = operator.apply(raw, (0., 150.))[0]
    model = ProtectedSpotLevel()
    protected = model.predict(level, (raw, .5 * first_band))
    base = model.predict(level, (raw,))
    measured = target + 1.5
    bias = lambda p, y: float((p - y).mean(0).square().mean())
    delta = bias(protected, measured) - bias(base, measured)
    unshifted = bias(protected, target) - bias(base, target)
    octaves = runner.octave_rows(score, protected, measured)
    report = []
    for slide in slides:
        report.append({k: v for k, v in slide.items() if k not in ("x", "xy", "target", "counts", "genes")})
    error = (protected - measured).square().mean(0).cpu().numpy()
    return dict(held_donor=held["donor"], held_slide=held["slide"], assets=assets, slides=report,
                injected_offset=1.5, shifted_ridge_bias_MSE=bias(base, measured),
                shifted_protected_bias_MSE=bias(protected, measured),
                delta_bias_MSE=delta, unshifted_delta_bias_MSE=unshifted,
                per_gene_MSE=dict(zip(genes, error.tolist())),
                physical_band_PCC={row["band"]: row["PCC"] for row in octaves},
                passed=max(abs(delta), abs(unshifted)) <= 1e-12)


def cells(device):
    rng = np.random.default_rng(SEED)
    affine = np.asarray([[55., 0., 0.], [0., 55., 0.], [0., 0., 1.]])
    centroids = np.asarray([[24., 18.], [24., 27.]])
    differences = {}
    for size in (16, 14):
        y, x = np.indices((size, size))
        native = as_double(np.stack((x, y), axis=-1), device)
        features = CellMaskNiche.pool_native_tokens_to_cell_masks(native, affine, centroids, [(2., 3.)] * 2)
        differences[f"{size}x{size}"] = float(torch.linalg.vector_norm(features[0, :4] - features[1, :4]))

    area = as_double([4., 3., 7.], device)
    state = as_double(rng.normal(size=(3, 4)), device)
    kernel = as_double([[0., .2, .9], [.3, 0., .1], [.2, .4, 0.]], device)
    src, dst = torch.where(kernel > 0)
    base = CellMaskNiche.exposure(state, area, (src, dst, kernel[src, dst]))
    origin = torch.tensor([0, 1, 2, 0], device=device)
    split = as_double([1.5, 3., 7., 2.5], device)
    new = kernel[origin[:, None], origin[None, :]]
    new[0, 3] = new[3, 0] = 10_000.
    src, dst = torch.where(new > 0)
    full = CellMaskNiche.exposure(state[origin], split, (src, dst, new[src, dst]), origin_id=origin)
    combined = torch.zeros_like(state).index_add(0, origin, full * split[:, None])
    fragmentation = max(float((full - base[origin]).abs().max()),
                        float((combined - base * area[:, None]).abs().max()))

    xy = np.indices((25, 32)).reshape(2, -1).T.astype(float) * 8.
    xy += rng.normal(0., 1.4, xy.shape)
    xy[:, 0] += 6. * np.sin(xy[:, 0] / 21.)
    distance, neighbors = cKDTree(xy).query(xy, k=21)
    senders = []
    for dist, source in zip(distance[:, 1:], neighbors[:, 1:]):
        probability = np.exp(-dist / 12.)
        senders.extend(rng.choice(source, 12, replace=False, p=probability / probability.sum()))
    src = torch.as_tensor(senders, device=device)
    dst = torch.arange(len(xy), device=device).repeat_interleave(12)
    lengths = torch.linalg.vector_norm(as_double(xy, device)[src] - as_double(xy, device)[dst], dim=1)
    graph = src, dst, (-lengths / 24.).exp()
    state = as_double(rng.normal(size=(len(xy), 8)), device)
    area = as_double(rng.uniform(.25, 2., len(xy)), device)
    w = torch.ones_like(area[:, None])
    nuisance = torch.cat((w, state[:, :4], state[:, :1], area[:, None]), dim=1)
    exposure = CellMaskNiche.exposure(state, area, graph)
    residual = CellMaskNiche.orthogonalize(exposure, nuisance, area)
    orthogonality = float(torch.linalg.vector_norm(nuisance.T @ (area[:, None] * residual)))
    _, rewire = CellMaskNiche.local_constrained_rewire(
        xy, graph, state, area, distance_bins_um=(10., 16., 22., 32., 45.), decay_length_um=24.,
        compartment=torch.as_tensor(xy[:, 0] > 90., dtype=torch.long, device=device), seed=SEED)
    return dict(same_tile_optical_L2=differences, fragmentation_max_error=fragmentation,
                weighted_nuisance_orthogonality=orthogonality, **rewire,
                passed=min(differences.values()) > 0 and fragmentation <= 1e-10 and orthogonality <= 1e-10
                and rewire["rewire_changed_fraction"] >= .30 and rewire["degree_l1_drift"] == 0)


def render(result):
    lines = ["# Paradigm v3.0 microcheck", "", f"Status **{result['status']}**",
             f"Elapsed **{result['elapsed_seconds']:.2f} s**", "",
             "## Assumptions & Choices", "", "| Choice | Setting |", "| --- | --- |"]
    lines += [f"| {name} | {choice} |" for name, choice in ASSUMPTIONS.items()]
    for device, checks in result["devices"].items():
        lines.extend(("", f"## {device}", ""))
        for check, metrics in checks.items():
            label = "PASS" if metrics["passed"] else "FAIL"
            lines.extend((f"### {check} ({label})", ""))
            if "scores" in metrics:
                rows = metrics["scores"]
                keys = list(rows[0])
                lines.extend(("| " + " | ".join(keys) + " |",
                              "| " + " | ".join(["---"] * len(keys)) + " |"))
                for row in rows:
                    values = [f"{x:.12g}" if isinstance(x, float) else str(x) for x in row.values()]
                    lines.append("| " + " | ".join(values) + " |")
                lines.append("")
            for key, value in metrics.items():
                if key in ("scores", "passed", "slides", "per_gene_MSE"):
                    continue
                lines.append(f"- **{key}** {value:.12g}" if isinstance(value, float) else f"- **{key}** {value}")
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("all", "cpu", "cuda"), default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/paradigm_v3_local_microcheck")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    torch.set_num_threads(2)
    use_cuda = torch.cuda.is_available()
    if args.device == "cuda" and not use_cuda:
        raise RuntimeError("CUDA requested but unavailable")
    devices = ["cpu", "cuda"] if args.device == "all" and use_cuda else (
        ["cpu"] if args.device == "all" else [args.device])
    runner = server_helpers()
    real = prepare_stnet(runner)
    result = {"seed": SEED, "cuda_available": use_cuda, "devices": {}}
    for name in devices:
        device = torch.device(name)
        checks = {}
        for check, execute in (
            ("Multi-level conservation and cross-parent apertures", lambda: conservation(device)),
            ("Native orientation and domain reversal", lambda: orientation(device)),
            ("Two-stage E3 conditional router", lambda: gene_router(device, runner)),
            ("Real STNet protected level and physical bands", lambda: spot_level(device, runner, *real)),
            ("Same-tile cells and dense local rewire", lambda: cells(device)),
        ):
            print(f"{name}: {check}", flush=True)
            try:
                checks[check] = execute()
            except (AssertionError, ValueError, RuntimeError) as exc:
                checks[check] = {"passed": False, "failure": f"{type(exc).__name__}: {exc}"}
        result["devices"][name] = checks
        if device.type == "cuda":
            torch.cuda.empty_cache()
    total = sum(len(group) for group in result["devices"].values())
    passed = sum(check["passed"] for group in result["devices"].values() for check in group.values())
    result.update(status="PASS" if passed == total else "FAIL",
                  passed=passed, checks=total, elapsed_seconds=time.perf_counter() - start)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runner.save_json(args.output_dir / "microcheck.json", result)
    (args.output_dir / "MICROCHECK_REPORT.md").write_text(render(result), encoding="utf-8")
    print(f"{passed}/{total} checks passed in {result['elapsed_seconds']:.2f}s", flush=True)
    return int(passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
