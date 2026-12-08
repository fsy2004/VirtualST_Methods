"""Reuse Wave 2 registration, allocation, and scoring for the three Wave 3 high-res stages."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import wave3_e3 as e3
from . import wave3_superres as external

NATIVE = "v31_native8um"
FULL = "Paradigm_v3.1_Full"
AFFINE = "Paradigm_v3_Full"
DIRECT = "DirectSoftmax"
COMMON = (FULL, "PixNetStyleDenseHead", DIRECT, "Uniform_Split")
NATIVE_ARMS = (*COMMON, AFFINE, "Paradigm_v3_NoHalo")
EXTERNAL_ARMS = (*COMMON, *external.HEADS)


def allocation_head(front, arm, genes, mode, smoke):
    recipe = {FULL: AFFINE, DIRECT: "UnbalancedDirectSoftmax"}.get(arm, arm)
    halo_mode = "coarse_bias" if (arm == FULL and mode != "xenium") else "affine"
    return front.AllocationHead(recipe, genes, mode, smoke, halo_mode=halo_mode)


def fit_allocation(front, args, optics, name, mode, layout, val, counts, panel, arms, stage):
    models, tau = front.fit_allocation(args, optics, name, mode, layout, val, counts, panel, arms, stage,
                                       head_factory=partial(allocation_head, front),
                                       calibrated=(AFFINE, FULL))
    return {arm: e3.state_cpu(model) for arm, model in models.items()}, tau


def predict(front, args, device, name, packet, output):
    optics = front.load_optics(args, name, device, packet["kind"])
    if packet["kind"] == "e3":
        e3.predict(front, args, optics, name, packet, output)
        return
    wave = front.wave
    mode = packet["mode"]
    _, layout = wave.highres_groups(optics.store, mode)
    mass = front.mass_prediction(packet["root"], front.summary_features(args, optics, mode, layout).mean(1))
    audit = {}
    for arm in packet["arms"]:
        model = None
        if arm in packet["states"]:
            factory = external.HighResAdapter if arm in external.HEADS else allocation_head
            model = factory(front, arm, mass.size(1), packet["source_mode"], args.smoke_synthetic).to(device)
            model.load_state_dict(packet["states"][arm])
            model.eval()
        models = {arm: model} if model is not None else {}
        _, values, drift, relative = next(front.optical_predictions(
            args, optics, name, mode, layout, models, packet["tau"], mass, (arm,), packet["kind"]))
        np.save(output / f"{arm}.npy", values, allow_pickle=False)
        del values
        audit[arm] = dict(multilevel_conservation_error=drift, root_mass_relative_error=relative,
                          tau=packet["tau"].get(arm, 1.))
        if arm == "iStarStyle":
            raw = np.empty(tuple(mass.shape), dtype=np.float64)
            error = 0.
            for rows, windows in front.batches(args, optics, mode, layout):
                with wave.allocation_precision(device):
                    z, _ = model(optics, windows, mode)
                density = z.exp().flatten(1, 2)
                unscaled, projected = model.head.compare_mass(density, mass[rows])
                raw[rows] = unscaled.sum(1).cpu().numpy()
                error = max(error, float(((projected.sum(1) - mass[rows]).abs() / mass[rows].clamp_min(1.)).max()))
            np.save(output / "istar_raw.npy", raw, allow_pickle=False)
            audit[arm]["explicit_projection_relative_error"] = error
    wave.save_json(output / "mass_audit.json", audit)


def run_allocation(front, worker, same, output, name, mode, root, arms, stage):
    states, tau = same
    target_mode = "xenium" if mode == "xenium" else "fine"
    worker(stage, dict(kind=stage, states=states, tau=tau, arms=arms, source_mode=mode,
                       mode=target_mode, root=tuple(x.cpu() for x in root)), output, name=name)


def opened_predictions(front, directory, arms):
    audit = front.wave.load_json(directory / "mass_audit.json")
    for arm in arms:
        scores = audit[arm]
        yield (arm, np.load(directory / f"{arm}.npy", mmap_mode="r", allow_pickle=False),
               scores["multilevel_conservation_error"], scores["root_mass_relative_error"])


def native_scores(front, args, device, directory, worker, panel, fits, root, roi):
    wave = front.wave
    name = "oliveira_p2"
    predictions = {}
    for mode, fit in fits.items():
        path = directory / f"native_{mode}"
        run_allocation(front, worker, fit, path, name, mode, root, NATIVE_ARMS, NATIVE)
        predictions[mode] = opened_predictions(front, path, NATIVE_ARMS)
    details = front.superres_stage(args, device, panel, fits, root, predictions=predictions, full_arm=FULL)
    roi_panel, fit, roi_root = roi
    with TemporaryDirectory(prefix="roi-", dir=directory) as folder:
        path = Path(folder)
        run_allocation(front, worker, fit, path, name, "fine", roi_root, NATIVE_ARMS, NATIVE)
        sealed = list(opened_predictions(front, path, NATIVE_ARMS))
        rows = front.export_slide_rois(args, device, name, front.HD_MARKERS, roi_panel, None, None, None,
                                       "fine", sealed_predictions=sealed)
        del sealed
    wave.write_csv(args.output_dir / "fig_exports/fig_roi_summary.csv", rows)
    return dict(**details, roi_rows=len(rows), roi_archives=len({row["archive"] for row in rows}))


def fit_family(front, args, device, source, roles, selected):
    wave = front.wave
    xenium = source == wave.XENIUM[0]
    native = NATIVE in selected and not xenium
    compare = external.STAGE in selected
    routed = e3.STAGE in selected
    modes = ("xenium",) if xenium else ("coarse", "fine")
    stage = next(iter(sorted(selected)))
    optics = front.load_optics(args, source, device, stage)
    layouts, validation = front.source_layouts(optics, modes, args.smoke_synthetic)
    raw = front.open_assay(args, source, optics)
    panel = front.stage1_panel(roles)
    fits, router_fits, external_fits, profiles = {}, {}, {}, {}
    common_root = None
    route_root = None
    for mode, layout in layouts.items():
        val = validation[mode]
        counts, measured, _ = front.assay_counts(raw, optics.store, layout, mode, panel,
                                                 held=roles.held + roles.pseudo)
        if not measured.all():
            raise ValueError(f"{source}: frozen basis genes missing in source")
        if common_root is None and (native or compare):
            common_root = front.root_fit(args, optics, layout, val, counts, mode)
        arms = set(NATIVE_ARMS if native else ()) | set(COMMON if compare else ()) | ({AFFINE} if routed else set())
        all_arms = tuple(arm for arm in (*NATIVE_ARMS,) if arm in arms)
        states, tau = fit_allocation(front, args, optics, source, mode, layout, val, counts, panel, all_arms, stage)
        profiles[mode] = dict(train=front.diagnostics(counts[~val]), validation=front.diagnostics(counts[val]),
                              temperature=tau)
        if native:
            fits[mode] = states, tau
        if compare:
            ext = external.fit_external(front, args, optics, source, mode, layout, val, counts)
            external_fits[mode] = ({**{k: v for k, v in states.items() if k in COMMON}, **ext}, tau)
        if routed:
            y, available, _ = front.assay_counts(raw, optics.store, layout, mode, roles.seen, held=roles.held)
            if not available.all():
                raise ValueError(f"{source}: missing seen source anchor genes")
            if route_root is None:
                route_root = front.root_fit(args, optics, layout, val, y, mode)
            encoder = allocation_head(front, AFFINE, len(panel), mode, args.smoke_synthetic).to(device)
            encoder.load_state_dict(states[AFFINE])
            encoder.eval().requires_grad_(False)
            fitted = front.fit_e3(args, optics, source, mode, layout, val, y, roles, encoder)
            h, budget = front.encoded_design(args, optics, layout, mode, encoder)
            hybrid, best, choices = e3.fit_hybrid(front, args, source, mode, h @ fitted.projection,
                                                   budget, y, val, roles)
            router_fits[mode] = e3.pack(fitted, hybrid, mode), best
            profiles[mode].update(anchor_train=front.diagnostics(y[~val]), anchor_validation=front.diagnostics(y[val]),
                                  calibrated_router=fitted.calibration, hybrid_selection=best, hybrid_grid=choices)
            del y, h, budget, fitted, hybrid
    roi = None
    if native:
        symbols = front.HD_MARKERS
        roi_panel = tuple(args.crosswalk[g] for g in symbols)
        layout, val = layouts["fine"], validation["fine"]
        y, measured, _ = front.assay_counts(raw, optics.store, layout, "fine", roi_panel)
        if not measured.all():
            raise ValueError("Missing prespecified source markers for the native 8 um ROI")
        fit = fit_allocation(front, args, optics, source, "fine", layout, val, y, roi_panel, NATIVE_ARMS, NATIVE)
        roi = roi_panel, fit, front.root_fit(args, optics, layout, val, y, "fine")
    return panel, fits, external_fits, common_root, router_fits, route_root, roi, profiles


def run(front, args, device, directory, worker, selected):
    wave = front.wave
    details, source_profiles, external_profiles, e3_profiles = {}, {}, {}, {}
    ext_rows, ext_genes, e3_rows, e3_genes = [], [], [], []
    sources = (wave.HD[0], wave.XENIUM[0]) if selected & {e3.STAGE, external.STAGE} else (wave.HD[0],)
    roles_by_source = {source: front.plan_genes(args, source, device) for source in sources}
    for source, roles in roles_by_source.items():
        panel, native, ext, root, routed, route_root, roi, diagnostics = fit_family(
            front, args, device, source, roles, selected)
        source_profiles[source] = dict(roles=roles.receipt(panel), regimes=diagnostics)
        if native:
            details[NATIVE] = native_scores(front, args, device, directory, worker, panel, native, root, roi)
        if ext:
            targets = wave.XENIUM[1:] if source == wave.XENIUM[0] else wave.HD[1:]
            for name in targets:
                opt = front.load_optics(args, name, torch.device("cpu"), external.STAGE)
                for mode, fit in ext.items():
                    with TemporaryDirectory(prefix="external-", dir=directory) as folder:
                        path = Path(folder)
                        run_allocation(front, worker, fit, path, name, mode, root, EXTERNAL_ARMS, external.STAGE)
                        rows, genes, profile = external.score(front, args, opt, name, source, mode, panel, path,
                                                              EXTERNAL_ARMS, FULL)
                    ext_rows.extend(rows)
                    ext_genes.extend(genes)
                    external_profiles[name] = profile
        if routed:
            rows, genes, profiles = e3.target_scores(front, args, device, directory, worker, source, roles,
                                                    len(panel), routed, route_root)
            e3_rows.extend(rows)
            e3_genes.extend(genes)
            e3_profiles.update(profiles)
    tables = args.output_dir / "tables"
    for stage, rows, genes, profiles in ((external.STAGE, ext_rows, ext_genes, external_profiles),
                                         (e3.STAGE, e3_rows, e3_genes, e3_profiles)):
        if rows:
            wave.write_csv(tables / f"{stage}.csv", rows)
            if genes:
                wave.write_csv(tables / f"{stage}_per_gene.csv", genes)
            details[stage] = dict(rows=len(rows), target_counts=profiles)
    if e3_rows:
        macro = front.donor_macro_e3(e3_rows)
        if macro:
            wave.write_csv(tables / f"{e3.STAGE}_donor_macro.csv", macro)
    for result in details.values():
        result["source_diagnostics"] = source_profiles
    return details
