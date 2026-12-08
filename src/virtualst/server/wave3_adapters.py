"""Use the Wave 1 spot folds and cell masks with matched external heads."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from ..baselines.sota_2026_adapters import (
    BLEEPStyleSpotRetriever,
    DeepSpot2CellStyleHead,
    DeepSpotStyleSpotHead,
    GHISTStyleCellHead,
    HisToGeneStyleSpotHead,
    TRIPLEXStyleSpotHead,
    log_mse_cosine,
)
from ..eval import v4_metrics

STAGE = "external_sota_spot_and_cell"
SPOT = "Paradigm_v3.1_Spot"
CELL = "Paradigm_v3.1_CellNiche"
SPOT_HEADS = dict(TRIPLEXStyle=TRIPLEXStyleSpotHead, DeepSpotStyle=DeepSpotStyleSpotHead,
                  BLEEPStyle=BLEEPStyleSpotRetriever, HisToGeneStyle=HisToGeneStyleSpotHead)
CELL_HEADS = dict(GHISTStyle=GHISTStyleCellHead, DeepSpot2CellStyle=DeepSpot2CellStyleHead)
SPOT_METRICS = ("total_mse", "bias_mse", "within_mse", "HVG50_PCC", "HVG250_PCC",
                "Graph_SSIM", "Signed_EdgeR", "ARI", "NMI")
ASSUMPTIONS = {
    "External head scope": "The published model mechanisms are adapted to the matched DualFM caches. "
                           "Each head is trained on this benchmark's source assay and frozen split.",
    "Spot inputs": "Wave 1 STNet donor folds, frozen panel and native log1p CP10k. The neural heads use "
                   "16 fixed Gaussian projections per FM channel vector, preserving each FOV, flip and token pool. "
                   "Use 8 nearest spots, mean optical slide context, and centered dimensionless coordinates. "
                   "Train 12 epochs with equal donor weight, AdamW .003 and .01 decay.",
    "Cell inputs": "Use registered H&E masks and the Wave 1 panel and source-donor split. Cap H&E "
                   "selection at 12,000 cells before assay linkage. Use 12 nearest cells within 70 um, "
                   "log1p raw counts, AdamW at .003 for 12 epochs, and .1 GHIST morphology loss weight.",
    "Statistical units": "Average spot sections within donor and cohort, then pair donor means for "
                         "two-sided Wilcoxon tests. Cell summaries describe the independent lung target.",
}


def neighbors(xy, device, k, radius=np.inf):
    dist, ix = cKDTree(xy).query(xy, k=min(k + 1, len(xy)))
    dist, ix = dist[:, 1:], ix[:, 1:]
    return (torch.as_tensor(ix, device=device, dtype=torch.long),
            torch.as_tensor(dist > radius, device=device))


def spot_packet(slide, values, projections, device):
    width = projections[0].size(0)
    projected = []
    for rows in values.split(128):
        m, p = rows.to(device=device, dtype=torch.float32).split((18 * width, 18 * projections[1].size(0)), 1)
        fields = [(view.reshape(len(rows), 3, 3, 2, -1) @ project).transpose(1, 2).flatten(2)
                  for view, project in zip((m, p), projections)]
        projected.append(torch.cat(fields, dim=-1))
    views = torch.cat(projected)
    xy = np.asarray(slide.physical, dtype=np.float32)
    index, padding = neighbors(xy, device, 8)
    return dict(views=views, xy=torch.as_tensor(xy, device=device, dtype=torch.float32),
                index=index, padding=padding)


def spot_forward(arm, model, fields):
    scales = fields["views"]
    center = scales[:, 0].contiguous()
    if arm == "HisToGeneStyle":
        return model(center, fields["xy"])
    if arm == "BLEEPStyle":
        return model(scales.flatten(1))
    if arm == "TRIPLEXStyle":
        return model(center, fields["xy"], neighbors=fields["index"])
    return model(center, fields["xy"], neighbors=fields["index"], scales=scales)


def make_spot_heads(fields, genes, hidden):
    width = fields["views"].size(-1)
    return {arm: kind(width * 3 if arm == "BLEEPStyle" else width, genes, hidden=hidden)
            for arm, kind in SPOT_HEADS.items()}


def fit_spots(wave, v2, args, device, worker, directory, partition, fit, query, optical, y, optical_readouts):
    waves = np.random.default_rng(args.seed)
    # Read layout metadata from the same frozen cache used by Wave 1.
    slide = fit[0]
    cache = args.work_root / "dualfm_multiscale/features" / slide.cohort / slide.name
    widths = [np.load(cache / f"{model}.npy", mmap_mode="r").shape[-1] for model in ("midnight", "phikon")]
    projections = [torch.as_tensor(waves.standard_normal((n, 16)) / np.sqrt(n),
                                   device=device, dtype=torch.float32) for n in widths]
    source = {s.name: spot_packet(s, optical[s.name][0], projections, device) for s in fit}
    hidden = 16 if args.smoke_synthetic else 128
    genes = y[slide.name].size(-1)
    torch.manual_seed(args.seed)
    models = make_spot_heads(source[slide.name], genes, hidden)
    weights = np.asarray(v2.slide_weights(fit))
    epochs = 1 if args.smoke_synthetic else 12
    for arm, model in models.items():
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        rng = np.random.default_rng(args.seed)
        for _ in range(epochs):
            for i in rng.permutation(len(fit)):
                name = fit[i].name
                features, target = source[name], y[name].float()
                optimizer.zero_grad(set_to_none=True)
                if arm == "BLEEPStyle":
                    take = rng.choice(len(target), min(len(target), 256), replace=False)
                    loss = model.contrastive_loss(features["views"][take].flatten(1), target[take])
                else:
                    prediction = spot_forward(arm, model, features)
                    loss = log_mse_cosine(prediction, target) if arm == "TRIPLEXStyle" else F.mse_loss(prediction, target)
                (loss * (len(fit) * weights[i])).backward()
                optimizer.step()
        if arm == "BLEEPStyle":
            model.set_reference(torch.cat([y[s.name].float() for s in fit]))
    state = {arm: model.eval().cpu().state_dict() for arm, model in models.items()}
    optical_query = {s.name: {**spot_packet(s, optical[s.name][0], projections, device),
                              "protected": optical_readouts(s)} for s in query}
    packet = dict(kind="spot", hidden=hidden, genes=genes, models=state, query=optical_query)
    return predict_via_worker(wave, worker, directory, packet)


def cell_packet(xy, optical, intrinsic):
    local = intrinsic.float()
    device = local.device
    index, padding = neighbors(xy, device, 12, 70.)
    dst = torch.arange(len(local), device=device)[:, None].expand_as(index)
    keep = ~padding
    edge_index = torch.stack((index[keep], dst[keep]), dim=0)
    # Wave 1 token pools store both modalities, each split into nucleus and ring.
    nested = optical[:, :256].float().reshape(len(optical), 2, 2, 64).transpose(1, 2).flatten(2)
    return dict(local=local, scales=nested, edge_index=edge_index)


def make_cell_heads(fields, genes, hidden):
    width = fields["scales"].size(-1)
    return {arm: kind(width, genes, hidden=hidden) for arm, kind in CELL_HEADS.items()}


def cell_forward(arm, model, fields, rows=None, target=None):
    intrinsic = fields["scales"].mean(1)
    edge_index = fields["edge_index"]
    if arm == "GHISTStyle":
        if target is not None:
            feat = model.encode(intrinsic, edge_index)
            expr_mse = F.mse_loss(model.expression(feat[rows]).float(), target.float())
            morph_mse = F.mse_loss(model.morphology(feat[rows]).float(), intrinsic[rows].detach().float())
            return expr_mse + .1 * morph_mse
        pred = model(intrinsic, edge_index)
        return pred if rows is None else pred[rows]
    pred = model(intrinsic, edge_index)
    if target is not None:
        return F.mse_loss(pred[rows].float(), target.float())
    return pred if rows is None else pred[rows]


def fit_cells(wave, args, device, worker, directory, xy, optical, x, target, known, intrinsic, niche, scale):
    fields = cell_packet(xy, optical, x)
    hidden = 16 if args.smoke_synthetic else 128
    torch.manual_seed(args.seed)
    models = make_cell_heads(fields, target.size(-1), hidden)
    known_idx = torch.as_tensor(np.flatnonzero(known), device=device, dtype=torch.long)
    target_known = target[known_idx].float()
    for arm, model in models.items():
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        epochs = 1 if args.smoke_synthetic else 40
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = cell_forward(arm, model, fields, known_idx, target_known)
            loss.backward()
            optimizer.step()
    state = {arm: model.eval().cpu().state_dict() for arm, model in models.items()}

    def infer(xy, optical, x, exposures):
        query = {**cell_packet(xy, optical, x), "local": x, "exposures": exposures}
        packet = dict(kind="cell", query=query, models=state, genes=target.size(-1), hidden=hidden,
                      intrinsic=intrinsic, niche=niche, scale=scale)
        predictions = predict_via_worker(wave, worker, directory, packet)
        return {arm: torch.from_numpy(pred) for arm, pred in predictions.items()}

    return infer


def predict_via_worker(wave, worker, directory, packet):
    with TemporaryDirectory(prefix=f"{packet['kind']}-", dir=directory) as folder:
        path = Path(folder)
        worker(STAGE, packet, path)
        index = wave.load_json(path / "index.json")
        if packet["kind"] == "cell":
            return {arm: np.load(path / file, allow_pickle=False) for arm, file in index.items()}
        return {name: {arm: np.load(path / file, allow_pickle=False) for arm, file in row.items()}
                for name, row in index.items()}


def predict(wave, packet, output):
    query = packet["query"]
    spot = packet["kind"] == "spot"
    if spot:
        models = make_spot_heads(next(iter(query.values())), packet["genes"], packet["hidden"])
        device = next(iter(query.values()))["views"].device
    else:
        models = make_cell_heads(query, packet["genes"], packet["hidden"])
        device = query["scales"].device
    for arm, model in models.items():
        model.to(device).load_state_dict(packet["models"][arm])
        model.eval()

    def save(predictions, prefix):
        index = {}
        for i, (arm, values) in enumerate(predictions.items()):
            file = f"{prefix}_{i}.npy"
            np.save(output / file, values.cpu().numpy(), allow_pickle=False)
            index[arm] = file
        return index

    if spot:
        output_index = {}
        for i, (name, fields) in enumerate(query.items()):
            level, ridge, bands = fields["protected"]
            protected = wave.ProtectedSpotLevel()
            values = {"DualFM_Ridge": protected.predict(level, ridge[None]),
                      "ProtectedSpotLevel": protected.predict(level, bands)}
            values.update({arm: spot_forward(arm, model, fields) for arm, model in models.items()})
            output_index[name] = save(values, i)
    else:
        base = wave.ridge_predict(packet["intrinsic"], query["local"])
        exposures = query["exposures"]
        values = dict(zip(wave.CELL_ARMS, (base, *(base + wave.ridge_predict(
            packet["niche"], exposure / packet["scale"]) for exposure in exposures))))
        values.update({arm: cell_forward(arm, model, query, slice(None)) for arm, model in models.items()})
        output_index = save(values, "cell")
    wave.save_json(output / "index.json", output_index)


def cell_scores(prediction, truth, xy):
    graph = cKDTree(xy).query(xy, k=min(7, len(xy)))[1][:, 1:]
    weights = v4_metrics.physical_edges(graph, np.ones((len(xy), 1)))
    result, _ = v4_metrics.slide_metrics(prediction, truth, weights, truth.mean(0),
                                         np.maximum(np.ptp(truth, axis=0), 1e-3),
                                         np.ones(truth.shape[1], dtype=bool))
    informative = np.ptp(truth, axis=1) > 0
    pcc = v4_metrics.corr(prediction.T, truth.T)[informative]
    return dict(Cell_PCC=float(pcc.mean()) if len(pcc) else None, Graph_SSIM=result["graph_ssim"])


def paired_donors(rows, signed_rank):
    from collections import defaultdict

    donors = defaultdict(list)
    for row in rows:
        donors[row["cohort"], row["donor"], row["arm"]].append(row)
    paired = []
    for cohort in sorted({key[0] for key in donors}):
        patients = sorted({key[1] for key in donors if key[0] == cohort})
        for arm in ("DualFM_Ridge", *SPOT_HEADS):
            for metric in SPOT_METRICS:
                values = [np.asarray([np.mean([row[metric] for row in donors[cohort, donor, method]])
                                      for donor in patients]) for method in (SPOT, arm)]
                p, count = signed_rank(*values)
                paired.append(dict(cohort=cohort, arm=arm, metric=metric, paired_donors=count, Wilcoxon_p=p,
                                   paradigm_mean=float(values[0].mean()), comparator_mean=float(values[1].mean())))
    return paired


def run(wave, v2, args, device, directory, worker):
    from copy import copy
    from functools import partial
    from scipy.stats import wilcoxon

    args = copy(args)
    args.max_cells = 200 if args.smoke_synthetic else 12000
    if args.smoke_synthetic:
        args.work_root = directory / "spot_cell_fixtures"
        args.boundary_dir = args.work_root / "pathology_boundaries"
        args.cell_mask_dir = args.work_root / "he_cell_masks"
        wave.make_smoke(args, v2)
    else:
        args.cell_mask_dir = args.cell_mask_dir or args.work_root / "job3/he_cell_masks"
        wave.real_inputs(args, (wave.STAGES[3],))
    args.inventory = args.work_root / "job3/highres/inventory.json"
    state = wave.spot_input(args, v2)
    spot, _, spot_details = wave.spot_stage(
        args, v2, state, device, extra_predictions=partial(fit_spots, wave, v2, args, device, worker, directory))
    for row in spot:
        if row["arm"] == "ProtectedSpotLevel":
            row["arm"] = SPOT
    cells, cell_details = wave.cell_stage(
        args, v2, device, fit_extras=partial(fit_cells, wave, args, device, worker, directory), cell_metrics=cell_scores)
    cell_arms = dict(zip(wave.CELL_ARMS, ("IntrinsicOnly", CELL, None, "StratifiedPermuted")))
    cells = [dict(row, arm=cell_arms.get(row["arm"], row["arm"])) for row in cells
             if cell_arms.get(row["arm"], row["arm"]) is not None]

    def signed_rank(a, b):
        delta = (a - b)[np.isfinite(a) & np.isfinite(b)]
        p = float(wilcoxon(delta).pvalue) if len(delta) >= 2 and np.any(delta) else 1.
        return (p if len(delta) >= 2 else None), len(delta)

    paired = paired_donors(spot, signed_rank)
    tables = args.output_dir / "tables"
    wave.write_csv(tables / "external_sota_spot.csv", spot)
    wave.write_csv(tables / "external_sota_spot_donor_wilcoxon.csv", paired)
    wave.write_csv(tables / "external_sota_cell.csv", cells)
    return dict(rows=len(spot) + len(cells), spot_rows=len(spot), cell_rows=len(cells),
                unique_spot_slides=len({(r["cohort"], r["slide"]) for r in spot}),
                unique_spot_donors=len({r["donor"] for r in spot}), spot=spot_details, cell=cell_details)
