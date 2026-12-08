"""Source-only calibration and bounded scoring for Wave 3 E3."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch

from ..models.conditional_gene_router import ConditionalGeneRouter, ObservableSubspace

HYBRID = "Paradigm_v3.1_HybridRouter"
STAGE = "v31_highres_e3"
SCALES = (0., .25, .5, 1.)


def fit_hybrid(front, args, source, mode, phi, budget, counts, val, roles):
    wave = front.wave
    index = {g: i for i, g in enumerate(roles.seen)}
    train_phi = phi[~val]
    x = (train_phi - train_phi.mean(1, keepdim=True)).flatten(0, 1)
    train = counts[~val]

    def fit(anchors, y):
        desc = roles.descriptors[[index[g] for g in anchors]]
        logged = wave.tensor(np.log1p(y), phi.device)
        response = (logged - logged.mean(1, keepdim=True)).flatten(0, 1)
        optical = wave.ridge(x, response, .1)[1]
        prior = wave.ridge(desc, optical.mT, .1)[1]
        return front.fit_router(args, source, mode, train_phi, y, roles, anchors, prior=prior)

    inner = fit(roles.train, train[..., [index[g] for g in roles.train]])
    target = counts[val][..., [index[g] for g in roles.pseudo]]
    tables, idx = front.informative_tables(target, args.seed + 1, 512 if args.smoke_synthetic else 4096)
    if not len(tables):
        raise ValueError(f"{source}/{mode}: no pseudo-unseen anchor tables for hybrid calibration")
    choices = []
    for prior in SCALES:
        for residual in SCALES:
            inner.prior_scale.fill_(prior)
            inner.residual_scale.fill_(residual)
            log_share = front.routed_share(inner, phi[val], budget[val], 1., roles.pseudo).cpu().numpy()
            scores = front.fixed_margin_scores(log_share, tables, idx)
            pcc = front.mean_scores(front.scores_per_gene(np.exp(log_share), target))["Within_PCC"]
            choices.append(dict(prior_scale=prior, residual_scale=residual, Within_PCC=pcc, **scores))
    best = min(choices, key=lambda x: (x["Conditional_NLL"], -x["Within_PCC"],
                                      x["prior_scale"], x["residual_scale"]))
    final = fit(roles.seen, train)
    final.prior_scale.fill_(best["prior_scale"])
    final.residual_scale.fill_(best["residual_scale"])
    return final, best, choices


def router_from_state(state, device):
    extra = state["_extra_state"]
    subspace = ObservableSubspace(state["U"], extra["anchor_ids"], state["anchor_weights"],
                                  state["anchor_mean_raw"], extra["descriptor_metadata"])
    router = ConditionalGeneRouter(extra["gene_ids"], state["descriptor_bank"], subspace,
                                   hidden_dim=state["hypernetwork.0.weight"].size(0)).to(device)
    router.load_state_dict(state)
    return router.eval()


def state_cpu(model):
    return model.cpu().state_dict()


def pack(fitted, hybrid, mode):
    return dict(mode=mode, encoder=state_cpu(fitted.encoder), router=state_cpu(fitted.router),
                projection=fitted.projection.cpu(), alpha=state_cpu(fitted.alpha),
                linear=tuple(t.cpu() for t in fitted.linear), tau=fitted.tau, hybrid=state_cpu(hybrid))


def predict(front, args, optics, name, packet, output):
    wave = front.wave
    mode = packet["target_mode"]
    roles = front.GeneRoles(**packet["roles"])
    roles.strata_values = roles.strata_values.cpu().numpy()
    _, layout = wave.highres_groups(optics.store, mode)
    summary = front.summary_features(args, optics, mode, layout)
    for fit in packet["fits"]:
        source_mode = fit["mode"]
        device = optics.device
        encoder = front.AllocationHead(front.P1_ARMS[-1], packet["basis_genes"],
                                       source_mode, args.smoke_synthetic).to(device)
        encoder.load_state_dict(fit["encoder"])
        alpha = wave.e3_alpha(summary.size(-1), roles.descriptors.size(-1), len(roles.seen)).to(device)
        alpha.load_state_dict(fit["alpha"])
        calibrated = router_from_state(fit["router"], device)
        hybrid = router_from_state(fit["hybrid"], device)
        fitted = front.E3Fit(encoder.eval(), calibrated, fit["projection"], alpha.eval(),
                             fit["linear"], fit["tau"], [])
        folder = output / source_mode
        folder.mkdir()
        predictions, audit = front.e3_predictions(args, optics, name, layout, mode, fitted, roles,
                                                  packet["root"], summary, additional={HYBRID: (hybrid, 1.)},
                                                  destination=folder)
        for field in predictions.values():
            field.flush()
        wave.save_json(folder / "audit.json", audit)


def profile(counts, columns):
    depth = np.zeros(counts.shape[:-1], dtype=np.int64)
    nonzero = 0
    for start in range(0, len(columns), 16):
        block = counts[..., columns[start:start + 16]]
        depth += block.sum(-1)
        nonzero += np.count_nonzero(block)
    return dict(shape=[*depth.shape, len(columns)], zero_fraction=1 - nonzero / (depth.size * len(columns)),
                library_quantiles=np.quantile(depth, (0, .5, .95, .99, 1)).tolist())


def target_scores(front, args, device, directory, worker, source, roles, basis_genes, fits, root):
    wave = front.wave
    xenium = source == wave.XENIUM[0]
    mode = "xenium" if xenium else "fine"
    root = tuple(x.cpu() for x in front.transfer_root(roles, root))
    role_state = asdict(roles)
    role_state["descriptors"] = role_state["descriptors"].cpu()
    rows, genes, profiles = [], [], {}
    for name in (wave.XENIUM[1:] if xenium else wave.HD[1:]):
        output = directory / f"e3_{name}"
        packet = dict(kind="e3", target_mode=mode, root=root, roles=role_state, basis_genes=basis_genes,
                      fits=[fit[0] for fit in fits.values()])
        worker(STAGE, packet, output, name=name)
        optics = front.load_optics(args, name, torch.device("cpu"), STAGE)
        _, layout = wave.highres_groups(optics.store, mode)
        raw = front.open_assay(args, name, optics)
        counts, measured, _ = front.assay_counts(raw, optics.store, layout, mode, roles.held)
        del optics
        columns = np.flatnonzero(measured)
        profiles[name] = profile(counts, columns) if len(columns) else {"measured_held_genes": 0}
        for regime, (fit, selection) in fits.items():
            folder = output / regime
            arms = (*front.E3_ARMS, HYBRID)
            predictions = {arm: np.load(folder / f"{arm}.npy", mmap_mode="r", allow_pickle=False) for arm in arms}
            audit = wave.load_json(folder / "audit.json")
            scales = {key: selection[key] for key in ("prior_scale", "residual_scale")}
            r, g = front.score_e3(args, name, regime, counts, measured, roles, SimpleNamespace(tau=fit["tau"]),
                                  predictions, audit, arm_metadata={HYBRID: scales})
            rows.extend(r)
            genes.extend(g)
            del predictions
            for arm in arms:
                (folder / f"{arm}.npy").unlink()
        del counts
    return rows, genes, profiles
