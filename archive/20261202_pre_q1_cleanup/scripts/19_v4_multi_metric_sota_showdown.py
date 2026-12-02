"""Run Round 1 on full STNet and donor-disjoint HER2ST with local CUDA."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import re
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from virtualst.baselines.v4_ridge import fit_ridge, patient_mean
from virtualst.data.loaders import distribution, read_json
from virtualst.data.v3_inputs import load_step1_cohorts
from virtualst.data.v4_inputs import (
    assay_truth, fit_pca, geometry_inputs, hvg_moments, native_targets, pca_moments,
    pool_frozen, rank_hvg, slide_graph, spatial_inputs, symbol_map,
)
from virtualst.eval.v4_metrics import slide_metrics
from virtualst.eval.v4_report import write_report
from virtualst.losses.v4_multi_metric import fit_molecular_split
from virtualst.models.v4_sota_arch import build_context, build_ridge_design, fit_prototypes
from virtualst.models.v4_training import (
    A, B, B0, B1, B2, B3, C, ENS, patient_groups, patient_splits, predict, ridge_oof, train_neural,
)

DEVICE = 'cuda'
SEED = 42


def score(slides, prediction, panel, mean, ranges, graphs, symbols):
    records = []
    for slide in slides:
        truth, available = assay_truth(slide, panel, symbols)
        top50 = np.flatnonzero(available) < 50
        scores, per_gene = {}, {}
        for arm, outputs in prediction.items():
            estimate = outputs[slide.name].cpu().numpy()[:, available]
            scores[arm], per_gene[arm] = slide_metrics(
                estimate, truth, graphs[slide.name], mean[available], ranges[available], top50)
        records.append(dict(slide=slide.name, patient=slide.patient, spots=len(truth),
                            assayed_hvgs=np.flatnonzero(available).tolist(),
                            zero_fraction=float((truth == 0).mean()),
                            library=distribution(slide.library), scores=scores, per_gene=per_gene))
    return records


def run_fold(label, train, val, held, inputs, seed, epochs, fixed=None):
    start = perf_counter()
    pooled, pca_stats, hvg_stats, geometry, graphs, symbols = inputs
    groups = [sorted(patient_groups(part)) for part in (train, val, held)]
    print(f'{label} | fit / validation / held donors {list(map(len, groups))}', flush=True)
    panel = rank_hvg(train, hvg_stats, DEVICE)
    spatial = spatial_inputs(train + val + held, pooled, fit_pca(pca_stats, groups[0]), geometry)
    archetypes = fit_prototypes(train, spatial)
    contexts = {name: build_context(x, archetypes) for name, x in spatial.items()}
    design = {name: build_ridge_design(x) for name, x in contexts.items()}
    targets = native_targets(train, panel, DEVICE)
    val_truth = native_targets(val, panel, DEVICE, training=False)
    ridge_targets = targets | val_truth
    mean = patient_mean(train, targets)
    raw = torch.cat([v[0] for v in targets.values()])
    ranges = torch.diff(torch.quantile(raw, raw.new_tensor((.01, .99)), dim=0), dim=0)[0].clamp_min(1)
    del raw
    ridge, regularization = fit_ridge(design, ridge_targets, train, val, fixed['ridge'] if fixed else None)
    prediction = {B0: {s.name: ridge(design[s.name]) for s in held}}
    anchor, ancestry = ridge_oof(train, val, ridge_targets, pooled, pca_stats, geometry, seed)
    anchor.update({s.name: ridge(design[s.name]) for s in val})
    molecule = fit_molecular_split(train, targets, spatial, graphs, seed)
    edges = {s.name: torch.as_tensor(graphs[s.name].edges, device=DEVICE) for s in train}
    boundary = {s.name: torch.as_tensor(graphs[s.name].boundary, device=DEVICE) for s in val}
    del design, spatial, ridge_targets
    selected = {}
    print(f'  Ridge {regularization} | Beta prior {molecule.concentration:g} | setup {perf_counter() - start:.1f}s',
          flush=True)
    for arm in (B1, B2, B3, A, B, C):
        if arm == C:
            arch = fixed['C_arch'] if fixed else min((A, B), key=lambda x: selected[x]['validation_risk'])
        else:
            arch = arm
        arm_seed = seed + (B1, B2, B3, A, B).index(arch)
        arm_start = perf_counter()
        model, chosen = train_neural(
            arch, contexts, train, val, targets, val_truth, anchor, molecule, mean, edges, boundary,
            arm_seed, fixed[arm]['epoch'] if fixed else epochs,
            soft=arm == C, fixed_alpha=fixed[arm]['alpha'] if fixed else None)
        prediction[arm] = predict(model, contexts, held, chosen['alpha'], prediction[B0])
        selected[arm] = chosen
        del model
        print(f"  {arm} | best epoch {chosen['epoch']}/{chosen['epochs_run']} | "
              f"alpha {chosen['alpha']} | {perf_counter() - arm_start:.1f}s", flush=True)
    prediction[ENS] = {s.name: (prediction[A][s.name] + prediction[B][s.name]) * .5 for s in held}
    records = score(held, prediction, panel, mean.cpu().numpy(), ranges.cpu().numpy(), graphs, symbols)
    return dict(label=label, seed=seed, fit=groups[0], validation=groups[1], held=groups[2], panel=panel,
                train_mean=mean.cpu().tolist(), dynamic_range=ranges.cpu().tolist(), ridge=regularization,
                anchor_folds=ancestry, concentration=molecule.concentration,
                edge_reliability=molecule.edge_reliability.cpu().tolist(), chosen=selected, slides=records,
                seconds=perf_counter() - start)


def transfer_config(folds):
    middle = lambda values: sorted(values)[len(values) // 2]
    fixed = {'ridge': [middle([fold['ridge'][i] for fold in folds]) for i in range(2)]}
    for arm in (B1, B2, B3, A, B, C):
        records = [fold['chosen'][arm] for fold in folds]
        fixed[arm] = dict(epoch=middle([r['epoch'] for r in records]),
                          alpha=middle([r['alpha'] for r in records]) if arm in (A, B, C) else None)
    fixed['C_arch'] = Counter(fold['chosen'][C]['architecture'] for fold in folds).most_common(1)[0][0]
    return fixed


def prepare(cache):
    sets = read_json(ROOT / 'DATA_MANIFEST.json')['datasets']
    stnet, her = load_step1_cohorts(ROOT, sets)
    raw_donors = {m.group(0) for p in (ROOT / sets['STNet']['raw_dir']).glob('HE_*.jpg')
                  if (m := re.search(r'\d{4,}', p.name))}
    st_donors = {s.patient.removeprefix('BC') for s in stnet} | raw_donors
    if (len(stnet), len(patient_groups(stnet)), sum(len(s.xy) for s in stnet)) != (67, 23, 30_187):
        raise ValueError('STNet does not match the specified full cohort')
    if len(patient_groups(her)) != 4 or st_donors.intersection(patient_groups(her)):
        raise ValueError('HER2ST A1-D1 does not match four donor-disjoint sections')
    if cache is None:
        pooled = {}
        for name, slides, stem in (('STNet', stnet, 'stnet'), ('HER2ST', her, 'her2st')):
            source = (ROOT / sets[name]['kaiko_embeddings_dir']).parent / f'{stem}_kaiko_patch_moments.npz'
            pooled.update(pool_frozen(slides, source, DEVICE))
    else:
        with np.load(cache, allow_pickle=False) as file:
            pooled = {s.name: file[s.name] for s in stnet + her}
    # The assay location registry defines the five unused HER2ST embedding rows.
    # Cropping to registered coordinates is shared across all arms before inference.
    for index, slide in enumerate(her):
        mask = slide.paired
        pooled[slide.name] = pooled[slide.name][mask]
        her[index] = replace(slide, xy=slide.xy[mask], embeddings=slide.embeddings[mask],
                             spot_ids=slide.spot_ids[mask], paired=np.ones(mask.sum(), dtype=bool))
    slides = stnet + her
    pca_stats = pca_moments(stnet, pooled, DEVICE)
    hvg_stats = {s.name: hvg_moments(s) for s in stnet}
    geometry = geometry_inputs(slides, DEVICE)
    graphs = {s.name: slide_graph(s) for s in slides}
    symbols = symbol_map(ROOT / sets['molecular_reference']['geo_gse96583_batch2'])
    return stnet, her, (pooled, pca_stats, hvg_stats, geometry, graphs, symbols)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region-cache', type=Path, help='Existing run-local pooled Kaiko regions')
    parser.add_argument('--epochs', type=int, default=12, help='Common neural epoch cap')
    args = parser.parse_args()
    start = perf_counter()
    gpu = torch.cuda.get_device_name()
    if 'RTX 4060' not in gpu or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f'Round 1 requires the local RTX 4060 with BF16, found {gpu}')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    print(f'{gpu} | STNet all 67 sections | HER2ST A1-D1 | {args.epochs} neural epochs max', flush=True)
    stnet, her, inputs = prepare(args.region_cache)
    print(f'Inputs ready in {perf_counter() - start:.1f}s', flush=True)
    folds = []
    for i, (train, validation, held) in enumerate(patient_splits(stnet, SEED), 1):
        folds.append(run_fold(f'STNet fold {i}', train, validation, held, inputs,
                              100 * SEED + i, args.epochs))
    transfer = run_fold('HER2ST zero-shot', stnet, [], her, inputs, 100 * SEED + 6, args.epochs,
                        transfer_config(folds))
    cohorts = {s.name: dict(patient=s.patient, count_shape=list(s.counts.shape),
                            raw_zero_fraction=float(1 - np.count_nonzero(s.counts) / s.counts.size),
                            raw_count_max=int(s.counts.max()), library=distribution(s.library),
                            image=s.audit.get('image')) for s in stnet + her}
    write_report(ROOT / 'results', folds, transfer, cohorts, SEED,
                 dict(device=gpu, cuda=torch.version.cuda, pytorch=torch.__version__,
                      neural_epoch_cap=args.epochs, wall_seconds=perf_counter() - start,
                      used_prep_cache=args.region_cache is not None))
    print(f'Wrote Round 1 reports after {(perf_counter() - start) / 60:.2f} minutes', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        main()
