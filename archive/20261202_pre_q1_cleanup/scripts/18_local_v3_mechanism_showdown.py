"""Run the five-arm VirtualST V3 Step 1 experiment on the local CUDA GPU."""
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from virtualst.baselines.models import design, grouped_folds, neighbors
from virtualst.baselines.v3_fit import (
    LOSSES, PLAIN_EB, RIDGE, V3_EB, by_patient, fit_neural, fit_ridge, mist_model,
    model_output, readouts,
)
from virtualst.data.loaders import distribution, read_json, require
from virtualst.data.v3_inputs import (
    fold_pca, frozen_moments, gse96583_profiles, load_step1_cohorts, logcpm, panel_counts, rank_panel,
)
from virtualst.eval.v3_showdown import fixed_edges, slide_metrics
from virtualst.eval.v3_report import write_report
from virtualst.models.v3_spatial_alloc import EmpiricalBayesLogCPMCalibrator, e3_krr_readout

SEED = 42
DEVICE = 'cuda'


def split_patients(stnet):
    for fold, (development, held) in enumerate(grouped_folds([s.patient for s in stnet], 5, SEED), 1):
        val = set(np.random.default_rng(SEED + fold).choice(development, 3, replace=False))
        yield ([s for s in stnet if s.patient in development and s.patient not in val],
               [s for s in stnet if s.patient in val], [s for s in stnet if s.patient in held])


def training_targets(slides, seen):
    counts, targets, depths = {}, {}, {}
    for slide in slides:
        counts[slide.name], available = panel_counts(slide, seen)
        require(available.all(), f'{slide.name}: model selection needs the full seen training panel')
        depth = counts[slide.name].sum(1, dtype=np.int64)
        targets[slide.name] = torch.as_tensor(logcpm(counts[slide.name], depth), device=DEVICE,
                                             dtype=torch.float32)
        depths[slide.name] = depth
    counts = {s: torch.as_tensor(c, device=DEVICE, dtype=torch.long) for s, c in counts.items()}
    return counts, targets, depths


def score_query(query, predictions, seen, unseen, graphs, krr, symbols, depth_cut):
    records = []
    for slide in query:
        crosswalk = symbols if slide.paired is not None else None
        c, available = panel_counts(slide, seen, crosswalk)
        u, unseen_available = panel_counts(slide, unseen, crosswalk)
        library = c.sum(1, dtype=np.int64)
        depth = float(np.median(library))
        quartile = 1 + int(np.searchsorted(depth_cut, depth, side='right'))
        paired = np.ones(len(slide.xy), dtype=bool) if slide.paired is None else slide.paired
        truth, unseen_truth = logcpm(c, library), logcpm(u, library)
        scores = {arm: slide_metrics(pred, truth, available, unseen_truth, unseen_available,
                                     krr, graphs[slide.name], paired, quartile)
                  for arm, pred in predictions[slide.name].items()}
        records.append(dict(slide=slide.name, patient=slide.patient, spots=len(truth),
                            seen_assayed=int(available.sum()), unseen_assayed=int(unseen_available.sum()),
                            seen_zero_fraction=float(1 - np.count_nonzero(c) / c.size),
                            seen_count_max=int(c.max()), seen_library=distribution(library),
                            zero_seen_library_spots=int((library == 0).sum()),
                            slide_depth_quartile=f'Q{quartile}', scores=scores))
    return records


def run_fit(label, train, val, query, features, near, graphs, totals, reference, symbols,
            seed, fixed=None):
    print(f'{label} | train/val/test patients = {len(by_patient(train))}/'
          f'{len(by_patient(val))}/{len(by_patient(query))}', flush=True)
    train_groups, val_groups = by_patient(train), by_patient(val)
    for slide in train:
        if slide.name not in totals:
            summed = slide.counts.sum(axis=0, dtype=np.int64)
            totals[slide.name] = Counter(dict(zip(slide.genes, map(int, summed))))
    ranking = rank_panel(train, totals)
    seen = ranking[:200]
    unseen = [g for g in ranking[200:] if g in reference][:200]
    require(len(seen) == len(unseen) == 200, 'Insufficient training-ranked seen or reference unseen genes')
    zero = np.zeros_like(next(iter(reference.values())))
    z_seen = np.stack([reference.get(g, zero) for g in seen])
    z_unseen = np.stack([reference[g] for g in unseen])
    krr = e3_krr_readout(np.eye(len(seen)), z_seen @ z_seen.T, z_seen @ z_unseen.T)

    reduced = fold_pca(features, train, val + query, DEVICE)
    neural = {s: (torch.as_tensor(x, device=DEVICE), torch.as_tensor(near[s], device=DEVICE))
              for s, x in reduced.items()}
    ridge = {s: torch.as_tensor(design(x, None, 'ridge_context', nn=near[s]), device=DEVICE)
             for s, x in reduced.items()}
    counts, targets, depths = training_targets(train + val, seen)
    train_depth = {p: np.concatenate([depths[n] for n in names]) for p, names in train_groups.items()}
    depth_cut = np.quantile([np.median(depths[s.name]) for s in train], [.25, .5, .75])
    calibrator = EmpiricalBayesLogCPMCalibrator(train_depth).to(DEVICE)
    print(f'  Prepared H&E and training-only EB depths {calibrator.depths.tolist()}', flush=True)
    predict_ridge, ridge_fit = fit_ridge(ridge, train_groups, val_groups, targets,
                                       fixed_alpha=fixed[RIDGE] if fixed else None)
    selected = {RIDGE: ridge_fit}
    with torch.inference_mode():
        predictions = {s.name: {RIDGE: predict_ridge(ridge[s.name]).cpu().numpy()} for s in query}
    del ridge, predict_ridge
    for arm in LOSSES:
        model = mist_model(320, len(seen), seed)
        selected[arm] = fit_neural(arm, model, neural, train_groups, val_groups, targets,
                                   counts, calibrator, seed, fixed[arm] if fixed else 30)
        with torch.inference_mode():
            for slide in query:
                x = model_output(model, neural[slide.name])
                outputs = readouts(arm, x, calibrator)
                predictions[slide.name].update({key: y.cpu().numpy() for key, y in outputs.items()})
        del model
        print(f'  Selected {arm} epoch {selected[arm]["epoch"]}', flush=True)
    # Every query prediction is finalized from H&E before accessing its RNA for scoring.
    records = score_query(query, predictions, seen, unseen, graphs, krr, symbols, depth_cut)
    result = dict(label=label, seed=seed, patients=dict(train=sorted(train_groups), val=sorted(val_groups),
                  test=sorted(by_patient(query))), seen_genes=seen, unseen_genes=unseen,
                  seen_with_reference=sum(g in reference for g in seen), calibrator_depths=calibrator.depths.tolist(),
                  train_slide_depth_quartile_cuts=depth_cut.tolist(), selected=selected, slides=records)
    print(f'  Finished {label} | '
          f'V3 EB slide-mean E1={np.mean([s["scores"][V3_EB][0]["e1_pcc"] for s in records]):.5f}, '
          f'plain EB={np.mean([s["scores"][PLAIN_EB][0]["e1_pcc"] for s in records]):.5f}', flush=True)
    return result


def main():
    start = perf_counter()
    gpu = torch.cuda.get_device_name()
    require('RTX 4060' in gpu, f'Expected local RTX 4060, found {gpu}')
    torch.set_num_threads(4)
    datasets = read_json(ROOT / 'DATA_MANIFEST.json')['datasets']
    stnet, external = load_step1_cohorts(ROOT, datasets)
    require((len(stnet), len(by_patient(stnet)), sum(len(s.xy) for s in stnet)) == (67, 23, 30187)
            and len(by_patient(external)) == 4
            and set(by_patient(stnet)).isdisjoint(f'BC{p}' for p in by_patient(external)), 'Cohort identity')
    print(f'{gpu} | STNet 67 slides, 23 patients, 30187 spots | HER2ST A1-D1', flush=True)
    features, provenance = {}, {}
    for slides, cohort, file in ((stnet, 'STNet', 'stnet_kaiko_patch_moments.npz'),
                                  (external, 'HER2ST', 'her2st_kaiko_patch_moments.npz')):
        folder = (ROOT / datasets[cohort]['kaiko_embeddings_dir']).parent
        blocks, info = frozen_moments(slides, folder / file, DEVICE)
        features.update(blocks)
        provenance.update(info)
        print(f'  Loaded {cohort} frozen features ({perf_counter() - start:.1f} s elapsed)', flush=True)
    near = {s.name: neighbors(s.xy, 8) for s in stnet + external}
    graphs = {name: fixed_edges(nn, features[name]) for name, nn in near.items()}
    reference, symbols, reference_info = gse96583_profiles(
        ROOT / datasets['molecular_reference']['geo_gse96583_batch2'])
    print(f'  Loaded independent E3 prior ({len(reference):,} genes)', flush=True)
    totals, folds = {}, []
    for fold, (train, val, held) in enumerate(split_patients(stnet), 1):
        folds.append(run_fit(f'STNet fold {fold}', train, val, held, features, near, graphs, totals,
                             reference, symbols, SEED * 100 + fold))
    fixed = {arm: sorted(f['selected'][arm]['epoch'] for f in folds)[2] for arm in LOSSES}
    fixed[RIDGE] = sorted(f['selected'][RIDGE]['alpha'] for f in folds)[2]
    transfer = run_fit('HER2ST transfer', stnet, [], external, features, near, graphs, totals,
                       reference, symbols, SEED * 100 + 6, fixed)
    cohort_info = {s.name: dict(patient=s.patient, shape=list(s.counts.shape),
                                raw_zero_fraction=float(1 - np.count_nonzero(s.counts) / s.counts.size),
                                raw_count_max=int(s.counts.max()), raw_library=distribution(s.library),
                                he_spots=len(s.xy), edge_count=len(graphs[s.name][0]),
                                **provenance[s.name], **({'image': s.audit['image']} if s.paired is not None else {}))
                   for s in stnet + external}
    write_report(ROOT / 'results', folds, transfer, cohort_info, reference_info,
                 dict(device=gpu, pytorch=torch.__version__, cuda=torch.version.cuda,
                      wall_seconds=perf_counter() - start))
    print(f'Wrote both reports in {(perf_counter() - start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        main()
