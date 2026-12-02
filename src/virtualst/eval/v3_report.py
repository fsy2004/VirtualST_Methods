"""Serialize fold, patient, and paired evidence for the local V3 decision."""
import json

import numpy as np

from virtualst.baselines.v3_fit import MIST, PLAIN_EB, PLAIN_RAW, RIDGE, V3_EB, V3_RAW
from virtualst.eval.v3_showdown import cohort_summary, evaluate_gates, macro_summary, paired_summary

METRICS = dict(e1_pcc='E1 PCC', e1_mse='E1 MSE', e2_edge_r='E2 Edge r', e2_beta_cal='E2 β_cal',
               e3_unseen_pcc='E3 PCC', e4_mantel_r='E4 Mantel r')
CONTROLS = (RIDGE, MIST, PLAIN_RAW, PLAIN_EB)
BOOTSTRAP_SEED = 1729
ASSUMPTIONS = {
    'Features': 'Existing single-view Kaiko ViT-B/16 cache. CLS, patch mean/SD, and central minus peripheral patch contrast. Training-patient-equal centered PCA of these three blocks to 128/128/64 dimensions. The Step 1 cache has one physical crop view.',
    'Splits and RNG': 'Five shuffled, nearly equal patient folds at seed 42. Three validation patients sampled from each development fold at 42 + fold. Neural initialization, patient/slide shuffling and dropout share seed 4200 + fold across objectives. External refit uses 4206.',
    'Training panel and target': 'Genes assayed in all fitting slides, ranked by pooled raw training counts with gene ID tie-breaks. Top 200 seen. Observed targets are log1p(1e4 × count / max(seen-panel depth, 1)). All spots retained; constant target genes omitted from PCC and kept for MSE. Count losses use untransformed integer counts.',
    'Neural budget': 'Four-layer PaperMISTBackbone, width 256, eight physical neighbors, dropout 0.10 and fused AdamW (lr 0.0003, wd 0.01). BF16 autocast for the backbone; FP32 losses. One update per patient per epoch after averaging that patient’s slide gradients; every patient is visited once per epoch. All CV models train 30 epochs and restore the highest inner patient-macro E1 epoch (earliest tie). V3 reliability c = 20.',
    'Ridge': 'Same projected features and spatial coordinates as MIST. Use the spot, its 6- and 8-neighbor means, its slide-centered features, and the slide mean. Patient-equal, slide-equal standardized weighted regression with unpenalized intercept and λ in {0.01, 0.1, 1, 10, 100}, picked by inner patient-macro E1 (smallest tie).',
    'Count readouts': 'Raw log1p(1e4 × softmax probability) and shared train-only EB binomial-expectation LUT at nine patient-balanced positive-depth quantiles. For each count objective, both readouts share the checkpoint selected on inner EB E1.',
    'Edges and E4': 'Top quartile of morphology jumps among undirected physical 6-NN edges, fixed from all three unreduced H&E feature blocks before fitting. E2 uses the Pearson correlation and origin-constrained truth-on-prediction slope of signed edge contrasts. E4 is the upper-triangle Mantel correlation between gene-by-gene correlation matrices of the same edge contrasts, with no permutation p-value.',
    'E3': 'Independent GSE96583 batch 2 PBMC reference. Patient-equal lineage/condition log-CPM pseudobulk profiles, cosine kernel and KRR λ = 1. Use the next 200 training-ranked eligible genes with reference coverage, beyond the seen panel. Seen genes missing from the prior have zero kernel entries. Use centered unit-L2 seen slide maps and score against unseen counts normalized by the observed seen library.',
    'Quartiles': 'Q1 is lowest. Split the training-ranked seen panel into four groups of 50. Assign each held slide to a quartile of its median seen depth using the fitting slides’ 25th, 50th and 75th percentile cut points. Held depth is used only to score and stratify.',
    'Aggregation and pairing': 'Mean genes within slide where applicable, then equal slides within a patient, then equal patients within a cohort. Percentile 95% CIs use 10,000 paired patient resamples at seed 1729. Positive r deltas and negative MSE deltas are wins. β_cal wins mean smaller absolute distance to 1; its CI is for the signed slope difference.',
    'HER2ST transfer': 'One full 23-patient STNet refit per arm. Fix each epoch/alpha to the median of its five inner-CV selections before the refit. Predict the full H&E grid, then score exact unambiguous Ensembl-to-symbol matches on count-paired spots. External truth uses assayed seen genes for depth and predictions retain the full training-panel readout.',
    'Gate': 'Primary candidate V3 EB. Compare to the highest E1 among Ridge, MIST MSE+PCC, and both plain KL readouts. Require ΔE1 ≥ 0.020, ≥17/23 E1 wins, a positive E1 CI against each of those controls, ΔE2 Edge r ≥ 0, and MSE increase ≤1% versus the strongest E1 control.',
}


def contrasts(patients):
    comparisons = {}
    for arm, controls in ((V3_EB, CONTROLS + (V3_RAW,)), (V3_RAW, CONTROLS)):
        comparisons[arm] = {b: paired_summary(patients, arm, b, BOOTSTRAP_SEED) for b in controls}
    return comparisons


def strata(patients):
    result = {}
    for arm, control in ((V3_EB, MIST), (V3_EB, PLAIN_EB), (V3_RAW, PLAIN_RAW)):
        label = f'{arm} vs {control}'
        result[label] = {}
        for factor in ('abundance_quartiles', 'depth_quartiles'):
            result[label][factor] = {}
            for q in ('Q1', 'Q2', 'Q3', 'Q4'):
                matched = {}
                for patient, row in patients.items():
                    a, b = ([v for v in row[name][factor][q]] for name in (arm, control))
                    matched[patient] = {arm: dict(zip(('e1_pcc', 'e1_mse'), a)),
                                        control: dict(zip(('e1_pcc', 'e1_mse'), b))}
                result[label][factor][q] = paired_summary(matched, arm, control, BOOTSTRAP_SEED)
    return result


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def number(x, signed=False):
    return (f'{x:+.5f}' if signed else f'{x:.5f}') if np.isfinite(x) else 'NA'


def paired_cells(metric):
    lo, hi = metric['ci95']
    return f"{number(metric['mean'], True)} | [{number(lo, True)}, {number(hi, True)}] | {metric['wins']}/{metric['pairs']}"


def markdown(result):
    gate = result['gate']
    lines = ['# VirtualST V3 local mechanism showdown', '',
             f"**Step 1 decision: {'GO' if gate['passed'] else 'NO-GO'}.** "
             f"Strongest STNet E1 control was {gate['strongest_e1_control']}.", '',
             f"Completed on {result['runtime']['device']} in {result['runtime']['wall_seconds'] / 60:.1f} min.",
             '', '## Assumptions & Choices', '', '| Item | Choice |', '|---|---|']
    lines += [f'| {key} | {value} |' for key, value in ASSUMPTIONS.items()]
    lines += ['', '## Cohort results', '']
    for label, key in (('STNet held-out CV (23 patients, 67 slides, 30,187 spots)', 'stnet'),
                       ('HER2ST full-refit transfer (4 patients, A1–D1)', 'her2st')):
        cohort = result[key]
        lines += [f'### {label}', '', '| Arm | ' + ' | '.join(METRICS.values()) + ' |',
                  '|---|' + '---:|' * len(METRICS)]
        lines += [f'| {arm} | ' + ' | '.join(number(row[k]) for k in METRICS) + ' |'
                  for arm, row in cohort['macro'].items()]
        if key == 'her2st':
            lines += ['', '| Section | Patient | Paired spots | Seen genes | Unseen genes |',
                      '|---|---|---:|---:|---:|']
            lines += [f"| {s['slide']} | {s['patient']} | {s['spots']} | {s['seen_assayed']} | {s['unseen_assayed']} |"
                      for s in result['transfer_fit']['slides']]
        lines += ['', '| Patient | ' + ' | '.join(cohort['macro']) + ' |',
                  '|---|' + '---:|' * len(cohort['macro'])]
        lines += [f'| {p} | ' + ' | '.join(number(row[a]['e1_pcc']) for a in cohort['macro']) + ' |'
                  for p, row in sorted(cohort['patients'].items())]
        lines.append('')
    lines += ['## STNet paired comparisons', '',
              '| V3 readout | Control | Metric | Δ | Patient bootstrap 95% CI | Wins / pairs |',
              '|---|---|---|---:|---:|---:|']
    for arm, controls in result['stnet']['pairs'].items():
        for control, metrics in controls.items():
            lines += [f'| {arm} | {control} | {METRICS[key]} | {paired_cells(metric)} |'
                      for key, metric in metrics.items()]
    lines += ['', '## STNet quartile comparisons', '']
    for contrast, factors in result['stnet']['strata'].items():
        lines += [f'### {contrast}', '',
                  '| Stratum | Δ E1 PCC | 95% CI | PCC wins / pairs | Δ E1 MSE | 95% CI | MSE wins / pairs |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for factor, quartiles in factors.items():
            lines += [f"| {factor.replace('_quartiles', '')} {q} | {paired_cells(metrics['e1_pcc'])} | "
                      f"{paired_cells(metrics['e1_mse'])} |" for q, metrics in quartiles.items()]
        lines.append('')
    lines += ['## Gate checks', '', '| Check | Result |', '|---|---|']
    lines += [f"| {key.replace('_', ' ')} | {'PASS' if passed else 'FAIL'} |"
              for key, passed in gate['tests'].items()]
    lines += ['', f"Relative MSE change versus strongest E1 control was **{gate['relative_mse_percent']:+.2f}%**.",
              '', 'The JSON includes fold assignments, selected checkpoints, training panels, '
              'slide-level count distributions and per-gene E1 scores ordered by each fold’s seen panel.', '']
    return '\n'.join(lines)


def write_report(folder, folds, transfer, cohort_info, reference_info, runtime):
    def summarize(records):
        patients = cohort_summary(records)
        return dict(macro=macro_summary(patients), patients=patients, pairs=contrasts(patients),
                    strata=strata(patients))

    stnet = summarize([slide for fold in folds for slide in fold['slides']])
    external = summarize(transfer['slides'])
    strongest = max(CONTROLS, key=lambda arm: stnet['macro'][arm]['e1_pcc'])
    gate = evaluate_gates(stnet['macro'], stnet['pairs'][V3_EB], strongest)
    result = dict(runtime=runtime, assumptions=ASSUMPTIONS, gate=gate, stnet=stnet, her2st=external,
                  folds=folds, transfer_fit=transfer, slides=cohort_info, e3_reference=reference_info)
    stem = folder / 'v3_local_mechanism_showdown'
    stem.with_suffix('.json').write_text(json.dumps(json_value(result), ensure_ascii=False, allow_nan=False),
                                         encoding='utf-8')
    stem.with_suffix('.md').write_text(markdown(result), encoding='utf-8')
