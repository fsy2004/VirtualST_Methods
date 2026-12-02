"""Round 1 tables and patient-paired, machine-readable results."""
import json

from virtualst.eval.v4_metrics import METRICS, average_records, macro_scores, paired_bootstrap


ASSUMPTIONS = {
    'Patient splits': 'Seed 42 patient permutation into five outer folds. Reserve three development donors per fold for validation using seed 42 + fold. Preprocessing, weights and panel fit on remaining donors.',
    'Prediction and scoring support': 'STNet all aligned tissue spots. HER2ST A1-D1 registered locations, 1,123 sites. Five embedding-only rows are outside native assay coordinates. Source donor codes checked against active and raw STNet identifiers.',
    'HVG and gene identity': 'Seurat v3 raw-count VST, quadratic LOESS span 0.3 and upper clip sqrt(number of training spots). Common training genes, lexical tie break. Top 50 are nested. Unassayed genes omitted from scoring. HER2ST uses exact symbols and unique Ensembl-to-symbol pairs from the local GSE96583 annotation.',
    'RNA scale': 'log1p(10,000 × count / native whole-assay library); all genuine zero counts retained. Zero library uses denominator one. No prediction clipping.',
    'Frozen views': 'Kaiko CLS and 14×14 patch tokens. Fractional area pooling yields 4×4 cells, inner 2×2 capture and 2×2 parent regions. One 32D whitened PCA from equal-patient, equal-slide, equal CLS/region mass. Facing descriptors use fourth-power directional weights. Four fit-only morphology archetypes yield soft slide-prototype means and occupancy.',
    'Ridge and anchors': 'Separate standardized closed-form level and within-slide regressions (local 6/8-NN). Independently minimize equal-patient validation MSE over 0.01, 0.1, 1, 10 and 100. Three patient-group cross-fits re-fit PCA, prototypes and Ridge, with each anchor recipient absent from fits and Ridge tuning. Outer-model B0 anchors validation and held slides.',
    'Neural budget': 'Same patient-pass cap and patience 6; one AdamW update per donor; equal slide contribution within donor. BF16 model forward, FP32 objective, learning rate 3e-4 and weight decay 0.01. Seeds 4201–4206 plus architecture index.',
    'Objectives': 'B1/B2/B3 use MSE + 0.5 gene PCC deficit. B2 adds 0.25 times the mean auxiliary loss. A/B/C add residual-spot PCC and split-reliability-weighted signed edge PCC deficits at 0.15 each. B adds 0.01 times the mean per-gene L2 norm of the private head.',
    'Molecular calibration': 'One complementary Binomial(0.5) molecule split including off-panel molecules in the depth. Leave-center-out physical 6-NN prior with a CLS-distance kernel, concentration chosen by reciprocal held-half Binomial risk over 0, 32, 128, 512, 2048. The soft-label blend ramps to 0.5 in four epochs. A/B use zero blend for the matched architecture control. Edge weights are positive cross-half reliability by morphology quartile and gene. Top 24 eigenvectors of symmetrized cross-half, slide-centered log expression covariance define B queries.',
    'Selection': 'Neural epoch, A/B/C shrinkage and C backbone chosen using the same raw validation risk (MSE plus gene, residual spot and unweighted boundary edge PCC deficits with weights 0.5/0.15/0.15). Shrinkage grid 0–1, step 0.1. A/B ensemble is equal-weight.',
    'Spatial metrics': 'Graph is the undirected physical 6-NN union. SSIM averages equal-weight two-hop windows including their center and uses training P99–P1 ranges floored at 1. Boundary r is the gene-wise correlation over both orientations of the top CLS-jump edge quartile. Moran compares raw centered fields. Correlations omit constant truth and score zero for constant predictions.',
    'Inference and uncertainty': 'Gene (or spot) mean within slide, then equal slides within donor and equal donors overall. 10,000 patient-paired percentile bootstrap replicates, unadjusted 95% CIs; wins use the favorable direction with tolerance 1e-8. Deltas are model minus comparator.',
    'External refit': 'One full-STNet refit with median internally selected epochs, Ridge penalties and shrinkage, and majority C architecture. Re-fit PCA, gene selection and molecular quantities on STNet only. Each external refit training cross-fit selects Ridge penalties on three donors outside its recipient group.',
    'Papers': '[Seurat v3](https://doi.org/10.1016/j.cell.2019.05.031), [MIST](https://arxiv.org/abs/2610.18769), [TRIPLEX](https://openaccess.thecvf.com/content/CVPR2024/html/Chung_Accurate_Spatial_Gene_Expression_Prediction_by_Integrating_Multi-Resolution_Features_CVPR_2024_paper.html), and [DeepSpot](https://github.com/ratschlab/DeepSpot). B2 and B3 are matched-feature adaptations.',
}

CORE = ('top50_hvg_pcc', 'top250_hvg_pcc', 'residual_spot_pcc', 'total_mse',
        'within_mse', 'graph_ssim', 'signed_edge_r', 'moran_abs_err')
HEADINGS = ('HVG50 PCC ↑', 'HVG250 PCC ↑', 'Residual spot PCC ↑', 'Total MSE ↓',
            'Within / Bias MSE ↓', 'Graph SSIM ↑', 'Signed edge r ↑', '|Δ Moran I| ↓')


def _number(x, signed=False):
    return '—' if x is None else (f'{x:+.5f}' if signed else f'{x:.5f}')


def _table(summary):
    lines = ['| Arm | ' + ' | '.join(x.replace('|', '\\|') for x in HEADINGS) + ' |',
             '| --- |' + ' ---: |' * len(CORE)]
    for arm, metrics in summary.items():
        cells = [_number(metrics[key]) for key in CORE]
        cells[4] += ' / ' + _number(metrics['bias_mse'])
        lines.append('| ' + ' | '.join([arm, *cells]) + ' |')
    lines += ['', '| Arm | Spot PCC ↑ | MAE ↓ |', '| --- | ---: | ---: |']
    lines += [f"| {arm} | {_number(m['spot_pcc'])} | {_number(m['mae'])} |" for arm, m in summary.items()]
    return lines


def write_report(folder, folds, external, cohorts, seed, runtime):
    internal_slides = [s for fold in folds for s in fold['slides']]
    stnet, her2 = map(average_records, (internal_slides, external['slides']))
    internal, external_scores = map(macro_scores, (stnet, her2))
    arms = list(internal)
    baseline_names = arms[:2]
    comparisons = {model: {base: paired_bootstrap(stnet, model, base, seed + 900)
                           for base in baseline_names} for model in arms[4:]}
    results = dict(runtime=runtime, assumptions=ASSUMPTIONS, cohorts=cohorts,
                   stnet=dict(summary=internal, patients=stnet, paired=comparisons, folds=folds),
                   her2st=dict(summary=external_scores, patients=her2, fit=external))
    folder.mkdir(exist_ok=True)
    base = folder / 'v4_local_sota_showdown'
    base.with_suffix('.json').write_text(json.dumps(results, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    lines = ['# VirtualST v4 Round 1', '',
             f"Local {runtime['device']}. Main runner wall time {runtime['wall_seconds']/60:.2f} min. "
             f"Neural epoch cap {runtime['neural_epoch_cap']}.", '',
             '## STNet patient-level held-out results', '',
             f'{len(stnet)} patients, {len(internal_slides)} slides and '
             f'{sum(s["spots"] for s in internal_slides):,} spots across five folds.', '',
             *_table(internal), '', '## Paired STNet comparisons', '']
    for model, paired in comparisons.items():
        lines += [f'### {model}', '',
                  '| Metric | Δ vs Ridge [95% CI] | Wins | Δ vs PaperMIST [95% CI] | Wins |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for metric in METRICS:
            row = [metric]
            for baseline in baseline_names:
                value = paired[baseline].get(metric)
                if value:
                    lo, hi = value['ci95']
                    row += [f"{_number(value['delta'], True)} [{_number(lo, True)}, {_number(hi, True)}]",
                            f"{value['wins']}/{value['n']}"]
                else:
                    row += ['—', '—']
            lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
    lines += ['## HER2ST A1–D1 zero-shot transfer', '',
              ' | '.join(f"{s['slide']} ({s['patient']}) {len(s['assayed_hvgs'])}/250 assayed HVGs, "
                         f"{s['spots']} spots" for s in external['slides']).replace(' | ', '; ') + '.', '',
              *_table(external_scores), '', '## Assumptions & Choices', '',
              '| Item | Choice |', '| --- | --- |']
    lines.extend(f'| {key} | {value} |' for key, value in ASSUMPTIONS.items())
    base.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
