# GHIST comparator and increment audit — D217 / v010

Status: **COMPLETE_STOPPED**. Bounded primary-source audit on 2026-10-17; no author code execution or scientific reproduction. Final Nature Methods paper DOI [10.1038/s41592-025-02795-z](https://www.nature.com/articles/s41592-025-02795-z), published 15 September 2025. GHIST+ is outside this audit.

## Decision-relevant finding

GHIST is a useful Nature Methods comparison analogy. Its principal capability is single-cell spatial expression prediction, with a separate HER2ST spot adaptation. It is **not yet an eligible native captured-count-mean comparator** for our task: the paper uses log-normalized expression, segmentation/type supervision, optional fixed scRNA profiles, and a different resolution contract. The published spot comparison is broader than a weak single-control demonstration, while architecture, auxiliary information and compute are not fully matched.

On all HER2ST genes, the strongest rival identified by the paper's reported aggregate PCC/SSIM is ST-Net. GHIST's achieved gains differ by metric and comparator:

| Metric/task | GHIST | Comparator | Absolute difference | Relative increment using comparator denominator |
|---|---:|---|---:|---:|
| All-gene PCC | .16 | ST-Net .14 | +.02 r | (.16-.14)/.14 = **14.2857%** |
| All-gene SSIM | .10 | ST-Net .08 | +.02 | (.10-.08)/.08 = **25%** |
| All-gene PCC | .16 | DeepPT .11 | +.05 r | **45.4545%** |
| All-gene SSIM | .10 | DeepPT .07 | +.03 | **42.8571%** |
| Separate survival C-index | .57 | RNA-Seq-STgene .55 | +.02 | **3.6364%** |

These are calculations from **rounded published operands**, not full-precision source-data recomputation. PCC, SSIM, C-index and raw count MSE are different quantities; no conversion is justified. Source: Results “GHIST outperforms existing methods on spot-based data,” Fig.3 and Methods evaluation. Fig.3/printed p1904 (PDF p5) was visually inspected in the [original published PDF mirror](https://d-nb.info/1381949827/34).

No numerical prospective minimum-effect/success criterion was found in the read main Results/Methods/Discussion or selected official source. The .16/.14 gain is an achieved result. Gene filtering, SVG adjusted P<.05, epoch budgets and checkpoint ranking are not contribution thresholds. Supplements were inaccessible, so this negative finding is limited to inspected sources. GHIST therefore supplies neither a universal journal threshold nor an empirical justification for translating D217's >20% mean criterion to a different metric.

## Published roster and comparison strength

Fig.3 pixels show **eight** baselines: ST-Net, HisToGene, GeneCodeR, DeepSpaCE, DeepPT, Hist2ST, THItoGene and iStar. The checked Methods subsection gives explicit settings for seven, without THItoGene-specific implementation details there. BLEEP appears in the introduction but is not a Fig.3 comparator. ST-Net supplies the largest named rival all-gene PCC/SSIM scalar; rankings can differ for selected genes and applications.

The authors report official repositories and identical dataset/CV splits. HER2ST has 36 sections from eight individuals, with four patient-grouped folds: two training, one validation, one test. Each metric is first calculated per gene/image, then averaged over the individual, then over genes. The inference unit is the patient; 785 genes, many spots and four overlapping training folds do not create additional independent patients or independent sources.

The 785-gene panel uses top 1,000 HVGs per section and exclusion of genes expressed in fewer than 1,000 spots across all sections. Fold-only selection is not stated. HVG/SVG results use measured RNA; selected SVGs appear in >30/36 sections and the top20 are ranked by adjusted P value. GHIST-only values include HVG/SVG PCC .20/.27, SSIM .17/.26 and all-gene/SVG RMSE .20/.22. Rival operands were not extracted, so no relative gain is assigned to these metrics.

## Actual task, implementation and information budget

GHIST predicts cell expression using H&E nuclei and patch morphology, auxiliary cell types and neighborhood composition. Its UNet3+ backbone is trained from scratch. In the optional reference branch, predicted softmax mixture weights combine average cell-type profiles R, then a neighborhood cross-attention correction and ReLU produce expression. R is kept identical during training and inference. The no-reference branch is explicitly present. The spot mode sums nucleus predictions (Eq.14) and applies squared error to spot expression (Eq.16); PDF p16 equations9–18 were visually inspected. This does not establish unbiased raw captured-count learning or identified true cell molecules.

Training the HER2ST adaptation uses additional NuCLS segmentation/type annotations and Hover-Net pseudo masks. Crops differ: HER2ST patches224 are center-cropped112 and resized256 for GHIST. ST-Net uses ImageNet DenseNet121; DeepPT uses ImageNet ResNet50. Thus the authors' downstream “from scratch” statement cannot mean absence of pretrained image backbones. No common encoder or equal auxiliary supervision is demonstrated. Current [official model source](https://github.com/SydneyBioX/GHIST/blob/917456be305fc82e92293ea272812e79675e821c/model/model.py) lines1–290 confirms reference/no-reference and cell/patch pooling branches; selected inference callsites load and forward the fixed reference. No source was imported or run. The current commit is not proven identical to paper-time code.

Hist2ST is explicitly modified: channels32→16 due to limited computation, patches112→224 and embedding1024→2048. Training/checkpoint opportunity also differs: GHIST50 epochs; HisToGene100/final; DeepSpaCE<=50 with five-epoch patience; iStar400. GHIST's author-reported BreastCancer2 training<10h on RTX4090/24GB uses ~21GB VRAM/~10GB RAM; TCGA92WSI inference~20h. These are not matched full-pipeline budgets across methods.

## Boundaries and adverse evidence

Default Xenium fivefold validation divides one image into horizontal regions; it is not cross-patient validation. A separate BreastCancer1 holdout from other breast sections exists, without full source-to-patient mapping audited here. Cell expression “truth” is segmentation/transcript-assignment based; type labels derive from scClassify. Non-SVG/low-expression gene r is0–.1, and Fig.3 distributions overlap with some negative per-gene correlations. No all-gene or all-patient win is established by the aggregate.

iStar is compared at reduced/spot or pseudospot resolution; this does not prove single-cell superiority against a matching single-cell predictor. TCGA deployment adds disease-specific knowledge and an ensemble. Its survival analysis has92patients and3fold CV repeated100times:300 overlapping test-set C-indices are not300independent patients. It is an application endpoint, not native expression accuracy. Limited slides and staining variability are acknowledged limitations. No exact adverse per-patient difference or native-count MSE ranking was available in the inspected sources.

For D217, a credible primary comparator can differ from the strongest matched internal control, but the selected comparator/metric/aggregation must be fixed prospectively. GHIST supports keeping task relevance, actual denominator and new capability explicit; it does not justify assuming all published baselines are weak. Same-forward BP and strong unrestricted MIL remain attribution comparisons under the current plan.

## Source access and stopped receipt

Live official Nature HTML was accessible through a cookie-error URL after the direct article route failed via IDP. The official PDF was text-readable through the web tool; local direct Nature/media requests returned HTML challenge payloads. These were retained with explicit access-response names and were not counted as papers. The original final PDF from DNB and final article XML from Europe PMC were obtained and checked against DOI/title/journal. Multiple official supplement routes failed (IDP/HTML challenge/SSL/404); no unseen supplement claims are made. No source-data XLSX, biological data, weights or patient outcomes were downloaded.

Detailed URLs, hashes, access attempts and reading depths are in the paired JSON. Key pins: article XML SHA256 `54824f825512092aa0ff4cd4844c865fdf310c0ba4183ece32e5e205264cb4c8`; final PDF SHA256 `26eb600b12882fe22660df28d8fa13ee8f1124330778d3433c57ca29cd88d5a6`; official code commit `917456be305fc82e92293ea272812e79675e821c`. Cached paper/plot/equation assets remain ignored work. Only this NEW MD and paired JSON are authored deliverables. All owned writers/helpers/processes are stopped; no children were spawned; no canonical/index/Git mutation, author-code imports, tests, fits, encoder work or biological pixels.
