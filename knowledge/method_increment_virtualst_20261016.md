# Quantified VirtualST method increments and what to learn

2026-10-16. Requested route: gpt-6.1-sol/ultra; independent runtime attestation unavailable. Primary-paper reading, arithmetic and static code only; no model execution, scientific arrays or new experiment. The user's latest request changes priority to methods-scale contribution templates. The compiled-band estimator remains source-only and unfitted.

The useful contrast is substantial prediction/transfer gains from a changed information path versus a formally new architecture with tiny or negative gains. These papers do not establish a universal acceptable percentage. They show why the comparator, prediction unit, information budget and breadth of evidence matter alongside magnitude. All percentage calculations below use the printed rounded means: correlation gain = 100*(new/base-1); error reduction = 100*(1-new/base). A difference of 0.039 PCC is 0.039 correlation units, not a 3.9% relative improvement.

## Selection and current-version check

GenST and HyperST reuse cached full papers and official code. Current official PDFs were fetched into memory and their SHA256 values matched the cached formal papers. HESpotEx's current Nature page explicitly exposes subscription-preview content; its main Results/Methods remain inaccessible. Hist2ST's formal publisher and bioRxiv full-text requests also failed through the available routes. Neither article supplies numerical evidence in this report from search snippets. TRIPLEX is the authorized closest cached-paper fallback: its formal CVPR2024 PDF and supplement were actually read in memory, and its current official landing page, arXiv history and code head were checked. No paper/data payload was saved. Targeted official-site correction searches found no linked correction notice for the three selected papers; this is a bounded check, not proof that no correction exists. Full source receipts and access failures are in literature/method_increment_20261016/virtualst_sources.jsonl.

## GenST: a useful modest/negative comparator, not a large-gain template

WHY/HOW: transfer an RNA expression manifold into H-only prediction using image-derived coefficients, a learned gene dictionary and a nonlinear RNA decoder. The formal paper uses ImageNet-pretrained ResNet50, paired expression during training, and H-only single-pass inference. Its outcome is total-normalized/log expression; it is not captured-count calibration or unseen-gene inference. [Formal PMLR paper, Methods3.1–3.2, Results4.1–4.2, Table2, AppendicesA–C](https://proceedings.mlr.press/v316/wood26a.html).

WHAT: all six Table2 comparisons against the strongest named H-only baseline in each cohort are retained below.

| Cohort | Strongest baseline PCC | GenST PCC | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| STImage ST-breast | ST-Net .757 | .763 | +.006 | +0.79% |
| STImage Visium-brain | DeepSpot .800 | .804 | +.004 | +0.50% |
| HEST ST-brain | DeepSpot/UNI-MLP .913 | .905 | −.008 | −0.88% |
| HEST ST-breast | UNI-MLP .642 | .568 | −.074 | −11.53% |
| HEST ST-spinal | UNI-MLP .737 | .732 | −.005 | −0.68% |
| HEST Visium-skin | UNI-MLP .720 | .724 | +.004 | +0.56% |

Information/evidence limits: 710 slides across six tissue/technology cohorts, approximately 4,267–13,923 genes, five repeated slide splits70/10/20; these are not 710 proved independent patients. The metric describes profile-wide association and the authors acknowledge highly expressed genes dominate global Pearson values. Panels use all cohort slides before splitting. UNI-MLP and the DeepSpot implementation receive UNI features; the authors explicitly flag possible foundation-pretraining overlap. The RNA-input gene2gene autoencoder is a reconstruction reference, not an eligible H-only baseline. One hundred training epochs are reported; a measured end-to-end cost advantage is not established.

Our lesson: a generative/dictionary label, a larger panel and a new latent representation do not establish a consequential prediction increment. The useful diagnostic is comparing what the image pathway captures with what the RNA decoder can represent, while also testing a strong simple image predictor and spatially meaningful errors. The three small wins coexist with three losses and substantial fold variability. This paper should not justify our repeatedly adaptive small gains.

Version/code detail: PMLR316 was published27January2026 for the workshop held27September2025. Same-title/four-author OpenReview PDFs were located, but their complete revision history was not reconciled. Official main still points to commit2bf3793755c759dd52b122ed2035a06a7f39b578. The released example_training.py selects RegNetY800MF/ImageNetV2 while the formal Methods state ResNet50; the inspected gene coefficients are continuous sigmoid values. The released example is therefore not an independently verified exact reproduction of Table2. [Official code](https://github.com/ox-ibme-bio-imaging/GenST-workshop-version).

## HyperST: moderate-to-large gains with a task-specific representation change

WHY/HOW: image appearance can be similar while molecular states differ. HyperST trains spot/niche image and RNA representations with hyperbolic contrastive/entailment losses, then predicts expression from the two image representations. UNI is adapted by LoRA; RNA context supervises representation learning during training. [Formal CVPR2026 paper, Methods3.2–3.4, Table1, Tables2–4](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_HyperST_Hierarchical_Hyperbolic_Learning_for_Spatial_Transcriptomics_Prediction_CVPR_2026_paper.html).

| Dataset | Best named PCC@200 baseline | HyperST | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Kidney | TRIPLEX .351 | .390 | +.039 | +11.11% |
| Colorectum | TRIPLEX .462 | .477 | +.015 | +3.25% |
| Skin | TRIPLEX .740 | .758 | +.018 | +2.43% |
| Lung | TRIPLEX .393 | .459 | +.066 | +16.79% |

MSE reductions against each endpoint's strongest named baseline are4.01%,11.15%,4.99%,23.10%; Colorectum's MSE comparator is StNet1.686, not TRIPLEX1.869. Matched Euclidean Kidney PCC@200 .369→.390 is +.021/+5.69%, smaller than the entire system's gain. Author prose percentages differ slightly from recomputation using rounded table values.

Information/evidence limits: four HEST-derived datasets contain23/14/46/16 WSIs, with five WSI splits80/10/10. Patient-exclusive independence is not established by that statement. Targets are200 selected HMHVG log counts; supplement7.1 pools gene-selection information across WSIs. Foundation-pretraining nonoverlap is unresolved. Supplement7.2 reports RTX4090 training, up to200 epochs and early stopping; no measured wall-time speed gain is established. TCGA-COADREAD transfer raises MSI-H AUROC .630→.719 against TRIPLEX (+.089), while MSS .567→.601 (+.034). This is transfer of an ST predictor followed by supervised random-forest classification, not a zero-shot clinical classifier or proof of new physical resolution.

Our lesson: the intervention reaches the image representation itself and supplies both morphological and training-RNA context. Its matched Euclidean and decoder-input controls test the proposed mechanism. Our frozen single-context embeddings followed by repeated count-head repairs cannot be assumed to recover image information already discarded by the encoder. A new geometry name alone is insufficient; the representation change must improve the relevant output across sources and survive a matched backbone/control.

Version/code: the formal CVPR2026 version governs these numbers; the current arXiv landing page still lists only v1(27November2025). Official code head93ce2379d66ebf0ce186d1ccf2fa9d570f276289 matches the cached code. A full preprint/formal numerical diff and patient/pretraining audit were not performed. [Official supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_HyperST_Hierarchical_Hyperbolic_CVPR_2026_supplemental.pdf), [official code](https://github.com/liesgame/HyperST).

## TRIPLEX: larger spatial-correlation gains, explicit transfer and real costs

WHY/HOW: target-only images omit neighboring structure and tissue organization. TRIPLEX integrates target, neighboring1120×1120 context and global image tokens with spatial encoding/fusion. The output remains measured-spot expression; image multi-resolution is not finer expression ground truth. [Formal CVPR2024 paper, Methods3, Table1 and Section4](https://openaccess.thecvf.com/content/CVPR2024/html/Chung_Accurate_Spatial_Gene_Expression_Prediction_by_Integrating_Multi-Resolution_Features_CVPR_2024_paper.html).

| Dataset | Strongest named PCC(M) baseline | TRIPLEX | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| BC1 | EGN .197 | .314 | +.117 | +59.39% |
| BC2 | ST-Net .116 | .206 | +.090 | +77.59% |
| SCC | EGN .281 | .374 | +.093 | +33.10% |

BC2's strongest named correlation comparator is ST-Net, so the author's EGN comparison is not substituted here. Adverse error evidence remains: BC2 MSE .181(Hist2ST)→.202(TRIPLEX),11.60% worse; BC1/SCC MSE gains are5.39%/0.74%. Formal-supplement C.4/Table1 gives BC2 training1117.3s versus BLEEP207.2s for10epochs,5.39× slower, with20M versus11M parameters. This is not a full-pipeline or assay-cost comparison. [Official supplement, B.2–B.6,C.1–C.4,C.7–C.9](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Chung_Accurate_Spatial_Gene_CVPR_2024_supplemental.pdf).

Information/evidence limits: BC1 has36 sections/8 patients, BC2 68/23, SCC12/4; partitions group patients. BC1-trained models are tested on three external Visium patients. Accepted-v2 Table2 shows PCC(M) versus BLEEP .106→.136(+.030/+28.30%), .104→.155(+.051/+49.04%), .114→.118(+.004/+3.51%). These external gains remain heterogeneous. Targets are250 normalized/log and neighboring-smoothed genes, rather than our raw counts; external evaluation drops7 unavailable genes. PCC(M) averages per-gene spatial correlations; PCC(H) selects50 predictable genes through cross-validation rankings and is more selective. ResNet18 is matched for EGN/BLEEP, but image contexts, architectures and reference use still differ. Supplement C.9 reports at least100 hyperparameter trials per model/dataset; selection nesting was not independently audited.

Our lesson: the stronger template combines a concrete missing-information path, a deliberately stronger patient split, meaningful absolute spatial-correlation increments, an external platform test and transparent cost. Its own strongest single-view components narrow the integration effect: BC1 GEM .295→.314 and BC2 GEM .193→.206. Therefore the total system improvement should not be attributed entirely to one fusion equation. We should retain a cheap decisive check, but require the next mathematical object to change useful information/capability rather than optimize a familiar mean field by another small amount.

Version/code: current arXiv v2 is25April2024 and the formal Table1 numbers were verified directly. Current official main4750051b9a8ba1122c9d4a30a40943edc418a1c5 includes2025 APEG/output-clamping updates. Current main is not automatically the2024 paper implementation. [Official code](https://github.com/NEXGEM/TRIPLEX).

## Implication for the active project

The target should be an explicit useful ability or a substantial improvement on a consequential failure, backed by absolute effects and appropriately independent evidence. A percentage alone cannot provide that ability. Retain three distinctions when constructing the next method: information newly made available to the image predictor versus changed scoring; spatial state/contrast recovery versus captured-count mass calibration; and a system's best-case result versus an increment over its strongest matched control. Cost, fine-label efficiency, physical resolution and unseen-gene claims each need their own measured evidence. None is established by conservation, a likelihood name, latent programs, an unfitted speed prototype or a small repeated gain on the same eight adaptive cases.

This reading supports changing the contribution question before more execution. It does not prescribe a larger download, a higher arbitrary gain cutoff, or another experiment. Root combines this close-method evidence with the separately assigned capability-scale papers before selecting the next construction.
