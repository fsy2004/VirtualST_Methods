# Public-data recommendation: learning gene-specific spatial response

2026-10-12. D153 integrated recommendation, review version2. Public datasets and rented compute; no new wet-lab measurement. A concrete research hypothesis and initial method specification, not an implemented, effective or certified-novel algorithm. User final mainline remains reserved.

## Priority and the evidence that changed it

**Prioritize native-count spatial-response learning for gene-query H&E prediction.** Improve how a shared predictor learns each queried gene's response to tissue context, so that public gene priors support spatial patterns in held-out patients/sources and genes. The primary useful capability is gene-specific spatial accuracy at the actual public measurement support; absolute error and computational cost are guardrails. Fine-resolution expression fields remain a conditional alternative.

This priority follows a practical distinction. Public CRC8µm rawcounts/H&E make fine-support prediction possible now, but the expression-field candidate's distinctive real-registration correction needs native geometry and adequate public landmark-error evidence that are not yet closed. A fixed-HD-map pilot would only test its conventional field/count components. The response hypothesis can be discriminated using ordinary publicly measured spot or bin counts, without new assays, native cell polygons or physical registration-error labels. It is not selected because prior routes are forbidden.

The problem has direct author evidence. GeneQuery's reported cross-organ ALLgenePCC average is.038 and held-out-gene results remain weak; this does not establish an image ceiling. The gene-prior audit reports that static descriptors transfer mean expression more broadly than spatial patterns in four cohorts. COAST shows that differential supervision can improve a fixed-panel setting. These jointly motivate testing response-focused gene conditioning. They do not prove that mean-dominated optimization causes the failures or that this proposed correction solves them. Strong same-encoder public comparisons must establish both.

Prior publication is a useful starting point. A substantial empirical training/inference improvement is eligible without a new probability primitive. If a simple direct statistical transfer fully accounts for the benefit, report that accurately and evaluate whether its useful capability warrants the intended method contribution; do not invent novelty or declare all existing routes ineligible.

## What the papers actually offer

| Foundation or rival | Useful treatment to retain | Important limit for this project |
|---|---|---|
| GeneQuery / DeepSpot-M | Shared gene-conditioned prediction using fixed molecular/text priors; held-out-gene supervision tests | GeneQuery transfer is weak under its reported setting. DeepSpot-M headline uses smoothed reference; its MOSAIC external cohort is controlledEGA. Native targets and public-only patient roles must be rebuilt. |
| COAST / HiST | Contextual differential supervision / efficient full-slide context | Differential loss and global context are already treatments. HiST head timing excludes image-feature extraction; source/patient independence is not established by slide folds. |
| FOCST / HyCLoST | Soft spatial alignment / strong profile retrieval | Retrieval is an essential strong rival; reference/label access must match. Spatially smooth output is not native molecular accuracy. |
| MoLF / HINGE / DriftST | Multi-tissue routing / single-cell-prior adaptation / one-step distribution matching | Generative design does not guarantee lower error or calibrated molecular states. HINGE KidneyMSE is worse than TRIPLEX; DriftST inference is deterministic with inexpensive variance postprocessing to match. |
| Pixel2Gene / sCellST / MINT | Public fine supervision and fine prediction / cellMIL / molecularly informed image training | Low-count/empty-patch policies are documented, but their harm remains unmeasured. Extra fine labels, NB and two-scale heads alone do not distinguish a new method. |
| XFuse / Morpho-FM / SpotZoomer / STARS | Native-support count fields / weak reaggregation / public high-resolution transfer | Field/count integration is already addressed. Some modes use targetST at deployment. A distinct real-registration correction still needs appropriate public evidence. |

The exact source/version/depth and numerical caveats are in the four source packages. Most are revisited historical lineages, not newly discovered independent papers. No author result is a project reproduction.

## A concrete first model

Let H_d be a fitting slide's H&E, R_i a declared measured region and q_g a fixed public descriptor of gene g. The image encoder supplies local/context features h_di. A small shared gene-query head produces a positive response rate

```
log rho_theta(d,i,g) = m_theta(q_g) + r_theta(h_di, q_g).
```

m is a gene-abundance component; r is a context-dependent response component. This is a modeling decomposition, not identified cell biology. Start with the same frozen image encoder and COAST-like context/query head in all matched variants. Existing sparse HiST context can be a later scaling foundation. No huge image/RNA foundation-model pretraining is necessary for the first discriminating comparison. Fixed priors must be lawfully public or already approved local assets; if unavailable, use a transparent public annotation/description representation and match it in controls rather than assume gated weights are accessible.

Keep an ordinary absolute-expression objective to anchor usable expression levels. Add a **native-count conditional allocation objective** for training pairs of regions with compatible assay/support/capture assumptions:

```
N_ijg = Y_ig + Y_jg
pi_ijg = sigmoid(log rho_ig - log rho_jg + log e_i - log e_j)
L_response = -log Binomial(Y_ig; N_ijg, pi_ijg)
L_train = L_absolute + alpha * L_response
```

Under independent Poisson observations with a common gene/source multiplicative factor, conditioning on the pair total cancels that factor. The intercept m(q_g) cancels from the pair probability; the response objective therefore supervises spatial behavior rather than rewarding a gene mean. Pair totals supply count-dependent information: N=0 has no allocation evidence; low-count pairs are not fabricated as precise continuous differences. The conditional-Poisson/binomial identity is known, and this basic objective is an explicit **direct-transfer baseline**, not a claimed new theorem or standalone invented algorithm.

The task-specific method hypothesis is whether this supervision, shared gene-query representation and appropriately matched absolute calibration improve cold-gene and patient/source spatial response. Absolute and response tasks share the same point score; pairwise consistency follows algebraically and is only an implementation contract. Neither a second branch nor cycle consistency is claimed as novelty. All-pair uniform squared differences can equal centered MSE, which is why that objective remains an essential simple control.

Exposure and noise require an explicit working contract. RNA library totals are not known capture efficiencies. If fitting offsets use library-size proxies, label that assumption and compare offset-free/proxy-offset controls. Pair sites must have matched physical support or use prespecified support/exposure factors; differing supports cannot be hidden in an offset. Common within-slide nuisance does not remove unknown location-specific capture or pairing error. Independent NB observations do not automatically give a beta-binomial conditional law. An overdispersed working objective must state its assumptions and be compared with ordinary NB/Poisson regression, not inherit exact-law or calibration claims. Test the allocation/noise assumption on fitting material before crediting the mechanism.

Pair selection uses prespecified geometry/image context inside fitting patients, not held-out RNA. Donor/source-balanced sampling and equal loss/tuning opportunities apply to controls. Missing panel genes are masked as unmeasured. Valid measured zeros remain observations; known failed capture or unmeasured locations are separate QC statuses. Zero counts alone cannot distinguish technical failure from absent expression, and the method makes no such claim.

Deployment uses H&E, declared physical scale/query support, gene identity/descriptor and frozen fitted parameters. It never needs pair totals, measured target library size, target RNA, RNA-derived cell labels or a target-RNA-selected transform. Output is the declared reference-assay normalized/relative expression target and spatial response, not absolute biological molecule number. Held-out RNA can define evaluation targets, never an input. An unseen gene means absent from pairedST fitting supervision; public fixed gene priors may describe it and must be disclosed, so it is not an information-free molecular prediction.

## Essential comparisons and what would be innovative

The smallest discriminating family is the same predictor under: absolute-only MSE; centered/relative MSE; ordinary Poisson/NB query regression; COAST+the same gene-query head; direct pair-MSE; direct conditional-count transfer; and the fully specified task adaptation if it differs. These are prospective variants, not an approved fit count. If the proposed implementation is exactly the direct conditional-count transfer, count it once. No invented extra model is required to reach a fixed number of variants.

Include the matched strong frozen linear/MLP baseline, gene-mean initialization and train-stat variance calibration. GeneQuery must receive the same strong encoder as the candidate; published weak native encoders are insufficient controls. Before broad superiority claims, compare applicable released DeepSpot-M, strong TRIPLEX/DeepSpot/HiST and FOCST/HyCLoST retrieval; MoLF is a shared-panel rival under its proper context. Report differences in pretraining/data/encoder/labels/tuning/compute separately.

Constant/random/shuffled gene descriptors and abundance-only predictions test whether gain comes from gene semantics and response rather than means or capacity. All comparators receive the same allowed priors and labels. Withhold target genes across all pairedST supervision and grouping steps; gene-family/chromosome holdout can test harder transfer if the available panel permits it. Fit gene selection, scaling, reference construction and calibration inside fitting boundaries. Patient/source holdout and gene holdout are different axes; neither substitutes for the other.

**A valuable success** would show useful, consistent patient-level improvement in measured gene-specific spatial patterns, including an appropriately hard gene holdout, while retaining acceptable absolute error and resource use. It would enable applying a shared H&E model to more public genes and sources without obtaining new paired molecular profiles for every deployment patient. A new model/method label remains conditional on the final learning/inference difference and these results. More parameters, more fine labels or a higher smoothedPCC alone are insufficient.

Stop/reconstruct if same-encoder COAST/query or centered/direct statistical transfer explains the entire gain; constant/random descriptors preserve alleged semantic-response gains; effects disappear on native targets/new patients; offsets/overdispersion invalidate the cancellation argument; absolute errors or rare-region performance deteriorate; or added public sources cause unexplained negative transfer. Preserve useful direct-transfer findings even when a broader novelty claim fails. Current research has no fitted result.

## Public data and a genuinely executable first check

The most thoroughly verified entry is GSE280315, CRC patientsP1/P2/P5, GSM8594567/68/69. Anonymous HEAD200 confirms **8µm** raw UMI counts, coordinates and each section's full-resolution H&E. Selected payload is21,898,896,413B including three compressed images, counts and position files; no arrays/images were downloaded. The support is8µm, not inferred2µm. These can test response learning at native measured support without cell polygons or a new assay. All three are development. A small panel is only a screening panel; it does not prove transcriptome-wide cold-gene transfer.

A larger ordinary-support public option is hippocampusGSE264692:36H&E capture areas/10donors in the author sample-info. It supports a donor-grouped gene-query/response experiment after image/count/rights and panel verification. NAcGSE307586 has38areas/10donors but shares at leastBr2720 with hippocampus; its image modality still needs final verification. These do not constitute independent cohorts by dataset names. GSE307403 uses immunofluorescence and is excluded from strictH&E. NCCHE has30lung patients with44Visium/17Xenium source archives; public processed archives are distinct from controlledJGA raw files. No2A is consumed development; original patient/block records must define fresh roles.

Thus a low-cost method comparison is public-data feasible, but independent-source validation is not already completed. HEST raw GET401, inconsistent rehost patient fields, unknown encoder overlap and separate asset terms remain real limits. No result is called untouched confirmation. No requirement for new wet-lab truth is introduced.

The next scientific protocol should first audit the chosen data/panel and native target, then freeze one main comparison and a practical improvement threshold before model outcomes. Use patient-grouped development with training-only preprocessing. Initial one-seed finite comparisons characterize feasibility; seeds/bins/genes cannot increase the independent patient count. Assess native spatial error/contrast plus absolute error and runtime. A score on smoothed labels can be secondary under its own target. Adaptively reused HER2ST stays development and is not a decisive final success set.

A frozen-encoder small query/context head is the resource target. One24-48GB rentedGPU and32-64GB RAM are plausible design classes, not measured sufficiency. Disk must cover21.9GB compressed CRC inputs plus unknown decompressed images/features. Measure1k/10k-region IO/feature/head throughput before proposing a finite GPU-hour cap; do not quote unverified rent, walltime or fullWSI costs. Public model terms/current availability and exact prior size must be checked. No server, payment, installation or large input/weight download is started by this report.

## Conditional resolution alternative

Retain the H&E native-support field proposal in knowledge/public_data_direction_draft_20261012_v001.md as a source-bound alternative. It integrates positive fields over actual supports before normalization and marginalizes a transform shared across a spatial block. The block log-mixture differs from expected jitter but is ordinary latent-variable modeling. XFuse/Morpho-FM already contain field/count aggregation; those are direct controls.

Public CRC8µm fixed-map prediction can establish a fine-support capability or low-count-policy defect. It cannot establish correction of actual registration error. The public paired Xenium image landmarkCSV contains8/8/26points, but molecule/native-polygon availability and landmark coverage remain unresolved. Real registration research needs those already-existing public inputs, held-out image landmarks and a fixed evaluator; no new measurement is demanded. Until that closure, induced perturbation is sensitivity only. Relative-field normalization must use the same fixed image-defined ROI/panel denominator across supports; additivity of normalized mass then has a coherent contract. Working-likelihood block-size/correlation/posterior-collapse and all-zero-capture explanations are falsifiers, not calibrated uncertainty evidence.

## Project reuse and completion limits

Reuse the source/ID/patient grouping and allowed-inference checks, leakage/preprocessing boundaries, observation-support utilities, cached features where scale fits, resource/run logs and necessary scientific negative controls. Old spotCLS caches cannot automatically supply fine patch-token evidence. H5/Parquet readers need a fresh compatibility contract; no old runner/card/penalty/unusedbudget is revived. The195audited source/test paths, A1-A3 originals, adverse results and raw/weight/feature provenance remain retained. Previous cleanup removed1,248generated/duplicatefiles17,871,830B; this round does not erase unfavorable work.

Current source reading/search/access deliverables and independent review are completed separately from science. Recommendation is **spatial-response learning first; native-support/registration field conditional second**. Effective method novelty, patient/source advantage, affordability, calibrated distributions, cell-state recovery, independent confirmation and journal-level outcome are unestablished. User final choice and a precise prospective implementation/data/resource protocol precede numerical work.
