# Accuracy package: public-data feasible improvement directions

2026-10-12; D153 / PLAN5.20; source-only investigation. Sole repository: C:/Users/fsy/Desktop/VirtualST_Methods. This package owns only this file, accuracy_sources.jsonl and accuracy_search_log.json. Root owns integration and Git. Requested model gpt-6.1-sol/ultra; no fallback and no independent runtime attestation. No scientific implementation, array decoding, fitting, dataset/model acquisition or server invocation occurred.

## Decision supported by this reading

A feasible accuracy route is to improve **how gene-conditioned predictors learn spatial response**, using public paired H&E/RNA for supervision and H&E plus fixed gene priors at deployment. The literature already supplies strong foundations and useful direct transfers. Publication or generic framework inclusion does not disqualify an effective task-specific improvement. Whether this particular correction produces a consequential gain is unknown.

The most concrete backup here is a **native-count, gene-query spatial-response objective**, paired with an ordinary absolute prediction objective and a contextual image backbone. Its purpose is to make the gene representation predict within-tissue response across unseen patients/sources, rather than merely gene abundance. COAST, DeepSpot-M, GeneQuery, FOCST, HyCLoST and HiST are essential foundations or rivals. Uniform squared pair differences, extra context tokens, a router and a larger encoder alone do not establish a new mechanism. The candidate must beat a simple COAST + gene-query transfer and matched strong predictors.

The primary useful capability would be accurate gene-specific spatial variation at the **declared measured public support** in new patients/sources. This is computational accuracy; no new assay or realized physical assay saving is needed or claimed. Fine-resolution prediction is a separate route requiring existing measured fine-support truth. No universal H&E ceiling is inferred from these papers.

## Actual acquisition and reading

Executed 15 complete search queries in four recorded batches, within40. Twelve source entries cover eight current complete scientific-core reads, one targeted current reread, one selected-Methods read and two blocked full-PDF leads. Three new valid PDFs total20,986,514B: GeneQuery1,744,790B, FOCST2,382,432B, HiST final16,859,292B. No file exceeds20MiB; the80MiB package limit is unextended. Other full reads reuse existing legitimate project PDFs. The first GeneQuery/FOCST network metadata is preserved from actual tool output; a separate original raw HEAD/GET scratch receipt was not retained. The extraction script was rerun and overwrote its scratch new_payload flags with false because files then existed. Extraction reuse and first new acquisition are distinct; the tracked source records report the first acquisition explicitly. PDF magic, bytes, SHA256 and parser pages were actually checked; PDFs, extracts and renders remain ignored/local. These are not uploaded research assets.

Complete science reads: DeepSpot-M main/Methods1-23; GeneQuery preprint1-11; FOCST main1-23; HyCLoST science1-9; COAST science1-9; HiST published main1-9 plus all embedded scientific AppendixA-C13-19; Program-space Diffusion1-10; DriftST main1-10 plus embedded AppendixA-F13-19. Reference sources were not independently verified. Selected crucial figures/tables were visually inspected, not merely extracted. Separate supplements are explicitly unread where applicable. STP-Bench is a targeted current reread despite a historical52-page full-read receipt.

HiST final and cached arXiv files differ in bytes; their scientific main/results/appendix text agrees except resolved citation/publication/reference material. They count once. GeneQuery's renamed IEEE BIBM2025 publication was located in its author's institutional record and official README; only the arXiv body is fully read, so formal-version changes remain unknown.

Phoenix normal official PDF returned429, BRIDGE403, and HisCMCL ordinary official HTML GET403. No bypass/retry/proxy/signed access was used. The normal web tool exposed selected HisCMCL Methods on the official publisher page; this remains partial. A normal IEEE DOI open for GeneQuery's formal version failed. Access errors are recorded, not promoted to reading. This targeted package is not a systematic-completeness or search-saturation claim.

## Source evidence and what changes the design

### DeepSpot-M: strongest gene-conditioned foundation, with a target distinction

[Official v1](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full) was fully read through Methods4.1-4.19. The model combines a pathology image encoder with five modalities of fixed gene representations, modality adapters and a gene-conditioned router/hypernetwork. It trains masked logCP10k MSE on raw and self-distilled targets. The stored molecular priors make prediction of new genes plausible without target-patient RNA. Cross-chromosome/paralogue holdout is more demanding than a random gene split.

The headline gene PCC compares against **k5 RNA-PCA-neighbor smoothed truth**. Test-PCC-ranked topK genes are a separate selection issue. Authors say raw-reference rankings remain stable in Extended Data17/18; those materials were not read here. This cannot establish native raw-count correctness. Fig2 and p19 loss/router/metric equations were visually checked. Denoising can improve a real target, but raw and smoothed truth require different claims and paired evaluation.

The MOSAIC60-sample/5-cohort external assessment uses controlled EGA accession EGAS50000000689 with DAC approval. It is not a default freely downloadable cohort. Lung Xenium zero-shot meanPCC.19, external-slide fine-tuning.38 and target-RNA adaptation.44 have different information budgets. An accuracy proposal should exploit released representations when lawful, rather than assume it must retrain this large foundation model. Exact weights/implementation rights and public source-patient crosswalk remain unknown here.

### GeneQuery: open-gene prediction is feasible, but reported transfer is weak

[ArXiv v1](https://arxiv.org/abs/2411.18391) was fully read, including additive image/gene features, Transformer/MSE formulation and Tables2-4. ResNet50 plus clinicalBERT descriptions supports gene queries at H&E-only deployment. The formal [BIBM2025 lineage](https://scholars.cityu.edu.hk/en/publications/genequery-generalized-gene-expression-prediction-from-histology-i/) is deduplicated; its body remains unread.

GeneQuery uses GSE240429 liver4 slides, HER2+36 slides/8 patients, and HBD68 slides. Table2 ALL PCC is only.054/.051 in liver, .159/.174 in HER2 and.061/.068 in HBD for the two variants; STNet obtains.073 in HBD. Table3 unseen-gene ALL PCC.051/.057/.049 at20/40/60% training genes is nonmonotone. Table4 cross-organ average ALL PCC.038 and between-breast-dataset.069 support an important transferable-response problem, not a proved failure of all gene-query mechanisms.

Slide-based cross-validation does not establish new-patient transfer. Gene-panel selection and filtering boundaries need redoing inside training folds. Original image encoders differ among baselines. Code/data/gene-description paths are available in the official README, but exact license and formal-version behavior are unresolved. A new method must be compared after replacing the weak native image encoder with the same strong frozen encoder used by the candidate.

### FOCST: spatial soft positives and count auxiliaries already exist

[Published PLOS article](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014762), CC-BY, was read completely. It fine-tunes UNI, adds4-neighbor RNA graph context, constructs soft contrastive targets from both image and expression similarities, and uses auxiliary raw-count ZINB/RMSE during training. H&E inference retrieves and averages training expression profiles. This is a credible correction for hard false-negative contrastive pairs; generic spatial soft positives are already an eligible direct treatment.

Table2 HER2 genePCC.139 versusBLEEP.102 is a gene-across-spots endpoint, while patchPCC.648 is a different across-genes endpoint. Table3 patient leave-one-out genePCC.161 forHER2 and.195 forcSCC has wide patient uncertainty. Image N6 is nested in two HER2 patients. Lung has one patient/five sections and cannot by itself validate new-patient transfer. Main text3HER2 images versusTable1 six, and inference k100 versus sensitivity paragraph k8, require code/configuration reconciliation.

Fig3 maps have different displayed color ranges; they cannot establish uniformly calibrated fine structure. Predicted Moran I without a truth/permutation comparison is not molecular validation. SpatialScope cell outputs are pseudo-observations. ZINB is an auxiliary training head, not a demonstrated inference count law. Its3xA10080GB/3-4h author training report makes it a heavier comparator; total feature-extraction cost must be included.

### HyCLoST: useful profile geometry, different gene representation contract

[Official MICCAI paper](https://papers.miccai.org/miccai-2026/0480-Paper3824.html) was fully read. UNI2-h and Geneformer **whole-profile** features are projected to Lorentz geometry. Geodesic contrastive losses and expression-to-image entailment cones guide alignment; inference averages k80 training-RNA profiles. Its RNA embedding is not an individual-gene query and should not be confused with DeepSpot-M's molecular gene priors.

Table1 MSE.899/PCC.431 versusEGGN.953/.371 is encouraging; the comparison againstSEPAL does not remain significant afterHolm adjustment. Table2 Lorentz.899 versusEuclidean1.043 provides a more closely matched geometry control. The26SpaRED datasets use selected spatial genes and processed labels; excluding imputed entries does not turn the rest into raw native counts. Source/patient independence and encoder matching remain unresolved.

Fig2/Table2 and the Lorentz-distance/cone equations were checked. A gene-response route should test a simple strong whole-profile retrieval alternative before assigning gains to gene semantics. Frozen features and a small alignment/retrieval head are plausible rented-compute foundations; actual time and memory were not measured by this project.

### COAST: compulsory strong differential-learning transfer

[Official MICCAI paper](https://papers.miccai.org/miccai-2026/0178-Paper5249.html) was fully read. Frozen UNI features, local/global context type FiLM and a Transformer feed absolute-expression and independent signed-difference heads. The model minimizes absolute MSE plus target-context difference MSE. The official page reports no submitted supplement; [author README](https://github.com/QuIIL/COAST) was read, including CC-BY-NC4.0 code restrictions.

Table2 differential weight1 givesPCC.4262 versus.3785 without differential training; weights.5 and2 give.3762 and.3914. This is direct evidence that relative supervision can help this setting. The experiments use fixed128Moran-selected genes andTPM/log1p labels across7SpaRED datasets, with original unequal baseline encoders. Missing strong competitors and unverified patient mapping limit the transfer claim, not the usefulness of the idea.

A context/difference-loss candidate must retain ordinary COAST and **COAST with the same gene-query head/encoder**. For a consistent point predictor, uniform pair MSE can collapse to centered MSE. A new equation expressing that identity is not a new method. Here the possible improvement is an observation-aware, heterogeneous-panel, unseen-gene response behavior, which must survive a direct transfer comparison. Source publication is a foundation, not a veto.

### HiST: efficient context foundation, no demonstrated new-patient guarantee

[Published ICML2026 landing](https://proceedings.mlr.press/v306/wu26bn.html) and its linked final PDF were read, including all scientific appendices. The sparse lattice encoder uses shifted windows, four-child coarsening, observed-child pixelshuffle and skip connections. H&E-only global calibration tokens operate at the bottleneck. This is a practical context foundation; sparse computation is relevant when large support makes full-slide context expensive.

Table2 reports averagePCC.59 versusSTFlow.54 andR2.34 versus.27. Table1's.10s training/.07s inference per slide and1.21GB allocated/1.38GB reserved concern **precomputed-feature head processing**, not total H&E-to-expression cost. Specific hardware was not found despite an appendix pointer. Fourfold slide-ID splits across11cohorts do not establish source/patient leaveout. Single-key calibration mathematically broadcasts one constant; source clustering cannot alone separate technical nuisance from legitimate organ biology.

The current [official README](https://github.com/wwyi1828/HiST) defaults to three global tokens and architecture111-21, whereas the paper discusses a single token. It supports precomputed features or raw-image frozen/LoRA/full modes. Its training gene-mean bias initialization should be matched in simple baselines. Fine prediction at unmeasured locations is future work in the paper, requiring measured public fine-support truth. The backbone can be reused without claiming its architecture is newly invented.

### Program-space Diffusion: genuine cost opportunity, representation changes obscure accuracy

[ArXiv v1](https://arxiv.org/abs/2608.14330) was fully read. Training-fold cNMF yields20programs; H&E-conditioned1000-step diffusion predicts activations and reconstructs through a fixed basis. NB Pearson residuals withtheta100, clipping and shifting define the transformed target. Held-out-patient NNLS is an oracle, not a deployable H&E prediction.

AtG2000, Table1 allPCC is.209 forlog-STEM,.048 forPearson-STEM,.054 forprogram and.184 forNNLSoracle. These numbers show the normalization/representation matters; they do not demonstrate raw native-count superiority. Best50 genes among larger candidate vocabularies can improve through selection. Compare the same prespecified common genes, and evaluate all genes separately. Fixed programs cannot express an unseen biological program absent from their basis.

Author H100 timing approximately83min gene training versus8min program training is a useful cost lead, but cNMF/encoder/inference/full cost must also count. The text's36min/1000steps conflicts with1.7iterations/s; no precise inferred time is adopted. Fig1/2 were visually inspected. Low-rank generation is an eligible improved-cost direction if useful accuracy survives strong low-rank deterministic/direct-transfer controls; not evidence that generic diffusion is required.

### DriftST: one-step point prediction and postprocessing must be separated

[ArXiv v1](https://arxiv.org/abs/2607.04740) was fully read, including AppendixA-F, Algorithm1 andFig6. Its conditional drifting objective uses dropout copies and historical negatives, alongsideCONCH+UNI2, context-modulated gene coexpression, gene FiLM and auxiliaryZINB. AppendixD disables dropout at inference and returns one deterministic prediction. Histogram/UMAP similarity does not establish a stochastic calibrated conditional distribution.

Reported largeHER2/kidneyPCC.757/.387 are from one named test slide each. XeniumBC/COAD folds are five spatial bands of one section. CellBCMSE.184 versusM2ORT.163 illustrates metric tradeoffs. Gene-panel fitting and source/patient crossing remain uncertain. A local context-gated molecular prior is already present and is a useful strong control.

The [official README](https://github.com/yyh030806/DriftST) states inference applies a per-gene affine variance calibration using training statistics by default; --no-variance-postproc disables it. Match that inexpensive postprocessing in every comparator before crediting a generation mechanism with variance fidelity. Author RTX4090 training approximately7h perCOADfold/35h forfive bands makes a single-GPU implementation plausible; those are author reports, not current rental availability or a total-cost guarantee.

### STP-Bench: matched strong baselines and sources matter

[STP-Bench](https://arxiv.org/abs/2609.05956) was targeted-reread at pages4-6,9-10,16-19,21-22; Fig5p16 was inspected. A historical full52-page receipt remains separate. MatchedUNI2 linear prediction is highly competitive, while TRIPLEX/DeepSpot multiscale approaches are strong. Source/institution and cross-tissue transfer lose accuracy in author results, and adding further cancer types can harm a breast target under common genes. These support a significant transfer problem, without establishing an image-information ceiling.

Public PRAD2patients/23slides and privateMGB8patients/8slides do not make the whole benchmark freely public. Visium112um image patches versus55um capture disks andXenium100um bins represent different observation supports. Dataset names, slides and platforms cannot substitute for source-patient mapping. Learned gene selection must be fitted inside the appropriate training boundary.

## One specific accuracy backup: gene-query spatial-response learning

**WHY.** Existing open-gene predictors can use molecular semantics yet retain weak cross-organ/unseen-gene spatial results. Strong differential supervision improves fixed-panel prediction in COAST. Whole-profile alignment/retrieval and large gene-conditioned foundations offer stronger comparators. A correctable hypothesis is that global abundance and technical source variation dominate the query objective, leaving insufficient supervision of each gene's within-tissue response. This is a source-supported hypothesis, not a repeatedly reproduced project defect.

**WHAT.** Predict a queried gene's expression field from H&E at existing public measurement support, with no target RNA, reference labels or target-derived normalizer at deployment. Separate a learned gene-abundance component from an H&E-context-dependent response component, but do not call the decomposition identified biology. The desired improvement is new-patient/source spatial accuracy including held-out genes, with absolute error and total computational cost guardrails.

**HOW.** Keep the ordinary absolute-expression training objective. Add an observation-aware response objective for training pairs at known native support. A useful first direct formulation conditions a gene's pairwise count allocation on its observed training pair total:

`N_ijg = Y_ig + Y_jg;  Y_ig | N_ijg ~ Binomial(N_ijg, sigmoid(log rho_ig - log rho_jg + known training exposure offset)).`

Here `rho` is produced by image context plus a shared gene-query map. Under independent Poisson observations and a common multiplicative pair nuisance, the gene intercept/common factor cancels from the allocation probability. This is a known statistical identity, not a new theorem. Its potential task-specific value is training transferable molecular-query responses with heterogeneous gene panels and count-dependent information, rather than uniformly regressing smoothed differences.

The exact binomial law fails under general independent NB overdispersion or unequal unknown spot capture. A beta-binomial or weighted working likelihood requires a separately stated noise assumption; it is not automatically the conditional law of the paper's ZINB heads. Target-patient library totals cannot enter inference. Pair/support/technical effects can still confound response. Do not claim recovered latent expression, nuisance invariance, calibrated count distribution or cell state from the cancellation argument. A simple pair objective may be enough; that result would be a useful direct-transfer improvement, accurately labeled.

This is presently a concrete task adaptation, not an established distinct algorithm. Its mathematical building blocks are known. A material accuracy improvement under the user's D153 standard remains eligible; an exact renamed predictor would not be a new contribution. The implementation choice is deliberately open: a frozen strong encoder with COAST-like context is the least expensive mechanistic comparison; a HiST context backbone can test whether the same response correction scales. Use readily available lawful gene priors first, rather than retraining a transcriptome foundation model. The query head must actually change cold-gene behavior and survive abundance-only explanations.

**Strongest mandatory comparators.**

- Same strong encoder, fixed-panel linear/MLP, gene-mean initialization and the same training-stat affine postprocessing; sample-balanced ERM and a simple source-robust training treatment where relevant.
- COAST; COAST + the exact same gene-query head; simple centered/residual MSE; pair-MSE/query direct transfer; ordinary Poisson/NB query regression with training-patient/gene intercepts and a conditional-Poisson/binomial query head as a direct statistical transfer. These isolate the count/support information correction from mere differential supervision and capacity.
- GeneQuery with the matched strong encoder; DeepSpot-M or its applicable released backbone/head; strong multiscale TRIPLEX/DeepSpot/HiST. FOCST/HyCLoST retrieval remain strong matched-reference alternatives.
- Shared-panel MoLF, when a legitimate implementation is available, with matched information and compute. Root owns its full published audit; this package does not count MoLF as a ninth full read.
- Constant, random and shuffled gene representations; abundance-only gene intercept; a version without response objective; response objective with the same pair selection and matched loss budget. These distinguish semantics, extra supervision and pair sampling.

**Decisive falsifier.** Before broad tuning, the source-supported problem must reproduce on native declared targets under strong matched controls and patient/source grouping. If replacing descriptions with constants/random embeddings retains the proposed cold-gene spatial gain, the semantic-response explanation fails. If COAST + gene-query or centered/direct pair training explains the entire gain, credit direct transfer and do not claim a novel observation-aware mechanism. If no independent-patient/source gain remains, or the method sacrifices absolute error/rare-region accuracy for PCC, stop or narrow this route. A heldout patient is the inference unit; spots/genes/seeds do not create more patients. No arbitrary inherited10% gate is adopted.

## Public-data and rental-compute feasibility

The recipe requires public paired H&E with count measurements and source-patient identities. cSCC/GSE144240, genuinely distinct public kidney patients/sources, and audited HEST/SpaRED subsets are leads, not confirmed independent evaluation sets in this package. The data agent owns exact current availability, rights, physical support and crosswalk checks. A first comparison can use existing public coarse support; no new molecular assay is necessary. A second independently sourced same-organ cohort is needed before a source-transfer claim. A heldout gene panel is a separate axis and cannot substitute for independent patients.

All8HER2ST author individuals are repeatedly adaptive project development material; current metadata does not create clean confirmation. MOSAICcontrolledEGA is excluded from the default public plan. CELLO/HEST republished serial sections and benchmark slide splits require source-patient crosswalk reconstruction; root/data package owns those detailed receipts. Pathology encoder pretraining overlap remains unknown unless separately verified.

A fixed encoder plus small query/context head is a plausible first rented-GPU workload. Author reports range from small precomputed-feature heads to3A100 training; actual local feature extraction, memory, wall time and total rental cost are unknown. No current price/GPUavailability claim is made. Before any fit, freeze an actual data subset, same baseline information/encoder/labels/tuning, gene fitting boundary and a fresh finite run/compute protocol. This source investigation grants no scientific execution allowance.

## Integration limits and reusable foundations

The accuracy backup can integrate with root's native-support observation/capture route if one coherent primary capability is chosen. Do not stack all methods into a new architecture. COAST supplies a strong differential baseline, HiST an efficient context backbone, DeepSpot-M/GeneQuery open-gene semantics, FOCST/HyCLoST a reference-alignment alternative, Program-space Diffusion a low-rank cost alternative and DriftST a deterministic distribution-matching/postprocessing control. Published methods remain eligible to improve. An exact reparameterization should be labeled accurately and compared as the same estimator.

No scientific efficacy, formal novelty, general biological interpretation, untouched confirmation, pretraining nonoverlap, native calibrated generation, cost saving or journal-grade result is established. The concrete deliverable is a traceable hypothesis with public-feasibility dependencies and strong falsifiers. The integrated final mainline remains the user's choice after root's reviewable recommendation.
