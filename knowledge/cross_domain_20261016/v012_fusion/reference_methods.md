# Fitting-only reference correction: three original lineages

2026-10-17 / D234 / LITERATUREV003 bounded retrieval reading. Scope: BLEEP,
OmiCLIP/Loki PredEx, and BRIDGE Histo-ST. This closes selected Methods/code gaps;
it is not an exhaustive novelty search or a reproduction. No author code, models,
biological inputs, fitting, tests, GPU/server work, or scientific outcomes were run.
Machine-readable sources, hashes, depths and access failures:
`literature/cross_domain_20261016/v012_fusion/reference_sources.jsonl`.

## Decision-relevant result

Reference-expression retrieval, shared image/RNA embeddings, direct image regression,
and auxiliary reconstruction are established foundations. BRIDGE is particularly
close to a combined direct-prediction/embedding framework. The proposed distinction
must rest on the actual native-count mean, support mapping, fully gated reference
corrections, mean-preserving correlated law, and grouped predictive-risk rule. The
present reading establishes these differences from the inspected paths, not their
novelty across all literature or their scientific benefit. All three focal
H&E prediction/retrieval paths can predict without query RNA. Preprocessing,
evaluation-panel selection, scoring wrappers, and molecular reference access are
different boundaries and must be reported separately.

## Identity and exact versions

| One study lineage | Live original version and code | Reading increment and remaining gap |
| --- | --- | --- |
| BLEEP, Xie et al. | NeurIPS2023; DOI `10.52202/075280-3095`; arXiv `2306.01859v1` 2023-06-02 / `v2` 2023-10-27. Official code commit `23959670c7407510c1716a173184bdcc18833a35`, 2024-10-22. | Original proceedings PDF Methods pp3-5, original arXiv Methods, current data/preprocess/train/inference paths. p5 equations/Algorithm1 visually checked; supplement not newly read. Not an author-result reproduction. |
| OmiCLIP / Loki PredEx, Chen et al. | Nature Methods DOI `10.1038/s41592-025-02707-1`, published 2025-05-29. Research Square `10.21203/rs.3.rs-5183775/v1` is explicitly linked by Crossref `is-preprint-of` and reverse `has-preprint`: one study, despite title variation. Code `c6d3eed94dc18c5c19a10120828578d5a09d5347`, 2025-06-03. | Author-institution-hosted published PDF Methods pp16/18-19; Eq16 pixels checked; full small PredEx function and case-study code; selected preprocessing/encoding utilities. Fold-generation, fine-tuning, similarity-cache construction and patient grouping are absent from this public PredEx example. Supplement not newly read. |
| BRIDGE Histo-ST, Liang et al. | bioRxiv DOI `10.64898/2026.05.05.722971`, API returns v1 dated 2026-05-08 and `published=NA` on access. Code `7f01aa72291710a0e2fcc70129806cf2e358033f`, 2025-05-20, predates that preprint. | Original abstract/selected indexed body plus current official model, loss, preprocessing, bank extraction, ST/scRNA retrieval and direct-prediction scripts. Main PDF/JATS blocked; supplement unread. Code/paper correspondence is not fully established. |

Primary identity links: [BLEEP proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/df656d6ed77b565e8dcdfbf568aead0a-Abstract-Conference.html),
[OmiCLIP formal paper](https://doi.org/10.1038/s41592-025-02707-1),
[BRIDGE Histo-ST preprint](https://www.biorxiv.org/content/10.64898/2026.05.05.722971v1.full).
The separate BRIDGE panel-completion paper DOI `10.4208/csiam-ls.SO-2025-0032`
requires measured spatial shared genes and an scRNA reference; it is a different
task and is not counted as this focal Histo-ST study. Its earlier registry
locator is `literature/direction_discovery_20261012/root_sources.jsonl:9`.

## BLEEP: what actually enters retrieval

The paired image/expression model learns a shared embedding with a similarity-
adjusted symmetric contrastive loss. The inspected implementation builds
`T=softmax((E_x E_x^T+E_h E_h^T)/(2*tau))`, then averages cross-entropies for
`E_x E_h^T/tau` and its transpose. The public notebook projects query **images**
and reference **expression**, normalizes both for cosine top-k search, and defaults
to averaging 50 reference Harmony profiles. This occupies the core idea of
molecular information transferred through image-conditioned reference weights.
Locators: [models.py:23-43](https://github.com/bowang-lab/BLEEP/blob/23959670c7407510c1716a173184bdcc18833a35/models.py#L23-L43);
`BLEEP_inference.ipynb`, extracted code L115-177, L213-281.

The notebook sets query=slice3 image embedding and keys/values=slices1,2,4. Its
`expression_gt=slice3` is used after prediction for evaluation; it is not a retrieval
feature. The training script concatenates slices1,2,4 and randomly splits their
spots 80/20 for contrastive checkpoint selection. This does not establish
independent-patient selection. More importantly, original Methods3.1 and the
preprocessing notebook include all four slices in HVG union and Harmony before
holding out slice3. This is a documented fitted-preprocessing boundary violation
for a strict inductive reimplementation; no effect size or changed ranking is
measured here. Four consecutive sections are not demonstrated four independent
donors. Locators: original PDF pp3-4; [BLEEP_main.py:32-59](https://github.com/bowang-lab/BLEEP/blob/23959670c7407510c1716a173184bdcc18833a35/BLEEP_main.py#L32-L59);
`preprocess.ipynb` extracted L15-66, L73-108.

Units are normalized/log-transformed, Harmony-corrected expression coordinates,
not raw captured counts. The reference-only mean cannot reconstruct an absent
reference state by convex interpolation alone; this is an algebraic limitation of
the nonnegative mean rule, not an observed failure on an OOD cohort. No learned
whole-path reference gate, jointly trained H-only fallback or count covariance
loading appears in the inspected BLEEP paths.

Version caveats matter: the paper describes 150 epochs and Euclidean retrieval;
current training defaults to four epochs and the notebook uses cosine top-k.
Paper Algorithm1 indexes `H_v` despite the surrounding expression-key description;
its printed temperature placement differs from current code. p5 pixel inspection
confirmed these are source differences, not extraction artifacts. Do not call
current defaults a reproduction of the paper's full recipe.

## OmiCLIP: weighted profiles, with a thin prediction wrapper

OmiCLIP represents reference RNA by sentences of 50 highest-expressed gene symbols
and contrastively aligns them with images. Formal PredEx Methods say each fold
fine-tunes on the training set for ten epochs, encodes training RNA with the fitted
text encoder and validation H&E with its image encoder, and predicts
`yhat_i=sum_{r in train} s_ir*y_r / sum_{r in train} s_ir` (Eq16). Thus training RNA
is legitimate reference information, while query RNA is unnecessary for this
prediction operation. Original PDF pp16/18, Eq1/Eq16; [published paper](https://doi.org/10.1038/s41592-025-02707-1).

The exact public implementation performs only matrix multiplication and row-sum
division. It does not impose positive weights, check zero/small denominators,
exclude identities, fit normalization, construct the similarity matrix, or validate
its ancestry. Raw cosine weights can be signed; do not silently reinterpret this
as softmax or a convex mixture. The demo loads precomputed similarity and training
expression arrays; validation RNA is loaded for display/scoring and top300 gene
selection. That wrapper's presence does not make RNA a predictor input, and its
omitted construction does not prove leakage. Locators:
[predex.py:5-22](https://github.com/GuangyuWangLab2021/Loki/blob/c6d3eed94dc18c5c19a10120828578d5a09d5347/src/loki/predex.py#L5-L22);
`docs/notebooks/Loki_PredEx_case_study.ipynb`, extracted L14-44;
`src/loki/preprocess.py:10-48`, `src/loki/utils.py:44-97`.

The formal Methods select the 300 top-expressed genes from each validation set;
this is an evaluation/panel boundary, distinct from the core predictor. The
reported tenfold procedure does not specify a donor/alias grouping in the inspected
passage. Pretraining/evaluation patient overlap is unresolved. Curation normalizes
counts while retaining some TPM/FPKM profiles unchanged; the demo's cached value
matrix has no auditable normalization-generation code. Therefore its numerical
MSE cannot be equated to native raw-count MSE, and bank values cannot be assumed
unit-compatible with a new assay. No complete gated fallback or count-law branch
was found in this scoped API. No claim is made about all Loki functions.

## BRIDGE: closest inspected regression-plus-embedding foundation

Current official BRIDGE has an image-to-gene linear decoder, paired contrastive
alignment, masked-gene reconstruction and optional self-supervision. Its so-called
image-to-gene generative loss is ordinary MSE to the preprocessed profile. This
already combines direct prediction and molecular auxiliary learning; those generic
ingredients cannot carry the new contribution. Current config gives the two
regression/reconstruction weights .01, with other losses separately weighted;
these are source defaults, not evidence of an optimal or matched budget.
Locators: [BRIDGE_model.py:185-210,316-348](https://github.com/tracy666/BRIDGE/blob/7f01aa72291710a0e2fcc70129806cf2e358033f/BRIDGE_code/models/BRIDGE_model.py#L316-L348),
`config/BRIDGE.yaml:16-40`, `models/base_model.py:43-67`.

The direct prediction function computes `decoder(image_encoder(image))`; the
batch's RNA is appended separately as scoring ground truth. Reference inference
instead queries a KDTree of gene keys with image embeddings, then averages the
selected reference values with `softmax(1-distance)` or an unweighted mean.
These are two legitimate inference modes. The inspected ST route selects only
`train_df` entries and explicitly removes the query's exact `patient_dir`.
Nominal split CSVs contain 290 training, 16 test and seven few-shot directory rows,
with zero exact train/test name intersection. Directory IDs are not a verified
cross-source donor/serial-section crosswalk. The scRNA pool is organ-selected and
does not supply a donor-identity exclusion audit. Locators:
`Part1_Prediction/BRIDGE/multi_organ/multi_organ_BRIDGE_multi_organ_setting.py:140-160`;
`st_retrieval_step0.py:47-115,139-149,193-205`;
`st_retrieval_step1.py:122-164,268-280`;
`sc_retrieval_step1.py:122-164` (short local filenames map to exact original URLs
in the source ledger).

Targets and reference values are `X_binned`, produced after total normalization
to 10,000, log1p, and 51-bin preprocessing. They are dimensionless profile bins,
not raw molecules/counts; borrowing its MSE or directly averaging its bank into
native count means would change the estimand. The gene-list builder includes
downstream-task data when collecting gene intersections and expression summaries;
HEG/HVG panel selection is consequently not demonstrably fit-only. Its fixed
biomarker list is a separate branch. Preprocessing on a combined container alone
does not establish that every transform leaks fitted information: scGPT's invoked
implementation/version was not audited here. Locators:
`step6_generate_dataset_inputs.py:168-207`;
`step4_find_gene_union.py:24-80,94-130,135-223`.

The README shows normalized projected keys, but the current ST-bank extraction
function omits L2 normalization and, for MLP RNA, returns the gene feature without
`forward_head`; the model's training forward uses both projection and normalization.
With current config output512/latent128 this is a concrete static mismatch pending
an author-compatible version/config, not a tested runtime failure. The extractor
binds checkpoint49 into an epoch-labelled cache, which is reasonable for a fixed
model; it does not implement refresh during subsequent parameter learning. Do not
accuse this fixed inference cache of being stale merely because it is cached.
Locators: `2_0_save_st_dataset_embedding/BRIDGE/multi_organ/step0_save_BRIDGE_st_embedding_multi_organ.py:34-76,204-241`;
`backbones/encoders.py:55-69,243-285`; README retrieval example.
Neither inspected direct/retrieval path implements the proposed learned conditional
gate that removes every reference-dependent mean and loading route. BRIDGE does
offer a separate direct path; this is useful prior fallback capability, without
evidence that it trains/calibrates the proposed conditional fallback rule.

## What the new task-specific construction must make real

The following are project deductions/implementation obligations from D234, not
claims that the three papers prove them or that the combination is globally new.

1. **Learn native scale; transfer dimensionless information.** Retrieve normalized
   molecular embeddings/profiles, then predict positive atomic `m(H,R)` and
   native `mu=W*m`. Do not restore query depth from query RNA or average raw values
   across incompatible areas/assays. W's initial same-protocol image-bag support
   does not identify physical cell truth or cross-assay capture kernels.
2. **One complete fallback.** Every reference-conditioned correction in mean and
   `L` must share the enabled/disabled state. Missing/disabled bank gives exactly
   the same computation as the trained no-reference path. Drop the reference at
   training time through this exact path. An ungated residual, normalization
   statistic, gate input, or loading can defeat a nominal `eta=0` fallback.
   Penalize actual correction/loadings, since `eta*c` is rescaling-ambiguous.
3. **Current keys and honest identity boundaries.** For trainable image-key
   projections, recompute `P_theta(k_base)` from permitted saved base keys at the
   current theta, or declare/charge a bounded refresh schedule. Persist final
   bank+projection+panel/transform identity together. At each inner fitting
   boundary rebuild bank and learned preprocessing without inner-held patients;
   exclude the query training patient's full conservative alias/source group
   from bank access. This reference exclusion does not forbid using that training
   patient's RNA in its supervised loss. Final fixed-bank inference is legitimate
   once the final model is fixed; cached keys from another theta are a different
   computation. These are stronger explicit contracts than the inspected wrappers.
4. **Separate mean risk from stochastic structure.** With bounded loadings and
   `lambda_jg=m_jg*exp(L_jg*z-.5||L_jg||^2)`, the project's prior-predictive mean
   is `W*m`. This differs from interpolating reference expression or using a
   posterior RNA latent as the point estimate. Raw native MSE supervises that
   deployment mean directly; the proposed Gaussian/allocation likelihood bound is
   auxiliary. PLN, exponential-moment centering and variational learning are known
   foundations; this retrieval slice does not prove a new theorem or audit the
   companion bound. Gamma=0/reference-off controls remain necessary to attribute
   a useful increment, without imposing a new primary gate or arm/card choice.
5. **Bounded grouped D selection and failure scope.** Choose a few sharing/joint/
   reference strengths by prediction on other fitting-patient groups, using their
   RNA only for risk scoring. Rebuild all fold-learned objects, then final-refit
   and charge every inner/final fit. This is ordinary predictive-risk model
   selection made task-specific, not novelty by itself or independent confirmation.
   A learned gate does not certify OOD, reference completeness, calibration, or
   recovery of an H-invisible state. A missing state can produce a confident wrong
   retrieval; a fallback must be trained and evaluated under that condition.

The useful scientific discriminator remains an actual gain from these mechanisms
at matched image input, patient split, panel, support, reference information and
reasonable fitting opportunity. No such gain was tested in this reading.

## Source handling and STOP receipt

BLEEP code is Apache-2.0; its arXiv page states CC-BY4.0. OmiCLIP published PDF and
Crossref state CC-BY4.0; `src/LICENSE` is BSD3-Clause even though GitHub's root
license field is null. BRIDGE's API says `cc_no` and no repository-wide license is
identified; its vendored StainTools license cannot be assigned to the whole project.
Use algorithm descriptions with attribution; no author source was imported into
the new learner. Papers/code snapshots remain in ignored
`work/cross_domain_literature_20261016/v012_fusion/reference/`.

Nature's direct page returned a client challenge. The author-institution PDF was
read instead. bioRxiv full HTML/PDF/JATS access failed (403/429); API abstract,
prior selected indexed reading and official code were used with their depths
separated. Initial paper-size caps and Windows long-path download failures were
resolved by bounded PDF acquisition/short cache aliases; retained logs preserve
those failures. No claim of complete main/supplement reading is made.

COMPLETE_STOPPED: exactly three focal study lineages; new source queue closed.
All this helper's writers/downloaders/processes stopped at delivery. Only this MD,
the assigned JSONL and the assigned ignored reference work subtree were written;
canonical files, old frozen packets, common indexes, Git and remote state untouched.
