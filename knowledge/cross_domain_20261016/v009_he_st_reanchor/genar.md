# GenAR: original H&E-to-ST mechanism reanchor

2026-10-17; D210; one lineage, source-only. Owner: literature V002 delegate
`/root/genar_methods`. No scientific data, pixel, feature, model, weight, import,
training, configuration freeze, inference, or test execution occurred. All v001-v008,
canonical records, indexes and Git were preserved. This is an implementation-decision
reading, not a reproduction or an efficacy result.

## Decision supported by the reading

Retain GenAR as a constructive example of **training-only molecular structure shaping
an H&E-only decoder**, with coarse auxiliary targets and a gene-conditioned head.
The useful idea is stronger than attaching an independent scalar head to a cached
image vector. Its reported gains, however, do not establish that integer output,
soft-token smoothing, hierarchy, or a count likelihood are interchangeable. The
current implementation uses a smoothed categorical objective and greedy count
readout; it does not automatically estimate the raw conditional mean or absolute
molecule abundance. Our next decoder must state that estimand and use a matching
proper score, while preserving the hierarchy as a matched comparator.

This reading materially upgrades the old `literature/mechanism_n1_b06.md` code-depth
gap: official core/training/preprocessing/inference source is now commit-pinned and
read. It **does not close the final journal full-text gap**.

## Source identity, depth and legal boundary

| Source | Identity and actual depth | Boundary |
|---|---|---|
| [Preprint v1](https://arxiv.org/html/2510.04315v1) | arXiv:2510.04315v1, submitted 2025-10-05. Reused existing HTML/main/supplement caches; reread methodology Eq1-5/Algorithms1-2, experimental preprocessing/metrics and Tables1-4, Appendix A tables and Appendix D implementation. | Gene-list memberships and visual pixels were not audited. arXiv HTML displays CC BY 4.0. No PDF downloaded this slice; abstract metadata reports 45,478 KB source package/PDF submission size, so the lawful small-text HTML cache sufficed. |
| [Journal landing](https://www.sciencedirect.com/science/article/pii/S1361841526003014) | DOI `10.1016/j.media.2026.104232`, PII `S1361841526003014`, Medical Image Analysis 114, 104232 (2026). Full, `/abs/`, and `/pdfft` access each returned HTTP403 through web. | Search index exposes final text fragments, including Gaussian soft-token KL, but fragments are **location leads only**; no final Methods/table extraction or claim of equivalence with v1. No final PDF/body held locally. |
| [Official code](https://github.com/oyjr/genar/tree/15ed137010f97dcfc3a203ea924562125a52629d) | Lower-case `oyjr/genar`, main commit `15ed137010f97dcfc3a203ea924562125a52629d`, author/committer date 2026-09-02T16:56:51Z; parent `223a0a6b0e3601c63387b47e946d258f9c15fa0d`. Twenty-three small source/document files cached and statically read at the relevant functions. | Current released implementation, not byte evidence of the final experiments. MIT, Copyright 2026 Jiarui Ouyang. Dataset/UNI terms separate. No downloaded code executed; no checkpoint fetched. |

All cache/code hashes, source URLs, actual access failures and read-depth claims are
in `literature/cross_domain_20261016/v009_he_st_reanchor/genar/`. Full paper/source
text remains ignored under `work/`. GitHub tree/API metadata and 23 immutable raw
URLs were acquired on 2026-10-17. API commit metadata verifies the source pin, not
scientific reproducibility. No release tag or exact final-paper training checkpoint
was authenticated. The arXiv abstract currently lists only v1; that fact does not
make the journal article identical.

## Observation and information contract

**Measured object.** v1 predicts a vector of 200 selected native spot counts from a
224x224 pixel H&E patch and 2D spot position. HER2ST is legacy spot ST (paper says
100 um diameter); PRAD, kidney and mouse brain are Visium (paper says 55 um).
Appendix ccRCC describes 112x112 um spatial areas; this is not a harmonized common
spot geometry. These are captured assay counts, with capture depth/noise and mixed
cells, not an identified number of all molecules or a cell-resolution truth. The
model neither estimates the assay capture operator nor unmixes cells. Gene-scale
refinement does not increase physical spatial resolution.

**Current loader.** `hest_dataset.py:239-281,380-424` reads selected genes from
`adata.X` in `.h5ad`, preserves the curated ordered panel, rejects missing genes,
nonfinite/negative/noninteger values (tolerances explicitly in code), rounds legal
near-integers and clips discrete targets to `[0,C]`, default `C=2000`. Vocabulary
has `C+1=2001` symbols including zero. There is no separate missing symbol; a zero
is an observed valid count token. No library normalization is applied to discrete
training targets. Counts above cap alias to 2000; neither an overflow category nor
tail extrapolator is present. Calling this lossless raw-count tokenization is only
valid inside the cap. The loader separately retains untruncated selected-gene
counts for diagnostic scoring. Continuous-control targets are instead
`ln(1+10,000*count/sum_selected_panel_counts)`, so their target and information use
must be stated separately.

**Fit versus deployment.** Training RNA determines count supervision, pooled coarse
targets, and gene ordering. The neural predictor receives one spot's cached H&E
feature and position. Validation/test prediction pass removes `target_genes`
before calling the network; a second teacher-forced pass computes loss separately
(`model_interface.py:83-129`). Thus loss calculation is not evidence of prediction
leakage. The published CLI still loads target `.h5ad` to define locations, order and
evaluation, so it is not a turnkey RNA-file-free deployment interface; the predictor
graph itself has an H&E-plus-declared-location-only path. Coordinates/spot grid must
be supplied or constructed from image independently at deployment. The current
continuous-control *raw diagnostic inversion* uses observed target panel depth
(`inference.py:407-424,613-617`); that diagnostic cannot be used as H&E-only raw
prediction. The discrete branch does not use that inversion.

## Image representation and learned fusion

v1 uses UNI, a pretrained 1024-dimensional patch representation. Current
`extract_embeddings.py:179-250` loads UNI separately, calls `eval()` and
`torch.inference_mode()`, and saves per-spot embeddings in AnnData row order. The
downstream decoder learns no pixels or encoder weights. The crop defaults to
224 full-resolution pixels; `--patch-size=0` can use spot metadata diameter with a
scale multiplier, and WSI boundaries are black padded. A common pixel width alone
does not establish equal microns or equal biological support across slides.
UNI weights/features are not distributed with the repository; their terms and
possible pretraining overlap remain unverified in this reading.

`ConditionProcessor` (`gene_genar_transformer.py:296-408`) learns an image
LayerNorm/MLP and a separate coordinate MLP plus sinusoidal x/y encoding, concatenates
them and projects to a conditioning vector. Coordinates are min-max normalized
**over the complete slide's supplied locations**, independently per coordinate
axis. This uses slide geometry, not RNA values, but changes under crop/support
changes and is not a physical-distance encoding. AdaLN conditions each Transformer
block/head. A learned per-gene identity embedding is pooled into coarse group
identities and FiLM applies `gamma(e_g)*hidden+beta(e_g)`.

The released entrypoint is width512/layers8/heads8/MLP ratio3; v1 describes width768.
Do not mix these in a parameter or FLOP comparison. This is per-spot gene decoding,
not a spatial Transformer across neighboring spot images. Spatial context in the
inspected core is the position and patch feature; gene dependencies cannot supply
image information absent from that feature.

## Gene hierarchy, count tokens and actual objective

Let `pi` be the fitted gene permutation, `c_g=min(Y_g,C)`, and `d=(1,4,8,40,100,200)`.
Current grouping code (`gene_clustering.py:43-114,128-269`) loads **configured
training slides only**, represents each gene by its raw-count profile across all
training spots, z-scores each gene across those spots (constant profiles become
zero), k-means into four major clusters, then refines groups larger than10 into
`max(2,floor(size/12))` subclusters, seed42/n_init10. Genes are appended by major
cluster/subcluster and original within-subcluster index. This is a learned ordering,
not a causal gene network. Subsequent decoder groups are contiguous **equal-width
bins of that order**, which need not coincide with variable-size k-means clusters.
The transition40→100 is not a nested partition refinement; upsampling assigns each
fine position to `floor(j*40/100)`.

The default clustering entry uses validation/test exclusions in `src/configs.py`
and saves ancestry metadata. That supports default **code behavior**, not the
ancestry of a pre-existing released gene list. The upstream top200 highly
expressed/highly-variable panel's fitting boundary is not reconstructed by the
inspected source; docs reuse the checkpoint-paired panel. Custom training splits
must also update/rebuild clustering with the same exclusions: main CLI overrides
do not by themselves prove that the separate preprocessing was refit. The fixed
test slide is excluded, but same-patient slides are not grouped by any patient ID.

Coarse target at scale k is `a_k=AdaptiveAvgPool1d(c_pi,d_k)`, a **group average**,
not group RNA total. For nonfinal scales the exact source soft target is

`q_k(v|a)=(1-r)*1[v=floor(a)]+r*1[v=ceil(a)], r=a-floor(a)`.

The implementation adds both masses when floor=ceil, preserving integer/zero
targets. This is neighboring-integer interpolation, not unspecified temperature
smoothing. Teacher-forced prior coarse history uses ceil only when `r>0.5`, otherwise
floor. At training time current positions initialize from previous **predicted
argmax embeddings**, whereas cumulative history uses rounded **true** coarse
targets. First scale positions are zero; final positions mix 0.7 upsampled embeddings
with 0.3 gene identities. Each scale appends position/scale embeddings and performs
one causal Transformer pass, predicting all current positions together. Earlier
initialized positions can be attended, but actual current-scale emitted counts
are not fed into later current positions during that pass.

For the final scale the current official code is explicit
(`multiscale_genar.py:580-657`):

`q_y(v)=exp(-(v-y)^2/[2 s(y)^2])/sum_(t=0..C) exp(-(t-y)^2/[2 s(y)^2])`,

`s(y)=alpha*y+beta`, `L_K=KL(q_y || softmax(logits))`.

The **entrypoint** alpha is0.01, beta1; the class constructor default alpha is0.1.
The exponent squares `s`, so `s` is a standard deviation, not a variance.
The source maps legacy `final_loss_mode='gaussian_nll'` to `'gaussian_kl'` with a
warning. This differs materially from v1 Algorithm1/Eq4-5 prose, which describes a
Gaussian NLL on a CountHead prediction with variance `alpha*mu_hat+beta`. Do not
transcribe v1's NLL as the current categorical KL, nor assert a final-paper
equivalence without final text.

Both KL implementations use `batchmean`: sum over tokens and vocabulary, divide
by batch. Their configured weighted average over scales therefore gives
`L=(sum_k w_k sum_j KL(q_kj||p_kj))/(B sum_k w_k)`, default `w_k=1`.
It is not an equal-per-token mean at each scale. Fine scales contribute more
summands. Any comparison called balanced must preserve this actual reduction or
declare its change.

Inference (`multiscale_genar.py:1026-1160`) uses its own prior-scale predictions for
both history and initialization. Paper entrypoint `top_k=1` gives deterministic
argmax; class default `top_k=None` samples multinomial. Optional temperature/top-k
exists; top-p explicitly raises NotImplementedError. Final returned values are
integer tokens stored as floats. All scales are autoregressive; no 200 serial
per-gene forward passes occur. Coarse errors can propagate. Greedy path decoding
is neither the final marginal mean nor a guaranteed global joint MAP. No source
constraint forces fine predicted counts to average back to sampled coarse counts.

## Why the objective/readout matters for our task

This is an analytic reading consequence, not a numerical experiment. Given a
fixed conditioning x (H and a declared history), the population minimizer of
smoothed-token KL is `p*(v|x)=E[q_Y(v)|x]`, for the clipped training outcome Y.
Its probability-weighted readout estimates `E[b(Y)|x]`, where
`b(y)=sum_v v*q_y(v)`; it equals the raw mean
only under additional conditions. At zero, `q_0` has positive mass at positive
tokens, so `b(0)>0`; near C, truncation pulls its mean inward. Argmax adds a further
mode-versus-mean distinction. Count heteroscedasticity and low-count tolerance are
reasonable design motivations, but this particular label-dependent smoothing is
neither automatically a proper raw-count likelihood nor proof of calibrated
count uncertainty. Sampled integer maps do not establish independent biological
replicates or valid downstream differential-expression uncertainty.

The exact count cap, gene order, spot support, deployment readout and target
transform belong to the algorithm. They cannot be treated as cosmetic preprocessing.
This also separates a possible objective mismatch from a learning/optimization
failure; neither was measured independently here.

## Reported useful increment and computation opportunity

These are **v1 author-reported single-slide results only**, not final2026 results,
independent reproduction, patient-level evidence or our outcomes. Standard metrics
are log-space: current code uses `log2(count+1)`; PCC10/50 choose genes by the highest
test correlation, so these are optimistic selected-gene summaries. PCC200 and full
panel MSE address a broader panel, still limited to the selected200. v1's prose
often compares every metric with STEM although another listed method is stronger.
Current standard code scores against capped discrete targets; untruncated raw
diagnostics are separate. The v1 tables do not specify the cap-loss accounting
well enough to reconstruct uncapped error from their log-space numbers.

| v1 dataset/test slide | PCC200 GenAR vs strongest listed baseline | MSE GenAR vs strongest listed baseline | Implication |
|---|---|---|---|
| HER2ST/SPA148 | .663 vs M2OST .660; +.003 absolute (~0.5% relative) |1.082 vs M2OST1.151; ~6.0% reduction | Large gain over one chosen comparator is not the strongest-comparator gene-wide gain. |
| PRAD/MEND145 |.512 vs M2OST .442; +.070 (~15.8%) |1.191 vs M2OST1.290; ~7.7% reduction | A useful reported increment on this selected slide; source/patient replication unknown. |
| Kidney/NCBI697 |.354 vs TRIPLEX .336; +.018 (~5.4%) |1.636 vs TRIPLEX1.732; ~5.5% reduction | Broad panel advantage smaller than selected top genes. |
| Mouse brain/NCBI667 |.367 vs STEM .331; +.036 (~10.9%) |1.138 vs M2OST1.148; ~0.9% reduction | Correlation and absolute error imply different effect sizes. |
| ccRCC/INT2, Appendix A |.276 vs STEM .256; +.020 (~7.8%) |1.465 vs STEM1.422; ~3.0% worse | Retain adverse error metric; no across-metric dominance. |

v1 Tables1-2/Appendix A supply the operands; percentages above are transparent
arithmetic, rounded, not additional measurements. Main-text abstract says four
datasets; ccRCC is an additional appendix experiment in the same lineage. No five
independent patient replications follow.

v1 Table3's six-scale vs no-multiscale MSE1.191 vs1.406 implies ~15.3% reduction;
its text elsewhere says1.171, and gene-identity text says PCC200 .532 while table
says .512. Preserve table/prose discrepancy. Appendix scale comparison gives
three-scale PCC200 .534 above six-scale .512, so deeper hierarchy is not monotonic
across metrics. No matched end-to-end cost accounting accompanies those tables.

v1 main says Adam/lr1e-4/batch64/H10080GB; Appendix D says batch256 training,
batch64 evaluation,50epochs,768width, clipping1, weight_decay1e-4, scheduler disabled.
Current entrypoint defaults Adam/lr1e-4/weight_decay1e-4/global batch64/200epochs/
width512, seed2021, gradient clipping1, no validation slide, monitor/checkpoint
`train_loss_final`; scheduler patience0 makes it disabled. The provided paper shell
targets4H100 GPUs. These are reported/default budgets, not measured time or proof
of the exact original run. Same-slide/patient aliases, actual tuned opportunities,
baseline encoder equality, patient uncertainty and UNI pretraining overlap remain
open. A no-parameter null is essential given this project's near-null orientation
failure; do not infer meaningful signal merely from beating a weak fitted head.

For implementation planning, sequence lengths are2,6,14,54,154,354 for the default
scales; every pass repeats cumulative history. Decoder compute scales approximately
as `sum_k layers*(L_k*D^2 + L_k^2*D) + sum_k d_k*D*V`, plus learned upsampling.
`tools/profile_genar_flops.py` profiles one inference forward **from precomputed
features and explicitly excludes frozen histology encoder**. It is a profiling
script, not a measured FLOP result; no script was run. Count encoder extraction,
clustering/panel fitting, six repeated passes, vocabulary logits, all training,
and deployment sampling opportunity in a fair cost comparison. Replacing2001-way
output with a scalar count head changes compute and optimization, so matched
parameters alone do not match resource opportunity.

## Constructive transfer into a finite next algorithm decision

| Source mechanism | H&E/ST property | Project defect to address | Task-specific change | Smallest discriminating check, proposed only |
|---|---|---|---|---|
| Molecular hierarchy supplies coarse-to-fine targets; learned gene identity drives FiLM. | RNA has correlated programs; H&E labels are sparse and spots mix cells. | Repeated cheap cached heads and convenient query targets have not delivered useful expression improvement; hierarchy alone previously had almost no increment. | Preserve a shared image-to-gene representation, learn coarse auxiliary count/program structure inside fit boundary, but keep native spot expression as primary output. Flat/shared and GenAR-style hierarchy are direct strong controls. | Equal image features, panel, source split, updates and budget: does hierarchy improve native held expression against flat proper-mean decoder and constant/image-null? A win only on pooled/query targets does not pass. |
| Gaussian soft-token KL uses neighboring count similarity. | Count error is ordered, sparse, heteroscedastic; zero is informative and capture varies. | Optimizing a transformed/query proxy can reward an output different from the desired captured-count conditional mean. | Primary `mu_g(H)>0` uses untruncated raw Poisson mean score `mu-Y log mu` (or justified proper mean alternative). Ordinal soft labels may shape a separate auxiliary representation, with its effect compared against no auxiliary loss; no target-depth input. | First invented count-law algebra: actual target/gradient and mean readout at zero/cap/tail; then one prospective small native-count comparison. Distinguish mean bias, fitting failure and absent image signal. No execution authorized by this document. |
| Teacher-forced history becomes self-generated history at deployment. | Only images and declared geometry are available on a new slide; coarse RNA is training supervision. | Improvements may depend on easy ground-truth coarse context and disappear under generated coarse errors. | Use a declared H-only self-conditioned/soft-embedding decoder or marginalize a deliberately small coarse state, with equal-cost greedy/flat controls. Keep a proper native-mean anchor and charge repeated passes. | Check prediction path contains no target, permutation/order/support stable, and separately measure teacher-context versus deployment-context error only as diagnosis. A soft-history repair is a changed algorithm, not an assumed gain. |

The primary candidate is deliberately not a new biological latent-state claim:
`z_i=frozen_encoder(image_native_support_i)`,
`h_i=learned_fusion(z_i,declared_geometry)`,
`shared_gene_decoder(h_i,e_g,optional_coarse_image_state)->mu_ig`;
fit `sum_patient mean_native_spot,g[mu_ig-Y_ig log mu_ig]` plus an explicitly budgeted
auxiliary hierarchy objective, then deploy without RNA. The mean identity of the
Poisson score holds for any nonnegative outcome with finite conditional mean; an
actual Poisson noise law is not needed for that mean-score property. This does not
grant count-likelihood calibration, finite-family fitting success, or capture
invariance. Source/patient-equal
weighting and an explicit exposure target are our task requirements, not properties
demonstrated by GenAR. Any hierarchical component must beat the already near-flat
allocation history rather than rename it. Root integrates with the independently
read image-learning/support mechanisms; this note does not select the final mainline.

## Closed depth, remaining gaps and QA

Closed for this slice: raw integer loader/vocabulary/cap/zero behavior; hierarchy
fitting and ordering; actual target distributions/reduction; training versus
deployment history and readout; frozen image extraction/learned fusion; default
optimizer/budget/splits; v1 strongest-comparator increments; code license and pins.
No runtime behavior is certified by static reading. Formal2026 Methods/tables,
exact experimental checkpoint ancestry, selected-panel fit boundary, patient/source
independence, pretraining overlap and full-system measured cost remain gaps.

QA is source-level reconciliation, manifest/hash verification, permitted-path
inspection and retention of access/version contradictions. No unit test, invented
fit, scientific fit or numerical outcome was run or claimed. Completion receipt
under the literature GenAR prefix binds the final owned files; after that receipt
the delegate stops all writes.
