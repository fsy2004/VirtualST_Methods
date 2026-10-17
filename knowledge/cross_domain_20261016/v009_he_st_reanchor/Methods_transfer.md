# Finite original-Methods transfer into H&E-to-spatial expression

2026-10-17 / D210 / literature V003. This closes one three-lineage source packet;
it is input to the hub's own algorithm and sole PLAN, with no selected mainline,
new source implementation, experiment, panel, split or resource release.

## What this evidence changes

The defensible next construction returns native-support **gene expression** from
H&E. It states the measured output and observation map, preserves the image
information its hypothesis requires, and treats molecular structure as a possible
training aid. An association/query output needs an explicit benefit to that task.
The three sources supply complementary mechanisms, not a requirement to combine
all three or evidence of an already successful method.

| Original source and actual depth | H&E/ST property | Current inspected seam | Changed algorithm element and smallest matched comparison |
|---|---|---|---|
| [iSTAR](https://doi.org/10.1038/s41587-023-02019-9): accepted-manuscript Methods pp6-8 and selected evaluation pp10-11; pinned official core code. | Morphology has local heterogeneity and larger context; RNA is captured on a support that differs from a pitch-sized crop. | `src/m1_her2st_encoder.py` uses one median-lattice-pitch square, bicubic224, frozen Kaiko, one pooled768-vector. The full-extraction receipt verifies neither MPP nor capture diameter. | Retain local/context tokens when testing their contribution and define how their nonnegative outputs aggregate to the observed support. Compare pooled and retained representations with the same target, head opportunity and fitting information; count encoding and all shifts/ensembles. Test native measured expression before a fine-resolution claim. |
| [HESpotEx](https://doi.org/10.1038/s43588-026-00992-0): official teacher/head/training/tutorial code and selected original supplement; main Methods inaccessible. | Correlated RNA programs can supervise a learned image representation during fitting; deployment still receives H&E/declared geometry only. | Current association heads do not return molecular marginals; the frozen pooled image cache is not an RNA-program teacher. Earlier molecular teaching already supplies a separate known foundation. | Optional fit-only RNA bottleneck: fit one final teacher, encode all fitting examples with that same frozen teacher, and align the expression head while retaining direct expression loss. Compare the identical decoder/bottleneck with alignment weight0, plus a simple expression null; charge teacher cost. Use only the genes/information available to the direct comparator. |
| [GenAR](https://arxiv.org/html/2510.04315v1): targeted v1 Methods/algorithms/results/appendices and pinned current official loader/model/training/inference code; final2026 body unavailable. | Counts are ordered, sparse and heteroscedastic; genes share structure, but integer tokens and a gene hierarchy do not increase physical resolution. | Previous allocation hierarchy had little increment over its flat control; query/proxy success cannot substitute for expression improvement. | A gene-conditioned shared decoder or coarse auxiliary supervision is eligible only with a proper native-expression anchor and H-only deployment. Compare flat/shared versus hierarchy under the same features, panel, information, parameter and compute opportunity. Check zero/cap/tail and generated-history behavior before native-expression testing. |

The encoder seam is source/metadata evidence, not a measured loss of H&E
information. `src/frozen_kaiko_encoder.py:218-219` freezes/evals the model;
`src/m1_her2st_encoder.py:113-134` constructs the pitch crop and pooled array.
The association-only contract is explicit at
`relative_moment_v001/model.py:1-5`; `h_only_arrangement_v001/model.py:1-5`
states that its a-field is not a calibrated count mean. These facts bound what
the tested constructions addressed; they do not invalidate the entire historical
expression-prediction lineage.

## A minimal task bridge for algorithm integration

Let `Y_sg` be the declared captured-expression measurement at native support s,
and `H` the deployment image plus lawful geometry. For a count-mean target,
`mu_sg(H)=E_*[Y_sg|H]` under the declared target population. A support-aware
candidate may parameterize

`h_p = retained_local_context_encoder(H)_p`,
`lambda_pg = positive_shared_gene_decoder(h_p,e_g)`,
`mu_sg = sum_p A_sp lambda_pg`.

`A` must have stated support, weighting and units. Known image/grid geometry is
not automatically the physical capture kernel. If that kernel or native scale
is unverified, use an honest native-support aggregate predictor and do not
interpret its internal grid as cellular truth. Unknown capture efficiency is
part of the captured assay target unless separately modeled and supported.
No target RNA library size, teacher latent or target-derived compartment enters
deployment. A normalized/log-expression target requires its own declared output
and cannot be inverted into raw counts with held target depth.

A possible primary mean objective is
`sum_fitting_units w_u mean_(s,g in u)[mu_sg - Y_sg log(mu_sg)]`,
with zeros retained and prospective weights/denominators. Its unrestricted
population optimum is the conditional mean under the declared sampling/weighting
distribution for nonnegative finite-mean Y; this
does not require a Poisson noise law. It does not establish a calibrated count
likelihood, optimality of a restricted neural family, or capture invariance.
An explicit count observation model needs separate justification. Gene weighting
and patient/source weighting must be matched in the direct control. In general,
an effective weight w gives `E[wY|H]/E[w|H]`; equality to an unweighted `E[Y|H]`
needs the corresponding weighting condition. Weights can change both the target
population mean and the finite-family projection.

Only after that expression computation is specified should one add a training-only
teacher or gene hierarchy, one mechanism at a time. Fit preprocessing, panel/order,
teacher, scaler and auxiliary targets inside the fitting boundary. Store those
states and deploy the expression decoder with H and declared geometry alone.
The hub's completed reconstruction owns the concrete combined algorithm; this
bridge supplies source obligations rather than a parallel plan.

## Version-sensitive corrections that control the transfer

- **iSTAR:** original spot-sum supervision and current-code masked mean are
  consistent for common support size m. With gene range `[a,a+b]`, training target
  `(Y-a)/b` and exported pixel `(b*f+a)/m` give spot sum
  `a+b*mean(f)`. This is a reparameterization, not a demonstrated sum/mean bug.
  The resulting gene-weighted MSE is not a count likelihood. Code postdates the
  paper; default16shift encoding and5fit median ensembling are real cost terms.
  Adjacent sections in its cross-section test are the same patient. Its separately
  min-max-scaled gene-image RMSE/SSIM do not establish raw-count calibration.
- **HESpotEx:** the supplied tutorial fits all-section HVGs/RNA teacher before
  section LOO, and training selects on test PCC. These are specific public-code
  paths, not proof every formal run used them. Sequentially saved teacher latents
  use changing teacher states; recompute fitting latents under one final teacher.
  Graph branches are parallel, not four sequential hops. Its large LSTM/decoder
  demands a capacity-matched no-alignment control. Nuclei scaling of log-normalized
  output does not undo normalization. Published supplement improvements concern
  normalized expression; HER2 MSE is worse than its best listed comparator.
- **GenAR:** current entry uses Gaussian **soft-token KL**, alpha=.01/beta1,
  cap2000/vocabulary2001, whereas v1 describes CountHead Gaussian NLL; constructor
  alpha=.1 is not the chosen entry. Coarse targets are ordered-gene averages,
  not RNA totals; default top_k1 is a mode readout. Ideal KL fitting gives
  `c(Y)=min(Y,2000)`, `q_c(v) proportional to exp(-(v-c)^2/[2(.01c+1)^2])`
  on `v=0,...,2000`, and `p*=E[q_{c(Y)}|H,training history]`. Even a probability
  mean estimates `E[b(c(Y))|H,training history]`, where
  `b(c)=sum_v v*q_c(v)`, distorted near zero/cap by soft-target truncation.
  Input clipping additionally merges all counts above2000 and loses their tail
  mean. Mode and
  self-generated coarse history introduce further differences. A proper raw-mean
  bridge is therefore a changed algorithm, not an inherited property. Numerical
  table claims remain v1 author reports, not authenticated final2026 results.

Exact locators and stronger caveats are retained in the three frozen source notes
and their source registries. V003 visually checked the existing iSTAR p10 render:
55um pseudo-spots/100um pitch, varying fine grids and gene-image metric definitions
are visible. This adds metric-page QA without rewriting the frozen iSTAR note.

## Distinguish the failure before changing the learner

| Failure class | What the present evidence supports | What would resolve it in a later authorized minimal test |
|---|---|---|
| Implementation/interface | v001 RNA-buffer alias was a concrete identity guard defect, repaired in v002. Capped/error/unscored jobs remain distinct from efficacy results. | Regress the changed guard/interface on constructed inputs; preserve executed versions. A fix does not establish scientific improvement. |
| Optimization/computation | Fixed schedules/MAX_STEPS and poor held metrics do not prove a global optimum or algorithmic impossibility. | Same target/information: independent objective/gradient sanity and known-law learnability, then a bounded optimization comparison only if a concrete issue motivates it. Do not rescue historical outcomes by extending caps. |
| Representation | The actual cache is one frozen pooled view; local/context retention is an untested source-inspired change. | Match target/decoder/training information while changing retained image information; report feature preparation and deployment cost. A failed cached head does not test pixel adaptation or prove absent H signal. |
| Observation/registration | Native support, MPP, capture, zeros/noise and target units constrain the claim; several remain unverified. | Confirm available metadata and aggregation behavior; use native measured units and an explicit observation model or proper mean score. Unknown support cannot certify fine resolution. |
| Task/proxy/metric | Orientation was near a no-fit null; relative-moment constructed field/direct both recover, with no substantive unique field gain (PLAN6.07/D209; accepted `knowledge/research_hub_20261016/relative_moment_source_intake_v001.json`). Those targets are not native-expression efficacy. | Make native gene-expression benefit primary for an expression claim. A query benefit needs a separately demonstrated use bridge. Count prediction, normalized pattern, association and cell-resolution outputs retain distinct evidence requirements. |

Smallest scientific discrimination is proposed, not released: one changed
expression mechanism, strongest matched direct control, appropriate constant/image
null, fixed fitting opportunity and H-only saved-state prediction before held RNA.
Score declared native expression, retain all cases/zeros, and charge preprocessing,
teachers, shifts, ensemble fits and decoding. Existing cases are adaptive development
material; grouping must follow known patient/source identities and unknown aliases
remain unknown. No new patient independence, final confirmation, panel, threshold
or run choice is made here. No gain beyond the matched control would narrow that
construction; it would not establish H&E-to-ST impossibility.

## Closure and limits

This is bounded selection of three complementary original mechanisms, not an
exhaustive2026 review or an independent reproduction. HESpotEx main Methods,
GenAR final2026 full text/exact experiment revision, foundation-model overlap and
patient-independent generalization remain gaps. Strong paper results are source
claims. No data/features/biomedical pixels/weights/outcomes were read, no author
code executed, and no fitting/configuration/scientific test was performed here.
See the v009 source-selection/depth metadata and final manifest/STOP receipt.
