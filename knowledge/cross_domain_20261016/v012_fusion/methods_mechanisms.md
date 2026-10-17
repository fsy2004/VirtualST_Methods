# Closest methods and the concrete fused learning computation

2026-10-17 / D234 / PLAN8.00. This is a bounded source packet for the accepted
development direction. It combines eleven focal original-study lineages, including
reused deep reading, plus one metadata-only PLN ancestry record. Versions are not
independent studies. It supplies no exhaustive novelty proof, measured fusion
benefit or final scientific claim. Detailed original Methods/code/equation depth,
version/licence/access limits and source hashes are in `sources.jsonl` and the
three companion method/risk notes.

## What the closest methods already do

| Original lineage | Actual prediction object and information | Specific collision or change for this task |
|---|---|---|
| iSTAR2024 | Retained local/context/RGB features, positive gene decoding before spot-support supervision; selected same-patient reconstruction/adjacent-section evaluation. | Native MIL and support aggregation are foundations. Per-gene min-max training/export is different from direct captured-count mean risk. Common-mask mean-plus-rescale is consistent with spot sum, not a bug. |
| STFlow2025 | Whole-slide stochastic transformed-expression generation with current noisy-expression exchange across spots; fixed image/coordinate conditions. | Cross-spot joint generation already exists. The inspected code has no analytic native-count mean; prior ZINB is not its observation likelihood. Transform/readout and sampling costs matter. |
| Stem/ICLR2025 | Per-spot Gaussian DDPM with joint gene attention, conditioned on pathology embeddings; transformed draws averaged for point prediction. | Joint-gene generation and sample means already exist. Current log2 targets/readout and learned-variance release differ from native Poisson means and paper fixed-variance wording. |
| Program-space Diffusion2026 | Training-fold cNMF basis, per-spot program DDPM, reconstruction in shifted/clipped residual coordinates; privileged held-RNA NNLS is an oracle. | Program generation and shared bases are occupied. Query total/transform inversion, fixed program span and code availability limit a raw-count H-only transfer. |
| BLEEP | Image-to-molecular embedding retrieval and averaging training reference profiles. | Retrieval is a strong known baseline. Its preprocessing, bank exclusion, transformed values and actual published/code revisions require their own information contract. |
| OmiCLIP | Joint image/RNA embeddings and weighted training-expression retrieval; formal/preprint are one linked lineage. | Generic pretrained molecular sharing is prior art. Validation-RNA panel selection and the minimal weighted-sum API are separate from the core H-only query computation. |
| BRIDGE, histology–ST lineage | Direct image-to-gene MSE with contrastive/masked-gene auxiliary learning, plus a training-reference retrieval mode. | Generic direct-MSE plus auxiliary/retrieval fusion is already present. Its51-bin normalized/log targets and directory exclusion differ from native count units and strict bank-fit/alias boundaries. |

These are task-specific summaries, not a ranking of paper quality or proof that
all formal experiments used the current released code. Published results are
author evidence, not our reproduction. No PCC, SSIM, residual-space or normalized
MSE percentage is converted into native-count MSE improvement here.

Two names needed correction. **Program-space Diffusion** is arXiv2608.14330v1 /
official [MICCAI2026 COMPAYL camera-ready](https://papers.miccai.org/miccai-2026-sat/COMPAYL_029.html),
not Progressive Spatial-Semantic Decoupling (`ChyaZhang/PSSD`, btag598). The
camera-ready is the same Program-space lineage; DOI/pages remain pending and no
code/supplement was found in the inspected official sources. Likewise the focal
BRIDGE histology–ST foundation preprint10.64898/2026.05.05.722971 is distinct from
the targeted-panel completion BRIDGE10.4208/csiam-ls.SO-2025-0032, which has a
different measured-RNA task. Old records remain frozen; this packet supplies the
dated version/name bridge.

## What the accepted fusion changes

The useful target is native-support **expected observed captured counts** from H,
legal geometry and saved fitting state. It is not absolute molecules, true cell
expression or an arbitrary fine-resolution field. The development hypothesis is
that selective sharing and joint supervision can improve this prediction when
paired patients are scarce; that benefit remains unknown.

1. **A shared mean with gene exceptions.** A positive image decoder learns a
   shared component and shrinkable gene-specific exceptions. It is not confined
   to the old finite profile/cNMF cone. Optional molecular embeddings correct this
   decoder; incompatible raw reference counts are not directly averaged.
2. **A mean-preserving joint model on native supports.** With a fixed nonnegative
   support operator W, bounded loadings L and shared Gaussian z,
   `lambda=m*exp(Lz-.5||L||^2)` yields model `E[Y|H,R]=W*m`. A point output needs
   no sampler or training posterior. Gaussian moments and PLN are known; native
   aggregation of atom lognormals motivates the extra tractable Jensen/allocation
   bound described in `theory_transfer.md`. Log-loading rank does not make the
   intensity/count covariance the same rank.
3. **Direct mean risk, auxiliary distribution learning.** Train `W*m` with
   patient-weighted raw MSE. The joint lower-bound loss is auxiliary and may be
   selected at strength zero. It may regularize shared learning, or distort a
   finite/regularized mean; a model identity cannot establish utility. A joint
   distribution is a separate output claim needing relevant evidence.
4. **C is truly optional.** All reference-conditioned effects in both m and L
   share the disable state; reference dropout trains the exact fallback. A learned
   gate is not an OOD or reliability certificate. Constrain actual corrections,
   not gate magnitude alone. Recompute learned key projections consistently with
   current parameters and persist a fixed final bank.
5. **D is the training rule.** Select a few explicit strengths using other fitting
   patient groups' H-only prediction risk, then refit the selected rule. This is
   legitimate finite grouped selection, not an exact bilevel optimum or learned
   hypernetwork by renaming. Every bank/panel/transform/teacher fit has its own
   allowed-patient ancestry; charge all inner and final fits.

These changes define a coherent algorithm, not four independent novelty badges.
The plausible method distinction is the complete native observation/mean/joint/
information/training computation and its eventual useful increment. Familiar
foundations remain valid starting points; neither module familiarity nor the
inspected differences settles novelty or efficacy.

## New original-source depth that changes implementation

- Stem was previously shallow: this pass filled selected original Methods,
  training/sampling/attention and Gaussian-loss code, with equation-page QA.
  It models genes within a spot; it is not a whole-slide shared random field.
- Program-space's official camera-ready was matched to cached v1 Methods.
  Its residual representation, training-fold basis, privileged oracle and absent
  code boundary are now explicit, rather than borrowed from the unrelated PSSD.
- BLEEP/OmiCLIP/BRIDGE were traced into actual retrieval/deployment code. Core
  H-only predictions, panel/preprocessing boundaries and missing wrapper guards
  are distinguished; no blanket paper-leakage verdict is made.
- Original Poisson PCA and Neal–Hinton provide Gaussian variational/free-energy
  foundations. Their exact affine-log-rate or true-posterior conditions do not
  automatically hold after native W mixtures and neural training.
- Franceschi2018 and Cawley–Talbot2010 distinguish finite optimization from exact
  bilevel claims and warn that selection risk itself can be overfit. Our patient,
  bank and assay contracts are applications, not findings proved by those papers.

## Concrete integration obligations

Strict reference exclusion is stronger than removing a key at retrieval time.
Bank-dependent molecular values/scales/teachers/prototypes must be fit on the
allowed other patients for a training query, with all aliases excluded. Shared
query/key/decoder parameters may legitimately train on the inner fitting set,
including that query's training labels; this is not a leave-one-patient-out model
weight claim. Validation RNA enters scoring only. A final all-fit bank cannot
replace fold-specific bank/preprocessing states.

The count bound uses one shared q and one KL per training case. Preserve zeros,
remove missing entries before arithmetic, reject empty observed supports and do
not count repeated aggregate views of the same RNA as independent observations.
Use a fixed nonzero loading initialization to avoid the exact L=0/q-prior stationary
joint branch. Root's independent theory check owns algebra/edge-case acceptance;
this reading performed no model, numerical fit or scientific test.

For eventual attribution, the same mean decoder with zero joint strength, the
exact no-reference path and ordinary grouped regularization/selection are useful
comparisons. This is an explanatory map, not a new mandatory arm set, strongest-
control primary gate or changed threshold. A finite first frozen-backbone run
tests a narrower construction than pixel adaptation. Current reused cohorts and
tiny grouped selection remain adaptive; final confirmation is a later stage.

The packet's next action is source-informed integration and the already authorized
NEW finite validation under the hub's prospective freeze. It does not replay old
fits, select a new panel/card, perform server work or claim that a familiar
generative/retrieval foundation prevents substantial method improvement.
