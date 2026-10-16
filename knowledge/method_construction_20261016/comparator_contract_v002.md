# Comparator contract v002: PERSIST panel selection and a transparent count control

2026-10-17 local time. Source-to-contract reading only; no scientific execution.
This v002 addition supersedes only the unresolved comparator description in the
v001 draft. The completed v001 twelve pins, source, results and protocols are
immutable. No index/canonical/Git update is implied. Companion source receipt:
`work/method_construction_20261016/persist_contract_v002.json`.

## Decision for the next construction

Use the root's **reference-only Q-targeted greedy same-B NNLS statistical
selector** as a clearly named, implemented-foundation comparator. Do not call it
PERSIST. A PERSIST panel selected with the pinned author selector and adapted
C/D reference can be a stronger flexible-panel comparison when its exact
preprocessing, missing masks and fitting/trial budget are specified. Neither
control has been fitted here, and their performance ordering is unknown.

A PERSIST panel plus the **same final image learner** is a fair panel comparison:
only panel IDs transfer from the reference selector; the final image learner is
freshly fitted on raw acquired A/B anchor counts with the shared B, H transform,
source weighting, optimizer, initialization and opportunity. Original PERSIST
does not replace this H-only final learner. Extra RNA access or a different final
decoder cannot be credited to acquisition.

## Official source and actual read depth

Paper: Covert et al., *Predictive and robust gene selection for spatial
transcriptomics*, Nature Communications14:2091,2023-04-12,
DOI10.1038/s41467-023-37392-1. Selected original Methods sections11–14,17–21,23
and the MERFISH transfer section7 were read from the author article XML.
[Publisher](https://www.nature.com/articles/s41467-023-37392-1),
[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10097645/),
[article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10097645/fullTextXML).
PMC HTML presented a browser challenge; XML access succeeded. Supplementary
Tables1–3/notes and the full paper's experiment-specific implementations were
not independently audited.

Official repository live HEAD was verified as
`a16a496141f28e495493361a1a127bb340c6517f`,2024-07-30. This current code snapshot
postdates publication and is not assumed byte-identical to the2023 archive
(paper names Zenodo10.5281/zenodo.7714685). All lines of `persist/data.py`,
`layers.py`, `models.py`, `selection.py`, `utils.py` and README were statically
read; only source code cells of `notebooks/00_data_proc.ipynb` and
`02_persist_unsupervised.ipynb` were read. No notebook/code was executed, no
notebook output used as a scientific result, and no clone/install was made.
Pinned URLs and UTF8 text hashes are in the companion receipt.

## PERSIST's actual input, target and selection contracts

The original reference is scRNA-seq. Its default reconstruction input is a
binary detected/not-detected vector, while its output target is **CPM then
log1p expression**, not binary counts. The hurdle target has a zero/nonzero
classification component and squared error only at positive observations;
the paper fixes gamma10. The selector masks genes through Concrete variables,
optionally preceded by penalized Binary Concrete gates. Adam learning rate1e-3
and temperature10→.01 are reported. The paper selects the best validation panel
from five trials and permits changing the target/loss for a biological task.

For MERFISH transfer, a reference zero-threshold quantile is matched to a
threshold in measured MERFISH values. The resulting input remains **binary**.
“Quantization” here is threshold calibration of binarization; it is not a
multi-bin discretization of count magnitudes. Its numeric target-domain RNA
threshold calibration is legitimate within that paper's molecular-input task,
but is unavailable at our H-only evaluation. The scRNA-to-FISH transfer results
do not establish raw captured-count transport from C/D spot RNA to A/B or E-H.

The following code observations refine that Methods description. All paths use
the pinned commit above:

| Object | Exact static location | Contract consequence |
|---|---|---|
| Separate inputs/outputs | [`data.py18–35,36–116`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/data.py#L18) | `ExpressionDataset(data, output)` casts supplied arrays; input and output indices are separate. It does not normalize or binarize. Gamma inputs and Q outputs are supported through caller preparation. |
| Tutorial preprocessing | [`00_data_proc.ipynb`, code cells8/10](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/notebooks/00_data_proc.ipynb) | `normalize_total(target_sum=1e6)` then `log1p`; Cell Ranger HVG10,000 is computed in the preprocessing notebook before the later tutorial split. No default per-gene z-score was found in these paths. |
| Binary input | [`02_persist_unsupervised.ipynb`, cells2/6](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/notebooks/02_persist_unsupervised.ipynb) | Input is `(adata.X>0).astype(float32)`; target is `layers['log1pcpm']`. These are different data matrices. |
| Hurdle output | [`utils.py6–41`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/utils.py#L6) | Two outputs per target: continuous value and **zero-class** logit. `zero_target=(target<=threshold)`; default lambda10. Algebraic loss is a batch mean of summed positive-target MSE plus lambda times summed BCE, an overall rescaling of the paper's weighting convention. |
| Mask vs gates | [`layers.py46–95,102–165`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/layers.py#L46) | BinaryMask takes elementwise max over k Concrete samples and multiplies the full input. BinaryGates supplies one penalized gate per feature. Neither is a count binning transform. |
| Default selector | [`selection.py22–29,235–306`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/selection.py#L235) | Hidden128/128 ReLU; `select()` defaults minibatch64,max250epochs,Adam1e-3,temperature10→.01. A single `select()` call is one model fit, not the paper's five-trial wrapper. |
| Candidate reset | [`selection.py110–118`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/selection.py#L110) | `eliminate()` resets a manually restricted candidate set to all `max_input_size`. Physically construct a Gamma-only input matrix to enforce eligibility; retain a separate Q-only output. |
| Gate-search trials | [`selection.py75–107,165–233`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/selection.py#L75) | `max_trials=10` bounds lambda-search rounds toward a coarse gene count. It is distinct from five independent panel trials. With64 candidates, direct BinaryMask selection is reasonable; the paper also skips gate filtering for smaller candidate sets. |
| Selector training | [`models.py380–590`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/models.py#L380) | Temperature decreases per minibatch. Training drops the last incomplete batch; validation includes all rows and still samples masks. Annealed selection stops for selector convergence or its epoch cap; validation-loss stopping is active only for equal start/end temperatures. This path does not restore a best-loss checkpoint. |
| Distinct prediction training | [`models.py151–303`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/models.py#L151) | Ordinary MLP fitting has a validation scheduler, early stopping and best-parameter restoration. Do not transfer those behaviors automatically to SelectorMLP. |
| Collisions/cardinality | [`models.py24–41,535–557`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/models.py#L24), [`layers.py92–95`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/layers.py#L92) | Duplicate argmax selections trigger random logit reinitialization during fitting; extraction itself does not deduplicate. Verify32 unique eligible final IDs; cap/convergence failure is reported, not silently filled with arbitrary genes. |

The Methods use train/validation/test and validation-only hyperparameter choices.
The helper [`data.py286–293`](https://github.com/iancovert/persist/blob/a16a496141f28e495493361a1a127bb340c6517f/persist/data.py#L286)
defaults to80/10/10 with fixed seeds. In contrast, the current unsupervised
tutorial cell4 makes an80/20 train/validation split without an explicit seed or
test split, and cell6 demonstrates one elimination/select call. It is a tutorial,
not the complete five-trial paper protocol. Five bootstrapped downstream fits
for reported uncertainty are another distinct operation. Neither random rows
nor repeated trials create new donors.

## Adaptation to C/D reference and fixed raw-count query

1. **Eligible information.** C/D are original-ST spot RNA, not scRNA. Construct
   `X_ref=indicator(Y_ref,Gamma>0)` and a separate target matrix for fixed Q.
   Neither H nor A/B paired Q nor E-H numeric RNA can enter selector fitting,
   trial choice, normalization, threshold calibration or checkpoint selection.
   PERSIST may choose freely from64 Gamma; do not force the candidate's eight
   acquisition seeds into it.
2. **Normalize only the reference where required.** A source-faithful hurdle
   adaptation uses log1p-CPM Q targets, with its denominator explicitly declared
   (all retained reference genes versus just the128 catalogue are different
   targets). A per-row CPM transform uses that reference row's RNA; it is not a
   learned per-gene scale. Any learned HVG filtering/scaling is fit on reference
   training rows only. Here G/Gamma/Q are already fixed, so do not rerun HVG
   screening. Reference validation transformations follow the fixed rule; no
   values from validation are used to estimate learned transforms or B.
3. **Zeros and missingness differ.** A genuine zero is binary0 and a hurdle
   zero-class observation. `ExpressionDataset`/HurdleLoss have no explicit
   observed mask, no safe NaN masking, and no missing-gene transport semantics.
   Do not code a missing gene/spot as zero. Restrict the reference to a fixed
   metadata-defined observed support or implement a fully specified masked loss;
   either adaptation is disclosed. Checking missingness through gene availability
   is legal; count-dependent filtering is a separate declared operation.
4. **Match the final estimand.** The final H learner always predicts raw native
   captured-count means using the same B and legal A/B anchors as other panels.
   A log-CPM selector is a panel heuristic for that task, not a raw-mean predictor.
   `expm1(E[log1p(normalized Y)])` is not the raw conditional count mean, and an
   unavailable target library total cannot repair it. A raw-count Poisson-score
   PERSIST variant would additionally require a positive output parameterization,
   count/mask loss and predeclared validation score; label it an adaptation.
5. **Trial/compute fairness.** Predeclare reference split, source weights,
   architecture, seed list, epoch/minibatch/convergence caps and exact best-panel
   criterion. Five independent trials/best validation is the reported paper
   opportunity; the coarse gate search is charged separately. Do not cap an
   official comparator into an incomplete fit and claim a fair completed loss.
   Report failures and selector/validation cost. Our fixed-G64 candidate regime
   does not need the paper's10,000→500 narrowing step to define eligibility.

Using the pinned selector on spot RNA, restricted candidates and Q targets is
properly described as **PERSIST implementation adapted for reference-only
Q-directed panel selection**, once actually implemented/verified. It is not
an official-paper reproduction. New raw-count loss, masking, source weighting,
initialization, solver/stopping or threshold changes require explicit versioned
disclosure. A deterministic geometric/NNLS greedy selector with no Concrete
training is a statistical baseline, not PERSIST. No PERSIST result is claimed
by this source read.

## Root's v002 same-B statistical baseline, made explicit

Let frozen B have G rows. R_train and R_val contain only permitted C/D RNA;
B, preprocessing and the supplied query constant c_Q are fitted on R_train if
the following is called reference-validation risk. Freeze source weights a_r,
query weights w_q and genuine target mask M_rq before panel comparison. G/Q/Gamma
remain the v001 fixed identities. The current pure API uses uniform query
weights; it does not implement arbitrary gene weights. Define, for A subset Gamma,

    zhat_r(A) in argmin_{z>=0} ||B_(A observed at r) z - Y_(r,A observed)||_2^2,
    mu_rQ(A) = B_Q zhat_r(A).

If r has no observed acquired anchor, use the caller-provided R_train-only
constant c_Q. Root's interface validates any NxQ fallback as exactly that same
query constant repeated across rows; per-validation-row target-derived fallback
values are forbidden. Do not drop that row or zero-impute its anchors. The fixed objective
is the same observed-Q raw-count mean score for every panel:

    S(A) = sum_rq a_r w_q M_rq [mu_rq(A)-Y_rq log(mu_rq(A))]
           / sum_rq a_r w_q M_rq.

Use the limiting count-score convention: mu=0,y=0 contributes0; mu=0,y>0 is
positive infinity. No epsilon changes this objective. Validate the fixed mask/
denominator and nonnegative finite values. The empty panel starts from c_Q.
At each of32 steps, evaluate every g in Gamma\A, append the candidate minimizing
S(A union {g}) with a fixed literal-ID tie-break, and never discard a selected
gene. No candidate seed is forced. A nonpositive gain does not undo a selected
gene; if all candidates have infinite score, the step fails. A solver failure
propagates, rather than masquerading as poor biology or silently selecting a
different panel. Root supplies explicit SciPy1.16.3 NNLS `maxiter=3*K`; this
source-reading task did not inspect or execute that local runtime.

Root reports the new pure API names `complete_anchor_means`, `reference_support`,
`masked_count_mean_score` and `greedy_reference_panel` in `reference_completion.py`.
This is an implementation handoff observation, not an independent source/test
read here. Native zero anchors can yield a zero NNLS coefficient and zero Q mean
even when a Q count is positive. That creates infinite risk by the declared
score and may make this baseline fail at a greedy step. Report the failure;
an outcome-driven epsilon, pseudocount or fallback for observed-zero rows would
be a different estimator and cannot rescue this one retrospectively.

Rank-deficient completion may produce predictions, while unsupported query
directions are reported separately. NNLS output is not a claim that the anchors
identify arbitrary Q means. The algorithm is reference-only: no image feature,
image outcome or paired Q enters its pure interface. It chooses32 monotone genes
freely, followed by the **same freshly fitted** final image learner used for the
acquisition panel. A second final learner can be crossed with both panels to
separate panel quality from learner family.

With64 candidates and32 additions, greedy search assesses
64+63+...+33=1552 candidate panels, each requiring up to |R_val| NNLS solves plus
fixed-Q scoring. Charge all solves, support diagnostics, B/constant fitting,
preprocessing and selection; declare caps before real intake. Cache and batch
optimizations must preserve this objective, masks, tie-breaks and failure behavior.

This is a strong **matched-target, same-reference statistical control**, not a
demonstrated strongest method. It reconstructs individual reference spot counts,
including RNA-private/capture variation, rather than the image-predictable mean.
It is constrained to B, uses Euclidean NNLS despite scoring count means, and
greedily reuses validation Q. A flexible Q-targeted PERSIST decoder or a directly
count-score-fitted reference decoder can therefore remain consequential stronger
comparators. Their extra flexibility/trials and possible overfit must be charged;
no relative efficacy is established without results.

## Remaining choices and bounded claims

The exact C/D train/validation IDs and source weights, B factorization fitting
boundary, constant, official/adapted PERSIST target denominator/masks, trial
selection rule and numerical budget remain to be frozen before any real run.
If B has seen validation Q during factorization, label the score accordingly;
do not call it held-out reference reconstruction. A source-stratified row split
is within-source validation with spatial dependence; only two reference sources
cannot establish broad source transfer. Any local “held-out” label means
withheld within this new candidate procedure: all128 genes and all8 cases have
previous adaptive history.

The new contract can evaluate whether a useful panel-allocation improvement
exists over these established controls. It establishes neither a first off-panel
predictor, a new reference decoder, a PERSIST reproduction, laboratory savings,
independent confirmation nor a measured accuracy gain. Writer stops after this
finite source packet and its receipt are verified.


## Root integration: numerical domain and frozen v001 boundary

The new v002 implementation uses the installed SciPy1.16.3 NNLS solver without
installation. Each selected dictionary block and its anchor vector are divided
by the SAME positive scalar before solving. This leaves the Euclidean NNLS
minimizer unchanged; reported residual norms are recomputed on the original
scale. Scaled inputs or outputs outside the finite numerical domain fail
explicitly. No epsilon, capture offset or positive prior is introduced.

The new reference-support helper constructs a row basis from scaled anchor
rows and evaluates scaled query residuals. It distinguishes exactly zero query
entries from a nonzero query whose squared Frobenius norm underflows. Independent
review reproduced the pre-repair false-support case with orthogonal1e-200 anchor/
query rows, and a separate exact-anchor case where unscaled NNLS returned zero
instead of coefficient1. Both fixtures are retained in the new tests. Focused
recheck and final source pins are recorded in completion_v002.json; the ignored
review file retains the original reproductions and repair evidence.

The frozen v001 dictionary_query_support helper still has a raw-norm underflow
limitation for extreme tiny rows. It was NOT changed: neither the v00112listed
pins nor completion_v001.json is rewritten. The hub was notified. The robust
v002 reference_support is a new independently scoped helper, not a retroactive
claim that every floating-point input was covered by v001's29checks. No real
scientific fit or result used these constructed extreme fixtures.


Future support checking must call the v002 authoritative symbol
`virtualst.method_construction_20261016.reference_completion.reference_support`,
passing the frozen bridge dictionary's ordered anchor/query rows. The frozen
v001 `global_design.dictionary_query_support` must not be used for an extreme
tiny-row input. A new bridge-to-safe-helper constructed check covers both the
unsupported orthogonal tiny query and an exactly supported tiny anchor completed
back to the same bridge query. This changes no v001 file or second-moment claim.
