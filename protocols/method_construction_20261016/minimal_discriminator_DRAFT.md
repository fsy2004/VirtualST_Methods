# Minimal real-data discriminator — DRAFT only

2026-10-16. V008 method-construction scope, owner
`01a1454f-b5ba-70f3-9614-95c1c0d8e0bc`. Prospective proposal, **not frozen,
launched or authorized for scientific execution by this document**. Companion
metadata: `C:/Users/fsy/Desktop/VirtualST_Methods/work/method_construction_20261016/input_feasibility.json`.
Only metadata JSON/text and raw-file byte hashes were read; no count tokens,
feature/image arrays or fitted artifacts were decoded. No fit, original script,
install, acquisition, server job or Git mutation was performed.

## Question and changed information contract

Does global shared-image-parameter query-directed selection improve H-only
prediction of fixed paired-label-held-out genes, using the same unpaired RNA,
32 distinct paired genes and final learner opportunity as a strong reference-only
query-directed panel? Construction: `knowledge/query_design_repair_20261016.md`
(final revision reread SHA256 `c8d5854126319983be6b931369f053eb481760134fac842513087dd249a58510`).
This repairs the earlier per-image coefficient design in
`knowledge/method_increment_design_20261016.md`; root's final source interface
controls exact pseudoinverse/fixed-universe quotient support handling.

The present draft fixes K=8, an A/B-fitted16-dimensional H projection plus
intercept, and `beta(H)=softplus(W phi(H))`, W8x17 (136 parameters). These are
prospective design choices, not fitted rank or efficacy facts. Off-panel output,
reference mixing and task-aware panels have existing precedents in
`knowledge/offpanel_contract_audit_20261016.md`.

## Available inputs and source roles

All paths below are relative to the sole root
`C:/Users/fsy/Desktop/VirtualST_Methods/`; the companion JSON records their
absolute paths, current sizes, actual SHA256 and source provenance. All8 count
gzip hashes and all8 feature NPZ hashes matched existing recorded values in this
metadata pass. Hash verification reads bytes without decoding scientific arrays.

| Section / source isolation key | DRAFT role | Native H support / count rows | Count path |
|---|---|---:|---|
| A1 / HER2ST_2021_A | paired fit: H plus acquired Gamma | 348 / 346 | work/research_20260929/her2st_cohort_inputs/A1/A1.tsv.gz |
| B1 / HER2ST_2021_B | paired fit: H plus acquired Gamma | 295 / 295 | data/HER2ST/85df7411b987a7dec3feff9718b869a7a82091ec/B1/B1.tsv.gz |
| C1 / HER2ST_2021_C | unpaired reference RNA, no H use | 177 / 176 | work/research_20260929/her2st_cohort_inputs/C1/C1.tsv.gz |
| D1 / HER2ST_2021_D | unpaired reference RNA, no H use | 309 / 306 | work/research_20260929/her2st_cohort_inputs/D1/D1.tsv.gz |
| E1 / STNET_HER2ST_BC23567 | adaptive evaluation | 587 / 587 | work/research_20260929/her2st_cohort_inputs/E1/E1.tsv.gz |
| F1 / STNET_HER2ST_BC23810 | adaptive evaluation | 691 / 691 | work/research_20260929/her2st_cohort_inputs/F1/F1.tsv.gz |
| G2 / STNET_HER2ST_BC23903 | adaptive evaluation; remains G2 | 467 / 467 | work/research_20260929/her2st_cohort_inputs/G2/G2.tsv.gz |
| H1 / STNET_HER2ST_BC24044 | adaptive evaluation | 613 / 613 | work/research_20260929/her2st_cohort_inputs/H1/H1.tsv.gz |

H caches are `work/m1_encoder_full_v001/<section>.npz`, width768, containing
`embeddings`, `spot_ids`, `pixel_xy`, `grid_xy`. Producer
`src/m1_her2st_encoder.py`, SHA256
`34b919ac30ab7bfa5817799d33c29c314416a66b2f3878a1d5e7e341f31c146e`,
was recorded RNA-blind. It used Kaiko pathology ViT-B/16 release0.0.1, weight
SHA256 `a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78`,
one native lattice-pitch square, bicubic224, RGB .5/.5. Receipt:
`work/m1_encoder_full_v001/receipt.json`, SHA256
`5a9d3ae9a36157d6382d471d3086b614f5b5576af5c7e0503e1cbb0bdb547e4c`.
Current feature existence/hashes were checked; numerical content was not.

The first slice can learn a new head on these fixed features. Local raw JPEG
paths are inventoried, including B1's separate acquisition, but end-to-end image
encoder learning is outside this minimum and unmeasured. No nuclei masks,
single-cell truth, new foundation weights or fine-resolution assets were audited.
Hub asset inspection subsequently reports that all8 raw JPEGs and existing
Kaiko ViT-B/16 weights (343240902B) plus fixed timm source are present. Thus a
future image-adaptation route need not assume a new weight download; dense/early
tokens, gradients and actual encoding costs remain unaudited. No re-encoding
was run here. Nominal200um pitch does not calibrate JPEG mpp or capture diameter.
This is a native-support mean test; array pitch does not establish capture
diameter, per-JPEG mpp or finer biological resolution.

## Gene catalogue and fixed query identities

Reuse the historical128 literal IDs from
`work/count_development_20261014/run01/panel_before_counts.json`, SHA256
`8e714c8c6715f3559d2c46d4c16386759017a4f03dbf55b3da8b0dd3d6dfebbc`.
That catalogue was selected using A-D fitting headers, not current outcomes.
Its prior adaptive use remains; this is not a newly untouched gene catalogue.
No symbol remapping, expression filtering or target-based catalogue repair.
All128 genes in these same eight cases were historically exposed during six
full-panel experiments. "Paired-label-held-out" means held out inside THIS
candidate reveal/training interface; it does not mean project-unseen genes or
independent confirmation. Preserve full historical exposure in every report.

DRAFT deterministic split accepted for coordination: compute SHA256 over UTF8
`virtualst:offpanel:20261016:v1:` followed by the exact literal ID; sort lowercase
hex ascending, literal ID ordinal as tie-break; first64 are Q, remaining64 Gamma.
The exact lists and per-ID digests are in the companion JSON. List hashes use
UTF8 of each ID followed by LF, in hash-ranked order:

- Q: `3dd0e172c73c87c34bd829f6409cc075eabe36d6ef9e730648f455c836b927e8`.
- Gamma: `a0456bb9b430d41b7349963933644567d584571f065d49d4de30505115553cd5`.

All panels score those same Q identities. Header metadata shows complete G in
A1/C1/D1. B1 lacks a separate cached header JSON in this pass: inherited fit-header
selection supports its availability provisionally, but future header-only loader
validation is still required. E-H headers show genuine unavailable Q entries:

| Evaluation section | Q genes absent from header | Available Q headers |
|---|---|---:|
| E1 | FANCD2OS | 63 |
| F1 | FANCD2OS, RND2 | 62 |
| G2 | FMN2, ROPN1B | 62 |
| H1 | FAM196A, FANCD2OS, MYOZ3 | 61 |

F1 additionally lacks Gamma gene GPRIN2. Keep Q fixed and unavailable cells
masked; do not replace genes or treat absence as zero. Evaluated available-cell
count risk is therefore a partial-observation estimand, not complete64-gene risk.
Every arm uses the identical availability mask. Missing count-row supports are
A1:`17x14,18x20`; C1:`18x20`; D1:`11x17,17x14,18x20`. Those H supports remain
in place. Individual numeric validity/masks are unverified until a future legal
loader reads permitted values.

## Count, reference and preprocessing restrictions

Use the original ST array assay, **not Visium**, and the author-published
UMI-filtered retained-gene catalogue. The output is its conditional captured-count
mean, not biological molecules or full unfiltered transcriptome. Source export
history is incomplete; paper prevalence10 and pinned Rmd20 disagree. Ribosomal/
mitochondrial families are absent from these stored tables. Native stored zeros
are observations; absent headers/rows are missing. Exact ID joins and genuine
observation masks are mandatory. No positional join, zero imputation or rounding
of invalid/noninteger values. Source contract:
`knowledge/native_count_contract_20261014.json`, SHA256
`07108ca418849d6d7d2ceeda847e0b68821ec9a4d0e4b02c99267f08ea410d58`.

C/D RNA alone may expose all G for the shared reference B and static selection.
Their H caches are not supplied to the image fit. C/D are same-assay spot RNA,
not scRNA or extra independent patients. Fit K=8 nonnegative count dictionary,
column normalization and reference-only validation exclusively within C/D. Fixed
rank/budget is declared before A/B Q or evaluation outcomes. Do not retune K or Q
after a bad reference check. A reference-only reconstruction diagnostic does not
establish image predictability or source transport.

Fit H standardization and16-dimensional projection using A/B H alone; persist
them. Recompute from raw cached embeddings. Do not reuse prior fitted SVD, RFF,
offset, coefficients, teachers or checkpoints trained with A-D all128 genes.
No new SVD was computed in this metadata task. Include projection and reference
fit cost in the run accounting. A/B source IDs supply weights, not learnable
evaluation-section RNA intercepts.

Use unit exposure1. No target/pair Q-derived library total, full-panel total,
CP10k/log1p normalization, RNA QC, size factor, latent pseudo-label, target
intercept, feature choice, checkpoint or early stopping. Acquired-anchor-only
initialization is legal in principle; this construction instead uses one common
reference-only numerical initialization across panels and rounds, as specified
in the repaired method. The reference's own all-G statistics are legal extra
RNA information and must be shared by controls. Do not form any A/B full-G
derived scalar before masking. E-H numerical RNA is accessed only by the final
evaluator after prediction barriers.

## Acquisition and matched controls

Start with8 reference-only rank-revealing seed genes; add6 batches of4 from Gamma
to reach32 distinct acquired IDs. Every reveal remains charged and available;
never discard a read gene from the budget. Design subset: at most128 A/B H
supports, deterministically source-stratified before label reveals. Actual masks
enter global gene-block curvature. A seed-rank check alone is insufficient for
shared-parameter query support under partial observation. Verify exact T support
using the full legal candidate universe; use root's exact pseudoinverse or a
single fixed supported-universe quotient. Never project T onto each current
panel's range and silently discard unsupported Q directions. No ridge may be
reported as identification. Log numerical conditioning and unsupported designs.

Use a crossed design with the same frozen B and H transform:

| Panel / learner | Coupled positive shared head | Independent anchor-image predictions then same-B NNLS |
|---|---|---|
| Global acquisition32 | primary proposed arm | panel-mechanism control |
| Reference-only Q-targeted PERSIST32 | main equal-information comparator | crossed comparator |

PERSIST may choose freely from Gamma and target the same Q in C/D; do not force
our8 seeds into its panel. Its exact implementation, reference preprocessing and
selection opportunities need source inspection before freeze. If a static
statistical design is substituted, specify it fully, name it accurately and do
not label it a reproduced PERSIST. Charge every selector trial/validation choice.

The coupled head itself is a same-B direct positive reference-mixture model.
An identically parameterized direct-mixture description is an identity check,
not a separate independent method. If a distinct flexible mixture head is added,
declare its architecture/parameter count and charge the extra arm prospectively.
Suggested minimum independent-anchor model: `softplus(V phi)`, V32x17=544
parameters, followed by fixed same-B NNLS. It has a different parameter count
from the136-parameter coupled model; panel effects are assessed within each
learner family. Match each family's final hyperparameters/initialization/solver
across panels. Do not interpret generic positivity as unique versus NNLS.

Add one A/B-full128 coupled-head fit as a richer-information **reference**, not a
proven ceiling, and one C/D reference-only constant (equal-source masked mean,
no H/target adaptation). No fitted all128 historical model is warm-started.
Acquisition/provisional weights are discarded before final fresh refits. Log
per-arm32 labels, cross-arm union exposure and the richer arm128 separately;
comparison code reading multiple panels must not leak their union into an arm.

## Proposed finite budget and truth barriers

DRAFT configuration proposal, final values must be declared before numerical
intake: seed20261016; K8;16H components; panel32;8seed;6x4 acquisitions;
max128 design supports; fixed float64 tolerances; one invocation; one CPU thread;
3GiB RSS;512MiB outputs;1800s total and300s per fit/selection stage. These are
resource caps, not measured runtime or permitted outcome-dependent extensions.
Charge reference fitting, projection, SVD/factorizations, acquisition matrices,
all provisional/final fits, NNLS, PERSIST trials and serialization. If any cap
prevents the strongest planned control, report incomplete comparison; do not
quietly weaken it or widen the budget after seeing outcomes.

For the current head, the repaired source specifies Armijo initial step1 at each
step, factor.5, c=1e-4, at most50 halvings and100 accepted steps, with stopping
`norm(gradient)/(1+abs(loss)) <= 1e-6`, identically across final panels within a
family. Exhausting backtracking is a failure. Use the same reference-only
initialization numerically across panels; do not initialize each panel from its
own mean scale. Reference factorization and PERSIST stopping/validation
must still be specified after source/constructed-cost inspection, before a freeze;
this draft is not execution-ready while those are unresolved. No outcome-driven
seed/epoch/rank/panel sweep or rescue. Report actual solver status/gradient norms.

Seven acquisition-state provisional head fits (seed plus six cumulative refits)
and five final image fits (four crossed arms plus full128) are proposed, in
addition to reference/static-selector fits and the constant. Numerical failure
and output failure are retained. The primary strict arms never see A/B Q. Persist
their16 E-H fields and acquisition log **before** exposing A/B Q in a separately
scoped richer-reference branch. Then persist full-reference/constant fields for
24 total final fields before evaluating E-H RNA. No checkpoint/panel can change
after that barrier. This is a new masked experiment over already adaptive data;
historical all-panel exposure is disclosed, not erased.

## Outcomes and interpretation

Primary proposal: equal-source mean native Poisson deviance over the same
observed Q cells, retaining each source's effective denominator and unavailable
Q list. Report absolute and relative differences, all4 source directions and
reference-constant improvements. Fixed native-count MSE and fixed native-graph
count-difference MSE distinguish calibration from localization. Report within-
section gene-wise spatial correlation with predeclared undefined-variance rules;
never replace Q based on correlation or expression. No significance from spots
or resampling is equated to new independent patients.

Report retention `(D_constant-D_method)/(D_constant-D_full)` only if the denominator
is positive. The empirical full-label fit can lose; it is not an oracle bound.
No arbitrary efficacy percentage is proposed here. A new capability needs useful
fixed-Q image prediction and a material advantage over the strongest matched
panel/learner, supported beyond this adaptive slice later. If only learner family
helps both panels, credit that learner. If NNLS or a constant explains results,
do not credit image-directed acquisition. Unsupported Q, severe conditioning,
reference mismatch, no panel advantage or no image signal are substantive
failure findings, not permission for post hoc panel/rank/metric replacement.

## Scope limits retained for the hub

Author groups A-H were reported as individuals, but block mapping and additional
patient aliases remain unresolved. E-H images duplicate STNet source images;
HEST has recorded rehost aliases. Keep each known source family together.
Exact Kaiko pretraining nonoverlap is unverifiable. E-H are repeatedly adaptive;
none is independent confirmation. Earlier6 invocations/28 fitted objects/1540
updates and the teaching/precision failures, mass-dominated mixed allocation,
failed coarse screen and unfit stopped compilation retain their old meanings.
New SVD/reference/panel construction does not overwrite them.

No acquisition is needed for this draft. Raw/reference masks, B1 header-only
verification, exact comparator source implementation, numerical support,
reference fit/split/stopping and final run configuration remain prospective.
Only the two owned draft/metadata files were changed. Root/hub owns subsequent
interface construction and any separate run authorization.
