# QUERY_PILOT_V001 — prospective DRAFT, source only

2026-10-17. Sole repository `C:/Users/fsy/Desktop/VirtualST_Methods`; V009 method owner
`01a145ce-2c57-7ac0-8b9a-6069a1b17b67` replaces the stopped V008 writer under the
verified scoped continuation receipt. This packet defines new interfaces and
an unlaunched pilot. It freezes no real-data configuration and authorizes no
numeric intake/fit. The earlier28 frozen files/results remain unchanged.

## Target and lawful prediction input

Primary query is a fixed4×4 **original native-lattice tile** average over all
internal cardinal edges in **both directions**. Keep the original six genes:

- A_i = Y_i,CXCL9 + Y_i,CXCL10.
- B_i = Y_i,CD3D + Y_i,CD3E + Y_i,CD8A + Y_i,CD8B.

All gene weights are1; no normalization, substitution or learned panel.
For tile t with directed internal edge set E_t,

    T_t(Y) = sum_(i,j in E_t) A_i B_j / |E_t|.

Use the general common-base overlap-corrected query implementation. Here A/B
genes are disjoint and edges have different native endpoints, so its correction
is exactly zero. Captured-intensity second moments require the stated conditional
measurement premise; without it the observed-assay product query remains the
target. This is not contact, interaction, threshold probability, cell resolution,
biological abundance or capture-free coactivity.

Prediction input is **H&E plus the provided retained native catalogue**. Features and
query geometry are RNA-free conditional on that supplied catalogue. Neither the
current source trace nor an RNA-blind feature extractor proves that selection
of the catalogue itself was H-only. No whole-slide deployment or H-only ROI-
selection validation is established by this pilot.

## Exact geometry and provided-catalogue provenance

`src/m1_her2st_geometry.py:build_geometry` validates source selection `x/y` as
finite exact integers and forms IDs `integer_x + 'x' + integer_y`. Its cardinal
links have Manhattan distance exactly1 on these original indices. `new_x/new_y`
are adjusted coordinates used in empirical image mapping; `pixel_x/pixel_y`
locate JPEG crops. They do not define native cardinal topology. No diagonal,
kNN/radius expansion, inferred missing node or bridge is introduced.

The encoder `src/m1_her2st_encoder.py:sources` uses the same source `x/y` and
selection order, with `int(float(...))`. The independent geometry validation
establishes exact integrality for the registered selections; a new caller must
not inherit that truncation as permission to round an arbitrary coordinate.
`PilotImageCase` requires integer dtype and exact ID/coordinate agreement.

Tile rule: floor-divide each `(x-origin_x,y-origin_y)` by4. The origin must be
supplied explicitly; **DRAFT proposes `(0,0)` as a NEW computational bin anchor**,
independent of case minima, RNA, tissue outcome or a physical-origin claim.
All occupied tiles remain in the bank. An edge crossing a bin boundary is outside
this fixed query by definition. Internal edges are counted once per orientation
and receive equal weight, so the fixed denominator is the original number of
directed internal edges. No internal edge means unavailable, never a zero label.

Primary source for the geometry contract:
`manifests/m1_her2st_geometry_v001.json`, selected fields
`source_geometry_rule.native_adjacency`, `physical_support`, `interface` and
each section's counts/paths govern this contract. An initial root unbounded
text request was truncated; it was not treated as a complete source read.
Scanner mpp, capture diameter and area are null. The paper's nominal200um array
pitch is not a measured micrometer band, JPEG calibration or cell-contact scale.

The registered original article JATS
`work/research_20260929/endpoint/HER2ST_original_PMC8516894.xml`, **Sec30,
Pre-processing**, reports filtering its merged analysis matrices by biotype,
ribosomal/mitochondrial families, gene prevalence and spots with fewer than300
unique genes. [Original article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8516894/fullTextXML).
This establishes **paper-analysis RNA QC**. It does **not** establish that the
current selection TSVs/released exports are exactly that QC output. Direct pinned
selection/export code lineage was not established in this slice; the exact
provided-catalogue QC ancestry is **UNRESOLVED**. Preserve this uncertainty in
source-case/query provenance. No additional search was launched to resolve it.

## Metadata-only feasibility and eight-case ledger

Receipt: `work/method_construction_20261016/query_pilot_v001/coverage_metadata.json`.
It reads3487 original integer coordinate/ID rows from registered selection TSVs,
checks their hashes against the encoder receipt, and combines existing count-row
presence metadata with `work/research_hub_20261016/clinical_query_header_receipt.json`.
It reads **zero numeric count rows, zero embedding arrays and zero JPEGs**. The
producer scripts were inspected, not executed. This is coverage, not signal or
numerical-validity evidence.

| Case | Source isolation key | Role | Native sites | Occupied tiles | Internal-edge tiles | Metadata-eligible tiles |
|---|---|---|---:|---:|---:|---:|
| A1 | HER2ST_2021_A | retain unavailable | 348 | 30 | 29 | 0 |
| B1 | HER2ST_2021_B | fitting | 295 | 28 | 27 | 27 |
| C1 | HER2ST_2021_C | fitting | 177 | 18 | 16 | 15 |
| D1 | HER2ST_2021_D | fitting | 309 | 29 | 28 | 25 |
| E1 | STNET_HER2ST_BC23567 | adaptive evaluation | 587 | 51 | 48 | 48 |
| F1 | STNET_HER2ST_BC23810 | adaptive evaluation | 691 | 55 | 53 | 53 |
| G2 | STNET_HER2ST_BC23903 | adaptive evaluation; remains G2 | 467 | 42 | 41 | 41 |
| H1 | STNET_HER2ST_BC24044 | adaptive evaluation | 613 | 51 | 47 | 47 |

All304 occupied tiles are retained. Fitting uses67 metadata-eligible tiles from
three source groups; evaluation uses189 from four. These are not67/189 independent
patients. A1 lacks **CD3E** in its actual header, so its entire unchanged query
bank is unavailable; do not drop CD3E, replace genes or call this an eight-case
complete evaluation. H-only conditional predictions may still be produced for A1.

Row-presence gaps remain A1:`17x14,18x20`; C1:`18x20`;
D1:`11x17,17x14,18x20`. Original geometry/edges remain. A tile is eligible only
when every active endpoint's required genes/count row is observed; an isolated
node unused by that tile's edge kernel does not impose an extra coefficient.
Eligibility is declared from header/row metadata before numeric truth. Any later
missing cell in a declared eligible tile **fails fixed-population evaluation**;
never remove that tile, renormalize its edges, assign zero ridge weight or
silently score a subset. Native zero counts remain observations.

## Source feature lineage and typed interfaces

Caches: `work/m1_encoder_full_v001/<case>.npz`, source order, width768.
Receipt `work/m1_encoder_full_v001/receipt.json` declares no RNA read, one native
pitch-square crop, bicubic224, RGB .5/.5. Encoder source SHA256
`34b919ac30ab7bfa5817799d33c29c314416a66b2f3878a1d5e7e341f31c146e`;
Kaiko release0.0.1 weight SHA256
`a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78`.
Per-case image/selection/feature hashes and exact paths are in the metadata
receipt; this slice did not decode the caches. Encoder pretraining overlap,
block identities and additional patient aliases remain unresolved. E-H have
known STNet image/rehost overlap and all eight cases have prior adaptive use.

New pure `query_pilot_v001/contract.py` supplies:

- `PilotImageCase`: case/source IDs, exact native IDs, integer grid, embeddings,
  H artifact/producer identities and provenance. It accepts no RNA features or
  target library total; its catalogue QC ancestry remains unknown.
- `CountCoverage`: header gene IDs and count-row IDs only; no expression values.
- `SixGeneCounts`: exact six-gene subset/reorder, native integer counts and bool
  mask. Observed invalid/fractional/negative/nonfinite counts fail validation;
  they do not create a data-dependent inclusion mask. `aligned(support_ids)`
  marks absent entries NaN/False; `program_totals(support_ids)` returns two unit
  program sums only on complete six-gene rows.
- `build_tile_queries(case,tile_width=4,tile_origin=...)`: all occupied tile
  queries, sparse `FixedQuery` objects, directed edge indices and tile keys.
  It receives no count object. `build_cardinal_queries` remains an alternate
  center-neighbor helper, not the primary pilot target.
- `metadata_query_eligibility` and `evaluate_count_queries`: preserve all query
  IDs and fixed denominators; explicit unavailability/NaN, never a filled zero.
  `unexpected_unavailable_query_ids` must trigger the runner/metrics failure rule.

Exact ID reordering is legal; duplicate IDs, float/adjusted grid inputs and
case/source/plan mismatch reject. Query-rule ID, per-instance fingerprints,
image producer/input ancestry and metadata eligibility fingerprints stay separate.

## Fitting and comparison proposal

Only B1/C1/D1 fit any transform/model. All781 fitting H rows may fit the shared
source-balanced standardizer. **Common program mean head uses the full standardized
768-dimensional H representation**, a positive readout and one fixed L2 setting;
it is not restricted to PCA8. Six-gene complete-row metadata currently permits
777 fitting rows; actual numeric validity remains unexamined. Unexpected missing
or invalid counts do not permit changing that declared fitting population.

One H-only **PCA8** transformation for query features fits B-D only. Keep all fit
IDs, source weights and transform ancestry. Freeze one identical mean checkpoint
for every second-stage arm. Unit exposure1; no total-library/CP10k/log RNA
normalization, query-derived H preprocessing, target offset or E-H adaptation.
The same program means define `Q_mu` by contracting the unchanged tile kernel.

Five arms: fitted query constant, `Q_mu`, calibration residual ridge (intercept
and `Q_mu`), additive-image residual ridge, and pair-outer-image residual ridge.
The three ridge arms use fixed lambda1 with an unpenalized intercept; no search.
They share the same mean checkpoint, legal H, fitting tile bank, query targets
and opportunity. Additive H includes common context/program-side pooled image
features; pair-outer adds kernel-weighted outer products of the two endpoint
feature vectors, retaining the exact same directed edge bank. Root's feature
compiler must persist exact column order, transforms and penalty vector before
freeze. The target is raw `T-Q_mu`; no fitted-mean-centered covariance label.

Latest prospective output policy: **uniformly apply max(0,f) to all five primary
arm outputs**, persist raw predictions and raw metrics as diagnostics, and never
clip T. For this fixed nonnegative-kernel/unit-program integer-count query,
T>=0, so projection to the nonnegative cone cannot increase pointwise squared
error. This is a known constraint, not a post-outcome rescue. Do not extend the
claim to signed programs, signed kernels or surrogate targets. Generic older
ridge APIs remain unconstrained and unchanged; the new caller owns this wrapper.

## Risk, attribution, cost and truth barrier

Primary risk: equal-source mean of uniform squared errors on each source's
unchanged metadata-eligible tile set, for the projected predictions. Give every
arm the identical population. For each source with uniform tile averages,

    mean_q(f_q-T_q)^2 = (mean_q f_q-mean_q T_q)^2
                       + mean_q[(f_q-mean_q f_q)-(T_q-mean_q T_q)]^2.

Report both exact components: source offset and centered spatial pattern, plus
per-source paired differences and corresponding raw-output diagnostics. These
test-truth means are post-barrier diagnostics, not fitted deployment intercepts.
Correlations require a predeclared undefined-variance rule. Tiles/edges share
measurements; neither edge counts nor tile counts are outer independent units.
No clinical useful-effect threshold is established here and no endpoint is
changed retrospectively from old experiments.

Charge seven fitted objects separately: standardizer, PCA, mean head, query
constant and three ridges. Charge label/query formation, all matrix operations,
prediction, persistence and any common feature inheritance. The implementation details below make the current finite choices explicit; the
real-data configuration and transitive input/source release remain un-frozen. Suggested finite
resources are seed20261017, float64, one CPU thread, mean-head Armijo max100,
1800s total/300s stage,3GiB RSS and256MiB outputs. These are proposals, not a
frozen configuration, observed cost or authorization to extend after outcomes.

Before the held E-H count provider is called, persist **all seven fitted objects
represented by six model IDs** (standardizer and PCA share one projection artifact),
eight mean fields and40 query prediction fields (five arms×eight cases), including
raw and projected predictions and geometry-unavailable records. A1 predictions
remain conditional H outputs with no complete six-gene validation. Empty-edge
tiles persist explicit unavailability. Only then may the evaluator form T and
score the declared populations. No threshold/seed/lambda/panel/source/kernel
rescue after this barrier. Constructed entry points use toy arrays only; no real
loader invocation or fit has occurred in this source-only packet.

## Remaining pre-run facts

Exact current catalogue QC lineage, numeric count/signal adequacy, actual H
numerical rank, source/role manifests and full transitive real-run freeze remain
unresolved or prospective. Fixed source-level settings below are DRAFT choices,
not an executed scientific configuration. No large data,
weights, install or server is needed for the metadata draft. Earlier adverse and
mixed results retain their frozen meanings; this new target is an explicitly
new adaptive test, not a reinterpretation of their endpoints or independent
confirmation. The complete new pilot packet is indexed by its completion receipt; canonical
files, Git and all earlier28 frozen files remain outside this worker scope.


## Actual minimum implementation settings and limits

The newly constructed runner uses full-D standardized program means, slope-only
L2 lambda1, two independent softplus outputs for the fixed identity program
readout and unit exposure. Query H uses fit-only PCA8. The common native mean-row
population is fixed from B-D header/count-row metadata BEFORE values are requested;
every declared row must then contain all six actual observed values. Even an
unexpected missing cell inside an already-ineligible ROI fails the mean fit instead
of silently shrinking that row set. PCA continues to use all provided B-D H rows.

The finite head uses full-batch Armijo alpha1 restarted each step, c=1e-4,
50halvings,100accepted steps, and relative gradient norm/(1+abs(loss))<=1e-6.
Initial per-program intercept means use only declared fitting program sums with
an initialization floor1e-6. The lower learning API defaults to logit bound60;
**this caller's explicit prospective option is700**, the existing head's maximum
finite domain, to avoid silently inheriting a smaller response range. It is not
biological truncation evidence. Out-of-domain or line-search failure is reported,
not repaired after outcomes. Both rank tolerances are1e-12; no PCA dimension shrink
or ridge/lambda search is performed. Real numerical intake is still unreleased.

At fixed H transform this PARTICULAR identity-readout head has a strictly convex
count-mean objective: for mu=softplus(eta), mu'>0 and mu''>0,

    f''(eta)=mu''+y[(mu')^2-mu*mu'']/mu^2 > 0, y>=0,

because exp(eta)>log(1+exp(eta)). Positive fitting weights plus lambda1 on slopes
and a nonzero intercept column make each finite head's parameter objective
strictly convex; the training-logit bounds are convex constraints. This does not
imply a100-step fit reaches stationarity, recover an unrestricted conditional mean,
prove source transport, or apply to a general multi-program B mixture. Record
actual status, steps and final gradient norm. A max_steps checkpoint remains a
finite-optimization/mean-family limitation, not established conditional covariance.
Earlier generic/frozen method statements retain their original scope.

Fixed ridge column counts are2(calibration),18(additive H),82(kernel pair-outer H).
Both orientations of every internal edge are included, so pooled left/right H
are identical and the pair-outer matrix is symmetric. These are raw column counts,
not independent design rank; no directional biological interpretation follows.
Each ridge retains its own fitting-only feature scaler and augmented least-squares
solve, with lambda1 and an unpenalized intercept. Their joint timed fit is one
artifact/fitting object with two learned components; separate scaler/SVD times
are not instrumented and are not invented. Seven returned fitting objects thus
contain ten learned components. Failed stages/costs are retained; any unknown
partial suboperations/updates from a thrown fit are labeled unknown.

All six model IDs and48 H-only field IDs are required by the seal. Raw and final
max0 forecasts share each query field artifact. The gate verifies all persisted
bytes before AND after every provider invocation, including the last H1, and the
runner verifies again before consuming persisted predictions and committing its
result. Self-consistent rewritten field hashes do not supersede the original
sealed byte hashes. File checks are point-in-time and do not defeat an adversarial
external filesystem race; this is a computational workflow barrier, not a security
or H-only-provenance proof.

## v004 support-population reconciliation

The complete source audit in
`knowledge/cross_domain_20261016/v004_support_population/support_population_contract.md`
separates the paper's alignment/counting/analysis QC from current supplied files.
The pinned author Rmd reads existing ST-cnts and spotfiles before later20/300 and
50/300 analysis calls. It supplies no demonstrated exporter for those inputs;
current selection/count-export stage is unresolved. Missing2/1/3 rows have UNKNOWN
cause: do not label them zero, background, a300-gene exclusion or export failure.
Seven ID-only snapshots have count-row order different from selection order; B1's
295/295 coverage is inherited metadata, not a newly opened raw file. Exact joins
remain mandatory. No missing-at-random or end-to-end H-only selection claim follows.

The generic cohort context graph at native Euclidean radius1.5 includes diagonals.
The current query uses Manhattan1 directly and does not import that graph. The
explicit(0,0)/(1,1) fixture has distance<1.5 but NO query edge. Image crops retain
actual registered selection pixels; integer-affine offsets38.65--67.73pixels do
not provide scanner calibration. The risk is conditional on the provided retained
catalogue C and declared eligibility M. The model's prediction features receive H
and that fixed geometry, not the count-availability ledger used solely for fitting
population declaration and scoring. No new tissue-wide deployment proof is made.

## Distinct future actual execution interface

The source now provides a separate `actual_scientific` entry point. This is SOURCE
construction, not approval of a real configuration or a real invocation. The
constructed array entry still accepts only `constructed_fixture` provenance and
reports zero scientific fits/updates. Actual inputs are never relabeled to pass it.

`release.verify_actual_release(config_path, expected_config_sha256)` uses only the
standard library. It requires the approved hash of the exact config bytes, exact
fixed roles/programs/query/arms/numerical settings/budgets, all operational input
pins and the complete local Python import closure including package initializers.
It checks bytes without NPZ/gzip decoding. The source closure is discovered from
local import statements, not by importing the numerical engine. Operational input
pins cover each cache and selection and seven count streams; A1 has no count pin.
Pinned caches do not resolve upstream catalogue QC or encoder pretraining overlap.

An exclusive output directory and immutable lease precede decoding. A separately
exclusive invocation marker is consumed before loading and survives failure; there
is one invocation with no retry. The loader reuses `cohort.load_cached_image` and
`data.load_her2st_counts` with fixed byte/allocation caps, exact native coordinate
validation and explicit ID joins. Count header/row metadata is supplied in the
approved config, then checked inside the permitted provider. All B-D count values
remain lazy until fitting. E-H has no numeric header/shape/value probe before the
typed, complete persisted six-model/48-field barrier is sealed and bound. Every
actual count provider is one attempt per case. A1 is never opened for counts.

The engine charges input decoding and count-provider stages to the same wall,
stage, memory and disk budget. Returned fitting objects and accepted optimization
steps enter the ledger before the post-stage cap check. Actual production mode
reports its actual fit and update totals; seven complete objects contain ten
learned components. `result.json` includes its own byte size in the output budget,
reserves256KiB for failure evidence and is exposed only after a flushed pending
write. Pending/final postchecks remove only this invocation's result on failure,
retaining learned artifacts, costs and compact computed metrics.

The command-line module defaults to help and requires all of
`--execute-actual`, `--config` and `--expected-config-sha256` to proceed. It verifies
the release and claims output before lazily importing the numerical engine, and
sets the numerical thread environment to one. No real CLI invocation is made in
this packet. Tests may explicitly pass a fresh fixture root to the Python verifier;
that root is constrained to owned ignored work, and is unavailable through the CLI.
Those files are wholly invented and remain computational evidence. Actual-format
fixture output identifies `invented_disk_fixture` and `scientific_evidence=false`;
production counter tests do not add them to the historical scientific ledger.
CLI wall time starts after argument parsing, before importing the verifier, and
includes byte preflight, output claim and numerical imports in the1800s cap. It
excludes interpreter startup. Direct Python API time starts at actual-run entry
and excludes its caller's earlier verification/claim/import work. Both boundaries
and elapsed time before budget initialization are recorded; no unmeasured full
interpreter-to-exit cost is claimed. Final result costs are a pre-final-write
snapshot with subsequent write checks, as explicitly recorded by the ledger.

Source construction preserves the same fixed target, common max0 policy, exact
source-equal risk and prospective comparison. All four held cases are adaptive.
The packet's METHOD/completion receipt records the final tested source and actual
review status. The hub's separate independent acceptance and any real-data release
remain subsequent actions owned by that hub.
