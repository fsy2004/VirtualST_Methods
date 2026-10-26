# Formation/capture computational inputs

2026-10-26. D388 construction implementation, no acquisition, real fit or efficacy
validation. Implementation: `src/virtualst/formation_capture/inputs.py`.

## Executable interface

`QueryInputs(features, areas, edge_index, edge_weight, contact, capture, atom_ids,
bin_ids, gene_ids, metadata)` contains only lawful H/geometry/assay inputs.
`core_kwargs()` returns the six tensor names unchanged for FormationCapture.
Features are floating `[A,F]`, areas positive `[A]`; all floating tensors have
one float32/float64 dtype and device. Undirected edges are unique integer `[2,E]`
with `i<j`, fixed nonnegative base weights `[E]`. Contact J is coalesced sparse
COO `[A,A]`, zero diagonal, nonnegative, each nonempty row sums one; isolated rows
are zero. C is coalesced sparse COO `[I,A]`, nonnegative, every bin has positive
support. Core constructs L from local edges and its bounded symmetric modulation;
inputs never create a dense A-by-A adjacency. J acts on density, L on the field,
C on formed atom-integrated mass. These operators have separate roles.

`SceneMetadata` requires explicit scene/source/assay, coordinate and transform,
atom/mask/feature recipe, extractor/pretraining, capture-convention/sensitivity,
reference pixel-area, provenance and unverified-flag identities. Patient can be
None and remains unknown. Calibration fields `capture_diameter_um` and
`jpeg_microns_per_pixel` default None; `registration_verified` defaults False.
An explicitly declared image-coordinate convention can be used without asserting
physical registration. A convention/sensitivity ID must identify the fixed
geometry alternative and transform in the supplied provenance. It is not fitted
to query RNA. Finite sensitivity alternatives are separate declared inputs,
not a calibrated posterior over unknown geometry.

`capture_kind='probability'` additionally requires each C column sum <=1 for
disjoint native capture bins. `dimensionless_weight` permits larger weights,
whose scale belongs to the assay-aligned intensity convention, without a
molecular-probability claim. The caller supplies C directly or uses the rectangle
producer below to integrate capture weights against atom footprints. There is no
default diameter, pitch-derived footprint, learned target blur or implicit C.
Native bins must be disjoint. Overlapping shared-event summaries belong to the
core query aggregation operation, not independent Poisson training rows.

Ordered unique atom/bin/gene IDs are mandatory. The module never selects genes,
groups, scenes or a panel. Metadata is frozen with immutable tuples; incoming
tensors are detached and cloned, while PyTorch tensor storage remains mutable.
Call-time validation checks mutable numerical structure again; callers must not
mutate semantic identity or tensor contents between validation and computation.

## Deterministic geometry without acquiring images

`rectangular_microdomains(width_px, height_px, tile_width_px, tile_height_px,
reference_area_px2, coordinate_id, recipe_id, retained_cells=None, dtype=...)`
uses keyword arguments and returns `GridGeometry`. Half-open rectangles are
anchored at image origin `(0,0)`, clipped at right/bottom, ordered row-major and
nonoverlapping. Atom IDs encode recipe and grid `(row,column)`. Pixel area divided
by the fixed positive reference area gives A. Uniform normalized footprint is
`phi_a=1/area_px2` inside its retained rectangle and zero outside. This explicitly
keeps context crop extent out of mass. Partial final tiles have proportionally
smaller area and prior expected capacity.

`retained_cells` is an external deterministic whole-tile mask; omitted means all
tiles, not automatically detected tissue. A separately identified external mask
recipe is required in SceneMetadata. Pixel-level partially masked footprints
require an external geometry producer; this helper does not pretend to integrate
such masks. It accesses no pixels and runs no segmentation.

Only retained shared-face neighbors connect. Base conductance is shared face
length divided by center distance in image pixels, dimensionless in 2D. Contact
uses row-normalized fixed base conductances; isolated atoms receive no contact
term. Lookup and right/down neighbor construction use O(A+E) memory and work.
Changing tessellation changes the model; area consistency is not a tessellation
invariance claim or physical diffusion calibration.

## Executable fixed rectangle capture convention

`rectangular_capture(geometry, boxes_xyxy=..., bin_ids=..., efficiencies=...,
coordinate_id=..., convention_id=..., sensitivity_id=..., capture_kind=...,
max_work=...)` computes C for caller-supplied axis-aligned collection rectangles.
Every footprint, its collection efficiency/weight, identity and work cap is
explicit. No actual assay footprint is selected. The coordinate ID must match
the deterministic grid; rectangles must already be transformed into that frame.
For uniform atom footprint, exact arithmetic is
`C_ia=e_i*area(rect_i intersect atom_a)/area(atom_a)`.
Relative reference area does not enter this fraction: it enters atom mass A.
Thus a partial boundary atom has smaller capacity while partial capture removes
the correct fraction of that mass. Off-grid rectangle portions contribute zero;
a bin missing every retained atom is rejected rather than silently dropped.

Spatial buckets index atom rectangles using maximum atom width/height; this
search choice changes work, not the integral. Only candidate overlaps are tested
and positive intersections stored as sparse COO. `CaptureGeometry` returns C,
bin/coordinate/convention/sensitivity identities and actual bucket/intersection
counts. `max_work` bounds their sum including probability-footprint overlap tests;
exhaustion raises without returning partial C. Very large or heavily overlapping
footprints can require large work despite sparse storage; no linear worst-case
claim is made. No dense bin-by-atom or atom-by-atom matrix is allocated.

Probability mode conservatively requires nonoverlapping collection rectangles
and `0<e_i<=1`, ensuring the pointwise collection sum and atomwise C column sums
are at most one. This is sufficient, not necessary: valid overlapping probability
kernels require a different explicitly verified producer or supplied C.
Dimensionless-weight mode permits overlap and weights above one. These are
collection weights for separately declared native bins, not a claim that repeated
physical events are independent; overlapping same-event region summaries must
still use shared-event query aggregation. The core's native-bin declaration
continues to apply.

The rectangle producer consumes geometry from `rectangular_microdomains`; custom
overlapping polygons or partially masked atoms require a separate integrator.
It supplies no blur, circular footprint approximation, physical calibration or
transform estimation. A finite prospectively bounded sensitivity list consists
of separate explicit rectangle/efficiency choices and sensitivity IDs, recorded
in caller provenance; this function neither proposes nor searches that list.
`check_input_contract.py` under the scoped construction work directory is an
invented check of partial atom mass/capture, overlapping-probability rejection,
finite work, spot-feature rejection, native masks and fitted-scaler identity.
It is authored for root to run only after all source writers freeze.

## Training and fitting-only preprocessing

`TrainingScene(query, counts, mask, group_id)` is a distinct object. Counts and
boolean mask are `[I,G]` in exactly the query bin/gene order. Observed entries
must be finite nonnegative integers; observed zeros retain True masks. Missing
entries use zero storage and False masks, never become observed zeros. Native
ID-keyed joins must be completed by the future producer before this boundary.
Each training scene needs at least one observed entry. Group identity is explicit
patient/source weighting identity, not inferred from filename or scene. Unknown
global patient independence remains unknown. No split is created here.

`fit_feature_scaler(training_scenes, scaler_id=..., min_scale=1e-8)` computes
atom-weighted population mean/SD in float64 from supplied fitting-only raw
descriptors, with a declared SD floor. It streams scene moments, checks unique
fitting scene IDs and a common feature recipe, and persists immutable mean/scale,
fitting IDs, recipe and scaler ID in `FeatureScaler`. No group-balanced scaler is
implied. `transform` preserves tensor device/dtype. Query raw metadata uses
`scaler_id='identity'`; a persisted predictor may apply its saved scaler exactly
once internally. Refit on deployment features or target-dependent features is
not the contract. Fit membership is explicit caller responsibility, because a
numerical object alone cannot prove absence of held data.

## Current dependency and source boundary

Read sources: current PLAN18.1, full CONSTRUCTION, reconstruction coverage and
H-image intake metadata. The existing 768-dimensional cache contains native-spot
crop descriptors, not microdomain/cell features. Query validation rejects an
explicit spot `feature_unit`; relabeling an array cannot establish provenance.
Actual lawful atom features must be supplied externally with the exact ordered
atom identities, feature/extractor/pretraining recipe, fixed transform and
source provenance. No encoder or full H-to-atom producer is implemented here.

Coverage records eight raw H sections/eleven paths including aliases; pitch
200 micrometers is stated, while diameter, JPEG microns-per-pixel and registration
remain unverified. This work reads metadata, not real arrays or images. No 100
micrometer footprint, patient identity, panel, partition or source calibration
was invented. A runnable generic tensor interface is now authored; a real H-only
workflow still depends on an authorized atom-feature/geometry/C producer and its
identity verification. Small invented checks may establish interface behavior
after the writers freeze; they cannot resolve these empirical dependencies.
