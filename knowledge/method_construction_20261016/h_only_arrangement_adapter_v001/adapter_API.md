# New arrangement adapter API / source only

Only the new `h_only_arrangement_adapter_v001.release.VerifiedArrangementRelease`
is accepted. Claim and consume that release before `load_inputs(release)`.
No old release, numerical loader, old CLI or scientific invocation is reused.

`ArrangementInputs` exposes immutable `images`, `designs`, `coverage` maps and
`load_fitting_counts(case_id)`, `load_held_counts(case_id, gate)`. All eight
complete H contexts and designs are built before the count accessors exist.
An exclusive H-intake marker prevents a second H load, including after failure.
Each authorized count decode attempt is consumed before parsing its file.

H uses the four-member native feature NPZ (`embeddings`, `spot_ids`, `grid_xy`,
`pixel_xy`), full768 coordinates without PCA. Allocation-bounded NPY headers
are checked before no-pickle array allocation. Cached IDs/order/grid/pixel
coordinates must match the pinned original selection. The H graph contains
every retained native cardinal edge, including edges across ROI boundaries;
isolated supports remain. Patient identity remains unknown (`None`).

`compile_section_design(image, *, case_id, coverage_support_ids,
coverage_gene_ids)` returns `SectionDesign`. Its `rois` retains every occupied
native4x4/origin0 ROI, including EDGE_EMPTY, UNAVAILABLE_GENE_COVERAGE and
UNAVAILABLE_COUNT_ROWS. `quartets` is the unique union over the exact legacy
metadata-predeclared AVAILABLE bank only. Each available ROI declares all
original undirected internal cardinal edges, oriented by numeric coordinates,
and all15 unordered gene pairs in original six-gene order. `roi_metadata`
contains only available ROI records with `roi_id`, `quartet_indices`,
`n_declared_quartets`, `n_edges`. `quartet_weights` averages available ROIs then
their original declared quartets and aggregates duplicates. It sums to1 in
available cases and has no entries in A1. All304 ROI statuses are retained;
67 fitting and189 evaluation ROIs are the unchanged available bank.

Counts are pinned raw TSV.gz with a full ordered gene-header digest and exact
coverage row-ID set. Only the unchanged six gene columns are interpreted.
Integers are parsed exactly before float conversion; no rounding, normalization
or pseudocount occurs. Stored0 is observed. Absent native H rows and explicit
empty/NA/NaN/nan entries remain NaN with observed=False. Any such later gap
inside a declared quartet leaves its original ID and weight unchanged; root
evaluation must return unavailable risk and block the screen. Predetermined
coverage exclusions are metadata, not numeric-outcome filtering.

`CountsFrame` exposes immutable full-H-aligned `counts`, `observed`,
`image_identity`, `count_input_identity`, `role`, `provenance`, `identity`,
`validate_binding()`. Fitting frames have typed core H/training-truth ancestry
and can be wrapped in core `TrainingSection` with the design's quartets.
Held frames have role adaptive_evaluation and empty fitting ancestry. The
held accessor verifies the new global four-model/all16 held-prediction barrier,
including all four exact held design identities, before any held decode.

The metadata-only scan is `work/.../adapter/metadata_scan.py` and JSON. It reads
the pinned7e986 configuration, eight selection tables and NPY headers only:
no actual H values, pixels, counts, weights, predictions or outcomes are decoded.
Deterministic allocation numbers are not measured scientific fitting runtime.
