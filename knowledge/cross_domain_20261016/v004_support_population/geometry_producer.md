# Native support geometry and feature-producer provenance

2026-10-17. Finite v004 metadata/source audit. No RNA count rows, feature-array
payloads, image bytes/pixels, model imports or fitting were accessed. V001–v003
remain frozen. Exact current source hashes/locators and metadata calculations:
`literature/cross_domain_20261016/v004_support_population/geometry/`.

## Conclusion and claim boundary

The present information contract is **H&E plus the provided retained native
support catalogue**, with separately declared author annotations where used.
The local feature producer does not read RNA and preserves every supplied
selection row. This establishes an RNA-blind *downstream extraction*, conditional
on that catalogue; it does not establish that the catalogue was generated using
H&E alone. Every current selection row having `selected=1` does not exclude
upstream expression QC, tissue selection, or an earlier export intersection.
Original selection-generation/export-stage history is unresolved by the local
geometry/encoder records. Article analysis-QC thresholds cannot identify that
stage retrospectively.

Integer-lattice adjacency is available. A calibrated physical-distance band,
capture footprint, cell contact, pure image-derived ROI-selection claim, or
unselected-slide population is not established. No support/gene/patient/mask,
query selection or role was changed here.

## Coordinate identities and exact binding

**Current metadata, rechecked:** all eight selection TSVs have fields
`x,y,new_x,new_y,pixel_x,pixel_y,selected`; all3487 retained rows have finite exact
integer x/y, unique literal IDs `int(x) + "x" + int(y)`, and selected1. Counts by
section are A1/B1/C1/D1/E1/F1/G2/H1 =348/295/177/309/587/691/467/613.
Selection hashes match the geometry manifest, encoder card and execution receipt.
Ordered-ID hashes are saved without reading any RNA or embedding values.

The coordinates have different roles:

| Field | Binding/use | What it does not establish |
|---|---|---|
| integer x/y | Native array ID and grid topology | Exact JPEG center or physical distance |
| adjusted new_x/new_y | Empirical adjusted image-grid position | A new native ID or regular physical lattice |
| selection pixel_x/pixel_y | Actual crop center in the associated JPEG frame | Scanner micrometers/pixel or capture diameter |
| label-table x/y and pixels | Morphology-label matching in another coordinate frame | Direct interchangeable JPEG coordinates |

`src/m1_her2st_geometry.py:97–129` rounds finite label x/y half-even to native
keys, requires a matching selection key, keeps selection row order, and copies
selection pixels. Nonfinite/unmatched labels remain explicitly unresolved.
Label pixel coordinates do not replace JPEG crop coordinates. The historical
manifest's annotation-to-JPEG affine QA records a scale/vertical-axis change;
that is registration evidence, not an independent reassessment of pathology.

**Empirical metadata relation:** using historical JPEG dimensions W,H from the
existing render receipt, all eight files satisfy

```
pixel_x approximately (new_x-1)*W/32,
pixel_y approximately (new_y-1)*H/34.
```

Maximum two-dimensional discrepancy is0.00703pixels across the retained rows,
consistent with recorded decimal precision. This is an observed correspondence,
not newly recovered author calibration code. The historical best affine fit
from integer x/y directly to JPEG centers instead has per-section maximum errors
38.65–67.73pixels. Use actual selection pixels, not idealized integer-grid crop
centers. JPEG dimensions and earlier overlay/decode results were reused as
historical QA; no JPEG was opened or visually inspected in v004.

## Adjacency is a contract, not a coordinate synonym

`m1_her2st_geometry.py:152–167` looks up existing integer neighbors `(x+1,y)`
and `(x,y+1)`: Manhattan distance exactly1, no diagonals, pixel-radius rule,
bridging through missing sites or kNN completion. Adjusted/pixel neighbor lengths
vary. The nominal200um array pitch is a source claim retained in the historical
manifest, not measured local spacing. Scanner mpp, capture diameter and area are
null there. Multiplying grid steps by200 does not create those measurements.

**Distinct current code:** `src/virtualst/cohort.py:167–179,182–199` defaults to
integer Euclidean radius1.5, which also includes diagonal neighbors. For example,
A1 has646 cardinal edges and620 additional diagonal edges under that rule.
Both graphs are deterministic given the retained catalogue; they are different
query/support contracts. A cardinal query cannot silently reuse the generic
loader's default edge list. Cardinal adjacency licenses only an array-neighbor
description on observed retained nodes, not a physical-contact interpretation.

## Producer, preservation and downstream attachment

`src/m1_her2st_encoder.py:35–61` reads the supplied selection TSV in literal
order, uses selection pixels, derives IDs with `int(float(x/y))`, and computes
the median JPEG distance over integer cardinal pairs. The current exact-integer
metadata makes this truncation agree with the stricter geometry validator;
do not generalize that agreement to fractional future selections.

Full mode uses `range(len(ids))` (`:94–97`); there is no expression/detection QC
or selected-flag filtering in this producer. It rounds pixel centers half-even,
crops a square with side round(median cardinal pixel distance), bicubic-resizes
to224, and scales RGB by0.5/0.5 (`:106–123`). Out-of-bounds crops fail, rather
than being silently removed. `:130–143` saves embeddings, IDs, pixel_xy and
grid_xy in that same order and records image/selection/code/weight hashes.

The current source SHA256 is
`34b919ac30ab7bfa5817799d33c29c314416a66b2f3878a1d5e7e341f31c146e`,
matching the historical full card/receipt. Their eight site counts equal all
selection rows. This packet did not reopen or rehash NPZ/image payloads;
their recorded identities are inherited, not freshly validated. The imported
`frozen_kaiko_encoder.load_local_model:194–220` supplies only model construction/
weights, not that module's separate ST-Net crop/selection runner.

`cohort.py:209–235` checks archive IDs against the selection set, binds each stored
ID to its expected grid/pixels, rejects mismatch, and preserves stored order.
`feature_identity.py:13–26` adds the common producer contract while retaining
per-case feature/selection provenance. Its own documentation makes caller
verification explicit: the envelope does not prove upstream support selection,
encoder training nonoverlap, or an unrecorded export history.

## Source-stage and evidence limits

The separate author-source delegate reports that pinned Rmd reads existing
ST-cnts and ST-spotfiles before applying later analysis QC, and contains no
exporter for those inputs. That finding is collaborator-reported here, with its
exact primary-source receipt owned by the author audit. It does not identify
which QC generated current count exports or why particular retained IDs lack
count rows. No such cause is inferred from downstream geometry or ID matching.

Source pin85df7411b987a7dec3feff9718b869a7a82091ec identifies the cached author
snapshot; source terms/per-file redistribution rights were not newly verified.
Historical RNA-blind unit checks and visual alignment support their stated
downstream behavior only. Strongest defensible description: prediction and
queries conditional on the **given retained native catalogue**, using the
specified lattice graph and JPEG mapping. Pure H-only catalogue generation and
physical/clinical interpretations require additional provenance/evidence.
