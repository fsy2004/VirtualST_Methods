# Support population for the prospective native query

2026-10-17. Finite metadata/source audit. No RNA numeric rows, embeddings or image
payloads were read; no gene/support/patient/mask, query, code, run or old packet
was changed. Source pin: almaan/her2st@85df7411b987a7dec3feff9718b869a7a82091ec.

## Supported input and population

Name the input **H&E plus the provided retained native spot catalogue**. The local
encoder preserves that catalogue and uses images/coordinates without consulting
RNA values. This establishes downstream image-feature extraction conditional on
provided supports. It does not establish end-to-end H-only catalogue/ROI selection.

Let C contain supplied native IDs and coordinates, M the declared measurement-
availability metadata, and K the prospective query rule. A comparison on eligible
queries estimates performance conditional on C and the fixed eligibility rule.
Unknown upstream RNA-dependent retention may change this population. Shared C/M
and frozen rules permit a fair **given-retained-catalogue** comparison; they do
not establish transport to every tissue location or an unselected H&E population.
If M is used only to declare scorable truth, it is not silently passed as a new
prediction feature or used to redraw K. Queries requiring missing truth remain
unavailable under their original denominator. No missing-at-random assumption is
introduced to repair the unresolved source history.

## Evidence chain, with stages kept separate

| Stage | Direct evidence | Limit |
|---|---|---|
| Array alignment | Original JATS Sec27/Par46 describes Cy3-based spot detection/alignment | Registration is not the retained-tissue inclusion rule or evidence of pure H&E selection |
| Count generation | JATS Sec29/Par48 describes mapping/gene counting, barcode handling and UMI duplicate filtering | Does not identify every later filter applied to the currently released ST-cnts blobs |
| Supplied spot selection | Cached author README line28 describes selected tissue spots used to subset raw gene-count matrices | No inspected selection-generation script/log establishes its full inputs, rejection history or absence of RNA QC |
| Published analysis QC | JATS Sec30/Par49 describes biotype/ribosomal/mitochondrial gene exclusions, genes present in fewer than10 spots and spots with fewer than300 genes | Analysis description is not an export manifest linking those exact operations to current selection or count files |
| Pinned Rmd | Reads existing ST-cnts tables and ST-spotfiles, then calls InputFromTable with20/300 for one object and50/300 for another | These are downstream analysis calls; no writer for those input tables was found. They cannot establish the current export stage or explain missing rows |
| Current local extraction | Encoder source, historical full card/receipt and selection metadata bind all3487 rows | No RNA-value filter in that producer; original upstream catalogue generation remains unknown |

The Rmd's20/50 settings and the paper's10 setting must retain their separate
object/version contexts. No exact external STutility execution/version was
reproduced. The primary data-availability text describes processed count matrices;
it supplies no demonstrated Sec30-to-current-blob exporter. A procedure can be
documented without proving that a particular release file is its output.

Pathology annotation is another layer: JATS Sec3/Par9 and the README distinguish
pathologist-labelled regions from expression-cluster labels. Neither a manually
annotated example section nor the presence of pathology labels proves how every
selection catalogue was generated. Declare any supplied annotations separately
when a query uses them. The current audit chooses no new labelled ROI.

## Actual retained catalogue and missing count IDs

All eight selection TSVs contain x,y,new_x,new_y,pixel_x,pixel_y,selected. Every
retained row has exact finite integer x/y, unique `x`+"x"+`y` ID and selected=1.
The all-one flag describes only retained rows; omitted/rejected candidates are
not in these files and their selection criterion cannot be recovered from it.

| Section | Selection rows | Registered count IDs | Selection IDs absent from counts |
|---|---:|---:|---|
| A1 |348|346|17x14,18x20|
| B1 |295|295|none in historical geometry record|
| C1 |177|176|18x20|
| D1 |309|306|17x14,11x17,18x20|
| E1/F1/G2/H1 |587/691/467/613|same|none|

Total3487 supplied supports versus3481 registered count IDs. Seven existing
ID-only JSON snapshots were re-compared with selection sets; no count IDs lie
outside their selection sets. B1's295/295 coverage is inherited from the frozen
geometry manifest because it has no separately registered ID-only JSON there;
the raw B1 count file was not reopened. Count-row order differs from retained
selection order in every one of the seven rechecked snapshots. Join by exact
ID, never row position.

**Cause of the2/1/3 missing rows is UNKNOWN.** ID differences prove unavailable
published rows, not low expression, zero molecules, a300-gene failure, a manual
exclusion or a particular export operation. No numeric count inspection, implied
zero-fill, gene substitution or case removal was used to make that cause seem
known. A1's separately known missingCD3E header is a distinct gene-availability
issue; it is not explained by these spot differences.

## Coordinates and adjacency

Integer x/y define IDs/topology; adjusted new_x/new_y and selection pixel_x/y
serve different roles. Reused historical image dimensions and current selection
metadata satisfy empirically

    pixel_x approximately (new_x-1)*JPEG_width/32,
    pixel_y approximately (new_y-1)*JPEG_height/34,

with maximum discrepancy0.00703pixels. This is a metadata correspondence, not
recovered author calibration code. Directly fitting integer x/y to crop pixels
instead has historical maximum errors38.65--67.73pixels. Use actual selection
pixels for JPEG crops; do not replace them with idealized integer-grid centers.
Label-table pixels belong to a separately registered frame and are not directly
interchangeable with JPEG centers.

The verified m1 geometry uses existing integer neighbors(+1,0)/(0,+1): Manhattan1,
no diagonals or bridges through omitted sites. The current generic cohort loader
uses Euclidean integer radius1.5 and includes diagonals (A1:646cardinal plus620
diagonal edges). These can be separate declared image-context/query graphs; a
cardinal query must not silently inherit the default radius graph. Neither
adjusted coordinates nor nominal200um pitch proves scanner mpp, capture footprint,
a calibrated physical band or cellular contact. Those physical fields remain null.

## Producer and prospective handoff

The encoder reads selection rows in supplied order, crops at their actual pixels,
uses median cardinal pixel spacing for crop context, and processes all rows in
full mode. Historical source/card/receipt hashes and3487 row counts agree. This
audit did not open or rehash NPZ/JPEG payloads. Current cohort source checks stored
IDs/grid/pixels against the supplied selection. It cannot certify unrecorded
upstream sample selection. Recorded image-only extraction must not be upgraded
into a source-wide no-RNA-selection proof.

Before a prospective run, freeze the exact C, ID order, graph/query origin/rule,
gene catalogue, availability ledger and fitting/evaluation roles. Keep A1's
unavailable target ledger. The hub's B-D fitting/E-H adaptive evaluation and
4x4-grid proposal remain a DRAFT; this packet adopts no new ROI/population or
physical scale. Do not regenerate support from counts, remove missing sites,
renormalize the query or use later outcomes to improve eligibility. Where source
history remains unknown, report a comparison conditional on supplied retained
supports and fixed observable queries, without claiming pure H-only ROI selection.

Exact hashes/locators: root `metadata_receipt.json`, `author_pipeline.md` and
`geometry_producer.md`, with corresponding source registries under
`literature/cross_domain_20261016/v004_support_population/`. Raw-count-file hashes
are inherited only; no RNA payload was opened to revalidate them in this audit.
