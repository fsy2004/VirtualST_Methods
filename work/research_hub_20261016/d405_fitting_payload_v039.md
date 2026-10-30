# D405 PLAN21.8 existing-F read-only payload closure

Status READ_ONLY_F_PAYLOAD_AUDIT_COMPLETE_NO_SCIENTIFIC_RELEASE. Scope was ONLY
the existing A1/B1/C1/D1 fitting payloads, metadata/source and F token-bank
stat/headers. No model import/fit, panel/threshold selection, rank admission,
scientific ranking, image/weight decode, extraction, install, download, server,
Git or deletion occurred. Held E1/F1/G2/H1 arrays and label values stayed sealed.
The machine companion retains exact paths, SHA256, original/converted comparison,
panel maps, read actions and unresolved facts. No final method/mainline is selected.

## Actual values, alignment and retained missingness

All 17,193,023 stored raw F count entries were scanned rowwise. Every stored
entry is finite, nonnegative and numerically integer; no raw NaN/Inf/fractional
or negative entry was found. This confirms numeric integerity, not UMI identity,
capture independence or exact export-QC processing. All four raw count headers
are unique symbol/locus identifiers, with no ENSG-prefixed identifiers. Stored
zeros remain real observed count entries. No low-count rows were excluded.

| F case / patient isolation key | H descriptor rows | Count rows / gene columns | Stored zero fraction | Raw entry maximum | Row-total range |
|---|---:|---:|---:|---:|---:|
| A1 / HER2ST_2021_A | 348 | 346 / 15045 | 0.8463964561 | 232 | 4-14714 |
| B1 / HER2ST_2021_B | 295 | 295 / 15109 | 0.8933831110 | 325 | 1-27060 |
| C1 / HER2ST_2021_C | 177 | 176 / 15557 | 0.7628212526 | 360 | 1-35768 |
| D1 / HER2ST_2021_D | 309 | 306 / 15661 | 0.7733815277 | 465 | 740-29690 |

Original count orders differ from descriptor order in ALL four cases. There
are no count IDs outside descriptor support. The 1129 feature rows and 1123
count rows require a keyed left join. Six original descriptor nodes lack counts:

- A1: `17x14`, `18x20`.
- C1: `18x20`.
- D1: `17x14`, `11x17`, `18x20`.

The existing converted full-catalogue count NPY/mask files were read-only mmap
compared against every raw count row, exact IDs and gene order. Numeric and mask
mismatches were ZERO. The six missing rows contain exactly 92,630 NaN cells and
92,630 false mask cells, including every gene in those case catalogues. They
are not observed N0 rows, and may not become synthetic zeros or auxiliary
teacher observations. Keep their H nodes/context unchanged. Missing-row causes
remain UNKNOWN. Raw/converted SHA256 values match the existing metadata; current
original and converted payload bytes are unchanged after the audit.

Every raw F count gzip, selection TSV and descriptor NPZ matches its retained
SHA256. A1/C1/D1 gzip Git-blob SHA1 values also match the pinned author objects.
B1 is the older separately retained acquisition path; its SHA256 matches, but
the bounded existing metadata provides no corresponding expected Git-blob pin.
No new acquisition or remote equivalence verification is invented for B1.

## Source and count namespace limits

The common catalogue ID `HER2ST_AUTHOR_RETAINED_CATALOGUE_2021` is NOT a patient
isolation key. Use the four HER2ST_2021_A/B/C/D keys. Source-paper/author records
identify four distinct reported individuals inside ONE HER2ST cohort; repeated
sections, gene panels and rehosts do not multiply independent people. Spot IDs
are field-local: pairs of F cases share 88-259 unqualified grid strings, so
global joins by spot string alone would collide. Global donor/block aliases
and encoder pretraining overlap remain UNKNOWN.

The original assay is printed oligo(dT) 1k spatial transcriptomics, with mixed
capture supports, not Visium or cells. Cached original Methods Sec29 describes
GRCh38/Ensembl86 mapping, barcode demultiplexing and UMI duplicate filtering
(pipeline1.6.0). That establishes the PRIMARY study processing definition.
The local retained `ST-cnts` symbol export has UNKNOWN exact QC/export stage;
the converted assay provenance explicitly says `QC_export_stage=UNKNOWN` and
`source_version=null`. Integer values and matching download bytes do not fill
that semantic gap. Causes of the missing selected rows are also unresolved.
Raw-file headers/counts and selection metadata remain intact.

STNet Ensembl-catalogue matrices and author retained-symbol matrices are not
numerically interchangeable by catalogue name. E-H rehost aliases are known
metadata, not a second cohort. No held arrays were opened to compare those
exports, so exact STNet/author numeric equivalence stays UNCHECKED.

## Existing 15/128 panels: metadata availability, not new selection

The retained IFN15 order is in companion `panels/symbols/IFN15`. The retained128
order comes from
`energy_ownfit_local_qualification_v002/run01/ownfit/deployment/forward/metadata.json`
at `/bundle/preparation/gene_ids`, SHA256
`7270d3c7f56769dacc64e79b789602f0b3ba8db6e71b3169ddd3a326b90dff4f`.
Its historical recipe is patient-equal raw-gene mean then lexical, selected on
B1/C1/D1 fitting RNA. It is not an independent prospective panel for a fold
that excludes B/C/D unless that adaptive ancestry is explicitly respected.
Neither panel was selected, enlarged or thresholded in this audit.

Both panels occur uniquely in each F header. Companion `cases/panel_maps`
records exact per-case zero-based GENE-ONLY column positions and absent rows.
IFN15 has 16,845 observed F entries; 90 missing feature-row entries stay false.
The 128 panel has 143,744 observed entries; its 768 missing-row entries stay
false. Earlier H availability claims remain historical, not newly verified.

The external IFN Ensembl mapping and its `zero_based_gene_row` are annotation
coordinates in another catalogue, NOT these TSV positions. For example ISG15
is author gene-column7 whereas the retained external row is42; IFIT1 external
row17655 exceeds several author catalogues. Passing those indices directly
would silently change genes or fail. Rebind by exact symbol and gene order.
F header intersection13538 and union17136 are descriptive namespace facts,
not a new panel or admission of useful conditional mixture rank.

## Raw768 descriptor ancestry and physical coordinates

All four raw NPZ `embeddings` are finite float32 [n,768], with unique full
support IDs. `pixel_xy` is finite float64 [n,2], `grid_xy` int64 [n,2]. Feature
IDs/grid/order equal the corresponding selection TSV exactly; pixel arrays
have zero difference from recorded selection pixels. Selection flags are all1.
JPEG pixels and lattice indices are recorded coordinate systems, not physical
mpp/capture-diameter or registration certificates.

Actual producer source `src/m1_her2st_encoder.py` matches recorded SHA256
`34b919ac30ab7bfa5817799d33c29c314416a66b2f3878a1d5e7e341f31c146e`.
Source/runtime plus existing receipt identify a frozen Kaiko ViT-B/16 0.0.1
image-only route: one native lattice-pitch square, bicubic224, RGB .5/.5,
`model(...)` final token pooling to768. The pinned local timm default uses token
pooling; the source constructs num_classes0, freezes/evaluates the model, and
does not read RNA. Current cache hashes match that receipt. No RNA-adapted
ancestor was found in THIS named raw768 recipe. This is static-source/receipt
and payload-identity evidence; no encoder or weight was loaded this turn.
Recorded weight SHA is
`a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78`;
pretraining patient overlap remains UNKNOWN.

Existing learned tail/response exports and their preprocessing are separate
ancestors, not interchangeable raw features. Reusing any RNA-adapted tail,
all-F scaler/reference or BCD-count-selected panel while holding one of those
sources out would leak that excluded source. Fit the current FeatureScaler
inside the actual fitting-source boundary; do not substitute an older global
fitted scaler. No learned state arrays were opened or admitted here.

## Existing complete197 route: location and missing payload facts

The raw768 route does NOT preserve original local/context complete197 states
or a trainable final-block path. It is a candidate HField input contract,
not automatic admission of the original full-information production requirement.
Do not settle the reduced route merely because these arrays are smaller.

Existing F-only alternatives were located by metadata/stat and representative
NPY headers, with token values and token-member byte hashes NEVER read:

- `energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json`:
  1704 referenced F members; 722 missing at those exact paths. ALL A1 members
  are missing. B/C/D local and context shards are present by stat, with sampled
  actual headers [4,197,768] float32; 176 geometry and 24 weights members among
  B/C/D are missing. Bank descriptors are [n,2312], not the raw768 NPZ.
- `native_response_optimized_local_actual_v002/run01/study/image_bank/bank.json`:
  ALL1704 referenced F members are missing at those paths. Other case metadata
  can remain listed; no held member was stat/header opened by this audit.

Bank image_spec and producer code describe frozen first11 blocks, complete197
before block11, local plus twice-side context, distinct role-owned block11/norm
tails and row-major14x14 token geometry. This differs from final pooled one-crop
raw768, despite sharing the recorded pretrained weight. Surviving token values
are NOT newly authenticated merely by metadata/header presence. Missing members
may involve historical retention/catalogue recovery, but restoration, deletion
and any recoverable-copy claim are outside this audit. No images/extraction
or route substitution was attempted.

To satisfy the original full-information requirement, root must resolve an
exact complete retained197 bank/recovery binding and a lawful current method
adapter/comparison preserving that information; current HField accepts only
[n,768] and cannot silently reinterpret [n,197,768] or RNA-adapted role tails.
This is a concrete unresolved input/model seam, not scientific gain or a new
resource/card release.

## Minimum admitted-type binding and stop condition

For the audited raw768 candidate seam: stable case+recipe field_id; ALL stored
spot_ids; original float32 embeddings; recorded float64 pixel_xy; explicit
producer/weight/preprocessing/pooling feature_identity and actual NPZ hash.
TrainingField uses patient isolation key, the prospectively declared ordered
symbol panel, exact spot+symbol left join, float64 native counts, and false/NaN
for absent rows/genes while observed zeros stay true. PartitionContract must
list the actual fitting subset and disjoint excluded patient keys; panel,
scaler, reference and supervised ancestors must obey that same boundary.

These type bindings preserve the six missing nodes and all original files,
rows, masks and genes. They do not assert MAR, shared scalar nuisance,
auxiliary block validity, mixture rank, source transport, native identification
or real predictive utility. No model, fit, rank/threshold selection or held-H
opening follows from this audit. Scientific fit NONE; both full goals remain
UNPROVEN and final mainline remains UNSELECTED.

The bounded audit used1MiB hash reads, one TSV row at a time, readonly converted
NPY row views, and small F NPZ members (largest1,069,184 bytes); every read was
below512MiB. First execution completed all F value scans, then failed only on
an unavailable PRIVATE NumPy header API. The unchanged-data completion used
public header readers. Two actual F numeric passes are recorded (8 raw gzip,
8 converted assay and8 descriptor open events total), preserving that software
failure. All F data were already historical/adaptive and this access is added
to that status. No pristine-validation claim is made.
