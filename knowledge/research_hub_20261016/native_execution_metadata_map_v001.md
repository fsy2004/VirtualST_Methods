# Native execution input map / D219 source-only intake

2026-10-17. Read-only helper `/root/geometry_source_intake`, requested6.1-sol/ultra,
reported COMPLETE_STOPPED/ALLSTOP. It read existing source/JSON and hashed only the
small panel metadata; no biological image/RNA/features/weights opened or hashed,
no imports/tests/model/fitting or file writes. This map preserves its report for
the new execution adapter; it is not new data intake or scientific validation.

Extract image pins from manifests/m1_her2st_geometry_v001.json:
sections[i].source_identities.he_image.{path,bytes,sha256}. Extract selection and
count pins from knowledge/native_count_contract_20261014.json:
observed_inventory[i].{selection,counts}.{path,bytes,sha256}. Seven image headers
are in manifests/her2st_cohort_inputs_20260930_v001.json:schema_checks[i].image;
B1 header is experiments/B03_G0_B1/contract_result.json:image. Do not transcribe
SHA strings manually when a metadata-only preparation tool can bind them.

| case | proposed role | source isolation key | W x H | selection/count rows | L |
|---|---|---|---|---|---|
| A1 | fit | HER2ST_2021_A | 6954 x 7435 | 348/346 | 218 |
| B1 | fit | HER2ST_2021_B | 9260 x 9912 | 295/295 | 289 |
| C1 | fit | HER2ST_2021_C | 9252 x 9932 | 177/176 | 291 |
| D1 | fit | HER2ST_2021_D | 9275 x 9885 | 309/306 | 291 |
| E1 | score | STNET_HER2ST_BC23567 | 9322 x 9922 | 587/587 | 291 |
| F1 | score | STNET_HER2ST_BC23810 | 9307 x 9855 | 691/691 | 291 |
| G2 | score | STNET_HER2ST_BC23903 | 9326 x 9863 | 467/467 | 290 |
| H1 | score | STNET_HER2ST_BC24044 | 9301 x 9869 | 613/613 | 291 |

All image headers report JPEG/RGB; seven EXIF1, B1 EXIF unresolved until authorized
runtime inspection. No automatic orientation. L is int(round(cardinal-neighbor
median pitch)), an image convention from src/m1_her2st_encoder.py:35, not physical
capture/MPP. Eight decoded uint8 RGB arrays alone total2,085,148,875B by header
arithmetic; decoder/copies/caches and actual RSS are additional and unmeasured.

Non-B1 image/count roots: work/research_20260929/her2st_cohort_inputs/{case}/.
Images A1=9769_C1_HE_small.jpg, C1=5714_HE_BT_C1.jpg, D1=10426_HE_BT_C1.jpg,
E1=HE_BT23567_D2.jpg, F1=HE_BT23810_D2.jpg, G2=HE_BT23903_C2a.jpg,
H1=HE_BT24044_D2.jpg. Non-B1 selections:
work/research_20260930/her2st_metadata/data/ST-spotfiles/{case}_selection.tsv.
B1 root data/HER2ST/85df7411b987a7dec3feff9718b869a7a82091ec/B1/ contains
BT10737_C1_HE.jpg, B1_selection.tsv and B1.tsv.gz.

Preserve selection original row order. x/y must be finite EXACT integers; IDs are
unique literal f'{ix}x{iy}'. Centers are raw pixel_x/pixel_y, without rounding,
affine transformation or label/feature inputs. build_geometry uses the declared
source/case/W/H/orderedIDs/centers/L, P14, context_scale2, global origin0. Native
selection support IDs lacking a matching count row remain in geometry with
observation entries NaN/False: A1 17x14,18x20;
C1 18x20; D1 17x14,11x17,18x20. Retain geometry rows and observed count zeros.

Metadata correction: native_count_contract join prose says half-even, while
cohort.py:140 uses int(float(grid)); m1_her2st_geometry.py:114 already requires
integer selection grids. Half-even applies to label joins. Freeze EXACT-integer
selection semantics in NEW adapter and record the correction; preserve old files.

Reuse src/virtualst/data.py:load_her2st_counts with ordered support/gene IDs,
compressedSHA, assay/support/source and finite byte bounds (defaults16MiB
compressed/128MiB expanded). It validates compressed hash, exact integer Decimal
counts<=2**53, zero/missing/duplicate rules. It has no phase/role guard; NEW runner
owns that barrier. CountObservation.validate expects old ImageCase, so explicitly
bind IDs before constructing NEW Example. Old cohort.load_cached_image decodes
pooled768 features and is not a raw-RGB adapter.

Historical fit-header128 panel:
work/count_development_20261014/run01/panel_before_counts.json,
2447B SHA2568e714c8c6715f3559d2c46d4c16386759017a4f03dbf55b3da8b0dd3d6dfebbc.
Keys gene_ids128,anchor_genes16,fit_sections,fit_source_groups,seed20261014,policy;
no schema field. Preserve lexical output order and fit-header-only ancestry.
Held availability127/125/126/125 is metadata, not grounds to reselect genes.

All eight cases are adaptive and one cohort. Serial/source/knownSTNet/HEST aliases
remain isolated; global donor/block/pretraining overlap/capture/QC/export unknowns
remain. Clinical F-H letters are not joined/backfilled. Full report sent to the
existing METHODV012 before actual HUB008 transfer.

Read-only transcription review confirmed the panel pin, all eight source IDs,
dimensions/L/row counts and exact-grid correction. All eight count_only_ids are
empty; the listed missing entries are selection_only_ids. Review ALLSTOP, no
biological payload reads/hashes/imports/tests/file writes.
