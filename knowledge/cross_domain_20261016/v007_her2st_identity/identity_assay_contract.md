# HER2ST identity and native-assay intake for the exact eight cases

2026-10-17. COMPLETE source/primary-metadata audit. No expression, features,
biomedical image payload, model weights, current numerical results or fits were
opened. Same sole repository and registered literature role; v001-v006 frozen.

## What is resolved

The [original Andersson2021 paper](https://doi.org/10.1038/s41467-021-26271-2),
PMID34650042/PMC8516894, explicitly designates eight individuals as patients A-H
in its opening Results paragraph (`Sec2/p[1]`). This is direct patient-letter
evidence, not an inference from the totals36sections/8patients. Methods
`Sec30/p[1]` and Supplementary Figure1(PDFp2) independently tie A-D to six
cryosections each and E-H to three each. The former are separated by32um;
the latter are consecutive; section thickness is16um. Replicates are sections
from one individual. These are author-reported patients, not independently
verified civil identities or physical block IDs.

The exact current config's eight case records were read as metadata only.
`root/case_file_trace.json` binds their source groups, roles and inherited file
hashes to the primary author repository at
`85df7411b987a7dec3feff9718b869a7a82091ec` (live HEAD is the same pin). Its
476-entry untruncated tree supplies the selected count/image paths and Git
objects. Existing acquisition and encoder receipts bind current feature/selection
hashes to those exact source images for all eight cases. Six currently used
count files match the earlier acquisition receipt; B1 uses its separate original
resource receipt; A1 has no count input in this config. No payload was rehashed
or decoded to make these links.

Official Rmd lines48-54 derive section IDs from count filenames and their
patient key from the first character. Together with the published patient/section
definition and primary-resource directory layout, this connects the selected
section names to the study's reported individuals. The clinical join in that
same code has a distinct version conflict, described below; it is not used to
certify E-H clinical attributes.

## Per-case certainty and the known STNet alias

| Exact case | Published patient; section count | Source-image specimen identifier / filename | Current role and certainty |
|---|---|---|---|
| A1 | A;6 | `9769_C1_HE_small.jpg` | Reported patient A; image/feature/selection trace confirmed; no count input because existing panel coverage is unavailable |
| B1 | B;6 | `BT10737_C1_HE.jpg` | Reported patient B; source/feature/count-metadata trace confirmed; fitting |
| C1 | C;6 | `5714_HE_BT_C1.jpg` | Reported patient C; source/feature/count-metadata trace confirmed; fitting |
| D1 | D;6 | `10426_HE_BT_C1.jpg` | Reported patient D; source/feature/count-metadata trace confirmed; fitting |
| E1 | E;3 | `HE_BT23567_D2.jpg` → STNet`BC23567_D2` | Reported patient E; exact known STNet source-image alias; adaptive evaluation |
| F1 | F;3 | `HE_BT23810_D2.jpg` → STNet`BC23810_D2` | Reported patient F; exact known STNet source-image alias; adaptive evaluation; legacy clinical-letter conflict |
| G2 | G;3 | `HE_BT23903_C2a.jpg` → STNet`BC23903_C2` | Reported patient G; exact known STNet source-image alias; adaptive evaluation; legacy clinical-letter conflict |
| H1 | H;3 | `HE_BT24044_D2.jpg` → STNet`BC24044_D2` | Reported patient H; exact known STNet source-image alias; adaptive evaluation; legacy clinical-letter conflict |

For E-H, source filenames are not the entire argument. The primary Mendeley
STNetv5 metadata (`patient,replicate,histology_image`, rows16/19/23/25 for the
selected files) links those images to BC23567/BC23810/BC23903/BC24044. Existing
2026-09-30 receipts establish byte/Git-object identity for all twelve E-H images
with that release, including the `C2a` to `C2` name change. This audit matches the
stored object/length evidence against the newly read pinned author tree and
checks the primary patient/replicate CSV. It reuses historical payload-identity
verification rather than claiming a new image-byte comparison.

Current RNA files remain the author A-H release matrices. Historical interface
checks show that STNet and HER2ST RNA exports are not byte-identical and differ
in gene namespace/row catalogues. Known image/specimen aliasing does not certify
raw-count measurement equivalence. Keep the existing
`STNET_HER2ST_BC23567/23810/23903/24044` isolation keys and merge known rehosts/
replicates as one source patient; do not count them twice in a combined benchmark.
Other undisclosed cross-study aliases remain unknown.

## The ten-row clinical workbook is not the eight-folder crosswalk

The official primary workbook `data/clinical_data/10_HER2+_info.xlsx` is40,611B,
Git blob`02f92ca83de1041477f916ff18e5ab45962fd9f4`, SHA256
`accd5bfcbcb89f79eeefd90d6f3cfcc05381217abf552a14d310deff3b293125`.
Sheet1 columnsA/B are Sample/Nr. Its rows2-11 contain
`A9769,B10737,C5714,D10426,E23567,F23626,G23810,H23903,I24044,J11121`.
Thus its F/G/H letter keys do not match the current image-folder F/G/H numeric
identifiers. The Rmd line46 also uses a hyphenated clinical-data path while the
tree has clinical_data; line54 joins by the derived letter. This is a source/
version reconciliation boundary, not evidence that the paper's clinical results
are wrong or permission to repair its code silently.

Supplementary Table2(PDFp30) confirms published patient letters A-H and receptor
status but gives no numeric Nr/BT/BC crosswalk. Table1(p29) is an ERBB2 comparison,
not that missing mapping. Do not backfill grade, node status or other legacy
workbook attributes into F-H by matching letters. The exact physical block and
absolute serial-section coordinates are also not established by filename
suffixes. Both metadata namespaces are retained in `root/clinical_key_conflict.json`.

## Native assay, units and selection limits

These eight cases are the original legacy printed oligo(dT) ST/`1k` array,
not the paper's separate Visium validation sample and not biological cells.
Primary Methods `Par42` describes a33x35 layout, nominal200um center spacing
and1007 uniquely barcoded capture locations. That sentence also contains a100um
value with awkward wording; this audit does not promote it into a calibrated
per-image diameter. Native capture-region counts and integer array coordinates
remain the output support. Feature crop sizes/pixel pitches do not establish
physical resolution, micron calibration or cell boundaries.

Methods `Sec25/Par44` specifies fresh-frozen16um sections and H&E imaging.
`Sec29/Par48` describes GRCh38/Ensembl86 mapping/counting, spatial demultiplexing
and UMI duplicate filtering; analyzed values are UMI-filtered gene counts.
The public Zenodo4751624 v3.0 record names processed count matrices/images and
CC-BY4.0; raw sequencing access is a separate restricted resource. Only safe
record/file-list metadata was read; no archive, password or raw sequence was
acquired or stored.

The v004 selection/export audit remains intact: selected-under-tissue metadata,
paper analysis filters and current distributed TSV rows are different stages.
Paper `Sec30` documents biotype/mitochondrial/ribosomal/gene-detection and
minimum300-gene spot filtering after merging; the Rmd consumes already existing
files with20/300 and50/300 input settings. None proves the current TSV exporter
or upstream H-only catalogue selection. Existing missing row causes remain
unknown; an unavailable row is not a measured zero. No new QC, gene, ROI, support,
denominator or split is selected here.

## Consequence for the current roles

Within the published study's reported patient labels, B/C/D are three different
fitting patients, E/F/G/H four other reported patients, and A remains unavailable
for the existing query. This resolves the narrower patient-letter ambiguity for
these bound files. It does not certify population independence, global aliases,
pretraining nonoverlap or untouched confirmation. All eight cases remain
repeatedly adaptive development material, including known prior STNet use.
No new invocation or metric interpretation follows. Hub alone integrates this
factual clarification and the clinical-key conflict into canonical records.

Evidence entry points: `paper_identity.md`, primary-paper/supplement receipts,
`root/case_file_trace.json`, `root/clinical_key_conflict.json` and the packet
manifest. Root read the primary JATS passages and the entire delegate note/
receipt, and visually checked Supplementary Figure1 and Table2. The source
field evidence is stronger than a generic section-count claim and remains
bounded by the actual primary metadata.
