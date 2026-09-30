# HER2ST native input preparation for boundary-relational M1

2026-09-30 Asia/Shanghai. D085/D101; gpt-6.1-sol / ultra requested/accepted. **All seven requested native H&E/count pairs are now available and identity-verified in the new ignored cache. Schema checks expose an absent A1 marker column and six selection spots without count rows, so the molecular-region contract remains incomplete.** This serves the currently constructed boundary-relational N3 M1 learner. It is data-interface preparation, with no expression-value analysis, endpoint calculation, fitting, new partition, server/weight use or method-success claim.

## Acquisition and provenance

The [previous cohort access manifest](../../manifests/her2st_cohort_access_20260930_v001.json) binds author repository `almaan/her2st` at immutable version `85df7411b987a7dec3feff9718b869a7a82091ec`. The exact 14 payloads total **80,697,347 bytes**. The purpose/version/size/rights/destination/duplicate check was saved **before acquisition** in `manifests/her2st_cohort_inputs_20260930_v001.json`; the preserved pre-download snapshot is `work/research_20260929/her2st_cohort_inputs/pre_download_receipt.json` (15,154 bytes, SHA-256 `a158c3878a758df5739fd55c86ab41756b376b62a3bb3876a6fae0e69edf841e`). Source URLs are literal pinned raw URLs, with corresponding Git blob URLs in the manifest; no remote state was changed.

Duplicate checks across `data/` and `work/` found three already-present images. Byte count and Git blob SHA-1 establish exact equality between HER2ST **E1/F1/H1** and local ST-Net `HE_BT23567_D2.jpg`, `HE_BT23810_D2.jpg`, `HE_BT24044_D2.jpg`. Verified copies were placed in the requested new cache, preserving the originals and avoiding repeat network retrieval. This is confirmed image-file overlap and must enter the source/specimen/use-history crosswalk. Rehosting these slides cannot establish independent-source confirmation; patient identity and expression-matrix identity are still unresolved.

The remaining **11 files / 53,815,944 bytes** were downloaded from pinned public author URLs, all HTTP200. Three reused images supply **26,881,403 bytes**. Every final payload passes tree byte count, Git blob SHA-1 and SHA-256 verification; copied images also match the original local SHA-256. Acquisition wall time was 12.172 seconds. No other section, annotated PNG, archive or weight file was acquired. B1 was not downloaded, copied, opened or overwritten; the original raw/data directories remain intact.

| Section | H&E bytes | Compressed count bytes | Image acquisition |
|---|---:|---:|---|
| A1 | 28,071,304 | 1,033,376 | Pinned author download |
| C1 | 4,888,799 | 752,999 | Pinned author download |
| D1 | 6,944,209 | 1,251,370 | Pinned author download |
| E1 | 9,502,957 | 1,017,499 | Verified ST-Net copy |
| F1 | 10,224,131 | 1,778,749 | Verified ST-Net copy |
| G2 | 6,150,751 | 954,118 | Pinned author download |
| H1 | 7,154,315 | 972,770 | Verified ST-Net copy |

Payloads reside under `work/research_20260929/her2st_cohort_inputs/{section}/`. Counts retain `{section}.tsv.gz`; each H&E retains its exact author filename. **G2 remains G2**. The original paper's public processed-data route and previous CC BY4.0 source claim are retained as provenance; exact pinned GitHub per-file reuse/redistribution rights remain unestablished. Sources stay ignored and local, with no public redistribution claim or authentication/paid terms accepted.

## Header, spot-ID and pixel-coordinate checks

Each gzip stream was read to EOF, validating gzip CRC and tab-field structure. Only the gene header and first-column spot IDs were parsed; numeric expression fields were not parsed, summarized, thresholded or scored. Ordered header and spot-ID lists are saved in 14 ignored metadata JSON files (total 927,860 bytes), with hashes and exact paths in the final manifest. All seven headers and all count spot IDs are unique. Feature counts vary by section; headers alone do not explain the original feature filtering.

| Section | JPEG width × height | Gene/feature columns | Count / selection spots | Missing provisional marker header | Selection keys without count row |
|---|---|---:|---:|---|---|
| A1 | 6954 × 7435 | 15,045 | 346 / 348 | CD3E | 17x14, 18x20 |
| C1 | 9252 × 9932 | 15,557 | 176 / 177 | None | 18x20 |
| D1 | 9275 × 9885 | 15,661 | 306 / 309 | None | 11x17, 17x14, 18x20 |
| E1 | 9322 × 9922 | 15,701 | 587 / 587 | None | None |
| F1 | 9307 × 9855 | 14,861 | 691 / 691 | None | None |
| G2 | 9326 × 9863 | 15,258 | 467 / 467 | None | None |
| H1 | 9301 × 9869 | 15,029 | 613 / 613 | None | None |

Provisional markers checked exactly were `CD3D`, `CD3E`, `TRAC`, `CD8A`. **A1 lacks `CD3E`; the other six new sections contain all four headers.** Presence is an assay/header fact, not evidence of expression detection, T-cell infiltration or a valid biological program. Missing CD3E cannot be silently recoded as measured zero. The prospective program/panel rule needs an explicit source-availability policy before any outcome use.

All count spot keys are contained in the corresponding selection and finite author label-grid sets. E1/F1/G2/H1 match those sets exactly; A1/C1/D1 lack six selected grid keys listed above. No row was padded or removed and no new exclusion was chosen. These six source-selected locations therefore do not provide measured count-row truth in the downloaded native files. Earlier label-to-selection completeness remains valid; it does not imply label-to-count completeness.

For all seven JPEGs, Pillow reads JPEG/RGB headers, EXIF orientation is 1, and every selection `pixel_x,pixel_y` lies within the corresponding image bounds. Pixel arrays were not decoded. These checks establish dimensions and necessary coordinate compatibility; they do not validate morphology alignment, annotation-to-image scaling or physical registration. The [earlier cohort note](HER2ST_COHORT_ACCESS_20260930_v001.md) preserves F1's one and G2's eight nonfinite label-grid rows and the G1 annotated-image/G2 label naming discrepancy. Their disposition is unchanged.

## Sourced physical support and immediate limits

The original [primary article Methods, Array production](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8516894/fullTextXML) states a 33 × 35 array, 1,007 printed spots and **200 μm centre-to-centre pitch**. The root-supplied JATS was independently hash-checked and this section read: `work/research_20260929/endpoint/HER2ST_original_PMC8516894.xml`, 203,285 bytes, SHA-256 `0cb0892535b4f426c8622a3e8c7a2b8813351765ec8ca75ff15c5b8f56d14110`. The separate 100 μm phrase is malformed, so capture-spot diameter is not asserted. Per-JPEG microns-per-pixel, original array-to-image mapping and capture support remain unverified. Twenty-fold microscopy/section thickness do not determine JPEG mpp. Thus pixel geometry is available, while a micron-defined stromal band or capture-area operator still needs an explicit validated mapping.

**Method dependency resolved:** seven additional native image/count payloads, exact identities, dimensions, source gene headers and measurable spot-ID interfaces are in hand. **Dependencies remaining for a prospective card:** decide the missing-CD3E/absent-row policy from assay availability, reconcile unresolved morphology registration/rows, freeze the report/program/geometry, audit source-patient and prior-use overlap, and establish common information and patient roles. This does not require broadening the data inventory or changing M1; the root retains method construction and any scientific release.

The final [input manifest](../../manifests/her2st_cohort_inputs_20260930_v001.json) records all 14 bytes/SHA-256/Git blob hashes, immutable source URLs, pre-download receipt, duplicate identities, image metadata, exact unmatched keys, four-marker header flags, primary-source support, ignored audit-script hashes and scope limits. No core, existing evidence or B1/raw file was changed; no Git mutation command was used.
