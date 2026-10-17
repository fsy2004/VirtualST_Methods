# HEST native-Visium human-breast metadata feasibility — v006

Closed 2026-10-16T23:59:48.975987+00:00. Finite metadata-only support for H-only dependent second-moment arrangement; no selected mainline, clinical genes, threshold, payload access or scientific fit.

## Finding

**No homogeneous-chemistry, documented independent-patient multi-study subset is established.** The official public GitHub v1.1 metadata has 8 human/Breast/native Visium records, all with empty patient fields. The smallest useful conditional preparation card is TENX39+TENX53: two different documented source blocks with incompatible reported ages (73 versus 60s), supporting a *deduction* of distinct anonymous donors if source metadata are correct. Both are native 55 um Visium spots / 100 um center spacing; TENX39 is FFPE probe-based and TENX53 fresh-frozen WTA. Their combination is a cross-chemistry feasibility option, not a homogeneous cohort or independent-study confirmation. [Source39](https://www.10xgenomics.com/datasets/human-breast-cancer-ductal-carcinoma-in-situ-invasive-carcinoma-ffpe-1-standard-1-3-0), [Source53](https://www.10xgenomics.com/datasets/human-breast-cancer-visium-fresh-frozen-whole-transcriptome-1-standard).

## Version and source identity

[Official HEST metadata](https://github.com/mahmoodlab/HEST/blob/3ddb5eaf5bd2a8133e0c0e8015816489a3d99dc3/assets/HEST_v1_1_0.csv) is pinned at GitHub head 3ddb5eaf5bd2a8133e0c0e8015816489a3d99dc3 (live head matches the cached source tree), CSV blob c4348a7787c030e403bebd73639892305b61970d, actual cached bytes 532,046, SHA256 61367f7991591550672cd214aa9d70263a65aff751a722ccb513dcab439110c5. The [official HF dataset](https://huggingface.co/datasets/MahmoodLab/hest) is pinned at 7e8d5a0b0aace41d8c8ec0f6ecea80e4ad2a61ec; card/latest listed table v1.3.0, auto-gated. CSV HEAD 401 and paths-info POST 401; public paginated tree listings succeed. Thus 8 refers to the public v1.1 table, not a claim that gated v1.3 has exactly 8. No access to an authenticated account was attempted.

## Independent units and aliases

| IDs | Provenance and consequence |
|---|---|
| TENX13/14 | Block A sections 1/2 from 10x; keep in one anonymous block/patient group. Different physical capture slides do not create patients. |
| TENX23/24 | Targeted Immunology and WTA from the same T1T2-A6 library, V19L29-095/A1. TENX23 is excluded as a separate unit. Their patch H5 listing has identical Git OID / bytes, which supports duplicate asset identity without a payload comparison. |
| TENX39 | Source block 738811QB section 1, female 73, source donor count 1; native Visium FFPE. |
| TENX53 | Source block 1168993F, female 60s; native Visiumfresh-frozen WTA. No global patient alias table. |
| TENX68 | Avaden CytAssist fresh-frozen probe-based; no inspected donor/block key. Do not count independently from vendor/page difference. |
| NCBI776 | Exact HEST subseries matches GSM7782699/GSE243275, super-seriesGSE243280. GEO describes FFPE 5 um Sample #1 serial Visium / Xenium sections, conflicting with cached HEST FreshFrozen. Group with JanesickSample #1/NCBI784-785; no proven alias to TENX13/14. |

The NCBI mapping uses [primary GEO sample metadata](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7782699) and the [original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10730913/). The source reports two Visium replicates; HEST exposes one record here, so the particular replicate/section remains unresolved. Original supplementary names include GSM7782699_filtered_feature_bc_matrix.h5, GSM7782699_spatial.tar.gz, GSM7782699_tissue_image.tif.gz and GSM7782699_cytassist_image.tif.gz; their bytes are unknown in the inspected metadata and no content was downloaded. The source FFPE description takes precedence over adopting HEST preservation blindly.

Exclude HER2ST PMID 34650042 / Zenodo 4751624 / SPA119–SPA154 and rehosts. Distinct HEST accession names are not proof against undisclosed cross-source patient overlap. All Xenium and legacy Spatial Transcriptomics rows are outside the native Visium request. No HEST benchmark breast patient count was reused.

## Exact per-ID file sizes (bytes; listing only)

File patterns here are exact for each listed ID: st/ID.h5ad, wsis/ID.tif, patches/ID.h5, metadata/ID.json. The source list and GitOIDs are in per_id_assets.json; LFS content hashes are redacted by the anonymous API and payload SHA256 remains unknown.

| ID | st counts+AnnData | WSI TIFF | image patches H5 | metadata JSON |
|---|---:|---:|---:|---:|
| NCBI776 | 243,948,207 | 903,400,753 | 770,094,440 | 1,092 |
| TENX13 | 162,517,118 | 1,460,715,309 | 589,845,872 | 2,060 |
| TENX14 | 168,795,894 | 1,499,515,303 | 621,748,624 | 2,061 |
| TENX23 | 10,773,752 | 1,702,952,343 | 669,437,192 | 3,050 |
| TENX24 | 134,302,243 | 1,580,011,808 | 669,437,192 | 959 |
| TENX39 | 101,766,545 | 1,148,885,389 | 389,143,128 | 2,172 |
| TENX53 | 145,690,851 | 2,448,042,297 | 748,564,544 | 2,077 |
| TENX68 | 82,339,375 | 1,377,092,169 | 251,490,384 | 1,997 |

HEST documentation advertises positions within the AnnData expression container; the main dataset listing supplies no separate native Visium coordinate file. Actual coordinate keys, barcode order, image/coordinate registration and count/raw layer are unread. patches/ID.h5 contains images, **not pretrained encoder features**; no per-ID embedding/feature file was found in the main dataset's complete 15,608-name API listing. The listed image-patch format is 224 × 224 px at 0.5 um/px; its compatibility with an entire-field arrangement still needs explicit adapter review. No model weights or values were fetched.

## Conditional minimum acquisition card

TENX39+TENX53 counts + full WSI + metadata total **3,844,389,331 B** (3.580 GiB). The alternative counts + provided image patches + metadata totals **1,385,169,317 B** and does not include full WSIs or pretrained embeddings. Do not add both routes automatically. These are listed transfer sizes, excluding extracted-image memory, features, scratch, environment and training cost.

Cached nb_genes is 17,943 / 36,601 and spots_under_tissue 2,518 / 4,898. Shared gene/probe identity, raw-count status, control-feature inclusion and exact coordinate joins remain unread. No gene panel is selected. HEST release is CC BY-NC-SA 4.0; inspected 10x originals are CC BY 4.0. GEO asset-specific license for NCBI776 is unresolved. Public metadata/filelisting does not establish approved HF payload access or redistribution rights. No encoder is selected: exact pretraining overlap with these public specimens remains **unknown**, and existing HEST benchmark model names/aggregate results do not establish nonoverlap or a per-ID feature cache.

Before a genuine source/patient-heldout field can be declared, resolve anonymous donor/block aliases and original section identity, freeze assay/chemistry/support and gene availability, verify approved access and exact acquired hashes, inspect raw count / coordinate / image joins and registration, and bind an encoder version/license/pretraining-overlap record if used. A third donor or independent study is not supplied by this packet. No current adaptive outcome was read; PID 67756 and 38 frozen sources were untouched.

## Receipts and limits

Companion files under literature/cross_domain_20261016/v006_h_only_arrangement/hest/: source_mapping.json, per_id_assets.json, minimum_acquisition_card.json, native_visium_breast_rows_v1_1.csv, sources.jsonl, search_log.json, acquisition_receipts.json and completion_receipt.json. Raw public metadata snapshots/HTTP receipts stay in ignored work/cross_domain_literature_20261016/v006_h_only_arrangement/hest/. Direct 10x HTTP returned 429, while public rendered pages were read through web.run; source quotes/locators are recorded and no raw HTML hash is invented. This is a metadata feasibility read, not a full HEST/Janesick paper read, patient-payload audit, HEST-ready data claim, model reproduction or scientific result.
