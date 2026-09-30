# HER2ST cohort access: eight source groups, incomplete endpoint contract

2026-09-30 Asia/Shanghai. Small metadata-only dependency check for N3 M1 under PLAN4.39 / D101; all current agents use requested/accepted gpt-6.1-sol / ultra under D100. **The pinned author source supports a candidate with one H&E-derived morphology-label section from each of eight author-reported patient groups A–H. It does not yet establish a complete, independently verified eight-patient development cohort.** No RNA count payload was opened/downloaded, image acquired, fit run, endpoint outcome calculated, or patient split created. The previous [B1 audit](ENDPOINT_FEASIBILITY_20260929_v001.md) is reused without repeating its outcome inspection.

## Exact section and morphology availability

The [immutable author tree](https://api.github.com/repos/almaan/her2st/git/trees/85df7411b987a7dec3feff9718b869a7a82091ec?recursive=1) is complete (`truncated=false`, 476 entries). It contains 36 count files, 36 H&E JPEGs and 36 spot-selection files: A/B/C/D each have six sections, E/F/G/H each three. Within A–H, **only A1, B1, C1, D1, E1, F1, G2 and H1 have author pathologist spot-label TSVs**; the other 28 sections lack these labels at this pin. A separate J1 label has no matching J1 count/image/selection among the 36 and is excluded from this candidate inventory.

The [author label README](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-pat/lbl/README) identifies the labels as extracted from annotated H&E. The main README's `res/ST-pat/` path is stale; the actual files are under `data/ST-pat/`. Expression-cluster labels and stereoscope proportions elsewhere in the tree are RNA-derived; they were not acquired and cannot supply H&E-only compartment definitions.

| Author group | All available sections | Morphology section | Label / selection rows | Finite unique grids matched | Invasive / connective labels | Nonfinite label x/y |
|---|---|---|---:|---:|---:|---:|
| A | A1–A6 | A1 | 348 / 348 | 348 | 284 / 24 | 0 |
| B | B1–B6 | B1 | 295 / 295 | 295 | 63 / 95 | 0 (prior audit) |
| C | C1–C6 | C1 | 177 / 177 | 177 | 128 / 37 | 0 |
| D | D1–D6 | D1 | 309 / 309 | 309 | 140 / 111 | 0 |
| E | E1–E3 | E1 | 587 / 587 | 587 | 340 / 17 | 0 |
| F | F1–F3 | F1 | 692 / 691 | 691 | 577 / 56 | 1 |
| G | G1–G3 | G2 | 475 / 467 | 467 | 140 / 110 | 8 |
| H | H1–H3 | H1 | 613 / 613 | 613 | 90 / 169 | 0 |

This is a morphology inventory, not a molecular endpoint result. “Connective tissue” is a possible stromal compartment; it does not establish adjacent stroma, a physical band width, or an immune-exclusion state. In situ cancer remains a separate class. A–H are author source-group identifiers; patient independence and block/section mappings were not independently established here.

## Pairing checks and unresolved rows

Label columns are `Row.names,x,y,pixel_x,pixel_y,label`; selection columns are `x,y,new_x,new_y,pixel_x,pixel_y,selected`. On **all seven newly fetched sections**, finite label grid keys `round(x),round(y)` equal the corresponding selection key set one-to-one, with no duplicated finite keys or unmatched finite keys. Every selection row has `selected=1`. F1 contains one additional label row with nonfinite grid coordinates (immune infiltrate); G2 contains eight (adipose tissue). All nine remain recorded and unresolved; this audit makes no exclusion/repair decision.

The tree has `data/ST-pat/img/G1_annotated.png` but labels `G2_labeled_coordinates.tsv`. A targeted G1 selection crosscheck shares only 393 keys with G2's 467 finite label keys (74 label-only, 48 G1-only; G1 has 441 keys). **Renaming G2 to G1 would invalidate the observed pairing.** The labels consistently map to G2 selection, but the annotated-image naming discrepancy needs source/visual registration resolution. No annotation image was downloaded.

Label annotation pixels and selection image pixels differ in inspected examples. Matched grid IDs route labels to selection `pixel_x,pixel_y`; original-image orientation, scaling and registration must still be checked before an H&E overlay. These are spot labels, not polygon masks, pixel contours or a callable segmentation model. A deployment contract must either explicitly permit supplied H&E annotations or provide an independently evaluated H&E-only mask procedure under the same information budget for all methods.

## Missing payloads and biological contract

These payloads exist in the tree; existence and sizes do not prove a successful future download, registration or RNA pairing. Counts use `data/ST-cnts/{section}.tsv.gz`. Only the B1 trio is present under the existing pinned local HER2ST acquisition directory; this round checked filenames/sizes only.

| Section | Exact H&E path at pin | Image bytes | Compressed count bytes | Local status |
|---|---|---:|---:|---|
| A1 | `data/ST-imgs/A/A1/9769_C1_HE_small.jpg` | 28,071,304 | 1,033,376 | Not acquired |
| B1 | `data/ST-imgs/B/B1/BT10737_C1_HE.jpg` | 4,850,462 | 657,516 | Already local; inventory only |
| C1 | `data/ST-imgs/C/C1/5714_HE_BT_C1.jpg` | 4,888,799 | 752,999 | Not acquired |
| D1 | `data/ST-imgs/D/D1/10426_HE_BT_C1.jpg` | 6,944,209 | 1,251,370 | Not acquired |
| E1 | `data/ST-imgs/E/E1/HE_BT23567_D2.jpg` | 9,502,957 | 1,017,499 | Not acquired |
| F1 | `data/ST-imgs/F/F1/HE_BT23810_D2.jpg` | 10,224,131 | 1,778,749 | Not acquired |
| G2 | `data/ST-imgs/G/G2/HE_BT23903_C2a.jpg` | 6,150,751 | 954,118 | Not acquired |
| H1 | `data/ST-imgs/H/H1/HE_BT24044_D2.jpg` | 7,154,315 | 972,770 | Not acquired |

The seven missing candidate H&E/count pairs total **80,697,347 bytes by tree metadata**, excluding annotated PNGs and transport overhead. None was fetched. The seven count-row keys, feature identifiers and marker/panel presence remain unverified. The four-marker B1 observation in the earlier report cannot be generalized across patients. RNA-derived source enrichment files are not substitutes for a prospective fixed program.

Physical microns-per-pixel, grid pitch, capture-spot diameter/support, and their relationship to JPEG rescaling remain unverified by these metadata. Thus a micron-defined stromal band, region contrast operator or assay-cost interpretation is not yet executable. No adjacency/connected-support screen has been performed; sparse connective labels (e.g. E1 has 17) are a design constraint to inspect under a fixed geometry, not a reason for outcome-driven exclusion. Author patient/block crosswalks, duplication with ST-Net/rehosts, encoder pretraining overlap, per-file rights, and fitting/tuning/evaluation roles remain unresolved. No independent confirmation cohort is created by adding serial sections.

**Concrete result for M1:** the missing morphology-label access route is open for all seven remaining author groups, and corresponding finite spatial keys are compatible. Complete the seven image/count acquisition and ID/header checks, resolve the G annotation registration and nine unmapped rows, establish physical support, then freeze an H&E-only region/program contract and patient roles before any scientific comparison. This dependency check does not change the method hypothesis, authorize a new card, select M2 or claim headroom/improvement.

## Reproducible small-source receipt

All 17 new small raw-source requests returned HTTP200: main README, label README, seven label TSVs, seven corresponding selections, and G1 selection for the naming crosscheck. Their source payloads total 346,213 bytes; with the 112,190-byte tree, **458,403 bytes** were acquired. For each unmodified cached payload, byte length, SHA-256 and Git blob SHA-1 were checked against the pinned tree. The main README cache removes public archive unlock text; its source and redacted-cache hashes are recorded separately without storing that text in this report or manifest. No license file appears in this pinned tree. The earlier report routes the paper/data rights to CC BY4.0, while the exact GitHub files' reuse/redistribution license remains unestablished; raw copies stay ignored/local.

| Section | Label bytes | Selection bytes |
|---|---:|---:|
| A1 | 22,117 | 12,879 |
| C1 | 11,396 | 6,631 |
| D1 | 19,707 | 11,444 |
| E1 | 37,579 | 21,672 |
| F1 | 43,854 | 25,344 |
| G2 | 29,799 | 17,128 |
| H1 | 38,594 | 22,695 |

The tree SHA-256 is `0dc8d5c8a6b74872bf0625b9087f798988f04c9158ae929374385471295cd40f`. The 187-byte label README SHA-256 is `b3aa3b3dde153b91de314794489cbc9a64d9f34bddd09ce3a41884ebd577dd7b`; G1 selection is 16,203 bytes. Exact URLs, Git blob identifiers, all SHA-256 hashes, local cache paths, all section identities, join diagnostics and missing dependencies are in [the small manifest](../../manifests/her2st_cohort_access_20260930_v001.json). Ignored evidence resides under `work/research_20260930/her2st_metadata/`; no source/data file is proposed for Git.
