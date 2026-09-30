# NCCHE LUAD No.2: H&E and measured-support contract v001

2026-10-01 Asia/Shanghai. Scope: one source patient, original H&E file metadata, assay support, registration, and an RNA-blind compartment procedure. No expression array, molecule table, fitted model or other patient's numerical data was opened by this agent. Core/Git remain root-owned. Source identities/partial-byte hashes/read depth are in [source ledger](ncche_support_sources_v001.jsonl); typed contract and prospective steps are in [JSON](ncche_support_contract_v001.json). Requested/accepted gpt-6.1-sol / ultra; no fallback; separate runtime identity unavailable.

**Decision: partial source contract; no usable author H&E-only invasive/connective masks or No.2 H&E-to-Xenium transform identified in the inspected public routes.** Patient identity and TIFF pixel geometry are supported. Physical scanner scale, registration residuals and semantic masks remain unresolved. Root is acquiring the necessary complete H&E image separately; this report does not claim that image was visually inspected. Fixed CD3D/TRAC remains unchanged, with panel/numerical evidence owned by the other agent. No calibration, untouched confirmation or N3 efficacy claim follows.

## Source patient and assay identity

The [primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11621540/) identifies No.2 as an NCCHE invasive-adenocarcinoma patient: stage IIB, lepidic predominant, KRAS G12A, moderately differentiated, mucinous >10%. Methods describe frozen surgical material and a portion converted to FFPE. No.2 Xenium uses a 5-µm FFPE section, from the same block used for Visium; this does not establish the same physical section. The author's Visium/PhenoCycler alignment concerns adjacent sections and a different assay pair. Xenium figures were flipped/rotated to match Visium; no numerical No.2 H&E transform/error is supplied in the inspected Methods. The author's RNA clusters, gene scores and trajectories cannot define an H&E-only deployment compartment.

The [original resource page](https://kero.hgc.jp/Ad-SpatialAnalysis_2024.html) places Xenium and its H&E under No.2 FFPE A, alongside Visium FFPE A and PhenoCycler. No.2 FF, FFPE A-D, Xenium and PhenoCycler form one source-patient group. The row is a pairing lead, not proof of a shared cut or exact pixel correspondence. Initial role is source-contract/fitting development; all other patient numerical roles stay closed until root freezes them. Rehosting/encoder overlap remains unverifiable. Controlled JGA raw material is not accessed.

## Exact original H&E bytes and physical-scale boundary

Original public URL: [XeniumHE_LUAD_No2.tif](https://kero.hgc.jp/cgi-bin/download/Ad-SpatialAnalysis_2024/XeniumHE/XeniumHE_LUAD_No2.tif). HEAD returned 200 with no Content-Length, Content-Range or Accept-Ranges. Ordinary Range requests returned 206; the server supplied no Content-Range total. Only the first 1 MiB, first IFD, and selected resolution/software tags were acquired here.

| Actual tag or observation | Value and implication |
|---|---|
| ImageWidth / ImageLength | 14034 / 12559 pixels; full pixel rectangle is `[0,14034) x [0,12559)` |
| BitsPerSample / SamplesPerPixel | RGB 8/8/8, 3 samples, chunky layout |
| Compression / Orientation | uncompressed / orientation 1; this tag does not supply the Xenium transform |
| Strip offset / byte count | 8 / 528,759,018 bytes, exactly `14034*12559*3` |
| First IFD / next IFD | offset 528,759,026 / next 0; no pyramid described in this IFD |
| XResolution / YResolution / unit | 72/1, 72/1, inch; a presentation/export DPI tag, not established microscope mpp |
| Software | KEYENCE Microscope |
| ImageDescription / physical mpp / alignment | not present in the inspected first IFD; not inferred from DPI |
| File size | request `528759026-528775409` ended after 227 bytes: EOF-inferred 528,759,253 bytes, not an HTTP-reported total |
| Complete image SHA-256 / pixels | unavailable in this batch; root separately downloads/renders complete image |

The inferred size requires confirmation against root's completed download. The partial-byte hash is never a full-image hash. A 72-DPI conversion would imply a presentation scale and must not be used to calculate tissue area or assay cost. Source Visium's 55-µm spot description or 6.5-mm capture frame also cannot calibrate this distinct Xenium H&E export. STP-Bench's 100-µm bins/0.5-µm image preprocessing are a downstream processed contract, not the original TIFF scanner calibration.

## Registration and existing-mask audit

The author-linked [LUAD-Spatial code](https://github.com/akinaka-dd/LUAD-Spatial) documents Visium/PhenoCycler tissue-mask alignment: remove Visium fiducials, binarize tissue, scale/translate/rotate masks, maximize IoU, then map coordinates. The actual public example is No.3B. These are tissue foreground masks, not No.2 invasive/connective annotations or a Xenium alignment. Its public tree and the original download list contained no identified usable No.2 semantic masks/transform. This is bounded route inspection, not a claim that no such author material exists anywhere. No code was executed.

The panel-acquisition agent separately reported a bounded No.2 tar prefix inventory containing `analysis_summary.html`, `nucleus_boundaries.parquet`, and `morphology_focus.ome.tif` (1,182,631,921 bytes). This agent did not read those contents. DAPI nuclear boundaries are measurement/segmentation support, not H&E compartment truth. The actual experiment units, origin, segmentation rules, transform and denominator must be verified from acquired metadata before constructing a report operator.

## Minimal prospective H&E-only procedure

This is our proposed implementation protocol, not completed author annotation or a clinical diagnosis. It uses the paper's histological distinctions to define an explicit annotation task, without inheriting expression-selected ROIs.

1. Bind root's complete H&E hash, dimensions, image version and full-image coordinate origin. Create a scaled render with an exact scale factor and inverse pixel mapping; retain original pixels for zoom. Whole-image bounds remain eligible. Do not crop according to CD3D/TRAC, author RNA clusters, predicted scores or favorable boundaries.
2. Freeze the class definitions before expression inspection: invasive-tumor morphology; fibroconnective stroma; lepidic/mucinous tumor requiring separate description; benign alveolar/other tissue; necrosis/artifact; uncertain/mixed boundary. A mucinous or right-side region is not automatically invasive; stroma is not automatically cancer-associated fibroblasts. H&E does not label true immune state.
3. Have a suitably qualified annotator inspect only H&E, lawful pixel/support metadata and the frozen morphological definitions. Record annotator expertise. Polygon labels created by an agent/researcher are provisional inference, not author/pathologist truth; uncertain invasion must remain uncertain. Obtain a second RNA-blind boundary review when a reliable pathology claim is needed. Preserve disagreements and their revision history without expression-guided adjudication.
4. Save full-image polygons and exclusions in GeoJSON with class, rater, confidence/uncertainty, image hash and coordinate convention. Tissue-foreground segmentation can assist navigation but cannot substitute for invasive/connective classification. Preserve mixed/unknown native supports and report them as unavailable where the frozen operator requires definite class; do not drop difficult sites silently.
5. Obtain the actual original H&E-to-Xenium mapping or estimate a new image-only mapping using H&E and nuclear/morphological image landmarks, never RNA expression/target-marker distributions. Use spatially separated landmarks and reserve landmarks for checking rather than optimization. Record rotation/reflection, pixel axes, origin and units. Affine alignment is a candidate approximation, not a guarantee across serial sections or local deformation. Save fit and held-out landmark residuals/maps. If DAPI is used for reference alignment, declare it as data-preparation/evaluation geometry and give every comparator the same mapping; it cannot silently become an H&E-only predictor input.
6. Freeze the transform and support bank before numerical report outcomes. For an actual Xenium coordinate `x=(x_um,y_um,1)`, a verified affine mapping would be `h=T*x` in H&E pixels; its coefficients are currently unknown. Apply the inverse transform to region polygons, or map declared molecule/bin/cell supports into H&E consistently. Cell centroid, nuclear boundary, cell-assigned molecule count and a 100-µm bin have different supports; choose one prospectively with actual units/header evidence. Store fractional region overlap or the frozen discrete assignment rule, registration uncertainty, unknown truth and all native supports.
7. Keep the molecular target CD3D/TRAC and source-patient role fixed. Root must declare the new report's normalization/denominator, aggregation order, assay support and attainable fitting-role measurement rule before reading the selected numerical subset. If registration/semantic labels/panel support cannot be resolved, record an unavailable report or stop that dependency; do not use RNA-derived masks or favorable threshold/panel substitutions.

An image-only annotation can define a prospective regional operator, while measured molecular values provide its separate observation reference. Neither agent annotation, source-paper visual language nor registration IoU proves biological invasion, immune exclusion, independence or assay savings. Physical area/cost remains unavailable without a verified spatial calibration. Every assay repeat remains nested in No.2.

## Verification and remaining action

Actual checks: lawful endpoints, cached article/source hashes, public code/listing identity, TIFF range/IFD parsing, RGB size arithmetic and partial SHA-256. No pixel annotation, registration fit, RNA statistic or candidate efficacy test was executed here. Main article reading is selected No.2 Results/Table 1/captions, Clinical/Xenium/processing/registration Methods and availability; the 102.1-MB supplement was not read. Root's full-image acquisition and actual experiment metadata can close the remaining pixel/scale/registration parts; the prospective procedure then binds semantic masks before the next finite fitting-only card.
