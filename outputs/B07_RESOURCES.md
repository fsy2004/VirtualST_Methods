# B07 minimal implementation resources and unresolved gates

> Historical English reconstruction of the 2026-09-19 D022 audit. Only official metadata and license material were read in this batch; no expression matrix, tissue image, or weights were obtained, no terms were accepted, and no server or installation started.

Exact filenames, bytes, source-declared SHA-256, and patient–section–component mapping are in manifests/resources_b07.json. literature/search_b07_resources.jsonl records each request.

## Source inventory closed at metadata level

The [ST-Net Mendeley v5 source](https://data.mendeley.com/datasets/29ntw7sh4r/5) [official file-list API](https://data.mendeley.com/public-api/datasets/29ntw7sh4r/files?folder_id=root&version=5) returned 273 files totaling 758,214,615 bytes, comprising four components per each of 68 sections plus metadata.csv. It supplied size, content SHA-256, and file/content IDs for every file. These remain source assertions because original files were not acquired.

The 7,857-byte metadata.csv was read and its local SHA-256, 997ba1b948fdff8529442a0c28f1f0a02cdb74c92b5bb3d21c4910244bb63e56, matched the API. It listed 68 sections from 23 patients: 22 with three sections and BC23901 with two, consistent with prior removal of poor-quality 23901_C1. All four file references on every row appeared in the source list. HEST's 68 matching patient/subseries records were the same source, not another independent dataset.

A consequential interface correction: source column spot_coordinates points to spots_BT*.csv.gz; *_Coords.tsv.gz is tumor_annotation. A filename containing "Coords" must not be treated as spot locations or secretly fed as H&E-only features.

## Exact transfer-size scenarios, not selected cohorts

| Material | Scope and bytes | Intended use | Then-current status |
|---|---|---|---|
| ST-Net v5 all core inputs | 68 sections/23 patients, counts+H&E+spot coordinates 757,994,033 bytes, plus 7,857-byte metadata. | Full multi-section development for grouped N1 relations and N3 episodes. | Raw files absent; proposed data/STNet/mendeley_v5/. |
| ST-Net first two sections per patient | Alphabetically first two replicates, 46 sections/23 patients, three components 510,197,714 bytes; including metadata 510,205,571 bytes. | Smaller multi-patient, multi-section scenario for a same-patient information diagnostic. | Metadata-based cost scenario only, not scientific inclusion or final split; freeze section choice by purpose first. |
| Existing smaller HER2ST option | A1/A2 through H1/H2, 16 sections/eight patients, 48 components 167,986,171 bytes; B1's three components 5,518,772 bytes already local; incremental 162,467,399 bytes. | Cheaper N1 multi-section development and pipeline feasibility. | Source commit 85df7411b987a7dec3feff9718b869a7a82091ec; continuation in registered location proposed. Larger acquisition not authorized, GitHub-component redistribution license unknown. |
| Phikon v1 one weight | Fixed revision 057cc0295895c2df3dd7681a89680da6015cbefe, model.safetensors 345,579,424 bytes. | Candidate strong pathology representation shared fairly by routes. | Target directory absent; no download. A second bin format need not be duplicated. Size came from B05 official API snapshot. |
| Phikon pretraining coordinate archive | 134,874,238 bytes, separate from weights. | Potential patient/section pretraining overlap audit. | Not acquired; disease or dataset naming alone cannot prove no overlap. |

ST-Net source license was CC BY 4.0, requiring attribution and version. HEST republication of the same eight HER2ST patients does not add independent patients. Byte numbers are transfer sizes, not decompressed storage, embeddings, RAM, or server cost; real files/runs were unavailable for those estimates. No small official precomputed embedding with verified patient and pretraining provenance was identified as directly obtainable.

## Physical scale and measurement

Original ST-Net metadata gave tissue type, patient, replicate, and four component names, but no scanning scale. Existing HEST derivative metadata recorded spot diameter 100 μm, center pitch 200 μm, and estimated mpp 0.6711664349890365–0.7033720742830405 μm/px; none of 68 records had embedded mpp. Those are derivative-image parameters, not yet proven to match original JPEG dimensions, orientation, cropping, and coordinate transform.

A route to closure is to inspect original dimensions and orientation against spot linkage, obtain original scale, or fit pixel pitch to the 200 μm grid where source evidence supports it, reporting residuals, estimated status, and scale sensitivity. A fixed 224-pixel patch cannot be declared one constant physical field. Missing scanner metadata is not proof scale can never be estimated. HER2ST needs its own physical-support and registration audit. Measured ST counts remain a noisy matched-support reference, not an error-free mean double-log-contrast truth.

## Phikon license and authorization still unknown

The model card's license was pinned to [LICENSE.txt at commit 371d1dc](https://raw.githubusercontent.com/owkin/HistoSSLscaling/371d1dc40fe8016be2d2dce81d1aba2da72298cd/LICENSE.txt), matching B05 cached bytes and hash. Its opening and Sections 1–3 included nonprofit entity, noncommercial research, representative authority to accept, and downstream conditions on derivatives/results. Ungated public availability or a general research purpose did not establish eligibility.

Unresolved facts were the legal entity and profit status using the weights, who could accept on its behalf, any commissioned research, commercial sponsor, or transfer of results to a for-profit entity, and planned sharing and downstream terms for embeddings, trained derivatives, and results, including patent or commercial plans where relevant. No one accepted terms for the user. The audit recorded these together rather than asking piecemeal questions.

A legally obtained, provenance-clear strong pathology representation could be reviewed as an alternative, or an encoder with suitable clear license considered. Handcrafted descriptors can test an adapter but cannot establish presence or absence of the N1 defect under a strong representation.

## Consequences for N1 and N3

For N1, ST-Net source metadata now supported preparation of multi-patient/multi-section mapping and file costs. It did not prove block independence, pretraining nonoverlap, a correct count model, or a relation defect. R0 had to choose whether the target was a conditional distribution or mean relation before seeing favorable metrics.

For N3, a finite corrected split-conformal q requires ceil((K+1)(1−alpha))≤K. At alpha=.10 it needs K≥9; at .05, K≥19. These are necessary only to avoid q=∞, not to ensure nonempty useful reports. All eight HER2ST patients would fail the former even if allocated entirely to calibration; role separation leaves fewer. ST-Net's 23 source-patient labels could numerically allocate nine calibration patients plus training/evaluation, but actual roles, exchangeability, and utility remained to freeze and audit. Twenty-three total patients cannot be called 23 calibration patients.

No cross-database independence certification was performed. HER2ST and ST-Net cannot be summed as separate cohorts without source checking; no final confirmation set was selected. A source manifest is not a scientific result. The batch inspected only registered project data/encoder locations: ST-Net and Phikon target directories were absent, B1 remained in place and its size and recomputed SHA-256 matched its manifest. There was no full-disk or private-directory scan.

No keyword searches and eight direct reads occurred: six content successes, one HTTP 404, and one HTTP 200 with application error 400. Successful content cached 887,040 bytes. A static official UI bundle was read only to locate its public API, not executed. metadata.csv was source-identity information, not an RNA/image download. Unused keyword capacity was not spent on unrelated material.

The resource audit ended with a concrete inventory and Phikon license gap. Subsequent prerequisites were authorized original files or strong representation, genuine physical-support and identity audit, estimand and patient-role freeze, and bounded compute. Method interfaces and artificial behavior checks could continue independently.