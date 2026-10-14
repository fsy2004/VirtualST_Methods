# Native count observation contract

2026-10-14. Source metadata audit and constructed-input adapter implementation. Base `6ecb7545899dfcc041e7c67b139274c0574cc841`. No real numeric count tokens or image-feature arrays were decoded, and no scientific fit/server job was run. Exact paths, sizes, hashes, aliases and proposed-versus-observed fields are in [the JSON record](native_count_contract_20261014.json).

## Reusable observed inputs

Use author HER2ST commit `85df7411b987a7dec3feff9718b869a7a82091ec`, tree `a7d6df2e392afde7357f2f9697b2748e95a3fb33`. B1 is `data/HER2ST/<commit>/B1/B1.tsv.gz`; the other seven are `work/research_20260929/her2st_cohort_inputs/<section>/<section>.tsv.gz`. Source paths are `data/ST-cnts/<section>.tsv.gz`. All eight compressed count hashes, all eight feature archive hashes and selection hashes were verified now.

| Section | Source group | Stored count rows | H&E feature rows | Gene columns | Feature IDs with absent count row |
|---|---|---:|---:|---:|---|
| A1 | HER2ST_2021_A | 346 | 348 | 15045 | 17x14,18x20 |
| B1 | HER2ST_2021_B | 295 | 295 | 15109 | none |
| C1 | HER2ST_2021_C | 176 | 177 | 15557 | 18x20 |
| D1 | HER2ST_2021_D | 306 | 309 | 15661 | 11x17,17x14,18x20 |
| E1 | STNET_HER2ST_BC23567 | 587 | 587 | 15701 | none |
| F1 | STNET_HER2ST_BC23810 | 691 | 691 | 14861 | none |
| G2 | STNET_HER2ST_BC23903 | 467 | 467 | 15258 | none |
| H1 | STNET_HER2ST_BC24044 | 613 | 613 | 15029 | none |

Feature archives are `work/m1_encoder_full_v001/<section>.npz`; members are `embeddings`, `spot_ids`, `pixel_xy`, `grid_xy`. The current producer `src/m1_her2st_encoder.py` matches the receipt code hash. `work/m1_encoder_full_v001/receipt.json` and its frozen experiment copy are byte-identical, SHA-256 `5a9d3ae9a36157d6382d471d3086b614f5b5576af5c7e0503e1cbb0bdb547e4c`. This binds image-only Kaiko ViT-B/16 768-wide features to selection order without decoding those arrays this round.

Join the literal count-row ID to the archive's `spot_ids`, preserving requested feature order. Producer IDs use round-half-even source grid x/y joined with `x`. All count and selection IDs are unique; count-only IDs are absent. Count headers are unique source symbols/symbol-like labels, not Ensembl IDs. No identifier remapping was performed. The all-eight intersection12689/union17837 describes metadata only; it is not a fitting-panel rule.

## Observation meaning and source limits

The [original article](https://www.nature.com/articles/s41467-021-26271-2) describes array ST with UMI duplicate filtering and GRCh38/Ensembl86 counting, followed by RNA-dependent gene/spot filtering and normalization. The [pinned analysis code](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/scripts/Seurat_analysis_HER2_BC_samples.Rmd) loads ST-cnts and applies thresholds; its gene prevalence20 differs from the paper10. The exact export stage of each published matrix is unresolved. Every inspected header omits RPL/RPS/MT-/MTRNR families. Consequently use **published retained-catalogue captured counts**; complete unfiltered capture observations are unavailable here.

Known source groups and E-H overlap with ST-Net/HEST stay grouped. These eight cached sections are adaptive development material; availability does not establish an eight-patient gate or new independent confirmation. Block identity remains unknown. Source pitch200um is supported; native-JPEG mpp and capture diameter are unverified. The recorded feature crop is one lattice-pitch square resized to224RGB with .5/.5 normalization, not an asserted capture-area integral. Exact encoder patient/slide pretraining overlap remains unverifiable. Existing Kaiko noncommercial-use and raw-file redistribution boundaries remain in force.

## Concrete adapter and count target

`src/virtualst/data.py:load_her2st_counts` accepts one TSV.gz, explicit ordered `support_ids`/`gene_ids`, required compressed `expected_sha256`, and assay/support/source metadata. It returns `CountObservation` with matching orders, float64 counts, boolean mask and provenance. Stored requested zeros and zero-only rows remain observed. Missing rows/columns are `NaN`/`False`; duplicates or malformed requested counts fail. Extra unrequested rows are allowed. The reader caps compressed and decompressed bytes, verifies the compressed digest before gzip, and reads the full stream for integrity. It rejects values above2**53 rather than silently losing integer precision. No raw count values were loaded to exercise it this round.

The new estimand is the native captured-count mean on the author's retained support/catalogue. Fit through `lambda-y*log(lambda)` on observed cells; this is a mean score without an assertion of exact Poisson variation. Exposure is fixed1. Library totals, CP10k/log1p targets, count-dependent QC and target-domain RNA adjustment are absent. `ImageCase` remains image/geometry/provenance only.

The caller freezes the canonical panel. Recommended first development policy: sorted intersection of fitting-role headers, serialized before numeric reads; held-out headers only supply availability masks. Choose explicit anchors and fixed uniform weights without scored count values. Direct controls receive the same encoder/context, panel, lawful prior and score. Patient/source balance belongs in the finite runner. Descriptor mapping, actual roles and real-run resources are still prospective; this report does not freeze a scientific comparison.

`persist_prediction` saves mean/log_mean/state, native/query IDs and JSON model/provenance metadata in a no-pickle NPZ; explicit `model_id` is required, and existing files are protected. It has no evaluation call.

## Verification and next dependency

`python -X utf8 -m unittest discover -s tests -p test_virtualst_data.py`: **8 constructed-input tests passed**,0.210s unittest body. Coverage includes zero/missing/reordering, duplicate and integer failures, checksum/stream limits/integrity, and no-pickle persistence. These checks establish adapter behavior, not scientific accuracy.

The cached tables support a first bounded native-count implementation. Testing a selection-free all-tissue mean would additionally need complete prefilter count/support metadata; preserving published zeros cannot recover discarded observations. Before any real comparison, freeze fitting roles, ordered genes/descriptors/anchors and the actual resource/run contract. No old marker fraction, totals>1 condition, pathology/report gate or eight-group success rule is inherited.
