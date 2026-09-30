# Fixed-Tcore2 measurement-resource contract

Date: 2026-10-01, Asia/Shanghai. Metadata/primary-source inspection only. No molecular matrix, transcript table, bulk image, gene outcome, efficacy fit or account-terms acceptance was performed. The root's stopped equal-site screen is preserved; this is a prospective resource dependency, not a rescue of that screen or M1-A.

## Decision

**No inspected Xenium resource is cleared for the unchanged CD3D/TRAC target.** The concrete next resource is NCCHE's original **302-gene custom design 9GT3BT**, specifically its published Supplementary Data S1 or a real per-run feature header. A source-confirmed marker/support/denominator contract is necessary before any bulk download. If that design lacks either marker, stop this Xenium route without substituting CD3E/CD8A, choosing an outcome-favorable panel or lowering a margin. The same source's whole-transcriptome Visium is a possible different-assay contract with the same markers, pending actual header and measurement feasibility; it is not automatically measurement-supported.

The high-resolution assay and original public summary molecule counts justify investigating sensitivity at a declared support. They do not prove regional headroom, independent-patient generalization or a meaningful error margin. No fitting-only outcome or held-out marker value was opened here.

## NCCHE source, cases and support

The [primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11621540/) is Nature Communications 2024, DOI `10.1038/s41467-024-54671-7`, CC BY 4.0. Selected source Methods, case/assay descriptions and data availability were actually read. It describes 30 LUAD patients, with repeated sections/assays. The original [DBKERO processed-data page](https://kero.hgc.jp/Ad-SpatialAnalysis_2024.html) was acquired and its complete table read; raw sequencing/images belong to controlled JGA accessions JGAS000613/JGAS000677, requiring an approved application. The paper explicitly provides public processed data, but the processed site's file-level redistribution/training terms are not established by the article license or a download button.

The original webpage lists 17 paired Xenium/HE case rows:

`LUAD No.2, No.3, No.14, No.16, No.17; TSU-20, TSU-23, TSU-25, TSU-21, TSU-24, TSU-35, TSU-27, TSU-28, TSU-30, TSU-33, TSU-36, TSU-41`.

The five LUAD-number cases are IA; the TSU cases include AIS and MIA. No.2/No.3 are FFPE 5-µm sections; No.14/16/17 and TSU are fresh-frozen 10-µm sections, according to Methods. No.2/No.3 share source case IDs with Visium FF/FFPE/serial sections; multiple TSU cases also have Visium and PhenoCycler entries. These assay rows must stay in one source-patient group. They cannot be added to the Visium patient count or counted as independent confirmations. The source case convention supports a within-source identity lead; there is no cross-source deduplication proof.

STP-Bench uses 16 Xenium-derived files, omitting TSU-20 from this 17-case list. The reason is unresolved; no exclusion based on prediction difficulty is authorized. Its original Methods says 100×100-µm molecule bins, with registered H&E/DAPI and 224-pixel patches at 0.5 µm/pixel (112×112-µm image context). The RNA operator, native molecule scale and image context must remain distinct. Its per-slide metadata file names are listed, but actual JSON content is gated. Source scanner mpp, exact transformation, registration residuals and native support edges are unverified for our intended input. A rigid-registration statement does not supply an actual transform or error bound.

NCCHE's source Methods specifies **302 targets = 202 pre-designed + 100 custom**, design ID **9GT3BT**, with target names in **Supplementary Data S1**. This is not the present standard 289-gene lung panel. The PMC supplement link returned a small HTML challenge response, the official publisher content route failed SSL, and the Europe PMC supplementary-file route returned 403. No account workaround was attempted. The `.xlsx`-named 1,817-byte retained response is **HTML, not a parsed spreadsheet or gene-panel source**. The exact gene list, CD3D/TRAC inclusion, per-run controls/aliases, thresholded-transcript rule and library denominator remain unknown.

H&E-only invasive/connective compartment annotations are not inventoried on the public source page. PhenoCycler availability is a useful orthogonal localization lead for some cases; it does not establish matched CD3/CD8/pan-cytokeratin registration or an independent mask. RNA-defined source TME trajectories must not define deployed H&E regions. The cheapest eventual observation check would use a prospectively chosen IA case (e.g. LUAD No.2), retaining all declared H&E-eligible regions and fixed markers, followed by patient roles over the eligible five IA cases if mapping and counts permit. This is a proposal, not opened data or five cleared independent patients for a new card.

## Actual public file listings and access

Public Hugging Face API metadata succeeds, but both repositories are gated `auto` and unauthenticated content GET returns **401**. Dataset terms/contact sharing were not accepted. Public file listing is permitted; no gated bytes were fetched. Inspected API snapshots: HEST `7e8d5a0b0aace41d8c8ec0f6ecea80e4ad2a61ec`; STP-Bench `76510407a9ab565480895c9d37497298abf34486`. Both public cards declare **CC BY-NC-SA 4.0**. Original component terms and patient overlap still apply.

| Listed component | Actual listed bytes | Purpose/boundary |
|---|---:|---|
| STP `st/Xenium_LUAD_No2.h5ad` | 7,810,608 | Processed pseudo-spot measurement candidate; raw/count/panel/denominator not read |
| STP `wsis/Xenium_LUAD_No2.tif` | 443,774,632 | Image; not downloaded |
| STP `st/Xenium_TSU-21.h5ad` | 7,605,477 | Other source case/assay lead; not read |
| STP `wsis/Xenium_TSU-21.tif` | 451,629,574 | Image; not downloaded |
| STP 16 `st/Xenium_*.h5ad` | 79,549,687 total | 16 listed files, not 16 newly verified patients |
| STP `st/TENX95.h5ad` / `st/TENX99.h5ad` | 12,556,192 / 27,668,891 | HEST-derived breast; no raw feature inspection |
| STP `wsis/TENX95.tif` / `wsis/TENX99.tif` | 6,565,162,503 / 11,784,314,552 | Large images; not downloaded |
| HEST `transcripts/TENX95_transcripts.parquet` | 4,861,547,745 | Molecules; not downloaded |
| HEST `transcripts/TENX99_transcripts.parquet` | 6,464,426,631 | Molecules; not downloaded |
| HEST `transcripts/TENX118_transcripts.parquet` / `TENX141_transcripts.parquet` | 733,459,010 / 2,442,413,357 | Lung; not downloaded |
| HEST `st/NCBI783.h5ad` / `st/NCBI785.h5ad` | 6,951,575 / 7,705,756 | Public-listed processed files; content/rights unresolved |
| HEST `transcripts/NCBI783_transcripts.parquet` / `NCBI785_transcripts.parquet` | 935,931,680 / 2,388,055,867 | Molecules; not downloaded |

HEST `st` listing hit the 1,000-item response limit and is incomplete; absence of late alphabetical TENX entries there is not file absence. STP selected cohort directory listing and HEST molecule listing support the specified filenames/sizes. Sizes are file metadata, not download charges or measured runtime. A total-count target does not require acquiring the multi-GB molecule table if a lawful whole-panel raw-count h5ad supplies the identical declared bin/support.

## HEST original-source and panel audit

The gated current HEST v1.3.0 metadata CSV is listed as 553,819 bytes but was not read. The authors intentionally publish a separate [v1.1.0 metadata asset in their public GitHub repository](https://github.com/mahmoodlab/HEST/blob/main/assets/HEST_v1_1_0.csv); that 532,046-byte asset was acquired through its ordinary public URL, independently of the gated content route. Its selected Xenium rows were read. It supplies source links and supplied patient labels: TENX95 breast patient 2, TENX99 breast patient 1, NCBI783 patient 5 and NCBI785 patient 4, TENX118 lung patient 2 and TENX141 lung patient 1. These are cohort labels requiring original source reconciliation, not global person IDs. NCBI783/785 point to `10.1038/s41467-023-43458-x` and have blank license/source-download fields.

Selected supplied mpp: TENX95/99 estimated 0.2125 with embedded value 1; NCBI783 estimated 0.27395985597740874; NCBI785 0.3639107956749145; TENX118 0.27385583768654526; TENX141 0.27364308679195454. Per-file image/transform checks are required because an embedded sentinel and an estimate differ. Native bin pitch/diameter fields are blank in these CSV rows. Their `nb_genes` values all read 541, including the pre-designed breast source. That differs from the original panel description and must not be used to infer the actual marker header.

The [original pre-designed breast page](https://www.10xgenomics.com/datasets/ffpe-human-breast-with-pre-designed-panel-1-standard) describes three samples from two donor tissues, while the [entire-sample-area page](https://www.10xgenomics.com/datasets/ffpe-human-breast-using-the-entire-sample-area-1-standard) describes replicate sections of one donor. The [TENX141 lung source](https://www.10xgenomics.com/datasets/ffpe-human-lung-cancer-data-with-human-immuno-oncology-profiling-panel-and-custom-add-on-1-standard) is one donor using an IO panel plus custom add-on. Source pages state CC BY 4.0 and post-Xenium H&E; registered images support regions but not guaranteed exact subcellular correspondence. These original donors/serial sections remain coupled across rehosts and pipelines.

Actual downloaded [10x panel JSONs](https://www.10xgenomics.com/support/software/xenium-panel-designer/latest/tutorials/pre-designed-xenium-v1) were audited by their stated payload schema and all target records. CD3D maps to **ENSG00000167286**, verified where present in IO/lung; TRAC maps to **ENSG00000277734**, verified where present in breast. Exact identities and bounded results:

| Inspected JSON collection | Identity/version and declared gene-target count | CD3D / TRAC in that collection |
|---|---|---|
| [Breast JSON](https://cdn.10xgenomics.com/raw/upload/v1718660433/software-support/Xenium-panels/gene_panel_json_files/xenium_human_breast_gene_expression.json) | `hBreast_v1.1`, 1.1.0, 280; created 2024-04-10 | absent / present |
| [IO JSON](https://cdn.10xgenomics.com/raw/upload/v1707847003/software-support/Xenium-panels/gene_panel_json_files/xenium_human_immuno_oncology_profiling.json) | `hImmune_v1`, 1.0.0, 380 | present / absent |
| [Lung JSON](https://cdn.10xgenomics.com/raw/upload/v1697489942/software-support/Xenium-panels/gene_panel_json_files/human_lung_gene_expression.json) | `hLung_v1.1`, 1.1.0, 289 | present / absent |
| [Human 5K JSON](https://cdn.10xgenomics.com/raw/upload/v1715644508/software-support/Xenium-panels/5K_panel_files/xenium_human_5k_gene_expression.json) | `hAtlas_v1.1`, 1.1.0, 5001 genes; 8353 total target records | both absent in this inspected collection |

The 5K check counted all `payload.targets` records, separately verified 5,001 `gene`, 3,291 `deprecated_codeword`, 40 `negative_control` and 21 `genomic_control` records, searched `type.data.name` and `type.data.id` across all records, and checked the full JSON text for the exact symbols and the above Ensembl IDs. No matching symbol or ID occurred. Control/noncoding target records were not discarded by a gene-only filter. This is **bounded absence from those exact inspected JSON bytes**, not absence from all Prime versions, an experiment's custom add-on, an unmapped alternative identifier or a real acquired sample feature header. The current standard files cannot verify NCCHE design9GT3BT or retrospectively identify an original 2023 run. A 5K tag by itself is insufficient.

## Information, denominator and next acquisition dependency

A Xenium fraction normalized over its gene panel measures targeted decoded-RNA composition, with panel- and probe-dependent denominators. It differs from whole-transcriptome captured-library CP10k. Negative/control/genomic probes need an explicit denominator rule; decoded molecule thresholds and unassigned molecules must be specified. Native counts and known total L can support a conditional counting reference only under the declared observation assumptions; neither biological abundance nor capture calibration follows automatically.

The next metadata request should therefore be exactly one legitimate NCCHE S1/per-run panel route and one source-confirmed patient/image/support record, not another broad data hunt. No more source acquisition was continued after the root's bounded-close instruction. If the marker contract closes, root can prepare a concrete subset inventory and prospective one-time fitting-role headroom card before transferring whole raw/count/image files. If it fails, retain the failure and choose a different assay/resource prospectively. No calibrated claims, independent confirmation, physical assay savings or fixed final-mainline decision arise from this report.
