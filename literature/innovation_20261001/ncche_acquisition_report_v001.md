# NCCHE actual panel and prospective LUAD No.2A input acquisition

Acquired on 2026-10-01 Asia/Shanghai under D109 / PLAN4.46. Scope: actual panel and original public processed input, structural gene/assay/support metadata only. No marker count, expression outcome, fitting, patient-level efficacy or calibration analysis occurred. The sole prospectively chosen patient is author LUAD No.2, with FFPE section A as a separate Visium assay dependency. Root retains scientific-card and core/Git ownership.

## Decision and actual scientific boundary

The actual Supplementary Data S1 declares302 target genes with both symbols and Ensembl IDs. All307 workbook rows were read, including every numbered target. Neither CD3D / ENSG00000167286 nor TRAC / ENSG00000277734 occurs. The article Methods assign this declared custom human lung cancer panel design9GT3BT (202pre-designed +100custom); S1 notes reuse from Haga2023. This closes the declared Xenium-panel dependency for the unchanged fixed pair. CD3E and CD8A are present but were not substituted. Absence is bounded to the full inspected S1; no unidentified per-run add-on or other panel was inferred absent.

The original public Visium FFPE LUAD No2A input independently supports the unchanged pair. Its actual `probe_set.csv` reports panel `Visium Human Transcriptome Probe Set`, referenceGRCh38 /2020-A. It contains `ENSG00000167286|CD3D|2a524b0` and `ENSG00000277734|TRAC|2a73402`, each `included=TRUE`. Stable IDs occur in raw/filtered feature catalogs and the corresponding target-set annotations. This establishes assay inclusion, not usable measured signal or methodological improvement. Visium is a new prospective assay/measurement contract; it does not change any old endpoint, gene, tolerance, fit or failure.

## Original sources and acquired identities

The [original article](https://www.nature.com/articles/s41467-024-54671-7), PMCIDPMC11621540, DOI10.1038/s41467-024-54671-7, explicitly points to [the author DBKERO resource](https://kero.hgc.jp/Ad-SpatialAnalysis_2024.html) for processed files. Cached original pages were audited first, and the exact source links reused. Raw JGA resources remain controlled and were not acquired. The author code'sGPL license is not a data license.

| Resource | Actual acquired bytes | SHA-256 |
|---|---:|---|
| OfficialEuropePMC supplementZIP |114768650|291d841dddf7027e6c9b36a353d5c4782b92158262ee0569a5e48d8e016fd769|
| Actual S1 XLSX member |22139|4f1ebe37d552c65f3a1453896d1ca2626076b8a41c0f9d5269718d8a2e2b55b3|
| Complete original No2A Visium tar.gz |1323209847|3cc5f9f1db851de7a584c5f211464337fb09ae843712fa3462146c572fae4e1a|
| RawNo2A matrix.h5 |37514664|842d52fc633bdceb9589187a644d62fcb9d0bb556381703fe8e10dd0798068f2|
| FilteredNo2A matrix.h5 |24457302|5e20ef6fb590c3db3a05556969784fe20e6f420d545fc693cf7e3c906fb6e714|
| ActualNo2A probe_set.csv |2084982|91d5de8fa47052ae231639b4d24fdf1902e7dd0c92fd1c6a2cb01b3c823f33f5|

The official [EuropePMC API](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11621540/supplementaryFiles) supplied a complete publicZIP; only S1 was extracted/read as scientific panel content. Other supplement/source-data files remain unread numerical content. The [exact author No2A archive](https://kero.hgc.jp/cgi-bin/download/Ad-SpatialAnalysis_2024/Visium/Visium_FFPE_LUAD_No_2A.tar.gz) was listed1.2G at2024-06-26 18:30:08; HEAD200 omitted Content-Length/ETag. The complete copy is bound by actual bytes/hash, not an asserted immutable publisher version. Whole gzip CRC/end and a64KiB coherent closed-Range overlap passed.

Article license isCC-BY4.0; no separate S1 notice was observed. Public processed-file download is supported by the article's availability statement, but no explicit file-specific computational-use/redistribution license was found. No account terms were accepted, challenge bypass attempted, or external contact made. Binary sources remain ignored/local; only metadata and panel identifiers are delivered for integration.

## Actual source object and inputs kept closed

Raw matrix shape is36945features ×4992barcodes, `data` dataset shape26974772/int32. Filtered matrix shape is17943features ×2575barcodes. Reading was confined to gene identifiers/names, feature/probe annotations, shape/dtype, literal attributes and barcode IDs for a geometry join. `data`, `indices` and `indptr` numerical values were not read. No marker value, zero fraction, library total, abundance, contrast, margin/headroom or model output was computed.

Literal raw HDF5 attributes include `library_ids=[LUAD_No2_A_Seqadd]`, `chemistry_description=Spatial 3' v1`, `software_version=4.0`, `version=2`, `filetype=matrix`. The4.0 value is reported verbatim, without inferring a SpaceRanger version. The assay identity derives from the original source/sample and actual probe file; software lineage remains a separate provenance question.

Raw target-set indices areuint32 into the36945-feature catalog. Filtered target-set indices are numeric ASCII strings into its17943-feature catalog. A first integer-vs-bytes comparison incorrectly returnedFalse; decoding numeric annotation strings restores both fixed markers' membership. Both before-fixJSONs and the correction are retained in the ledger/cache. The probe-file inclusion is an independent structural cross-check. This was a metadata-parser correction, with no RNA outcomes opened.

Author molecule_info, UMAP/PCA/clustering/differential expression/spatial enrichment, web_summary/metrics and supplementSourceData were inventoried by filename/size only, without reading their scientific contents. No authorRNA-derived clusters or mask entered H&E inference. Full raw/filtered matrix binaries are available for a future root-frozen one-time fitting measurement card, not yet scientifically analyzed.

## Paired No2A geometry and H&E artifacts

All4992 raw barcode IDs exactly match the4992 unique rows of `spatial/tissue_positions_list.csv` (186209B;SHA2c0c4d9c9de105c9d778392f4caff93e6b683ece2b40686de19a7d537d11cd2e). The2575 filtered IDs exactly match the source CSV's `in_tissue=1` IDs. This is identifier/support consistency, not proof of the full selection pipeline or biological truth. The CSV has six columns and no header. The standard10x coordinate-column interpretation is retained as a candidate until the peer's source/visual support audit verifies it.

Source scalefactors (164B;SHA352571fea30410e17fd52928d6f8cd18e361f0e4e68542183812a74c59282d2f):

- `tissue_hires_scalef=0.13126805`; `tissue_lowres_scalef=0.039380416`.
- `fiducial_diameter_fullres=137.8937345008774`; `spot_diameter_fullres=85.36278802435268`.
- Paired `tissue_hires_image.png`:2000×1762 RGB,5442744B,SHA95bc419253c9568a788a1deffa568d06e4797b4dedc2f242d72af72d942f7d36.
- `tissue_lowres_image.png`:600×529 RGB,477683B,SHA c9b71d696bad541c13daf7f5fee555eb4d1c10854c2675713ed39e205f1b3afb.

Aligned fiducials and detected-tissueJPEGs were also extracted. The complete tar member inventory contains no original full-resolution H&E TIFF. The distinct XeniumNo2 H&E acquired by root cannot replace this No2A Visium section. Scanner mpp, semantic connective/invasive compartments, physical capture-diameter provenance and registration validity are not established by PNGdpi/scalefactors alone; the support agent owns their follow-up. No H&E pixels were used to choose marker outcomes in this acquisition.

## Costs, bounded routes, failures and integrity corrections

Eight unique exact public source URLs were consulted, using HEAD/GET or ordinary public Range requests. The initial targeted investigation ended after these routes; later time served only bounded transfers of identified necessary sources and their metadata. No broad panel/source hunt or new patient selection followed. OfficialAPI received200ZIP but an initial64MiB cap rejected it; it was then prospectively acquired once under a160MiB cap, retaining the failed attempt. Cached article sizes explain its102.1MB main supplement. SpringerCDN retry failedTLS EOF; the ordinary SpringerNature alternate returned3038BHTML, which was not treated asXLSX and no challenge bypass was used.

Original XeniumNo2 was listed19G. Its bounded180s/256MiB prefix stopped at232765440B,SHA f7600dbec12000f667585ba9107dd5678876785c4560eb3c22de7ddc6d3b4c4b, before a feature header. Inventory exposed analysis_summary12,235,271B, nucleus_boundaries22,199,959B and morphology_focus.ome.tif1,182,631,921B. None was scientifically read or reused as H&E compartments; no full19G transfer occurred.

No2A Visium reached a600s acquisition cap, retaining a coherent prefix. The prior receipt's counter incremented before the time guard, overstating written bytes by1MiB; authoritative actual file length1102053376 and matching hash were recorded before resume. Open-ended CGI Range returned206 withoutContent-Range and failed byte-overlap verification; no bytes were appended. Explicit closed Range matched64KiB exactly, then appended221156471B and verified full gzip CRC/end. These are retained failures/corrections, not silent retries or invented complete files. An initial CSV encoding alias and an annotation-dtype min attempt failed; corrected structural metadata retained without scientific outcome change.

Distinct retained original transfer bytes are1670743937 (completeVisium +completeZIP +Xeniumprefix), about1.56GiB. This excludes failed/unretained response bytes, small metadata responses and repeated64KiB overlap; conservatively recorded network acquisition remains below this agent's2GiB cap. Root's separately acquired~529MBXeniumH&E may put combined round transfer over2GiB; root was notified to reconcile that concrete essential expansion. No installation was needed. Raw/derived cache disk footprint is recorded in the receipt separately from transfer volume.

## Ready handoff and remaining decisive work

`ncche_acquisition_panel_v001.json` contains every actualS1 Gene/Ensembl pair and the bounded absence check. `ncche_acquisition_contract_v001.json` contains exact binary paths/hashes, the complete archive inventory, paired geometry, actual probe support, literal HDF5 attributes and read/closed-field boundaries. `ncche_acquisition_sources_v001.jsonl` preserves source attempts, preflights, caps and parser corrections; the receipt verifies actual local files and scoped output hashes.

Before any marker count read, root must freeze the prospective No2A measured-report/normalization/native-support/card and use the pairedNo2A H&E-only support contract. One patient supports a source/fitting contract and bounded measurement screen, not independent performance, calibration or biological variability. Necessary future references remain independent patients, with explicit source/pretraining overlap and strong same-information native/direct/context/count-aware controls. No old M1A/measurement/operator stop, unfavorable result, endpoint, tolerance or budget is altered. This acquisition does not establish a method benefit or permit automatic T1 promotion.
