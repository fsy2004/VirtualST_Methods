# STNet v5: bounded alternative metadata and local byte card

Status: COMPLETE_STOPPED. SOURCE/METADATA ONLY, 2026-10-17. Sole alternative: official Mendeley 29ntw7sh4r/v5. No validated independent-field discriminator is ready. All 23 patient labels/all 68 sections are already registered for adaptive development in `manifests/r0_cohort_resources.json`; excluding the current 8 HER2ST cases cannot make them fresh confirmation.

The [official v5 dataset](https://data.mendeley.com/datasets/29ntw7sh4r/5) is *Human breast cancer in situ capturing transcriptomics*, DOI 10.17632/29ntw7sh4r.5,2021-11-30, CC BY 4.0. Its patient/replicate CSV has 68 rows/23 patient labels;`BC23901_C1` was dropped in v2. The [author-lab resource](https://www.spatialresearch.org/resources-published-datasets/10-1038-s41551-020-0578-x/) explicitly links it to He et al.,*Integrating spatial gene expression and breast tumour morphology via deep learning*, Nat Biomed Eng 4,827–834(2020), DOI 10.1038/s41551-020-0578-x;[author code](https://github.com/bryanhe/ST-Net) points back to Mendeley.

The [author-hosted original](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf) describes flash-frozen spatially barcoded RNA sequencing with matched H&E, approximately 100 um native spots (PDF p1, p2 Fig1, p6 Methods). The paper's normalized/log-transformed selected-gene predictions do not replace deposited native count inputs. Original-style ST support is multicellular; the candidate is neither single-cell nor an 8 um observation. R0 metadata records nominal 100 um capture diameter; absolute pixel-to-micron and count-file normalization/zero semantics were not revalidated here.

Known aliases `BC23567, BC23810, BC23903, BC24044` remain excluded per V007. Numeric source identifiers 9769/10737/5714/10426 have no lexical match in this CSV; that does not establish global absence of overlap. Patient and replicate columns stay separate. Suffixes C1/C2/D1 are source replicate labels, not independently verified blocks or identical-H independent realizations.

Only the following two smallest complete core-file groups are offered for a possible bounded **adaptive availability check**. Ordering sums source-declared bytes across every surviving replicate of each nonexcluded patient; it uses no RNA values or performance. Both are HER2_luminal, which avoids a subtype change within this two-ID card but supplies no exchangeability proof. No fit/evaluation split or new program panel is selected.

| Reported patient | Replicates | Core files, all locally present | Declared=local stat bytes | Optional tumour annotation, local status |
|---|---|---:|---:|---|
| BC23901 | C2, D1 | 6 | 12,784,844 | 3,881B, all absent |
| BC23287 | C1, C2, D1 | 9 | 18,083,285 | 6,142B, all absent |

Combined counts+JPEG+spot-coordinate card: **30,868,129B**; one shared 7857 B metadata CSV gives **30,875,986B**. The five optional tumour-annotation files add 10,023 B if ever needed; they are not needed to name native support pairs and were not acquired. These are existing local byte totals, not a download request or verified-content/hash claim.

| Patient/replicate | Exact file | Kind | Public declared B | Local stat B |
|---|---|---|---:|---:|
| BC23901_C2 | `BC23901_C2_stdata.tsv.gz` | count_matrix | 1,677,765 | 1677765 |
| BC23901_C2 | `HE_BT23901_C2.jpg` | histology_image | 4,667,975 | 4667975 |
| BC23901_C2 | `spots_BT23901_C2.csv.gz` | spot_coordinates | 3,365 | 3365 |
| BC23901_C2 | `BC23901_C2_Coords.tsv.gz` | tumor_annotation | 1,930 | absent |
| BC23901_D1 | `BC23901_D1_stdata.tsv.gz` | count_matrix | 1,491,389 | 1491389 |
| BC23901_D1 | `HE_BT23901_D1.jpg` | histology_image | 4,940,925 | 4940925 |
| BC23901_D1 | `spots_BT23901_D1.csv.gz` | spot_coordinates | 3,425 | 3425 |
| BC23901_D1 | `BC23901_D1_Coords.tsv.gz` | tumor_annotation | 1,951 | absent |
| BC23287_C1 | `BC23287_C1_stdata.tsv.gz` | count_matrix | 1,190,431 | 1190431 |
| BC23287_C1 | `HE_BT23287_C1.jpg` | histology_image | 4,243,483 | 4243483 |
| BC23287_C1 | `spots_BT23287_C1.csv.gz` | spot_coordinates | 2,984 | 2984 |
| BC23287_C1 | `BC23287_C1_Coords.tsv.gz` | tumor_annotation | 1,632 | absent |
| BC23287_C2 | `BC23287_C2_stdata.tsv.gz` | count_matrix | 1,168,138 | 1168138 |
| BC23287_C2 | `HE_BT23287_C2.jpg` | histology_image | 4,768,432 | 4768432 |
| BC23287_C2 | `spots_BT23287_C2.csv.gz` | spot_coordinates | 3,860 | 3860 |
| BC23287_C2 | `BC23287_C2_Coords.tsv.gz` | tumor_annotation | 2,197 | absent |
| BC23287_D1 | `BC23287_D1_stdata.tsv.gz` | count_matrix | 1,327,758 | 1327758 |
| BC23287_D1 | `HE_BT23287_D1.jpg` | histology_image | 5,374,085 | 5374085 |
| BC23287_D1 | `spots_BT23287_D1.csv.gz` | spot_coordinates | 4,114 | 4114 |
| BC23287_D1 | `BC23287_D1_Coords.tsv.gz` | tumor_annotation | 2,313 | absent |

The proposed, still-unselected G6 remains ordered CXCL9, CXCL10, CD3D, CD3E, CD8A, CD8B with fixed w=(.5,.5,-.25,-.25,-.25,-.25). Existing structural assay-header inventories contain singleton Ensembl IDs plus ambiguous composite features; they are not a 250-gene/HVG trained output. Their recorded sizes are:

| Section | Stored assay-header names | Singleton Ensembl IDs | Ambiguous composites | G6 status |
|---|---:|---:|---:|---|
| BC23901_C2 | 18,082 | 17,392 | 690 | Versioned HGNC/Ensembl join unresolved |
| BC23901_D1 | 17,636 | 16,999 | 637 | Versioned HGNC/Ensembl join unresolved |
| BC23287_C1 | 16,744 | 16,170 | 574 | Versioned HGNC/Ensembl join unresolved |
| BC23287_C2 | 16,773 | 16,198 | 575 | Versioned HGNC/Ensembl join unresolved |
| BC23287_D1 | 16,826 | 16,240 | 586 | Versioned HGNC/Ensembl join unresolved |

The reviewed M1 namespace receipt explicitly records `STNet:Ensembl_gene_IDs` and `gene_mapping_performed:false`. Features such as `__ambiguous[ENSG00000001630+ENSG00000240720]` require explicit handling. A versioned HGNC/Ensembl crosswalk, ambiguity policy and six-ID join to each stored assay header are missing. No gene is declared absent from its assay merely because its symbol is absent from this identifier list. No count file was opened, even for its header; the existing JSON header inventories alone were read/hashed. No replacement genes, larger panel, ready embeddings or ready pair margins are claimed.

For this relative-moment operation, the minimum unresolved condition is a credible replicated-field or specified mixing/local-stationarity design plus restricted shared regression(section 6 of the construction). Multiple serial sections and disjoint image regions alone do not provide that assumption. A later adaptive exercise would also need a declared native count/support/G6 mapping contract, assay-coordinate join and H representation/provenance. Held-source margins would require identical evaluator-assisted cross-fitting on separate RNA supports for every candidate/control, with buffer dependencies, calibration error and all nuisance fitting cost charged(section 9). No nuisance fits or RNA-derived margins exist by virtue of this metadata card.

HEST stays the known unresolved V006 baseline summarized in construction section 11; it was not revisited or introduced as another alternative. No broad cohort search, raw assay download, install, server task, payload hash/array read, model/config/run, scientific split, canonical/common-index edit or Git operation occurred. Clinical grading is not needed for this resource-identity check.

Exact source/search/reuse pins, public file IDs/URLs, per-file stat receipt and existing structural-header pins are in `literature/cross_domain_20261016/v008_relative_moment_feasibility/stnet/source_search_reuse.json` and `candidate_assets.json`; the stopped-writer receipt is `completion.json`. Cache reuse preserves primary CSV 7857 B/SHA 997ba1b948fdff8529442a0c28f1f0a02cdb74c92b5bb3d21c4910244bb63e56 and does not claim a fresh CSV/filelist retrieval.
