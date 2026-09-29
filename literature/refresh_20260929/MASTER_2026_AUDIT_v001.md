# Master 2026 methods audit: reconciled source ledger (v001)

**Freeze:** 2026-09-29 (Asia/Shanghai). **Purpose:** reconcile the [narrative review anchor](REVIEW_ANCHOR_v001.md), [biomedical refresh](BIOMED_2026_v001.md), and [CS/conference refresh](CS_2026_v001.md) for VirtualST Methods N3. This is a bounded candidate and version audit, **not** an exhaustive census of all work first disclosed in 2026. No new source search, PDF acquisition, model run, or scientific replication was performed during this reconciliation. The companion [machine-readable master](master_2026_sources.jsonl) gives one record per family, input-ledger file/line/ID, primary URL, identifiers, date basis, task contract, reading depth, and PDF/XML evidence. Claims about methods and results remain attributed to their authors unless the source reports explicitly identify a project result.

## Denominator and schema checks

| Input | JSONL rows | Role in candidate denominator |
|---|---:|---|
| [`review_anchor_sources.jsonl`](review_anchor_sources.jsonl) | 1 | One full-article narrative-review anchor; excluded from the primary candidate denominator. Its declared model-search cutoff is **2026-07-04** despite September publication. |
| [`biomed_2026_sources.jsonl`](biomed_2026_sources.jsonl) | 84 | 84 candidate-family rows (`record_type=candidate`); 44 prior-registry mappings and 40 new leads in the biomedical report. |
| [`cs_2026_sources.jsonl`](cs_2026_sources.jsonl) | 46 | 31 paper families, 8 references to families already in the registry, 6 abstract-screen exclusions, 1 search log. The latter 7 are audit trail, not candidate families. |
| **Total input** | **131** | 124 anchor/candidate/reference rows feed the master; 7 CS exclusion/search rows remain in the source ledger. |

The two candidate ledgers have different field sets and no shared `schema` key: biomedical dates use `first_public_date` plus a three-state `within_2026_first_public_corpus`, whereas CS records use `first_public_year` and a separate `formal_version_year`; their reading-depth fields also differ. The anchor declares `virtualst.literature_source.v1`. The normalized master contains **107 unique candidate families plus 1 review anchor**, all with `schema=virtualst.master_2026_audit.v1`. There are **124 source references**, each checked against the exact input line, source ID, raw reading depth, and URL; all 108 master IDs are unique. These checks establish internal ledger consistency, not search sensitivity or correctness of every paper's metadata.

The family arithmetic is **84 biomedical + 31 CS papers − 8 shared paper families = 107**. The 8 CS registry-reference rows are also shared with biomedical rows and add no families. Partitioned another way: 68 biomedical-only, 23 CS-paper-only, 8 shared paper rows, and 8 biomedical families with a CS registry reference. A candidate can be older, adjacent, benchmark-only, or still have an unresolved first-public date; **107 is not a count of new 2026 prediction methods**.

## First-public date and version lineage

| First-public classification for 107 families | Count | Precision/evidence boundary |
|---|---:|---|
| 2026 in the input evidence | **49** | 26 day, 12 month, 11 year only. Of these, 29 biomedical dates were carried from the prior registry without rechecking the original host in this refresh; 14 have biomedical primary-source date evidence this pass, and 6 have CS year-level evidence as their only source. A current CS paper also corroborates the **year** for some carried families, but does not verify their exact dates. |
| Before 2026 | **17** | 7 exact earlier-version dates (including two carried from the prior registry), 7 year-level 2025 arXiv lineages without exact posting day in this master, and 3 with an observed 2025 formal version that bounds first disclosure to 2025 or earlier. |
| Unresolved | **41** | No confirmed first disclosure. Some have a 2026 journal online date, which is an observed version date and does not rule out an earlier preprint. GenST and MVHybrid also remain here: their 2025 workshop lineage and 2026 PMLR listing do not alone prove the first public release date. |

The date-evidence tiers recorded for every family in the JSONL are: 41 unresolved, 31 prior-registry dates not rechecked in this pass (29 assigned 2026, 2 earlier), 19 primary-source dates/year observations this pass, 7 2025 arXiv identifier-year lineages, 6 CS-only year observations, and 3 observed-2025-version upper bounds. Thus the 49 assigned to 2026 are **source-ledger classifications**, not 49 independently reverified first-posting days. Four biomedical JATS follow-ups (DeepSGE, GR2ST, ResSAT, PSSD) located 2026 journal dates but retained unresolved first-public status because earlier public versions were not excluded.

Concrete one-family lineages prevent inflated novelty counts: [SOFisher](https://www.biorxiv.org/content/10.1101/2024.07.05.602236v1) and [Path2Space](https://www.biorxiv.org/content/10.1101/2024.10.16.618609v1) began as 2024 preprints before 2026 formal articles; [sCellST](https://doi.org/10.1101/2024.11.07.622225) likewise has a 2024 bioRxiv v1 before its 2026 Nature Communications article. [SHEST](https://doi.org/10.1101/2025.11.19.689364) and DeepPathway have 2025 preprints before 2026 formal articles. HiFusion, HyperST, PixNet, Gene-DML, PEaRL, DKAN, AGL and GenAR also have 2025 arXiv/preprint or registry lineages carried into 2026 formal versions. For GenAR and SPATIALEX, exact older dates are inherited from the prior registry, not freshly checked original-host evidence.

The date conflicts are explicit in master rows rather than silently resolved: biomedical `hyperst_2026` and `PIXNET_CVPR_2026` had 2026 first-public labels, but CS matched 2025 arXiv IDs; both are classified before 2026. HiFusion's biomedical title-only row is one family with the 2025 arXiv/2026 AAAI full-text CS row. Biomedical DFCE-KanT and STAG claimed first-public dates **later** than their earlier observed-version dates; only their 2026 year is retained. GenST and MVHybrid remain unresolved as described above. The two distinct HiST families—Li et al. Advanced Science multiscale fusion and Wu et al. ICML sparse transformer—remain separate.

## Task and reading-depth accounting

The task groups below are **screening labels**, not proof of comparable input contracts. The exact biomedical `task_class` and CS `task_contract` strings remain in each master row. In particular, training-time paired RNA, single-cell references, pathology pretraining, held-out-patient coordinates, and target-slide RNA must be costed separately before an N3 head-to-head comparison.

| Master task group | Families |
|---|---:|
| M1-labelled expression, generation, functional-query or image-test methods | 68 |
| M1 candidate whose exact test contract still needs checking | 11 |
| M1 with test coordinates (STevs full model) | 1 |
| Explicitly mixed M1/M2 modes (Pixel2Gene, DeepSpot-M) | 2 |
| Target-slide assay-assisted M2 | 3 |
| Assay-assisted M2 or reconstruction contract still to check | 5 |
| Training-pool label acquisition M2 (active spot-selection benchmark) | 1 |
| Benchmark | 3 |
| Multimodal pretraining | 1 |
| Adjacent/reference task | 12 |
| **Total** | **107** |

| Best documented reading depth **in this refresh**, per family | Families |
|---|---:|
| Entire article text read (`pdf_full` or publisher full text) | 4 |
| Methods/results, appendix or other key sections read from PDF/XML/HTML | 33 |
| Abstract plus methods/results scan | 14 |
| Verified abstract only | 36 |
| Title/metadata only after reconciliation | 2 |
| Prior registry cited, no fresh read here | 18 |
| **Total** | **107** |

The EXO review anchor is **one additional full-article read**, outside these 107 rows. CS `full_methods_results_tables` is counted as key-sections reading; availability of a complete PDF does not imply every page was read. The source receipts contain **43 candidate PDF paths with 42 distinct SHA-256 hashes** because the biomedical and CS STP-BENCH copies are byte-identical. These cover 42 candidate families. The review adds one PDF path/hash, for **44 PDF paths and 43 distinct hashes overall**. Seven full-text XML receipts are also recorded, including UTOPIA and six added biomedical JATS reads. Every recorded local PDF/XML path existed and its SHA-256 was recomputed successfully on 2026-09-29. None of those files is included in the master JSONL or intended for Git.

## Explicit overlap and remaining access limits

The following 16 CS rows collapse into existing biomedical families; `B`/`C` numbers are one-based JSONL line numbers, also present as `source_refs` in the master.

| Overlap type | Exact source-line pairs | Identity basis |
|---|---|---|
| CS paper also in biomedical ledger (8) | BioFlow B57/C06; GenST B65/C12; FEAST B77/C14; HyperST B63/C15; CPNN B73/C16; STP-BENCH B44/C17; HiFusion B55/C28; RECON B83/C32 | DOI/arXiv where present, title/version lineage, official venue, and for STP-BENCH identical PDF SHA. |
| CS registry reference already in biomedical ledger (8) | Program-space Diffusion B52/C39; DriftST B49/C40; CHRep B50/C41; HistoGPA B51/C42; HistoPrism B64/C43; PixNet B78/C44; single-cell FM adaptation B79/C45; GenAR B34/C46 | Existing family ID or exact title/arXiv lineage; CS did not claim a new full read for these references. |

The current pass still has **36 abstract-only**, **2 title/metadata-only**, and **18 prior-registry-only** families; their evidence cannot be upgraded by proximity to a review or a downloaded paper from another family. Explicit access failures/partial publisher access affect nine biomedical IDs: HFFST, MViTGene, Path2Space full Cell article, HESpotEx, HEiST-HNSC, skin benchmark, Phoenix, VISTA, and RECON. RECON is one shared family, with official abstract evidence only; its 2026 bioRxiv PDF returned HTTP 429. These are access and reading gaps, not negative findings about the methods.

Search recall also remains bounded: the biomedical report records 135 unique PMIDs from four PubMed queries, 43 triaged candidate articles/adjacent controls, only the first 100 results in each of two broad Crossref queries, and failed Europe PMC search (503) and OpenAlex (429) calls. The CS sweep checked specified arXiv/CVF/OpenReview/PMLR/AAAI/MICCAI sources; its MICCAI title filter produced 12 main and 8 satellite candidate titles, but can miss untitled synonyms and provides no global sensitivity denominator. The anchor review's 43-model map stops on July 4. No claim of all-2026 coverage or all-full-text reading follows from these checks.

For N3 decisions, the reconciled evidence supports treating image-only direct-query/functional targets, local-deviation/context supervision, simple frozen-feature baselines, and measured-RNA-assisted acquisition as distinct prior-art lines. Comparisons should first fix the same patient/source split, gene panel, image features, train-only preprocessing, and inference information budget, then evaluate declared C/G/H actions and cost/risk outcomes. This is a benchmark-design implication from the cited reports, **not** an observed N3 improvement or a ranking of cross-paper PCC values.
