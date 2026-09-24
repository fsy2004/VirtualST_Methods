# B02: feasibility of a small development-data source

**2026-09-18; PLAN v0.5 stage-1 H-B02-3.** Only source metadata were audited. No image, expression matrix, weight, or archive was downloaded; no installation, training, third-party code execution, or final cohort choice occurred. Actual external use was **3/4 keyword queries and 12/12 direct reads**, including failed and repeated requests. Failed access is not counted as reading. See `literature/search_b02_data.jsonl`; candidate structure and per-slide sizes are in `work/b02_data_candidates.json`. Raw external responses were not cached in this batch. Links and tool outputs are verification entry points, not immutable full-text snapshots.

The lead agent saved integrated source records to `manifests/data_candidates_b02.json`. Patient-label counts per slide, three-component totals, the B1 total, and one-first-slide-per-patient totals passed arithmetic checks. Remote file contents and biological validity were not checked. Exact paths must be fixed before acquisition and SHA-256 verified after it.

## Current inference

Public HER2ST material supports grouping **36 slides from 8 patients**; 36 is not the number of independent patients. Versioned processed data are publicly obtainable, and source, approximate file size, and a small ingestion-check cost have been specified. Tissue blocks and exact spacing remain unaudited; slide labels cannot create independent blocks.

The adjacent candidate is **10x Human Breast Cancer, Block A Section 1, Space Ranger 1.1.0**. It offers a public source from another platform but only one donor and has been used in related public studies. Alone it cannot support out-of-patient generalization or be called an untouched final confirmation set. Individual-level nonoverlap with HER2ST has not been established merely by different source pages.

## HER2ST: study, version, and identity

The [Andersson et al. article](https://www.nature.com/articles/s41467-021-26271-2) is Nature Communications **12, 6012 (2021)**, DOI `10.1038/s41467-021-26271-2`. Zenodo metadata link preprint `10.1101/2020.07.14.200600`. The beginning of Results and Fig. 1 describe HER2+ patients A–H, 36 samples, and either three adjacent or six equally spaced sections per tumor. The authors treat sections from the same patient as repeated observations. Tissue-collection Methods and supplementary figures were not fully read, so exact spacing, block relations, recruitment source, and complete inclusion/exclusion remain open.

The [author repository](https://github.com/almaan/her2st), [README](https://raw.githubusercontent.com/almaan/her2st/master/README.md), and [Zenodo v3](https://zenodo.org/records/4751624) distribute one source family. Zenodo describes filenames as `[PATIENT][SECTION]`; the GitHub tree has A1–A6, B1–B6, C1–C6, D1–D6, and E1–E3, F1–F3, G1–G3, H1–H3, consistent with 8/36. Image labels such as C1/D2/E1 remain source aliases, **not verified tissue blocks**.

| Item | Established here | Boundary |
|---|---|---|
| Patient–slide relation | A–D: 6 each; E–H: 3 each | Within-patient order, spacing, and blocks remain unchecked. |
| Pathology annotation | Authors describe one manually mapped/annotated slide per patient | Its identity, blinding, and consistency were not audited. |
| RNA and cell composition | Measured ST counts; clustering and stereoscope outputs also exist | Deconvolution uses RNA and an scRNA reference; it is not independently measured true cell state. |
| Version | Zenodo v3.0, 2021-09-16, DOI `10.5281/zenodo.4751624`; concept DOI `10.5281/zenodo.3957256` | README still links older record 3957257. Its API request failed; contents were not compared. |
| Current author tree | API returned 476 entries, `truncated=false`; tree SHA `85df7411b987a7dec3feff9718b869a7a82091ec` | A tree SHA is not a pinned commit SHA. |
| Raw sequence lead | EGA search located `EGAS00001005577` / `EGAD00001008031` | The [EGA study](https://www.ega-archive.org/studies/EGAS00001005577) was located only. Access policy was not opened and sequence access is not claimed. |

The GitHub tree has 36 compressed counts files, 36 H&E images, and 36 spot-selection files. These are remote-declared bytes, not measured downloads:

| Tree role | Files | Declared bytes |
|---|---:|---:|
| `data/ST-cnts` | 36 | 37,242,079 |
| H&E in `data/ST-imgs` | 36 | 339,662,939 |
| `data/ST-spotfiles` | 36 | 502,816 |
| **Total** | **108** | **377,407,834 (359.924 MiB)** |

The structured record preserves each patient's/slides' three component sizes and two actual image-path examples. Immutable acquisition paths and content hashes must still be generated from a fixed tree before/after retrieval. A Git blob SHA is not the downloaded file's SHA-256.

The [Zenodo API record](https://zenodo.org/api/records/4751624) reports:

| Archive | Declared bytes | Remote MD5 |
|---|---:|---|
| `images.zip` | 592,058,207 | `383e23ac398790dbdb408ec7b8b5d3b2` |
| `meta.zip` | 62,598 | `57d358398d7f8cc1410398aa032ff029` |
| `count-matrices.zip` | 37,242,266 | `d0dd522b61892435d21ac437af289ae5` |
| `spot-selections.zip` | 212,185 | `edd47d57c97d9563ca9f3ccc70767c7b` |
| `code.zip` | 996,917,444 | `e80da8ecf87e46a9915e295a8ac10330` |

The four data archives total **629,575,256 bytes**, excluding `code.zip`, which metadata describe as a 2021-05-12 repository clone and is not currently needed. `images.zip` includes annotation material; its name does not prove byte identity with GitHub H&E files. Extracted/processed disk use is unknown.

Zenodo v3 declares **open, CC BY 4.0**. The archives are encrypted and the authors publish a decryption procedure; no password is stored here. No account login, new-term acceptance, or download account was used. The limited audit did not establish a code license, and a data license does not automatically govern every code file. The EGA original-sequence policy remains to be read.

## Adjacent resource: 10x breast Block A Section 1

The [official 10x v1.1 page](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0) was directly readable. It was released 2020-06-23 and processed with Space Ranger 1.1.0. It describes BioIVT Asterand fresh-frozen invasive ductal carcinoma: **one donor, one page sample**, Block A, Section 1, 10 µm, slide `V19L29-097` / area `B1`, Nikon Ti2-E H&E at 20×/NA 0.75. The page reports 3,798 spots, median UMI 20,762, and median genes 6,026. ER+/PR−/HER2+ is a source clinical label, not a basis for inferring additional identity.

An official-domain search located the [Space Ranger 1.0 page](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-0-0): 2019-12-12, 3,813 spots, median UMI 17,531, median genes 5,394. The same named specimen/slide-area lead requires a fixed processing version; versions are not additional patients. Direct reading must confirm v1.0 numbers before formal comparison.

The directly read official page states CC BY 4.0 and says sequence data are withheld for donor anonymity. It therefore cannot support a full sequence-to-count reanalysis. “Output and supplemental files” and “Input files” tabs were visible in page text, but the parser did not expose exact filenames, URLs, sizes, or checksums. Matrix, H&E, positions, and scale factors are **requested file types**, not a verified remote manifest. Total transfer and extracted size are unknown; download entry points and terms were not tested.

The project's [foundation audit](foundations_and_benchmarks.md) notes ST-Net, and a [2025 benchmark](https://www.nature.com/articles/s41467-025-56618-y) uses public 10x breast material, describing two slides from one patient. This round did not map the Section 2 URL to this page file by file; group conservatively as potentially the same patient. It is not a new untouched confirmation resource. There is no sample-level evidence to exclude further use in HEST, STimage-1K4M, or foundation-model pretraining. Overlap remains unknown.

## Reviewable acquisition options, not executed

| Option | Declared payload | What it could answer | Conditions |
|---|---|---|---|
| One HER2ST slide for interface checking | B1 three components: 657,516 + 4,850,462 + 10,794 = **5,518,772 bytes** | Parsing, image coordinates, and ID contract; no method efficacy or generalization | Fix source version, exact URL, applicable license; record post-download hash. |
| One first slide per patient for development feasibility | A1/B1/C1/D1/E1/F1/G1/H1, all three components: **85,909,285 bytes** | Inputs from 8 patients; adequacy for a particular defect is undecided | Fix the rule before observing expression outcomes; audit scale, processing, and overlap; no power guarantee. |
| All within-patient slides | Author tree: 108 components, **377,407,834 bytes**; or four Zenodo archives, **629,575,256 bytes** | Preserve within-patient section structure if a hypothesis needs it | No new patients; versions, archive mapping, and extracted space remain to be checked. |
| 10x companion files | Fixed v1.1, intended matrix/image/positions/scale; **total unknown** | Later platform/processing-sensitivity lead under the single-donor limitation | Read file list or HEAD metadata and check size/terms before proposing acquisition. |

These are future choices, **not a selected final cohort or downloads performed within this metadata budget**. The next batch should check source, purpose, and authorization. Ordinary small read-only retrieval need not all be turned into extra approval gates. Comparing 10x with HER2ST changes platform, patient, and source together; an observed difference cannot be assigned to platform alone. The final hypothesis and fair information budget determine use.

## Duplicates, repackaging, and missing prerequisites

The local duplicate check covered only `manifests/legacy_freeze.json`, existing literature records, and reports. Its 28 legacy records are frozen plans, prototypes, or results, not an inventory of raw cohorts. The disk was not exhaustively scanned: **whether identical raw data are already local remains unknown**. No old project or freeze archive was moved or modified.

GitHub and Zenodo distribute one study family. Downstream filtered HER2ST subsets with fewer than 36 original slides require explanation, but missing slides are not automatically errors or independent cohorts. HEST and STimage-1K4M accession–patient–section crosswalks were not made. The independent-donor status of BLEEP's four consecutive liver sections is also unresolved, so they were not entered as an independent comparator resource in this batch.

Next: audit tissue collection/supplementary mapping and repackaged-resource crosswalks; pin author-tree and Zenodo relations; prepare immutable paths, hashes, license, and disk budget for any proposed files; then write a cheap real-data development protocol for the user-selected defect. Metadata feasibility is not scientific validation.
