# B03: pinned HER2ST source, redistribution mapping, and one-slide ingestion entry

**2026-09-18; H-B03-3.** This file records source metadata and a static data contract. Four keyword queries and 12 direct reads all returned responses. This subtask downloaded **zero** raw expression, image, or coordinate components; any lead-agent B1 ingestion has a separate download/content record. Neither third-party code nor frozen A1–A3 implementations were run.

## Correcting B02's Git object type

B02 called `85df7411b987a7dec3feff9718b869a7a82091ec` a tree SHA. The [commits/master response](https://api.github.com/repos/almaan/her2st/commits/master) identifies it as a **commit** dated 2022-11-27, with `commit.tree.sha` of `a7d6df2e392afde7357f2f9697b2748e95a3fb33`. A direct read of [that pinned tree](https://api.github.com/repos/almaan/her2st/git/trees/a7d6df2e392afde7357f2f9697b2748e95a3fb33?recursive=1) returned the same tree SHA. Object types were verified by fields, not URL appearance. The historical B02 record remains; the B03 manifest is the corrected entry.

`manifests/data_candidates_b03.json` holds complete paths, declared bytes, and Git blob IDs for 108 components at this commit, plus a slide-by-slide crosswalk for all 36 HEST records. Git blob IDs are Git object hashes, not file SHA-256. Post-download checks should include declared length, `SHA1(b"blob "+str(n)+b"\0"+payload)`, and file SHA-256.

## B1 entry for lead-agent review

The three author-repository components total **5,518,772 bytes**. One slide supports a development data-contract check only, not patient generalization, method efficacy, or defect magnitude.

| Role | Pinned path | Bytes | Git blob ID |
|---|---|---:|---|
| Counts | [data/ST-cnts/B1.tsv.gz](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-cnts/B1.tsv.gz) | 657,516 | `3334df264f77ecb89c3111f49d37336753462ee7` |
| H&E | [data/ST-imgs/B/B1/BT10737_C1_HE.jpg](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-imgs/B/B1/BT10737_C1_HE.jpg) | 4,850,462 | `2f88e1cdbf5fc2ddc79a21e0d61353b659a6915c` |
| Selected spots | [data/ST-spotfiles/B1_selection.tsv](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-spotfiles/B1_selection.tsv) | 10,794 | `355370440f6b328172f08f57266244f3fa7c902c` |

The proposed Git-ignored storage was `work/data/HER2ST/<commit>/B1`. `C1` in the image filename is not proof of a separate tissue block. Pairing image, counts, and coordinates depends on source paths/metadata, not similar file sizes.

### Accessibility and license are separate questions

The [pinned README](https://github.com/almaan/her2st/blob/85df7411b987a7dec3feff9718b869a7a82091ec/README.md#L8) L8 says the repository supplies study data/results/code; L25–28 describe counts and H&E for 36 sections and spot-selection tables for tissue spots from raw counts. No new account, payment, or click-through terms were apparent in the read public entry. Existing task authorization permitted the lead agent to read these small files locally for contract audit; that is not a redistribution-license judgment.

No LICENSE was found in the pinned tree, and the README did not state a separate license for each GitHub data component. The [older Zenodo record 3957257 API](https://zenodo.org/api/records/3957257) was successfully read here: v1.0, 2020-07-23, CC BY 4.0. B02's v3/4751624 also declares CC BY 4.0. Those statements apply to their Zenodo records. GitHub and archives have not been proved byte-identical, so the license is not automatically assigned to GitHub files. Code and data licenses are distinct. A HisToGene repository search API labeled it MIT, but LICENSE content was not read and code was neither copied nor run. Any separate prose mentioning GPL must likewise be attached only to its stated object.

The public README includes a public archive password, whose value is deliberately absent here. The cache was redacted and the log stores both original-response and redacted-cache SHA-256; that README cache is therefore not a verbatim raw snapshot.

## HER2ST and HEST: exact slide-level source linkage

The [pinned HEST metadata Git blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/c4348a7787c030e403bebd73639892305b61970d) is `assets/HEST_v1_1_0.csv`, 532,046 bytes. This batch read all metadata and matched **36 rows** by full source title and Zenodo ID. Every row gives the same PubMed 34650042, Zenodo 4751624, patient, and subseries. Searching “HER2” alone would pull in other breast cases; the 36-count used exact provenance filters, excluding HER2-negative and other studies.

| Source patient | Original slides → HEST IDs, in order |
|---|---|
| A | A1–A6 → SPA154, SPA153, SPA152, SPA151, SPA150, SPA149 |
| B | B1–B6 → SPA148, SPA147, SPA146, SPA145, SPA144, SPA143 |
| C | C1–C6 → SPA142, SPA141, SPA140, SPA139, SPA138, SPA137 |
| D | D1–D6 → SPA136, SPA135, SPA134, SPA133, SPA132, SPA131 |
| E | E1–E3 → SPA130, SPA129, SPA128 |
| F | F1–F3 → SPA127, SPA126, SPA125 |
| G | G1–G3 → SPA124, SPA123, SPA122 |
| H | H1–H3 → SPA121, SPA120, SPA119 |

HER2ST, its Zenodo release, and these 36 HEST records are the same **eight source patients**, not independent cohorts. This provenance linkage does not prove byte identity after processing or actual use by a pathology encoder in pretraining; model-specific training manifests remain necessary.

HEST records SPA148/B1 with 295 tissue spots, a 9260×9912 image, estimated pixel size about 0.6937 µm, spot diameter 100 µm, and interspot distance 200 µm. These are **processed HEST metadata**, useful for later consistency checks, not measurements this project has made on original files. Exact blocks and source-slide spacing remain unknown.

## STP-Bench and HisToGene: preserve contrary evidence

The pinned STP-Bench [`input/hest/BRCA/ids.csv`](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/input/hest/BRCA/ids.csv) contains only `TENX99, TENX95, NCBI783, NCBI785`, with zero intersection with HER2ST's SPA119–154. This directly contradicts a claim that this STP HEST/BRCA configuration necessarily reused HER2ST. It says nothing about all STP training/pretraining resources and does not establish four independent patients from those four IDs.

The HisToGene author's [pinned README blob](https://api.github.com/repos/maxpmx/HisToGene/git/blobs/3a341e073bf7c7b1691899e57cfa1793472b5a71) references `almaan/her2st`; the [pinned dataset.py blob](https://api.github.com/repos/maxpmx/HisToGene/git/blobs/e22ee43ebfeaa63922db9c8d90dc2c1f6ec7cd3b) uses the same `ST-cnts/ST-imgs/ST-spotfiles` source structure in HER2ST and ViT_HER2ST. Only these two files were read; this is neither independent replication nor a full-paper code audit.

| Static path and line | Supported observation and boundary |
|---|---|
| Slide selection, L84–92 and L238–248 | Sorts `os.listdir`, takes the first two filename characters, then `names[1:33]`; holds one slide for test and the rest for training. This logic splits slides, not patients. Actual input directory and paper-run version are unknown, so no actual bias is quantified. |
| Conditional 32-slide mapping from the same lines and the pinned 36 counts files | **Only if the directory has exactly those original 36 files and no additions:** A2–G3 would be selected, excluding A1 and H1–H3, leaving 7 patients/32 slides. This is conditional reasoning, not an established paper sample table; an abstract's “32 slides” does not prove the premise. |
| Count loading, L166–169 and L368–372 | Reads `.tsv`, tab-delimited, first column as index, assuming prior extraction. A project ingester may read gzip directly but should preserve the source. |
| Spot ID, L171–185 and L374–388 | Rounds `x,y` with `np.around` and joins them with the character `x`. This is not a pixel-coordinate ID; rounding collisions require checking. |
| Join, L207–213 and L410–415 | `cnt.join(pos.set_index('id'))` defaults to a **left join**, not an inner join. Missing coordinate matches can yield missing values and should not be silently dropped. |
| Pixel coordinates, L113 and L268 | Floors `pixel_x,pixel_y` to patch centers; preserve original floating-point and sampled integer coordinates separately. |
| Gene panel, L82 and L236 | Loads prefabricated `her_hvg_cut_1000.npy`; its generation/fitting boundary was not read, so neither leakage nor training-only selection is established. |

This static example motivates a protocol that distinguishes slide-held-out and patient-held-out estimands. A prespecified real-data comparison under the same representation/panel budget is required to measure consequences; no such scientific result exists here.

## Bounded local duplicate search and next gate

Only filenames, sizes, and modification times were searched: Desktop relative depth ≤3 and legacy project depth ≤6, excluding `.git/node_modules/venv/renv/cache` and symlinks. The scan covered 258 directories and 5,990 filenames; 327 deeper directories were pruned. No three same-name B1 raw components or recognizable HER2ST raw-cohort directory were found. Other hits were audit caches/unrelated documents and were not opened. This does not prove absence of renamed, archived, or deeper copies across the disk. Frozen legacy files and detailed implementation were neither changed nor read.

Arithmetic checks in this batch: 108 components, 36 slides, 8 source patients; 377,407,834 total bytes; 5,518,772 B1 bytes; complete one-to-one correspondence of 36 HEST subseries; zero STP configuration ID intersection. These checks do not verify image registration or biological truth.

A bounded B1 ingestion by the lead agent should check source bytes/blob/SHA-256, count dimensions and unique IDs, spot-selection columns and key collisions/missingness, and pixel ranges. Preserve raw rows and record tissue-inclusion rules separately; a processed HEST size difference is not automatically an error. Being inside image bounds is not proof of registration. STimage-1K4M crosswalk, original tissue collection/blocks/spacing, processing transformations, and encoder-specific pretraining overlap remained open.

Logs: `literature/search_b03_data.jsonl`; immutable paths and sources: `manifests/data_candidates_b03.json`; cache: `work/b03_data/`. External reading stopped at the 4+12 network budget. No further download, training, or legacy-candidate restart was added.
