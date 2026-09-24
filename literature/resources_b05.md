# B05: resource and feasibility audit for N1/N3

**2026-09-19, D018.** This was read-only metadata and pinned-source work. No scientific fit, raw-data/weight download, installation, or term acceptance occurred. The full inventory, byte sizes, versions, and source hashes are in `manifests/resources_b05.json`; requests are in `search_b05_resources.jsonl`.

The lead agent later added one query and three reads (`search_b05_root.jsonl`). The [pinned Phikon v1 revision](https://huggingface.co/owkin/phikon/tree/057cc0295895c2df3dd7681a89680da6015cbefe) API reported public and `gated=false`; one `model.safetensors` was 345,579,424 bytes, with LFS SHA-256 in the manifest. `pytorch_model.bin` is another format, not a second required copy. The model card says 40M TCGA tiles. A pretraining-coordinate archive of 134,874,238 bytes was not acquired, so patient overlap is not excluded. The [license linked by the card](https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt) imposes non-profit-entity, non-commercial-use, and derivative-result conditions; it is not Apache 2.0. The linked `main` license bytes were locally hashed but not pinned to a commit. Institutional purpose and terms need checking before use. The model was not downloaded, used, or accepted through a gate. Absence from standard caches does not prove absence anywhere on disk. Older text below calling Phikon only a candidate predates this follow-up.

**Next resource priority at this historical point:** close the original ST-Net file manifest and audit one directly obtainable strong pathology encoder. ST-Net's multi-patient, multi-slide structure is closer to N1's fixed-test-slide paired diagnosis. HER2ST is a smaller costed fallback; SEAL needs separate access/pretraining budget. SEAL restrictions or full HEST size do not make all real experiments impossible.

## Multi-patient, multi-slide input: what became concrete

The [ST-Net Mendeley v5 original page](https://data.mendeley.com/datasets/29ntw7sh4r/5) was readable: DOI `10.17632/29ntw7sh4r.5`, 2021-11-30, three replicates from 23 patients, `metadata.csv` for patient/replicate/subtype, CC BY 4.0. Its v2 had already removed a bad-spot record `23901_C1`; this is source-version history, not a new project exclusion or a reason to restore it silently.

Reusing the pinned `HEST_v1_1_0.csv` (Git blob `c4348a7787c030e403bebd73639892305b61970d`), a full-source-title filter yielded 68 slides and 23 patient labels: 22 with three slides and BC23901 with two, consistent with source history. **This is not a row-by-row check of original `metadata.csv` or proof of independence from all other sources.** HEST `study_link` points to a source measurement-protocol paper, not He et al.'s prediction-paper DOI. No patient was selected by label performance.

The retrieved Mendeley HTML exposed only a Files container, not downloadable filenames/sizes. Total size and exact per-patient first-two-slide costs remain unknown. Read original file metadata before fixing version, crosswalk, and budget; do not start “Download All.”

| Resource | Patient/slide and intended role | Checked size | Limitation |
|---|---|---:|---|
| ST-Net Mendeley v5 | Original page: 23 patients; HEST: 68 slides; appropriate for auditing multi-slide patient holdout | Unknown; no file list obtained | Original `metadata.csv`, byte/hash manifest, image scale, and strong legal representation remain to check. |
| HER2ST first two slides per patient, cost scenario | A1/A2…H1/H2: 8 patients, 16 slides | 48 components, 167,986,171 bytes; 162,467,399 beyond existing B1 | Cost illustration, not selected experimental slides; larger acquisition needs authorization check; GitHub file redistribution rights unknown. |
| Complete pinned HEST-bench list | 296 files; choose by origin/organ instead | 42,245,069,877 bytes | Full download not advised; mostly image patches and adata; sample count is not patient count. |

HER2ST and HEST SPA119–SPA154 remain the same eight source patients. Existing B1 is only 5,518,772 bytes in three unmoved files. This audit added no raw input.

## Physical scale and coordinates are indispensable

For ST-Net, HEST metadata describe Spatial Transcriptomics, spot diameter 100 µm, center spacing 200 µm, and **estimated** pixel size 0.6711664349890365–0.7033720742830405 µm/px. “Estimated” is material: it is not a project-verified scanner scale. Values vary by slide, so a fixed 224-pixel crop is not automatically a fixed physical support.

Subsequent checks must establish that original/reprocessed images and spots use the same image version rather than mixing original coordinates with a HEST-transformed image; preserve floating `pixel_x/pixel_y`, array `x/y`, and rounded spot IDs separately; audit row/column and x/y order, scaling, rotation, and image bounds, then visually inspect tissue location because in-bounds is not registration. Array spacing and estimated MPP can serve as consistency leads, not circular independent validation of the estimate. Define N1 context and N3 merging scale in µm. Correctness of a coarse region cannot be projected into its fine interior.

## Strong representations: a SEAL version, not the only option

The official SEAL [pinned commit](https://github.com/mahmoodlab/SEAL/tree/2137d8d892a9aa889c200b7794ce0c9b7afadf7e) is `2137d8d892a9aa889c200b7794ce0c9b7afadf7e`, tree `cfc01e9be10df7732bc4db338bfe4356280249fe`. No LICENSE or precomputed embedding files appeared in the full tree; `cache/organ_ids.json` is metadata, not expression features. README describes inference code, not a complete published training reproduction.

[Hugging Face model metadata](https://huggingface.co/api/models/MahmoodLab/SEAL?blobs=true) returned revision `c20762e7a04551e21e62c083a9c443bdbc48cb89`, `private=false`, `gated=auto`, and card license `cc-by-nc-nd-4.0`. Only public metadata were queried; no login, term acceptance, or files were downloaded.

| HF file | Declared bytes |
|---|---:|
| `seal_conch_vision.pth` | 10,708,654 |
| `seal_conch_omics.pth` | 23,797,029 |
| `seal_univ2_vision.pth` | 19,065,552 |
| `seal_univ2_omics.pth` | 39,565,235 |

These are not complete run costs. Pinned `load_model.py` L139–187 initializes a pretrained base model through `encoder_factory`; base weights, dependencies, licenses, and computation remain to be costed. A 10.7 MB vision file does not make the whole encoder immediately runnable. Model-card, source-code, and base-model rights are distinct.

Possible alternatives include [Phikon](https://huggingface.co/owkin/phikon) and [Phikon-v2](https://huggingface.co/owkin/phikon-v2), linked from the HEST README actually read. At the original resource-branch stage their APIs were not queried, so access, size, and license were unknown; the lead-agent Phikon v1 follow-up above narrows that status. SEAL training patients/source samples and base-encoder contamination remain unknown. Its features, if acquired, carry a separate molecular-supervision/pretraining information budget.

The project `data` directory held only B1. This branch checked standard HF cache paths for named pathology models and found no corresponding repository; the lead agent also checked standard torch caches and runtime. This is not an exhaustive disk search for renamed weights/features, and credentials were not read.

## HEST-bench subsets, with no verified small embedding package

[HF dataset metadata](https://huggingface.co/api/datasets/MahmoodLab/hest-bench?blobs=true) at revision `b039b5965ed7092f280d4f336da7972ef9a10e1a` showed a public ungated resource of 296 files totaling 42,245,069,877 bytes. The [pinned HEST README blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/fd1dab1e1d652296986e879c7dfd0aa7bc42250e) declares HEST/benchmark CC BY-NC-SA 4.0; lack of a gate does not remove source-license review.

The listing contains adata, patches, split/gene JSON, and two CTransPath weight files of 111,292,151 bytes each, but no separately named feature/embed files. **H5 internals were not read.** Thus no separate precomputed embedding package was found in this listing; one cannot assert that no H5 contains features or that no other distributor exists.

Mapping file IDs to pinned metadata gives: PRAD 23 slides but only two patient labels (not 23 N3 calibration patients), about 1.18 GB adata and 9.79 GB patches; CCRCC 24 slides and 24 patient labels, about 2.37 GB adata and 11.60 GB patches, with source-patient/pretraining independence still needing audit and only one slide per patient for N1's same-patient-other-slide contrast; IDC four slides/four labels and LYMPH_IDC another four/four, requiring provenance checks before combination; COAD has empty patient fields, which cannot be filled with sample IDs. Select resources for the question: N1 needs multi-slide patients, N3 genuinely independent calibration patients and predefined report units. A convenient single benchmark may not serve both.

## Minimal falsification, guarantee boundary, and next action

1. **N1 development diagnosis:** after original ST-Net identity, files, and scale are resolved, fix a test slide and compare training with other same-patient slides versus entirely excluded patient, matching representation, training amount, panel, and tuning opportunity. Report spatial differences/ranking, levels, and prespecified region utility separately. If a strong-representation simple baseline suffices, stop adding a conditional-relation mechanism. A deployment gap alone does not prove background causality.
2. **N3 calibration feasibility:** 23 total patients must be divided among training, policy development, calibration, and testing; they are not 23 calibration patients. Eight HER2ST patients are especially useful for development diagnostics, but cannot promise nonvacuous 95% coverage or low-error-report certification. More spots, repeated sections, or seeds cannot replace independent patients.
3. **Concrete blockers then:** original ST-Net file metadata/bytes and patient crosswalk; pathology-encoder license/size; original image scale/alignment; preregistered patient roles, report unit, and fit/time budget. Local specification and behavior checks can continue; a weak image descriptor should not be run and called an N1 failure merely because resources are incomplete.
4. Final confirmation data were not fixed. Data used for mechanism/endpoint selection become development data. Larger downloads, model terms, and installation need authorization against a concrete manifest; none was initiated here.

The resource branch used two keyword queries and eight direct original-site/API/source reads, all transfers successful. Mendeley HTML was not JSON; the helper's preview “error” described an inapplicable JSON parser, not a network failure. Logs preserve URL, status, and cache hash; work stopped at the budget. There was no scientific result, new raw input, or weight.
