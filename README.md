# VirtualST Methods

Predict spatial transcriptomics from H&E alone. Start with the [project index](PROJECT_INDEX.json) for research priorities, runnable entry points, inputs, outputs, dependencies, and evidence.

| ID | Locked research priority | Evidence required |
| --- | --- | --- |
| **P1** | Sub-spot pseudo-super-resolution and physical misregistration | Validate H&E-to-assay geometry, integrate the field through physical assay apertures, and compare against area-weighted redistribution at the same parent mass using independent fine measurements. |
| **P2** | Cross-organ and cross-platform isolation, plus unseen-gene blindness | Hold out donors and explicitly label organ, platform, and gene exposure. Freeze atlas and panel roles on the fit side and score independently measured held genes against matched-information baselines. |
| **P3** | Metric Pareto trade-offs and high-scoring blurred maps | Compare the same predictions by donor across expression error, correlation, spatial structure, and signed boundaries. Keep Pareto results and show where smoothing trades away local detail. |

## Start from the measured assets

| Asset | Recorded coverage | Evidence |
| --- | --- | --- |
| AutoDL Dual-FM spot cache | **83 sections** across STNet 67, HER2ST 4, P08 8, and Meylan 4. The Job 2 report records **44.34 GB** of Midnight and Phikon features. The **96 GB** figure describes the AutoDL GPU. | [Spot benchmark](results/server_dualfm_multiscale_v1.md), [cache ledger](results/server_job5_hybrid_fold1.json) |
| AutoDL high-resolution cache | **753,774 registered footprints** across seven Xenium and Visium HD sections. Listed array shapes imply **47.47 GB** of feature payload. | [Cache inventory](results/server_dualfm_highres_manifest.md), [machine-readable geometry and arrays](results/server_dualfm_highres_manifest.json) |
| Job 3A frozen comparison | Five STNet donor folds plus HER2ST, P08, and Meylan transfer. | [Matched-information results](results/server_copir_dualfm_v2.md), [Stage 1 assay audit](results/stage1_audit_and_baselines.md) |
| Job 4 field / Job 5 tournament | Job 4 has CPU regression evidence and retained cohort manifests. Its real-cohort field result is pending. Job 5 has one measured hybrid comparison on STNet fold 1. | [Job 4 runner](scripts/28_server_job4_copir_field.py), [checkpoint inventory](archive/20261206_cleanup/ARCHIVE_MANIFEST.json), [Job 5 runner](scripts/29_server_job5_gacha_tournament.py), [fold 1 result](results/server_job5_hybrid_fold1.json) |

## Routes that missed their measured targets

| Priority | Tested route | Result |
| --- | --- | --- |
| P1 | HELIX-B FreeHead under within-slide coarse supervision | On paired Xenium, the 55 ?m-to-cell FreeHead gave within-parent PCC/RMSE **0.0861 / 0.2262** versus **0.0918 / 0.2244** for uniform splitting. The Visium HD gate also failed. [S0 v2](results/server_s0_v2_midnight-12k.md) |
| P2 | HELIX-A rotation with a tissue-matched atlas | In the HEST-1k S0 protocol, SO8 achieved E3 unseen-gene PCC **0.0903** versus **0.0995** for identity maps and **0.1127** for MIST. The S0 gate failed. [S0 v2](results/server_s0_v2_midnight-12k.md) |
| P2 | Dual-FM Q/V LoRA | Fold 0 and P08 lost **0.08267** and **0.11784** HVG250 PCC versus frozen S3, respectively. Total MSE rose on both and the continuation gate closed. [LoRA screen](results/server_dualfm_lora_v1.md) |
| P2, P3 | TabPFN slope correction and PURE / M4 refiner | STNet HVG250 PCC was **0.13014 / 0.12649**, versus **0.13038** for S3. Both variants also increased total MSE versus S3 under the Job 2 protocol. [Job 2 benchmark](results/server_dualfm_multiscale_v1.md) |
| P3 | Shared-anchor boundary-projected CoPIR | On STNet, signed edge r reached **0.09483** while HVG250 PCC fell to **0.12524** versus **0.13038** for S3. On P08, CoPIR scored **0.09404** versus S3 **0.13432**. [Job 3A benchmark](results/server_copir_dualfm_v2.md) |

## Repository map

| Path | Contents |
| --- | --- |
| src/virtualst/ | Data and assay handling, baselines, CoPIR and atlas models, evaluation, server adapters, and the tournament harness. |
| scripts/ | Cache producers 20?21, runtime helpers 22?23, and research runners 25?29. |
| tests/ | Active CoPIR, 2DGS, and Job 5 CPU regressions. |
| results/ | Versioned server reports, cache inventories, and the Stage 1 audit. |
| archive/ | Historical snapshots and path mappings. Start from the [December 6 archive manifest](archive/20261206_cleanup/ARCHIVE_MANIFEST.json). |
| data/ and work/tmp/ | Protected local inputs and retained Job 4 checkpoints. See the [data manifest](DATA_MANIFEST.json) and the [checkpoint inventory](archive/20261206_cleanup/ARCHIVE_MANIFEST.json). |

The [research mandate](USER_RESEARCH_PROMPT.md) defines claim boundaries. The [archived Q1 blueprint](archive/20261206_cleanup/design/FINAL_Q1_CROSSDOMAIN_BLUEPRINT.md) preserves the preceding field design and dispatch plan.

## CPU regression

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest -v tests.test_copir_and_affine tests.test_copir_2dgs_field tests.test_job5_harness
```
