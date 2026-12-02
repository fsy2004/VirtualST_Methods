# VirtualST Methods

Predict spatial transcriptomics from H&E at inference. The Q1 workflow uses frozen Midnight and Phikon features, donor-disjoint fitting and evaluation, and explicit assay apertures for the spatial field.

Start with the [project index](PROJECT_INDEX.json) for inputs, outputs, dependencies, and evidence. Read the [Q1 blueprint](FINAL_Q1_CROSSDOMAIN_BLUEPRINT.md) for the research design and the [data manifest](DATA_MANIFEST.json) for dataset paths.

| Step | Entry point | Recorded status |
| --- | --- | --- |
| Dual-FM caches on AutoDL | [Spot extraction](scripts/20_server_dualfm_extract.py) and [high-resolution extraction](scripts/27_server_dualfm_highres.py) | The spot cache receipt records 83 sections. The Job 2 report records 44.34 GB of features. High-resolution arrays account for 47.47 GB from their reported shapes. The remote GPU is sized at 96 GB. |
| Job 3A: frozen comparison | [Runner](scripts/25_server_dualfm_job3.py) · [results](results/server_copir_dualfm_v2.md) | Five STNet donor folds and three transfer cohorts. STNet HVG250 PCC was 0.12524 for CoPIR, 0.12670 for Ridge, and 0.13038 for bilateral U-statistic. |
| Job 3B: Q/V LoRA | [Runner](scripts/26_server_dualfm_lora.py) · [results](results/server_dualfm_lora_v1.md) | Fold 0 and P08 screen completed. The continuation gate closed. |
| Job 3C: assay geometry and features | [Runner](scripts/27_server_dualfm_highres.py) · [manifest](results/server_dualfm_highres_manifest.md) | Seven sections and 753,774 registered footprints. |
| Job 4: CoPIR-Field 2DGS | [Runner](scripts/28_server_job4_copir_field.py) · [field](src/virtualst/models/copir_2dgs_field.py) | CPU regression passed. The real-cohort Job 4 report is pending. |
| Job 5: tournament | `scripts/29_server_job5_gacha_tournament.py` · `src/virtualst/tournament/` · [Fold 1 receipt](results/server_job5_hybrid_fold1.json) | The interface is under development in the worktree. The receipt covers one fold. |

The [Stage 1 audit](results/stage1_audit_and_baselines.md) provides the dataset and baseline reference. The [archive manifest](archive/20261202_pre_q1_cleanup/ARCHIVE_MANIFEST.json) maps historical paths to their new locations and identifies the large artifacts stored locally.

## CPU regression

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest -v tests.test_copir_and_affine tests.test_copir_2dgs_field
```
