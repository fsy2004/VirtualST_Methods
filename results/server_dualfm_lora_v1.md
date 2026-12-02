# AutoDL dual-FM Q/V LoRA

Status **fold0_screen_complete**. STNet folds with results **1/5**.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Splits and panel | Job 2 seed-42 STNet patient folds. Train on inner donors and select epochs on three validation donors. Same fitting donor set and inner log1p(CP10k) HVG250 panel across all arms. The all-STNet external refit uses the full training panel and the median selected epoch. |
| Conditional screen | Fold 0 has 15 fit, 3 validation and 5 held donors. Score Fold 0 and all 8 P08 donors after validation-only epoch choice. Continue if either partition improves patient-macro HVG250 PCC by at least .008 and its total MSE is no worse than frozen S3. Inspect paired bootstrap intervals as uncertainty summaries. Fold 0 test and P08 participate in the continuation decision and should be interpreted as screening evidence. |
| Images and adapters | Real 112 and 336 µm concentric 224-pixel crops. Frozen BF16 SDPA backbones and rank-8 alpha-16 Q/V adapters on the last 8 Midnight / 6 Phikon blocks. Nonreentrant activation checkpointing and exact full-slide feature gradient replay. Final CLS and mean spatial token features per scale and model. Four multi-process slide loaders with prefetch factor one. |
| Stain | Two approximate H&E OD axes with per-section concentration scale U(.82,1.18), axis jitter U(-.025,.025), and clean/restyled prediction consistency .10. |
| Readout | LayerNorm and 256→64 shared feature projection. Linear slide mean readout and independent mean-zero spot / 6-NN readout, both on native log1p(CP10k). |
| Objective | MSE + .5 PCC deficit + .25 signed boundary edge deficit + .20 Graph SSIM deficit on both views. Smooth V-REx .10 with Smooth L1 beta .10 across up to 3 patients per update. Fit-only S1 prediction and standardized frozen PC anchors weighted .05 each, plus .02 morphology / gene donor-cross-product spectral moment alignment. |
| Optimization | Four-epoch screen cap, AdamW, head LR .0004, adapter LR .0001, decay .01, cosine decay to 20% of start LR, gradient norm 1, seeds 7100 + fold. Highest donor-macro validation HVG250 PCC selects checkpoints. |
| Frozen comparators | S1 training-only Ridge penalties come from the existing inner validation selection on the same patient split. S3 reuses the outer fold's U-statistic settings selected on the same three validation patients. S3 shares S1 slide means. |

## Fold 0 continuation gate

Advance to five folds **False**.

| Cohort | Δ Top-250 PCC vs S3 | Δ Total MSE vs S3 |
| --- | ---: | ---: |
| STNet | -0.08267 | +1.55982 |
| P08 | -0.11784 | +0.68907 |

## STNet

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 5 | 0.17575 | 0.13222 | 1.04210 | 0.25033 | 0.79177 | 0.04613 | 0.09530 | 0.16399 |
| S3_Bilateral_UStat | 5 | 0.17601 | 0.13535 | 1.04222 | 0.25033 | 0.79189 | 0.04083 | 0.09559 | 0.16865 |
| DualFM_QV_LoRA | 5 | 0.09100 | 0.05268 | 2.60204 | 1.79116 | 0.81088 | 0.00911 | 0.03273 | -0.00183 |

## P08

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 8 | 0.13343 | 0.13001 | 1.01521 | 0.55840 | 0.45681 | 0.04651 | 0.03301 | 0.16949 |
| S3_Bilateral_UStat | 8 | 0.15219 | 0.15319 | 1.01299 | 0.55840 | 0.45459 | 0.04620 | 0.04205 | 0.18201 |
| DualFM_QV_LoRA | 8 | 0.05347 | 0.03535 | 1.70206 | 1.23252 | 0.46953 | 0.02081 | 0.00855 | 0.01448 |
