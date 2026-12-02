# AutoDL shared-anchor dual-FM benchmark

Status **complete**. STNet folds with results **5/5**.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Panels and normalization | Reuse Job 2 STNet-only training HVG250 panels, with a nested Top 50. Rank by donor-balanced within-slide log1p(CP10k) variance. Native gene-expression library size normalizes targets. Score nonzero libraries and measured genes, retaining all H&E predictions. |
| Inputs and partitions | Use the same full-channel FP16 dual-FM features across three physical views, the five seed-42 STNet patient folds, and a single all-STNet refit for each external cohort. |
| HER2ST bridge | Unique HGNC-approved exact gene symbol to stable Ensembl ID. Ambiguous mappings are excluded from scoring. Six registered H&E spots lack native assay rows and retain predictions without entering scoring. Normalization retains the full original assay library. Source: https://www.genenames.org/download/archive/ |
| S1 and S3 | Reuse frozen S1 penalties and S3 U-statistic parameters from Job 2. S3 contributes its centered within-slide field and takes the same FP64 S1 average as S4. |
| S4 CoPIR | 64 variance-scaled H&E PCs and four training-only phenotypes. Learn node and signed edge sufficient statistics from native log1p(CP10k) residuals. Three nearest training donors, node gate .5, contact gate .25, per-gene edge-energy cap .25 before the gate. Project the node update in FP64, apply the explicit signed-edge channel, then restore the S1 slide average. Train contact axes for three fit-only epochs with each slide's donor excluded from its moment bank. The S3 training anchors use all fit donors. MSE + .5 PCC deficit + .25 signed edge deficit + .20 Graph SSIM deficit, AdamW .001, decay .01, grad norm 1, seeds 6300–6305. |
| Neural controls | Exactly 30 epochs, patient-balanced updates with equal section weighting, all outer-training patients (or all STNet for transfer), MSE + .5 PCC deficit, AdamW .001 with .01 decay, cosine scheduling, gradient norm 1, BF16 forward and seeds 6100 + 10 × partition + arm. PaperMIST uses 8 neighbors and its existing 100-epoch cosine time constant. TRIPLEX uses three view streams with target, physical neighbor and slide attention; auxiliary regression .25 and fusion consistency .10. DeepSpot uses spot, 8-neighbor Deep Sets, and whole-slide Deep Sets branches. These are matched-input readout adaptations. |
| Scoring | Patient-macro per-slide metrics and paired 10,000-draw patient bootstrap versus S1 (seed 6342), with fit-only gene ranges and unchanged physical 6-NN metrics. |

## STNet

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 23 | 0.17739 | 0.12670 | 1.04834 | 0.24954 | 0.79879 | 0.04204 | 0.09292 | 0.15528 |
| S3_Bilateral_UStat | 23 | 0.17710 | 0.13038 | 1.04812 | 0.24954 | 0.79857 | 0.03729 | 0.09481 | 0.15813 |
| S4_BoundaryProjected_CoPIR | 23 | 0.17302 | 0.12524 | 1.04900 | 0.24954 | 0.79946 | 0.03823 | 0.09483 | 0.15427 |
| PaperMIST_MSE_PCC | 23 | 0.11623 | 0.06865 | 1.19101 | 0.30103 | 0.88998 | 0.04031 | 0.04817 | 0.13006 |
| TRIPLEX_DualFM | 23 | 0.16119 | 0.11338 | 1.05471 | 0.24459 | 0.81012 | 0.04443 | 0.08181 | 0.16747 |
| DeepSpot_DualFM | 23 | 0.15733 | 0.11102 | 1.05451 | 0.24204 | 0.81247 | 0.04487 | 0.08274 | 0.17273 |

## P08

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 8 | 0.14497 | 0.12303 | 1.01264 | 0.55541 | 0.45724 | 0.04836 | 0.03845 | 0.26654 |
| S3_Bilateral_UStat | 8 | 0.14967 | 0.13432 | 1.01214 | 0.55540 | 0.45673 | 0.04792 | 0.04493 | 0.27612 |
| S4_BoundaryProjected_CoPIR | 8 | 0.11334 | 0.09404 | 1.01747 | 0.55541 | 0.46207 | 0.04744 | 0.04482 | 0.26157 |
| PaperMIST_MSE_PCC | 8 | 0.09288 | 0.06127 | 1.22843 | 0.68835 | 0.54008 | 0.04134 | 0.01651 | 0.05502 |
| TRIPLEX_DualFM | 8 | 0.05254 | 0.01880 | 0.95304 | 0.46638 | 0.48666 | 0.04783 | 0.01636 | 0.35262 |
| DeepSpot_DualFM | 8 | 0.07002 | 0.04957 | 0.98677 | 0.50778 | 0.47899 | 0.04835 | 0.02448 | 0.29309 |

## HER2ST

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 4 | 0.20382 | 0.14746 | 1.04172 | 0.35531 | 0.68641 | 0.06473 | 0.11673 | 0.20032 |
| S3_Bilateral_UStat | 4 | 0.20077 | 0.14539 | 1.04224 | 0.35531 | 0.68693 | 0.05755 | 0.11185 | 0.20567 |
| S4_BoundaryProjected_CoPIR | 4 | 0.19502 | 0.14076 | 1.04228 | 0.35531 | 0.68696 | 0.05820 | 0.11136 | 0.19605 |
| PaperMIST_MSE_PCC | 4 | 0.13038 | 0.08650 | 1.19503 | 0.40545 | 0.78958 | 0.05493 | 0.05263 | 0.07317 |
| TRIPLEX_DualFM | 4 | 0.17154 | 0.12626 | 1.05625 | 0.35831 | 0.69795 | 0.06301 | 0.08343 | 0.11381 |
| DeepSpot_DualFM | 4 | 0.18077 | 0.13261 | 1.02871 | 0.32646 | 0.70226 | 0.07023 | 0.09400 | 0.14821 |

## Meylan

| Arm | Patients | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_DualFM_MultiScale_Ridge | 4 | 0.04056 | 0.03244 | 1.26717 | 0.67820 | 0.58898 | 0.02835 | 0.05301 | 0.11009 |
| S3_Bilateral_UStat | 4 | 0.03847 | 0.03165 | 1.26708 | 0.67820 | 0.58888 | 0.02763 | 0.05642 | 0.11202 |
| S4_BoundaryProjected_CoPIR | 4 | 0.04413 | 0.03412 | 1.26828 | 0.67820 | 0.59008 | 0.02771 | 0.05637 | 0.10740 |
| PaperMIST_MSE_PCC | 4 | 0.03417 | 0.02610 | 1.56510 | 0.88047 | 0.68463 | 0.02496 | 0.02332 | 0.04585 |
| TRIPLEX_DualFM | 4 | 0.04823 | 0.03949 | 1.24283 | 0.63631 | 0.60653 | 0.02929 | 0.04122 | 0.18790 |
| DeepSpot_DualFM | 4 | 0.03854 | 0.03400 | 1.24813 | 0.64218 | 0.60595 | 0.02929 | 0.04891 | 0.19325 |
