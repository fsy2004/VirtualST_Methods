# VirtualST V3 local mechanism showdown

**Step 1 decision: NO-GO.** Strongest STNet E1 control was PaperMIST_MSE_PCC.

Completed on NVIDIA GeForce RTX 4060 Laptop GPU in 47.4 min.

## Assumptions & Choices

| Item | Choice |
|---|---|
| Features | Existing single-view Kaiko ViT-B/16 cache. CLS, patch mean/SD, and central minus peripheral patch contrast. Training-patient-equal centered PCA of these three blocks to 128/128/64 dimensions. The Step 1 cache has one physical crop view. |
| Splits and RNG | Five shuffled, nearly equal patient folds at seed 42. Three validation patients sampled from each development fold at 42 + fold. Neural initialization, patient/slide shuffling and dropout share seed 4200 + fold across objectives. External refit uses 4206. |
| Training panel and target | Genes assayed in all fitting slides, ranked by pooled raw training counts with gene ID tie-breaks. Top 200 seen. Observed targets are log1p(1e4 × count / max(seen-panel depth, 1)). All spots retained; constant target genes omitted from PCC and kept for MSE. Count losses use untransformed integer counts. |
| Neural budget | Four-layer PaperMISTBackbone, width 256, eight physical neighbors, dropout 0.10 and fused AdamW (lr 0.0003, wd 0.01). BF16 autocast for the backbone; FP32 losses. One update per patient per epoch after averaging that patient’s slide gradients; every patient is visited once per epoch. All CV models train 30 epochs and restore the highest inner patient-macro E1 epoch (earliest tie). V3 reliability c = 20. |
| Ridge | Same projected features and spatial coordinates as MIST. Use the spot, its 6- and 8-neighbor means, its slide-centered features, and the slide mean. Patient-equal, slide-equal standardized weighted regression with unpenalized intercept and λ in {0.01, 0.1, 1, 10, 100}, picked by inner patient-macro E1 (smallest tie). |
| Count readouts | Raw log1p(1e4 × softmax probability) and shared train-only EB binomial-expectation LUT at nine patient-balanced positive-depth quantiles. For each count objective, both readouts share the checkpoint selected on inner EB E1. |
| Edges and E4 | Top quartile of morphology jumps among undirected physical 6-NN edges, fixed from all three unreduced H&E feature blocks before fitting. E2 uses the Pearson correlation and origin-constrained truth-on-prediction slope of signed edge contrasts. E4 is the upper-triangle Mantel correlation between gene-by-gene correlation matrices of the same edge contrasts, with no permutation p-value. |
| E3 | Independent GSE96583 batch 2 PBMC reference. Patient-equal lineage/condition log-CPM pseudobulk profiles, cosine kernel and KRR λ = 1. Use the next 200 training-ranked eligible genes with reference coverage, beyond the seen panel. Seen genes missing from the prior have zero kernel entries. Use centered unit-L2 seen slide maps and score against unseen counts normalized by the observed seen library. |
| Quartiles | Q1 is lowest. Split the training-ranked seen panel into four groups of 50. Assign each held slide to a quartile of its median seen depth using the fitting slides’ 25th, 50th and 75th percentile cut points. Held depth is used only to score and stratify. |
| Aggregation and pairing | Mean genes within slide where applicable, then equal slides within a patient, then equal patients within a cohort. Percentile 95% CIs use 10,000 paired patient resamples at seed 1729. Positive r deltas and negative MSE deltas are wins. β_cal wins mean smaller absolute distance to 1; its CI is for the signed slope difference. |
| HER2ST transfer | One full 23-patient STNet refit per arm. Fix each epoch/alpha to the median of its five inner-CV selections before the refit. Predict the full H&E grid, then score exact unambiguous Ensembl-to-symbol matches on count-paired spots. External truth uses assayed seen genes for depth and predictions retain the full training-panel readout. |
| Gate | Primary candidate V3 EB. Compare to the highest E1 among Ridge, MIST MSE+PCC, and both plain KL readouts. Require ΔE1 ≥ 0.020, ≥17/23 E1 wins, a positive E1 CI against each of those controls, ΔE2 Edge r ≥ 0, and MSE increase ≤1% versus the strongest E1 control. |

## Cohort results

### STNet held-out CV (23 patients, 67 slides, 30,187 spots)

| Arm | E1 PCC | E1 MSE | E2 Edge r | E2 β_cal | E3 PCC | E4 Mantel r |
|---|---:|---:|---:|---:|---:|---:|
| Strong_SpatialContextRidge | 0.10724 | 2.10642 | 0.10674 | 0.88289 | 0.06172 | 0.15317 |
| PaperMIST_MSE_Only | 0.08878 | 2.18934 | 0.08008 | 0.48774 | 0.06534 | 0.08276 |
| PaperMIST_MSE_PCC | 0.11061 | 2.15326 | 0.09791 | 0.52117 | 0.06775 | 0.11418 |
| PaperMIST_PlainMultinomialKL_RawLogP | 0.07328 | 2.47742 | 0.06558 | 0.50280 | 0.02840 | 0.10100 |
| PaperMIST_PlainMultinomialKL_EBCalibrated | 0.07328 | 2.33654 | 0.06557 | 0.39429 | 0.02844 | 0.10109 |
| V3_RawLogP | 0.07683 | 2.45810 | 0.07300 | 0.53583 | 0.02906 | 0.10490 |
| V3_EBCalibrated | 0.07685 | 2.30717 | 0.07341 | 0.42381 | 0.02910 | 0.10497 |

| Patient | Strong_SpatialContextRidge | PaperMIST_MSE_Only | PaperMIST_MSE_PCC | PaperMIST_PlainMultinomialKL_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | V3_RawLogP | V3_EBCalibrated |
|---|---:|---:|---:|---:|---:|---:|---:|
| BC23209 | 0.09767 | 0.05292 | 0.09715 | 0.07386 | 0.07387 | 0.08287 | 0.08287 |
| BC23268 | 0.21521 | 0.20992 | 0.22854 | 0.08575 | 0.08594 | 0.08906 | 0.08927 |
| BC23269 | 0.09812 | 0.08241 | 0.10145 | 0.07693 | 0.07693 | 0.07673 | 0.07675 |
| BC23270 | 0.03935 | 0.06097 | 0.07039 | 0.03282 | 0.03275 | 0.03021 | 0.03014 |
| BC23272 | 0.10051 | 0.09740 | 0.11016 | 0.07543 | 0.07552 | 0.08211 | 0.08222 |
| BC23277 | 0.07589 | 0.05109 | 0.09271 | 0.08118 | 0.08126 | 0.08535 | 0.08540 |
| BC23287 | 0.24314 | 0.24918 | 0.26358 | 0.05940 | 0.05912 | 0.06599 | 0.06578 |
| BC23288 | 0.06642 | 0.05829 | 0.07174 | 0.05122 | 0.05115 | 0.05405 | 0.05399 |
| BC23377 | 0.06883 | 0.01903 | 0.02119 | 0.04532 | 0.04528 | 0.04957 | 0.04957 |
| BC23450 | 0.05610 | 0.04739 | 0.05450 | 0.04320 | 0.04310 | 0.04500 | 0.04491 |
| BC23506 | 0.08171 | 0.04517 | 0.07693 | 0.07664 | 0.07664 | 0.07905 | 0.07906 |
| BC23508 | 0.15071 | 0.13213 | 0.17699 | 0.14965 | 0.14954 | 0.15847 | 0.15838 |
| BC23567 | 0.05648 | 0.02669 | 0.05601 | 0.05361 | 0.05369 | 0.04584 | 0.04592 |
| BC23803 | 0.08099 | 0.03240 | 0.05494 | 0.04621 | 0.04621 | 0.05214 | 0.05210 |
| BC23810 | 0.07732 | 0.04608 | 0.06525 | 0.06200 | 0.06207 | 0.06676 | 0.06688 |
| BC23895 | 0.02723 | 0.03165 | 0.03604 | 0.03479 | 0.03476 | 0.03412 | 0.03418 |
| BC23901 | 0.09061 | 0.07699 | 0.11781 | 0.10562 | 0.10568 | 0.10389 | 0.10391 |
| BC23903 | 0.21696 | 0.21969 | 0.22250 | 0.09569 | 0.09577 | 0.10791 | 0.10802 |
| BC23944 | 0.07756 | 0.06208 | 0.08115 | 0.07811 | 0.07802 | 0.07779 | 0.07773 |
| BC24044 | 0.16997 | 0.15769 | 0.18850 | 0.12738 | 0.12744 | 0.13984 | 0.13998 |
| BC24105 | 0.05442 | 0.01450 | 0.02883 | 0.04019 | 0.04022 | 0.04218 | 0.04217 |
| BC24220 | 0.14101 | 0.11591 | 0.13961 | 0.10164 | 0.10177 | 0.10150 | 0.10161 |
| BC24223 | 0.18024 | 0.15239 | 0.18809 | 0.08872 | 0.08874 | 0.09673 | 0.09675 |

### HER2ST full-refit transfer (4 patients, A1–D1)

| Arm | E1 PCC | E1 MSE | E2 Edge r | E2 β_cal | E3 PCC | E4 Mantel r |
|---|---:|---:|---:|---:|---:|---:|
| Strong_SpatialContextRidge | 0.15389 | 4.20985 | 0.13731 | 0.97917 | 0.11090 | 0.14970 |
| PaperMIST_MSE_Only | 0.15435 | 4.13389 | 0.11987 | 0.80726 | 0.11993 | 0.12282 |
| PaperMIST_MSE_PCC | 0.16050 | 3.85967 | 0.11960 | 0.83685 | 0.12007 | 0.14261 |
| PaperMIST_PlainMultinomialKL_RawLogP | 0.09580 | 3.63290 | 0.08739 | 0.81027 | 0.04501 | 0.11539 |
| PaperMIST_PlainMultinomialKL_EBCalibrated | 0.09591 | 4.09081 | 0.08686 | 0.62097 | 0.04507 | 0.11571 |
| V3_RawLogP | 0.10507 | 3.67594 | 0.10245 | 0.99095 | 0.04879 | 0.12754 |
| V3_EBCalibrated | 0.10504 | 4.22445 | 0.10103 | 0.75849 | 0.04884 | 0.12806 |

| Section | Patient | Paired spots | Seen genes | Unseen genes |
|---|---|---:|---:|---:|
| A1 | 9769 | 346 | 101 | 166 |
| B1 | 10737 | 295 | 102 | 166 |
| C1 | 5714 | 176 | 102 | 166 |
| D1 | 10426 | 306 | 102 | 165 |

| Patient | Strong_SpatialContextRidge | PaperMIST_MSE_Only | PaperMIST_MSE_PCC | PaperMIST_PlainMultinomialKL_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | V3_RawLogP | V3_EBCalibrated |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10426 | 0.10913 | 0.10146 | 0.11473 | 0.09425 | 0.09431 | 0.09705 | 0.09702 |
| 10737 | 0.18915 | 0.19928 | 0.21403 | 0.10848 | 0.10873 | 0.11738 | 0.11775 |
| 5714 | 0.22104 | 0.20914 | 0.19904 | 0.09090 | 0.09110 | 0.10257 | 0.10248 |
| 9769 | 0.09626 | 0.10751 | 0.11420 | 0.08957 | 0.08949 | 0.10328 | 0.10290 |

## STNet paired comparisons

| V3 readout | Control | Metric | Δ | Patient bootstrap 95% CI | Wins / pairs |
|---|---|---|---:|---:|---:|
| V3_EBCalibrated | Strong_SpatialContextRidge | E1 PCC | -0.03038 | [-0.05090, -0.01302] | 5/23 |
| V3_EBCalibrated | Strong_SpatialContextRidge | E1 MSE | +0.20075 | [+0.12747, +0.28040] | 3/23 |
| V3_EBCalibrated | Strong_SpatialContextRidge | E2 Edge r | -0.03332 | [-0.04803, -0.02029] | 3/23 |
| V3_EBCalibrated | Strong_SpatialContextRidge | E2 β_cal | -0.45909 | [-0.68296, -0.27874] | 5/23 |
| V3_EBCalibrated | Strong_SpatialContextRidge | E3 PCC | -0.03262 | [-0.05275, -0.01472] | 8/23 |
| V3_EBCalibrated | Strong_SpatialContextRidge | E4 Mantel r | -0.04820 | [-0.06473, -0.03247] | 1/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E1 PCC | -0.03376 | [-0.05675, -0.01441] | 4/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E1 MSE | +0.15391 | [+0.07053, +0.24732] | 4/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E2 Edge r | -0.02450 | [-0.04101, -0.00995] | 4/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E2 β_cal | -0.09736 | [-0.16376, -0.03747] | 7/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E3 PCC | -0.03865 | [-0.05907, -0.02081] | 3/23 |
| V3_EBCalibrated | PaperMIST_MSE_PCC | E4 Mantel r | -0.00921 | [-0.02566, +0.00675] | 7/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E1 PCC | +0.00358 | [+0.00161, +0.00548] | 16/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E1 MSE | -0.17025 | [-0.25036, -0.09002] | 17/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E2 Edge r | +0.00783 | [+0.00534, +0.01068] | 23/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E2 β_cal | -0.07899 | [-0.10302, -0.05721] | 1/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E3 PCC | +0.00071 | [-0.00073, +0.00211] | 15/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_RawLogP | E4 Mantel r | +0.00397 | [+0.00063, +0.00740] | 17/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E1 PCC | +0.00357 | [+0.00160, +0.00548] | 16/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E1 MSE | -0.02937 | [-0.07240, +0.00699] | 15/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E2 Edge r | +0.00784 | [+0.00548, +0.01058] | 23/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E2 β_cal | +0.02952 | [+0.01623, +0.04369] | 19/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E3 PCC | +0.00066 | [-0.00080, +0.00209] | 15/23 |
| V3_EBCalibrated | PaperMIST_PlainMultinomialKL_EBCalibrated | E4 Mantel r | +0.00388 | [+0.00058, +0.00729] | 17/23 |
| V3_EBCalibrated | V3_RawLogP | E1 PCC | +0.00002 | [-0.00002, +0.00005] | 14/23 |
| V3_EBCalibrated | V3_RawLogP | E1 MSE | -0.15093 | [-0.22481, -0.08071] | 18/23 |
| V3_EBCalibrated | V3_RawLogP | E2 Edge r | +0.00041 | [+0.00009, +0.00072] | 17/23 |
| V3_EBCalibrated | V3_RawLogP | E2 β_cal | -0.11202 | [-0.13701, -0.08934] | 1/23 |
| V3_EBCalibrated | V3_RawLogP | E3 PCC | +0.00005 | [-0.00001, +0.00010] | 15/23 |
| V3_EBCalibrated | V3_RawLogP | E4 Mantel r | +0.00007 | [+0.00000, +0.00013] | 15/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E1 PCC | -0.03040 | [-0.05089, -0.01302] | 5/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E1 MSE | +0.35168 | [+0.24596, +0.47484] | 2/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E2 Edge r | -0.03374 | [-0.04834, -0.02070] | 3/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E2 β_cal | -0.34706 | [-0.56543, -0.17200] | 11/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E3 PCC | -0.03267 | [-0.05276, -0.01475] | 8/23 |
| V3_RawLogP | Strong_SpatialContextRidge | E4 Mantel r | -0.04827 | [-0.06486, -0.03255] | 1/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E1 PCC | -0.03378 | [-0.05679, -0.01444] | 4/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E1 MSE | +0.30484 | [+0.19716, +0.44100] | 1/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E2 Edge r | -0.02492 | [-0.04139, -0.01041] | 4/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E2 β_cal | +0.01466 | [-0.04409, +0.06716] | 12/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E3 PCC | -0.03870 | [-0.05910, -0.02085] | 3/23 |
| V3_RawLogP | PaperMIST_MSE_PCC | E4 Mantel r | -0.00929 | [-0.02571, +0.00668] | 7/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E1 PCC | +0.00356 | [+0.00159, +0.00546] | 16/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E1 MSE | -0.01933 | [-0.05354, +0.00996] | 15/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E2 Edge r | +0.00742 | [+0.00508, +0.01009] | 23/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E2 β_cal | +0.03304 | [+0.01623, +0.05102] | 16/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E3 PCC | +0.00066 | [-0.00081, +0.00208] | 15/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_RawLogP | E4 Mantel r | +0.00390 | [+0.00059, +0.00730] | 17/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E1 PCC | +0.00355 | [+0.00158, +0.00546] | 16/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E1 MSE | +0.12156 | [+0.04652, +0.20308] | 5/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E2 Edge r | +0.00743 | [+0.00519, +0.00999] | 23/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E2 β_cal | +0.14155 | [+0.11078, +0.17596] | 22/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E3 PCC | +0.00061 | [-0.00088, +0.00206] | 15/23 |
| V3_RawLogP | PaperMIST_PlainMultinomialKL_EBCalibrated | E4 Mantel r | +0.00381 | [+0.00054, +0.00721] | 17/23 |

## STNet quartile comparisons

### V3_EBCalibrated vs PaperMIST_MSE_PCC

| Stratum | Δ E1 PCC | 95% CI | PCC wins / pairs | Δ E1 MSE | 95% CI | MSE wins / pairs |
|---|---:|---:|---:|---:|---:|---:|
| abundance Q1 | -0.04021 | [-0.06421, -0.01909] | 6/23 | +0.08867 | [-0.00529, +0.18386] | 7/23 |
| abundance Q2 | -0.03772 | [-0.05859, -0.01947] | 3/23 | +0.15823 | [+0.06021, +0.26193] | 6/23 |
| abundance Q3 | -0.03298 | [-0.05892, -0.01149] | 4/23 | +0.15387 | [+0.04914, +0.26715] | 5/23 |
| abundance Q4 | -0.02412 | [-0.04756, -0.00422] | 8/23 | +0.21489 | [+0.12806, +0.32387] | 1/23 |
| depth Q1 | -0.05163 | [-0.09398, -0.01614] | 2/11 | +0.11791 | [-0.03979, +0.29788] | 4/11 |
| depth Q2 | -0.03758 | [-0.07290, -0.00849] | 2/9 | +0.11484 | [+0.00946, +0.23404] | 2/9 |
| depth Q3 | -0.01932 | [-0.03942, +0.00012] | 2/9 | +0.11153 | [+0.00651, +0.21784] | 2/9 |
| depth Q4 | -0.00830 | [-0.01641, -0.00074] | 2/6 | +0.15311 | [-0.01155, +0.27640] | 1/6 |

### V3_EBCalibrated vs PaperMIST_PlainMultinomialKL_EBCalibrated

| Stratum | Δ E1 PCC | 95% CI | PCC wins / pairs | Δ E1 MSE | 95% CI | MSE wins / pairs |
|---|---:|---:|---:|---:|---:|---:|
| abundance Q1 | +0.01209 | [+0.00823, +0.01619] | 21/23 | -0.03001 | [-0.07940, +0.01320] | 17/23 |
| abundance Q2 | +0.00660 | [+0.00412, +0.00904] | 20/23 | -0.02912 | [-0.06750, +0.00824] | 15/23 |
| abundance Q3 | +0.00203 | [-0.00033, +0.00418] | 18/23 | -0.03807 | [-0.10600, +0.01879] | 14/23 |
| abundance Q4 | -0.00643 | [-0.00823, -0.00474] | 1/23 | -0.02028 | [-0.05663, +0.01416] | 14/23 |
| depth Q1 | +0.00398 | [+0.00032, +0.00738] | 8/11 | -0.01624 | [-0.05489, +0.02334] | 7/11 |
| depth Q2 | +0.00203 | [+0.00021, +0.00365] | 7/9 | -0.00983 | [-0.02852, +0.01039] | 6/9 |
| depth Q3 | +0.00280 | [-0.00096, +0.00635] | 5/9 | -0.02462 | [-0.09001, +0.03404] | 6/9 |
| depth Q4 | +0.00311 | [+0.00072, +0.00604] | 5/6 | -0.08220 | [-0.20204, -0.01134] | 5/6 |

### V3_RawLogP vs PaperMIST_PlainMultinomialKL_RawLogP

| Stratum | Δ E1 PCC | 95% CI | PCC wins / pairs | Δ E1 MSE | 95% CI | MSE wins / pairs |
|---|---:|---:|---:|---:|---:|---:|
| abundance Q1 | +0.01204 | [+0.00818, +0.01612] | 21/23 | -0.00896 | [-0.05246, +0.03030] | 14/23 |
| abundance Q2 | +0.00659 | [+0.00412, +0.00902] | 20/23 | -0.01504 | [-0.04744, +0.01596] | 14/23 |
| abundance Q3 | +0.00202 | [-0.00033, +0.00419] | 17/23 | -0.03772 | [-0.09453, +0.00889] | 16/23 |
| abundance Q4 | -0.00643 | [-0.00822, -0.00474] | 1/23 | -0.01558 | [-0.04555, +0.01218] | 14/23 |
| depth Q1 | +0.00397 | [+0.00032, +0.00736] | 8/11 | +0.00028 | [-0.03096, +0.03385] | 6/11 |
| depth Q2 | +0.00203 | [+0.00022, +0.00364] | 7/9 | -0.00908 | [-0.02710, +0.00849] | 6/9 |
| depth Q3 | +0.00281 | [-0.00096, +0.00637] | 5/9 | -0.01537 | [-0.06032, +0.02689] | 5/9 |
| depth Q4 | +0.00308 | [+0.00067, +0.00602] | 5/6 | -0.06478 | [-0.16287, -0.00507] | 5/6 |

## Gate checks

| Check | Result |
|---|---|
| e1 minimum gain | FAIL |
| e1 patient wins | FAIL |
| e1 positive ci against each control | FAIL |
| e2 no degradation | FAIL |
| mse no more than one percent worse | FAIL |

Relative MSE change versus strongest E1 control was **+7.15%**.

The JSON includes fold assignments, selected checkpoints, training panels, slide-level count distributions and per-gene E1 scores ordered by each fold’s seen panel.
