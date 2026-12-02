# Stage 1 Real Data Audit & Strong Baseline Error Anatomy

**Run status** complete  
**STNet library mode** native  
**Runtime before report generation** 845.782 s


## Real data and shared specimens

| Cohort | Donors | Slides | RNA spots | Native genes per slide | Union / common | Library min / median / max | Zeros | ≥10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STNet | 23 | 67 | 30,187 | 16,744–19,729 | 26,917 / 11,790 | 1 / 3,440 / 31,588 | 89.19% | 0.251% |
| HER2ST | 8 | 8 | 3,481 | 14,861–15,701 | 17,837 / 12,689 | 1 / 2,673 / 35,768 | 88.26% | 0.222% |

STNet variance shares for top 1% and 5% of genes are **88.84%** and **94.76%**. STNet IDs are Ensembl-style and HER2ST uses gene symbols and symbol-like identifiers.

STNet library min / median / max (fold-range) across patient mean library 2,137.6 / 3,759.6 / 8,775.9 (4.11×), patient median library 1,150.0 / 3,255.0 / 8,253.0 (7.18×), slide mean library 1,800.2 / 3,656.5 / 9,154.2 (5.09×).

Count/embedding spot-ID and coordinate checks passed. Every STNet embedding XY matches its source coordinate by spot ID. HER2ST's four shared images agree with STNet pixel coordinates to 0.15 pixels; B1 matches its selection TSV.

| HER2ST | RNA / H&E spots | Library min / median / max | Native genes | Image | Identical STNet image | STNet cache |
|---|---:|---:|---:|---|---|---|
| A1 | 346 / 348 | 4 / 4,291 / 14,714 | 15,045 | 9769_C1_HE_small.jpg | — | — |
| B1 | 295 / 295 | 1 / 1,367 / 27,060 | 15,109 | BT10737_C1_HE.jpg | — | — |
| C1 | 176 / 177 | 1 / 7,675 / 35,768 | 15,557 | 5714_HE_BT_C1.jpg | — | — |
| D1 | 306 / 309 | 740 / 6,798 / 29,690 | 15,661 | 10426_HE_BT_C1.jpg | — | — |
| E1 | 587 / 587 | 408 / 1,962 / 7,105 | 15,701 | HE_BT23567_D2.jpg | HE_BT23567_D2.jpg | True |
| F1 | 691 / 691 | 604 / 3,391 / 8,822 | 14,861 | HE_BT23810_D2.jpg | HE_BT23810_D2.jpg | True |
| G2 | 467 / 467 | 350 / 1,827 / 12,226 | 15,258 | HE_BT23903_C2a.jpg | HE_BT23903_C2.jpg | False |
| H1 | 613 / 613 | 163 / 1,299 / 8,124 | 15,029 | HE_BT24044_D2.jpg | HE_BT24044_D2.jpg | True |

The disjoint subset comprises A1, B1, C1 and D1 by local donor code and image inventory. E1, F1, G2 and H1 share a raw STNet donor and image. G2 is absent from the modeled STNet section set.

| STNet donor | Sections with spot counts | RNA spots | Library min / median / max | Serial-slide median fold-range |
|---|---|---:|---:|---:|
| BC23209 | C1 (294), C2 (318), D1 (331) | 943 | 1 / 3,438 / 18,210 | 2.64× |
| BC23268 | C1 (435), C2 (498), D1 (492) | 1425 | 203 / 2,392 / 10,367 | 1.07× |
| BC23269 | C1 (434), C2 (435), D1 (433) | 1302 | 616 / 3,524 / 16,174 | 1.27× |
| BC23270 | D2 (284), E1 (283), E2 (284) | 851 | 1 / 3,796 / 26,352 | 1.29× |
| BC23272 | D2 (565), E1 (578), E2 (548) | 1691 | 312 / 1,898 / 11,708 | 1.07× |
| BC23277 | D2 (506), E1 (513), E2 (566) | 1585 | 1 / 3,758 / 13,818 | 1.40× |
| BC23287 | C1 (256), C2 (334), D1 (357) | 947 | 75 / 1,150 / 12,418 | 1.58× |
| BC23288 | D2 (464), E1 (480), E2 (478) | 1422 | 1 / 2,708 / 12,733 | 1.15× |
| BC23377 | C1 (597), C2 (687), D1 (601) | 1885 | 1 / 2,949 / 16,026 | 1.03× |
| BC23450 | D2 (316), E1 (301), E2 (318) | 935 | 777 / 5,213 / 20,869 | 1.22× |
| BC23506 | C1 (489), C2 (502), D1 (482) | 1473 | 1 / 8,253 / 31,588 | 1.19× |
| BC23508 | D2 (478), E1 (473), E2 (504) | 1455 | 1 / 4,809 / 23,835 | 1.28× |
| BC23567 | D2 (587), E1 (572), E2 (570) | 1729 | 384 / 2,887 / 12,558 | 1.78× |
| BC23803 | D2 (402), E1 (340), E2 (421) | 1163 | 2 / 5,819 / 27,164 | 1.38× |
| BC23810 | D2 (691), E1 (695), E2 (713) | 2099 | 1 / 4,641 / 14,608 | 1.05× |
| BC23895 | C1 (498), C2 (454), D1 (518) | 1470 | 1 / 5,102 / 26,025 | 1.34× |
| BC23901 | C2 (292), D1 (297) | 589 | 1 / 2,316 / 22,455 | 1.43× |
| BC23903 | C1 (441), D1 (464) | 905 | 1 / 1,919 / 14,188 | 1.10× |
| BC23944 | D2 (414), E1 (423), E2 (403) | 1240 | 1 / 4,706 / 27,529 | 1.51× |
| BC24044 | D2 (614), E1 (603), E2 (511) | 1728 | 1 / 1,574 / 14,227 | 1.37× |
| BC24105 | C1 (325), C2 (297), D1 (338) | 960 | 1 / 3,074 / 11,855 | 1.27× |
| BC24220 | D2 (432), E1 (428), E2 (437) | 1297 | 1 / 3,204 / 16,084 | 1.36× |
| BC24223 | D2 (368), E1 (362), E2 (363) | 1093 | 1 / 3,255 / 15,007 | 1.22× |

## STNet held-out baseline metrics

Panel mean pairwise Jaccard top250_mean 0.906, top250_hvg 0.772.

| Panel / target | Model | Subset | MSE | Mean-bias MSE | Spatial MSE | Within r | Pooled gene r | Within R² | Overall R² |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| top250_mean/raw | ConstantMean | all | 147.07 | 102.15 | 44.921 | — | -0.22519 | -2.4135e-17 | -0.058612 |
| top250_mean/raw | SpotRidge | all | 157.11 | 106.5 | 50.611 | 0.13186 | 0.097338 | -0.26868 | -0.26213 |
| top250_mean/raw | SpatialContextRidge | all | 178.93 | 133.55 | 45.378 | 0.1714 | 0.11749 | -0.038018 | -0.64886 |
| top250_mean/raw | SpotMLP | all | 165.21 | 101.92 | 63.293 | 0.090753 | 0.080878 | -0.80774 | -0.42584 |
| top250_mean/raw | SpatialContextMLP | all | 162.35 | 111.02 | 51.327 | 0.12368 | 0.12568 | -0.22998 | -0.28113 |
| top250_mean/log1p_raw | ConstantMean | all | 0.73971 | 0.33972 | 0.39998 | — | -0.21461 | -9.6541e-18 | -0.035017 |
| top250_mean/log1p_raw | SpotRidge | all | 0.7087 | 0.31443 | 0.39427 | 0.15726 | 0.16057 | 0.0060956 | 4.1293e-05 |
| top250_mean/log1p_raw | SpatialContextRidge | all | 0.76535 | 0.38769 | 0.37766 | 0.19971 | 0.16587 | 0.048419 | -0.079446 |
| top250_mean/log1p_raw | SpotMLP | all | 0.77838 | 0.32677 | 0.45161 | 0.13333 | 0.15768 | -0.14285 | -0.10897 |
| top250_mean/log1p_raw | SpatialContextMLP | all | 0.81684 | 0.42269 | 0.39415 | 0.18144 | 0.18635 | 0.003971 | -0.1737 |
| top250_mean/log1p_cpm | ConstantMean | all | 1.1747 | 0.4428 | 0.73191 | — | -0.1983 | -1.4481e-17 | -0.036854 |
| top250_mean/log1p_cpm | SpotRidge | all | 1.1584 | 0.42237 | 0.73602 | 0.091378 | 0.078627 | -0.015186 | -0.029122 |
| top250_mean/log1p_cpm | SpatialContextRidge | all | 1.2342 | 0.51758 | 0.71663 | 0.13056 | 0.089518 | 0.015936 | -0.10308 |
| top250_mean/log1p_cpm | SpotMLP | all | 1.2269 | 0.42732 | 0.79959 | 0.082267 | 0.10006 | -0.11987 | -0.10125 |
| top250_mean/log1p_cpm | SpatialContextMLP | all | 1.2798 | 0.54292 | 0.7369 | 0.11537 | 0.11696 | -0.017864 | -0.15071 |
| top250_hvg/raw | ConstantMean | all | 72.122 | 46.931 | 25.191 | — | -0.19119 | 1.9308e-17 | -0.16134 |
| top250_hvg/raw | SpotRidge | all | 81.399 | 50.909 | 30.491 | 0.13033 | 0.11771 | -0.45334 | -0.47329 |
| top250_hvg/raw | SpatialContextRidge | all | 99.807 | 73.858 | 25.949 | 0.16145 | 0.13877 | -0.091633 | -1.005 |
| top250_hvg/raw | SpotMLP | all | 91.201 | 47.464 | 43.737 | 0.084587 | 0.10725 | -1.2661 | -0.73003 |
| top250_hvg/raw | SpatialContextMLP | all | 82.021 | 51.679 | 30.342 | 0.11081 | 0.13475 | -0.30743 | -0.31652 |
| top250_hvg/log1p_raw | ConstantMean | all | 0.66638 | 0.30166 | 0.36472 | — | -0.18633 | -4.8271e-18 | -0.041202 |
| top250_hvg/log1p_raw | SpotRidge | all | 0.636 | 0.27527 | 0.36073 | 0.15279 | 0.16701 | 0.0050039 | 0.0033364 |
| top250_hvg/log1p_raw | SpatialContextRidge | all | 0.67862 | 0.33267 | 0.34595 | 0.18892 | 0.1823 | 0.046425 | -0.064729 |
| top250_hvg/log1p_raw | SpotMLP | all | 0.693 | 0.27594 | 0.41706 | 0.12458 | 0.16837 | -0.15333 | -0.089425 |
| top250_hvg/log1p_raw | SpatialContextMLP | all | 0.70896 | 0.34726 | 0.3617 | 0.17263 | 0.19708 | 0.0010782 | -0.12323 |
| top250_hvg/log1p_cpm | ConstantMean | all | 1.225 | 0.46645 | 0.7586 | — | -0.17449 | -9.6541e-18 | -0.039528 |
| top250_hvg/log1p_cpm | SpotRidge | all | 1.2021 | 0.43866 | 0.76348 | 0.090377 | 0.093266 | -0.015519 | -0.024389 |
| top250_hvg/log1p_cpm | SpatialContextRidge | all | 1.2744 | 0.53243 | 0.74198 | 0.12226 | 0.11103 | 0.016705 | -0.090382 |
| top250_hvg/log1p_cpm | SpotMLP | all | 1.2719 | 0.44402 | 0.82792 | 0.082259 | 0.10946 | -0.11419 | -0.089594 |
| top250_hvg/log1p_cpm | SpatialContextMLP | all | 1.3133 | 0.54995 | 0.76334 | 0.10964 | 0.13678 | -0.016303 | -0.12677 |

## HER2ST held-out baseline metrics

Panel mean pairwise Jaccard top250_mean 0.886, top250_hvg 0.809.

| Panel / target | Model | Subset | MSE | Mean-bias MSE | Spatial MSE | Within r | Pooled gene r | Within R² | Overall R² |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| top250_mean/raw | ConstantMean | all | 134.71 | 66.175 | 68.54 | — | -0.47576 | 2.7756e-17 | -0.12713 |
| top250_mean/raw | ConstantMean | stnet_disjoint | 203.04 | 101.36 | 101.67 | — | -0.39015 | -5.5511e-17 | -0.21186 |
| top250_mean/raw | ConstantMean | stnet_overlap | 66.392 | 30.986 | 35.406 | — | -0.37983 | 5.5511e-17 | -0.21469 |
| top250_mean/raw | SpotRidge | all | 132.57 | 68.554 | 64.019 | 0.27396 | 0.21646 | 0.016543 | -0.1105 |
| top250_mean/raw | SpotRidge | stnet_disjoint | 201.74 | 109.09 | 92.653 | 0.38219 | 0.20143 | 0.035782 | -0.24812 |
| top250_mean/raw | SpotRidge | stnet_overlap | 63.406 | 28.021 | 35.385 | 0.16574 | 0.048766 | -0.0026961 | -0.14996 |
| top250_mean/raw | SpatialContextRidge | all | 158.06 | 94.425 | 63.636 | 0.29749 | 0.19165 | 0.001829 | -0.4049 |
| top250_mean/raw | SpatialContextRidge | stnet_disjoint | 239.32 | 148.89 | 90.433 | 0.43037 | 0.20382 | 0.038203 | -0.62592 |
| top250_mean/raw | SpatialContextRidge | stnet_overlap | 76.798 | 39.958 | 36.84 | 0.1646 | -0.0067427 | -0.034545 | -0.41368 |
| top250_mean/log1p_cpm | ConstantMean | all | 1.4256 | 0.56232 | 0.86329 | — | -0.42356 | -2.7756e-17 | -0.11498 |
| top250_mean/log1p_cpm | ConstantMean | stnet_disjoint | 1.353 | 0.61679 | 0.73618 | — | -0.39997 | 5.5511e-17 | -0.32045 |
| top250_mean/log1p_cpm | ConstantMean | stnet_overlap | 1.4983 | 0.50786 | 0.9904 | — | -0.37419 | 2.7756e-17 | -0.17858 |
| top250_mean/log1p_cpm | SpotRidge | all | 1.3401 | 0.47808 | 0.86199 | 0.12388 | 0.046395 | -0.0033526 | -0.051774 |
| top250_mean/log1p_cpm | SpotRidge | stnet_disjoint | 1.1968 | 0.46702 | 0.72978 | 0.13947 | 0.099821 | 0.0021881 | -0.15475 |
| top250_mean/log1p_cpm | SpotRidge | stnet_overlap | 1.4833 | 0.48914 | 0.9942 | 0.10829 | -0.04365 | -0.0088932 | -0.1786 |
| top250_mean/log1p_cpm | SpatialContextRidge | all | 1.3991 | 0.55587 | 0.84321 | 0.14624 | 0.070343 | 0.020658 | -0.10341 |
| top250_mean/log1p_cpm | SpatialContextRidge | stnet_disjoint | 1.2392 | 0.52729 | 0.71192 | 0.16193 | 0.12428 | 0.030446 | -0.1874 |
| top250_mean/log1p_cpm | SpatialContextRidge | stnet_overlap | 1.5589 | 0.58445 | 0.9745 | 0.13055 | -0.030752 | 0.01087 | -0.25202 |
| top250_hvg/raw | ConstantMean | all | 119.29 | 61.389 | 57.903 | — | -0.43361 | 2.7756e-17 | -0.13188 |
| top250_hvg/raw | ConstantMean | stnet_disjoint | 179.31 | 94.959 | 84.356 | — | -0.37282 | 0 | -0.23921 |
| top250_hvg/raw | ConstantMean | stnet_overlap | 59.268 | 27.818 | 31.451 | — | -0.32466 | -5.5511e-17 | -0.20868 |
| top250_hvg/raw | SpotRidge | all | 118.99 | 63.852 | 55.134 | 0.25134 | 0.18227 | 0.0018143 | -0.12408 |
| top250_hvg/raw | SpotRidge | stnet_disjoint | 182.58 | 103.77 | 78.809 | 0.3487 | 0.17081 | 0.014522 | -0.29444 |
| top250_hvg/raw | SpotRidge | stnet_overlap | 55.389 | 23.931 | 31.458 | 0.15397 | 0.056121 | -0.010893 | -0.14218 |
| top250_hvg/raw | SpatialContextRidge | all | 141.51 | 86.555 | 54.955 | 0.27457 | 0.16821 | -0.0033424 | -0.41076 |
| top250_hvg/raw | SpatialContextRidge | stnet_disjoint | 218.94 | 141.18 | 77.765 | 0.39483 | 0.17747 | 0.013342 | -0.71001 |
| top250_hvg/raw | SpatialContextRidge | stnet_overlap | 64.078 | 31.934 | 32.144 | 0.15431 | 0.020684 | -0.020026 | -0.36033 |
| top250_hvg/log1p_cpm | ConstantMean | all | 1.4258 | 0.56572 | 0.86007 | — | -0.38995 | 1.3878e-17 | -0.11496 |
| top250_hvg/log1p_cpm | ConstantMean | stnet_disjoint | 1.3363 | 0.61829 | 0.718 | — | -0.39666 | 0 | -0.32188 |
| top250_hvg/log1p_cpm | ConstantMean | stnet_overlap | 1.5153 | 0.51314 | 1.0021 | — | -0.33294 | -5.5511e-17 | -0.18863 |
| top250_hvg/log1p_cpm | SpotRidge | all | 1.3453 | 0.48351 | 0.86184 | 0.12006 | 0.042682 | -0.0059529 | -0.054076 |
| top250_hvg/log1p_cpm | SpotRidge | stnet_disjoint | 1.1906 | 0.47658 | 0.71404 | 0.13514 | 0.079093 | -0.00014935 | -0.16384 |
| top250_hvg/log1p_cpm | SpotRidge | stnet_overlap | 1.5001 | 0.49044 | 1.0096 | 0.10499 | -0.027267 | -0.011757 | -0.18701 |
| top250_hvg/log1p_cpm | SpatialContextRidge | all | 1.4081 | 0.56715 | 0.84098 | 0.14378 | 0.062509 | 0.02011 | -0.10728 |
| top250_hvg/log1p_cpm | SpatialContextRidge | stnet_disjoint | 1.2367 | 0.54227 | 0.69442 | 0.1611 | 0.10522 | 0.030333 | -0.19946 |
| top250_hvg/log1p_cpm | SpatialContextRidge | stnet_overlap | 1.5796 | 0.59203 | 0.98753 | 0.12645 | -0.014889 | 0.0098874 | -0.26222 |

## STNet patient failures for top250_mean/log1p_cpm, SpatialContextRidge

| Rank group | Patient | Slides | Mean library | Mean-bias MSE | Spatial MSE | Within r |
|---|---|---:|---:|---:|---:|---:|
| hardest | BC23287 | 3 | 2259.6 | 0.983 | 1.4973 | 0.17466 |
| hardest | BC23288 | 3 | 2958.1 | 0.78873 | 0.79828 | 0.088307 |
| hardest | BC24044 | 3 | 2160.2 | 0.40024 | 1.1252 | 0.18995 |
| hardest | BC23903 | 2 | 2576.5 | 0.35278 | 1.1394 | 0.19794 |
| hardest | BC23901 | 2 | 3265.6 | 0.39538 | 1.0389 | 0.11545 |
| easiest | BC23450 | 3 | 5804.8 | 0.32309 | 0.44824 | 0.07563 |
| easiest | BC23508 | 3 | 5267.4 | 0.41748 | 0.46426 | 0.20815 |
| easiest | BC23944 | 3 | 5531.9 | 0.49008 | 0.41871 | 0.11161 |
| easiest | BC23277 | 3 | 4144.7 | 0.36298 | 0.5703 | 0.14174 |
| easiest | BC23506 | 3 | 8775.9 | 0.69504 | 0.25386 | 0.13164 |

The largest absolute per-gene MSE decomposition residual was 1.24e-10, with tolerance 1e-6.

## STNet library probe

| Model | Within r | Within R² | Slide-mean r | Slide-mean R² |
|---|---:|---:|---:|---:|
| SpotRidge | 0.31003 | 0.093674 | 0.60827 | 0.33464 |
| SpatialContextRidge | 0.33252 | 0.12258 | 0.50777 | 0.19604 |

## STNet Moran's I diagnostic

| Panel | Model | High Moran r ≤0.2 / defined | Highest Moran gap examples | Highest between-patient variance |
|---|---|---:|---|---|
| top250_mean/log1p_cpm | ConstantMean | 0 / 0 | — | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_mean/log1p_cpm | SpotRidge | 44 / 67 | ENSG00000166710 (0.198, r=0.153), ENSG00000111341 (0.182, r=0.030), ENSG00000167996 (0.181, r=0.009), ENSG00000111640 (0.179, r=0.055), ENSG00000167995 (0.174, r=0.104) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_mean/log1p_cpm | SpatialContextRidge | 30 / 67 | ENSG00000166710 (0.198, r=0.156), ENSG00000111341 (0.182, r=0.003), ENSG00000167996 (0.181, r=0.050), ENSG00000111640 (0.179, r=0.194), ENSG00000167995 (0.174, r=0.138) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_mean/log1p_cpm | SpotMLP | 49 / 67 | ENSG00000166710 (0.198, r=0.136), ENSG00000108107 (0.192, r=0.194), ENSG00000111341 (0.182, r=0.019), ENSG00000167996 (0.181, r=0.019), ENSG00000111640 (0.179, r=0.112) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_mean/log1p_cpm | SpatialContextMLP | 34 / 67 | ENSG00000166710 (0.198, r=0.155), ENSG00000111341 (0.182, r=0.015), ENSG00000167996 (0.181, r=0.054), ENSG00000111640 (0.179, r=0.175), ENSG00000167995 (0.174, r=0.135) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_hvg/log1p_cpm | ConstantMean | 0 / 0 | — | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_hvg/log1p_cpm | SpotRidge | 49 / 76 | ENSG00000166710 (0.198, r=0.153), ENSG00000111341 (0.182, r=0.030), ENSG00000167996 (0.181, r=0.009), ENSG00000167995 (0.174, r=0.104), ENSG00000117984 (0.161, r=0.191) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_hvg/log1p_cpm | SpatialContextRidge | 37 / 76 | ENSG00000166710 (0.198, r=0.156), ENSG00000111341 (0.182, r=0.003), ENSG00000167996 (0.181, r=0.050), ENSG00000167995 (0.174, r=0.138), ENSG00000251562 (0.152, r=0.140) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_hvg/log1p_cpm | SpotMLP | 54 / 76 | ENSG00000166710 (0.198, r=0.139), ENSG00000111341 (0.182, r=0.029), ENSG00000167996 (0.181, r=0.042), ENSG00000167995 (0.174, r=0.064), ENSG00000117984 (0.161, r=0.185) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |
| top250_hvg/log1p_cpm | SpatialContextMLP | 41 / 76 | ENSG00000166710 (0.198, r=0.151), ENSG00000111341 (0.182, r=0.018), ENSG00000167996 (0.181, r=0.063), ENSG00000167995 (0.174, r=0.096), ENSG00000251562 (0.152, r=0.134) | ENSG00000160180 (3.209), ENSG00000254709 (2.495), ENSG00000163220 (2.296), ENSG00000185499 (1.925), ENSG00000141736 (1.735) |

The JSON contains slide and patient metrics, five hardest and easiest patients per condition, per-gene PCC and MSE, PCC medians and threshold fractions, panel memberships, identities and Moran × expression quartile cells. Per-gene arrays are [within r, pooled r, macro MSE, scored slides, patients with defined within r].

## Assumptions & Choices

| Choice | Operational definition |
|---|---|
| Source and units | Use manifest-pinned caches and verify identifiers, coordinate integrity and payload hashes. Use patient_id for STNet and the HER2ST image donor code for section-level CV. HER2ST overlap is local-code matching corroborated by byte-identical images. A1/B1/C1/D1 have no matching STNet image or code. |
| Spot support | Use every STNet count-cache row and every HER2ST count row. Retain the six HER2ST H&E-only spots in spatial context and omit them from RNA supervision and scoring. Join HER2ST by exact spot ID. |
| Coordinates | Use stored pixel XY for Euclidean neighbors. Verify finite unique coordinates, grid-to-ID equality and image bounds. Compare STNet XY against source CSV at 1e-6 and B1 XY exactly against selection TSV. Compare matched HER2ST sections against STNet pixel coordinates by ID and report residual offsets. Local A1/C1/D1 selection tables are unavailable for independent pixel-level checks. |
| Gene IDs and eligibility | Use exact unversioned IDs as stored for STNet and exact symbol-like strings for HER2ST, including dotted names. Align inside each cohort only. Eligible genes have columns in every actual training slide. Leave absent held-out gene-slide cells unscored and report their IDs. Break ranking ties by gene ID; apply no additional expression/prevalence filters. |
| Panels and targets | Rank pooled training spots by mean raw counts or population variance of log1p(10000 × count / library). Recompute panels in each inner training fold and outer training fold. Keep raw and log1p raw targets unnormalized. HER2ST libraries sum all native TSV columns. Zero libraries map to zero log1p CPM using a denominator of one. |
| Library audit | Library distributions use native full-slide counts. Report spot-weighted patient distributions and ranges across patient or serial-slide means and medians. Native entries define zero and count ≥10 fractions. Heavy-tail shares use population variance with ceil rounding for the top 1% and 5%, with observed-only, union zero-fill and common-gene summaries. |
| STNet CPM and probe | The run records the denominator mode. Native uses all observed slide columns. Anchor intersects each slide with the exact BC23209_C1 header. Common uses the all-slide gene intersection. The same chosen denominator applies to CPM, log1p library targets and HVG selection. |
| Splits and scaling | Shuffle sorted unique donors with NumPy default_rng(42) and split into five near-equal donor folds. Use one held-out HER2ST section per fold. Ridge uses three nested patient folds with seed 42 + outer fold index. Use training-only feature mean and population SD, with SD ≤1e-8 divided by one. |
| Spatial context | Use whole-slide H&E for contextual features. Compute Euclidean k=6 and k=18 nearest neighbors without a radius, with no self-neighbors and ties resolved by frozen row order. Use the specified Ridge and MLP feature concatenations. |
| Ridge objective | Minimize mean squared spot error with L2 multiplier α = 0.001, 0.01, 0.1, 1 or 10 in standardized feature space and an unpenalized intercept. Minimize patient-balanced inner validation MSE for each panel and scale, with smaller α winning ties. Fit jointly with independent response columns and retain float32 predictions without clipping. |
| Ridge implementation | Use float64 Gram and spectral products, with a single CPU symmetric eigendecomposition per design and CUDA products when available. Use the smaller primal or dual Gram and reuse its eigenbasis for every penalty. Use eight OpenBLAS and OMP threads and accumulate masked validation squared errors in float64. |
| MLP objective and training | Two hidden affine layers at width 512 with LayerNorm, GELU, a hidden skip connection, residual-path dropout 0.15 and a linear output. AdamW at lr 0.001, weight decay 0.01, batch 512, up to 60 epochs, patience 8. Center training targets per gene and divide by a single training RMS per task. Select the epoch on the first three-way inner donor split by patient-balanced validation MSE, then refit on all outer training spots. Seed 42 + 100 × outer fold + task index, deterministic CUDA float32 and unclipped outputs. |
| MSE and R² | Compute float64 means and error decomposition on each held-out slide. Aggregate slide numerators and denominators by spot × scored-gene support within patient, then average patients equally. Within R² uses centered residual SSE and within-slide TSS. Overall R² uses uncentered SSE and held-out gene TSS around the pooled truth mean of the reported subset. |
| Pearson r | Omit undefined correlations when truth or prediction variance is zero. Within-slide PCC averages slides within patient per gene and then averages genes and patients. Percentages use only genes with defined correlation. Pooled gene r weights spots and combines out-of-fold evaluated occurrences per gene. ConstantMean can vary across folds and have a pooled r. |
| Moran and gene strata | Use directed 6-NN weights on log1p CPM. Average slides within patient and then patients, with ≥5 patients with defined Moran's I for diagnostic stratification. Rank quartiles by Moran's I or mean log1p CPM with gene-ID tie-breaks. Report Q4 Moran genes with within r ≤0.2 per model. Between-patient variance is the population variance of spot-weighted patient CPM-log means across evaluated patients. |
| Failure rank and depth probe | Rank patients by total MSE within each panel, scale and model, using patient ID for ties. The library probe reports patient-macro within-slide r and R² and unweighted across-slide correlations and R² between slide mean log1p libraries. HER2ST subsets summarize the same eight LOSO refits. |
