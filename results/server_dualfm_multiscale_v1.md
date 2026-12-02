# AutoDL dual foundation model × multi-scale study

Status **complete**. STNet folds with results **5/5**.

## Feature extraction

| Cohort | Patients | Slides | Spots |
| --- | ---: | ---: | ---: |
| STNet | 23 | 67 | 30,187 |
| HER2ST | 4 | 4 | 1,129 |
| P08 | 8 | 8 | 38,346 |
| Meylan | 4 | 4 | 10,531 |

41.30 GiB of full-width features. 101.3 spots/s during slide extraction. 11,700 MiB peak PyTorch reserved GPU memory.

GPU utilization median 100% and peak 100% across 59 telemetry samples.

## Benchmark runtime

4.1 min in the current run on NVIDIA RTX PRO 6000 Blackwell Server Edition, peak 90,866 MiB reserved.

S3/S4 took 1.9 min, peak 89,124 MiB reserved.

S5 took 2.8 min, peak 2,056 MiB reserved.

## Arms

| Arm | Status |
| --- | --- |
| `S0_SingleFM_Midnight_Ridge` | measured |
| `S1_DualFM_MultiScale_Ridge` | measured |
| `S2_PaperMIST_MSE_PCC` | measured |
| `S3_Bilateral_UStat` | measured |
| `S4_TabPFN_InContext_Slope_BoundaryFix` | measured |
| `S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner` | measured |

## STNet patient-macro scores

23 patients, 30,187 scored spots from 30,187 predictions. Per-slide gene diagnostics and assay-panel coverage are in the JSON.

| Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0_SingleFM_Midnight_Ridge | 0.16538 | 0.11808 | 1.05353 | 0.25106 | 0.80246 | 0.03798 | 0.08970 | 0.14296 |
| S1_DualFM_MultiScale_Ridge | 0.17739 | 0.12670 | 1.04834 | 0.24954 | 0.79879 | 0.04204 | 0.09292 | 0.15528 |
| S2_PaperMIST_MSE_PCC | 0.14897 | 0.10126 | 1.07579 | 0.25427 | 0.82152 | 0.04394 | 0.07613 | 0.14100 |
| S3_Bilateral_UStat | 0.17710 | 0.13038 | 1.10949 | 0.31091 | 0.79857 | 0.03691 | 0.09481 | 0.13103 |
| S4_TabPFN_InContext_Slope_BoundaryFix | 0.17733 | 0.13014 | 1.11021 | 0.31176 | 0.79845 | 0.03722 | 0.09481 | 0.13269 |
| S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.17509 | 0.12649 | 1.12798 | 0.32821 | 0.79977 | 0.03618 | 0.09356 | 0.13344 |

### STNet individual patients

| Patient | Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BC23209 | S0_SingleFM_Midnight_Ridge | 0.22667 | 0.13190 | 1.07078 | 0.33736 | 0.73342 | 0.04790 | 0.09323 | 0.25027 |
| BC23209 | S1_DualFM_MultiScale_Ridge | 0.23222 | 0.13646 | 1.06265 | 0.33108 | 0.73158 | 0.04938 | 0.10223 | 0.26577 |
| BC23209 | S2_PaperMIST_MSE_PCC | 0.16893 | 0.09910 | 1.11237 | 0.36325 | 0.74912 | 0.04272 | 0.08073 | 0.14903 |
| BC23209 | S3_Bilateral_UStat | 0.22197 | 0.13764 | 1.01275 | 0.27938 | 0.73337 | 0.04341 | 0.10124 | 0.33199 |
| BC23209 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.22600 | 0.13424 | 1.01785 | 0.28477 | 0.73308 | 0.04407 | 0.10124 | 0.33042 |
| BC23209 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.22682 | 0.13621 | 1.08196 | 0.34864 | 0.73332 | 0.04294 | 0.10025 | 0.32073 |
| BC23268 | S0_SingleFM_Midnight_Ridge | 0.20815 | 0.18241 | 1.22282 | 0.12076 | 1.10206 | 0.02820 | 0.14986 | 0.22103 |
| BC23268 | S1_DualFM_MultiScale_Ridge | 0.21545 | 0.18239 | 1.20449 | 0.11555 | 1.08894 | 0.03776 | 0.14297 | 0.21960 |
| BC23268 | S2_PaperMIST_MSE_PCC | 0.17068 | 0.13989 | 1.23567 | 0.12769 | 1.10798 | 0.04072 | 0.10224 | 0.18666 |
| BC23268 | S3_Bilateral_UStat | 0.22197 | 0.18875 | 1.19446 | 0.10422 | 1.09024 | 0.03219 | 0.14665 | 0.23042 |
| BC23268 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.22196 | 0.18835 | 1.19501 | 0.10498 | 1.09003 | 0.03239 | 0.14665 | 0.23034 |
| BC23268 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.20989 | 0.17688 | 1.22816 | 0.13346 | 1.09470 | 0.02997 | 0.13865 | 0.21150 |
| BC23269 | S0_SingleFM_Midnight_Ridge | 0.15080 | 0.10457 | 0.89062 | 0.14023 | 0.75040 | 0.04338 | 0.07494 | 0.09645 |
| BC23269 | S1_DualFM_MultiScale_Ridge | 0.15880 | 0.10985 | 0.89325 | 0.14273 | 0.75052 | 0.04414 | 0.07774 | 0.09140 |
| BC23269 | S2_PaperMIST_MSE_PCC | 0.14919 | 0.10180 | 0.92120 | 0.13949 | 0.78171 | 0.04978 | 0.07183 | 0.09507 |
| BC23269 | S3_Bilateral_UStat | 0.16010 | 0.11278 | 0.91546 | 0.16660 | 0.74886 | 0.04133 | 0.07997 | 0.06092 |
| BC23269 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.15933 | 0.11125 | 0.91721 | 0.16774 | 0.74947 | 0.04141 | 0.07997 | 0.05970 |
| BC23269 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.15630 | 0.10569 | 0.92106 | 0.17184 | 0.74921 | 0.03987 | 0.07997 | 0.04994 |
| BC23270 | S0_SingleFM_Midnight_Ridge | 0.08469 | 0.07206 | 0.98958 | 0.24117 | 0.74842 | 0.03123 | 0.04285 | 0.00222 |
| BC23270 | S1_DualFM_MultiScale_Ridge | 0.09518 | 0.08861 | 0.97831 | 0.23247 | 0.74584 | 0.03210 | 0.04622 | 0.02692 |
| BC23270 | S2_PaperMIST_MSE_PCC | 0.09386 | 0.07907 | 1.00850 | 0.25294 | 0.75556 | 0.03664 | 0.04761 | 0.05144 |
| BC23270 | S3_Bilateral_UStat | 0.10551 | 0.10352 | 1.09684 | 0.35365 | 0.74320 | 0.02790 | 0.05400 | -0.01184 |
| BC23270 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.10343 | 0.10144 | 1.09710 | 0.35380 | 0.74330 | 0.02818 | 0.05400 | -0.00767 |
| BC23270 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.10422 | 0.09297 | 1.09849 | 0.35411 | 0.74438 | 0.02799 | 0.04803 | -0.00857 |
| BC23272 | S0_SingleFM_Midnight_Ridge | 0.14058 | 0.10678 | 1.31246 | 0.14798 | 1.16448 | 0.03201 | 0.08901 | 0.11040 |
| BC23272 | S1_DualFM_MultiScale_Ridge | 0.15100 | 0.11578 | 1.30968 | 0.14717 | 1.16251 | 0.03309 | 0.09294 | 0.12584 |
| BC23272 | S2_PaperMIST_MSE_PCC | 0.12485 | 0.09286 | 1.34945 | 0.14642 | 1.20303 | 0.03535 | 0.07447 | 0.12467 |
| BC23272 | S3_Bilateral_UStat | 0.14729 | 0.11652 | 1.33534 | 0.17256 | 1.16278 | 0.02937 | 0.09233 | 0.13019 |
| BC23272 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.14817 | 0.11742 | 1.33519 | 0.17219 | 1.16300 | 0.02974 | 0.09233 | 0.13390 |
| BC23272 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14302 | 0.11257 | 1.39030 | 0.22732 | 1.16299 | 0.02751 | 0.08917 | 0.13777 |
| BC23277 | S0_SingleFM_Midnight_Ridge | 0.14327 | 0.10652 | 0.88187 | 0.20327 | 0.67860 | 0.03157 | 0.06937 | 0.18110 |
| BC23277 | S1_DualFM_MultiScale_Ridge | 0.15937 | 0.11872 | 0.88767 | 0.21013 | 0.67755 | 0.03299 | 0.07181 | 0.17100 |
| BC23277 | S2_PaperMIST_MSE_PCC | 0.11235 | 0.07041 | 0.92240 | 0.21629 | 0.70611 | 0.02903 | 0.04853 | 0.14283 |
| BC23277 | S3_Bilateral_UStat | 0.15732 | 0.12052 | 0.99969 | 0.32141 | 0.67828 | 0.03095 | 0.07383 | 0.09831 |
| BC23277 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.16075 | 0.12322 | 1.00685 | 0.32895 | 0.67790 | 0.03124 | 0.07383 | 0.10254 |
| BC23277 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.16226 | 0.12397 | 1.02113 | 0.34381 | 0.67732 | 0.03103 | 0.07257 | 0.11680 |
| BC23287 | S0_SingleFM_Midnight_Ridge | 0.24968 | 0.20825 | 1.63382 | 0.36059 | 1.27323 | 0.03487 | 0.13671 | 0.14497 |
| BC23287 | S1_DualFM_MultiScale_Ridge | 0.25787 | 0.21587 | 1.63765 | 0.37102 | 1.26663 | 0.03491 | 0.13677 | 0.14914 |
| BC23287 | S2_PaperMIST_MSE_PCC | 0.19094 | 0.13714 | 1.66290 | 0.35412 | 1.30878 | 0.03292 | 0.10464 | 0.13941 |
| BC23287 | S3_Bilateral_UStat | 0.24901 | 0.21902 | 1.81666 | 0.54074 | 1.27593 | 0.02614 | 0.13610 | 0.05560 |
| BC23287 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.24843 | 0.21881 | 1.81182 | 0.53816 | 1.27366 | 0.02673 | 0.13610 | 0.05900 |
| BC23287 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.22316 | 0.18414 | 1.99177 | 0.70218 | 1.28958 | 0.02341 | 0.12574 | 0.05868 |
| BC23288 | S0_SingleFM_Midnight_Ridge | 0.12431 | 0.08542 | 1.24722 | 0.34360 | 0.90362 | 0.02665 | 0.05280 | 0.04904 |
| BC23288 | S1_DualFM_MultiScale_Ridge | 0.14226 | 0.10026 | 1.25412 | 0.35444 | 0.89968 | 0.02880 | 0.05688 | 0.02844 |
| BC23288 | S2_PaperMIST_MSE_PCC | 0.13436 | 0.08693 | 1.23886 | 0.32507 | 0.91379 | 0.03256 | 0.04806 | 0.12279 |
| BC23288 | S3_Bilateral_UStat | 0.15021 | 0.11017 | 1.28857 | 0.39158 | 0.89699 | 0.02490 | 0.06046 | 0.01927 |
| BC23288 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.14828 | 0.10994 | 1.28710 | 0.39003 | 0.89707 | 0.02508 | 0.06046 | 0.02462 |
| BC23288 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14304 | 0.10045 | 1.28758 | 0.38877 | 0.89881 | 0.02432 | 0.05775 | 0.04849 |
| BC23377 | S0_SingleFM_Midnight_Ridge | 0.18733 | 0.12690 | 1.07695 | 0.28310 | 0.79385 | 0.03115 | 0.10784 | 0.07424 |
| BC23377 | S1_DualFM_MultiScale_Ridge | 0.19534 | 0.12613 | 1.06784 | 0.27719 | 0.79066 | 0.04181 | 0.10916 | 0.11487 |
| BC23377 | S2_PaperMIST_MSE_PCC | 0.20617 | 0.13020 | 1.07439 | 0.27607 | 0.79831 | 0.05486 | 0.10502 | 0.14907 |
| BC23377 | S3_Bilateral_UStat | 0.19735 | 0.12850 | 1.11243 | 0.32229 | 0.79014 | 0.03566 | 0.11422 | 0.10256 |
| BC23377 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.19678 | 0.12767 | 1.11162 | 0.32137 | 0.79025 | 0.03583 | 0.11422 | 0.10549 |
| BC23377 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.21063 | 0.13865 | 1.12520 | 0.33739 | 0.78782 | 0.03784 | 0.12274 | 0.08006 |
| BC23450 | S0_SingleFM_Midnight_Ridge | 0.11501 | 0.08026 | 0.73427 | 0.14733 | 0.58694 | 0.04870 | 0.07526 | 0.09504 |
| BC23450 | S1_DualFM_MultiScale_Ridge | 0.11627 | 0.08417 | 0.73210 | 0.14578 | 0.58632 | 0.04830 | 0.07628 | 0.10313 |
| BC23450 | S2_PaperMIST_MSE_PCC | 0.10503 | 0.06460 | 0.76340 | 0.15394 | 0.60946 | 0.05061 | 0.05213 | 0.07730 |
| BC23450 | S3_Bilateral_UStat | 0.11319 | 0.08744 | 0.81786 | 0.23451 | 0.58335 | 0.03957 | 0.07595 | 0.07510 |
| BC23450 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.11228 | 0.08564 | 0.82386 | 0.23991 | 0.58395 | 0.03989 | 0.07595 | 0.07310 |
| BC23450 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.11124 | 0.07650 | 0.83580 | 0.25148 | 0.58432 | 0.03954 | 0.07026 | 0.07910 |
| BC23506 | S0_SingleFM_Midnight_Ridge | 0.15271 | 0.10600 | 0.69324 | 0.37434 | 0.31890 | 0.05450 | 0.05238 | 0.08437 |
| BC23506 | S1_DualFM_MultiScale_Ridge | 0.16170 | 0.11234 | 0.68477 | 0.36171 | 0.32305 | 0.06141 | 0.05505 | 0.13339 |
| BC23506 | S2_PaperMIST_MSE_PCC | 0.13843 | 0.08793 | 0.69549 | 0.33777 | 0.35773 | 0.06337 | 0.04513 | 0.13895 |
| BC23506 | S3_Bilateral_UStat | 0.16367 | 0.11870 | 0.73186 | 0.41058 | 0.32128 | 0.05826 | 0.05769 | 0.03986 |
| BC23506 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.16358 | 0.11921 | 0.73558 | 0.41392 | 0.32166 | 0.05840 | 0.05769 | 0.03507 |
| BC23506 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.16614 | 0.12051 | 0.71430 | 0.39364 | 0.32066 | 0.05832 | 0.05936 | 0.05337 |
| BC23508 | S0_SingleFM_Midnight_Ridge | 0.25395 | 0.18529 | 0.85560 | 0.27343 | 0.58217 | 0.05867 | 0.11064 | 0.15316 |
| BC23508 | S1_DualFM_MultiScale_Ridge | 0.27308 | 0.20025 | 0.84569 | 0.26875 | 0.57694 | 0.05997 | 0.11324 | 0.19446 |
| BC23508 | S2_PaperMIST_MSE_PCC | 0.24393 | 0.17055 | 0.84841 | 0.25658 | 0.59183 | 0.05891 | 0.09881 | 0.14609 |
| BC23508 | S3_Bilateral_UStat | 0.27066 | 0.20501 | 0.86027 | 0.28404 | 0.57623 | 0.05458 | 0.11965 | 0.15856 |
| BC23508 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.27039 | 0.20343 | 0.86508 | 0.28859 | 0.57648 | 0.05492 | 0.11965 | 0.14840 |
| BC23508 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.28083 | 0.21029 | 0.80218 | 0.22800 | 0.57417 | 0.05514 | 0.12029 | 0.15722 |
| BC23567 | S0_SingleFM_Midnight_Ridge | 0.12458 | 0.09037 | 1.14563 | 0.33669 | 0.80894 | 0.03374 | 0.06840 | 0.15889 |
| BC23567 | S1_DualFM_MultiScale_Ridge | 0.14588 | 0.10790 | 1.15075 | 0.34483 | 0.80592 | 0.03519 | 0.07243 | 0.13968 |
| BC23567 | S2_PaperMIST_MSE_PCC | 0.11542 | 0.06984 | 1.18646 | 0.36555 | 0.82091 | 0.02959 | 0.03978 | 0.06561 |
| BC23567 | S3_Bilateral_UStat | 0.15295 | 0.11867 | 1.10670 | 0.30260 | 0.80410 | 0.03331 | 0.07600 | 0.26722 |
| BC23567 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.15112 | 0.11698 | 1.10567 | 0.30136 | 0.80430 | 0.03354 | 0.07600 | 0.27661 |
| BC23567 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14604 | 0.11144 | 1.19940 | 0.39401 | 0.80539 | 0.03224 | 0.07438 | 0.24106 |
| BC23803 | S0_SingleFM_Midnight_Ridge | 0.12401 | 0.08620 | 0.82539 | 0.28078 | 0.54461 | 0.03889 | 0.07185 | 0.12571 |
| BC23803 | S1_DualFM_MultiScale_Ridge | 0.14166 | 0.10242 | 0.81228 | 0.26881 | 0.54347 | 0.04839 | 0.08730 | 0.17173 |
| BC23803 | S2_PaperMIST_MSE_PCC | 0.14522 | 0.11048 | 0.80458 | 0.25383 | 0.55075 | 0.05819 | 0.10627 | 0.21009 |
| BC23803 | S3_Bilateral_UStat | 0.14823 | 0.11025 | 0.85166 | 0.31000 | 0.54167 | 0.04407 | 0.09498 | 0.09581 |
| BC23803 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.14982 | 0.11030 | 0.85219 | 0.31057 | 0.54162 | 0.04425 | 0.09498 | 0.09732 |
| BC23803 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14937 | 0.11800 | 0.88025 | 0.33969 | 0.54056 | 0.04526 | 0.10313 | 0.13681 |
| BC23810 | S0_SingleFM_Midnight_Ridge | 0.13931 | 0.08329 | 0.78671 | 0.25407 | 0.53264 | 0.05272 | 0.07813 | 0.09876 |
| BC23810 | S1_DualFM_MultiScale_Ridge | 0.14681 | 0.09025 | 0.79159 | 0.26041 | 0.53118 | 0.05118 | 0.08142 | 0.06817 |
| BC23810 | S2_PaperMIST_MSE_PCC | 0.11488 | 0.06550 | 0.88409 | 0.32256 | 0.56153 | 0.04924 | 0.05769 | 0.03133 |
| BC23810 | S3_Bilateral_UStat | 0.14317 | 0.09321 | 1.10680 | 0.57703 | 0.52976 | 0.04459 | 0.08447 | -0.05598 |
| BC23810 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.14382 | 0.09412 | 1.10289 | 0.57295 | 0.52995 | 0.04490 | 0.08447 | -0.05286 |
| BC23810 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14566 | 0.09844 | 1.04678 | 0.51794 | 0.52884 | 0.04543 | 0.08909 | -0.04587 |
| BC23895 | S0_SingleFM_Midnight_Ridge | 0.12285 | 0.06313 | 0.87164 | 0.39467 | 0.47697 | 0.04709 | 0.08449 | 0.17854 |
| BC23895 | S1_DualFM_MultiScale_Ridge | 0.12705 | 0.06740 | 0.86782 | 0.39249 | 0.47532 | 0.04611 | 0.08905 | 0.19239 |
| BC23895 | S2_PaperMIST_MSE_PCC | 0.11507 | 0.06484 | 0.93522 | 0.44437 | 0.49084 | 0.04870 | 0.08396 | 0.13604 |
| BC23895 | S3_Bilateral_UStat | 0.11430 | 0.05899 | 0.89269 | 0.42045 | 0.47224 | 0.04044 | 0.09416 | 0.24927 |
| BC23895 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.11368 | 0.05760 | 0.89518 | 0.42271 | 0.47247 | 0.04066 | 0.09416 | 0.24978 |
| BC23895 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.11209 | 0.05880 | 0.87566 | 0.40347 | 0.47219 | 0.04041 | 0.09519 | 0.27392 |
| BC23901 | S0_SingleFM_Midnight_Ridge | 0.15370 | 0.10554 | 1.29967 | 0.21151 | 1.08815 | 0.02677 | 0.10058 | 0.13666 |
| BC23901 | S1_DualFM_MultiScale_Ridge | 0.17921 | 0.12011 | 1.29261 | 0.21296 | 1.07965 | 0.03731 | 0.10285 | 0.14631 |
| BC23901 | S2_PaperMIST_MSE_PCC | 0.14607 | 0.09619 | 1.33219 | 0.23223 | 1.09996 | 0.04144 | 0.08086 | 0.13320 |
| BC23901 | S3_Bilateral_UStat | 0.17905 | 0.12359 | 1.31713 | 0.23758 | 1.07954 | 0.03051 | 0.09685 | 0.18082 |
| BC23901 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.18097 | 0.12506 | 1.31607 | 0.23721 | 1.07887 | 0.03088 | 0.09685 | 0.18392 |
| BC23901 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.17055 | 0.10756 | 1.36313 | 0.27977 | 1.08335 | 0.02929 | 0.09308 | 0.17205 |
| BC23903 | S0_SingleFM_Midnight_Ridge | 0.23200 | 0.18132 | 1.34630 | 0.18135 | 1.16496 | 0.03455 | 0.16553 | 0.14873 |
| BC23903 | S1_DualFM_MultiScale_Ridge | 0.25013 | 0.19339 | 1.33640 | 0.19104 | 1.14536 | 0.04932 | 0.16891 | 0.14749 |
| BC23903 | S2_PaperMIST_MSE_PCC | 0.22270 | 0.17426 | 1.35033 | 0.19677 | 1.15356 | 0.06047 | 0.15745 | 0.15151 |
| BC23903 | S3_Bilateral_UStat | 0.24246 | 0.19252 | 1.49411 | 0.34457 | 1.14954 | 0.03959 | 0.16311 | 0.02665 |
| BC23903 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.24370 | 0.19345 | 1.49969 | 0.35081 | 1.14887 | 0.03992 | 0.16311 | 0.02851 |
| BC23903 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.23315 | 0.17948 | 1.56426 | 0.40857 | 1.15569 | 0.03518 | 0.15225 | 0.02843 |
| BC23944 | S0_SingleFM_Midnight_Ridge | 0.11912 | 0.07976 | 0.80825 | 0.25759 | 0.55066 | 0.03429 | 0.03629 | 0.11824 |
| BC23944 | S1_DualFM_MultiScale_Ridge | 0.13133 | 0.08703 | 0.81113 | 0.25602 | 0.55511 | 0.03934 | 0.04097 | 0.16265 |
| BC23944 | S2_PaperMIST_MSE_PCC | 0.10160 | 0.06733 | 0.79210 | 0.22033 | 0.57177 | 0.03938 | 0.03529 | 0.10687 |
| BC23944 | S3_Bilateral_UStat | 0.14107 | 0.09522 | 0.88056 | 0.32846 | 0.55210 | 0.03680 | 0.04248 | 0.21025 |
| BC23944 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.14150 | 0.09539 | 0.86878 | 0.31664 | 0.55214 | 0.03720 | 0.04248 | 0.22048 |
| BC23944 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14594 | 0.10108 | 0.78290 | 0.23325 | 0.54965 | 0.03715 | 0.04580 | 0.21075 |
| BC24044 | S0_SingleFM_Midnight_Ridge | 0.23238 | 0.17603 | 1.41758 | 0.22368 | 1.19390 | 0.04166 | 0.13936 | 0.11463 |
| BC24044 | S1_DualFM_MultiScale_Ridge | 0.23820 | 0.18024 | 1.40446 | 0.21347 | 1.19098 | 0.04410 | 0.14326 | 0.14381 |
| BC24044 | S2_PaperMIST_MSE_PCC | 0.20746 | 0.16299 | 1.38281 | 0.17272 | 1.21009 | 0.04270 | 0.11053 | 0.16673 |
| BC24044 | S3_Bilateral_UStat | 0.23688 | 0.18163 | 1.42100 | 0.22948 | 1.19152 | 0.03966 | 0.14619 | 0.11325 |
| BC24044 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.23570 | 0.18189 | 1.41776 | 0.22715 | 1.19062 | 0.04065 | 0.14619 | 0.12002 |
| BC24044 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.22789 | 0.17392 | 1.49778 | 0.30347 | 1.19432 | 0.03628 | 0.14026 | 0.12512 |
| BC24105 | S0_SingleFM_Midnight_Ridge | 0.15608 | 0.09601 | 0.98741 | 0.19673 | 0.79068 | 0.02627 | 0.07170 | 0.21436 |
| BC24105 | S1_DualFM_MultiScale_Ridge | 0.16047 | 0.10021 | 0.97447 | 0.18879 | 0.78568 | 0.03434 | 0.07570 | 0.22744 |
| BC24105 | S2_PaperMIST_MSE_PCC | 0.10500 | 0.06271 | 1.10092 | 0.26151 | 0.83940 | 0.03580 | 0.04994 | 0.22761 |
| BC24105 | S3_Bilateral_UStat | 0.16187 | 0.10319 | 1.06763 | 0.28134 | 0.78629 | 0.02848 | 0.07642 | 0.20355 |
| BC24105 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.16086 | 0.10253 | 1.06792 | 0.28168 | 0.78624 | 0.02869 | 0.07642 | 0.20515 |
| BC24105 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.16224 | 0.10487 | 1.02196 | 0.23562 | 0.78634 | 0.02906 | 0.07924 | 0.19928 |
| BC24220 | S0_SingleFM_Midnight_Ridge | 0.18678 | 0.12223 | 1.05675 | 0.26829 | 0.78846 | 0.03735 | 0.07820 | 0.21943 |
| BC24220 | S1_DualFM_MultiScale_Ridge | 0.20557 | 0.13240 | 1.04788 | 0.26341 | 0.78446 | 0.03719 | 0.08334 | 0.23862 |
| BC24220 | S2_PaperMIST_MSE_PCC | 0.16581 | 0.09359 | 1.07098 | 0.25738 | 0.81360 | 0.03698 | 0.06852 | 0.20759 |
| BC24220 | S3_Bilateral_UStat | 0.20559 | 0.13110 | 1.18059 | 0.39663 | 0.78396 | 0.03191 | 0.08156 | 0.10279 |
| BC24220 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.20494 | 0.12979 | 1.18706 | 0.40268 | 0.78439 | 0.03195 | 0.08156 | 0.09817 |
| BC24220 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.20884 | 0.14242 | 1.20279 | 0.41987 | 0.78292 | 0.03148 | 0.08663 | 0.10341 |
| BC24223 | S0_SingleFM_Midnight_Ridge | 0.17569 | 0.13556 | 1.07652 | 0.19592 | 0.88060 | 0.03146 | 0.11371 | 0.31190 |
| BC24223 | S1_DualFM_MultiScale_Ridge | 0.19519 | 0.14194 | 1.06415 | 0.18925 | 0.87490 | 0.03981 | 0.11066 | 0.30926 |
| BC24223 | S2_PaperMIST_MSE_PCC | 0.14834 | 0.10080 | 1.07046 | 0.17128 | 0.89918 | 0.04058 | 0.08147 | 0.28324 |
| BC24223 | S3_Bilateral_UStat | 0.18954 | 0.14179 | 1.01710 | 0.14126 | 0.87584 | 0.03528 | 0.11232 | 0.32913 |
| BC24223 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.19315 | 0.14549 | 1.01726 | 0.14229 | 0.87497 | 0.03554 | 0.11232 | 0.32995 |
| BC24223 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.18776 | 0.13439 | 1.01069 | 0.13250 | 0.87819 | 0.03254 | 0.10812 | 0.31913 |

### Paired S1 minus S0

| Metric | Mean difference | 95% bootstrap interval | Favorable donors |
| --- | ---: | ---: | ---: |
| HVG50 PCC | +0.01202 | [+0.00943, +0.01477] | 23/23 |
| HVG250 PCC | +0.00862 | [+0.00650, +0.01079] | 21/23 |
| Total MSE | -0.00519 | [-0.00810, -0.00215] | 16/23 |
| Bias MSE | -0.00152 | [-0.00437, +0.00150] | 15/23 |
| Within MSE | -0.00367 | [-0.00586, -0.00176] | 20/23 |
| Graph SSIM | +0.00406 | [+0.00225, +0.00598] | 19/23 |
| Signed edge r | +0.00322 | [+0.00162, +0.00489] | 21/23 |
| Residual spot PCC | +0.01232 | [+0.00353, +0.02128] | 15/23 |

## P08 patient-macro scores

8 patients, 38,337 scored spots from 38,346 predictions. Per-slide gene diagnostics and assay-panel coverage are in the JSON.

| Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0_SingleFM_Midnight_Ridge | 0.14011 | 0.11842 | 1.04693 | 0.58868 | 0.45825 | 0.04760 | 0.03679 | 0.06960 |
| S1_DualFM_MultiScale_Ridge | 0.14497 | 0.12303 | 1.01264 | 0.55541 | 0.45724 | 0.04836 | 0.03845 | 0.26654 |
| S2_PaperMIST_MSE_PCC | 0.12074 | 0.10345 | 1.10106 | 0.58306 | 0.51800 | 0.04927 | 0.03027 | 0.11447 |
| S3_Bilateral_UStat | 0.14967 | 0.13432 | 0.98779 | 0.53105 | 0.45673 | 0.04804 | 0.04493 | 0.18635 |
| S4_TabPFN_InContext_Slope_BoundaryFix | 0.14359 | 0.12703 | 0.99475 | 0.53705 | 0.45769 | 0.04793 | 0.04493 | 0.18021 |
| S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.13691 | 0.10956 | 1.09558 | 0.63579 | 0.45979 | 0.04685 | 0.03680 | 0.20709 |

### P08 individual patients

| Patient | Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P01 | S0_SingleFM_Midnight_Ridge | 0.14486 | 0.13137 | 1.19560 | 0.69183 | 0.50377 | 0.05737 | 0.04350 | -0.04292 |
| P01 | S1_DualFM_MultiScale_Ridge | 0.11088 | 0.08237 | 1.13873 | 0.62947 | 0.50926 | 0.05705 | 0.03955 | 0.29211 |
| P01 | S2_PaperMIST_MSE_PCC | 0.06739 | 0.07226 | 1.23874 | 0.64570 | 0.59304 | 0.06420 | 0.03720 | 0.08742 |
| P01 | S3_Bilateral_UStat | 0.10204 | 0.07612 | 1.09542 | 0.58428 | 0.51114 | 0.05524 | 0.04660 | 0.21991 |
| P01 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.09146 | 0.06802 | 1.11554 | 0.60372 | 0.51182 | 0.05495 | 0.04660 | 0.19871 |
| P01 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.09466 | 0.06238 | 1.23712 | 0.72536 | 0.51176 | 0.05379 | 0.03734 | 0.22339 |
| P02 | S0_SingleFM_Midnight_Ridge | 0.05715 | 0.03325 | 0.98235 | 0.50962 | 0.47273 | 0.03094 | 0.02022 | 0.05555 |
| P02 | S1_DualFM_MultiScale_Ridge | 0.04384 | 0.02073 | 0.96597 | 0.49180 | 0.47417 | 0.03101 | 0.02015 | 0.19984 |
| P02 | S2_PaperMIST_MSE_PCC | 0.11218 | 0.08611 | 1.09066 | 0.60732 | 0.48334 | 0.03610 | 0.02348 | 0.10478 |
| P02 | S3_Bilateral_UStat | 0.03356 | 0.01425 | 1.01489 | 0.54037 | 0.47452 | 0.03037 | 0.02111 | 0.14016 |
| P02 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.02994 | 0.00985 | 1.01667 | 0.54160 | 0.47507 | 0.03029 | 0.02111 | 0.14014 |
| P02 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.02420 | -0.00070 | 1.16093 | 0.68531 | 0.47563 | 0.02945 | 0.01428 | 0.15963 |
| P03 | S0_SingleFM_Midnight_Ridge | 0.38480 | 0.33762 | 0.97914 | 0.45582 | 0.52332 | 0.05989 | 0.07630 | 0.25147 |
| P03 | S1_DualFM_MultiScale_Ridge | 0.39021 | 0.33762 | 0.97079 | 0.45753 | 0.51326 | 0.06286 | 0.08304 | 0.28007 |
| P03 | S2_PaperMIST_MSE_PCC | 0.36619 | 0.31938 | 0.95258 | 0.43653 | 0.51605 | 0.07692 | 0.09133 | 0.12998 |
| P03 | S3_Bilateral_UStat | 0.40600 | 0.36265 | 0.84314 | 0.33323 | 0.50991 | 0.06642 | 0.09432 | 0.19797 |
| P03 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.39010 | 0.34674 | 0.84809 | 0.33517 | 0.51292 | 0.06612 | 0.09432 | 0.19965 |
| P03 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.34959 | 0.28521 | 1.01872 | 0.49533 | 0.52339 | 0.06106 | 0.07774 | 0.21151 |
| P04 | S0_SingleFM_Midnight_Ridge | 0.00232 | 0.02290 | 1.08958 | 0.51944 | 0.57013 | 0.03495 | 0.00566 | 0.05288 |
| P04 | S1_DualFM_MultiScale_Ridge | 0.02826 | 0.05358 | 1.06413 | 0.49507 | 0.56906 | 0.03565 | 0.00640 | 0.23062 |
| P04 | S2_PaperMIST_MSE_PCC | 0.04817 | 0.03230 | 1.07323 | 0.45031 | 0.62292 | 0.03324 | 0.00330 | 0.09471 |
| P04 | S3_Bilateral_UStat | 0.04661 | 0.06787 | 1.01238 | 0.44393 | 0.56845 | 0.03614 | 0.00768 | 0.15019 |
| P04 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.05558 | 0.07706 | 1.01664 | 0.44787 | 0.56877 | 0.03625 | 0.00769 | 0.14784 |
| P04 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.06437 | 0.08688 | 1.20811 | 0.64073 | 0.56739 | 0.03522 | 0.00624 | 0.17878 |
| P05 | S0_SingleFM_Midnight_Ridge | 0.09312 | 0.05857 | 0.99855 | 0.68224 | 0.31631 | 0.05004 | 0.02577 | 0.04843 |
| P05 | S1_DualFM_MultiScale_Ridge | 0.12087 | 0.08206 | 0.93828 | 0.62385 | 0.31443 | 0.05067 | 0.02840 | 0.38333 |
| P05 | S2_PaperMIST_MSE_PCC | 0.04531 | 0.01884 | 1.15378 | 0.71985 | 0.43394 | 0.04009 | 0.01739 | 0.21524 |
| P05 | S3_Bilateral_UStat | 0.13243 | 0.09828 | 0.90768 | 0.59427 | 0.31340 | 0.05036 | 0.03459 | 0.29154 |
| P05 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.13032 | 0.09444 | 0.91387 | 0.60043 | 0.31344 | 0.05042 | 0.03459 | 0.28161 |
| P05 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.14257 | 0.08990 | 0.93213 | 0.61846 | 0.31367 | 0.05025 | 0.02908 | 0.31185 |
| P06 | S0_SingleFM_Midnight_Ridge | 0.18937 | 0.16186 | 1.11032 | 0.56704 | 0.54328 | 0.02870 | 0.04807 | 0.14054 |
| P06 | S1_DualFM_MultiScale_Ridge | 0.21504 | 0.18055 | 1.11013 | 0.56984 | 0.54029 | 0.02834 | 0.05291 | 0.17717 |
| P06 | S2_PaperMIST_MSE_PCC | 0.10533 | 0.05719 | 1.05037 | 0.44951 | 0.60086 | 0.02516 | 0.00864 | 0.09784 |
| P06 | S3_Bilateral_UStat | 0.21654 | 0.19184 | 1.02033 | 0.47982 | 0.54050 | 0.02954 | 0.06586 | 0.10506 |
| P06 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.20519 | 0.17974 | 1.02114 | 0.47940 | 0.54174 | 0.02951 | 0.06586 | 0.10763 |
| P06 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.18648 | 0.15041 | 1.19007 | 0.64460 | 0.54547 | 0.02697 | 0.05247 | 0.13042 |
| P07 | S0_SingleFM_Midnight_Ridge | 0.15629 | 0.13081 | 0.96147 | 0.65972 | 0.30174 | 0.06197 | 0.01740 | 0.02459 |
| P07 | S1_DualFM_MultiScale_Ridge | 0.17984 | 0.15839 | 0.91217 | 0.61322 | 0.29894 | 0.06374 | 0.01835 | 0.28149 |
| P07 | S2_PaperMIST_MSE_PCC | 0.14425 | 0.13802 | 0.99389 | 0.65422 | 0.33967 | 0.06374 | 0.01778 | 0.09199 |
| P07 | S3_Bilateral_UStat | 0.17706 | 0.16557 | 0.98666 | 0.68729 | 0.29937 | 0.06121 | 0.02146 | 0.12460 |
| P07 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.17475 | 0.16262 | 0.99351 | 0.69411 | 0.29940 | 0.06109 | 0.02146 | 0.11937 |
| P07 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.16793 | 0.15095 | 1.01834 | 0.71790 | 0.30044 | 0.06185 | 0.01838 | 0.15565 |
| P08 | S0_SingleFM_Midnight_Ridge | 0.09298 | 0.07100 | 1.05845 | 0.62370 | 0.43476 | 0.05697 | 0.05737 | 0.02624 |
| P08 | S1_DualFM_MultiScale_Ridge | 0.07081 | 0.06892 | 1.00096 | 0.56248 | 0.43848 | 0.05755 | 0.05880 | 0.28770 |
| P08 | S2_PaperMIST_MSE_PCC | 0.07707 | 0.10347 | 1.25520 | 0.70102 | 0.55418 | 0.05468 | 0.04305 | 0.09379 |
| P08 | S3_Bilateral_UStat | 0.08313 | 0.09801 | 1.02180 | 0.58524 | 0.43657 | 0.05505 | 0.06784 | 0.26133 |
| P08 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.07136 | 0.07779 | 1.03251 | 0.59412 | 0.43838 | 0.05479 | 0.06784 | 0.24675 |
| P08 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.06547 | 0.05146 | 0.99920 | 0.55862 | 0.44058 | 0.05618 | 0.05887 | 0.28550 |

## Meylan patient-macro scores

4 patients, 10,531 scored spots from 10,531 predictions. Per-slide gene diagnostics and assay-panel coverage are in the JSON.

| Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0_SingleFM_Midnight_Ridge | 0.03901 | 0.03008 | 1.29704 | 0.70739 | 0.58964 | 0.02877 | 0.04716 | -0.00456 |
| S1_DualFM_MultiScale_Ridge | 0.04056 | 0.03244 | 1.26717 | 0.67820 | 0.58898 | 0.02835 | 0.05301 | 0.11009 |
| S2_PaperMIST_MSE_PCC | 0.01529 | 0.00923 | 1.42059 | 0.74578 | 0.67482 | 0.02489 | 0.03171 | 0.11395 |
| S3_Bilateral_UStat | 0.03847 | 0.03165 | 1.36967 | 0.78079 | 0.58888 | 0.02711 | 0.05642 | 0.02290 |
| S4_TabPFN_InContext_Slope_BoundaryFix | 0.04046 | 0.03243 | 1.36411 | 0.77507 | 0.58903 | 0.02721 | 0.05642 | 0.03144 |
| S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.03927 | 0.02670 | 1.44690 | 0.85843 | 0.58848 | 0.02674 | 0.05113 | 0.03617 |

### Meylan individual patients

| Patient | Arm | HVG50 PCC | HVG250 PCC | Total MSE | Bias MSE | Within MSE | Graph SSIM | Signed edge r | Residual spot PCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT1 | S0_SingleFM_Midnight_Ridge | 0.09564 | 0.08427 | 1.34300 | 0.86833 | 0.47467 | 0.03554 | 0.08587 | -0.18138 |
| INT1 | S1_DualFM_MultiScale_Ridge | 0.10623 | 0.09264 | 1.27944 | 0.80698 | 0.47246 | 0.03553 | 0.09389 | 0.04230 |
| INT1 | S2_PaperMIST_MSE_PCC | 0.03650 | 0.03222 | 1.32077 | 0.79093 | 0.52984 | 0.03173 | 0.03816 | 0.11905 |
| INT1 | S3_Bilateral_UStat | 0.11204 | 0.09575 | 1.43415 | 0.96233 | 0.47183 | 0.03389 | 0.10080 | -0.09663 |
| INT1 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.11163 | 0.09232 | 1.42870 | 0.95658 | 0.47212 | 0.03394 | 0.10080 | -0.08659 |
| INT1 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.10191 | 0.08292 | 1.47113 | 0.99856 | 0.47257 | 0.03306 | 0.09001 | -0.09610 |
| INT2 | S0_SingleFM_Midnight_Ridge | 0.02763 | 0.01183 | 1.30253 | 0.61103 | 0.69150 | 0.02521 | 0.04323 | 0.05588 |
| INT2 | S1_DualFM_MultiScale_Ridge | 0.01758 | 0.00072 | 1.29012 | 0.59775 | 0.69237 | 0.02435 | 0.04619 | 0.14586 |
| INT2 | S2_PaperMIST_MSE_PCC | -0.01464 | -0.02579 | 1.34968 | 0.57036 | 0.77931 | 0.01979 | 0.01947 | 0.16875 |
| INT2 | S3_Bilateral_UStat | 0.02029 | 0.00838 | 1.31037 | 0.61993 | 0.69044 | 0.02443 | 0.04999 | 0.15149 |
| INT2 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.02283 | 0.00890 | 1.30747 | 0.61673 | 0.69074 | 0.02449 | 0.04999 | 0.15477 |
| INT2 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.02150 | 0.00008 | 1.40575 | 0.71497 | 0.69079 | 0.02341 | 0.04255 | 0.17940 |
| INT20 | S0_SingleFM_Midnight_Ridge | -0.00657 | 0.01130 | 1.35446 | 0.76091 | 0.59355 | 0.02486 | 0.00334 | 0.00031 |
| INT20 | S1_DualFM_MultiScale_Ridge | -0.00172 | 0.02066 | 1.31755 | 0.72401 | 0.59354 | 0.02474 | 0.00630 | 0.12291 |
| INT20 | S2_PaperMIST_MSE_PCC | -0.01514 | -0.00003 | 1.68556 | 0.91460 | 0.77096 | 0.01656 | 0.01055 | 0.12127 |
| INT20 | S3_Bilateral_UStat | 0.00209 | 0.02685 | 1.40948 | 0.81599 | 0.59350 | 0.02384 | 0.00782 | 0.06298 |
| INT20 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.00299 | 0.02833 | 1.41352 | 0.81950 | 0.59402 | 0.02385 | 0.00782 | 0.06409 |
| INT20 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.00526 | 0.02435 | 1.47430 | 0.88108 | 0.59322 | 0.02433 | 0.01076 | 0.10303 |
| INT3 | S0_SingleFM_Midnight_Ridge | 0.03932 | 0.01290 | 1.18816 | 0.58931 | 0.59885 | 0.02945 | 0.05620 | 0.10694 |
| INT3 | S1_DualFM_MultiScale_Ridge | 0.04014 | 0.01574 | 1.18159 | 0.58405 | 0.59754 | 0.02878 | 0.06566 | 0.12930 |
| INT3 | S2_PaperMIST_MSE_PCC | 0.05446 | 0.03052 | 1.32636 | 0.70720 | 0.61915 | 0.03146 | 0.05864 | 0.04674 |
| INT3 | S3_Bilateral_UStat | 0.01946 | -0.00439 | 1.32467 | 0.72492 | 0.59976 | 0.02628 | 0.06707 | -0.02624 |
| INT3 | S4_TabPFN_InContext_Slope_BoundaryFix | 0.02438 | 0.00016 | 1.30673 | 0.70748 | 0.59925 | 0.02658 | 0.06707 | -0.00650 |
| INT3 | S5_PURE_Plus_M4_GraphSSIM_VREx_Refiner | 0.02841 | -0.00056 | 1.43643 | 0.83910 | 0.59734 | 0.02615 | 0.06121 | -0.04165 |

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Spot support | All 67/30,187 aligned STNet records, all filtered in-tissue P08 barcodes, all curated Meylan spots, and A1–D1 registered HER2ST sites for feature extraction. |
| Physical scaling | P08 OME metadata checked against the 100 µm Visium lattice. STNet and HER2ST use a 200 µm legacy ST lattice fit. Meylan uses a 100 µm Visium lattice fit in level-zero H&E coordinates. |
| Image preprocessing | Concentric square 112/336/560 µm views, subpixel centering, white slide-edge padding, bicubic 224×224 input, checkpoint-specific RGB normalization. |
| Feature layout | BF16 forward, raw middle block and terminal normalized sequence. Each FOV/layer stores CLS, the sixteen overlap-area weighted spatial means in raster order and the within-FOV token population SD per channel. FP32 pooling, FP16 output, full channel widths. |
| S0 control | Same full-width decoupled Ridge as S1, with both requested Midnight layers from the 112 µm view only. |
| RNA scale | Natural log1p(1e4 × count / native whole gene-expression assay library) on positive-depth spots. Zero-library query spots retain predictions and are excluded at score time because the target is undefined. Native coordinate support is provided independently of the predictor. Target RNA and its library appear only in training or scoring. |
| HVG | Exact Ensembl IDs after version stripping and summing repeated IDs. Rank genes present in all training assays by patient-balanced mean within-slide logCPM variance. Stable lexical ties. Top 50 nested within 250. Evaluation omits unassayed genes and reports coverage. |
| Splits | Five seed-42 patient-permutation folds. Three inner validation donors sampled from outer training with seeds 43–47, for Ridge penalties and MIST epoch count. Outer panel and model are refit on every outer-training donor. |
| Ridge | Separate level and within-slide regressions, standardized features and weights equal by patient, then slide, then spot. Inner MSE selects alpha independently from 0.00001/0.0001/0.001/0.01/0.1. Channel-averaged Gram with FP64 slide-level and blocked FP32 accumulation from FP16 within-slide designs. |
| MIST | Four layers, width 256, four heads, eight nearest neighbors, dropout 0.1. AdamW 0.001, weight decay 0.01, gradient norm 1, cosine decay over 100 epochs, patience 20 on inner patient-macro HVG250 PCC. BF16 forward and FP32 loss. One donor update per epoch, equal within-donor slide weighting. MSE + 0.5 × gene PCC deficit. Seeds 4201–4205 for tuning, 4301–4305 for outer refits and 4400 for transfer. |
| S3/S4 morphology | Full descriptors feed 256 training-only patient-weighted PCs, estimated by two deterministic DCT-initialized subspace iterations. S3 uses centered spot, 6-NN, 18-NN and H&E/physical affinity terms. S4 uses the leading 64 PCs and 6-NN means in the conditional solve. |
| S3 Bilateral U-stat | Card 05 visual and gene signed distinct-donor U-statistics, ranks 32 and 24. The visual side adds 128 Pearson-residual SVD scores from exactly 2,048 nonpanel genes detected in at least five fitting donors. Tune visual penalty and gene shrinkage using inner patient-macro HVG250 PCC. |
| S4 donor context | Card 13 TabPFN-inspired donor-moment regression. Fit support donors only and select 3/6/12 by H&E similarity at temperature 0.25. Low-pass slope updates are projected onto the connected components of the protected edge graph, so signed changes of S3 on these edges are preserved. Choose the blend on inner patient-macro HVG250 PCC. |
| S5 PURE | Card 10 positive-correlation disjoint gene pairs, with q and mu estimated from fitting donors. Choose firm threshold tau in 0/0.5/1/2 by exact single-UMI deletion PURE on inner validation donors. Fit S4 anchor slopes to denoised paired counts using unchanged native depth. Cross-fit M4 anchors over three disjoint donor groups and relearn their molecular and count-pair moments within support. Score only native raw counts. |
| S5 M4 | Card 05 four-layer anchor residual MIST, AdamW 0.0003 and weight decay 0.01. Divide PCs entering the nonlinear refiner by the fitting-only global PC RMS, preserving their relative variance. Six-epoch cap during tuning, choose epoch by inner patient-macro HVG250 PCC. MSE/PCC use the PURE soft target. Raw targets supervise Graph SSIM, signed edges and residual spot PCC, each with weight 0.15. V-REx 0.10 with Smooth L1 (beta 0.10), molecular auxiliary 0.25 and GSE96583 Batch 2 positive 8-NN gene Laplacian 0.02. Seeds 4501–4505, 4601–4605 and 4700. |
| External refit | One all-STNet refit per arm with median internal hyperparameters for both external cohorts. Preprocessing fit exclusively in STNet. Predict all external slides before score-time RNA loading. |
| Scoring | Per-slide metrics, equal slide within donor and equal donor across cohort. Graph is the symmetrized physical 6-NN union with uniform two-hop windows. SSIM ranges are the training P99–P1 floored at one. Signed edge r uses both orientations of the top quartile of Midnight final CLS jumps. Residual spot PCC subtracts the training donor-macro mean from predictions and truth. |
| Uncertainty | 10,000 patient-paired bootstrap draws, seed 942; two-sided percentile interval for S1 minus S0. |

## Sources

- [ST-Net assay geometry](https://ai.stanford.edu/~bryanhe/publications/stnet.pdf#page=6)
- [MIST architecture and optimization](https://arxiv.org/html/2610.18769v1)
- [TabPFN in-context tabular regression](https://doi.org/10.1038/s41586-024-08328-6)
- [Single-observation Poisson unbiased risk](https://bigwww.epfl.ch/publications/luisier1002.pdf)
- Project source reports: `q1_wave1_05_live_breakthrough_probes.md`, `q1_wave1_10_xdomain_remote_medrecon.md`, `q1_wave1_13_xdomain_llm_tabpfn_icl.md`, and `q1_wave2_02_crossover_incontext_operator.md`.
