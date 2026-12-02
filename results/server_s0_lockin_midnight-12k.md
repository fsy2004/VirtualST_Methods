# HELIX (B ∘ A) Stage S0 Server Validation Report

- **Mode**: `server_real` | **Encoder**: `midnight-12k,phikon-v2` | **Profile**: `rtx_pro6000_96gb` (`gpu_workers=8`) | **Elapsed**: `362.7s`
- **Gate S0-1a (Visium HD 16→8 µm)**: `FAIL`
- **Gate S0-1b (Paired H&E–Xenium)**: `FAIL`
- **Gate S0-2 (HEST-1k UNI2-h E2/R=I/E3/E4)**: `FAIL`
- **OVERALL DECISION**: **`HOLD & ITERATE IN S0`**

## S0-A: Visium HD (16 µm → 8 µm, Zero-Fine-Label τ*)
| Arm | Within PCC ↑ | Within RMSE ↓ | Top-8 PCC ↑ | τ* | Capture Err |
|---|---:|---:|---:|---:|---:|
| `iStar_Style_SumMIL` | 0.0023 | 0.2679 | 0.0051 | 0.403 | 1.80e-16 |
| `DeepSpot_Style_CoarseAgg` | 0.0020 | 0.2679 | 0.0047 | 0.400 | 1.78e-16 |
| `HELIX_BA_FreeHead` | 0.0018 | 0.2686 | 0.0063 | 0.678 | 1.96e-16 |
| `HELIX_BA_OrthProto` | 0.0027 | 0.2683 | 0.0071 | 0.629 | 2.01e-15 |
| `Uniform_Split` | 0.0000 | 0.2679 | 0.0000 | 0.000 | 0.00e+00 |

## S0-B: Paired H&E–Xenium (55 µm → Cell Polygons, Zero-Fine-Label τ*)
| Arm | Within PCC ↑ | Within RMSE ↓ | Top-8 PCC ↑ | τ* | Capture Err |
|---|---:|---:|---:|---:|---:|
| `iStar_Style_SumMIL` | 0.0868 | 0.2397 | 0.4362 | 0.999 | 1.50e-15 |
| `DeepSpot_Style_CoarseAgg` | 0.0871 | 0.2397 | 0.4372 | 0.978 | 1.36e-15 |
| `HELIX_BA_FreeHead` | 0.0858 | 0.2399 | 0.4319 | 1.000 | 1.39e-15 |
| `HELIX_BA_OrthProto` | 0.0860 | 0.2402 | 0.4292 | 0.981 | 1.45e-15 |
| `Uniform_Split` | 0.1441 | 0.2368 | 0.4596 | 0.000 | 0.00e+00 |

## S0-C: HEST-1k Multi-Patient 5-Fold CV + Tissue-Matched scRNA Prior
| Arm | E1 PCC ↑ | E1 MSE ↓ | E2 Edge r ↑ | E2 β_cal → 1 | E3 Unseen PCC ↑ | E4 Mantel r ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `DeepSpot` | 0.1130 | 1.9848 | 0.0798 | 0.971 | 0.1040 | 0.2198 |
| `MIST` | 0.0920 | 1.9891 | 0.0606 | 1.675 | 0.0969 | 0.1530 |
| `TIGEM` | 0.0547 | 2.2426 | 0.0330 | 3.940 | 0.0819 | 0.0545 |
| `HELIX_A_IdentityMaps` | 0.0706 | 1.9966 | 0.0497 | 1.249 | 0.0986 | 0.1254 |
| `HELIX_A_SO8` | 0.0708 | 1.9978 | 0.0499 | 1.149 | 0.0976 | 0.1266 |
