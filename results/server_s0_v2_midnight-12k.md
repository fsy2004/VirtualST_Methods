# HELIX (B ∘ A) Stage S0 Server Validation Report

- **Mode**: `server_real` | **Encoder**: `midnight-12k,phikon-v2` | **Profile**: `rtx_pro6000_96gb` (`gpu_workers=8`) | **Elapsed**: `2094.4s`
- **Gate S0-1a (Visium HD 64→16 µm)**: `FAIL`
- **Gate S0-1b (Paired H&E–Xenium)**: `FAIL`
- **Gate S0-2 (HEST-1k UNI2-h E2/R=I/E3/E4)**: `FAIL`
- **OVERALL DECISION**: **`HOLD & ITERATE IN S0`**

## S0-A: Visium HD (64 µm → 16 µm, Zero-Fine-Label τ*)
| Arm | Within PCC ↑ | Within RMSE ↓ | Top-8 PCC ↑ | τ* | τ=0 Within RMSE ↓ | Capture Err |
|---|---:|---:|---:|---:|---:|---:|
| `iStar_Style_SumMIL` | 0.0281 | 0.4751 | 0.0362 | 0.912 | 0.4753 | 2.09e-16 |
| `DeepSpot_Style_CoarseAgg` | 0.0268 | 0.4751 | 0.0360 | 0.915 | 0.4753 | 2.10e-16 |
| `Uniform_Split` | -0.0000 | 0.4753 | -0.0000 | 0.000 | 0.4753 | 0.00e+00 |
| `HELIX_BA_FreeHead` | 0.0306 | 0.4761 | 0.0397 | 1.000 | 0.4753 | 0.00e+00 |
| `HELIX_BA_OrthProto` | 0.0281 | 0.4766 | 0.0364 | 1.000 | 0.4753 | 1.76e-15 |

## S0-B: Paired H&E–Xenium (55 µm → Cell Polygons, Zero-Fine-Label τ*)
| Arm | Within PCC ↑ | Within RMSE ↓ | Top-8 PCC ↑ | τ* | τ=0 Within RMSE ↓ | Capture Err |
|---|---:|---:|---:|---:|---:|---:|
| `iStar_Style_SumMIL` | 0.0916 | 0.2245 | 0.4644 | 0.892 | 0.2244 | 1.49e-15 |
| `DeepSpot_Style_CoarseAgg` | 0.0917 | 0.2245 | 0.4654 | 0.890 | 0.2244 | 1.42e-15 |
| `Uniform_Split` | 0.0918 | 0.2244 | 0.4668 | 0.000 | 0.2244 | 6.38e-16 |
| `HELIX_BA_FreeHead` | 0.0861 | 0.2262 | 0.4338 | 0.973 | 0.2248 | 1.49e-15 |
| `HELIX_BA_OrthProto` | 0.0873 | 0.2268 | 0.4323 | 0.964 | 0.2246 | 1.49e-15 |

## S0-C: HEST-1k Multi-Patient 5-Fold CV + Tissue-Matched scRNA Prior
| Arm | E1 PCC ↑ | E1 MSE ↓ | E2 Edge r ↑ | E2 β_cal → 1 | E3 Unseen PCC ↑ | E4 Mantel r ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `DeepSpot` | 0.1168 | 2.2114 | 0.0793 | 0.626 | 0.1119 | 0.2370 |
| `MIST` | 0.1195 | 2.1611 | 0.0863 | 0.673 | 0.1127 | 0.2193 |
| `TIGEM` | 0.0709 | 2.3814 | 0.0440 | 0.657 | 0.0856 | 0.0852 |
| `HELIX_A_IdentityMaps` | 0.1072 | 2.2747 | 0.0771 | 0.575 | 0.0995 | 0.2348 |
| `HELIX_A_SO8` | 0.1032 | 2.2934 | 0.0706 | 0.434 | 0.0903 | 0.2445 |

## Assumptions & Choices

| Item | Choice |
|---|---|
| Split and aggregation | S0-A/B use within-slide coarse supervision, two spatial calibration folds, and fine-only scoring. S0-C holds out entire patients. Metrics are averaged within and then across patients; missing SR donor IDs use slide IDs. |
| Visium HD | 64 µm to 16 µm. Crops use the full-resolution bin pitch. Complete 4×4 child blocks are scored. |
| SR objective | Coarse NB2 on the existing gene panels. Tau=0 uses each model's predicted parent mass and capture-area weights. Uniform_Split uses DeepSpot_Style_CoarseAgg. |
| HEST target | Fold-training abundance ranks up to 300 genes among prior candidates. log1p(10,000 × count / max(seen-gene library size, 1)) uses 200 seen genes. |
| HEST structural losses | Top 16 pooled training-spot PCA axes. Mantel terms use symmetric split-half cross-correlation with positive split-half variance. Sample up to 256 edges from each jump stratum. |
| HEST open transfer and TTT | Episode weights 0.30 expression and 0.50 readout regression. First-order TTT uses evenly spaced 15% held-slide masks and an auxiliary training loss weighted 0.05. |
| Optimization | AdamW with weight decay 1e-4 and cosine decay. Seed 42; LR 0.0015; 25 SR and 30 HEST epochs. One concurrent OrthProto task. |
