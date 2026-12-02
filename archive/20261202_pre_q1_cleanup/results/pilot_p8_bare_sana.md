# P8 BARE and SANA

**Execution status** — `complete`

## Assumptions & Choices

| Item | Specification |
|---|---|
| Cohorts | STNet 23 patients, 67 sections and 30,187 spots. HER2ST A1–D1 only; 1,129 H&E spots, 1,123 RNA pairs and 125 shared genes. Predictions are made for every H&E row before applying observed RNA masks. |
| Targets and scoring | P5/P7 log1p CPM, native counts, training top250_mean panel, seed-4201 half-A for direct Top-8 targets, all five fissions for FEVE. PCs are trained within the relevant outer or tuning partition. All paired intervals use patient bootstrap, 10,000 draws, seed 1729. |
| Cache and nesting | The exact P7 probe is available for each outer fold and tune1. The 2×2 uses that first frozen inner holdout for every cell; the other two cached inner partitions have histograms only. Compact LOPO uses each tune1-held donor in turn, fitting the compact head on all other outer-training donors with the tune1-frozen feature map. Its tune1 panel is restricted to genes measured throughout the LOPO fitting set, with the loading matrix orthonormalized on those genes. The five final BARE members share the outer-trained probe and program coordinates, as in P7 A4, and fit their heads only on their member training patients. L1 tuning uses all three historical inner partitions. |
| BARE basis and readback | Equal weight per patient, then per section. Input clips and response clips use training 0.5/99.5 percentile limits. Linear uses clipped inputs. Full-width uses the linear coordinate and 3 training quartile hinges. Compact uses eight interior quantile hinges per 32 patient-balanced PC coordinates. All basis columns are centered within section and scaled by training weighted RMS. The ensemble replaces the same outer Base program component for all five arms; each member clips outputs before recentering and averaging. |
| Penalties and random effects | Start at 0.1, 1, 10, 100; extend once to 0.01 or 1000 if the corresponding starting edge wins. Full-width and linear REMA use rank 8, compact rank 4. Patient residual slopes use the selected penalty with section-cluster covariance, diagonal DerSimonian–Laird T and full precision GLS. The updated coefficient is the common deployed curve. |
| Sister pairs and loadings | P7 A3 uses 65 pairs in two directions, identical matched training sections and sampled spots for all transforms, alpha 0.1, patient-level means and paired bootstrap. PC labels refer to within-fold eigenvalue order. Loading signs are pinned by the largest absolute coefficient; frozen HGNC names and unresolved Ensembl IDs are retained. |
| Anchors | Training patient-balanced PCA-32 and six hard k-means anchors. Each supported anchor covers a majority of training patients and has at least four spots and 1% of the query section. Align when at least two anchors have support; use minimum-motion completion for unsupported rotations. Tune eta on tune1 separately for L1 and BARE, with a matched eta=0 control. Seed 419 + 100 × outer fold, plus member index for member anchor fits. |
| Stain probe | Seed 1729, equal quota by patient then by section via largest remainder, 2,000 native 224-pixel H&E crops. Log-concentration and plane-tangent angular steps are ±0.03. Frozen CLS derivatives only, projected through training-only standardized PCA-32 and its first 8 coordinates. Stain rank 4 in 32D is primary; stain rank 2 and the 8D space are sensitivity analyses. Haar random subspaces use 1,000 draws. The paired linear stain-null control shares its nested alpha. Half-A test residual slopes enter the descriptive energy calculation after predictions are sealed. |
| Mechanistic gates | Primary enrichment uses a one-sided Haar tail probability. Anchor and null deployment gain use their paired matched-arm intervals. H recovery requires a positive lower interval for pooled transfer gain and gap attenuation, a nonnegative sister point estimate and a positive baseline gap. Near-random and tumor-intrinsic concentration are interpreted jointly from the estimates and fold loading tables. |

## Prespecified decision table

| Decision | Criteria |
|---|---|
| BARE dual-cohort go | Either BARE arm clears STNet Top-8 >19.49%, STNet Gene FEVE >9.88%, at most one negative patient, and HER2ST Top-8 >22.98%. Advanced STNet targets are ≥20% and ≥10%. |
| Incremental REMA | Pair Cell (2,2) with Cell (2,1) by patient. A positive 95% interval supports an incremental REMA claim. Interpret the additive–linear contrast alongside the paired REMA interval. |
| Repairable technical rotation | Enrichment above d/p with p<0.05, significant matched-control deployment gain and partial H recovery support a stain contribution. Anchor alignment separately tests repairable morphology shift. |
| Biological rotation prior for encoder S1 | Near-random stain overlap together with H concentrated on tumor-intrinsic axes supports prioritizing the cross-encoder invariance experiment. Use the PC estimates, intervals and fold-specific signed HGNC loadings. |

## Historical controls

| Arm | STNet Top-8 | HER2ST Top-8 |
|---|---:|---:|
| Base_CGL_Ridge | 18.886% | 16.415% |
| Token_Linear_L1 | 19.262% | 18.304% |
| L1_Ens5 | 19.458% | — |
| B1a_StableSlope | 19.491% | 19.514% |
| B1b_REMA | 19.414% | 19.899% |
| P7_A4_Additive_0.1 | 15.591% | 22.980% |
| CGL_MatchedCLS | — | 21.405% |

## Held-cohort performance

| Arm | STNet Top-8 | STNet Gene FEVE | Negative patients | Fixed worst six | HER2ST Top-8 |
|---|---:|---:|---:|---:|---:|
| Clipped_Linear_Pooled | 17.510% | 8.965% | 1 | 2.852% | 19.365% |
| Clipped_Linear_REMA | 17.434% | 9.054% | 2 | 2.333% | 19.532% |
| Bounded_Additive_Pooled | 16.801% | 9.460% | 3 | -1.438% | 22.214% |
| BARE_FullWidth | 16.826% | 9.524% | 3 | -0.903% | 21.942% |
| BARE_Compact256 | 16.046% | 9.484% | 4 | -1.867% | 21.663% |
| SANA_AnchorProcrustes | 16.812% | 9.550% | 3 | -0.690% | 21.993% |
| L1_Ens5 | 19.458% | 9.160% | 1 | 1.856% | 18.312% |
| SANA_AnchorProcrustes_L1 | 19.397% | 9.165% | 1 | 1.874% | 18.332% |
| Base_CGL_Ridge | 18.886% | 9.062% | 1 | 2.821% | 16.415% |
| Token_Linear_L1 | 19.262% | 8.996% | 3 | 1.047% | 18.304% |
| CGL_MatchedCLS | 10.341% | -0.023% | 10 | -14.989% | 21.405% |
| Stain_32D_Control | 16.372% | 8.933% | 4 | -1.153% | 19.270% |
| SANA_StainNull_d2 | 16.431% | 8.804% | 3 | -1.113% | 19.023% |
| SANA_StainNull | 16.638% | 8.864% | 3 | -0.267% | 19.144% |

## Paired contrasts and decision

| Contrast | STNet patient means | 95% CI | Fixed-tail gain | Fixed-tail 95% CI |
|---|---:|---:|---:|---:|
| REMA within full-width additive | +0.202 pp | [-0.097 pp, +0.507 pp] | +0.535 pp | [+0.222 pp, +0.853 pp] |
| REMA within linear | -0.178 pp | [-0.483 pp, +0.123 pp] | -0.519 pp | [-0.951 pp, -0.120 pp] |
| Additive within pooled | -1.857 pp | [-2.773 pp, -0.987 pp] | -4.290 pp | [-5.755 pp, -3.249 pp] |
| SANA_AnchorProcrustes | +0.059 pp | [-0.093 pp, +0.203 pp] | +0.214 pp | [-0.162 pp, +0.584 pp] |
| SANA_AnchorProcrustes_L1 | -0.016 pp | [-0.107 pp, +0.067 pp] | +0.018 pp | [-0.251 pp, +0.221 pp] |
| SANA_StainNull | +0.381 pp | [+0.158 pp, +0.612 pp] | +0.885 pp | [+0.529 pp, +1.269 pp] |
| SANA_StainNull_d2 | +0.068 pp | [-0.071 pp, +0.210 pp] | +0.040 pp | [-0.296 pp, +0.397 pp] |

Factorial interaction +0.381 pp (95% CI [+0.102 pp, +0.655 pp]).
Incremental REMA benefit unresolved; the paired interval includes zero.
- **BARE_FullWidth** — No-go (program=False, gene=False, negative_patients=False, external=False).
- **BARE_Compact256** — No-go (program=False, gene=False, negative_patients=False, external=False).

## Sister-section H by program

Historical P7 A3 mean H — +21.64 pp.

| Design | Program | Sister FEVE | Matched-pool FEVE | H | 95% CI |
|---|---|---:|---:|---:|---:|
| P7_A3 | PC1 | 12.967% | 2.832% | +10.136 pp | [+3.285 pp, +17.424 pp] |
| P7_A3 | PC2 | 51.895% | 35.694% | +16.201 pp | [+9.496 pp, +23.955 pp] |
| P7_A3 | PC3 | 7.771% | -5.329% | +13.099 pp | [+3.182 pp, +22.860 pp] |
| P7_A3 | PC4 | 16.532% | -14.798% | +31.330 pp | [+9.878 pp, +64.346 pp] |
| P7_A3 | PC5 | 5.012% | -15.016% | +20.028 pp | [+8.330 pp, +32.785 pp] |
| P7_A3 | PC6 | 4.927% | -32.016% | +36.943 pp | [+21.977 pp, +53.773 pp] |
| P7_A3 | PC7 | 10.666% | -20.814% | +31.479 pp | [+20.931 pp, +44.482 pp] |
| P7_A3 | PC8 | 2.836% | -11.097% | +13.933 pp | [+7.614 pp, +20.773 pp] |
| SANA_AnchorProcrustes_L1 | PC1 | 12.546% | 4.478% | +8.069 pp | [+2.057 pp, +14.165 pp] |
| SANA_AnchorProcrustes_L1 | PC2 | 51.923% | 38.183% | +13.740 pp | [+7.395 pp, +21.107 pp] |
| SANA_AnchorProcrustes_L1 | PC3 | 8.416% | -2.469% | +10.884 pp | [+1.901 pp, +19.696 pp] |
| SANA_AnchorProcrustes_L1 | PC4 | 16.065% | -8.140% | +24.205 pp | [+6.209 pp, +51.797 pp] |
| SANA_AnchorProcrustes_L1 | PC5 | 5.077% | -10.829% | +15.906 pp | [+5.119 pp, +27.341 pp] |
| SANA_AnchorProcrustes_L1 | PC6 | 2.800% | -28.858% | +31.658 pp | [+16.230 pp, +48.997 pp] |
| SANA_AnchorProcrustes_L1 | PC7 | 11.662% | -20.089% | +31.751 pp | [+21.258 pp, +43.770 pp] |
| SANA_AnchorProcrustes_L1 | PC8 | 1.723% | -12.484% | +14.207 pp | [+6.792 pp, +23.804 pp] |
| Probe_A3 | PC1 | 16.358% | 8.254% | +8.104 pp | [+2.393 pp, +14.285 pp] |
| Probe_A3 | PC2 | 54.138% | 41.398% | +12.740 pp | [+8.434 pp, +17.716 pp] |
| Probe_A3 | PC3 | 14.182% | 4.234% | +9.949 pp | [+2.275 pp, +17.816 pp] |
| Probe_A3 | PC4 | 20.678% | 7.310% | +13.367 pp | [+5.582 pp, +23.410 pp] |
| Probe_A3 | PC5 | 9.005% | -2.429% | +11.433 pp | [+4.442 pp, +18.191 pp] |
| Probe_A3 | PC6 | 6.305% | -15.267% | +21.573 pp | [+13.064 pp, +29.684 pp] |
| Probe_A3 | PC7 | 9.363% | -10.174% | +19.537 pp | [+13.144 pp, +26.098 pp] |
| Probe_A3 | PC8 | 1.520% | -5.552% | +7.072 pp | [+3.494 pp, +10.802 pp] |
| SANA_AnchorProcrustes | PC1 | 16.246% | 8.123% | +8.123 pp | [+2.363 pp, +14.354 pp] |
| SANA_AnchorProcrustes | PC2 | 54.056% | 41.494% | +12.563 pp | [+8.343 pp, +17.265 pp] |
| SANA_AnchorProcrustes | PC3 | 13.932% | 4.525% | +9.407 pp | [+1.422 pp, +17.338 pp] |
| SANA_AnchorProcrustes | PC4 | 20.942% | 7.455% | +13.487 pp | [+5.698 pp, +23.509 pp] |
| SANA_AnchorProcrustes | PC5 | 8.644% | -2.002% | +10.646 pp | [+2.739 pp, +17.826 pp] |
| SANA_AnchorProcrustes | PC6 | 6.603% | -16.273% | +22.876 pp | [+14.449 pp, +30.881 pp] |
| SANA_AnchorProcrustes | PC7 | 9.585% | -10.317% | +19.901 pp | [+13.752 pp, +26.106 pp] |
| SANA_AnchorProcrustes | PC8 | 1.513% | -5.711% | +7.224 pp | [+3.607 pp, +10.960 pp] |
| Stain_32D_Control | PC1 | 14.136% | -0.399% | +14.535 pp | [+7.270 pp, +22.140 pp] |
| Stain_32D_Control | PC2 | 53.605% | 34.303% | +19.302 pp | [+12.678 pp, +27.091 pp] |
| Stain_32D_Control | PC3 | 9.849% | -4.695% | +14.544 pp | [+6.016 pp, +22.780 pp] |
| Stain_32D_Control | PC4 | 17.430% | -4.080% | +21.511 pp | [+11.842 pp, +33.810 pp] |
| Stain_32D_Control | PC5 | 1.599% | -31.628% | +33.228 pp | [+23.486 pp, +44.086 pp] |
| Stain_32D_Control | PC6 | -2.846% | -50.059% | +47.213 pp | [+33.270 pp, +62.912 pp] |
| Stain_32D_Control | PC7 | 1.689% | -31.882% | +33.571 pp | [+25.149 pp, +42.782 pp] |
| Stain_32D_Control | PC8 | -16.364% | -36.617% | +20.254 pp | [+9.287 pp, +32.870 pp] |
| SANA_StainNull_d2 | PC1 | 14.360% | 0.134% | +14.225 pp | [+7.054 pp, +21.928 pp] |
| SANA_StainNull_d2 | PC2 | 53.926% | 34.885% | +19.041 pp | [+12.273 pp, +27.152 pp] |
| SANA_StainNull_d2 | PC3 | 9.271% | -4.658% | +13.929 pp | [+4.703 pp, +22.745 pp] |
| SANA_StainNull_d2 | PC4 | 18.557% | -3.674% | +22.231 pp | [+12.333 pp, +35.311 pp] |
| SANA_StainNull_d2 | PC5 | 3.110% | -32.341% | +35.451 pp | [+23.610 pp, +49.776 pp] |
| SANA_StainNull_d2 | PC6 | -0.712% | -46.500% | +45.788 pp | [+33.091 pp, +59.916 pp] |
| SANA_StainNull_d2 | PC7 | 2.863% | -30.769% | +33.632 pp | [+25.851 pp, +42.259 pp] |
| SANA_StainNull_d2 | PC8 | -13.452% | -30.756% | +17.304 pp | [+9.213 pp, +25.567 pp] |
| SANA_StainNull | PC1 | 14.767% | 1.078% | +13.689 pp | [+6.672 pp, +21.099 pp] |
| SANA_StainNull | PC2 | 54.213% | 35.580% | +18.633 pp | [+11.895 pp, +26.750 pp] |
| SANA_StainNull | PC3 | 9.774% | -3.301% | +13.075 pp | [+4.230 pp, +21.516 pp] |
| SANA_StainNull | PC4 | 18.813% | -2.510% | +21.324 pp | [+11.879 pp, +33.777 pp] |
| SANA_StainNull | PC5 | 3.926% | -31.823% | +35.749 pp | [+23.666 pp, +50.840 pp] |
| SANA_StainNull | PC6 | 0.545% | -44.711% | +45.257 pp | [+33.325 pp, +58.261 pp] |
| SANA_StainNull | PC7 | 3.863% | -30.234% | +34.097 pp | [+25.495 pp, +43.517 pp] |
| SANA_StainNull | PC8 | -11.820% | -29.053% | +17.233 pp | [+9.564 pp, +25.136 pp] |

| Design | Mean H | 95% CI | Sister change | Matched-pool change | Gap attenuated |
|---|---:|---:|---:|---:|---:|
| P7_A3 | +21.644 pp | [+15.356 pp, +28.965 pp] | — | — | — |
| SANA_AnchorProcrustes_L1 | +18.803 pp | [+13.619 pp, +24.299 pp] | -0.299 pp [-1.644 pp, +1.083 pp] | +2.542 pp [+0.488 pp, +5.348 pp] | +2.841 pp [+0.126 pp, +6.334 pp] |
| Probe_A3 | +12.972 pp | [+10.709 pp, +15.504 pp] | — | — | — |
| SANA_AnchorProcrustes | +13.028 pp | [+10.680 pp, +15.607 pp] | -0.004 pp [-0.138 pp, +0.131 pp] | -0.060 pp [-0.284 pp, +0.195 pp] | -0.056 pp [-0.363 pp, +0.286 pp] |
| Stain_32D_Control | +25.520 pp | [+21.541 pp, +29.761 pp] | — | — | — |
| SANA_StainNull_d2 | +25.200 pp | [+21.637 pp, +29.097 pp] | +1.103 pp [+0.763 pp, +1.478 pp] | +1.422 pp [+0.312 pp, +2.451 pp] | +0.319 pp [-0.721 pp, +1.347 pp] |
| SANA_StainNull | +24.882 pp | [+21.261 pp, +28.902 pp] | +1.873 pp [+1.212 pp, +2.584 pp] | +2.510 pp [+0.882 pp, +4.024 pp] | +0.637 pp [-0.816 pp, +2.083 pp] |

## Stain perturbation

Probe status — `complete`.
- **8D_d2** — fT 19.897% vs 25.000% expected, Haar p=0.9730.
- **8D_d4** — fT 44.536% vs 50.000% expected, Haar p=0.9431.
- **32D_d2** — fT 5.155% vs 6.250% expected, Haar p=0.9321.
- **32D_d4** — fT 9.264% vs 12.500% expected, Haar p=1.0000.
- **stain enriched** — False.
- **anchor gap recovered** — {'SANA_AnchorProcrustes_L1': False, 'SANA_AnchorProcrustes': False}.
- **null gap recovered** — False.
- **repairable stain supported** — False.
- **repairable anchor shift supported** — False.

## Signed loading genes

| Outer fold | Program | Positive | Negative |
|---:|---|---|---|
| 1 | PC1 | TIMP1, CD74, COL1A1, HLA-DRA, APOE, BGN, COL1A2, VIM, FTL, SPARC | ENSG00000269028, ENSG00000255823 |
| 1 | PC2 | GNAS, DDX5, HSP90AB1, ACTG1, PTMA, FASN, H3-3B, COX6C, XBP1, B2M | IGLL5, RPL18A, AEBP1, C1QA, C3, TAGLN, ENSG00000269028, RPL13, ENSG00000255823, RPS19 |
| 1 | PC3 | ENSG00000269028, ENSG00000255823, MALAT1, ENSG00000279483, EEF1A1, RPS27, RPS8, TMSB4X, RPL35A, RPL37 | APOE, EVL, PLXNB2, TAPBP, CLDN3, ATP6V0B, FASN, SPDEF, PRDX2, CRIP2 |
| 1 | PC4 | HLA-DRA, CD74, VIM, COL1A2, B2M, COL1A1, FN1, APOE, LAPTM5, A2M | PPDPF, KRT18, AZGP1, ALDOA, FASN, NHERF1, PRSS8, KRT8, __ambiguous[ENSG00000124614+ENSG00000270800], MUC1 |
| 1 | PC5 | ENSG00000269028, ENSG00000255823, MALAT1, BEST1, B2M, CD81, ATP6AP1, GNAS, GUK1, ACTN4 | RPL32, __ambiguous[ENSG00000254772+ENSG00000255508], RPS11, EEF2, RPL11, CD63, RPS4X, UBC, RPL3, RPS10 |
| 1 | PC6 | MZT2A, MZT2B, ENSG00000279483, NBEAL1, ENSG00000279274, BEST1, RPL24, ATG10, RPL12, RPS3A | FTH1, ENO1, SNHG25, TMSB4X, IFITM3, CFL1, UBC, S100A11, GRN, PPDPF |
| 1 | PC7 | COL1A2, COL1A1, SPARC, FN1, AEBP1, BGN, ENSG00000272196, ENSG00000203812, TAGLN, XBP1 | C3, HLA-C, HLA-A, HLA-E, HLA-B, B2M, __ambiguous[ENSG00000177576+ENSG00000265681+ENSG00000215472], GUK1, GNAS, __ambiguous[ENSG00000185885+ENSG00000185201] |
| 1 | PC8 | MZT2A, MZT2B, UBC, FTH1, IGFBP4, PPDPF, EEF2, RPL14, TIMP1, RPS4X | ENSG00000272196, ENSG00000203812, NBEAL1, COX6B1, RPL12, BEST1, VIM, PRDX2, CHCHD2, C4B |
| 2 | PC1 | CD74, VIM, HLA-DRA, TIMP1, COL1A2, LAPTM5, BGN, SPARC, APOE, COL1A1 | ENSG00000269028 |
| 2 | PC2 | GNAS, ACTG1, DDX5, PTMA, HSP90AB1, H3-3B, FASN, B2M, XBP1, COX6C | IGLL5, AEBP1, RPL18A, C1QA, C3, CTSD, TAGLN, SSR4, BGN, RPL28 |
| 2 | PC3 | ENSG00000269028, ENSG00000255823, VIM, MALAT1, B2M, HLA-DRA, TMSB4X, CD74, TPT1, RPS3A | PRSS8, SDC1, SPDEF, FASN, PRDX2, NHERF1, KRT8, ERBB2, MUC1, CLDN3 |
| 2 | PC4 | HLA-DRA, COL1A2, FN1, APOE, COL1A1, CD74, VIM, B2M, LAPTM5, SPARC | ENSG00000269028, ENSG00000255823, KRT18, PPDPF, ENO1, __ambiguous[ENSG00000254772+ENSG00000255508], __ambiguous[ENSG00000124614+ENSG00000270800], RPLP0, RPS10, AZGP1 |
| 2 | PC5 | ENSG00000269028, ENSG00000255823, BEST1, MALAT1, COL1A2, ATP5F1E, S100A9, FN1, PABPC1, PRSS8 | __ambiguous[ENSG00000262526+ENSG00000170296], RPS11, RPL32, EEF2, SNHG25, __ambiguous[ENSG00000254772+ENSG00000255508], UBC, RPS4X, ENO1, C3 |
| 2 | PC6 | COL1A2, COL1A1, FN1, SPARC, AEBP1, BGN, TAGLN, ENSG00000203812, ENSG00000272196, __ambiguous[ENSG00000262526+ENSG00000170296] | HLA-B, HLA-A, HLA-C, HLA-E, IFI27, C1QA, HLA-DRA, B2M, IGLL5, CD74 |
| 2 | PC7 | ENSG00000269028, ENSG00000255823, __ambiguous[ENSG00000262526+ENSG00000170296], IFITM3, IFI27, TMSB4X, FTH1, ENO1, S100A11, CFL1 | NBEAL1, ENSG00000279483, GAS5, ENSG00000279274, RPL12, RPL5, RPL7, RPS3A, RPS27, MZT2A |
| 2 | PC8 | ENSG00000272196, ENSG00000203812, HLA-DRA, APOC1, HLA-C, CTSB, PPP1CA, BEST1, HLA-B, LGALS3BP | MZT2A, MZT2B, COL1A2, KRT8, TAGLN, POLR2L, SPARC, COL1A1, XBP1, MALAT1 |
| 3 | PC1 | APOE, TIMP1, COL1A2, FN1, CD74, SPARC, COL1A1, HLA-DRA, FTL, BEST1 | ENSG00000269028, ENSG00000255823 |
| 3 | PC2 | GNAS, HSP90AB1, DDX5, ACTG1, H3-3B, FASN, B2M, PTMA, XBP1, SLC39A6 | IGLL5, ENSG00000269028, C3, AEBP1, ENSG00000255823, RPL18A, RPL13, TAGLN, CTSD, RPL35 |
| 3 | PC3 | ENSG00000269028, ENSG00000255823, MALAT1, B2M, VIM, TMSB4X, ENSG00000279483, TPT1, RPS8, RPS27 | EVL, MUC1, PRSS8, ATP6AP1, EDF1, PRDX2, APOE, SPDEF, STARD10, FASN |
| 3 | PC4 | HLA-DRA, APOE, COL1A2, CD74, FN1, VIM, COL1A1, A2M, C3, LAPTM5 | ENSG00000269028, ENSG00000255823, MALAT1, ALDOA, PPDPF, MUC1, KRT18, FASN, AZGP1, KRT19 |
| 3 | PC5 | ENSG00000269028, ENSG00000255823, MALAT1, FN1, COL1A2, B2M, BEST1, COL1A1, IFI27, SPARC | RPL32, RPL7A, __ambiguous[ENSG00000254772+ENSG00000255508], RPL11, RPS11, RPL3, __ambiguous[ENSG00000262526+ENSG00000170296], RPS3A, RPS4X, EEF2 |
| 3 | PC6 | COL1A2, COL1A1, FN1, SPARC, AEBP1, TAGLN, BGN, MYL9, SDC1, MALAT1 | HLA-B, HLA-A, HLA-C, IFI27, HLA-E, CD74, C1QA, IFI6, B2M, __ambiguous[ENSG00000185885+ENSG00000185201] |
| 3 | PC7 | __ambiguous[ENSG00000262526+ENSG00000170296], PPDPF, IFITM3, UBC, ENO1, FTH1, UBB, S100A11, SNHG25, RPS11 | MZT2A, NBEAL1, NDUFA13, MZT2B, ENSG00000279483, ENSG00000279274, BEST1, __ambiguous[ENSG00000258674+ENSG00000186010], PRSS8, RPL24 |
| 3 | PC8 | MZT2A, MZT2B, ENSG00000255823, ENSG00000269028, __ambiguous[ENSG00000262526+ENSG00000170296], FTH1, UBC, SNHG25, H1-10, SPARC | GUK1, NDUFA13, MALAT1, ATP6AP1, ELOB, EIF4G1, __ambiguous[ENSG00000258674+ENSG00000186010], GNAS, COX6B1, TAPBP |
| 4 | PC1 | TIMP1, CD74, HLA-DRA, APOE, COL1A1, COL1A2, FN1, SPARC, VIM, BEST1 | ENSG00000269028, ENSG00000255823 |
| 4 | PC2 | GNAS, ACTG1, DDX5, HSP90AB1, PTMA, FASN, H3-3B, XBP1, PTPRF, ATP1A1 | IGLL5, C1QA, C3, AEBP1, ENSG00000269028, TAGLN, RPL18A, ENSG00000255823, CTSD, BGN |
| 4 | PC3 | ENSG00000269028, ENSG00000255823, MALAT1, VIM, TPT1, B2M, RPS8, ENSG00000279483, RPL37, RPS27 | PRSS8, APOE, EVL, CLDN3, PRDX2, TAPBP, SPDEF, PLXNB2, ATP6AP1, MUC1 |
| 4 | PC4 | HLA-DRA, COL1A2, FN1, VIM, CD74, COL1A1, APOE, B2M, SPARC, LAPTM5 | ENSG00000269028, ENSG00000255823, AZGP1, PPDPF, KRT18, ALDOA, KRT19, ELOB, KRT8, MUC1 |
| 4 | PC5 | ENSG00000269028, ENSG00000255823, MALAT1, FN1, BEST1, COL1A2, SPARC, COL1A1, B2M, S100A9 | RPL32, __ambiguous[ENSG00000254772+ENSG00000255508], RPS11, __ambiguous[ENSG00000262526+ENSG00000170296], C3, RPS4X, RPL3, RPL11, EEF2, RPS25 |
| 4 | PC6 | COL1A2, COL1A1, FN1, SPARC, AEBP1, BGN, __ambiguous[ENSG00000262526+ENSG00000170296], TAGLN, MYL9, SDC1 | HLA-B, HLA-A, HLA-C, IFI6, HLA-E, IFI27, __ambiguous[ENSG00000185885+ENSG00000185201], ISG15, B2M, HLA-DRA |
| 4 | PC7 | __ambiguous[ENSG00000262526+ENSG00000170296], FTH1, IFITM3, ENO1, S100A11, SNHG25, UBC, CFL1, PPDPF, GRN | ENSG00000279483, NBEAL1, MZT2A, MZT2B, ENSG00000279274, BEST1, RPL24, NDUFA13, RPS27, RPL12 |
| 4 | PC8 | MZT2A, MZT2B, TIMP1, HSPB1, MALAT1, SPARC, H1-10, COL1A2, KRT8, DDX5 | ENSG00000272196, ENSG00000203812, APOC1, GUK1, BEST1, RPL38, PPP1CA, NHERF1, RPL5, LGALS3BP |
| 5 | PC1 | HLA-DRA, TIMP1, CD74, RPS27A, VIM, COL1A1, COL1A2, FN1, RPS17, APOE | ENSG00000269028, ENSG00000255823 |
| 5 | PC2 | GNAS, HSP90AB1, ACTG1, DDX5, PTMA, FASN, H3-3B, XBP1, B2M, TUBA1B | IGLL5, C3, RPL18A, AEBP1, ENSG00000269028, C1QA, ENSG00000255823, RPL13, RPL35, RPLP1 |
| 5 | PC3 | ENSG00000269028, ENSG00000255823, MALAT1, B2M, TMSB4X, VIM, TPT1, RPS8, RPS27, RPS3A | PRSS8, SPDEF, MUC1, CLDN3, ATP6AP1, ENSG00000272196, PRDX2, EDF1, STARD10, __ambiguous[ENSG00000258674+ENSG00000186010] |
| 5 | PC4 | HLA-DRA, APOE, CD74, COL1A2, VIM, LAPTM5, COL1A1, FN1, B2M, C1QA | ENSG00000269028, ENSG00000255823, KRT18, PPDPF, ENO1, AZGP1, ALDOA, KRT19, MALAT1, __ambiguous[ENSG00000124614+ENSG00000270800] |
| 5 | PC5 | ENSG00000269028, ENSG00000255823, BEST1, MALAT1, NDUFA13, COL1A2, B2M, __ambiguous[ENSG00000258674+ENSG00000186010], S100A9, BST2 | __ambiguous[ENSG00000262526+ENSG00000170296], RPS11, EEF2, UBC, RPL32, __ambiguous[ENSG00000254772+ENSG00000255508], RPS4X, FTH1, ENO1, SNHG25 |
| 5 | PC6 | COL1A1, FN1, COL1A2, ENSG00000269028, __ambiguous[ENSG00000262526+ENSG00000170296], ENSG00000255823, FTH1, AEBP1, BGN, ENO1 | NBEAL1, RPS24, RPS27A, RPL12, RPL9, RPL24, RPL34, RPS3A, HLA-B, IGLL5 |
| 5 | PC7 | COL1A2, ENSG00000203812, ENSG00000272196, FN1, COL1A1, ENSG00000279483, RPL5, NBEAL1, LMAN2, BEST1 | IFI27, HLA-A, HLA-B, HLA-C, IFITM3, TIMP1, __ambiguous[ENSG00000185885+ENSG00000185201], IFI6, ENSG00000255823, ENSG00000269028 |
| 5 | PC8 | ENSG00000272196, ENSG00000203812, IFITM3, __ambiguous[ENSG00000185885+ENSG00000185201], HLA-C, UBC, TMSB4X, FTH1, ENSG00000255823, HLA-B | MALAT1, COL1A2, COL1A1, FN1, ENSG00000279274, ENSG00000279483, DDX5, POLR2L, XBP1, RPS5 |
