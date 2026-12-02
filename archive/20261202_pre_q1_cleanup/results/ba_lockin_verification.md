# HELIX B ∘ A local lock-in verification

Status **complete**

Elapsed 12257.1 s on NVIDIA GeForce RTX 4060 Laptop GPU.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Panels | E5 rankings exclude all P3 sentinels before scoring eligible genes. Equal patient weight over complete coarse groups. E2 uses the cohort-fixed top 250 shared breast assay genes, ranked on all STNet, and A v3's stratified 200/50 split. E2 STNet OOF results are conditional on this cohort-wide panel choice. |
| Morphology | Seed-42 QR projection, token RMS 1, FP16 storage; full frozen CLS to a distinct learned 64d linear map per E5 arm. Absolute physical Fourier coordinates use 16 fixed random frequencies. The two Sheaf updates each use one edge hop, requiring a two-hop receptive field when tiled. Full-section max degree fixes the diffusion step across tiles. |
| E5 objective | 10 epochs of coarse negative binomial with identical count-only supervision, AdamW lr .002, weight decay 1e-4, clip 5, cosine schedule, dispersion initialized at 5. One short inner patient holdout (20%, 6 epochs); No_2A uses inner spatial cross-fit across two disjoint sets of quadrants. Predicted parent totals provide the only calibration mass. |
| E5 anchor fit | Eight NMF components from positive training-coarse RNA fractions, with 1e-6 positivity floor; use original v2 orthogonal decoder with FP32 training and FP64 evaluation. All neural controls use the same 32d Fourier coordinates. |
| E5 output | Relative FP64 capture error uses max(1, abs(parent counts)). Uniform / tau=0 is reported per model with its predicted totals; the Ridge Uniform_Split is an additional matched-input ridge control. STNet confidence intervals use 10,000 paired patient bootstraps with seed 42. |
| E2 objective | 30 epochs, A v3 frozen 64d token projection, cosine schedule and patient batches at lr .0015. A v3 training retains its original TTT, structural loss and open-gene transfer. DeepSpot uses CGL for seen genes and the same public prior through weight-space KRR for unseen genes. CV ensembles average aligned log-CPM predictions. |
| E6 optimization | All four neural arms see identical 24 x 4 x 8 batches for 600 cosine AdamW steps at lr .002, decay 1e-4, clip 5, three state members. Shared loss weights are absolute state 1, abundance invariance 2, state delta 1, clean-spectrum CE .25, and target share .5. A shared donor-balanced mixture bank includes real N=10/N=20 count mixtures and Dirichlet-multinomial augmentation. Factor assignments supply the training state, and finite-cell mixtures supervise share from realized RNA mass. |
| E6 basis | 32 PCA directions or 12 generalized target-SNR directions in the FP64 nuisance kernel. SNR uses the target second moment and diagonal variance estimated from training target cells. Conditional exact decoder uses fast FP32 during fitting and FP64 for numerical audit. Raw and exponential controls use the same input spectra. |
| E6 queries | 32 paired held-donor regions per condition. Standard and FCGR stress use real-cell endpoint pools combined by design-panel RNA share. Single-spot N=10 and N=20 sum integer counts of cells sampled with replacement and use realized target-stim RNA share as truth. State scoring uses the intersection of all arms' support and truth support, with denominator floor .025. |
| Cascade | Add paired, patient-balanced, whole-vector STNet OOF compositional residuals at scales .25, .5 and 1; use identical perturbations for every arm and across factorial conditions. Clip nonnegative and close on the same panel. Reconstructed pure-RNA mixture and H&E residual are measured on different tissues. |
| Budget | 10 E5 epochs, 30 E2 epochs, 600 E6 steps, 32 groups per E5 tile, 8 torch threads. |
| Reconstruction | The audited implementation's published 250-gene screening sets fix the assay universe per fold. Sentinels are excluded before ranking within those sets. The unrestricted GSE-measurable candidate universe is larger than 250. |
| Cascade_panel | intersection |

## Real donor-fold rank audit

88 spatial-fold × donor-fold pairs.

| E5 split | Pairs | Nullity range | Endpoint ranks | Condition range |
| --- | --- | --- | --- | --- |
| STNet_1 | 8 | 147–147 | [2] | 1.564–2.130 |
| STNet_2 | 8 | 147–147 | [2] | 1.490–1.972 |
| STNet_3 | 8 | 147–147 | [2] | 2.085–2.690 |
| STNet_4 | 8 | 147–147 | [2] | 1.461–2.089 |
| STNet_5 | 8 | 147–147 | [2] | 1.512–2.059 |
| HER2ST_A1_D1 | 8 | 147–147 | [2] | 1.442–2.018 |
| No_2A_Q1 | 8 | 141–141 | [2] | 2.837–3.933 |
| No_2A_Q2 | 8 | 141–141 | [2] | 2.844–3.928 |
| No_2A_Q3 | 8 | 139–139 | [2] | 2.722–3.845 |
| No_2A_Q4 | 8 | 140–140 | [2] | 2.932–3.721 |
| selected_cascade_panel | 8 | 108–108 | [2] | 2.133–2.872 |

## Lock-In Test 1 · E5 matched cross-fit calibration

### STNet

| Unit | Arm | within_pcc | within_rmse | top8_within_pcc | conservation_relative_error |
| --- | --- | --- | --- | --- | --- |
| macro | Uniform_Split | NA | 0.47716 | NA | 0 |
| macro | iStar_Style_SumMIL/raw | 0.051339 | 0.50485 | 0.085964 | 4.7049e-15 |
| macro | iStar_Style_SumMIL/calibrated | 0.051415 | 0.48159 | 0.086477 | 7.1003e-15 |
| macro | iStar_Style_SumMIL/tau0_uniform | NA | 0.47716 | NA | 4.8054e-15 |
| macro | DeepSpot_Style_CoarseAgg/raw | 0.052112 | 0.50414 | 0.088081 | 4.3018e-15 |
| macro | DeepSpot_Style_CoarseAgg/calibrated | 0.052131 | 0.48167 | 0.088602 | 5.0179e-15 |
| macro | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.47716 | NA | 5.0762e-15 |
| macro | HELIX_BA_FreeHead/raw | 0.051985 | 0.48271 | 0.071558 | 3.9383e-15 |
| macro | HELIX_BA_FreeHead/calibrated | 0.051953 | 0.47793 | 0.071601 | 3.9058e-15 |
| macro | HELIX_BA_FreeHead/tau0_uniform | NA | 0.47716 | NA | 3.991e-15 |
| macro | HELIX_BA_OrthProto/raw | 0.050416 | 0.48448 | 0.065037 | 4.4519e-15 |
| macro | HELIX_BA_OrthProto/calibrated | 0.050448 | 0.4784 | 0.065216 | 4.1105e-15 |
| macro | HELIX_BA_OrthProto/tau0_uniform | NA | 0.47716 | NA | 3.86e-15 |

### HER2ST

| Unit | Arm | within_pcc | within_rmse | top8_within_pcc | conservation_relative_error |
| --- | --- | --- | --- | --- | --- |
| macro | Uniform_Split | NA | 0.48168 | NA | 0 |
| macro | iStar_Style_SumMIL/raw | 0.12144 | 0.49956 | 0.08605 | 3.4128e-15 |
| macro | iStar_Style_SumMIL/calibrated | 0.12048 | 0.48175 | 0.085004 | 3.2792e-15 |
| macro | iStar_Style_SumMIL/tau0_uniform | NA | 0.48168 | NA | 3.4694e-15 |
| macro | DeepSpot_Style_CoarseAgg/raw | 0.12444 | 0.49927 | 0.07435 | 3.5353e-15 |
| macro | DeepSpot_Style_CoarseAgg/calibrated | 0.12328 | 0.48125 | 0.072902 | 3.4128e-15 |
| macro | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.48168 | NA | 3.8365e-15 |
| macro | HELIX_BA_FreeHead/raw | 0.12465 | 0.48131 | 0.055815 | 3.6896e-15 |
| macro | HELIX_BA_FreeHead/calibrated | 0.12416 | 0.47872 | 0.05562 | 3.5608e-15 |
| macro | HELIX_BA_FreeHead/tau0_uniform | NA | 0.48168 | NA | 3.4516e-15 |
| macro | HELIX_BA_OrthProto/raw | 0.11576 | 0.48246 | 0.038831 | 3.3456e-15 |
| macro | HELIX_BA_OrthProto/calibrated | 0.11499 | 0.47919 | 0.038666 | 3.2178e-15 |
| macro | HELIX_BA_OrthProto/tau0_uniform | NA | 0.48168 | NA | 4.1747e-15 |
| A1 | Uniform_Split | NA | 0.48553 | NA | 0 |
| A1 | iStar_Style_SumMIL/raw | 0.049078 | 0.51672 | 0.073994 | 3.4128e-15 |
| A1 | iStar_Style_SumMIL/calibrated | 0.049357 | 0.4939 | 0.07296 | 2.974e-15 |
| A1 | iStar_Style_SumMIL/tau0_uniform | NA | 0.48553 | NA | 3.4694e-15 |
| A1 | DeepSpot_Style_CoarseAgg/raw | 0.06241 | 0.51663 | 0.089071 | 3.4701e-15 |
| A1 | DeepSpot_Style_CoarseAgg/calibrated | 0.062622 | 0.4928 | 0.086738 | 3.3579e-15 |
| A1 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.48553 | NA | 3.3028e-15 |
| A1 | HELIX_BA_FreeHead/raw | 0.053074 | 0.49099 | 0.057999 | 3.1792e-15 |
| A1 | HELIX_BA_FreeHead/calibrated | 0.053179 | 0.48763 | 0.058154 | 3.5608e-15 |
| A1 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.48553 | NA | 3.3813e-15 |
| A1 | HELIX_BA_OrthProto/raw | 0.052902 | 0.49144 | 0.037948 | 3.0632e-15 |
| A1 | HELIX_BA_OrthProto/calibrated | 0.053048 | 0.48724 | 0.038085 | 3.0037e-15 |
| A1 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.48553 | NA | 4.1747e-15 |
| B1 | Uniform_Split | NA | 0.44291 | NA | 0 |
| B1 | iStar_Style_SumMIL/raw | 0.12541 | 0.45557 | 0.043725 | 3.3233e-15 |
| B1 | iStar_Style_SumMIL/calibrated | 0.12337 | 0.44201 | 0.041797 | 3.0623e-15 |
| B1 | iStar_Style_SumMIL/tau0_uniform | NA | 0.44291 | NA | 3.1523e-15 |
| B1 | DeepSpot_Style_CoarseAgg/raw | 0.1283 | 0.45376 | 0.059177 | 3.5353e-15 |
| B1 | DeepSpot_Style_CoarseAgg/calibrated | 0.12655 | 0.44117 | 0.056745 | 3.4128e-15 |
| B1 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.44291 | NA | 3.3198e-15 |
| B1 | HELIX_BA_FreeHead/raw | 0.16411 | 0.43898 | 0.072775 | 3.6129e-15 |
| B1 | HELIX_BA_FreeHead/calibrated | 0.1632 | 0.43722 | 0.072126 | 2.9537e-15 |
| B1 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.44291 | NA | 3.3417e-15 |
| B1 | HELIX_BA_OrthProto/raw | 0.16062 | 0.43883 | 0.081731 | 3.3435e-15 |
| B1 | HELIX_BA_OrthProto/calibrated | 0.15789 | 0.43741 | 0.080594 | 3.0771e-15 |
| B1 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.44291 | NA | 3.3393e-15 |
| C1 | Uniform_Split | NA | 0.52034 | NA | 0 |
| C1 | iStar_Style_SumMIL/raw | 0.17192 | 0.5295 | 0.13381 | 3.0992e-15 |
| C1 | iStar_Style_SumMIL/calibrated | 0.17099 | 0.51416 | 0.13343 | 2.8085e-15 |
| C1 | iStar_Style_SumMIL/tau0_uniform | NA | 0.52034 | NA | 3.0263e-15 |
| C1 | DeepSpot_Style_CoarseAgg/raw | 0.19338 | 0.52666 | 0.073946 | 2.8478e-15 |
| C1 | DeepSpot_Style_CoarseAgg/calibrated | 0.19172 | 0.51161 | 0.073499 | 3.1962e-15 |
| C1 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.52034 | NA | 3.8365e-15 |
| C1 | HELIX_BA_FreeHead/raw | 0.14515 | 0.51686 | 0.0488 | 2.9388e-15 |
| C1 | HELIX_BA_FreeHead/calibrated | 0.14467 | 0.51512 | 0.048693 | 3.4529e-15 |
| C1 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.52034 | NA | 2.8456e-15 |
| C1 | HELIX_BA_OrthProto/raw | 0.11626 | 0.52106 | -0.0013812 | 3.1576e-15 |
| C1 | HELIX_BA_OrthProto/calibrated | 0.1161 | 0.51758 | -0.0014057 | 2.9983e-15 |
| C1 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.52034 | NA | 2.8446e-15 |
| D1 | Uniform_Split | NA | 0.47795 | NA | 0 |
| D1 | iStar_Style_SumMIL/raw | 0.13934 | 0.49646 | 0.092671 | 3.0748e-15 |
| D1 | iStar_Style_SumMIL/calibrated | 0.13821 | 0.47694 | 0.091828 | 3.2792e-15 |
| D1 | iStar_Style_SumMIL/tau0_uniform | NA | 0.47795 | NA | 3.332e-15 |
| D1 | DeepSpot_Style_CoarseAgg/raw | 0.11368 | 0.50003 | 0.075207 | 3.2569e-15 |
| D1 | DeepSpot_Style_CoarseAgg/calibrated | 0.11225 | 0.4794 | 0.074624 | 3.2181e-15 |
| D1 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.47795 | NA | 3.393e-15 |
| D1 | HELIX_BA_FreeHead/raw | 0.13628 | 0.47841 | 0.043684 | 3.6896e-15 |
| D1 | HELIX_BA_FreeHead/calibrated | 0.13559 | 0.47491 | 0.043504 | 3.1173e-15 |
| D1 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.47795 | NA | 3.4516e-15 |
| D1 | HELIX_BA_OrthProto/raw | 0.13325 | 0.47849 | 0.037025 | 3.3456e-15 |
| D1 | HELIX_BA_OrthProto/calibrated | 0.13291 | 0.47454 | 0.03739 | 3.2178e-15 |
| D1 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.47795 | NA | 3.4224e-15 |

### No_2A

| Unit | Arm | within_pcc | within_rmse | top8_within_pcc | conservation_relative_error |
| --- | --- | --- | --- | --- | --- |
| macro | Uniform_Split | NA | 0.36804 | NA | 0 |
| macro | iStar_Style_SumMIL/raw | 0.311 | 0.36438 | 0.075601 | 2.2518e-15 |
| macro | iStar_Style_SumMIL/calibrated | 0.31097 | 0.36139 | 0.074737 | 2.2518e-15 |
| macro | iStar_Style_SumMIL/tau0_uniform | NA | 0.36804 | NA | 2.2163e-15 |
| macro | DeepSpot_Style_CoarseAgg/raw | 0.31538 | 0.36394 | 0.083793 | 2.4145e-15 |
| macro | DeepSpot_Style_CoarseAgg/calibrated | 0.31536 | 0.36054 | 0.083546 | 2.3769e-15 |
| macro | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.36804 | NA | 2.6745e-15 |
| macro | HELIX_BA_FreeHead/raw | 0.32282 | 0.34882 | 0.097913 | 2.5035e-15 |
| macro | HELIX_BA_FreeHead/calibrated | 0.32283 | 0.34897 | 0.097891 | 2.5035e-15 |
| macro | HELIX_BA_FreeHead/tau0_uniform | NA | 0.36804 | NA | 2.2978e-15 |
| macro | HELIX_BA_OrthProto/raw | 0.33618 | 0.34773 | 0.11526 | 2.8275e-15 |
| macro | HELIX_BA_OrthProto/calibrated | 0.33609 | 0.34709 | 0.11439 | 2.8275e-15 |
| macro | HELIX_BA_OrthProto/tau0_uniform | NA | 0.36804 | NA | 2.9274e-15 |
| No_2A_Q1 | Uniform_Split | NA | 0.34812 | NA | 0 |
| No_2A_Q1 | iStar_Style_SumMIL/raw | 0.42714 | 0.33399 | 0.0010207 | 2.1673e-15 |
| No_2A_Q1 | iStar_Style_SumMIL/calibrated | 0.42703 | 0.32205 | -0.0024351 | 2.2179e-15 |
| No_2A_Q1 | iStar_Style_SumMIL/tau0_uniform | NA | 0.34812 | NA | 2.0462e-15 |
| No_2A_Q1 | DeepSpot_Style_CoarseAgg/raw | 0.42375 | 0.3347 | 0.085118 | 2.4145e-15 |
| No_2A_Q1 | DeepSpot_Style_CoarseAgg/calibrated | 0.42369 | 0.32108 | 0.08413 | 2.2966e-15 |
| No_2A_Q1 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.34812 | NA | 2.4515e-15 |
| No_2A_Q1 | HELIX_BA_FreeHead/raw | 0.41795 | 0.31627 | 0.13414 | 2.1215e-15 |
| No_2A_Q1 | HELIX_BA_FreeHead/calibrated | 0.41798 | 0.3169 | 0.13406 | 2.0811e-15 |
| No_2A_Q1 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.34812 | NA | 2.0396e-15 |
| No_2A_Q1 | HELIX_BA_OrthProto/raw | 0.44028 | 0.31501 | 0.20099 | 2.1705e-15 |
| No_2A_Q1 | HELIX_BA_OrthProto/calibrated | 0.4399 | 0.31264 | 0.1975 | 2.0608e-15 |
| No_2A_Q1 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.34812 | NA | 2.1697e-15 |
| No_2A_Q2 | Uniform_Split | NA | 0.33791 | NA | 0 |
| No_2A_Q2 | iStar_Style_SumMIL/raw | 0.25522 | 0.36317 | 0.092408 | 2.1246e-15 |
| No_2A_Q2 | iStar_Style_SumMIL/calibrated | 0.25522 | 0.36317 | 0.092408 | 2.1246e-15 |
| No_2A_Q2 | iStar_Style_SumMIL/tau0_uniform | NA | 0.33791 | NA | 2.2058e-15 |
| No_2A_Q2 | DeepSpot_Style_CoarseAgg/raw | 0.26379 | 0.36246 | 0.090637 | 2.3769e-15 |
| No_2A_Q2 | DeepSpot_Style_CoarseAgg/calibrated | 0.26379 | 0.36246 | 0.090637 | 2.3769e-15 |
| No_2A_Q2 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.33791 | NA | 2.6745e-15 |
| No_2A_Q2 | HELIX_BA_FreeHead/raw | 0.24008 | 0.33527 | 0.098946 | 2.5035e-15 |
| No_2A_Q2 | HELIX_BA_FreeHead/calibrated | 0.24008 | 0.33527 | 0.098946 | 2.5035e-15 |
| No_2A_Q2 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.33791 | NA | 2.2706e-15 |
| No_2A_Q2 | HELIX_BA_OrthProto/raw | 0.22967 | 0.33394 | -0.0043262 | 2.2503e-15 |
| No_2A_Q2 | HELIX_BA_OrthProto/calibrated | 0.22966 | 0.33374 | -0.0043369 | 2.2866e-15 |
| No_2A_Q2 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.33791 | NA | 1.9922e-15 |
| No_2A_Q3 | Uniform_Split | NA | 0.408 | NA | 0 |
| No_2A_Q3 | iStar_Style_SumMIL/raw | 0.34328 | 0.38841 | 0.15693 | 2.2384e-15 |
| No_2A_Q3 | iStar_Style_SumMIL/calibrated | 0.34328 | 0.38841 | 0.15693 | 2.2384e-15 |
| No_2A_Q3 | iStar_Style_SumMIL/tau0_uniform | NA | 0.408 | NA | 2.2163e-15 |
| No_2A_Q3 | DeepSpot_Style_CoarseAgg/raw | 0.35547 | 0.38698 | 0.15744 | 2.2205e-15 |
| No_2A_Q3 | DeepSpot_Style_CoarseAgg/calibrated | 0.35547 | 0.38698 | 0.15744 | 2.2205e-15 |
| No_2A_Q3 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.408 | NA | 2.5298e-15 |
| No_2A_Q3 | HELIX_BA_FreeHead/raw | 0.376 | 0.37806 | 0.15425 | 2.1054e-15 |
| No_2A_Q3 | HELIX_BA_FreeHead/calibrated | 0.376 | 0.37806 | 0.15425 | 2.1054e-15 |
| No_2A_Q3 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.408 | NA | 2.0591e-15 |
| No_2A_Q3 | HELIX_BA_OrthProto/raw | 0.41726 | 0.37655 | 0.14817 | 2.8275e-15 |
| No_2A_Q3 | HELIX_BA_OrthProto/calibrated | 0.41726 | 0.37655 | 0.14817 | 2.8275e-15 |
| No_2A_Q3 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.408 | NA | 2.9274e-15 |
| No_2A_Q4 | Uniform_Split | NA | 0.37815 | NA | 0 |
| No_2A_Q4 | iStar_Style_SumMIL/raw | 0.21836 | 0.37194 | 0.05205 | 2.2518e-15 |
| No_2A_Q4 | iStar_Style_SumMIL/calibrated | 0.21836 | 0.37194 | 0.05205 | 2.2518e-15 |
| No_2A_Q4 | iStar_Style_SumMIL/tau0_uniform | NA | 0.37815 | NA | 2.2073e-15 |
| No_2A_Q4 | DeepSpot_Style_CoarseAgg/raw | 0.21851 | 0.37165 | 0.0019762 | 2.0419e-15 |
| No_2A_Q4 | DeepSpot_Style_CoarseAgg/calibrated | 0.21851 | 0.37165 | 0.0019762 | 2.0419e-15 |
| No_2A_Q4 | DeepSpot_Style_CoarseAgg/tau0_uniform | NA | 0.37815 | NA | 2.4169e-15 |
| No_2A_Q4 | HELIX_BA_FreeHead/raw | 0.25726 | 0.36566 | 0.0043087 | 2.1993e-15 |
| No_2A_Q4 | HELIX_BA_FreeHead/calibrated | 0.25726 | 0.36566 | 0.0043087 | 2.1993e-15 |
| No_2A_Q4 | HELIX_BA_FreeHead/tau0_uniform | NA | 0.37815 | NA | 2.2978e-15 |
| No_2A_Q4 | HELIX_BA_OrthProto/raw | 0.25753 | 0.36542 | 0.11622 | 2.2025e-15 |
| No_2A_Q4 | HELIX_BA_OrthProto/calibrated | 0.25753 | 0.36542 | 0.11622 | 2.2025e-15 |
| No_2A_Q4 | HELIX_BA_OrthProto/tau0_uniform | NA | 0.37815 | NA | 2.31e-15 |

### STNet paired patient bootstrap

| Difference | Patients | Mean | 95% CI |
| --- | --- | --- | --- |
| HELIX_BA_FreeHead vs iStar_Style_SumMIL / within_pcc | 23 | 0.00053751 | -0.0050804, 0.0062632 |
| HELIX_BA_FreeHead vs iStar_Style_SumMIL / within_rmse | 23 | -0.0036577 | -0.004821, -0.0025244 |
| HELIX_BA_FreeHead vs DeepSpot_Style_CoarseAgg / within_pcc | 23 | -0.00017858 | -0.0057585, 0.0054225 |
| HELIX_BA_FreeHead vs DeepSpot_Style_CoarseAgg / within_rmse | 23 | -0.0037399 | -0.0049234, -0.0026101 |
| HELIX_BA_OrthProto vs iStar_Style_SumMIL / within_pcc | 23 | -0.00096661 | -0.0060909, 0.0039727 |
| HELIX_BA_OrthProto vs iStar_Style_SumMIL / within_rmse | 23 | -0.0031899 | -0.0041868, -0.002206 |
| HELIX_BA_OrthProto vs DeepSpot_Style_CoarseAgg / within_pcc | 23 | -0.0016827 | -0.0068015, 0.0033066 |
| HELIX_BA_OrthProto vs DeepSpot_Style_CoarseAgg / within_rmse | 23 | -0.0032721 | -0.0042899, -0.002283 |

## Lock-In Test 2 · A-engine generalization

### STNet_OOF

| Unit | Arm | E1_pcc | E1_program_feve | E1_mse | E2_edge_r | E2_beta_cal | E4_mantel_r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| macro | DeepSpot_Style_SubSpot | 0.12765 | 0.065714 | 13.607 | 274.17 | 0.79877 | 0.17698 |
| macro | HELIX_A_v3_Dropout0 | 0.12774 | 0.065599 | 13.467 | -1520.4 | 0.81896 | 0.21095 |
| macro | HELIX_A_v3_Dropout02 | 0.12704 | 0.066048 | 13.481 | -1609 | 0.80162 | 0.2104 |
| macro | HELIX_A_IdentityMaps | 0.12686 | 0.066495 | 13.475 | -1594.4 | 0.85504 | 0.21088 |

### HER2ST

| Unit | Arm | E1_pcc | E1_program_feve | E1_mse | E2_edge_r | E2_beta_cal | E4_mantel_r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| macro | DeepSpot_Style_SubSpot/all_STNet_refit | 0.18322 | 0.044552 | 11.863 | 0.32505 | 1.1413 | 0.26 |
| macro | HELIX_A_v3_Dropout0/all_STNet_refit | 0.17919 | 0.087656 | 11.947 | 0.34806 | 1.1632 | 0.30619 |
| macro | HELIX_A_v3_Dropout02/all_STNet_refit | 0.18049 | 0.088651 | 11.919 | 0.34716 | 1.1668 | 0.3172 |
| macro | HELIX_A_IdentityMaps/all_STNet_refit | 0.18354 | 0.088809 | 11.874 | 0.31678 | 1.1528 | 0.31406 |
| macro | DeepSpot_Style_SubSpot/CV5_ensemble | 0.2012 | 0.078778 | 11.974 | 0.34546 | 1.3255 | 0.27742 |
| macro | HELIX_A_v3_Dropout0/CV5_ensemble | 0.19754 | 0.081347 | 12.049 | 0.36098 | 1.2669 | 0.29764 |
| macro | HELIX_A_v3_Dropout02/CV5_ensemble | 0.19795 | 0.084351 | 12.032 | 0.36451 | 1.2563 | 0.29962 |
| macro | HELIX_A_IdentityMaps/CV5_ensemble | 0.19704 | 0.082574 | 12.031 | 0.33488 | 1.2937 | 0.30044 |
| A1 | DeepSpot_Style_SubSpot/all_STNet_refit | 0.10713 | 0.086957 | 12.642 | 0.30684 | 1.2235 | 0.22598 |
| A1 | HELIX_A_v3_Dropout0/all_STNet_refit | 0.11535 | 0.069105 | 12.579 | 0.36111 | 1.3059 | 0.25094 |
| A1 | HELIX_A_v3_Dropout02/all_STNet_refit | 0.11361 | 0.068484 | 12.563 | 0.36111 | 1.309 | 0.26324 |
| A1 | HELIX_A_IdentityMaps/all_STNet_refit | 0.10668 | 0.069908 | 12.592 | 0.32292 | 1.2553 | 0.2534 |
| A1 | DeepSpot_Style_SubSpot/CV5_ensemble | 0.1191 | 0.080067 | 12.411 | 0.34405 | 1.5225 | 0.24426 |
| A1 | HELIX_A_v3_Dropout0/CV5_ensemble | 0.12086 | 0.070345 | 12.505 | 0.36904 | 1.3462 | 0.24099 |
| A1 | HELIX_A_v3_Dropout02/CV5_ensemble | 0.12086 | 0.072852 | 12.52 | 0.37496 | 1.3378 | 0.24469 |
| A1 | HELIX_A_IdentityMaps/CV5_ensemble | 0.11644 | 0.071012 | 12.521 | 0.34655 | 1.3683 | 0.24498 |
| B1 | DeepSpot_Style_SubSpot/all_STNet_refit | 0.22424 | 0.020395 | 16.973 | 0.40282 | 0.81708 | 0.19909 |
| B1 | HELIX_A_v3_Dropout0/all_STNet_refit | 0.18405 | 0.082382 | 17.208 | 0.39363 | 0.856 | 0.25474 |
| B1 | HELIX_A_v3_Dropout02/all_STNet_refit | 0.18426 | 0.081908 | 17.174 | 0.39054 | 0.85865 | 0.26476 |
| B1 | HELIX_A_IdentityMaps/all_STNet_refit | 0.20644 | 0.087416 | 17.053 | 0.35599 | 0.94409 | 0.25698 |
| B1 | DeepSpot_Style_SubSpot/CV5_ensemble | 0.23671 | 0.090919 | 16.969 | 0.39381 | 0.97308 | 0.18904 |
| B1 | HELIX_A_v3_Dropout0/CV5_ensemble | 0.22962 | 0.086231 | 16.929 | 0.4206 | 0.99384 | 0.21643 |
| B1 | HELIX_A_v3_Dropout02/CV5_ensemble | 0.22914 | 0.08645 | 16.928 | 0.42086 | 0.99188 | 0.2167 |
| B1 | HELIX_A_IdentityMaps/CV5_ensemble | 0.23376 | 0.087741 | 16.906 | 0.38484 | 1.0945 | 0.21465 |
| C1 | DeepSpot_Style_SubSpot/all_STNet_refit | 0.24425 | 0.059744 | 9.3383 | 0.29794 | 1.6274 | 0.34341 |
| C1 | HELIX_A_v3_Dropout0/all_STNet_refit | 0.26371 | 0.077672 | 9.3411 | 0.2891 | 1.5887 | 0.3451 |
| C1 | HELIX_A_v3_Dropout02/all_STNet_refit | 0.26718 | 0.079537 | 9.3247 | 0.29064 | 1.5976 | 0.358 |
| C1 | HELIX_A_IdentityMaps/all_STNet_refit | 0.26254 | 0.07412 | 9.3134 | 0.23412 | 1.3231 | 0.35491 |
| C1 | DeepSpot_Style_SubSpot/CV5_ensemble | 0.28178 | 0.077338 | 9.6929 | 0.28971 | 1.7504 | 0.33922 |
| C1 | HELIX_A_v3_Dropout0/CV5_ensemble | 0.27732 | 0.062361 | 9.7439 | 0.29973 | 1.7863 | 0.37747 |
| C1 | HELIX_A_v3_Dropout02/CV5_ensemble | 0.27851 | 0.0632 | 9.7272 | 0.30032 | 1.7471 | 0.37606 |
| C1 | HELIX_A_IdentityMaps/CV5_ensemble | 0.27435 | 0.060071 | 9.7213 | 0.25688 | 1.593 | 0.3766 |
| D1 | DeepSpot_Style_SubSpot/all_STNet_refit | 0.15725 | 0.011114 | 8.4969 | 0.29261 | 0.8974 | 0.27153 |
| D1 | HELIX_A_v3_Dropout0/all_STNet_refit | 0.15364 | 0.12146 | 8.6614 | 0.34841 | 0.90206 | 0.37397 |
| D1 | HELIX_A_v3_Dropout02/all_STNet_refit | 0.1569 | 0.12467 | 8.6139 | 0.34634 | 0.90213 | 0.38278 |
| D1 | HELIX_A_IdentityMaps/all_STNet_refit | 0.15852 | 0.12379 | 8.5357 | 0.35408 | 1.0888 | 0.39094 |
| D1 | DeepSpot_Style_SubSpot/CV5_ensemble | 0.16722 | 0.066789 | 8.8216 | 0.35427 | 1.0561 | 0.33715 |
| D1 | HELIX_A_v3_Dropout0/CV5_ensemble | 0.16237 | 0.10645 | 9.0164 | 0.35453 | 0.94133 | 0.35567 |
| D1 | HELIX_A_v3_Dropout02/CV5_ensemble | 0.16331 | 0.1149 | 8.9515 | 0.36189 | 0.94846 | 0.36104 |
| D1 | HELIX_A_IdentityMaps/CV5_ensemble | 0.16361 | 0.11147 | 8.9735 | 0.35122 | 1.1191 | 0.36555 |


## Lock-In Test 3 · donor stress tests

### shared

| Unit | Arm | same_state_abundance_change_rmse | same_abundance_state_change_rmse | all_rmse | coverage | abstention |
| --- | --- | --- | --- | --- | --- | --- |
| 3a_standard_8_spot | P3_Linear_DoubleContrast | 0.48498 | 0.31137 | 0.42169 | 0.98926 | 0.010742 |
| 3a_standard_8_spot | Naive_Neural_Matched | 0.16062 | 0.33521 | 0.19859 | 1 | 0 |
| 3a_standard_8_spot | Unprojected_ExpState_Matched | 0.15584 | 0.25252 | 0.17827 | 1 | 0 |
| 3a_standard_8_spot | HELIX_B_Projective_Matched | 0.16799 | 0.47842 | 0.25334 | 1 | 0 |
| 3a_standard_8_spot | HELIX_B_SNRProjective_Matched | 0.15959 | 0.5054 | 0.26353 | 1 | 0 |
| 3b_N10 | P3_Linear_DoubleContrast | 1.007 | 0.6167 | 0.79764 | 0.91113 | 0.088867 |
| 3b_N10 | Naive_Neural_Matched | 0.27532 | 0.35578 | 0.26893 | 1 | 0 |
| 3b_N10 | Unprojected_ExpState_Matched | 0.32156 | 0.32021 | 0.28078 | 0.99609 | 0.0039062 |
| 3b_N10 | HELIX_B_Projective_Matched | 0.31923 | 0.52774 | 0.34512 | 0.99414 | 0.0058594 |
| 3b_N10 | HELIX_B_SNRProjective_Matched | 0.31715 | 0.52357 | 0.3416 | 0.98633 | 0.013672 |
| 3b_N20 | P3_Linear_DoubleContrast | 1.0242 | 0.57643 | 0.78185 | 0.94531 | 0.054688 |
| 3b_N20 | Naive_Neural_Matched | 0.2765 | 0.38873 | 0.26688 | 1 | 0 |
| 3b_N20 | Unprojected_ExpState_Matched | 0.31555 | 0.3547 | 0.27612 | 0.99805 | 0.0019531 |
| 3b_N20 | HELIX_B_Projective_Matched | 0.28804 | 0.50291 | 0.32224 | 1 | 0 |
| 3b_N20 | HELIX_B_SNRProjective_Matched | 0.29109 | 0.50431 | 0.32168 | 0.99609 | 0.0039062 |
| 3d_OOF_0.25x | P3_Linear_DoubleContrast | 5.4803 | 0.64996 | 5.6374 | 0.99805 | 0.0019531 |
| 3d_OOF_0.25x | Naive_Neural_Matched | 0.1715 | 0.46554 | 0.31881 | 1 | 0 |
| 3d_OOF_0.25x | Unprojected_ExpState_Matched | 0.46717 | 0.36612 | 0.57792 | 1 | 0 |
| 3d_OOF_0.25x | HELIX_B_Projective_Matched | 0.096905 | 0.58863 | 0.32981 | 0.97559 | 0.024414 |
| 3d_OOF_0.25x | HELIX_B_SNRProjective_Matched | 0.045926 | 0.68805 | 0.37217 | 0.87012 | 0.12988 |
| 3d_OOF_0.5x | P3_Linear_DoubleContrast | 5.8626 | 0.60441 | 7.376 | 0.99512 | 0.0048828 |
| 3d_OOF_0.5x | Naive_Neural_Matched | 0.11408 | 0.54814 | 0.37273 | 1 | 0 |
| 3d_OOF_0.5x | Unprojected_ExpState_Matched | 0.40429 | 0.45523 | 0.76385 | 1 | 0 |
| 3d_OOF_0.5x | HELIX_B_Projective_Matched | 0.067548 | 0.63589 | 0.35793 | 0.94141 | 0.058594 |
| 3d_OOF_0.5x | HELIX_B_SNRProjective_Matched | 0.03786 | 0.69453 | 0.37969 | 0.83398 | 0.16602 |
| 3d_OOF_1x | P3_Linear_DoubleContrast | 4.7599 | 0.73729 | 8.6111 | 0.99414 | 0.0058594 |
| 3d_OOF_1x | Naive_Neural_Matched | 0.071245 | 0.61138 | 0.40843 | 1 | 0 |
| 3d_OOF_1x | Unprojected_ExpState_Matched | 0.26796 | 0.55477 | 0.914 | 1 | 0 |
| 3d_OOF_1x | HELIX_B_Projective_Matched | 0.045186 | 0.66796 | 0.3785 | 0.91309 | 0.086914 |
| 3d_OOF_1x | HELIX_B_SNRProjective_Matched | 0.031857 | 0.69701 | 0.38156 | 0.77637 | 0.22363 |
| 3c_unmodeled_FCGR3A | P3_Linear_DoubleContrast | 0.13322 | 0.31595 | 0.22631 | 1 | 0 |
| 3c_unmodeled_FCGR3A | Naive_Neural_Matched | 0.11019 | 0.41948 | 0.23826 | 1 | 0 |
| 3c_unmodeled_FCGR3A | Unprojected_ExpState_Matched | 0.11491 | 0.40663 | 0.23822 | 1 | 0 |
| 3c_unmodeled_FCGR3A | HELIX_B_Projective_Matched | 0.11566 | 0.4839 | 0.26576 | 1 | 0 |
| 3c_unmodeled_FCGR3A | HELIX_B_SNRProjective_Matched | 0.1109 | 0.50948 | 0.27294 | 1 | 0 |

- 3a_standard_8_spot common coverage 0.98926
- 3b_N10 common coverage 0.8623
- 3b_N20 common coverage 0.93359
- 3d_OOF_0.25x common coverage 0.86621
- 3d_OOF_0.5x common coverage 0.82422
- 3d_OOF_1x common coverage 0.76367
- 3c_unmodeled_FCGR3A common coverage 1
