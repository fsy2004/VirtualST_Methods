# BioMech-ST V5 Stage A math oracle

**PASS** · 5/5 witnesses · 1.378 s

The suite uses FP64 synthetic math fixtures and independent numerical references.

| Witness | Result | Seconds | Evidence |
|---|---|---:|---|
| V5-A1 | PASS | 0.018 | Means [3.4999999999999996, 1.7499999999999998, 0.0]. Pool [6.0, 3.0]. Form B determinants [2.0, -2.0]. Maximum absolute error 4.44089209850063e-16. Bitwise structural zeros and comparator rejection verified. |
| V5-A2 | PASS | 0.299 | KKT 8.94629745762226e-13. Gradient ['0.75', '0.25', '-0.25', '-0.500000000002237']. Central and five-point maximum errors 1.56470281176269e-10 and 1.19462773007228e-10. Threshold nondifferentiable. |
| V5-A3 | PASS | 0.027 | SNR 6.78822509939086. Fine gate placement. Maximum conservation error 1.77635683940025e-15. Both coarse sizes and all invalid fine designs used mass-only capture. |
| V5-A4 | PASS | 0.992 | Zero probabilities ['0.5', '0.2']. Variance and covariance differences 1.5 and -1.5. q 0.84. Positive log-CPM [4.62270200531869, 4.62270298294258]. Tiled covariance error 0. |
| V5-A5 | PASS | 0.042 | Minimum-norm weights ['0.5', '2', '0.5']. Amplification 2.12132034355964. HiGHS endpoints {'c_eps_0': [3.0, 3.0], 'e1_eps_0': [0.0, 1.0], 'c_eps_0.1': [2.7, 3.3000000000000003], 'e1_eps_0.1': [0.0, 1.1]}. Near-singular amplification 1000000000000. Cross-anchor determinant -1. |

## Core line budgets

| Module | Lines | Limit |
|---|---:|---:|
| `dictionary.py` | 223 | 250 |
| `spatial_solver.py` | 281 | 350 |
| `joint_pgf.py` | 349 | 350 |
| `identifiability.py` | 193 | 250 |
| `Total` | 1046 | 1200 |

## Assumptions & Choices

| Item | Choice |
|---|---|
| Inputs and scope | FP64 synthetic witnesses with pre-calibrated reference arrays. Gene categories, reference folds and compartments are specified by each witness. No cohort filtering, model fit, gene selection, library normalization, or data split. |
| Dictionary and mass units | Source-visible area divided by reference area. Mass has independent source caps. Synthetic baselines are given in reference RNA units. Reference provenance and held-out IDs are synthetic. Baseline pool ties use minimum L2 load. |
| Spatial objective | Source-major flattening, R0 = identity, edge orientation 0 to 1, TV = 0.5, ell = 1, and cap = 5 in A2. Start at projected F, dual zero, or use seeds 42, 43, 44 for uniform [-8, 8] proposals. A2 solves at relative KKT 1e-12 and compares central and five-point differences at step 1e-5. |
| Capture | The A3 2 µm design uses frozen mass 40, identity noise, fixed compartment allocations, and a constant nuisance. Contrast is 0.20 with minimum SNR 3. Native sizes at least 55 µm use the reference footprint. Window and gene bins are window-major. |
| Joint counting law | Independent Gamma shape–rate pairs with globally indexed field atoms. The three input parameters and library fractions are explicit in A4. CPM uses C0 = 10,000 and conditions on a positive library. |
| Quadrature and rounding | Geometric panels with adaptive 3-node Gauss–Legendre lower and 3-node left Gauss–Radau upper brackets. Each tail uses up to one quarter of the 1e-6 budget. Arithmetic uses outward FP64 rounding, with an error bound for disjoint-tile accumulation. The elementary-function envelope assumes at most 8 ulps on the runtime, as in the V4 replay. A separate NB count enumeration checks coverage. |
| Identifiability and bounds | Compact SVD uses max(m,d) × machine epsilon × largest singular value. Numerical pass uses affine parameter residual 1e-9 × (1 + norm(v)). HiGHS verifies endpoint feasibility and dual gaps using row-wise absolute budgets. |

## Reproduction

Run `python scripts/05_v5_stageA_oracle.py` or `python -m unittest tests/test_v5_synthetic_oracle.py -v` with Python 3.12. The [JSON evidence](v5_stageA_math_oracle.json) includes numerical results, runtime versions, and SHA-256 source hashes.
