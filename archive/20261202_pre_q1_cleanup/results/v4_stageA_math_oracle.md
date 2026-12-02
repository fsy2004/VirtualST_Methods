# BioMech-ST V4 Stage A math oracle

**PASS** · 5/5 witnesses · 47.290 s

The suite uses synthetic math fixtures and independent numerical references.

| Witness | Result | Seconds | Evidence |
|---|---|---:|---|
| A1 | PASS | 0.490 | Crop max difference 0. Broken attention 0.0632290958122128. Orthogonality error 8.88178419700125e-16. Cut finite difference and gradient both zero. Uncut response 0.126889499822403. |
| A2 | PASS | 8.208 | Self-kernel 0.25. True PCG residual cpu 8.88178419700125e-16, cuda 8.88178419700125e-16. Gated joint exposure 0.0275. Full gradient relative error 1.01199012875336e-11 (worst coordinate 8.20942135770446e-09). |
| A3 | PASS | 0.772 | Recovered (0.6, 0.85) and boundary-trap gain 0.95. Shuffled excess risks 0.125254040471849, 0.078075418128521, 0.0487827102036742 with lower bound 0.0348230526722436 across weights. Collinear risk 4.64951064935323e-32. |
| A4 | PASS | 0.809 | Mixed abundance 1.33743494630484. Exact sender mean 2.10386879927539, plug-in 2.51993804151334. FP64 and FP32 maximum gradient errors 3.5527136788005e-15 and 2.38418579101562e-06. |
| A5 | PASS | 37.010 | 15 count enumerations with maximum oracle error 1.46371803566581e-12. 48 table queries with maximum error 8.13874476812693e-07 and maximum radius 1.98606342758961e-06. |

The two coefficient arrays occupy **6,718,464 bytes**. Including tile intervals, the table uses **6,718,848 bytes** (**6.718848 MB**) and built in **6.787173 s**.
The per-tile rounding envelope peaked at 3.29170664458087e-09. The table's maximum discrepancy against direct count enumeration was 3.1562402702523e-07.

## Assumptions & Choices

| Item | Choice |
|---|---|
| Inputs and scope | Closed-form finite tensors and NB–DM laws. No real cohort, panel selection, filtering, train/test split, or fitted normalization. |
| Geometry and assay | Reference units ell_0=A_0=1 unless explicitly varied by the adjoint fixture. Capture and barriers fixed. Contact uses per-unit sender ability. Fixed assay efficiency is 1 unless supplied. |
| Local pixel and lineage | Integer CHW half-open square with constant padding. Synthetic crop encoder uses local log transform, bilinear interpolation and mean pooling. |
| Contraction | Input rows are rescaled independently and feedback is uniformly rescaled to the tighter dual-norm bound. A3 uses fixed feedback 0.2 and anchored TF loads 0.8. |
| Gain refit | Three deterministic interior starts. Fit two gains on [0,1], two bounded private log-loads, and five basal terms on [-1,1] for both graphs. |
| Risk | Poisson mean deviance averaged over windows, with a matched slide term when enabled. A3 uses frozen (mean+1)^(-nu) weights, no aggregate term, and no regularization. |
| NB–DM | Shape kappa=3, concentration alpha=4, CPM multiplier 10,000, canonical max depth 35,768. Log CPM is undefined at zero depth. |
| Table accuracy | V3 analytic log-t and Lobatto bounds, per-tile FP64 replay and rounding envelope assuming elementary functions within 8 ulps, and Gauss–Jacobi/left-Radau bounds. Independent count enumeration covers the prescribed finite depth grid. |
| Precision and seed | FP64 across A1–A5. A4 also checks FP32. Tensor fixtures use local seed 1729. PCG checks CPU and CUDA when available. |

With positive gene weights, each population mean-risk difference is a sum of nonnegative Poisson divergences, and any changed scored mean gives a strictly positive term. The matched slide term is nonnegative and leaves the same optimum.

## Reproduction

Run `python scripts/04_v4_stageA_oracle.py` or `python -m unittest tests/test_v4_synthetic_oracle.py -v` with the specified Python 3.12 interpreter. The [JSON evidence](v4_stageA_math_oracle.json) includes complete numerical results, the 48-point PGF grid, runtime versions, and SHA-256 source hashes.
