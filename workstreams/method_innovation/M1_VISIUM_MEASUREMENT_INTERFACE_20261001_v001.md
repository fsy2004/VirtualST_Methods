# Pure Visium marker-fraction measurement interface

Version v001; 2026-10-01 Asia/Shanghai. Scope: PLAN4.47/D110, one source-patient technical fitting-contract measurement. This is independently derived binomial/linear-operator algebra, with no innovation claim. Source and test ownership is limited to the two new files below; root owns source locks, assay denominator, native geometry/support, scientific cards and Git.

`src.m1_visium_measurement.summarize_marker_fraction(C, L, A, m, projection=None)` reads no files, fits no model and uses no optimizer or random numbers. C is the combined CD3D/TRAC count per native site, L the prospectively declared denominator, A exactly two frozen native-support report rows, and m nonnegative spatial masses normalized within the call to sum one. No marker identities or denominator catalog are inferred by the function. The returned normalized masses make this convention auditable. Root supplies the fixed marker/assay contract; an included-probe denominator does not establish whole-transcriptome capture.

Every native site must have finite exact integer counts satisfying 0 <= C <= L and L >= 2. Integer inputs are checked before float conversion against the float64 exact-integer limit 2^53. Any observation failure makes both reports unavailable (`available_count=0`) while retaining the original site count and invalid-site indices/reasons. Zero operator/spatial weights do not permit an invalid site to be dropped. C=0 or C=L is available when L>=2; z and the working noise estimator remain finite, including zero variance at those boundaries. Malformed dimensions, empty support, nonfinite operators, or invalid spatial masses raise ValueError. No count padding, support selection or outcome-dependent exclusion occurs.

## Noise identities and returned quantities

The sole noise interpretation is the explicit working model C_i | L_i,p_i ~ Binomial(L_i,p_i), conditionally independent across native sites, with L held fixed. Write s=5000 and mu_i=s*p_i. The function computes

\[
z_i=s C_i/L_i,\qquad
v_i=s^2 C_i(L_i-C_i)/\{L_i^2(L_i-1)\}.
\]

Since E[C_i(L_i-C_i)]=L_i(L_i-1)p_i(1-p_i), E[v_i]=Var(z_i|L,p). Neither unbiasedness nor conditional independence is established for the real assay by these calculations. Probe selection/capture differences, cross-site dependence, pairing error and biological variation are not estimated here.

The two reports r=A z have estimated covariance A diag(v) A^T, marginal variances (A*A)v, sampling SD and fixed margins 2SD. `above_2sd` uses strict abs(r_j)>2SD_j. Corrected ZERO energy is mean_j(r_j^2-v_report,j), estimating mean_j((A mu)_j^2) under the working model. No clipping is applied. The exported `technical_entry_eligible` Boolean is exactly both reports above their margins AND corrected ZERO energy>0. It invokes no fit and declares no efficacy gate, calibrated interval, biological signal or population/patient generalization. Two marginal 2SD checks are not a simultaneous confidence guarantee.

The native descriptive spatial mean is m^T z, with estimated sampling variance (m*m)^T v. Native heterogeneity is sum_i m_i(z_i-m^T z)^2. Its working noise bias is sum_i m_i(1-m_i)v_i, giving the untruncated corrected heterogeneity. A negative correction is a legitimate finite-observation estimate and is preserved. These are within-patient technical summaries, not biological variance estimates.

## Optional fixed geometry projection

The optional n-by-n matrix P is intended to map the native field to piecewise geometry leaf means, fixed using H&E/support alone before RNA. This function checks only finite values and shape. It cannot certify idempotence, leaf membership, H&E-only construction, registration, or a pre-outcome freeze; those contracts belong to root/caller. It accepts a general fixed linear operator for transparent algebra.

Projected reports are A P z. Their variances are ((A P)*(A P))v and covariance is A P diag(v) P^T A^T. Projected native sites are generally correlated; applying a second independence assumption after P is incorrect. With B=A(P-I), the report difference is B z and its corrected squared projection bias relative to the observed native report is (B z)^2-(B*B)v, componentwise. Its working expectation is (B mu)^2. It can be negative and is not clipped. Identity P gives exactly zero difference/noise/bias and unchanged report variance. This diagnostic compares a fixed representation with measured support; it neither learns P nor establishes a valid latent fine-scale field.

## Computational verification, preregistration and limits

Before execution, the companion JSON registered six constructed-array tests, a single unittest invocation, zero optimizer/scientific calls, Python312, and the source/test hashes. Tests cover: exhaustive 12-outcome small-binomial expectations for v/corrected ZERO/native heterogeneity/projection bias; projection identity and correlated aggregate variance; invalid denominators/counts with full support retained even at zero weights; zero-count finite behavior and an explicitly negative heterogeneity correction; both-report/strict-boundary entry semantics; structural errors. No actual H5/count values, source-patient arrays, scientific card, fitting, tuning, calibration or RNA-derived regions are used.

The sole invocation completed successfully: six tests, zero failures/errors, internal wall 0.4567222999976366 seconds and process CPU 0.0625 seconds; command-tool wait 1.1803223 seconds is separate. Runtime Python3.12.5/numpy2.4.6, zero optimizer/scientific calls and zero real input files opened. Memory was not measured. The pre-execution companion JSON SHA256 was 4ebadb60479fe37fa7e3b5d51566914dfcd71f9662a338a55e2661f9693ff25e (historical tool record; the JSON was subsequently updated with this outcome). Source and test bytes remained identical to their preregistered hashes. No failed invocation or scientific retry occurred.

Test success establishes only these computational/algebraic contracts. It does not establish actual measurement entry, source independence, pathology compartments, registration, a biological conclusion, or permission to fit a model. The real screen remains root-owned and prospective; all closed negative cards, ncal0/qInfinity and original N3/M1 obligations remain unchanged.

Source files: `src/m1_visium_measurement.py`; `tests/test_m1_visium_measurement.py`. Final byte hashes and exact runtime/check evidence are in the companion JSON; this Markdown/JSON pair is itself hashed at delivery and then frozen.
