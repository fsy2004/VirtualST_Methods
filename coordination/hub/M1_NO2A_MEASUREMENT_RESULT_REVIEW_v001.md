# Independent saved-output review: No2A measurement v001

**Decision: ACCEPT_BOUNDED_SAVED_MEASUREMENT_RESULT.** The saved native counts, libraries, operators, spatial masses and leaf partition reproduce the frozen measurement summary to a maximum absolute difference of **1.7208456881689926e-15**. Both fixed reports satisfy the strict technical entry condition and corrected ZERO energy is positive. This accepts one patient's conditional-count technical headroom record. It supplies no predictive-method comparison, biological interpretation, patient-level generalization, calibration or permission to scale a rejected estimator.

Reviewer: `/root/theory_transfer`; requested/parent-accepted `gpt-6.1-sol / ultra`, with no fallback and no independent runtime identity attestation. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`; root owns source, cards, core and Git. The full mandate and current PLAN4.47 were reread separately and without truncation after compaction. Current STATE/D110 still describes outcomes as closed; the immutable completed measurement files and root's dispatch establish this review's later exposure. No historical result or gate is changed.

## Material and review boundary

The reviewer read the frozen card, saved summary, invocation/resource receipts and ignored `measurement_arrays.npz`, together with the earlier H&E-only operator bank. The arithmetic script imports only standard library and NumPy. It opens no H5, imports no project driver/API, rebuilds no hierarchy, executes no fixture or model fit, and accesses no other patient's RNA. Its single execution is a saved-output arithmetic audit, not another scientific invocation.

The final source/API/reader and resource wrapper were read directly. Fresh hashes verify all **14 non-H5 locks**. The fifteenth lock, the filtered H5, is compared with its upstream acquisition SHA and current length **24,457,302 bytes**, without rereading or rehashing H5 bytes. The actual driver checks this input hash before interpreting counts; independent original CSC sums and original marker-row values cannot be reverified from saved arrays alone. The exact reader has stable-gene selection and an explicit barcode join; generic feature-length/index-dtype limitations remain bounded to the immutable upstream-audited input.

The final card SHA is `a1ea2586f2423d079bf199920a44057506cc8457b0da460c4bca330814d3ff05`. Compared with accepted draft `9af1482c23acd44fb1c8585b143ae649a6b3a03f950859ae4b8a478c61ba9dec`, only the existing `status` changes, and `frozen_utc` plus `prefreeze_review` are added. All scientific settings and all 15 locks are identical. Prepared, frozen, invocation, completion and guard timestamps are ordered. The final prefreeze report was written at 19:30 UTC, after this invocation began at 19:24 UTC; the earlier communicated acceptance is recorded by the prior team exchange and root/card attestation. The final document timestamp alone cannot prove pre-invocation acceptance. The prefreeze files are preserved unchanged.

## Independent arithmetic

For fixed native support and the working law `C_i | L_i, pi_i ~ Binomial(L_i, pi_i)`, independent across sites conditional on these objects, let `s=5000`, `z_i=s C_i/L_i`, and

`v_i=s^2 C_i(L_i-C_i)/(L_i^2(L_i-1))`.

Then `E(v_i)=s^2 pi_i(1-pi_i)/L_i`. This is an unbiased estimator of the working conditional sampling variance; it is not an empirically verified assay law or an observed-packet confidence guarantee. Native linear reports are `r=A z`, with estimated covariance `A diag(v) A^T`. Corrected ZERO energy is `mean(r^2 - (A^2)v)` over the two frozen reports.

Saved `C,L` are int64 vectors of length 2575, with `0<=C<=L`, all `L>=2` and no precision-limit failure. Minimum/maximum library sizes are 1727/141253; summed marker count is 6141 and summed declared library is 126846818. The denominator sums the filtered **17,943-gene targeted-probe catalogue**, not whole-transcriptome RNA. There are zero invalid sites and all 2575 sites remain. Saved canonical barcodes, geometry, positive equal-site masses and both operators exactly match the frozen H&E-only bank. The raw mass sum is 1.0000000000000002 and normalization follows the API. The saved field and native variance match recomputation exactly.

| Frozen report | Native value | Estimated working SD | Fixed 2SD margin | Strict condition |
|---|---:|---:|---:|---|
| Median-x right-minus-left | 0.1688071398089467 | 0.009296032246940224 | 0.01859206449388045 | pass |
| Centered-x gradient | 0.08862901525399408 | 0.004728491220948988 | 0.009456982441897976 | pass |

Corrected ZERO energy is **0.018121088975303627**, so the exact frozen entry Boolean is true and the saved decision `MEASUREMENT_CONTRACT_HEADROOM_ONLY` is consistent. Estimated report covariance has off-diagonal `3.6973327619199415e-05`; this correlation is retained. Two 2SD checks are no simultaneous confidence or calibrated risk statement.

The spatial mean is 0.3033378818687653. Weighted native heterogeneity `sum m_i(z_i-m^T z)^2` is 0.2125240689183685; its working noise correction `sum m_i(1-m_i)v_i` is 0.05565310289754385, giving 0.15687096602082465. This nonlinear quadratic correction follows the same fixed-support independent sampling law. It does not identify biological heterogeneity, cellular state or between-patient covariance.

## Projection and the decisive identity

The saved leaf indices partition all sites into 16 nonempty leaves. Rather than replaying the tree builder or constructing a dense projector, the reviewer independently reconstructs each `AP` row using

`(AP)_{q,i}=sum_{j in leaf(i)} A_{q,j} * m_i/sum_{j in leaf(i)}m_j`.

Let `Q=AP-A`. Projected report covariance is `AP diag(v) (AP)^T`; discrepancy variance is `(Q^2)v`, and corrected squared approximation bias is `(Qz)^2-(Q^2)v`. Projected and native reports use the same counts, so their errors are correlated. The audit uses `Q` directly and also records their cross-covariance. Treating the two reports as independent and adding their variances would be incorrect.

The contrast operator is exactly constant within every leaf. With equal native masses, `AP=A` for that row in exact arithmetic. Independent reconstruction has maximum absolute coefficient discrepancy **2.3852447794681098e-18** and report discrepancy about -1.61e-15; the driver's different summation order yields about 5.50e-17. Both are floating-point roundoff. Consequently the first report's retained value and essentially zero approximation bias are an **algebraic partition identity**, not empirical evidence of useful smoothing, signal recovery or a learned-method advantage.

For the gradient, projected value is **0.08722586307995603**, projected-minus-native is **-0.0014031521740380205**, and correlated difference variance is **3.110026953582733e-06**. The corresponding corrected squared bias is **-1.1411909300751095e-06**, preserved without clipping. A negative unbiased estimate does not imply a negative true squared bias or certify no approximation loss. Projection was descriptive only and did not enter the entry gate. The pure API explicitly reports that it does not certify operator provenance; the external frozen bank and pre-count driver order provide the provenance contract here.

## Resources, persistence and bounded conclusion

The saved invocation is attempt1, with zero models and no retries. Source inspection shows no fit call and fixed depth4 geometry construction before the numeric count reader. The wrapper exits zero without a termination reason. Internal wall/CPU are **1.7180000000007567/0.203125 seconds**; startup-inclusive wrapper wall is **2.4060000000026776 seconds**, with observed CPU maximum **0.25 seconds**. Wrapper sampled RSS is **399,020,032 bytes**, versus internal sampled RSS **102,178,816 bytes**. The wrapper records 47 samples at 50ms. These observations satisfy 120s wall, 60s CPU and 1GiB observed-RSS limits, while **continuous peak is unverified** and the final sampling interval may be missed.

The ignored NPZ is **87,436 bytes**, below 8MiB. All experiment non-NPZ files, including the card, total **7,826 bytes**, below 128KiB. The tracked summary contains aggregate values and no per-site numeric vectors or detailed invalid-site lists. Only `run01` exists in this measurement experiment. NPZ SHA is `f057037fed042bf8ee157f4c1b49ca2cea27e777f38594bbfa24a945b22d5c22`; card and saved-array hashes agree with the invocation/summary.

No blocking saved-output arithmetic defect remains. Conditional-binomial capture assumptions, cross-site dependence, probe efficiencies, and source `in_tissue` filter independence from RNA are unverified. Geometry queries are technical localization, without connective/invasive semantic regions, scanner mpp or biological ground truth. One patient's technical entry cannot establish independent-patient headroom, predictive superiority, nonlinear report reliability or calibration. All prior measurement failures, M1A/C17 and artificial estimator negatives remain intact; `ncal=0`, `q=Infinity` and zero calibrated claims persist. Further method/data work remains root's prospective decision.

The paired JSON records exact file hashes, lock depth, formulas, errors and resources. Reproducible arithmetic and receipt are ignored at `work/research_20261001/no2a_measurement_review/result_arithmetic_v001.py` and `result_arithmetic_receipt_v001.json`. This report adds no source, card or experiment mutation.
