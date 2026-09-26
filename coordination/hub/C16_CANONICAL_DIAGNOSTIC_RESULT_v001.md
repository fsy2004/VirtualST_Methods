# C16 canonicalization defect: observed without optimization

2026-09-27. The unique zero-solver diagnostic completed exit0. Pinned Python3.12.5/CVXPY1.7.5/Clarabel0.11.1/NumPy2.4.6 identity passed; actual PID5456 matched the monitored process. No native data, evaluation truth, C15 reference rows or solver entry was used.

Result: experiments/C16_CANONICAL_DIAGNOSTIC/run01/diagnostic_result.json, SHA256 3859d3587f0995313ec3b2c75a00327ce9f96de76fe7552f8ed6b597771cd149. Release d35c80b4946c31caed844e88561e38427b42a9598ffb3279f0b41cf39ee9d5ee binds the script, wrapper, card and unchanged saved R2 gene artifact.

Both synthetic formulations have canonical OFFSET exactly0. At the zero point both objectives equal10. For symmetric M with sum_squares(M), two nonzero points have original-minus-canonical0.05125 and0.03060, exactly the missing lambda times squared Frobenius norm. Canonical P lacks this matrix penalty. The algebraically identical explicit upper-triangle vector with quadratic weights1 on diagonal and2 off diagonal agrees exactly at all three points, including independent manual evaluation. Thus this runtime/reduction path exhibits a variable-dependent omission, not a constant-offset explanation.

Static mechanism: Dcp2Cone creates a SymbolicQuadForm on the original M variable; CvxAttr2Constr then replaces that argument with a homogeneous reshape/fill expression. CoeffExtractor keys its quadratic block on the argument expression ID while assembling blocks by variable IDs. The attributed matrix term is lost at that boundary. This diagnosis is scoped to the tested CVXPY1.7.5 path, not all solvers or releases. Installed source locations are recorded in the recovery and diagnostic dispatch; no library was modified.

In saved R2 call2, reconstructed-minus-raw objective is0.27231337181723214, exactly lambda times its persisted matrix Frobenius norm squared. This corroborates the synthetic defect on the actual coefficient artifact. The old accepted event remains immutable; it does not certify the intended objective. This does not prove why call3 returned AlmostSolved. Neither C16 attempt has measured predictive benefit.

Measured child/controller CPU0.328125/0.21875, total0.546875; conservative charge1CPU-s includes rounding allowance. Wrapperwall2.8581972 and complete outerwall4.4773667; conservative combined peak214069248B. Diagnostic run output7590B, plus small attempt/release records, below2MiB. Global after this diagnostic377.227795 reservedCPU/229.6751766wall. The diagnostic is closed, zero retries.

Next corrective scope: preserve the mathematical model but represent M through an explicit upper-triangle vector and full Frobenius weights; persist and check raw/canonical/inverted/original objective mapping on every solve. Add a zero-solver regression that detects the actual lost-penalty failure. A new finite card must govern any corrected scientific run; retain the same strict solver/scientific gates and all failed evidence.
