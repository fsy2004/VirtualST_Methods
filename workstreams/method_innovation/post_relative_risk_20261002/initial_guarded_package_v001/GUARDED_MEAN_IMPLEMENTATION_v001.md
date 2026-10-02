# D137 guarded mean implementation author record

Status: pre-test source preparation. Root selected the frozen B estimator under PLAN4.73; real inputs/card and RESOURCE fixture remain unreleased.

The new module preserves full773 fitting statistics and deployment interfaces. GUARD uses one SLSQP concave dual with exact zero-residual rows represented by free equality multipliers. Direct hard-max uses true simplex weights without entropy. Ordinary mean delegates to immutable D135 mean as one public callback.

Fixed new-arm caps are300 optimizer iterations and800 joint evaluations including the final dual evaluation, one native radial construction and one fresh original-coordinate certificate. No restart, fallback or band rescue. Candidate/hardmax alpha stays1.

Native tolerance is1e-9*(1+N0); band tolerance1e-9*(1+max(abs(l),abs(u))); gap tolerance1e-7*(1+abs(primal)+N0); normalized linear residual tolerance1e-9. Exactly h0 uses the accepted support/nullspace branch; nearzero h/r stays ordinary. A rejected certificate preserves diagnostics and means computation uncertainty.

The fresh weak bound certifies a positive spectral floor from the full native eigensystem's original-coordinate reconstruction and orthogonality residuals, with conservative floating matrix-product allowances. K/b assembly and residual errors enter the global lower-bound allowance. Positive ridge/Cholesky success alone is insufficient. All773 modes remain; no whitening, eigenprojection or truncation.

The first targeted attempt plans7 public fit callbacks and2 additional small independent convex-oracle optimizations, leaving5 author callbacks as margin. Gradient/helper/certificate/linear operations are recorded separately. The companion JSON retains initial source/test bytes, exact stdout and all attempts. Synthetic engineering checks cannot establish efficacy or patient transfer. No old source, originals, scientific card, core or Git is edited.
