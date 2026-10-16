# Nonnegative native-target cone: addendum to frozen typed readouts

2026-10-17. Requested after v003 was frozen. This addendum changes no frozen
note, source, target or implementation. Existing v003 manifest/pins remain exact.

For nonnegative integer native counts Y_l and nonnegative a,b,

    T_ab(Y)=sum_(l!=m) a_l b_m Y_l Y_m
             +sum_l a_l b_l Y_l(Y_l-1) >= 0.

Every term is nonnegative. A nonnegative fixed kernel/positive normalization
preserves this property. Thus both the actual corrected label T_K(Y) and its
conditional expectation are nonnegative under this contract; no Poisson
assumption is needed for this algebra. The latent product Q_K(Lambda)>=0 also
holds for nonnegative intensities/weights. Poisson second-order premises are
still needed to equate the two expectations.

Statements that corrected targets can be signed do **not** apply to this native
contract. Signed program/kernel coefficients can produce signed targets; a
continuous surrogate does not have integer factorial nonnegativity (x=1/2 gives
x(x-1)=-1/4). Neither case changes the native theorem. Rounding a surrogate or
clipping an invalid label cannot establish integer-count provenance or a latent
measurement law.

Real-valued forecasts remain valid inputs to the declared squared-risk comparison.
If prediction-cone projection is chosen prospectively, use the same declared rule
for all eligible methods, with the ORIGINAL target unchanged. For y>=0,

    (max(0,f)-y)^2 <= (f-y)^2.

This elementary inequality concerns forecast loss, not calibration or corrected
generator semantics. Applying max0 to the FINAL scalar forecast after MC is
different from projecting every draw before averaging: the latter changes the
model functional, since E[max(0,Z)] generally differs from max(0,E[Z]). Record
the projection's level and timing. A prediction projection never licenses
clipping true targets, hiding missing/invalid measurements, changing the fixed
query or claiming that continuous draws have become native integer counts.

This is symbolic algebra only. No new data, generator import, model, fit or
scientific validation is supplied. The source basis is the frozen v003 definitions
and `direct_query/METHOD.md`'s nonnegative sparse-form/kernel contract.
