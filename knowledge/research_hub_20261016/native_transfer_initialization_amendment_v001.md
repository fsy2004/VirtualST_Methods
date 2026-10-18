# Native transfer: nonvanishing output geometry and relative outer updates

2026-10-18 / D247 / ROOT + critical helper native_transfer_math read-only followup.
This supersedes only the L initialization and block directions in construction
v001 section7. The original two-file mathematical packet remains frozen.
The correction is prospective; no real outcome or new scientific fit informed it.

The small hash*.1/sqrt(G_owned) initializer makes Omega=I+LL^T almost I, while
division of query risk by c_T^2 can make the original unnormalized L-gradient
update very small. This is a finite-algorithm concern, not a demonstrated cause
of a scientific result. The following complete update removes that avoidable
small-factor starting regime.

Order the outer boundary's owned gene union lexically by gene ID. Construct its
G_owned-by4 matrix from the same four signed little-endian SHA25632-bit blocks
specified in the construction, divided by2^31. Require G_owned>=4 and full
numerical column rank using the declared float64 SVD rank tolerance; a failure
is reported without choosing another seed or changing rank. Thin QR gives Q,R;
flip corresponding Q columns/R rows so diag(R)>0. Set L0=Q, not a tiny multiple.
The whole-union L0 has L0^T L0=I4, spectralnorm1 and Frobeniusnorm2. Omega0 has
four eigenvalues2 and all remaining eigenvalues1. Each episode restricts L rows
by gene ID, without repeating QR; report the resulting actual spectrum because
the restricted strength can be smaller. The prior anchors this exact L0.

Keep the scalar boxes, spectral ball||L||2<=2, eta0=.1, at most6 halvings and
20 accepted updates from constructionv001. For the four-log-scalar block g_s,
use d_s=g_s/||g_s||2 if its norm>=1e-12, otherwise zero. For the L block,

    d_L = max(1,||L||F) * g_L/||g_L||F, if ||g_L||F>=1e-12,
          0 otherwise.

Project s-eta*d_s to its boxes and L-eta*d_L to the spectral ball. Let

    directional = <g_s,s_old-s_candidate> + <g_L,L_old-L_candidate>.

Require directional>0 and accept only a completely recomputed finite objective
J_candidate <= J_old - 1e-4*directional. This uses the ACTUAL projected displacement.
Record zero blocks, scalar/L gradient norms, proposed/accepted displacement,
projection work, spectra, objective and every deadline outcome. Both zero blocks
or zero projected direction terminate with their numerical threshold status;
no generic stationarity theorem is claimed. Expired proposals never commit.

The geometry's r4 describes output regularization, not a requirement for four
fitting patients. Positive ridge keeps the inner problem SPD. Small-patient
meta-overfitting remains possible. Reordering genes with the gene-ID mapping
preserves the estimator. Right orthogonal rotations L->LO,V->VO preserve the
inner model/penalties; the outer prior has that symmetry only when L0 rotates
as well. Frobenius block directions and spectral projection respect the symmetry.

Add one bounded, prospectively fixed constructed shared-positive-count law with
complementary missing outputs: learning L, fixedQR-L0 and OmegaI, plus an unrelated
gene/equal-H-independent-scale losing case. Record initial/final Omega spectra,
gradient and accepted movement and query risk. A synthetic win is not required
and does not license tuning the law/seed/budget to force one. This is mechanism
and computational evidence, not real efficacy.
