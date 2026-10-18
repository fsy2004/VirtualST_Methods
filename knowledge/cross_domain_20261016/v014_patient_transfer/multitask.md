# V014: shared gene-output structure from convex multi-task feature learning

2026-10-18. Source-only packet PT-MTL. Sole repository and PLAN8.07/D245 retained.
This is a mathematical transfer candidate, not a selected model, fit or efficacy
result. Only this file, its source JSONL and the assigned ignored work directory
were written. All old papers, source, cards and outcomes remain frozen.

## Source identity and actual reading

**Formal article:** Argyriou, A., Evgeniou, T. and Pontil, M., *Convex multi-task
feature learning*, Machine Learning **73**, 243-272 (2008),
[DOI 10.1007/s10994-007-5040-8](https://link.springer.com/article/10.1007/s10994-007-5040-8).
The publisher gives online publication 2008-01-09 and issue date December2008;
received2007-02-06, revised2007-05-10, accepted2007-08-01. Its landing page says
this extends *Multi-task feature learning*, NIPS19, 2007; these are one lineage,
not independent evidence. Formal full text was subscription-only in this access.

**Actually read:** the [author-hosted long manuscript](https://home.ttic.edu/~argyriou/papers/mtl_feat.pdf),
40 pages, 328732 bytes, SHA256
`2e98158081ae6cbe3d878e6bf884457bdea3451aadc8465fd0a6aaf575091166`.
Its first-page footnote identifies a longer version of the conference paper, but
no manuscript date or accepted-version designation was established. It is not
asserted identical to the 30-page journal article. All page/equation/theorem
numbers below refer to these author-manuscript bytes. The coauthor-hosted PDF
also exposes40pages; the INSEAD2007-13 repository PDF exposes42pages. Neither
was substituted or downloaded as another study. SSRN1031158 landing access
returned403; an SSRN revision/date identity is not verified. No arXiv ID assigned.
No permissive redistribution license was established; local fulltext/renders stay
under ignored `work/`. Publisher metadata was read through the web service; the
separate direct-download HTML is a client-challenge response, not a metadata
snapshot. Primary author/publisher sources only.

Read Secs2-5, Eq1-22, Algorithms1-2, Theorems1-4, Proposition1, AppendicesA-C;
Sec7 for claim limits and selected Sec6.4 context. Experimental replication,
all experimental details and author code were not audited. Rendered and actually
viewed PDF pages5,8,11-14,16,33-37; formula pixels confirm squares, range/trace
constraints, perturbation and theorem quantifiers. Paths/hashes are in the JSONL.

## Original object, exact penalty and proof boundary

For fixed tasks t=1,...,T, observed training pairs (x_ti,y_ti), signed scalar
predictions f_t(x)=w_t^T x and W=[w_1,...,w_T], the source assumes shared
orthonormal feature directions U and W=UA. With A's row a^j, Eq2/4 is

    min_(A,U orthogonal) sum_(t,i) L(y_ti,a_t^T U^T x_ti)
                         + gamma (sum_j ||a^j||_2)^2,   gamma>0.

L is nonnegative and convex in prediction. The displayed empirical term is a
SUM, despite nearby prose describing average error. The mixed norm is SQUARED.
Theorem1/Proposition1 and AppendixA give the equivalent jointly convex problem

    min_(W,D) sum_(t,i) L(y_ti,w_t^T x_ti) + gamma tr(W^T D^+ W)
    D >= 0, tr(D)<=1, range(W) subset range(D),

and elimination of D gives

    min_W sum_(t,i) L(y_ti,w_t^T x_ti) + gamma ||W||_*^2,
    ||W||_* = tr sqrt(WW^T),
    D*(W) = sqrt(WW^T) / tr sqrt(WW^T)             (W!=0).

The range constraint is essential: a bare pseudoinverse can otherwise give zero
penalty to coefficients lying in null(D). The trace budget fixes covariance
scale. D is a shared FEATURE-space metric, not a gene noise covariance. At W=0
the displayed normalized square root is undefined; the extended-value problem
still has zero penalty and admits feasible D. The original discussion excludes
an all-zero optimum. A diagonal D instead selects shared input variables
(Corollary2); it is not arbitrary feature learning. [Author manuscript pp5-11,14,34-35.]

Theorem2 is about exact alternating minimization for FIXED epsilon>0:

    R_epsilon = sum L + gamma tr[D^-1(WW^T + epsilon I)],
    W <- exact taskwise convex regularized solves with D fixed,
    D <- sqrt(WW^T+epsilon I)/tr sqrt(WW^T+epsilon I).

Algorithm1 initializes D=I/d. AppendixB uses strict convexity of the profiled
positive-epsilon spectral penalty, continuity, bounded iterates and exact block
minima. Theorem3 takes limiting points of minimizers as epsilon decreases to0;
it is not a finite-step error bound. Sec4 explicitly withholds a guarantee for
unperturbed naive alternation because its ranges can remain trapped. No theorem
here makes a jointly trained image encoder convex, equates a time cap to an
optimum, or certifies approximate block solves. [pp12-14,35-37.]

Theorem4/Proposition2 represent coefficients in the span of ALL tasks' fitting
inputs for a prescribed RKHS map. Eq18 reduces to a finite orthonormal input
span; Algorithm2 uses fitting Gram values and predicts a new x by kernels to
fitting basis inputs. This is nonlinear in input while convex in the fixed-map
coefficient object. Ordinary coefficient trace norm in a nonorthogonal raw
kernel basis is not the same RKHS penalty. No target labels enter prediction.
[pp15-20, AppendixC.]

## Task-specific transfer: shared outputs, explicit mean and native units

The natural tasks here are the FIXED fit-defined genes. New patients supply new
inputs to those gene functions. The source supplies no new-task head for a patient
with no expression labels. Calling patients the tasks would require supervised
patient columns or a new task-descriptor/meta-inference rule absent from this
paper. More genes do not create more independent patients.

Our deduction, not an AEP claim: fit a joint coefficient matrix instead of
independently regularizing each gene. Keep a separately represented gene intercept
b and use the declared native raw-MSE population:

    L_pat = (1/P) sum_p sum_(i,g) a_pig (Y_pig - mu_pig)^2,
    a_pig>=0, sum_(i,g) a_pig=1 for every fitting patient p,
    J = L_pat + lambda ||W||_*^2.

For complete observations, a_pig=1/(n_p G). Missing/QC weights must match the
prospective score and fit-defined panel; they are not silently renormalized to
favor well-observed genes. Patients, not spots, are the independent outer units.
Changing unequal-patient weights changes the target risk; it is not merely
notation for the source's sum. With uniform mT entries, dividing its complete
objective by mT requires lambda=gamma/(mT). Gene standardization, log counts or
depth normalization would change the raw-count estimand and spectral geometry.

Transposing AppendixA's identity gives an equivalent OUTPUT-side form (our
algebra, not a separately sourced output-kernel theorem):

    ||W||_*^2 = min_Omega tr(W Omega^+ W^T),
    Omega>=0, tr(Omega)<=1, range(W^T) subset range(Omega),
    Omega*=sqrt(W^T W)/tr sqrt(W^T W)             (W!=0).

Omega couples gene columns; it is a regularization metric, not identified
biological programs or residual covariance. A low-dimensional factor W=UV^T is
an interpretation of a low-rank solution. Choosing a hard factor rank and
optimizing U,V changes convex optimization and provides no AEP global guarantee.
Monotonic fitted rank versus lambda was left as a further theory question by
Sec7. Use the matrix norm to construct sharing, not an old rank/cap/seed rescue.

Two explicit output bridges delimit what can be implemented:

1. **Signed fixed-map transfer:** mu_raw=b+phi(H)^T W. The original square-loss
   fit is convex and may predict negative counts. Deployment clipping
   max(0,mu_raw) weakly improves each squared error when Y>=0, but does not equal
   fitting the clipped mean; that clipped squared-loss objective is generally
   nonconvex. A softplus link also changes convexity. Including b in the penalized
   W shrinks the intercept; an unpenalized/separately penalized b is our explicit
   modification. Neither b nor a patient offset may be calibrated with held RNA.
2. **Native-positive lifted transfer:** for fixed H and declared native support,
   let C_pi>=0 be its PSD quadratic feature statistic and Q_g>=0. Set

       mu_pig = b_g + <C_pi,Q_g>,  b_g>=epsilon>0,
       W=[svec(Q_1),...,svec(Q_G)],
       min_(b,Q_g>=0) L_pat + lambda ||W||_*^2.

   Here >=0 for C,Q means PSD, not entrywise nonnegativity. `svec` uses sqrt(2)
   on off-diagonal entries, so its Euclidean geometry equals Frobenius geometry.
   This changes independent PSD estimation into SHARED gene-output estimation
   and separates intercept from penalized morphology. It stays convex at fixed
   H; PSD cones guarantee nonnegative deployment means for every lawful C>=0.
   It adds a lower envelope b_g and may restrict the mean family; b is not an
   oracle patient intercept. The square-root metric update is still algebraic,
   but PSD-constrained block convergence and any kernel reduction need a fresh
   argument: projection onto the fitting input span need not preserve Q_g>=0.
   Source Theorem4 must not be borrowed for this constrained class.

Native units are part of either bridge. If C and image features are dimensionless
per-native-support summaries, b and Q are captured counts per native support,
L_pat and ||W||_*^2 are counts squared, and lambda is dimensionless. If C instead
sums elementary supports with lawful geometry weights, Q has counts per elementary
support, the intercept needs the same known support mass, and the penalty's units
must be reconciled explicitly. Do not convert a native sum to an average to reuse
a numerical lambda. All feature normalization/centering, kernels, b, Q, Omega and
panel choices must be fit-only and refit inside each required fitting fold.

## Transfer conditions, finite data and the next useful discriminator

The mechanism is lower-variance joint estimation when several gene mean
functions share predictive image directions. It does not assume equal feature
importance or signs across genes. Correlated counts alone do not establish this
condition: shared depth/noise or patient effects can produce correlation without
shared H-predictive means. Full-rank or patient-specific signal can be harmed by
the same shrinkage. Native captured-count scale is recoverable from H-only inputs
only insofar as the fitting/deployment observation law makes it predictable.
An unobserved independently varying capture multiplier cannot be reconstructed
by coupling genes or adding an intercept.

Squared loss targets a population conditional mean in an unrestricted family;
finite penalization, fixed representations and source weights give a restricted
projection. Sec7 explicitly leaves learning-theory analysis for future work.
This paper therefore supplies no finite-sample patient-risk bound, domain-shift
identification, negative-transfer exclusion or guarantee for an unseen patient.
No generic nonlinear global optimum, clinical program identity or novel-field
priority follows from this packet. [Author manuscript pp32-34.]

An implementable proposal is: fit the matrix-coupled mean and explicit intercept
using only fitting patients; select the declared coupling/normalization rule by
other-fitting-patient native risk; refit on all fitting patients; deploy the saved
gene functions on H-only native supports. This patient-risk selection protocol
is our addition and must use genuinely grouped fitting folds. Choosing it from
the repeatedly viewed development patients remains adaptive engineering.

The smallest informative comparison would hold H inputs/native units/intercept/
patient weights fixed, compare joint spectral coupling with independent heads,
and separately compare the old intercept treatment. Count all inner and final
fits and covariance/spectral work. A known-law check should include shared-signal,
unshared-signal and H-unpredictable scale regimes; this paragraph is a proposed
discriminator, not an executed test or release. New source and a prospective
finite card remain the hub's responsibility.

D243's -19.8058% primary, explanatory PSDdirect+11.2975% and lower fitting error
with worse held risk remain failures/observations, not causal diagnoses. D245's
saved decomposition says88.6% of reference-over-direct MSE excess lies in the
gene-mean residual component; it does not isolate technical depth from tissue,
source or model shift and licenses no held calibration. Those are hub-supplied
saved-metadata facts, not newly analyzed arrays in this packet.

## Completion boundary

COMPLETE_STOPPED. No helper/child, background process, scientific data/outcome-array
read, author-code import/invocation, model, fit, test, server/GPU call, install,
credential access, canonical/index/Git mutation or external contact occurred.
Only small primary-paper/landing downloads, PDF extraction/rendering, local
metadata inspection and these owned text writes were performed. All tools are
terminal. Source JSONL pins the paper, landing and twelve actually viewed renders;
the final message supplies the two deliverable hashes.
