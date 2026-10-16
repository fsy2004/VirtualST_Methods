# Pure native-query construction and a fixed-mean direct estimator

2026-10-17. Method-worker slice under the central hub's disjoint assignment.
This is a generic computational construction and necessary strong baseline for
unselected candidates. It selects no clinical panel, patient partition, kernel
band, scientific endpoint or final mainline. No real counts, embeddings or images
were opened; no scientific fit or encoder computation was run. Frozen v001/v002
files and their 42-check history remain unchanged.

## One fixed query on a common measured base

A base coordinate is the exact pair (native support ID, literal gene ID). A
sparse nonnegative linear form a defines a program/region sum a^T Y. A query
contains fixed forms and directed kernel terms (a_e,b_e,k_e), k_e>=0, with fixed
positive mass k_+=sum_e k_e. Its observed corrected label is

T_K(Y)=sum_e k_e[(a_e^T Y)(b_e^T Y)-sum_l a_el b_el Y_l]/k_+.

Its latent captured-intensity target is

F_K(H)=E[sum_e k_e(a_e^T Lambda)(b_e^T Lambda)/k_+ | H].

The sufficient second-order measurement premise is E[Y|Lambda,H]=Lambda and
Cov(Y|Lambda,H)=diag(Lambda); conditional independent Poisson capture is one
sufficient law. This gives E[T_K|H]=F_K. For finite risks, proper squared-loss
differences against the same noisy T have the same expected difference against
F_K. Finite fourth moments are a sufficient integrability condition; dependence
among many edges does not create independent donors. Shared capture S leaves
S^2 in the intensity product; this is not capture-free biological interaction.

Overlap is defined on that SAME base, not by region/program names. Two different
region IDs may share coordinates and need the diagonal correction. Disjoint
native supports have zero correction even for the same gene. Disjoint programs
at different supports also have zero correction, so factorial correction itself
would not supply an operative gain for that first proposed clinical query.

`query.py` implements immutable sparse forms, directed kernels, exact-ID native
fields and explicit query results. Every nonzero-weight base needed by a positive
kernel term must be observed. Missing gene/support IDs, missing mask entries,
empty active forms or an empty kernel produce unavailable results with no scalar
value. They do not produce zero, drop an edge, or change the fixed denominator.
Native observed zero counts remain valid. Zero-weight terms do not require data.
Invalid fractional/native-count values are not silently rounded. Input reordering
is resolved by exact IDs, never by positional assumptions.

The shared `query_contract_id` identifies the prospective rule across cases.
A separate instance fingerprint binds actual forms, native coordinates, kernel
and ancestry. Query results also record input identity, contraction type and
mean-checkpoint identity where applicable. Kernel origin is declared fixed or
image/geometry based; these metadata strings do not prove a caller never used
RNA when constructing the query.

## Keep products of means and full moments distinct

For the SAME frozen conditional means mu(H), the mean-product baseline is

Q_mu(K)=sum_e k_e(a_e^T mu)(b_e^T mu)/k_+.

`mean_product_query` computes this object. `second_moment_query` instead accepts
lazy base-pair moments E[Lambda_l Lambda_m|H], with no shot-noise subtraction or
mean substitution. `finite_law_query` enumerates a supplied finite nonnegative
intensity law, not noisy count draws. Those calls use model-output availability;
they do not silently obtain target-RNA availability or values. A callback's
finite entries alone do not prove joint-law coherence. Means do not identify
full moments, and moments do not identify threshold-event probabilities.

The closest prior-art packet explicitly retains STFlow's whole-slide joint law,
existing deterministic predicted-mean program-coupling analyses and factorial
moment objectives. This construction claims neither first coupling nor a new
general moment principle. Direct query accuracy, sharing or total cost must earn
any subsequent useful method increment.

## Direct fixed-mean residual ridge

For each declared query observation d, construct H-only features z_d and the
same fixed Q_mu,d. Fit

beta_hat=argmin_beta sum_d w_d[z_d^T beta-(T_d-Q_mu,d)]^2
                         +lambda sum_j r_j beta_j^2;
f_direct(H,K)=Q_mu(H,K)+z(H,K)^T beta_hat.

lambda and r are explicit fixed settings, not outcome-selected defaults.
An intercept is unpenalized by default; all other standardized features receive
unit penalty unless a different fixed vector is supplied. Learned centers/scales
use fitting rows only. The solver uses an augmented weighted least-squares/SVD
system rather than squaring the design condition number through normal equations.
Returned rank/singular values and fixed tolerance are computational diagnostics,
not population identifiability or source-transfer guarantees.

`ridge.py` makes target availability, ordered sample IDs, per-instance query
fingerprints, shared rule identity and target-input ancestry mandatory at fitting.
They must match the H-only feature batch exactly. The model persists separate
H-input and target-measurement ancestries, training sample/query identities,
the mean checkpoint, image-feature producer, scales, coefficients and penalty.
New prediction instances may differ from training instances but must retain the
same rule, mean checkpoint, feature schema and image producer. Unavailable
predictions are explicitly NaN/unavailable; fitting and risk evaluation never
silently form a smaller complete-case population. A separately justified observed
population would need its own declared input contract.

The target is T-Q_mu. It is NOT (Z_A-m_A)(Z_B-m_B) minus overlap. With imperfect
means, the latter is a different target; adding m_A m_B back does not repair the
raw query-risk identity. A constructed example fixes m_A=m_B=1 and observations
(1,2),(3,4): the direct constant query target is7, whereas the centered-product
construction plus the same mean product gives4.

Features can include an intercept, Q_mu, separately pooled left/right H features,
oriented cross features and shared context. The outer product of separately pooled
features is generally different from a kernel-weighted average of pair outer
products. The stronger directed-pair outer can be supplied explicitly; it has a
different saved feature schema. Neither option is symmetrized. Image pooling,
query correspondence and fit-only feature production remain caller obligations.
No RNA value, target total or response-based region enters the feature API.

This model targets QUERY-level loss. Averaging edge squared errors and squaring
an averaged query error have different finite-family optima: edge errors(2,-2)
give mean edge loss4 but query-average error0. The class rejects an edge-granularity
label in place of the query contract. If a structured rival trains on edge labels,
the direct control must receive the same labels/context and aggregation rule;
these supervised observations are not extra independent patients.

The ridge output is an unconstrained squared-loss prediction. No unilateral
positivity clip is used. A future positive output rule would change the estimator
and must be declared/matched. No residual MLP is implemented in this slice.

## Analytic finite-law and restricted lognormal readouts

`readouts.py` implements supplied-law calculations only. It does not fit a large
structured family. In the mean-preserving finite-atom construction,

d_l=sum_r p_r a_lr>0; v_lr=a_lr/d_l;
P(J=r|H)=p_r; Gamma_l=mu_l v_lJ;
E[Gamma_l|H]=mu_l;
M_lm=mu_l mu_m sum_r p_r v_lr v_mr.

Means and moments arise from the SAME nonnegative law and gate/atom weights.
Program/region readouts are linear maps of the underlying common base law, which
preserves redundant/overlapping program identities. A separately supplied positive
PSD program moment matrix would not establish compatibility with the given mean
or with underlying gene-level linear constraints. Exact exclusion requires atom
zeros to be allowed; d_l must remain positive. Finite rank/atom count still
restricts possible conditional laws.

The restricted lognormal comparator has Gamma_l=mu_l exp(Z_l-C_ll/2), Z Gaussian
with PSD C, so M_lm=mu_l mu_m exp(C_lm). Its covariance kernel is distinct from
the query kernel: native adjacency is not automatically PSD. Signed loadings may
encode anticorrelation. Nonnegative loadings with a nonnegative kernel would
exclude it. These are model assumptions, not image evidence.

The exact exclusion fixture Gamma=(B,1-B), B Bernoulli(1/2), has means1/2,
diagonal second moments1/2 and cross moment0. A lognormal matching those marginals
requires C_11=C_22=log2 and PSD C_12>=-log2, hence cross moment>=1/8. A two-atom
nonnegative law represents the zero exactly. This is a representation comparison,
not evidence that the atom family predicts tissue better.

At identical normalized atoms all1, covariance-direction first derivatives
collapse to zero; at zero lognormal loadings the loading derivatives also vanish.
Pure analytic/finite-difference checks retain these traps and distinct nonzero
initialization examples. No structured optimizer is launched. Persistence uses
numeric no-pickle arrays plus ancestry/integrity metadata; hashes detect accidental
mismatch, not adversarial rewriting of every artifact.

## Complexity, evidence and next boundary

Sparse count/mean contractions touch only active form coordinates and terms.
Finite-law contractions cost O(RS+RE) for active form size S, E terms and R atoms.
Arbitrary pair callbacks may require O(sum_e |a_e||b_e|) requested base pairs;
requested atom pair readouts avoid a dense base-by-base moment matrix. Full
lognormal covariance validation in this tiny-law utility uses a small dense matrix,
not a claimed scalable whole-transcriptome implementation.

For N query observations and P explicit regression features, augmented ridge
uses O(NP+P^2) storage and a dense least-squares solve. Outer features have quadratic
image-feature width; the old768D cache is not a free efficient589824-feature
baseline. Any practical fitting-only reduction/context encoder and its cost must
be specified later. There is no measured accuracy, speed or label-efficiency gain.

Checks and exact final hashes live in the completion receipt in this directory,
with actual captured unittest output under the matching ignored work directory.
All arrays are tiny hand-constructed or synthetic laws. No scientific validation
or independent confirmation follows from computational correctness.

The clinical metadata remains unchanged: CXCL9/CXCL10 and CD3D/CD3E/CD8A/CD8B are
external proposed programs, all absent from the old128gene panel; A1 raw headers
lack CD3E. This slice does not choose them, drop CD3E/A1, substitute genes, read
their numeric values, or establish a new panel/mask/role contract. Scanner mpp,
footprint and calibrated physical bands remain unknown; native support is not
cell contact or mature TLS. Existing eight cases retain their adaptive history.

Source foundation: the frozen cross-domain `critical_math.md`, `synthesis.md`
and associated source/read-depth ledgers. The hub must integrate these generic
components and define an actual supported prospective query before any scientific
run. A single scalar query does not establish an operator advantage; mean product,
the same-query direct residual estimator and matched joint-model readouts remain
necessary controls. Final scientific mainline remains user-reserved.


## Finite implementation review

The independent ridge review identified a reproducible ordinary-scale issue:
six equal weights have a floating-point sum just below1, which gave an exactly
constant Q_mu column a fictitious tiny standard deviation and unstable shifted
predictions. Weighted moment arithmetic now divides by its actual positive weight
mass, and exact constant columns retain their exact center with scale1. The
six-row fixture tests both lambda0 andlambda1. Per-column magnitude scaling also
preserves tiny nonconstant1e-200 spreads instead of calling them constant.

The target-identity interface was tightened during review: availability, ordered
sample/instance fingerprints, rule identity and target-input ancestry are now
mandatory and stored separately from image ancestry. Focused rechecks cover
identity rejection, scaling and exact no-pickle reload. The original review is
retained in the ignored work report pinned by the completion receipt.

Root integration also found that a positive kernel referencing an empty active
linear form could have returned a legitimate mathematical zero. Under this
scientific query contract it must instead be unavailable. That behavior is now
checked across all four contraction functions. Zero-weight inactive forms and
actual observed zero counts retain their distinct valid behaviors. These are
computational repairs, with no scientific outcome observed or reinterpreted.
