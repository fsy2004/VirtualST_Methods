# D405 V039 current all-Walsh conditional programme law

Status UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION. This is a
NEW bounded statistical law, replacing the former binary fixed-chain source.
The immutable older law and its overlap25/initializer33 constructed checks,
including preserved FIRSTFAIL history, remain recoverable at Git commit
903aaef4e3709faf0b7a736f330fd7159f5fd489. They do not validate these new bytes.
Owner verification is AST parsing only; no imports, fits, scientific data,
labels, installs, downloads, servers or Git actions were executed.

## Whole operation and actual basis repair

The actual canonical HField/TrainingField/FeatureScaler/WholeHEncoder and
PartitionContract remain the interfaces. Every supplied native H node and its
recorded geometry, local context and all-key whole-field attention are retained.
The learned H representation f is a simplex. E0 descriptors are not cells.

Configurations z are all lexicographic binary tuples, P<=6, K=2^P. Actual
coefficients use spins x=2z-1 and Walsh characters chi_S(x)=product(x_p,p in S).
The saved degree order is constant, singletons, all pairs, then higher degrees,
with lexicographic subsets within degree. Characters are orthonormal under the
uniform configuration measure. The deterministic states, spin mapping, subset
mask, degree vector and full K by K basis are actual saved/validated tensors.

H produces a signed bounded coefficient for EVERY singleton and EVERY pair,
using per-coefficient affine rows followed by odd bound*tanh(raw/bound). There
is no fitted constant prior energy and no fixed chain. Auxiliary reference-gene
log ratios are v_a+U_a*x with reference A row fixed exactly0. Native B log rates
are b_g+W_g*x. U/v/W/b are now SPIN coefficients despite retaining API names.
The auxiliary scalar-total map d(H)>0 remains a separate bounded H head.

Native predictions retain every original panel gene/order:

    m_A = d(H) sum_x p(x|H) pi(x),
    m_Bg = sum_x p(x|H) exp(b_g+W_g*x).

All current energies, conditional mixtures and native expectations use exact
K-state enumeration. No tree-partition or linear-time inference claim applies.
Symmetric degree-family bounds are part of the new law, not rate clipping.
The validator bounds actual coefficient sums, including the number of HIGH
features, before admitting exponential ranges. Some large-P/full-HIGH choices
therefore require smaller bounds rather than silently clipping rates.

Signed bit permutations sign/permute Walsh coefficients only WITHIN degree.
All pairs exist, all corresponding head rows have the same capacity/bounds,
and every family/degree has symmetric boxes and coordinate-independent L2.
This repairs the old orientation-dependent binary boxes/ridge. Simultaneous
transformation of ALL auxiliary/native/prior coefficients plus state indexing
preserves the regularized statistical law. This is not a claim that arbitrary
finite optimization trajectories or fixed random seeds are equivariant.

## Nonredundant hard/soft/flat pooling and actual penalties

Hard sharing is free_flat=False. free_flat=True adds ONLY response/emission
Walsh degrees>=2, Dr=K-P-1 per nonreference A/B row, and optionally prior
Walsh degrees>=3, Dp=K-1-P-C(P,2). It does not add duplicate constants,
singletons, pairs or reference-state energy tables. P1 has Dr=Dp=0. P2 has
Dr=1,Dp=0; P3 has Dr=4,Dp=1. HIGH coefficients start exactly0. Optional head
construction restores RNG, so common initialization and complete initial
objective including penalties match between arms.

FitSpec explicitly selects prior_single_penalty, prior_pair_penalty,
auxiliary_constant_penalty, auxiliary_single_penalty, native_constant_penalty,
native_single_penalty, prior_high_penalty, auxiliary_high_penalty and
native_high_penalty. Every value is finite nonnegative. LOW defaults1e-6;
HIGH defaults0. Common ridge applies ONLY to encoder/total-map parameters.
HIGH is not charged again through common ridge. H penalties use actual affine
head parameter norm; they are NOT fitting-H-averaged coefficient-function norms.
Emission/native penalties are degree-family Walsh coefficient norms. Uniform
configuration coefficient/function norm equivalence does not equal native risk.
LOW penalties match both arms; zero HIGH penalty supplies the bounded flat
reference, finite positive HIGH penalties supply soft pooling, and hard absence
is exact sharing. A large finite penalty is not hard absence.

Additional parameters are Dr*(|A|-1+|B|)+(R+1)*Dp, final term only when
flat_prior=True. HIGH prior heads have the same odd coefficient architecture
and parameter bound within degree. flat_prior=False is an explicit restricted
reference. All active tensors are updated in finite blocks on the same objective;
there is no privileged latent/known-emission input. If chosen degrees and
penalties coincide, the models are the same estimator.

## Observation, full objective and finite fit

The fixed ordered auxiliary block has at least two original panel genes.
Teacher eligibility requires ALL A counts observed. N0 remains eligible with
conditional probability1; partial totals are not fabricated from missing genes.
The teacher is exact Multinomial(N,pi(x)) mixed by H prior probabilities. Full
native MSE uses every observed A+B entry and original source denominators;
conditional NLL averages eligible rows per source. Each original source has
equal weight, and no-eligible sources contribute zero teacher by fixed rule.
The inherited partition refuses an entirely unmeasured panel gene.

The finite learner initializes directly in the NEW spin law from fitting H and
counts, with unknown small nonzero U/W and all-single/all-pair H head weights.
It never claims exact conversion of an old nonlinear binary H model. At every
step exact responsibilities are refreshed. Tight conditional EM includes the
entropy constant plus SAME all-panel native MSE and the degree penalties.
Joint EM/GD steps change H/prior/A/total parameters; native b/W/HIGH-lograte
parameters instead receive the actual damped GN/QP block described below.
Projected backtracking accepts only finite nonincrease of surrogate AND actual
full objective, otherwise restores the incumbent. No multinomial likelihood-only
coefficient update, rate clipping, hidden unbounded search or optimum claim is
used. alpha0 removes the teacher during this seeded fitting API. edge_zero
removes ALL LOW pair heads; enabled prior HIGH terms can still add dependence.

## Persistence, initializer bridge and work

The new artifact schema is d405.overlap.walsh.predictor.v039. It saves original
panel/A order, H preprocessing, config/degree-bound/head contract, exact basis,
all active LOW/HIGH tensors, total map and fitting ancestry/penalties. It
excludes counts, masks, N, responsibilities, source posteriors and optimizer.
The old d405.overlap.predictor.v039 schema is explicitly REJECTED with a
recovery pointer to Git903aaef; binary coefficients are not silently relabelled.
Reload checks exact tensor/basis closure, types, shapes, finiteness, bounds,
subset order and degree metadata. Query takes only full HField plus optional
target IDs, preserving full H context. Persistence is not training resume.

The separate initializer still computes unchanged source-weighted factorial
moments and binary cube geometry, then converts recovered coefficients via
v_spin=v_binary+.5*sum(U_binary), U_spin=.5*U_binary BEFORE new-bound admission.
It records coefficient and log-ratio functional projection displacement. It
creates new spin all-pair H heads and then performs finite fitting. Paired flat
warm state copies every LOW/basis/preprocessing tensor with HIGH0. Initializer
alpha0 after auxiliary moments/warm fitting remains WARMSTART_ONLY_TEACHING.

LOW costs include O(nK*P^2+nK*(|A|+|B|)) plus H, table generation and fitting.
HIGH adds O(K*Dr*(|A|+|B|)) table work and O(nK*Dp+nR*Dp) prior work, plus
actual gradients/backtracking and selected initialization. Full nK posterior
and dense K by K basis storage remain charged. No empirical memory/runtime
qualification or arbitrary-P scaling follows.

## Actual native B GN/QP learning closure (both arms)

At every outer iteration, native_steps (default1) visits every B gene after
the H/prior/A/total EM/GD steps. Spectral initialization b_steps calls the SAME
native_gn_blocks helper. Both hard and HIGH/flat arms have identical solver
family/knobs; flat dimensions and work are charged rather than declared matched
merely by equal outer counts. native_steps0 explicitly disables this block.

For a fixed actual whole-H prior and allowed constant/single/HIGH Walsh basis,
theta_g contains all active B coefficients. Stream observed supports to form
J_i=sum_x p_i(x)*exp(theta_g'chi(x))*chi(x), exactly m_i E_tilt[chi]. Original
weight1/(S*original_allpanel_observed_entries_in_source) is used without a
gene-specific denominator. Gradient2 sum weight*(m-y)J+2Lambda*theta and
curvature2 sum weight*JJ'+2Lambda are exact for native MSE/GN respectively.
The true Hessian has an additional possibly indefinite residual term: no
convexity/global optimum is claimed.

Positive scalar damping is floor+relative*trace(curvature)/dimension, retried
by finite powers10. qp_steps defaults32, retry cap defaults3, damping floor
1e-6, relative.001, projected-KKT tolerance1e-6. The box QP starts direction0
and uses SIMULTANEOUS projected iterations with scalar1/lambda_max(G). Every
retained inner iterate must decrease its ACTUAL quadratic. This is neither
coordinate-order descent nor projection of an unconstrained GN solve.
Scalar damping/steps, degree boxes/penalties and norm diagnostics commute with
signed permutations. Numerical eigendecomposition failures are recorded.

A non-descent/stalled QP falls back to a simultaneous native projected-gradient
direction with an invariant positive scalar spectral-bound step. A direction
must have finite negative original g'd. Finite backtracking then checks Armijo
decrease of the ORIGINAL full composite objective (default Armijo1e-4),
recomputing actual full means/penalties, never accepting just a quadratic gain.
Rejected trials restore theta; damping retries are bounded and exhausted work
retains the incumbent. Since B does not affect teacher/A/H, this is a valid
native block of the same estimator, including at alpha0.

Reports retain original F/components, exact source weights, QP history/KKT,
damping/retries, accepted/rejected full-F trials, bound hits, retained native
projected-gradient mapping and Jacobian-Gram eigenvalues. Small approximate
box stationarity is distinguished from finite budget/stall/numerical failure;
none is a scientific certificate. Prior caches are built from actual full H
and valid only within this H-fixed native visit. No n-by-d Jacobian is stored.
For d allowed directions the work is O(nK*d+n*d^2) accumulation plus finite
O(d^2) QP iterations/eigen O(d^3), and full-F backtracking, with O(d^2+K*d)
extra coefficient work storage and existing nK/H state. No actual RAM/runtime
qualification is claimed.

## Assumptions and remaining useful-learning questions

Conditional scalar cancellation still requires JOINT nuisance/programme-vector
independence given H/source, programme-independent A total, shared scalar
capture across A genes, and complete-block selection preserving the law. B
requires its own conditional mean-one nuisance law; source/H transport is
unverified. Gene-specific source capture, auxiliary-null bits, missing overlap
support or absent native row-space/Jacobian directions are not repaired by
Walsh closure or ridge. Spectral rank/cube admission is not biological identity.
The flat law contains shared LOW at HIGH0, so any benefit must come from useful
finite-source pooling/optimization rather than exclusive information or
expressivity. Stable unknown emissions, native identification on supported H
and real grouped native risk remain unresolved. No scientific mainline,
resource release, real fit or >=20% gain is claimed.
