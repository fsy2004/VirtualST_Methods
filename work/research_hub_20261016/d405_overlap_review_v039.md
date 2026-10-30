# D405 supported-overlap functional reconstruction

Status OPEN_CONSTRUCTION. Independent mathematical reconstruction from the
information/observation contract, followed by the current overlapping-programme
section. This document specifies a repair; it is not a source review, scientific
result, real fitting authorization or maturity verdict. No scientific source was
executed and no new overlap source was inspected. Only this MD and its JSON
receipt were written. Both requested goals remain UNPROVEN.

## Reconstructed object and lawful information

The unit of independent evidence is the reported patient/source group, not a
spot, gene, crop, seed or latent configuration. The task retains every original
H support, native integer captured-count target, observed zero and original
ordered output panel. Missing counts remain absent. E0 image descriptors are
not cells or calibrated physical capture units. The current mathematical learner
may assume supplied lawful H; this does not certify admission of all197 original
image tokens or a production adapter for the retained HER2ST material.

At each support let Z in {0,1}^P have H-conditioned tree potentials and let
K=2^P. Auxiliary composition is

 pi_a(z)=softmax_a(v_a+U_a'z),
 C(y_A|N,H)=sum_z w_z(H) Mult(y_A;N,pi(z)).

All emissions, response effects, H functions and mixture weights are unknown and
fitted inside the admitted training groups. Initial numerical symmetry-breaking
is not a grant of known components, pure programmes or oracle assignment labels.
Programme is a statistical factorization, not a biological cell identity.

The full deployed native functional is

 m_A(H)=d(H) sum_z w_z(H) pi(z),
 m_g(H)=sum_z w_z(H) lambda_g(z),  lambda_g(z)=exp(b_g+W_g'z), g in B.

d(H) is learned from fitting native A counts. Conditional allocation alone
does not determine its scale. Query receives H and saved fitted functions,
never RNA, observed N, a mask-derived total or fitted-source posterior.

Source cancellation uses the entire auxiliary block and scalar-vector/programme-
vector independence conditional admitted H/source. For D_i=T_s U_i L_s(H_i),
Poisson(D_i*pi_a(Z_i)) factors into Poisson(N_i;D_i) times multinomial allocation.
Joint integration over shared T and block-shared U leaves p(N vector|H) times
the product of conditional mixtures. Gene-private factors and arbitrary partial
gene masks generally break this identity. Target B additionally needs its own
conditional mean-one nuisance/transport assumption; arbitrary auxiliary L_s(H)
does not establish it.

## Concrete equal-auxiliary-law / different-native-mean construction

Take P=2 and two supported H strata h0,h1. There are two auxiliary genes with

 pi(z1,z2)=(.2,.8) when z1=0, and (.8,.2) when z1=1.

This is an admissible additive log-ratio emission model: relative to auxiliary
gene2, v=-log4, U_1=log16 and U_2=0. No component is a pure/anchor composition.
The second programme is invisible to this auxiliary block.

Let a(H)=P(Z1=1|H)=(.25,.75). Define two positive coactive prior laws with
marginal b(H)=P(Z2=1|H):

 model I: b=(.25,.75); model II: b=(.5,.5).

For both set positive covariance c=.02, with

 p11=ab+c, p10=a(1-b)-c, p01=(1-a)b-c, p00=(1-a)(1-b)+c.

All four cells are strictly positive. In order (00,10,01,11), model I gives
(.5825,.1675,.1675,.0825) at h0 and
(.0825,.1675,.1675,.5825) at h1. Model II gives
(.395,.105,.355,.145) and (.145,.355,.105,.395).
Each is exactly a two-node tree prior, using
eta1=log(p10/p00), eta2=log(p01/p00), J=log(p11*p00/(p10*p01)).
Thus the example permits nonzero coactivity and H-conditioned potentials.

For EVERY full-block N and every allocation y, both auxiliary laws equal

 (1-a(H)) Mult(y;N,(.2,.8))+a(H) Mult(y;N,(.8,.2)).

Choose the same independent nuisance distribution and d(H)=4 in both models.
Then their source-joint auxiliary count laws and all A native means coincide:
m_A=(1.4,2.6) at h0 and (2.6,1.4) at h1.

For a B gene set lambda(z)=exp(log3*z2), namely1 or3. Its native means are

 model I: (1.5,2.5); model II: (2,2).

These differ ON supported H, despite equal auxiliary laws. The different prior
tables are not mere permutations of the same four weights. This is an
auxiliary-null programme direction, not a rare unseen-combination example or
source-capture confounding. The laws are a counterexample supplied to the
constructor, not known seeds supplied to a fitting algorithm. Swapping which
bit carries the auxiliary effect gives further equivalent auxiliary embeddings;
the native response must transform too for that swap to be a harmless gauge.

The example violates distinct/full-rank auxiliary-emission sufficiency, exactly
as allowed by the current general family. It does not refute a theorem that
explicitly excludes redundant auxiliary programmes.

## What additional information identifies the functional

Three claims must be kept separate.

1. **Auxiliary law identification.** At a fixed repeated H stratum, a two-category
   K-state mixture has factorial moments m_j=sum_k w_k p_k^j. If K distinct
   interior p_k have positive weights and moments through2K-1 are observed,
   the annihilator h(t)=product_k(t-p_k)=t^K+sum_{r<K}a_r t^r satisfies
   sum_{r=0}^K a_r m_{r+j}=0 for j=0,...,K-1. Its Hankel matrix is a positive
   weighted Vandermonde Gram, so solving for a, finding distinct roots and
   solving for weights recovers the unordered emission measure. Binomial
   totals N>=2K-1 supply these moments. This is a sufficient population
   reconstruction, not an assertion that sparse continuous-H data provide
   those conditional moments or that near-colliding roots are stable.
   At N=1 only the composition mean is observed; distinct components alone
   do not identify a K-state mixture from such conditional data.

2. **Embedding identification.** Even an identified unordered auxiliary measure
   does not automatically identify binary coordinates. A useful sufficient
   extra condition is full-column-rank U and all2^P distinct positive-weight
   configurations: log(pi_a/pi_ref) are the vertices of the full-rank
   parallelotope v+U{0,1}^P. Its affine hypercube embedding is unique up to
   bit permutation and bit complements. Those gauges preserve the whole
   exp(b+Wz) response family by transforming b,W. This condition requires
   |A|-1>=P and is sufficient rather than necessary. Low-rank/near-colliding
   auxiliary geometry requires separate analysis; the one-bit witness does
   not settle it. Auxiliary data still do not identify unknown B effects W.

3. **Native functional identification.** If the FULL observable joint law
   including Y_B is the same and finite first moments are observed with positive
   ignorable mask probability at H, the corresponding B conditional means
   must coincide there. Population native MSE has that unique mean minimizer.
   It can therefore identify a native function without identifying programme
   labels or geometry. This statement needs label coverage on the claimed H
   support and the declared target-source law. Finite samples, extrapolation,
   informative masks and source/H confounding do not inherit it automatically.

For fixed identified flat weights, stack fitting rows into P_F and let c_g be
the K positive state means. Native equations are m_F=P_F c_g. A query functional
p_*'c_g is identified iff p_* belongs to the row span of P_F (locally within
interior positivity constraints). Full column rank identifies every c_g, but
is stronger than identifying a particular query mean. A null direction v with
P_F v=0 and p_*'v!=0 supplies two positive nearby c vectors with the same fit
means and different query means. Ridge chooses one; it does not create data
identification.

For structured response theta_g=(b_g,W_g), its local mean Jacobian is

 t_g(H)=E_{w(H)}[lambda_g(Z)*(1,Z')].

A positive source-weighted Gram sum_i omega_ig t_g(H_i)t_g(H_i)' of rank P+1
identifies response parameters locally when the gate is fixed. Joint unknown
gate/emission estimation requires the nuisance-adjusted joint information,
not this conditional Gram alone. Global equivalent branches can remain. In
the counterexample, B labels at both supported strata distinguish the two
displayed native functions; a different latent representation may still fit
those labels by moving the B effect to the visible bit. No molecular programme
identity is recovered by doing so.

## The positive estimation change and its strongest flat explanation

The actual shared restriction is additive auxiliary LOG RATIOS and additive
native LOG STATE MEANS, not the word programme. For P=2,

 logratio_a(11)-logratio_a(10)-logratio_a(01)+logratio_a(00)=0,
 loglambda_g(11)-loglambda_g(10)-loglambda_g(01)+loglambda_g(00)=0.

Unknown emissions of common combinations help estimate those of rare but
supported combinations. Under a correct restriction this reduces parameters
from K state values per gene to P+1 effects. In an illustrative local cellwise
log-response experiment, variance of the pooled estimate
ell11=ell10+ell01-ell00 is V10+V01+V00 plus their covariance terms, versus V11
for an independently estimated rare combination. Pooling can help when the
former is smaller and the relation is correct. Unknown state weights,
emissions and assignment must contribute their own uncertainty; the cellwise
formula is a conditional explanation, not an attained precision result.

A flat K-state conditional mixture can represent the SAME law, H prior and
native functional. A generic same-teacher model can also impose the SAME
low-order sharing. Neither auxiliary nuisance cancellation nor identification
therefore provides an irreducible-information or population-expressivity edge
over that reference. If its regularizer and optimization reproduce this entire
operation, it is an equivalent estimator, and no separate benefit survives.
The useful testable change is finite-sample structured shrinkage/optimization
under supported overlap. It must be compared with sufficiently regularized
flat and nested same-teacher estimators, not just an unregularized table.

## Constructive repair: native-selected soft interaction pooling

Replace unsupported hard geometry extrapolation by a complete continuation
between the structured and flat operations. This can be implemented independently
of the already frozen one-bit and Gamma learners.

Let x_p=2z_p-1 and chi_S(z)=product_{p in S}x_p. These Walsh characters obey
2^-P sum_z chi_S(z)chi_T(z)=1[S=T]. Add higher-order residual
tables to the structured log-ratios and native log means:

 log(pi_a(z)/pi_ref(z))=v_a+U_a'z+sum_{|S|>=2}delta_aS chi_S(z),
 loglambda_g(z)=b_g+W_g'z+sum_{|S|>=2}gamma_gS chi_S(z).

The reference auxiliary row is identically zero. These are EXCLUSIVELY
|S|>=2 residuals: the dimension per response/log-ratio row is K-P-1.
Do not add a raw K-vector residual on top of b,W or v,U: that duplicates constant
and singleton directions. A common global ridge then reduces the effective
penalty by splitting a low-order effect across two parameter blocks, creating
an artificial advantage unrelated to releasing interactions.

The exact conversion of existing binary coefficients is

 alpha_empty=b+(1/2)sum_p W_p, alpha_{p}=W_p/2,
 b=alpha_empty-sum_p alpha_{p}, W_p=2alpha_{p},

and identically for (v,U). Thus adding orthogonal Walsh residuals does not
redefine the baseline native functional. Preserve the original common penalty
on its original low-order parameters, or transform that SAME quadratic penalty
by the displayed inverse map; do not silently substitute an unrelated isotropic
Walsh ridge. Residual penalty is separate and exactly zero at zero residual.

For tree prior energy eta'z+sum_(p,q in tree)J_pq z_p z_q,

 kappa=(1/2)sum_p eta_p+(1/4)sum_edges J_pq,
 alpha_p=eta_p/2+(1/4)sum_{q incident p}J_pq,
 alpha_pq=J_pq/4 for tree edges.

The constant kappa cancels from the normalized prior. Inverse maps are
J_pq=4alpha_pq and eta_p=2alpha_p-2sum_{q incident p}alpha_pq.
Add ONLY Walsh subsets absent from the structured span: exclude the empty
subset, all singletons and chosen tree pairs. For a connected chain this adds
K-1-P-(P-1)=K-2P state-energy directions. P=2 already has a full four-state
prior: there is NO genuine extra prior interaction. P=3 adds the non-chain
pair and triple. P=1 has no response/log-ratio higher-order direction either:
two positive state means already span the unrestricted two-state response.

Each omitted prior coefficient uses the same bounded scalar functional-head
family on the SAME shared H representation as the existing potentials. Supply
the structured energy route explicitly, then add only omitted characters.
Do not give flat an undeclared second H encoder or claim that a generic head
without this route automatically contains the structured predictor. Extra
output slots/parameters are charged even though the H representation is shared.

At zero residual all structured native functions and conditional laws are
retained exactly. At zero interaction penalty and a complete state basis the
law is a K-state flat mixture with unrestricted state tables, within the
declared numerical domain and common H functional opportunity. The distinct
same-teacher nested native-H response remains necessary: flattening state tables
alone retains a K-mixture response architecture and does not release every
H-only native-function restriction. In particular P=1 would otherwise have
no nontrivial response-removal control at all.

Use full original-panel source-balanced native MSE plus beta times exact
conditional NLL, the common baseline penalty and separate interaction penalties
lambda_A||delta||^2+lambda_B||gamma||^2+lambda_prior||xi||^2. The grid of finite
work and penalties is fixed before outcomes and includes beta=0 and the flat
zero-penalty option; very large penalties approximate the hard sharing model.
The constrained structured model itself can be explicitly retained rather than
silently equating a large finite penalty with an exact zero residual.

Complete finite operation:

1. Fit H preprocessing only inside each actual training-source fold. Initialize
   shared unknown emissions and log responses with saved small asymmetric seeds
   and fitting masked means; supply no known state labels or true emissions.
   Pair structured and flat initial functions by evaluating the same initial
   configuration tables/energies, with residuals zero. Preserve every finite
   seed/failure rather than retrying until a favourable geometry appears.
2. Enumerate all small-P configurations. Compute exact conditional allocation
   posteriors from fully observed A blocks. Form the negative complete-data
   expectation plus frozen posterior entropy, SAME all-panel native risk and
   actual penalties. Count no-eligible sources by the declared zero-teacher
   convention while keeping their original native denominator.
3. Update ALL active H/prior/emission/response/total/residual parameters by
   finite bounded projected or damped steps and full-surrogate backtracking.
   Every trial recomputes native A and B means. Retain the previous complete
   state on rejection/nonfinite values; check actual gradients and actual full
   objective. A conditional multinomial MLE is not a valid isolated emission
   update because A native risk also depends on pi and H activity.
4. Choose teacher weight and pooling strength using only held FITTING sources'
   full native risk, with all optimization/selection work charged. Check whether
   low-order pooling actually changes predictions and remains stable across
   source folds. Near-singular geometry is a warning to back off sharing, not
   an excuse to assert that a ridge-selected geometry is identified.
5. Refit the selected finite recipe inside its permitted training groups and
   save H preprocessing/map, all state-energy/emission/response/total parameters,
   basis/configuration ordering, panel/block/mask rules, bounds and selection
   provenance. Query uses H only and emits every A+B gene in original units.
   Optimizer/posterior/count/total training objects remain separate.

For the unrestricted positive B-state-mean control with fixed H weights, the
native-head subproblem is bounded weighted least squares in c_g, with Hessian
2 P_F' Omega_g P_F plus its DECLARED quadratic penalty. A finite coordinate
solver with projected-gradient residual and full-objective acceptance is a
stable complete control. Log-interaction penalties generally destroy this
quadratic subproblem; then use the actual penalized gradients and backtracking,
not the unpenalized closed form.

For R-dimensional shared H representation, additional auxiliary/B table
parameters are (|A|-1+|B|)(K-P-1), and additional affine prior-output parameters
are (R+1)(K-2P) for a connected chain. Non-affine scalar heads need their actual
saved parameter counts instead. No duplicate constant/singleton/edge directions
are included. Walsh interaction squared norm is exactly uniform-state squared
function norm because of orthogonality; this is not the observed-H risk metric.

With unrestricted response interactions, exact B means generally require
enumeration rather than a tree tilt: cost becomes O(nK(|A|+|B|)) per evaluation,
plus H and finite trial/selection work. Parameter growth and H-prior capacity
must be charged; equal optimizer steps are not equal computational opportunity.
This is a complete soft-pooling estimator proposal, not implemented here.

The strongest flat comparator should receive this same interaction-shrinkage
opportunity. If it is then algebraically identical, report equivalence. A useful
new operation may be the conditional learning-and-pooling estimator as a whole;
it cannot be rescued as a uniquely molecular improvement by renaming the same
generic predictor. Preserve a scientific loss or equivalence as such.

## Losing regimes and endpoint bridge

Auxiliary-null bits, nearly duplicate compositions, rare coactivity, insufficient
within-source H rank, source-dependent gene capture, incomplete/informative A
blocks, target nuisance correlated with H/programmes, and true high-order B
responses all defeat parts of the proposed sharing. Native labels can rescue
covered mean functions without rescuing latent interpretation; they cannot
identify arbitrary unsupported H or remove target transport assumptions.

Under a correct shared target law, native risk decomposes into common count
noise R_noise plus conditional-mean error E. The relative gain versus a strong
reference is (E_ref-E_new)/(R_noise+E_ref), not the relative reduction of mean
error alone. A20% raw-count goal requires E_ref-E_new>=.2(R_noise+E_ref).
Even perfect programme identification may fail this bound when the noise floor
dominates. No such quantities were estimated here.

## Source depth and next consumer

Read current AGENTS, scientific-brainstorming and construction-learning;
d405_scientific_integration opening; real_input_contract_v037 through the lawful
train/query recipe; study_inputs_contract opening/interface boundaries; the
current full-panel/overlap/identifiability/comparator section of
d405_programme_learning_v039; EVOLUTION sections1-2 and its observable-law
objective; and P0 finite learning through its direct/generic equivalence repair.
These are actual project-primary readings, not a claim of fresh external paper
Methods retrieval. The moment, rank, cancellation and counterexample equations
above are independently reconstructed here.

Root's next consumer can implement the structured candidate and genuinely
sufficient-K flat law separately, verify unknown-emission fitting and all-panel
saved-H query, and decide whether to add the soft interaction continuation.
No overlap source was frozen/inspected for this task. Further source checks
would certify only their named finite conduct. This reconstruction and any
following software pass do not establish either original scientific goal.
