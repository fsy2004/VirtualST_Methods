# Native inference by a jointly learned morphology-expression contrast operator

2026-10-19 / D267 / critical construction `/root/native_paradigm_construction`.
Sole repository: VirtualST_Methods. Hub V017 owns integration and all canonical
records. Requested routing: gpt-6-astra/ultra, without fallback; hidden runtime
identity is not independently attested. Status: COMPLETE INTERNAL CONSTRUCTION;
NEW source is proposed, not written or executed. Final mainline remains user-owned.

## 1. Recommendation and the concrete useful change

Develop **PMRI with a joint native contrast operator (PMRI-JCO)** as one complete
NEW candidate. Replace the bank of separately encoded patient covariances with a
patient-balanced, partially pooled regression operator in a task-trained image
coordinate system. Learn the image coordinates and the operator-conditioned
token reader through patient-excluded native expression prediction. Compile one
shared gene operator for deployment, then use the existing fixed-dictionary native
risk envelope to decide its contribution relative to a complete direct predictor.

The intended operation is: combine complementary within-patient morphology/count
contrasts into a reusable molecular image query, while separating patient intercepts
and allowing patient-specific slope deviations during operator estimation. This
changes the object being learned and the learning graph; a fitted covariance is
no longer handed to an unconstrained network to discover its regression geometry.
It also changes deployment from up to P reference-conditioned reads per gene to
one shared-operator read. Operator learning costs more matrix work. Whether the
trade improves accuracy, data efficiency or total cost is unmeasured.

The highest-priority unresolved restriction addressed here is **confounding the
demonstrated response with the morphology distribution that demonstrated it**.
PMRI's diagonal variance and covariance descriptors can alias different response
operators; independently decoded patient branches also do not explicitly join
complementary observed directions. Finite calibration cannot manufacture a useful
branch when this upstream object is inadequate. This is a structural possibility,
not a diagnosis inferred from the current implementation failure or an asserted
explanation of all historical negative experiments.

The full method has six connected parts, with innovation concentrated in the
middle three: native observed-count target; learned image contrast coordinates;
joint response inference; cross-patient training and fixed reference-use learning;
H-only native readout; patient-level evidence. SCENIC and CellOracle motivate this
object-to-operation-to-learning organization. Their regulatory and perturbation
targets are not imported. The output here remains expected observed captured
expression, with no KO/OE, causal GRN, cell-state or absolute-molecule claim.

## 2. What is already supplied, and what remains missing

The accepted v003 PMRI and ROOT streamed-gradient v004 supply retained-token image
adaptation, gene queries, centered nonlinear image/count demonstrations, patient-
excluded forward contexts, exact current-state reference gradients, a direct path
and jointly committed codes/weights. V005/v002 removes the avoidable zero readout
factor and defines independently learned probe-matched direct/output-only controls.

Reference-use v006 supplies a different necessary component: train a dictionary
on B, freeze it, fit morphology-dependent native-mean convex combinations on
ancestrally excluded C, constrain finite patient/deletion excess risk relative to
the same internal direct output, and deploy that exact dictionary. It retains
off-diagonal branch-error geometry, a canonical gain objective, zero feasibility,
finite solver uncertainty and exact saved-entry rescoring. These are substantial
algorithm components, but their existence does not establish scientific utility.

PMRI-JCO keeps those information and calibration boundaries. It replaces the
relation compiler and its gradient, changes the conditioning object to one joint
operator, and uses the same probe family in every direct/control path. It does
not concatenate a new loss onto the old uniformly averaged patient bank.

As recovered at this task's start, native_envelope_v001 had 30 constructed checks,
29 PASS and one failure in final dictionary identity replay. That is an
implementation identity issue, not a scientific failure or a measured test of
the proposed operator. The hub's concurrent repair/intake governs its later state.
This record never edits, reruns or supersedes those files or results. During this
construction the hub completed the repair and saved source_intake_v001.json with
status COMPLETE_CONSTRUCTED_CONTRACT_COVERAGE_WITH_EXPLICIT_EVIDENCE_REUSE_NO_SCIENTIFIC_VALIDATION.
Its 32-file source closure is frozen. Root reports seven affected contracts passed
with 24 unchanged passes reused, 31 distinct consolidated contracts; this helper
read the intake header/closure and did not rerun or independently reproduce them.

The older NativeTransfer v001 already used patient-excluded fitting and quadratic
solves. Its fixed primary -2.6673857767%, meta/ERM +0.5563527614% and meta/ridge
-3.6454694040% remain adverse evidence. That learner used frozen final H features,
fitting-supported linear spans, output coupling and a rectified affine prediction.
PMRI-JCO instead trains retained image tokens and nonlinear contrast coordinates,
then uses the inferred operator to select image evidence before native readout.
Ridge solves and episodic learning themselves are not claimed new. A direct
joint-operator readout is an essential comparison against merely revisiting ridge.

## 3. Original-method learning and bounded new reading

Recovered complete synthesis records and their accepted source/construction
intakes before extending reading. The original six mechanisms remain distinct:

| Original mechanism | Change retained in this construction | Boundary retained |
|---|---|---|
| iSTAR: retained spatial field and observation map | Keep positioned tokens through native readout and declare support units | Native bags do not identify a fine physical field |
| TRIPLEX: trainable local detail with cheaper context | Native supervision updates selected local image layers and context adapters | Existing D230 already explored adaptation; it is not an entirely untried idea |
| GenAR: molecular structure changes computation | A molecular operator changes token reading before output | No count-token mode, teacher-forced RNA history or inherited mean theorem |
| I-JEPA: change the learned prediction object | Learn coordinates useful for a downstream inference operation | No image-SSL stage or EMA module is added by analogy |
| TriDeNT: preserve a primary-modal path | Keep a full H-only direct path and a strong independent control | No universal no-harm follows from that path |
| MultiVI: distinguish observation and missingness | Explicit observed-entry masks and captured-count units | Zero counts are measured values; held RNA depth is unavailable |

The existing CNP, stacking and robust-risk source readings remain the foundations
recorded in v003/v006. CNP's same-function assumption does not become valid across
patients by naming an episode. The sealed SCENIC/CellOracle analogy packet is
reused with its qualified delegate reading provenance; it was not rewritten.

One targeted original lookup changed the new mechanism. Bertinetto et al.,
**Meta-learning with differentiable closed-form solvers**, ICLR 2019 /
arXiv:1805.08136v2, Methods 3.1-3.2 and 3.4, establishes the useful template of
learning an image representation through an episode-specific ridge learner. It
uses support labels to fit a linear classifier and query labels to train the
representation; its dual form is economical when observations are fewer than
features. Here, supports are many dependent tissue locations, genes are fixed,
and new-patient RNA is absent. We therefore use a small primal coordinate system,
patient-centered/hierarchical native-response inference, whole-patient forward
exclusion and an operator-conditioned image reader. No classification result or
few-shot independence guarantee is transferred. Directly read original PDF pp4-6,
equations 1-6 and training-policy text; code, experiments and appendices were not
audited: https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/bertinetto19meta-learning.pdf .

Standard ridge, partial pooling, Schur complements, implicit differentiation and
convex stacking are credited foundations. The specific integration and deductions
below are proposed task constructions. No exhaustive novelty search was performed.
Prior GenAR journal/HESpotEx main-Methods gaps and paper/code version differences
remain as documented in the recovered source packet.

## 4. Target, observation units and lawful ancestry

For patient p, native support s and fixed panel gene g, let H include the lawful
local image/context and Gamma the declared geometry/support convention. Y_psg is
the observed captured count, M_psg its measurement mask. Preserve genuine zeros;
gather observed entries before all arithmetic, never multiply a NaN by a mask.

    mu*_g(H,Gamma) = E_*[Y_g | H,Gamma],
    R_p(m) = sum_(s,g observed in p) (m_psg-Y_psg)^2 / n_obs,p,
    R(m) = mean_p R_p(m).                                      (1)

The population star includes the declared source/patient/support weighting and
selection mechanism. Informative QC changes the observed population. Finite
second moments are needed for population squared-risk statements. No Poisson law
is needed for this algorithm; integer nonnegative observed inputs remain the
native count contract. Internal continuous coordinates/means are not RNA counts.

Keep one prospective whole-patient F=B disjoint-union C split inside every outer
fitting boundary. All learned panel/order, transforms, count numerical scale,
image weights, operators and morphology basis are B-only. C supervises only the
fixed final coefficients. Outer held patients enter no fitted ancestor. Aliases,
serial sections and known source groups remain together. C cannot choose block
deletions, feature width, lambda, tau, K, training duration or a new variant.

Within B, an episode query q is excluded from its operator's reference statistics.
Its labels still train shared parameters and B preprocessing. This is a learning
objective, not OOF evidence. Patients, not spots, genes, blocks, reference pairs
or solver calls, are the independent inference units. Existing adaptive cohorts
remain adaptive after a B/C relabelling.

Let c_B>0 be the B-only fixed count numerical scale, using the existing explicit
zero-data floor recipe. Native losses divide by c_B^2; predictions never multiply
by a held library size. At fixed c_B, centered contrast compilation is invariant
to adding a patient/gene constant to its observed Y. The entire fitted algorithm
is not invariant because B preprocessing and direct training may change.

## 5. Representation: a bounded coordinate system with visible interactions

Retain the existing shared frozen prefix/selected trainable image tail, positioned
tokens T_s, support membership, lawful context c_s and gene states h0_sg/hD_sg.
Define two H-only learned probe vectors of width r:

    l_s = tanh(E_local(T_s,c_s,Gamma_s)),
    k_s = tanh(E_context(c_s,Gamma_s)),
    z_s = [l_s, l_s elementwise_squared, l_s elementwise_times k_s]
          in R^D, D=3r.                                      (2)

E_local can reuse the current probe reader before its final output; E_context is
one new affine map from the existing context/geometry state. It has no patient-ID
embedding and no RNA input. Both streams are task trained. The explicit square
retains the v003 nonlinear-law repair. The product makes a visible context able
to reverse or modulate a morphology response in a *common* coordinate system.
Bounded probes remove an unbounded feature-rescaling escape from a fixed inner
ridge penalty; they do not prevent saturation, collapse or all ill-conditioning.

Every compared new learner receives this same image/probe family, including an
independently trained full-F direct model. The common direct path is

    ellD_sg = ell_base_sg + A_D([hD_sg,z_s]),
    d_sg = softplus(ellD_sg).                                 (3)

A_D is the same width-sized GELU adapter family with nonzero final weights in all
modes. Thus the candidate also receives the probe-matched direct path, removing
the previous candidate/control active-head asymmetry from this NEW recipe.
Common tensors use independent named initialization streams so mode construction
does not shift the shared starting tensors. Independently trained arms do not
have identical final features or automatically equal active capacity.

The z coordinates describe native-support image contrasts. They are not named
cell types, causal programs, identifiable biological states or a discovered GRN.
A learned invertible rotation can change their interpretation and ridge geometry.
Their utility is determined through the complete native prediction computation.

## 6. Joint native contrast inference

### 6.1 Actual observed sets and full operators

For gene g and reference patient p, O_pg is the complete declared observed support
set, n_pg its size. When n_pg>=2, use stable centered float64 moments:

    a_pg = mean_(s in O_pg) z_s,
    b_pg = mean_(s in O_pg) Y_psg,
    x_psg = z_s-a_pg,  y_psg = Y_psg-b_pg,
    G_pg = mean_s x_psg x_psg^T,     c_pg = mean_s x_psg y_psg. (4)

G is the FULL D-by-D Gram matrix, not its diagonal. c is D-dimensional. Define
G=c=0 for n<2 with unavailable status; no fabricated centered observation is
inserted. Constant observed counts give c=0 but may give nonzero G. Their local
zero slope is valid information and remains in the joint solve. Exact-constant
checks cannot detach the derivative of c at zero. All cases of the same patient
contribute to its actual gene-specific observed set, not to separate patients.

For a nonempty reference set S, use fixed omega_p=1/|S|, including unavailable
patients as zero G/c; do not renormalize by an outcome-dependent usable subset.
The inner inference variables are a shared response beta_g and per-patient
responses v_pg. For fixed positive, prospectively specified lambda and tau solve

    J_S,g(beta,{v_p}) =
      sum_(p in S) omega_p [ v_p^T G_pg v_p - 2 c_pg^T v_p
                             + tau ||v_p-beta||^2 ]
      + lambda ||beta||^2.                                  (5)

The omitted centered Y^2 constants do not affect the minimizer. Equivalent loss:
patient-equal within-patient centered count regression plus partial pooling. Its
units are count squared because z is dimensionless and beta/v are count-valued
responses. lambda/tau are dimensionless penalties in this convention. They are
not estimated sampling variances or evidence that spots are independent.

Both penalties are strictly positive; (5) has a unique minimizer even for singular
G. With K_pg=G_pg+tau I, the exact primal solve is

    J_pg = tau K_pg^(-1) G_pg,
    h_pg = tau K_pg^(-1) c_pg,
    A_Sg = lambda I + sum_p omega_p J_pg,
    b_Sg = sum_p omega_p h_pg,
    beta_Sg = solve(A_Sg,b_Sg),
    v_Spg = solve(K_pg,c_pg+tau beta_Sg).                    (6)

Use linear solves, not explicit inverses. J_pg is symmetric PSD in real arithmetic
with eigenvalues tau*sigma/(sigma+tau), bounded by tau. Consequently a patient's
morphology variance cannot give it unbounded curvature weight. This does not
bound its count slope, confer robust count-tail guarantees or estimate a universal
population coefficient. lambda gives A_Sg >= lambda I. Unavailable G=c=0 yields
v_p=beta and no empirical contribution; no false observed-zero slope is inserted.

The shared beta is the object used by prediction. v_p is a nuisance fitted
response used in inference/gradients, not a patient-specific deployment input.
This is partial pooling of response evidence, not averaging nonlinear PMRI codes.

The penalty has specific invariances, not arbitrary coordinate neutrality. For
an orthogonal change z'=Qz, G'=QGQ^T and c'=Qc, the exact inner solutions transform
as beta'=Qbeta and v'=Qv, because both Euclidean penalties are preserved. A general
invertible rescaling/shear changes the penalty and hence the fitted operator.
The bounded/product probe family and a fixed positive lambda/tau define that
inductive bias; no automatic whitening or rotation-free biological meaning is
claimed. Even an orthogonally equivalent inner solve does not give identical
whole-model predictions with Phi's weights held fixed; its coordinate map would
also need the corresponding transformation. The nonlinear probe family is not
asserted to realize every such transformed coordinate system.

Similarly, multiplying all native counts by a constant multiplies c and the
inner beta/v by that constant at fixed H and penalties. Dividing beta by the
correspondingly scaled c_B preserves the code input when its numerical floor is
inactive. Softplus training, initialization, finite optimization and fixed model
weights need not be scale equivariant. Unit coherence is not hidden new-patient
count-scale identification. Centering deliberately removes each patient's gene
intercept from this operator; the supervised direct path (3) retains the full
native mean and any intercept predictable from lawful H.

### 6.2 Finite numerical solve and exact current-state meaning

At fixed neural parameters, factor each K_pg by Cholesky in CPU64. Reuse those
factors for all B leave-query-patient solves. Form each A_Sg symmetrically from
the solve-based J_pg, factor it, and recover beta/v. Record the full normal-equation
residual and the Schur residual. No numerical eigenspace truncation or outcome-
chosen jitter is allowed. A nonfinite value or failed SPD/residual contract
rejects the proposed neural transaction; it cannot silently return zero relation.

The equivalent block normal matrix has H_00=(lambda+tau)I,
H_0p=-omega_p*tau*I and H_pp=omega_p*(G_pg+tau I), with RHS_0=0 and
RHS_p=omega_p*c_pg. All unlisted off-diagonal blocks are zero. It supplies an
independent dense reference for a future small computational check. A certified
positive lower bound or residual criterion must reflect actual matrix rounding;
the real-arithmetic eigenvalue statement alone does not certify a floating solve.
An implementation may use a fixed documented roundoff policy, with all changed
predictions rescored; no finite neural optimum or efficacy follows from a solve.

For each training q, S=B without q. At final export, S=B. Average weighting keeps
the defined regularization scale stable as |S| changes, but beta_B need not equal
the average beta_(B without q). That is the algorithm's finite transfer difference,
not a refit after C: beta_B is compiled and frozen BEFORE C is used.

## 7. The task-specific image inference operator

Transform the shared response into one gene-specific molecular query:

    r_Sg = Phi(asinh(beta_Sg/c_B)) - Phi(0),
    delta_ell_sg = w_R^T [Read_R(h0_sg+U_R r_Sg,T_s)
                          - Read_R(h0_sg,T_s)],
    f_Sg(H_s) = softplus(ellD_sg+delta_ell_sg).              (7)

Phi, U_R, Read_R and w_R are shared across genes/patients; gene identity enters
h0. Phi and paired Read evaluations are deterministic with shared weights.
w_R uses ordinary nonzero fan-in initialization. beta=0 implies r=0 and exact
f=d, while derivatives normal to beta=0 remain live. No beta-dependent Boolean
mask is used during training. The zero shortcut is allowed only for frozen
prediction with an algebraically exact null relation.

This is a **single shared-operator branch**, not P independently decoded branches.
It does not average hidden codes from distinct coordinate conventions. The inner
objective defines one response in the common z space, and one nonlinear reader
is trained specifically to interpret that object. This compact restriction can
lose when patients require irreconcilable response operators. It is not a theorem
that a decoder of a pooled code equals an ensemble of decoded native means.

An actual mean-space average still appears when combining this branch with d in
the final envelope. Every object entering that final combination is a complete
native nonnegative mean. beta itself is neither a count prediction nor a molecular
measurement at the query support. No target count, provisional RNA total or target
RNA-derived state enters (2), (3) or the query part of (7).

## 8. Full training objective and streamed implicit gradient

### 8.1 Neural learning on B

Use one finite warmup/joint/terminal schedule declared before outcomes. Warmup
trains the direct head/context under R_B(d)/c_B^2, freezing selected image and
operator/probe modules as in the existing recipe. Joint/terminal phases use

    L_theta = [mean_(q in B) R_q(f_(B without q))
                         + beta_t R_B(d)] / c_B^2
                + lambda_theta Omega(theta).               (8)

beta_t declines under the fixed existing curriculum, reaches zero in the terminal
phase, and is unrelated to the contrast coefficient beta_Sg. Naming the schedule
weight `direct_weight_t` in source avoids that ambiguity. AdamW uses decay zero
with the single explicit regularizer, complete-gradient clipping and an atomic
parameters/optimizer commit. Only selected image layers adapt; their exact boundary
and base identity remain bound to the artifact. No C coefficient gates this stage.
The one shared branch is fully exposed throughout joint training, so an eventual
zero calibration coefficient cannot starve learning its evidence.

In independent `mode=direct`, bypass moment compilation, the joint solve, Phi and
reference VJP entirely and use an empty compiled operator axis. Warmup optimizes
R(d)/c_B^2; joint/terminal optimize (1+direct_weight_t)*R(d)/c_B^2 with the same
explicit regularizer. This permits one-patient direct/low-patient operation
without an invalid empty B-without-q reference solve. Both local and new context
probe modules freeze in warmup; the direct A_D adapter remains trainable.

All actual labels in (8) are native Y. The inner centered regression is a
conditioning computation, not a replacement pseudo-target claimed to have the
right conditional mean. Restricted representation, regularization, episodic
transfer and finite optimization can all change the fitted projection.

### 8.2 Implicit adjoints of the new operator

At fixed theta and one S,g, let t=partial L/partial beta_Sg include the code,
query reader and complete query loss. Since only shared beta enters the forward
decoder, solve

    a = solve(A_Sg,t),
    u_p = tau solve(K_pg,a).

Then the exact adjoints for the FULL moment operators are

    partial L/partial c_pg += omega_p u_p,
    partial L/partial G_pg += -omega_p sym(u_p v_Spg^T).     (9)

Here sym(U)=(U+U^T)/2. Derivation: differentiate the block normal equation H v=b,
solve H a_full=(t,0,...,0), use dL=a_full^T(db-dH*v), and eliminate local adjoint
blocks. No derivative through a finite optimizer trajectory is approximated.
lambda/tau are fixed recipe values; if they were learned later, their additional
derivatives and search budget would define a different version.

Sum (9) over every query q using patient p and every gene. If S_pg and t_pg denote
the TOTAL symmetric G adjoint and c adjoint, the reference-image VJP is

    grad_z_ps = sum_(g observed, n_pg>=2)
       [2 S_pg (z_ps-a_pg) + t_pg (Y_psg-b_pg)] / n_pg.     (10)

The means' derivatives cancel through centered sums. For (2), split grad_z into
g1,g2,g3 and propagate

    grad_l = g1 + 2*l*g2 + k*g3,    grad_k = l*g3,

then through each tanh and its actual image/context modules. Query-probe gradients
from d, basis-free conditional prediction and the direct adapter are accumulated
in addition to (10). Context parameters shared across supports receive the sum
of their contributions. Y and masks are fixed supervision; no RNA derivative is
needed. Because G now contains cross-coordinate products, reusing v004's
diagonal-variance adjoint would be wrong.

### 8.3 One complete finite update

1. At theta_t, stream B image/probe values and gene-specific centered G/c without
   retaining all image graphs. Stable anchor-centering precedes moments.
2. Factor the small K/A systems and form current beta_(B without q), retaining
   immutable moment/solve values and identities. Current-state small graphs or
   explicit (9) are allowed; detached beta learning is not.
3. For every query patient/case, encode its H once, predict its full branch and
   direct mean, apply exactly 1/(|B| n_obs,q c_B^2), and backward the query/Phi
   paths. Accumulate all shared-operator adjoints before any parameter update.
4. Apply (9) across all episodes. Replay reference H under the SAME theta_t and
   deterministic transform, and backward the TOTAL VJP (10) once per support.
   Only frozen-prefix caches are reusable across parameter states.
5. Add the one regularizer, clip the complete gradient, propose one optimizer
   step and commit parameters plus optimizer state together. A partial query or
   reference pass is discarded on deadline/failure; retain the previous state.

One fixed, small constructed dense-versus-streamed gradient comparison is the
appropriate later check of (9)-(10), including mixed masks and the context product.
It has not been executed here. There is no per-version real validation trigger.

## 9. Internal challenges, repairs and the surviving limits

These deductions were developed analytically; no arrays, fitted models or test
executions were used. The list reflects actual unresolved mechanisms, not a fixed
iteration quota. The final construction is (2)-(10), not all intermediate options.
Coordinate examples concern the inference operator at a fixed representation;
rescaling a Rademacher coordinate into the interior of tanh's range gives the
corresponding bounded-network example with rescaled G/c and response coefficients.
The examples are not proofs of finite pixel-learner improvement.

### 9.1 Diagonal moment descriptors can alias two response laws

Let x1,x2 be Rademacher variables with correlations rho=+1/2 or -1/2. Each has
mean zero, variance one and a constant square. The two finite laws are

    Y_plus  = 10 + 4*x1 - 2*x2, with Corr(x1,x2)=+1/2,
    Y_minus = 10 + 4*x1 + 2*x2, with Corr(x1,x2)=-1/2.

All outcomes are positive integers. The probabilities are realizable by eight
supports: each same-sign pair has frequency 3/8 in the plus law and 1/8 in the
minus law; opposite-sign frequencies reverse. For the fixed probe
zeta=[x1,x2,x1^2,x2^2], BOTH laws have

    a=(0,0,1,1), v=(1,1,0,0), C=(3,0,0,0).

The existing descriptor therefore gives the same code despite slopes (4,-2)
versus (4,+2). Full G has the sign of its off-diagonal entry and distinguishes
them. Task-trained old probes could learn a distinguishing interaction, so this
is a fixed-coordinate information alias, not an impossibility theorem for PMRI.
Repair: infer through full G/c instead of requiring the code MLP to reconstruct
missing geometry. Positive ridge shrinks the recovered slopes; it does not
silently claim exact unregularized recovery.

### 9.2 Average of separately fitted responses loses complementary coverage

Suppose two patients share the centered response b=(b1,b2), but G1=diag(1,0),
G2=diag(0,1), c1=(b1,0), c2=(0,b2). Intercepts are handled separately by d.
The mean of individual minimum-norm unregularized responses is b/2. Joint
inference with no shared penalty in the limit gives b because the union covers
both directions. With the actual positive lambda and tau, let
h=tau/(1+tau); equation (6) gives beta=h/(h+2*lambda)*b.
For lambda=1/10,tau=1 this is 5b/7, whereas separately ridge-fitted responses
with penalty 1/10 average to 5b/11. These are exact operator calculations, not
complete-model efficacy claims or prescribed real hyperparameters.

Repair: pool information matrices and cross moments through one shared inference
problem before inducing the image read. This is different from averaging codes,
predicted means, or separately fitted coefficients. The shared-response assumption
is necessary; an unobserved direction in every patient remains unsupported.

### 9.3 Naive pooling can let morphology variance dominate heterogeneous patients

In one dimension, let G1=M,c1=M (slope +1), G2=1,c2=-1 (slope -1). Plain pooled
least squares tends toward +1 as M grows even with equal patient counts. The
hierarchical solve weights each slope through h_p=tau*G_p/(G_p+tau), which is
bounded by tau. For tau=1 and lambda tending to zero, its limiting shared slope
is 1/3 rather than 1. When both G are large relative to tau, their curvature
weights approach equality. This controls one variance-leverage mechanism; it
does not establish that equal slopes, 1/3, or the shared coefficient is the true
native conditional mean. Small-information patients and large count slopes can
still cause error. The direct native outer loss and final C envelope remain
responsible for usefulness, not a statistical interpretation imposed on beta.

Repair: include patient-specific response deviations during inference, remove
them from deployment, and train the common operator for actual excluded-patient
native prediction. Keep fully separate PMRI-RRE as the alternative when useful
patient heterogeneity cannot be compressed into a common coordinate response.

### 9.4 Common slopes can cancel a visible heterogeneous law

Let a>|b|, visible morphology x=+/-1, and a lawful image-context marker z=+/-1
identify two regimes. For Y=a+b*z*x, a probe containing only x can pool to a
null common response. The explicit local-context product in (2) admits coordinate
z*x, so one shared response represents the relation. This is the reason to add
the product, not an unrelated capacity module. Every strong control receives it.
The exact demonstration uses coordinates that already expose x and z; learning
those coordinates from pixels remains uncertain. If regime is hidden, equal H
cannot distinguish it, and no product or patient code can repair that boundary.

### 9.5 Calibration gates and residual compilers can starve learning

The existing zero-gate law m=d+w*theta*h has zero derivatives at w=theta=0.
Keep full branch exposure, nonzero w_R, and separate C calibration. A tempting
alternative was to compile only residuals Y-d_B(H). If an overfit direct learner
interpolates B, that compiler is zero even when new-patient residuals remain large;
honest residuals would require additional nested base fits. The retained compiler
uses centered raw Y and trains its utility by excluded-patient queries. It adds
no in-sample residual teacher and no extra nested neural fits.

ROOT supplied a further restricted-direction counterexample during this task:
X=+/-1, Y=2+X, d=2, f_+=2+theta*X, f_-=2-theta*X, |theta|<1. Uniform native
averaging has zero theta derivative, while average branchwise squared loss is
1+theta^2 and also prefers zero. Thus merely adding positive branch exposure or
branchwise auxiliary loss is not a complete repair. In the actual PMRI learner,
|B|=2 gives only one reference per query; for |B|>=3 a whole-objective failure
requires a consistent construction over every query. Learned direct/warmup,
code and reference-VJP paths can break the restricted symmetry. This law does
not establish that complete PMRI is unable to learn.

PMRI-JCO removes that particular same-query average of tied patient branches and
optimizes its one deployed shared branch directly. It does NOT guarantee that
the joint beta has a nonzero accessible tangent: symmetric c cancellation or
unrepresented context can still make beta and its useful tangent zero. Equations
(2) and (6) repair specified visible-coordinate and complementary-span cases;
they do not claim to solve every version of ROOT's symmetry. No extra selector
or unproved stationary-point escape is appended to the recommendation.

### 9.6 Compactness has a genuine losing regime

A single shared operator can discard distinct source functions that several
patient-conditioned reads could use. Equation (5) does not restore all information
in the original patient bank, and the old decoder-of-mean counterexample cannot
be dismissed. The repair is to use one mathematically defined common-coordinate
response and explicitly matched conditional-H coordinates, while retaining the
full patient-bank PMRI-RRE as an alternative. If the shared branch loses despite
matched image training and correct solver behavior, restore that alternative
or reconstruct the representation; do not hide loss by adding unbounded operator
modes after outcomes. The recommendation is a testable compression/sharing bias,
not an asserted domination of PMRI.

### 9.7 Neither a compact operator nor an honest split identifies hidden scale

Retain Y_q=S_q(a+bX), S_q=1 or 3 equiprobable and independent of H and all other
patients. E[Y|H]=2(a+bX); conditional irreducible squared error is (a+bX)^2.
Additional supports estimate reference laws but do not reveal S_q. Constant-H
C with Y=3 can still select a positive correction from d=2 toward f=3, while
the new-patient Y in {1,3} risk is 1+t^2>1. Reducing the coefficient dimension
from KP to K does not abolish that finite-C failure. C constraints can also
force zero under opposing patient residuals even when a population-average
correction helps. These old losing cases remain unmodified.

## 10. Fixed reference use, native-risk calibration and H-only deployment

After the last complete neural update, freeze theta_B. Compile beta_Bg and r_Bg
with all B references, then fit the existing B-image-only H morphology basis
pi_k(H), k=1..K. Its input is the frozen z or a prospectively fixed subvector;
choose that rule before C, standardize on B, use deterministic farthest anchors,
and preserve K=1 as the exact constant specialization. A basis change relative
to v006 is recorded in the NEW architecture identity.

Declare geometric patient/block membership before C labels. For each single
patient/block deletion, recompute the affected G/c and the joint solution under
the SAME theta_B/lambda/tau/fixed patient denominators. An empty observed set
gives zero G/c, not removal of that patient from the averaging denominator. Every
scenario changes the joint operator, unlike old v006's single-patient branch
replacement. Deleting a block does not remove its influence from trained theta_B;
these are deterministic sensitivity scenarios, not variance samples or OOF models.

Let f^v be the complete native shared-operator mean in scenario v, v=0 canonical.
The final predictor is

    alpha_g(H)=sum_k pi_k(H) w_kg,       0<=w_kg<=1,
    m_g^v(H)=(1-alpha_g(H))*d_g(H)+alpha_g(H)*f_g^v(H).     (11)

This is precisely v006's capped-simplex mixture with ONE operator branch, so its
coefficient dimension is K rather than K*P_B. All C H-only predictions are sealed
before C target arithmetic. With z_qsgv,k=pi_k(H_qs)*(f_qsg^v-d_qsg), e=Y-d,

    Gcal_qgv=sum_observed z z^T/(n_obs,q*c_B^2),
    bcal_qgv=sum_observed z e/(n_obs,q*c_B^2),
    E_qgv(w)=w^T Gcal_qgv w-2*bcal_qgv^T w.

For each gene use the same complete convex problem

    min_(w in [0,1]^K) mean_q E_qg0(w)+ridge*||w||^2,
    subject to E_qgv(w)<=0 for all nonempty q,v.           (12)

A gene with no observed C target has w=0. n_obs,q remains the count of all actual
observed entries in q's common panel, including in gene-wise risk terms; neither
gene streaming nor missing-gene exclusion changes that patient denominator.
Only patients with n_obs,q>0 enter the usable-C average and constraints; excluded
empty patients are explicitly recorded before any risk division.

Retain canonical gain, not a worst-excess objective that collapses in the
empty-scenario example. Use the v006 finite projected quadratic/dual search,
weak affine lower bounds, feasible-ray retention and zero incumbent. In source,
separate `operator_gram` from `calibration_gram` to avoid mixing their meanings.
An exact feasible coefficient only bounds the listed saved calibration risks.
MAX_STEPS and a numerical lower bound do not certify an optimum.

Strict empirical rescoring must use the actual final CPU64 native mixture,
including its rounding-only simplex recipe and exact zero/null behavior. The
existing exact rational saved-entry method may be reused through a new typed
adapter after its source status is accepted by the hub. Numeric feasibility and
strict finite certificates remain distinct. Neither becomes a population interval.

The final artifact jointly binds theta_B, canonical r_B, B-only preprocessing,
assay/support/panel/gene order, operator recipe/lambda/tau, image/code/basis identity,
coefficient w, and source closure. Finalization repeats canonical compilation
under the same state and original B ancestry and requires identity; no full-F
refit or newly recomputed dictionary is substituted after calibration.

H-only deployment computes H/context/tokens, common direct d, basis, ONE operator-
conditioned read per requested gene, then (11). It performs no regression solve,
moment compilation, C optimization or target RNA access. The deployed learned
molecular payload is r_B[G,R], not P*G codes. beta/G/c/v, per-support RNA/images,
deleted scenarios, calibration arrays and optimizer remain separate training/audit
state and are not loaded by prediction. Query subsets require only the requested
gene codes. No claim is made for genes absent from the fitted panel.

Exact-zero coefficients can skip the corresponding conditional reads; an all-null
active branch returns d with the same float recipe used by certification. A fully
calibrated zero result is complete, with all work charged. An interrupted compiler,
identity mismatch or unfinished certificate returns NO_COMPLETE_PREDICTOR and a
recoverable checkpoint, never an unlabelled direct fallback. If |F|<3, use the
prospectively labelled independent full-F direct low-patient mode. If C contains
no usable targets after a complete B fit/finalization, report the explicit B-direct
no-calibration mode. No target-derived depth or teacher latent enters these modes.

## 11. Exact next source slice and acceptance boundaries

Propose a NEW package `src/virtualst/native_joint_operator_v001/`; preserve all
native_query/relation/envelope sources and their versioned results. This is a
precise implementation definition for the hub, not an edit authorization outside
this helper's two-file scope. The new schema cannot pretend one operator is a
patient reference ID or load through a v002 artifact accepting only old fields.

The exact NEW package inventory is ten files: `__init__.py`, `contracts.py`,
`moments.py`, `operator.py`, `model.py`, `training.py`, `dictionary.py`, `basis.py`,
`calibration.py`, `persistence.py`. Model schema is
`virtualst.native_joint_operator_model.v001`; prediction schema is
`virtualst.native_joint_operator.h_only.v001`; the learning recipe is
`fullgram_partialpool_singlequery_v001`. Source closure is computed from actual
imports and includes the frozen dependencies used, without modifying any of the
existing 32 envelope-closure files. No unsupported claim of a fixed total closure
count is made before the NEW imports exist.

The code compiler accepts `beta[G,D]` and emits `codes[1,G,R]`; canonical
`operator_ids=("joint_native_contrast",)` is distinct from ordered B patient
ancestry. Scenario banks have `codes[S,1,G,R]`, branch arrays `[S,1,N,G]`,
coefficients `[K,1,G]` and explicit gene/order/dictionary identities. Training
moments `[P,G,D,D]` and `[P,G,D]` never masquerade as the old diagonal a/v/C schema.
The new pure state-spec validator includes E_context, resized direct/readout
adapters (3r probe inputs), new Phi input D and all selected image/head arrays;
it validates these before invoking any backbone factory. Old install_codes,
prediction_identity, persistence and inherited module-global validators cannot
be reused blindly for the one-operator axis.

| Module/interface | Required input and output |
|---|---|
| `contracts.py`: `JointOperatorConfig` | Exact D=3r recipe, positive lambda/tau, fixed solve/precision recipe, native axes, mode, named seeds and finite budgets |
| `moments.py`: `compile_contrast_moments(model,B)` | Training-only current z/Y/masks; owned G[P,G,D,D], c[P,G,D], means/counts/availability and ancestry; stable centering |
| `operator.py`: `solve_joint(moments, reference_ids)` | Fixed nonempty S; beta[G,D], optional v[P,G,D], reusable K/A factors and residual report; unavailable handling and fixed omega |
| `operator.py`: `joint_adjoint(state, beta_adjoint)` | Exact (9) G/c adjoints; no model update and no stale factors |
| `model.py`: `NativeJointOperatorModel` | Reuse immutable token encoder/read primitives; new bounded/product probe, shared direct adapter, code Phi(beta/c_B)-Phi(0), query/readout/direct modes |
| `training.py`: `fit_joint_dictionary(B, recipe)` | Complete (8)-(10) transaction, fixed warmup/joint/terminal, B-only preprocessing and canonical finalization |
| `dictionary.py`: `compile_joint_scenarios(frozen,B,blocks)` | Canonical plus finite deleted joint codes[S,1,G,R], `operator_ids`, separate reference-patient ancestry and dictionary identity |
| `basis.py`: `fit_h_basis(frozen,B_H,K)` | Frozen z-based standardization/anchors, B-only identity, pure H basis_values and exact K=1 specialization |
| `calibration.py`: `fit_joint_reference_use(dictionary,C,recipe)` | Frozen C predictions/basis, typed one-operator calibration cases, (12), strict actual-entry rescore and full work report |
| `persistence.py`: `save_h_only/load_h_only` | Exact new schema/source closure, pure array inventory before factory, selected image/head state plus canonical code/basis/coefficients; no training data/statistics |
| predictor `predict_mean(H_batch, gene_ids=None)` | Native H-only means and charged cost; no count/mask/depth argument |

The existing envelope's pure numerical mixture/risk/certificate routines are
reuse candidates, not proof that its old patient-bank model/persistence wrappers
accept this new class. Source integration must explicitly inspect their settled
interfaces. No monkeypatch, module-global substitution, old-schema field injection
or modification of frozen source is proposed.

Only unresolved computational contracts justify new constructed checks: full-G
alias/complementary-span algebra; Schur versus independently assembled block solve
with masks/unavailable patients; all-model dense versus (9)-(10) streamed gradient;
live null derivative/nonzero initialization; one complete finite train-to-freeze-
calibrate-export-new-H reload, including deletion that empties one gene and exact
dictionary replay; source/axis/precision/ancestry rejection. Compare common initial
tensors and independently learned direct/output modes. These are finite behavior
checks, not a synthetic efficacy campaign. They are defined here, not run here.

## 12. Total work, information and matched alternatives

Let P=|B|, N_B/N_C supports, G genes, D=3r probe coordinates, R code width,
J image tokens, d image width, K basis cells and S=1+L deletion scenarios.

* Moment construction costs O(N_B*G*D^2) in the general mask case. Identical-mask
  genes can share G if the implementation proves identical observed sets; no
  such speedup is assumed. Gene streaming stores O(P*D^2) moments/factors per
  active gene chunk rather than O(P*G*D^2) resident storage. Required replay/data
  traversals still count.
* Per update, P patient K factors and P leave-query A factors per gene cost
  O(P*G*D^3), plus O(P^2*G*D^2) adjoint aggregation when implemented naively.
  Sum-minus-query sufficient operators can reduce assembly, not factorization
  count or numerical obligations. Both solves and all factor/backsolve calls
  must be counted separately from neural optimizer updates.
* Query evaluation has one conditional and one null read per gene/support,
  O(N_B*G*J*d) attention after prepared keys/values, plus all dense projections,
  probe/context/direct work. Moment forwards and same-state reference VJP
  replays remain. The original P-conditioned query cost is reduced structurally;
  total training speed is unknown because full-Gram solves can dominate.
* Frozen compilation needs canonical plus L changed joint operators and one
  canonical identity replay. Changed-block moments can reuse frozen probe values
  only with stable centered complements and an implemented cache. Deletion
  affects the joint branch globally; it is not old v006's cheap replacement of
  one already-decoded patient contribution.
* C prediction costs S complete conditional reads per support/gene with shared
  image/direct/null state. Naive risk assembly is O(N_C*G*S*K^2), temporary
  gene-streamed risk storage O(|C|*S*K^2), followed by G finite QCQPs and strict
  actual-entry verification. The coefficient stage is smaller than old KP, but
  finite-C overfit remains.
* Saved molecular state is O(G*R+K*G), basis O(K*D), plus complete neural weights.
  Deployment has one extra conditional read per active gene, independent of P.
  No query regression solve or raw RNA sufficient statistic is required. Export
  and final replay costs are included in the total finite budget.

The default candidate makes one B neural fit, many nested linear solves and one
C coefficient stage. These are not interchangeable work units. Reserve time and
memory for compilation, strict rescoring and persistence before starting. Report
total wall/RSS/GPU use and source traversals when measured; no speed or storage
measurement is claimed from these asymptotic expressions.

Retain the following complete comparisons for the eventual grouped study:

1. **Full-F independent probe-matched direct** using the same bounded/product
   probe, adaptable local/context image family and direct adapter, common B-defined
   panel and native units, but all F labels for its fitting. The internal d is
   not its substitute. Match reasonable total fitting opportunity, not only steps.
2. **Same-statistics output-only joint induction**, independently learning probes,
   inner operators and a code-conditioned output adapter. Use the same B/C split,
   fixed dictionaries, scenarios, basis and calibration. Its code alters
   A_R([hD,z,r])-A_R([hD,z,0]) rather than token selection. This distinguishes the
   proposed image inference operation from extra supervised state or meta-ridge.
3. **Existing patient-bank PMRI-RRE** and its full-F uniform alternative, retaining
   their actual source and methods. They test whether common-operator compression
   loses essential heterogeneity. A same-B direct fit isolates the cost of C.
4. **Joint-operator direct regression**, with nonnegative native d plus a fitted
   response readout under the same mean objective, and a fixed-extra-read direct
   model. These address the strongest simpler explanations: ordinary differentiable
   ridge or extra image computation. Their full fitting/inference work is charged.
5. **Fixed-dictionary use rules**: direct zero, canonical uncalibrated branch and
   canonical-only coefficient fitting. These share one frozen dictionary when
   isolating post-fit reference use; they are labelled post-fit rules, not
   independent neural fits or additional independent patients.

For comparison 4, the exact simple response readout is
`f_reg(H)=max(0,d(H)+z(H)^T beta_Sg)` with derivative zero at the rectification
boundary, trained independently through the same S=B-without-q operator and
objective (8), then the same frozen B/C calibration. It has count-valued response
increments and no conditional token selection. No query-patient centering from
RNA is available; d absorbs the ordinary full-mean prediction. The extra-read
direct alternative replaces r_Sg by a learned fixed gene code r_g in (7), receives
the same image/probe family, and trains on full F raw risk without a reference
compiler. These concrete algorithms avoid an undefined generic 'ridge baseline'.

Do not weaken the direct learner, lend the candidate extra images or treat genes
as replication. Existing negative relative-moment, query, fusion, PSD and transfer
outcomes remain; D230's adaptive positive/mixed results retain their original
comparators and limitations. No later percentage rescues an older primary.

## 13. Maturity, interpretation and next boundary

The construction is complete at algorithm level: observed target, lawful inputs,
representation, exact inner objective/solve/adjoint, full neural transaction,
frozen calibration, H-only prediction/state, computation and losing regimes are
specified. Its prospective useful change is joint recovery and task learning of
shared morphology-expression response directions with one deployable molecular
read, rather than a claim of new biology from a name or a six-part diagram.

It can fail because the fixed-coordinate alias is irrelevant after ordinary PMRI
learning; the direct model already learns everything useful; shared responses do
not transfer; interactions/probes saturate or miss signal; too few B patients
support representation learning; too few C patients support reference use;
captured-count scale is invisible; masks/assays or source relationships shift;
strict constraints select zero; or matrix/deletion work exceeds the saved reads.
An optimizer or identity defect must be separated from each scientific explanation.
The one-operator restriction and finite B/C sample cost are explicit design
tradeoffs, not solved generalization problems.

Recommendation to the hub: integrate this as one mature NEW construction and
prepare the stated source slice under current continuous-construction authority,
preserving full PMRI-RRE and strong direct/output-only alternatives. First settle
its specific numerical/gradient/state contracts, then consolidate with the main
method before one grouped finite real comparison. No real card, server request,
data/weight acquisition or final scientific-mainline selection is made here.

## 14. Actual read/write receipt and ALLSTOP

Read the mandate/current plan/principles, live ownership/model policy, innovation
skill and construction-learning reference; recovered the six-source synthesis,
source/construction intakes, PMRI v003 and ROOT VJP v004, v005 root correction,
FULL v006 MD/JSON and root intake, native envelope and relation v002 source
contracts, current v002 model and relevant NativeTransfer construction/result.
The historical source originals were reused through their qualified records;
they were not all independently reopened. One original R2D2 paper lookup/read
was performed as specified above. Memory supplied routing preferences, checked
against the live policy; it supplied no unverified scientific result.

Only this NEW MD and its companion JSON were written. No scientific imports,
compilation, tests, numerical/symbolic code experiments, fits, scientific arrays,
base weights, server/credential access, Git operations, canonical/index edits,
old-file edits, new subagents or app messages occurred. One requested progress
message and one source-contract clarification were sent to ROOT through the
existing collaboration channel; no external or app-chat message was sent. Read
ROOT's NEW NATIVE_JOINT_OPERATOR_SOURCE_SLICE_v001.md without editing it: no
mathematical conflict was found, and the direct-mode bypass/warmup classification
above was clarified before dispatch. That evolving ROOT file is not claimed as
a frozen input pin of this construction. Final metadata checks
are limited to JSON parsing, owned-file bytes/SHA and cited local-input hashes.

ALLSTOP: the two-file construction scope is complete; no writer/process remains
active. The companion JSON pins this MD; both final external hashes are reported
to the hub. The hub alone owns integration and any later implementation release.
