# PMRI reference-use construction: a frozen reference dictionary and a native-risk envelope

2026-10-18 / D253-D264 / `/root/pmri_reference_reliability_v006`.
Sole repository: VirtualST_Methods; hub V016 owns integration. Requested routing
is gpt-6-astra/ultra, with no fallback; this is not hidden-runtime attestation.
Status: COMPLETE INTERNAL CONSTRUCTION, unimplemented and unmeasured. The only
owned deliverables are this file and its JSON companion. All previous source,
cards and outcomes remain frozen. No final mainline or actual study is selected.

## 1. The changed statistical object

PMRI v003-v005 learns a transferable relation-to-image-read rule, but deployment
uses every fitting patient's branch with the same weight. Its exact mean-space
identity compares the mean predictor with the *average branch loss*. It does not
compare it with the adapted direct predictor. A precisely estimated reference
relation may be inappropriate for another patient's capture law, and two noisy
reference increments may duplicate the same error.

The complete construction here, **PMRI with a reference-risk envelope (PMRI-RRE)**,
learns a finite native-count correction from the *joint error geometry of the
induced branches*, after learning those branches. The learned object is a
collection of patient/scenario Gram matrices and residual-alignment vectors,
followed by a constrained convex coefficient fit. Its coefficients can depend on
a fixed H-only morphology basis, but there is no new learned attention gate.
The reference branch still changes local image reading as in PMRI.

Three choices are central. First, the dictionary learner and the reference-use
learner use disjoint patients, and the dictionary is frozen through calibration
and deployment. Second, reference uncertainty is represented by finite,
predeclared **block-deletion dictionary scenarios**, not a claimed sampling
variance. Third, the constraint is empirical excess risk relative to the same
direct predictor; the objective rewards canonical-bank improvement. Optimizing
the maximum excess risk itself has a degeneracy repaired below.

This can suppress a stable but harmful reference, preserve complementary useful
increments, and avoid forcing unreliable references into every prediction. Its
price is fewer patients for representation learning, a second supervised stage,
additional code compilation and calibration reads, and potentially conservative
zero corrections. A useful effect is a hypothesis, not a conclusion from the
construction or from v002's 22 constructed computational checks.

## 2. Learning recovered from original methods

The accepted six-source packet and both complete template records were recovered
before new searches. iSTAR contributes retained spatial tokens and explicit
measurement units; TRIPLEX contributes where supervised image adaptation occurs;
GenAR contributes molecularly conditioned computation. I-JEPA changes the
prediction object, TriDeNT protects the primary modality during privileged
learning, and MultiVI makes unavailable assay variables explicit. These principles
remain in the original PMRI/CMQR construction; this record does not add six modules.
The exact original/code reading depths remain those in `spatial_sources.json`
and `crossfield_sources.json`. The current helper reread their complete synthesis
records, not all six original papers/codebases independently.

PMRI's CNP principle is also retained: demonstrations teach a conditional rule,
but other patients are not guaranteed to share the query patient's function.
More stable demonstrations therefore do not establish transferable counts.
The prior CNP original Methods 2.2-2.3 read is documented in v003 and root intake.

Two bounded original-source lookups changed this construction:

* [Breiman, Stacked Regressions, 1996, sections 1-2 and beginning of 3](https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf):
  out-of-sample level-one predictions support nonnegative combination fitting;
  correlated candidate errors matter; section 2 examines a residual-product
  matrix and simplex-constrained quadratic optimization. Section 3 refits its
  base predictors after constructing cross-validation predictions. We reuse
  the error-geometry foundation, but preserve the frozen calibration dictionary
  here to avoid an unquantified refit change. Nonnegative stacking and quadratic
  combination are established foundations, not novelty claims. Read directly:
  PDF pp1-5, especially printed pp50-52; equation page p4 visually checked.
  No code or experiments were acquired. The hosted PDF is the 1996 journal
  article although its repository landing record is dated 1992.
* [Namkoong and Duchi, NIPS 2017, sections 1-2](https://proceedings.neurips.cc/paper_files/paper/2017/file/5a142a55461d5fef016acfb927fee0bd-Paper.pdf):
  a supremum over empirical distributions preserves convexity of convex losses;
  its variance expansion has distributional and bounded-loss conditions. This
  motivates treating patient losses jointly instead of inventing independent
  spot-level uncertainty. Our finite deletion constraints are a different
  ambiguity set and use direct-relative loss. We import no concentration rate,
  confidence radius or out-of-sample certificate. Read directly: PDF pp1-4,
  equations 4-10 and bounded-Z Theorem 1 statement; p2 visually checked. Proof
  appendices, code, experiments and the later 2019 journal revision were not read.

Existing access/version gaps remain: GenAR journal Methods and HESpotEx main
Methods are not newly available; later iSTAR/current code is not authenticated
as the original paper execution; TRIPLEX paper-era and later code differ.
No wider stacking, robust-learning or neural-process survey was performed.

## 3. Internal alternatives and consequential repairs

| Attempt | Complete computation considered | Failure | Retained repair |
|---|---|---|---|
| A | Weight branches inversely by block-deletion variability, then average means | A stable incorrect capture law can have zero variability; duplicate errors are not independent precision | Learn native residual alignment and cross-branch Gram terms from other patients |
| B | Jointly learn a nonnegative reference gate with PMRI | A zero gate can remove all branch/probe task gradients; shared query-label fitting makes the apparent reliability optimistic | Complete ungated PMRI learning first; fit reference use on strictly excluded patients after freezing the dictionary |
| C | Fit weights on episode predictions, then retrain a full-data backbone/bank | Episode exclusion is not ancestry exclusion; a later refit changes every candidate and its risk matrix | Fix one base/calibration patient split and deploy that exact calibrated dictionary |
| D | Minimize worst patient/deletion excess risk plus a quadratic penalty | An empty-bank scenario is identically zero, so it can erase every negative improvement and force zero coefficients | Use all-scenario excess-risk *constraints* and a canonical-bank improvement objective |
| E | One constant coefficient per reference/gene | A reference can transfer differently across visible tissue regimes | Use a finite, frozen H-only partition-of-unity basis, including K=1 as the exact constant specialization |

Attempt D and its exact counterexample were identified independently by ROOT
during this construction and are credited as a ROOT contribution. These are
analytic revisions, not executed models. The final method is specified below.

## 4. Target and ancestry: one complete fixed-split method

The target remains mu*_g(H,Gamma)=E_*[Y_g|H,Gamma], expected *observed captured*
counts on the declared native supports. Counts may be zero; missing values are
not zeros. No molecules, hidden patient scale, cell state or arbitrary-resolution
additivity is identified. Gamma and image context obey the current declared
geometry/support convention. The observed-entry patient risk remains

    R_q(m) = sum_(s,g in O_q) (m_qsg-Y_qsg)^2 / n_obs,q.       (1)

Within an actual outer fitting pool F, make one prospective, patient-grouped
split F=B union C, B intersect C empty. B learns the complete base predictor and
reference bank; C learns only the reference-use coefficients. Actual held
patients O enter neither side nor any fitted ancestor. Patient aliases/serial
sections remain grouped. The split, seeds, block rule, K, solver budget and
regularization recipe are fixed before calibration targets are decoded.

All learned panel selection, gene order, base adaptation, q_g/global count scale,
image transformations that are fitted, probe/readout weights, stopping decisions,
reference moments and morphology basis are fitted on B only. In particular,
global preprocessing over B union C would invalidate the fixed-dictionary
interpretation. The same B-defined panel is used for every comparison. A fully
trained direct control may use all F labels for its weights while retaining this
common evaluation panel. Assay/support units are fixed, not inferred from C RNA.

The construction needs |B|>=2 and |C|>=1. One calibration patient supports only
one patient's constraints and provides no between-patient calibration diversity.
If |F|<3, its prospectively defined low-patient mode is an independently trained
direct model on F, labelled DIRECT_LOW_PATIENT_MODE, not completed PMRI-RRE.
Empty observed genes in C have zero reference coefficient. Patients with no
observed entries on the declared panel are recorded as unusable for calibration;
if none remain, the defined result is the B direct predictor with zero correction.
These are data-contract modes, not permission to relabel failed finalization.

Training episodes inside B still exclude only the query patient's demonstration
code; its labels train shared weights and B preprocessing. They are **not OOF
predictions**. C predictions have the stronger ancestry exclusion conditional
on B's fitted state, provided patient sampling/identity assumptions hold. Once
C selects coefficients, its fitted performance is calibration performance,
not unbiased evaluation of the completed algorithm. Existing adaptive cohort
history is not reset by assigning B/C labels.

## 5. Base dictionary learning and the current-state gradient

Use the complete nonzero-start PMRI v005/v002 learner on B. Let theta contain
the selected adaptable image layers, context/probe/Phi modules, gene embeddings,
direct readers and conditional readers. Its ordinary direct mean is d=softplus(ell_D).
For reference p and gene g, over its actual observed set of size n>=2,

    zeta_i = [u_i,u_i^2],
    a=mean(zeta), v=mean((zeta-a)^2), bY=mean(Y),
    Crel=mean((zeta-a)(Y-bY)),
    r_pg=Phi(a,v,asinh(Crel/c0))-Phi(a,v,0), c0=1,
    f_pg(H)=softplus(ell_D(H,g)+w_R^T[
        Read_R(h0+U_R r_pg,T)-Read_R(h0,T)]).                 (2)

For n<2, r=0 and availability is false. Exact zero Crel is a value, not a
gradient mask. All-zero relations give f=d. Both Phi/read differences are
deterministic, and w_R has the recorded ordinary nonzero fan-in initialization.

For query q in B, m^base_q=mean_(p in B,p!=q) f_pg(H_q). Use the existing
finite direct warmup, joint phase and terminal beta=0 phase:

    L_theta=[mean_(q in B) R_q(m^base_q)+beta R_B(d)]/c_B^2
              +lambda_theta Omega(theta).                  (3)

Warmup uses R_B(d) only and freezes the selected image/relation/probe blocks;
the subsequent full-patient gradients update the complete PMRI graph. The
phase schedule, AdamW with decay zero plus explicit L2, one complete clipping
operation and atomic optimizer transaction are the v005 recipe. Common initial
tensors and nonzero initialization are retained in independently trained controls.
No calibrated coefficient appears in (3). Thus a later zero correction cannot
turn off earlier representation learning. This does not promise that the base
uniform-episode objective finds every useful branch: opposing shared gradients,
probe blindness and finite optimization remain.

At each fixed theta_t, compute current moment values, create a/v/Crel leaves,
accumulate all query and Phi gradients, then replay reference images under the
same theta_t. If A,V,D are total adjoints for a,v,Crel, respectively,

    grad_zeta_i=A/n+2 V*(zeta_i-a)/n+D*(Y_i-bY)/n,
    grad_u_i=grad_zeta_linear+2 u_i*grad_zeta_square.          (4)

Sum across observed genes before the shared reference-image VJP. Query-path
and reference-path gradients are summed before ONE update. Only frozen-prefix
caches are reusable; no stale late-image or detached code learning is introduced.
An interrupted accumulation leaves the previous accepted theta/optimizer intact.
This is the full reference-current-state gradient, not an implicit derivative
through a risk solver. The latter is absent by deliberate stage separation.

At the last accepted theta_B, turn off stochastic layers and compile the canonical
bank r^0 using all B observed supports. Freeze theta_B, this bank, its ordered
reference axis, panel and all direct preprocessing. Only then can C be used.
There is no joint fine-tuning after calibration. Base weights and final codes
remain a single versioned state, as in the existing PMRI contract.

## 6. Morphology basis and finite reference-instability scenarios

### 6.1 Fixed basis, not another learned gate

Let x(H)=u_thetaB(H) be the final H-only image probe. Using B images only, fit
coordinate means and standard deviations with a declared positive numerical
floor. Choose K anchors by deterministic farthest-point traversal of standardized
B probes, initial/tie order from stable support IDs. Reduce K only when fewer
distinct probes exist, recording the actual count. No C labels or images choose
anchors. For query H define

    pi_k(H)=exp(-||x_std(H)-a_k||^2/d_u)
               /sum_l exp(-||x_std(H)-a_l||^2/d_u).          (5)

Use a stable softmax. K=1 gives pi_1=1 and needs no extra query probe read.
The anchors are ordinary fitted H state, not reference RNA moments. The frozen
basis lets a reference have different usefulness in different visible morphology
regimes while keeping coefficient learning convex. It can extrapolate badly;
it is neither a tissue-type classifier nor a calibrated similarity probability.

### 6.2 Perturb the demonstrated relation, not the new patient's observations

Partition each B patient's native supports into L_p fixed spatial macroblocks
using lawful geometry/case boundaries, before outcomes are used to choose any
block. The actual geometric rule and block membership are part of the finite
recipe. Keep nearby/serial supports together where their dependence is known.
For each p,b compile r_pg^(-b) from that patient's remaining observed supports,
with the same theta_B, panel and constants; n<2 gives the defined unavailable
zero code. Do not retrain theta, recompute panel selection or invent missing Y.

The finite scenario set V contains the canonical full bank v=0 and one scenario
for each (p,b), replacing only that reference's code by r_pg^(-b). Other references
stay fixed. A block can remove all usable observations for a gene. That scenario
then has that branch equal to d, and must be retained rather than hidden.
Simultaneous multi-patient failures are not in V unless prospectively added;
no protection against every possible bank perturbation is implied.

These are **deterministic sensitivity scenarios**. A macroblock deletion changes
both the estimated relation and the represented morphology mix. It is not a
bootstrap standard error, independent noise draw, posterior sample or confidence
interval. Many supports, genes, deleted blocks and scenarios do not increase the
number of independent patients. A systematically wrong but stable reference can
look stable in every deletion; calibration against direct residuals is essential.

Compile once under frozen theta_B, not after seeing calibration performance.
Inference deploys only r^0. Deleted banks are temporary calibration inputs and
audit artifacts, not query inputs or required prediction state.

## 7. The native-risk operator and the final convex estimator

For gene g let w_g collect K by P_B coefficients w_kpg, with

    W={w: w_kp>=0 and sum_p w_kp<=1 for every k}.
    alpha_pg(H)=sum_k pi_k(H) w_kpg.
    delta_pg^v(H)=f_pg^v(H)-d_g(H).
    m_g^v(H;w)=d_g(H)+sum_p alpha_pg(H) delta_pg^v(H).       (6)

Since pi>=0 and sum_k pi=1, alpha>=0 and sum_p alpha<=1.
Thus m=(1-sum_p alpha)d+sum_p alpha f_p is a convex combination
of native-positive means. It has no logit/code averaging. W=0 returns the exact
direct prediction; an unavailable/null branch contributes zero increment without
renormalizing the others. If all relations are null, every coefficient yields d.

For each C patient q, observed support s and scenario v, define the D=K P_B
dimensional design z_qsgv=(pi_k(H_qs) delta_pg^v(H_qs))_(k,p)
and direct residual e_qsg=Y_qsg-d_qsg. Form, using only observed entries,

    G_qgv=sum_(s in O_qg) z z^T/(n_obs,q c_B^2),
    b_qgv=sum_(s in O_qg) z e/(n_obs,q c_B^2),
    E_qgv(w)=w^T G_qgv w-2 b_qgv^T w.                       (7)

G is positive semidefinite in real arithmetic. Cross-reference and cross-regime
terms are essential: replacing G by a diagonal discards redundancy and useful
cancellation. b measures alignment with the direct residual, not reference-code
magnitude or stability alone. The exact identity is

    E_qgv(w)=[R_q,g(m^v(w))-R_q,g(d)]/c_B^2,                (8)

where R_q,g keeps the same n_obs,q denominator as (1). No intercept or Y^2 term
is needed because it cancels. This is an identity for the fixed candidate
predictions, whatever their biological correctness or how they were trained.

For each gene solve the convex quadratically constrained program

    minimize_(w in W) F_g(w)=w^T(Gbar_g0+lambda_w I)w
                                  -2 bbar_g0^T w
    subject to E_qgv(w)<=0 for all nonempty q,g and v,
    Gbar_g0=|C|^-1 sum_q G_qg0; bbar_g0=|C|^-1 sum_q b_qg0. (9)

lambda_w>0 is an explicit prospective coefficient regularizer in the normalized
native-risk units; it is not fitted by trying C outcomes or interpreted as a
noise variance. It supplies a unique exact coefficient minimizer on the convex
feasible set. Missing whole q,g terms are recorded empty sums, not zero counts.
If no C patient observes g, set w_g=0. Gene-wise constraints are intentionally
stronger than an aggregate-panel constraint and can sacrifice aggregate benefit.

The canonical bank alone determines the gain objective; deletion scenarios
constrain sensitivity. Zero is always feasible with F_g(0)=0. An exact feasible
solution has nonpositive empirical excess risk in every listed patient/scenario.
Summing genes gives the corresponding native-panel statement on those patients.
This is an **empirical calibration property**, not a global no-harm theorem.
The coefficients themselves have adapted to C, and the constraint says nothing
about patients, source laws or deletion patterns absent from that finite set.

### 7.1 Finite solver, feasible repair and certificates

A complete implementable solver uses Lagrange multipliers nu_i>=0 for the
constraints i=(q,v), projected quadratic subproblems over W and feasible candidate
retention. It does not require Slater's condition to produce valid lower bounds.
For fixed nu,

    Q_nu=Gbar_0+lambda_w I+sum_i nu_i G_i,
    c_nu=bbar_0+sum_i nu_i b_i,
    L_nu(x)=x^T Q_nu x-2 c_nu^T x.                          (10)

Initialize nu=0 and best feasible w=0. Within a predeclared finite outer budget,
approximately minimize (10) by projected gradient:

    x <- Proj_W[x-(2 Q_nu x-2 c_nu)/(2 trace(Q_nu))].        (11)

The trace is positive because lambda_w>0 and bounds the spectral norm in exact
arithmetic. For each k block the projection clips negatives; if their sum exceeds
one, subtract a common threshold and clip so the sum is one. A finite inner stop
reports its residual; neither inner nor outer MAX_STEPS is an optimum.

For any returned x in W, g=2 Q_nu x-2 c_nu and convexity give the valid lower bound

    LB_nu=L_nu(x)-g^T x+sum_k min(0,min_p g_kp).             (12)

It bounds inf_W L_nu and hence the constrained optimum from below. Keep the
largest valid LB. Weak duality suffices. Empty zero constraints or a feasible set
collapsed to zero can remove strict feasibility/finite dual attainment; no
automatic strong-duality or converged-multiplier claim is made.

Produce a feasible candidate from each x by a ray calculation, not by treating
dual convergence as feasibility. Let a_i=x^T G_i x>=0 and c_i=b_i^T x. For t>=0,

    E_i(t x)=t^2 a_i-2t c_i.                                (13)

If any c_i<0, or c_i=0 with a_i>0, only t=0 on this ray is admissible.
Otherwise t_max=min(1, min_(a_i>0) 2c_i/a_i); an a_i=c_i=0
constraint is vacuous. For A=x^T(Gbar_0+lambda_w I)x and B=bbar_0^T x,
take t=clip(B/A,0,t_max) when A>0; x=0 gives t=0. This minimizes F(tx) on the
admissible ray. Check the actual final candidate, retain it only if feasible
and better than the incumbent, and retain zero throughout. A poor ray can return
zero despite a useful feasible direction elsewhere; this is finite solver
uncertainty, not proof the method has no useful correction.

Update nu_i <- max(0,nu_i+eta_t E_i(x)), with prospective positive diminishing
eta_t=eta_0/sqrt(t+1), and repeat. This is a finite dual-search algorithm; its
execution alone certifies no convergence. At any verified feasible incumbent,
UB=F(w) is an upper bound; UB-max LB is an optimality-gap certificate in exact
arithmetic. Stop at the fixed budget or when the recorded gap is within its
declared tolerance. All quadratic products/projections/subproblem iterations,
dual updates and rejected candidates are separate work units, not neural fits.
An alleged lower bound above the feasible upper bound is a numerical/certificate
failure to resolve, not a negative gap or a stronger optimality certificate.

For finite precision, build G from symmetrized outer-product sums and keep the
original designs/prediction identity available for an independent final rescore.
A negative eigenvalue from rounding is not a biological negative variance; PSD
arithmetic tolerance and any roundoff-only diagonal repair must be recorded.
Such a repair changes the numerical surrogate, so original-entry rescoring is
authoritative for the empirical risk claim. Never clip b or select a tolerance
after seeing benefit. Exact-zero scenario vectors may be skipped algebraically.

The strict export mode verifies simplex feasibility and outward-rounded upper
bounds on every sum of (m-d)^2-2(Y-d)(m-d) for the final saved coefficients and
the frozen calibration predictions/basis. It also verifies F<=0. Only a
nonpositive upper bound is a strict finite empirical certificate; a positive
bound within tolerance is reported as tolerance-level feasibility, not exact
no-harm, and is ineligible for strict-mode nonzero export. Zero is structurally
certified. Rescoring can shrink the candidate along its ray or return zero; all
such work is charged. Interval/rational verification is a future implementation
requirement, not a check performed in this task. If lower-bound roundoff is not
bounded, the numerical optimizer gap is diagnostic only, even when feasibility
has been verified. A finite, certified-feasible suboptimal predictor can still
be complete; it must disclose the unresolved gap.

## 8. Exact analytic checks, failures and repairs

### 8.1 Stable references can be wrong

For one entry let d=2, Y=3, f_1=3 and f_2=1/2. All means are positive.
Uniform averaging gives 7/4 and squared error 25/16, versus direct error 1.
Both references can have identical zero deletion variability if each repeated
support exhibits its stable law. An inverse-instability rule cannot distinguish
them. In (7), delta=(1,-3/2) and e=1; the negative second alignment is explicit.
If these are the fixed calibration entries and no other constraints conflict,
using only reference 1 reduces the canonical loss. No population claim follows.

### 8.2 Why the repaired objective is necessary (ROOT contribution)

Take d=2,Y=3,delta_1=1,delta_2=0 and w=(t,0),0<=t<=1. The canonical excess
risk is t^2-2t. Deleting the only informative reference gives an empty-bank
scenario with excess risk identically 0. Therefore

    max_v E_v(t)+lambda_w t^2=lambda_w t^2,

which selects t=0 for every positive lambda_w, even though the reference is
useful and none of the scenarios harms direct. Equation (9) instead constrains
0<=0 and t^2-2t<=0, and minimizes (1+lambda_w)t^2-2t. Its solution is
t=1/(1+lambda_w)>0. This removes the empty-scenario obstruction without dropping
the direct-relative constraints. An empirically harmful deletion can still
legitimately force zero; the repair does not promise nonzero coefficients.

### 8.3 A reliability gate can prevent learning its own evidence

In a finite scalar family let a branch increment be delta_theta(H)=theta h(H)
and prediction m=d+w theta h. At w=theta=0, both derivatives of squared risk
are zero although E[(Y-d)h]>0. Zero reliability has killed the branch gradient;
zero branch has killed the reliability gradient. Exact null fallback does not
solve this. Under a fixed positive exposure alpha_0 during dictionary learning,
dR/dtheta at theta=0 equals -2 alpha_0 E[(Y-d)h], which is nonzero in this law.
Stages (3) then (9) remove the extra zero-w factor. PMRI's own v005 accessible
tangent/sensitivity condition still applies, and a shared direct path can behave
differently from this finite example. No universal neural-training claim is made.

### 8.4 Calibration honesty is not a finite-patient guarantee

Let H be constant, d=2, fixed f=3 and Y=1 or 3 equiprobably for each patient.
Assume all supports within a patient repeat that patient's Y. True direct risk
is 1. A one-patient C with Y=3 selects t=1/(1+lambda_w) under (9); deleting the
reference gives the harmless zero scenario. Every observed constraint passes,
yet new-patient risk is 1+t^2>1. Thousands of dependent supports do not repair
that one independent calibration draw. The dictionary may be genuinely excluded
from C and the resulting calibration selection still overfits.

For a fixed dictionary and a deployed coefficient w, the canonical population
excess risk is w^T G_* w-2 b_*^T w. Since ||w||^2<=K, its difference from the
empirical canonical average is bounded deterministically by

    K ||G_*-Gbar_0||_op + 2 sqrt(K)||b_*-bbar_0||.           (14)

This algebra also holds for a data-chosen w in W. We have no justified estimate
of these population errors, no tail bound for native counts, and no independent
patient budget that turns (14) into a confidence statement. It is an error
decomposition, not a no-harm theorem or a reason to call calibration loss test risk.

### 8.5 Conservative conflict and visible regimes

If two C patients have the same lawful H and branch increment 1 but direct
residuals +1 and -1, their constraints are t^2-2t<=0 and t^2+2t<=0.
Nonnegative t must be zero. A deployment population weighted 90% toward the
first law has a useful positive population correction, so strict per-patient
constraints can reject a worthwhile mean-risk improvement. The complete
less-conservative alternative is canonical empirical-risk combination over W
without the individual constraints; it loses the individual calibration property.
This remains a different design, not a post-outcome rescue of equation (9).

When H distinguishes the regimes, the frozen basis can change the calculation.
Let X=+/-1 be visible, Y=2+X,d=2,f_1=3,f_2=1. Use pi_+=(3/4,1/4) on X=(+1,-1)
and pi_-=1-pi_+. Choose w_+,1=w_-,2=1, the other coefficients zero. Then m=2+X/2,
with squared error 1/4 instead of direct 1. This exact basis illustration shows
why morphology-conditioned coefficients can help; it does not prove that
farthest-point probes expose this regime in actual images. Too many basis cells
can overfit C or create unsupported extrapolation; K is not tuned on held outcomes.

### 8.6 Refitting breaks the calibrated dictionary

If calibration uses m_old but a refitted backbone/bank produces m_new=m_old+e_m,
the risk change is 2E[(m_old-Y)e_m]+E[e_m^2]. A direct bound is
2 sqrt(R(m_old) E[e_m^2])+E[e_m^2]. A coefficient certificate for m_old therefore
does not transfer automatically. It also fails if the last code compiler uses
different weights, augmented images, missingness or support membership.
The retained repair is to deploy the identical frozen theta_B/bank/basis. A
rotated fixed-dictionary ensemble is a complete higher-cost alternative, but
not the default and not a reason to full-refit after learning its coefficients.

### 8.7 Hidden query scale remains unavailable

For Y_q=S_q(a+bX), a>|b|, with S_q in {1,3} equiprobable and independent of H
and all reference/calibration patients, the H-only mean is 2(a+bX) and the
irreducible conditional squared error is (a+bX)^2. Reference coefficients, basis
cells, block deletions and additional supports cannot reveal the realized S_q.
They can only estimate a population rule, possibly worse than direct. Identical
source shortcuts can survive all B episodes and C constraints; an unseen reversal,
a new capture law or absent useful morphology remains outside the envelope.

## 9. Deployment, persistence and complete interfaces

The following are NEW conceptual interfaces; none is implemented or accepted by
the frozen v002 artifact schema:

1. `fit_dictionary(B, recipe) -> base_state`: perform (2)-(4), compile r^0,
   bind theta_B/codes/preprocessing/panel/B ancestry to one state ID. No C object
   is an argument or a hidden preprocessing dependency.
2. `compile_reference_scenarios(base_state, B, block_manifest) -> scenario_state`:
   compile the finite deletion codes with fixed theta; bind their recipe and
   all bank hashes to the canonical dictionary. No neural parameter update.
3. `fit_h_basis(base_state, B_H, K) -> basis_state`: create (5) using only B H.
4. `calibrate_reference_use(base_state, scenario_state, basis_state, C, recipe)`:
   predict before decoding C targets into the risk accumulator; build (7), solve
   (9), independently rescore final coefficients and return coefficient state,
   feasibility classification, objective/gap and work ledger. C is supervision
   for coefficients, not an argument to the image/branch predictor.
5. `finalize_reference_predictor(...) -> h_only_state`: recompile canonical codes
   once under the same frozen theta_B/B inputs and require equality to the
   calibrated dictionary identity. Require basis and coefficient dictionary IDs
   to match, then atomically export. Any mismatch invalidates calibration and
   returns NO_COMPLETE_PREDICTOR; it cannot silently install new codes.
6. `predict_mean(H,Gamma,genes,state)`: compute the frozen local/context/direct
   path, basis (if K>1), canonical conditional reads and equation (6). No target
   RNA/mask/depth, calibration records, deleted codes, raw moments or solver run.

Deployment state contains base identity/selected weights, direct and conditional
reader/probe state, exact r^0 and availability/reference axis, B-only panel and
units/transforms, H-basis standardization/anchors, coefficient tensor K by P_B
by G, output recipe/precision, state/dictionary hashes and fitting provenance.
The new explicit coefficient/basis payload is lawful fitted state, but it is
**not permitted by current v002** without a separate future source contract.
No raw a/v/Crel/bY, per-support targets/images, optimizer, calibration G/b,
deleted-bank tensors or callable RNA encoder is loaded by prediction.

The training checkpoint and a separate reproducibility/calibration audit may
retain their declared sufficient statistics and ancestry, outside the H-only
archive. The artifact manifest records B and C separately, not a false statement
that C had no role in training. If a selected gene's coefficients are all zero,
deployment can skip its conditional reads and return its exact d; if all genes
are zero this is a completed calibrated-zero PMRI-RRE result with its actual
calibration work charged. It differs from a failed/incomplete finalizer.

The exact equations use convex native means. A future finite-precision predictor
must evaluate its nonnegative mixture with a checked simplex remainder and use
the identical rounding/normalization recipe during calibration rescoring. It
must return d explicitly for an exact zero correction. If a numerical simplex
repair changes the quadratic surrogate's forward value, the original-entry
rescore, not the uncorrected Gram identity, governs its finite certificate.

A predeclared rotation alternative uses J fixed pairs (B_j,C_j), independently
trains/calibrates/freezes each member and averages native predictions with fixed
nonnegative member weights. It does not use a refitted common model. It requires
an externally prespecified common gene/assay/support axis, with preprocessing
learned separately on each B_j and outputs converted to the same native units.
Intersecting panels selected using another member's C labels does not supply
honest ancestry. Average-member squared-risk algebra applies, but each member's
different-C empirical certificate does not certify the ensemble on their union.
Every member fit, bank, coefficient solve and inference pass is charged. Small
P may make the default single split or this rotation inferior to a full-data direct fit.

## 10. Total work and strongest complete controls

Let P_B=|B|, Q=|C|, N_B/N_C be supports, G genes, code width r, J_t tokens,
image width d, K basis anchors, D=K P_B, L=sum_p L_p and S=1+L scenarios.

* **Neural learning:** one complete PMRI fit on B for the default candidate;
  each full update charges moment forwards, query encodes, P_B(P_B-1)
  reference/query combinations over their supports/genes, null reads, query
  backward, same-state reference recompute/VJP, regularizer and rejected work.
  C does not add image-backbone fitting steps. A rotation multiplies neural fits.
* **Compilation:** canonical final bank plus L deletion compilations and one
  canonical finalization replay. Fixed-theta probe outputs can be reused only
  within this frozen stage. Stable block-complement moments can reuse total/block
  sufficient sums; account for the actual stability/replay implementation rather
  than claim that cancellation-prone subtraction is automatically adequate.
* **Calibration:** per support/gene, P_B canonical conditional reads plus L
  changed-branch reads suffice. Each scenario alters only one branch; unchanged
  branch predictions can be reused. Direct/null/basis/image states are shared
  at fixed theta. Building naive risk matrices costs O(N_C G S D^2), independent
  of attention cost O(N_C G(P_B+L) J_t d). Structured updates may reduce this,
  but no unimplemented speedup is asserted. Gene streaming stores O(Q S D^2)
  risk matrices at a time instead of all G such matrices; it does not remove work.
* **Coefficient optimization and verification:** each gene has one QCQP with
  Q S constraints; count all dual steps, inner projected-quadratic iterations,
  matrix products, projections, ray repairs, interval/native-entry rescoring
  and failed candidates. These are additional finite solves, not independent
  patients or zero-cost metadata. Compilation/rescoring/export need budget reserve.
* **Saved prediction state:** canonical codes O(P_B G r), coefficients O(K P_B G),
  basis O(K d_u) and the complete predictor weights. Deleted codes can cost
  O(L G r) while calibrating but are not required at deployment. Per-support
  deployment still costs up to P_B conditional reads per gene, plus basis probe
  and O(K P_B G) coefficient arithmetic. Only certified exact zero coefficients
  permit branch omission; soft weights do not make their reads free.

The meaningful controls are complete independently trained algorithms:

1. **Strong probe-matched adapted direct:** the v002 d_plus path with the same
   adaptable image/context/probe family and nonzero adapters, trained independently
   on *all F* under native risk, with a comparable total fitting opportunity and
   common panel/input units. Also retain the split B-only direct companion to
   isolate calibration loss of base data. The full-F control is stronger than
   the candidate's internal d and cannot be replaced by it.
2. **Same-statistics output-only induction:** independently learn the v002 output
   adapter, its own probes/Phi and relation codes on the same B; apply identical
   deletion recipe, fixed basis construction, C risk-operator fit and finalization.
   The conditional code alters outputs but no token selection. Final code values
   need not equal the candidate's: the information/statistic family and ancestry
   match, while each learner fits its own parameters. Match any additional query
   probe access and count the differing active heads.
3. **Uniform PMRI and ordinary constrained combination:** independently trained
   B PMRI with canonical uniform mean isolates the reference-use change; the
   same frozen dictionary with canonical-only simplex fitting isolates the
   deletion/patient envelope. These share the canonical dictionary when assessing
   the *post-fitting* rule, and must be labelled as such rather than independent
   neural fits. A full-F uniform PMRI is a stronger all-data alternative.
4. **Fixed-read/extra-compute alternative:** independently train a direct model
   with P_B fixed learned gene-conditioned extra image reads, their native mean
   aggregation and the same image/probe capacity; no RNA-derived query codes.
   Include a conventional fixed-dictionary direct ensemble when total calibration
   work permits. Charge all extra neural fits, cache passes and inference work;
   a win over a cheap one-read model would not establish relation induction.

These define comparisons for later grouped judgment, not a released multi-arm
card. Equal parameter counts or equal update counts do not establish equal
optimization opportunity; record actual total work and each arm's active state.

## 11. Limits, provenance and completion

The principal remaining losses are: few B patients harming adaptation; few C
patients overfitting coefficients; strict gene/patient constraints selecting zero;
block perturbations conflating sampling instability with real spatial heterogeneity;
K-basis extrapolation; an insufficient or already sufficient image representation;
stable shared capture shortcuts; missing genes and masked-population shifts;
dictionary overfit that finite C does not reveal; and more compilation/inference
work than the useful increment warrants. A weak dual gap is optimizer uncertainty,
not a scientific result. A tight gap only solves the declared finite problem.
Strict finite certification at a true boundary can itself conservatively return
zero when interval bounds cannot establish a nonpositive value.

The construction uses count means throughout. H-only deployment, exact direct/null
fallback, patient-grouped ancestry, current-state reference VJP and final code/weight
binding remain explicit. It changes both estimation and the organization of
learning, with known stacking/convex optimization foundations credited. No theorem
about arbitrary patient shift, calibrated uncertainty, hidden-scale identification,
clinical utility, scientific efficacy, priority or journal contribution is claimed.

Current authority recovered: full USER_RESEARCH_PROMPT, PLAN11.1, principles,
current STATE/latest decisions, relevant complete operating-rule sections, live
registry ownership/model policy and innovation/skill routing. The scientific-
brainstorming skill and its construction-learning reference were read. Local
v003, root VJP v004, v005, their root intakes and six-source synthesis/intake were
read completely; reading_index was queried before extending sources. The index
returned iSTAR/GenAR/TRIPLEX/TriDeNT lineage observations; the accepted current
packet supplies the newer I-JEPA/MultiVI depth. No missing index hit was treated
as missing prior reading. Current v002 contract/intake were read, not rerun.

Only the two declared NEW records are written. Actions are text/source reading,
two bounded primary-paper lookups, analytic derivation, record writing and record
hash/JSON consistency checks. No numeric experiments, symbolic-code evaluation,
scientific-array reads, scientific imports, compilation, tests, constructed fits,
real fits, base-weight loads, server operations, source/canonical/index edits,
Git mutations, helper spawns or app messages occurred. One initial Git status
was read to preserve unrelated work; current outcome facts come from live receipts.
Global memory supplied model-policy routing only, verified against the live file.

ALLSTOP: this owned mathematical scope has no remaining writer, process or task.
ROOT owns independent intake and any later NEW source contract. The JSON pins
this MD; final external SHA256 values accompany the completion message.
