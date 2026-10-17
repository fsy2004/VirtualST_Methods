# Fixed-candidate relative-moment risk: exact nuisance identity

2026-10-17. COMPLETE_STOPPED. Own task-specific derivation; no fit or scientific result.
Owner `/root/relative_risk_orthogonality`; only this file and same-stem JSON.

## 1. Verdict and exact domain

**The proposed correction is valid:** every fixed finite candidate B has locally
first-order margin-orthogonal population CE, risk differences and expected B
gradients, including misspecified B. Finite margin errors still change rankings.

Condition on lawful H, source/section c and a sigma-field G containing all frozen
candidate-training, evaluator-training and design information. Require
`E[X | H,c,G]=A*=tau P*`, `0<tau<infinity`, where X=Y_i Y_j', i!=j, and
`tau=E[sum X | H,c]`. Conditional joint independence of those training RNA and
scored RNA is sufficient; conditional mean stability is the actual requirement.
B=B(H,c,G) and mhat are fixed under this conditioning. No independent cells or
multinomial product law is required. True r*,s* are margins of P*, each sum 1.
They are ratios of pair moments, not first-mean fractions or E[X/sum X].

For finite G-by-G B, m=(r,s) in the interiors of two probability simplices,
let P_B(m)>0 have those margins and `log P_B=B+alpha 1'+1 beta'`.
Strict convexity/KKT of entropy minimization gives its unique positive table;
potentials have gauge `(alpha+t1,beta-t1)`. Use tangent
`T={(dr,ds):1'dr=1'ds=0}`, dimension 2G-2, never 2G independent margins.
The CE identity needs only nonnegative A* and positive margins; positive true
cells are additionally required for the existing log-moment D*/S* estimand.

## 2. Convex value, exact excess and proof

Define the convex marginal value and potential covector q_B=(alpha,beta):

    F_B(m) = min_{P>=0, P1=r, P'1=s} sum P(log P-B)
           = r'alpha+s'beta = m'q_B(m).

Convexity follows by mixing feasible tables and convexity of entropy. For a
fixed-total perturbation, the envelope/KKT differential is
`dF_B=sum(log P-B+1)dP=alpha'dr+beta'ds`: the extra `sum dP` is zero.
Thus q_B is the gradient on T, modulo constraint normals. Differentiating
`F_B=m'q_B` gives `m'dq_B=0`; equivalently `sum dP_B=0`.
The construction's objective with an additional `-sum P=-1` has the same
derivatives and Bregman divergence. Gauge choices do not affect any identity.

For the unnormalized observed-product score ell_B=-<X,log P_B(m)>,

    R_B(m) = E[ell_B | H,c,G] = -<A*,B>-tau m*'q_B(m),
    R_B(mhat)-R_B(m*)
      = tau [F_B(m*)-F_B(mhat)-q_B(mhat)'(m*-mhat)]
      = tau D_{F_B}(m* || mhat)
      = tau KL(P_B(m*) || P_B(mhat)) >= 0.                 (1)

The last equality follows by subtracting the two log-scalings; their B terms
cancel and P_B(m*) has margins m*. **P_B(m*) need not equal true P*.**
This proves (1) away from association truth, not only at it. In particular,
`d_m R_B(m*)=0` on T for every B. tau is the true finite product-mass multiplier;
no tau estimation or realized-total division is needed. If tau=0, X=0 almost
surely and the score has no association information. An RNA-dependent weight
or normalization changes the conditional moment target and needs rederivation.

## 3. Curvature, risk differences and expected gradients

At P=P_B(m), set

    K = [[diag(r), P], [P', diag(s)]],   J=K-mm'.
    K dq_B=h,  h in T;   d2 F_B[h,h]=h'K^+h=h'(J|T)^(-1)h.       (2)

Here + is the Moore-Penrose inverse. K's only null direction is (1,-1);
J is the marginal-indicator covariance/Fisher matrix with the two constant
potential nulls. Positivity makes J invertible on T. The solutions differ only
by constants irrelevant to h; `m'dq_B=0` makes K and J equivalent here.
If `lambda_min(J|T)>=kappa_B>0` along the entire mhat-to-m* segment, Taylor's
integral remainder gives

    0 <= R_B(mhat)-R_B(m*) <= tau ||mhat-m*||^2/(2 kappa_B).       (3)

A compact positive margin domain and bounded association contrasts can supply
such a bound; positive margins alone with unbounded B/near separation cannot.
For two fixed sealed candidates using the same margins,

    [R_B-R_C](mhat)-[R_B-R_C](m*) = tau (D_{F_B}-D_{F_C}).        (4)

Its first derivative vanishes; its sign is unrestricted. A safe absolute bound
is `tau ||mhat-m*||^2(1/kappa_B+1/kappa_C)/2`. Weighted sums retain these
identities under mean stability and integrability. A bound on true margin error
is an assumption to establish; calibration in a few strata does not supply it.

For a smooth candidate family with B held independent of the perturbed margins,
differentiate `d_m R_B(m*)=0` in B to obtain `d_m grad_B R_B(m*)=0` for every B.
Also `grad_B R_B(m*)=tau P_B(m*)-A*`, generally nonzero away from truth.
The same applies to theta through B_theta. Smooth finite positive tables justify
pointwise derivative interchange; averaging over H/G requires integrable
domination. A uniform quadratic *gradient* error additionally requires bounded
mixed derivatives in B and twice in m. Refitting B as margins change introduces
`grad_B R_B dB`; the whole refitted learning pipeline is not covered by this result.

## 4. Failures preserved; exact correction to the earlier wording

Uniform 2-by-2 truth with both wrong margins (q,1-q) still has
`Q(x)=[[x,q-x],[q-x,1-2q+x]]`. Its uniform CE derivative at independence is
`R'(q^2)=-(1-2q)^2/[4q^2(1-q)^2]<0`, and its interior minimizer is
`x0=(8q-3+sqrt(32q^2-32q+9))/8`. At q=.6 its log odds are
`S0=log[x0(1-2q+x0)/(q-x0)^2]=0.14918862547...`, although true S=0.
Seal B0=0 and B1=(S0/4)[[1,-1],[-1,1]] at this fixed q. With true margins B0
strictly wins by propriety; with wrong margins B1 gives Q(x0) and strictly wins
over Q(q^2). This is an analytic ranking reversal, not an executed fit.

Dependence can even invalidate nonnegative inflation. If Y_i,Y_j are independent
uniform one-hot 2-vectors, P*=uniform and tau=1. Estimate each margin by assigning
q>1/2 to its scored endpoint's observed gene, 1-q to the other. B=0 then has
expected loss `-2 log q<log 4`, the true-margin loss. All margins are positive
and unbiased, but mean stability given G fails. More generally, for
`A_G=E[X|H,c,G]=A*+Delta`, conditional excess against the same m* is exactly
`tau D_{F_B}-<Delta,log P_B(mhat)-log P_B(m*)>`; no exact independence claim
follows from endpoint exclusion, buffers, zero technical covariance or mixing.
Pure margin sensitivity needs only stable row/column means; full mean stability
also preserves the intended conditional association target for random candidates.

The earlier Sec7 sentence that orthogonality "does not make arbitrary held-model
loss differences nuisance-orthogonal" is too restrictive **for fixed sealed
candidates under this domain**. Its truth-only score proof was correct but
incomplete. The V008 warning that orthogonality does not *validate* held losses
or true S ranking remains correct. Empirical per-edge margins still make
rank-one X/sum X exactly independent; this proof supplies no new observation.
Per-source D=0 capture tables [[9,3],[3,1]] and [[1,3],[3,9]] still mix into
[[5,3],[3,5]] with S=log(25/9). Condition margins and score within source;
sharing D alone does not justify pooling moments. Coarsening H needs sufficiency
or a declared changed target; random/nonseparable capture remains a boundary.

## 5. Concrete consequence and provenance

A fixed, source-conditioned held-CE discriminator is a legitimate bounded next
step under a declared sampling law, adequate nuisance calibration and a fixed
sensitivity criterion informed by (3)-(4). Seal H-only candidates, use identical
cross-fitted evaluator margins/controls, retain zeros/unresolved cases, charge
all fits/solves and aggregate within-source differences at patient/source level.
This adds no algorithm, fixture or option to METHODV011's fixed six constructed
fits, and releases no real run. CE discrimination does not validate native-ROI
true-S ranking; that requires a suitable moment reference and rank precision.
No double robustness, finite-error immunity, mixing, rate, CI, patient independence,
scientific efficacy or final-mainline choice follows from (1).

Inputs: complete `symmetric_next_construction_v001.md` Sec4-10 and same-stem JSON;
V008 `replication.md` and `feasibility.md`; exact pins are in this JSON receipt.
Source foundations are reused from pinned Sec3: Cuturi1306.0895v1 (scaling),
Hessellund2012.02155v2 (full mark table), Chernozhukov1608.00060v7 (orthogonality).
No fresh paper read or source theorem is claimed for (1)-(4): these are the
self-contained task derivation above. No helper, executable test or fit was used.
