# Full-image source-regret count operator: construction contract

2026-10-14 / D169. Construct a complete estimator before another scientific
comparison. This is a source/algorithm contract, not a real-run configuration.
No new real-data fit, server, image encoding or acquisition is included here.
The user asks to concentrate effort on substantial model/algorithm changes.

## Defect, mechanism and scientific hypothesis

The executed0.6 correction could access only an eight-coordinate base state and
its section/neighbor summaries. Its molecular directions were inherited from
RNA variation. It produced only0.390%best primary improvement, worsened both
squared-error summaries, and worsened E1 in every correction. This motivates
changing the learner's information access, supervised directions and source
objective together; it does not establish which limitation caused the result.

The new hypothesis is that a full-image conditional operator can learn count-
predictable gene programs excluded by that compressed branch, while a source-
relative fitting objective reduces conflicts between fitting sections. It is a
complete candidate, not a claim of established efficacy or final mainline.

## Inputs, target and fixed image dictionary

Training accepts declared `(ImageCase, CountObservation)` pairs with one ordered
gene panel/assay/support/feature producer. Native integer counts retain observed
zeros; missing pairs are absent by boolean indexing. Deploy infer/query accepts
only ImageCase and trained-panel gene IDs. No target total, RNA/PCA, outcome
graph, new filtering or RNA-derived calibration enters deployment.

Fit the existing source/section-balanced H-only FeatureScaler on training
images. For full F-dimensional standardized h, construct

```
x_i = concat(h_i, mean_section(h), mean_neighbor(h)_i) / sqrt(3F)
Phi_i = concat(1, x_i, sqrt(2/M)*cos(x_i Omega + phase))
Omega_jk ~ Normal(0, bandwidth^-2); phase_k ~ Uniform(0,2pi).
```

Omega/phase use a private fixed-seed generator and are persisted. All F encoder
dimensions retain a direct linear path; M=0 removes the nonlinear block.
Undirected native-image neighbors are averaged, isolated nodes use self.
Section context uses the presented section's H-only support, so predictions are
support-dependent. No finite feature map can recreate information absent from
the cached encoder/crops. P=1+3F+M; full 768-dimensional input is not projected to
the old8-state branch. The map is fixed for the coefficient optimization.

## Standalone offset and exact constrained risk

For each source p, give its C_p sections equal mass, and normalize each section
by its observed (support,gene) cell count n_c. Let w_c=1/(C_p*n_c). Fit a finite
gene-specific constant by the equal-source mean objective:

```
mu0_g = max(mean_floor,
    [sum_p,c,i w_c*m_ig*Y_ig] / [sum_p,c,i w_c*m_ig])
eta0_g = log(mu0_g); require every gene observed in fitting material.
eta_c = eta0 + Phi_c B
Delta_p(B) = sum_c,i,g w_c*m_ig * [mu0_g*expm1((Phi B)_ig)-Y_ig*(Phi B)_ig]
J_entropic(B) = rho*log(mean_p exp(Delta_p(B)/rho)) + ridge*||B||F^2/2
J_mean(B) = mean_p Delta_p(B) + ridge*||B||F^2/2
subject to ||B||_* <= R.
```

The source-independent constant offset makes this a complete fitted estimator;
it does not require any previous MLP model artifact. The builder can represent
a correction about another frozen offset, but that is not this v1 interface.
Positive floor restricts all-zero-gene means explicitly. The native mean score
does not assert independent Poisson sampling of filtered catalogue counts.

For fixed finite Phi/eta0, Delta is convex, log-sum-exp is convex/nondecreasing,
and the nuclear ball is compact. Global convexity holds for this coefficient
problem, not learned encoders, rank-factor ALS or biological interpretation.
J(0)=0; q=softmax(Delta/rho) starts source-equal and later emphasizes relatively
harmed fitting sources. With monotone J<=0, max Delta<=rho*log(P_sources) for the
entropic arm (nonnegative ridge does not weaken this inequality). This is a
fitting-source bound, not no-harm, unseen-source invariance or a test endpoint.
Entropic versus mean changes the training aggregation; it is an explicit
matched-map control, never silently relabeled as the same training risk.

## Adaptive spectral learning and true curvature

Use exact top singular vectors of gradient G to obtain the rank-one atom
S=-R*u*v.T. Frank-Wolfe direction S-B has directional derivative -gap, where
gap=<G,B>+R*sigma1(G). Exact-SVD gap bounds optimization suboptimality of this
finite fitting problem. Approximate spectral oracles require a separate error
bound; no optimizer certificate establishes biological accuracy.

Line search evaluates the actual exponential objective and its changing source
weights, with bracketed Newton/bisection. Finite trials must decrease J. Never
clip eta/exp to hide overflow. Keep zero as an explicit feasible fallback and
report exhaustion/stop reasons. Each accepted expansion adds at most one atom.

```
g = sum_p q_p*g_p + ridge*B
H[D] = sum_p q_p*H_p[D]
       + sum_p q_p*(g_p-gbar)*<g_p-gbar,D>/rho + ridge*D
```

Here gbar=sum q*g_p excludes ridge; H_p is native exponential/Fisher curvature.
The covariance term is essential. Mean risk omits it. No full (P*G)^2 Hessian is
formed. After expansion, bounded approximate coefficient-Newton corrections
use Hessian products and an inner quadratic Frank-Wolfe simplex solve, followed
by actual-risk Armijo acceptance. This is finite approximate correction; exact
fully-corrective convergence-rate assumptions are not automatically satisfied.
Retain all selected left/right atoms and nonnegative coefficients with sum<=1;
no SVD threshold silently removes small singular directions.

## Complete API, persistence and limits

`SourceRegretCountOperator.fit(pairs, options=OperatorOptions(...))` fits the
H-only dictionary, constant offset and rank-adaptive count operator. `infer`
computes one shared image state; `query` preserves requested gene order and
`predict` combines them. Predicted units are native captured-count means.
No per-gene optimization/root solve occurs at deployment. A no-pickle NPZ
stores factors, scaler/frequencies, panel/assay/support/feature identity,
fitting sources/cases/weights, options, actual objective/gap/stop history and
content identity. Reload requires the expected file hash and bounded members.
No training image/count arrays are saved in the model or committed.

Exact dense gradients/SVD over P-by-G support the current small-panel prototype.
Full-transcriptome scaling remains work: blockwise residual accumulation and a
certified matrix-free spectral oracle are plausible next implementations, not
measured gains. Cached-head cost is not whole-pipeline or physical assay cost.

## Reading, necessity checks and next discriminator

Primary foundations are Jaggi's trace-ball Frank-Wolfe, Dudik et al.'s lifted
coordinate learning, Rahimi/Recht random features, Hessian-free curvature and
known-group robust learning. Exact versions/selected depth/assumption transfers
are recorded in `literature/substantive_model_20261014/theory_sources.jsonl`.
GenST, HyperST and TransformerST original Methods/code comparison lives in the
adjacent vst_sources.jsonl. Mature mathematical foundations are useful starting
points; this contract does not assert a first-ever optimizer or learned basis.

Necessary constructed checks cover analytic gradient/HVP versus independent
autograd/dense references, true objective decrease/feasible atomic geometry,
source/missing-mask weights, full-H/graph dictionary, complete fit/query and
no-pickle exact roundtrip. These are computational checks only. No real numeric
archives/arrays or scientific fits are opened in this construction slice.

Next freeze one finite prospective discriminator using identical dictionary,
offset, radius and optimization opportunity for mean/entropic arms, plus the
unchanged historical image baseline where information is compatible. Separate
full-H/operator benefit from source aggregation. Do not rescue the completed
0.6heads through more epochs/alpha search. Final mainline, practical useful gain
and later independent confirmation remain open. The mass-shape count model in
knowledge/substantive_vst_model_20261014.md stays a separate alternative; masked
support couples its mass and shape via M*p_observed, so the complete-support
factorization cannot simply be inherited.
