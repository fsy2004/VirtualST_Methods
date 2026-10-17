# Fused native-count model: analytic joint bound and implementation contract

2026-10-17 / D234 / temporary critical-theory helper. COMPLETE_STOPPED.
Owned outputs: this file and fusion_theory_v001.json only. Authority: PLAN8.00,
FUSION_SOURCE_SLICE_v001.md and abcd_fusion_construction_v001.md. This is symbolic
construction and primary-source reading, not an executed numerical check, model
fit, empirical result, novelty proof or claim of calibrated joint uncertainty.

## 1. Verdict and necessary implementation corrections

The proposed analytic expression is a valid LOWER bound on the ordinary Gaussian
variational ELBO, hence on the observed-data log marginal under the stated model.
It is generally NOT the exact ELBO. The extra gap is a count-weighted Jensen gap
for sums of lognormal intensities inside native supports. Optimizing a fixed
allocation distribution gives precisely the same bound, not a sharper one.

Two implementation requirements are material:

1. L=0 together with posterior a=0 and s=1 is an exact stationary configuration
   for the latent branch. A gradient optimizer cannot spontaneously activate it.
   An enabled joint candidate requires a declared seeded small nonzero loading
   initialization, including its final output head. Keep exact L=0 as a control.
2. The complete joint bound includes ONE Gaussian KL per slide, not per gene,
   support, gene chunk or minibatch. The mask applies to observation terms only.
   Divide the entire bound, including KL, by the declared patient observation
   normalizer when balancing it with patient-equal MSE.

## 2. Model, legal inputs and exact mean/covariance

For one slide, j indexes J computational image atoms, i indexes N measured native
supports, g indexes G fitting-defined genes, and k indexes K latent coordinates.
W[N,J] is a fixed nonnegative sparse operator, with no empty queried/observed row.
Its weights are not silently row-normalized. R is fixed permitted fitting state.
All m[J,G]>0 and L[J,G,K] are deterministic functions of H and R, independent of
the realized latent draw and query RNA. One latent vector is shared across a slide:

    z ~ N(0,I_K)
    lambda_jg(z) = m_jg exp(L_jg dot z - 0.5 ||L_jg||^2)
    Y_ig | z,H,R ~ Poisson(mu_ig(z)),  mu(z) = W lambda(z).

The last line assumes conditional independence for the ORIGINAL measured entries.
Do not add derived or duplicated multiscale sums as independent likelihood factors.
Overlapping computational W rows are algebraically permitted; repeated aggregation
of the same measured counts is a different observation law and is not licensed by
this conditional-independence specification.

The Gaussian exponential moment gives E[lambda|H,R]=m and E[Y|H,R]=Wm exactly.
Flatten atom/gene pairs as u,v. Then

    Cov(lambda_u,lambda_v) = m_u m_v expm1(L_u dot L_v).
    Cov(Y_ig,Y_i'h) = 1[(i,g)=(i',h)] (Wm)_ig
       + sum_j,j' W_ij W_i'j' m_jg m_j'h expm1(L_jg dot L_j'h).

Use these formulas for tiny computational checks or selected covariance queries;
never materialize a full (JG)^2 covariance. Latent K is a low-rank LOG-intensity
factorization; after elementwise expm1 and aggregation, the count covariance is
not generally rank K. Internal loadings, reference factors and subspot fields are
not identified biological states. The model cannot establish physical resolution.

All-reference gating is required: m=softplus(b(H)+r(H)+eta*c(H,R)) plus an optional
declared positive floor; L=L0(H)+eta*L1(H,R), followed by the SAME bounded-loading
map in both modes. Disabled/absent references force eta exactly zero, bypass bank
access, and leave no R input in b,r,L0. Reference dropout trains that exact path.
Gate magnitude alone is not reference contribution because c can rescale.

## 3. Analytic bound, proof and allocation interpretation

The training-only free posterior for this slide is q=N(a,diag(s^2)), s=exp(t)>0,
where t denotes log STANDARD DEVIATION, not log variance. Define for each atom/gene:

    h_jg = log(m_jg)
    v_jg = h_jg + L_jg dot a - 0.5 ||L_jg||^2
    d_jg = exp(v_jg)
    e_jg = exp(v_jg + 0.5 sum_k L_jgk^2 s_k^2) = E_q[lambda_jg]
    ell_ig = logsumexp_{j:W_ij>0}(log W_ij + v_jg)
    nu_ig = sum_j W_ij e_jg
    KL = 0.5 sum_k(a_k^2+s_k^2-1-2t_k).

For the binary observation mask M, define

    B = sum_{(i,g):M_ig=1}[Y_ig ell_ig - nu_ig - lgamma(Y_ig+1)] - KL.

For F(z)=logsumexp_j(log W_ij+h_jg+L_jg dot z-||L_jg||^2/2), convexity yields
E_q F(z)>=F(a)=ell_ig. Since Y_ig>=0 and the Poisson rate expectation is analytic,

    log p(Y_observed|H,R) >= ELBO(q) >= B.

This is a Jensen-lowered variational bound for the declared observation law.
Masking conditions on the selected observation pattern; ignoring informative
missingness/QC does not recover the unselected-population mean automatically.
Fractional expected-count fixtures may test the formula as a working score, but
are not integer observations from this Poisson likelihood and must be labeled.

For any simplex allocation rho_ijg on the positive W entries,

    E_q log(mu_ig) >= sum_j rho_ijg[log W_ij+v_jg-log rho_ijg].

Its maximizer is rho=softmax(log W+v), recovering ell. This also follows by
introducing latent Poisson allocations and a multinomial variational allocation
independent of z. A z-dependent allocation could attain the exact logsumexp
pointwise, but its expectation is again nonanalytic. Repeatedly optimizing fixed
rho does not sharpen the already maximized Jensen bound.

The exact gap to the marginal decomposes as

    log p(Y_observed)-B = KL(q || p(z|Y_observed))
       + sum_observed Y_ig [E_q F_ig(z)-F_ig(a)].

The second term vanishes for zero counts, single-atom supports, or when every
positive-weight atom in a support has the same loading vector for that gene.
With positive s in all directions, differing supported loadings generally produce
a strict Jensen gap for Y>0. A formal point-mass limit also removes that gap, but
s->0 drives KL to infinity and is not an admissible finite optimum.

Around a small posterior covariance D=diag(s^2), the extra log-rate gap has leading
term 0.5 tr[D Cov_rho(L_jg)] with rho evaluated at a. This is a local expansion,
not a universal error bound. It explains the potential artificial preference for
uniform within-support loadings. No biconcavity/global-optimum guarantee from a
simple PLN factor model transfers to this nonlinear support-aggregated model.

## 4. Literal gradients for an independent implementation check

These are derivatives of B (maximize); negate them for the negative-bound loss.
They assume unbounded intermediate h,L,a,t; chain through the chosen parameter maps.
For every atom/gene define

    rho_ijg = exp(log W_ij + v_jg - ell_ig)
    R_jg = sum_i M_ig Y_ig rho_ijg
    C_jg = sum_i M_ig W_ij
    Q_jg = C_jg e_jg.

Then

    dB/dh_jg = R_jg-Q_jg
    dB/dL_jgk = R_jg(a_k-L_jgk)
                 - Q_jg[a_k+L_jgk(s_k^2-1)]
    dB/da_k = sum_jg (R_jg-Q_jg)L_jgk - a_k
    dB/dt_k = 1-s_k^2 - s_k^2 sum_jg Q_jg L_jgk^2.

For m=epsilon+softplus(o), dh/do=sigmoid(o)/m. Bounds on a,t,L require their exact
chain rules or explicit projected updates; do not report unbounded formulas as
the raw-network gradient. Responsibilities can be differentiated through normally.
Alternatively, an exact refreshed rho with an allocation objective supports the
envelope gradient; never detach a stale rho and call it the current bound gradient.

For patient MSE, with mu=Wm and n_p observed entries across that patient's slides,

    d MSE_p/dm_jg = (2/n_p) sum_i M_ig W_ij(mu_ig-Y_ig).

These gradients were symbolically derived here and have NOT been numerically
executed by this helper. METHOD owns the finite-difference/autograd checks.

## 5. Exact reductions and diagnostic limits

- L=0: d=e=m, ell=log(Wm), nu=Wm; B is the independent native Poisson
  log likelihood minus KL. Optimizing q gives a=0,s=1 and KL=0.
- q=prior: a=0,s=1 gives e=m exactly, while ell=log[W(m*exp(-||L||^2/2))].
  The negative-rate term equals -Wm, but the positive-count term still penalizes
  loadings. q=prior is not an exact general marginal-likelihood evaluation.
- If L=0 AND q=prior, dB/dL=dB/da=dB/dt=0. Nonzero loading initialization is
  necessary for the joint branch; mean/network shared updates cannot activate a
  literally zero final loading head by the latent loss at that point.
- With fixed other quantities, dB/dt is negative whenever s^2>=1 and a loading
  contributes positive Q. At an interior stationary point,
  s_k^2=1/(1+sum_jg Q_jg L_jgk^2), implicitly because Q depends on s.
  This is a stationarity equation, not a closed-form coordinate update.
- A fully missing slide has B=-KL and no mean observations. Exclude it from the
  supervised objective by explicit policy rather than divide by zero; q can be
  reset to prior. A measured zero remains observed and contributes -nu.
- gamma=0: skip optimizing q and L unless separately supervised by a declared
  objective. Untrained random loadings do not support a distributional claim.

## 6. Patient-equal objective, fitting sequence and deployment

Let S_p be slides in resolved patient group p and n_p=sum_{s in S_p,i,g} M_sig>0.
Use one explicit pooled-within-patient convention:

    J = (1/P) sum_p { sum_{s,i,g} M_sig(Y_sig-(W_s m_s)_ig)^2/n_p
                     - gamma * sum_{s in S_p} B_s/n_p } + Omega_alpha(theta).

Thus each slide KL occurs once, within the same n_p normalization as its observed
likelihood. Other scientifically justified weight populations require explicit new
definitions; unequal continuous entry weights turn the auxiliary into a working/
composite score, not this ordinary likelihood. gamma applies to the entire bound.
Any stabilizing constant must be frozen from the fitting boundary and recorded;
do not silently standardize the main raw-MSE genes or use query RNA totals.

Omega uses declared penalties on shared/gene-residual weights, image adapters,
reference CONTRIBUTIONS and loadings. The sum is a predictive objective, not a
single log likelihood. Shared-factor/residual decompositions are nonunique; penalties
choose a useful predictor, not identified molecular programs. Orthogonal rotations
of L leave the prior joint law unchanged, whereas a diagonal q can make the bound
orientation dependent. Do not label a posterior coordinate as a biological state.

Algorithm for each declared low-dimensional alpha setting and inner split:

1. Resolve patient aliases; rebuild panel, transformations, molecular embedding and
   bank strictly inside inner training patients. A fixed externally prescribed panel
   may instead be reused if honestly declared. Exclude the entire query patient
   from every training retrieval; if none remain, use the exact no-reference branch.
2. Initialize the common mean from fitting information under the same convention
   across controls. Initialize enabled L small/nonzero with a frozen seed; q starts
   at a=0,t=0. Parameters are within the predeclared finite numerical domain.
3. For each full objective update, compute current image/key projections, reference
   retrieval and a recorded reference-dropout mode; compute m,L and Wm. Evaluate
   B and the direct MSE with the same current forward state. Accumulate complete
   patient/slide/gene contributions and one KL per slide before the planned update.
4. Use ordinary joint gradient updates (or explicitly scheduled q/model blocks)
   with the exact current objective. Neither update choice inherits EM monotonicity.
   Record actual attempts, executed/committed updates, deadlines and latest finite
   state. A dropout update optimizes the declared dropout-averaged loss; it does not
   certify monotonicity of the always-reference objective.
5. Score inner held patients using Wm and the inner fitted bank only. Their RNA
   enters scoring/selection, never posterior adaptation or predicted inputs. Select
   a small fixed list of gamma/shrinkage controls by patient-equal raw predictive
   MSE, including a no-joint/no-reference option if part of the prospective menu.
6. Freeze the selected rule; rebuild and refit using all allowed fitting patients.
   Save encoder, mean and optional loading/reference weights, final bank, panel,
   transforms, bounds, support convention and source/config identity. Keep free
   q and optimizer state separately as training state, unnecessary to predict.

Deployment consumes H/geometry/fixed fitted state only and returns Wm without
sampling or target RNA. Optional model samples draw a new prior z and Poisson
counts. Sampling costs/distributional validation remain separate from mean prediction.
Too few patient groups make outer selection unstable; a fixed tiny menu is feasible
but supplies no population generalization guarantee. Each inner/final fit is charged.

## 7. Sparse, streaming and finite-numeric implementation

Coalesce duplicate COO edges, omit zero weights from logs, and compute segmented
logsumexp over strictly positive edges. Reject negative/nonfinite weights and empty
observed or queried rows. Preserve actual W scale. Select observed targets before
arithmetic: multiplying zero mask by NaN/Inf is not safe. Y=0 times finite ell is
zero; do not drop observed zero entries. Integer/nonnegative target checks apply to
the likelihood path. Prediction uses no target fields even if a training object has them.

Process a gene chunk Gc at a time: compute m,L,v,e; segmented ell, nu and Wm;
accumulate scalar loss and gradients; recompute edge responsibilities from ell on
the backward/second pass if needed. Aggregate the a,t gradients across all chunks
and add KL once. With current features available, working tensors scale as
O(J Gc K + N Gc + nnz(W) Gc), not O((JG)^2). Edge chunks can further reduce the
last term via two-pass segmented maxima/sums and recomputed responsibilities.
Shared-encoder graphs must be retained/recomputed or receive exact accumulated
feature cotangents; stepping per gene chunk is a different optimization algorithm.

Use log-domain v and segmented logsumexp. Bound the final L, for example with a
declared B*tanh(raw)/sqrt(K), and bound t in a finite interval containing zero.
Bound a too, or enforce explicit pre-exponential range checks and reject a whole
nonfinite proposed state. L/t bounds alone do NOT guarantee machine-finite e when
a or mean logits become arbitrarily large. Use stable softplus and expm1 for small
covariance arguments. Save all bounds/floors and apply them identically at reload.
Silent exponent clipping changes the bound and its gradients; do not use it as an
undocumented repair. Precision and accumulator limits are implementation choices
to verify, not theoretical numerical-stability guarantees supplied by this note.

## 8. Constructive risks and falsifiable contribution

The bound can suppress supported loading heterogeneity even when true heterogeneous
rates have a useful joint law. Compare against exact low-dimensional deterministic
integration on an invented tiny example, preserving the same mean/latent model.
This is a diagnostic METHOD may implement; no such computation occurred here.
If the gap matters, constructive choices include restricted common loadings within
each native support (honest lower spatial stochastic capacity), a new controlled
quadrature/MC ELBO version, or dropping the joint branch. In overlapping supports,
requiring common loadings per support can force a common loading across an entire
connected component. Do not apply that restriction silently. A small finite
mixture of Gaussian q components can strengthen posterior approximation with a
further entropy bound, but adds cost and does not automatically remove within-support
Jensen bias; it is deferred rather than part of v001.

Neither the analytic unit-mean normalization, PLN law, Gaussian variational family,
Jensen inequality, retrieval, nor patient-based hyperparameter selection alone is
new. The task-derived construction is their complete native-support H-only predictor
with a preserved raw-count mean, fully removable fitting-reference contribution,
and patient-risk-controlled auxiliary sharing. Its proposed contribution is useful
prediction/data efficiency at recorded cost; it remains unmeasured and novelty is
not established. If equal-information direct prediction matches it, the added joint
or reference mechanism has no demonstrated mean utility.

Strong comparisons: identical H mean architecture with gamma=0/reference disabled;
identical reference architecture with gamma=0; direct adapted unrestricted native
MIL with ordinary regularization/patient early stopping; matched BLEEP-style
retrieval; and, for a separate distributional claim, target-aligned STFlow/program
diffusion and the SAME latent model with a more accurate integration objective.
These are mechanism comparisons, not retrospective primary gates or a released
arm list. Existing empirical failures and source-version outcomes stay immutable.

## 9. Primary sources and actual reading depth

1. Chiquet, Mariadassou and Robin, *Variational inference for probabilistic Poisson
   PCA*, arXiv:1703.06633v3 (2017 preprint; published AOAS 2018,
   DOI 10.1214/18-AOAS1177): https://arxiv.org/html/1703.06633v3 . Read original
   sections 2.3-2.5, 4.1-4.3 and 5.1-5.3, including Gaussian variational family,
   explicit moments, gradients, missing-data assumptions and initialization.
   This supplies known PLN/variational foundations. Its observed log intensity is
   affine Gaussian; W times multiple lognormal atoms here requires the EXTRA
   logsumexp Jensen step. Its biconcavity and observed-RNA offsets do not transfer
   to this nonlinear H-only construction. No paper code or results were reproduced.
2. Franceschi et al., *Forward and Reverse Gradient-Based Hyperparameter
   Optimization*, ICML 2017: https://proceedings.mlr.press/v70/franceschi17a.html .
   Read official abstract; original PDF opened, no detailed algorithm verification
   claimed. It studies validation-error derivatives through learning algorithms.
   Our v001 bounded patient-grouped selection is simpler and does not claim to
   implement that hypergradient method or inherit its computational guarantees.

Additional primary PDF opened: Chiquet et al. ICML 2019,
https://proceedings.mlr.press/v97/chiquet19a/chiquet19a.pdf ; no substantive result
from it is used here. Attempts to open the Aitchison-Ho publisher page, Blei review
PDF and Wainwright-Jordan PDF failed; their contents were not relied upon.
Closest H&E/ST literature is handled by LITERATUREV003 v012; prior paper names
above are comparator routing, not a new full-text novelty audit by this helper.

## 10. Completion receipt

Only the two owned theory files were created. No source, canonical record, Git
state, data, feature, image, weight, server, test, fit, numerical script or worker
state was changed. No scientific payload was opened and no agent was spawned.
Primary webpages were read without local downloads. Verification here consists
of symbolic derivation, scoped file readback/JSON parsing and SHA256 pins only;
numerical behavior verification remains METHOD/root work. COMPLETE_STOPPED.
