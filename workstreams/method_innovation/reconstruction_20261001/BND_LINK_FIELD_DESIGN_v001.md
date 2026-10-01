# Bounded-link fractional-mean field: one control and reasoned closure v001

2026-10-01; D121/D122, PLAN4.58. **Decision: CLOSED_AS_DISTINCT_LEARNER_RETAIN_KNOWN_GLM_CONTROL.** This is one complete equation-level record, with zero implementation/science. Familiar estimators can support useful empirical improvements; this closure concerns the absence of a supported additional corrective mechanism here. Root01a0f525 owns core/card/Git. Requested/inherited gpt-6.1-sol/ultra; separate runtime identity unavailable. Root disclosed the sigmoid/mean-loss concept. No sibling BND_PARTITION proposal was read.

## Object, representation and roles

Keep measured native fractions `y=C/L`, fixed CD3D+TRAC numerator, complete section-specific catalog denominator, eligibility `L>1`, geometry/support/operator, and `beta_p=5000 a_p'f_p`. Predict every native site once, independently of the queried operator. No target RNA enters deployment.

Define exactly the existing reference-context 81-column design, without constructing it now. Patient-equal F-only image PCA supplies six positive-rank PCs, deterministic loading sign, PC-SD scaling and clipping to±6. Let `phi10=[PC6,zero-filled relative depth,anchored,tumor,stroma]`, `g6=[mean PC1/2,tumor/stroma/anchored fractions,mean zero-filled depth]`. Standardize `psi77=[1,phi,g,vec(phi g)]` using patient-equal F-native image means/SDs, SD<1e−12 replaced by1; intercept mean0/SD1.

Use frozen K4 reference preparation: patient-equal count-ID/H&E support; lexicographic farthest-first initialization,20 weighted Lloyd updates, no restart/fallback. Bind patient-balanced valid-native fractional atom means `r_k` afterward. With `c_ik=||phi_i-center_k||²/10`, uniform native `mu_i=1/N`, and `nu=softmax(log b−mu'c)`, set `W_ik=softmax_k(log nu_k−c_ik/tau)` and `Phi81=[psi77,W_i1 r_1,...,W_i4 r_4]`. The four appended columns retain their original fraction units; no hidden rescaling or soft/hard solve. This is the frozen REFERENCE_CONTEXT design, not a new representation.

All eight LOPO roles persist: outer A1 tunes B1; every other outer tunes A1. Inner F excludes held+tuner; outer F excludes held. Supervised recipient j references F−j; tuner/held recipient references F. PCA/scaling use F, including supervised recipients; this is reference cross-fitting, not strict nuisance cross-fitting. Known/unverifiable encoder overlap and supplied pathology remain declared.

## One finite mean learner

Let `m_F=mean_p mean_valid_i y_pi`, `m0=clip(m_F,1e−6,1−1e−6)`, `v0=m0(1−m0)`, and fixed offset `o_F=logit(m0)`. Offset clipping defines only a finite fitting prior; labels stay unscaled and unsmoothed. For theta in R81,

`eta_pi=o_F+Phi_pi'theta; f_pi=sigmoid(eta_pi)`

`J(theta)=v0^−1 mean_p mean_valid_i[softplus(eta_pi)−y_pi eta_pi]+(kappa/2)||theta||².`

Penalize every coefficient, including the intercept correction. Positive kappa makes J coercive and strictly convex: `H=v0^−1 sum w f(1−f)Phi Phi'+kappa I >=kappa I`. Thus one finite unique minimizer exists for every finite valid design, including all-zero/one fitting responses. Endpoints are approximated, not attained exactly; machine saturation still requires future verification. No field clipping, report term, depth/count/class balancing, monotonicity or biological law is assumed.

This is **ordinary offset ridge fractional-logistic regression**. Identical Phi,offset,weights,penalty/intercept,roles and tuning give exact estimator identity. An implementation alias is a direct identity check, not another rival or contribution.

Conditional expected unpenalized CE targets E[Y|X], without a Bernoulli sampling-law claim. The actual regularized finite family need not attain that mean. Weights `1/(|F| n_valid,p)` target patient-equal/native-equal risk on eligible sites. Depth weighting would target E[LY|X]/E[L|X] when L is informative; class/outcome weighting likewise changes the target. Eligibility/catalog limitations persist.

If ever included as a control, freeze four opportunities in this order: `(tau,kappa)=(.5,.01),(.5,1),(2,.01),(2,1)`; select by tuner observed report squared error, lowest-index tie, refit on outer F. Kappa is dimensionless normalized-CE shrinkage; equivalently raw CE has ridge coefficient kappa v0/2. The old sigma-normalized square lambda is incomparable. These are prospective equation-level opportunities, not an inherited fit/repair/resource budget.

## Risk tradeoff and bounded counterexamples

The unchanged report risk is `5000²[(a'(f−E[Y|X]))²+a'Cov(Y|X)a]`. An unrestricted correctly conditioned mean is its Bayes predictor. Native mean consistency alone orders neither penalized finite-family reports nor patient transfer. Rare fractions give small raw curvature, strong offset/penalty sensitivity and saturation. A penalized intercept does not enforce mean matching; a sigmoid intercept can change signed gradients despite a'1=0.

**Null:** constant interior y=c throughout fitting/deployment, with the prior floor inactive, gives theta=0, f=c and beta=0. No bounded-link advantage.

**Adverse:** x=(0,1,3), y=(.1,.2,.4), a=(−.5,0,.5). Unpenalized affine native square fits exactly, beta=750. Fractional-logistic score errors are (2delta,−3delta,delta), delta≠0 because 2/3≠81/64 in the required logit identity. Its report is750−2500delta, with strictly positive error.

**Supporting condition:** replacing only y3 by81/145 makes y exactly logistic-affine through the first two sites; unpenalized CE then fits exactly, while affine square has nonzero signed-report residual by the same score algebra. These deterministic two-parameter limits show class alignment, not efficacy of the positive-ridge 81-column design. Strong equally informed nonlinear controls may absorb that advantage.

## Fixed comparison obligations and closure

Retain ROW/BIAS/REFCTX/HARD/PLAIN/DIRECT/ZERO and their strongest legal information. Additional controls use exactly Phi,offset,weights and four tuning opportunities: identity native square with raw/clipped readouts; sigmoid native square; identity native+report square; sigmoid native+report square; sigmoid CE+report square. Define identity q=m0+v0 Phi'theta, normalized native square N(q)=mean[(q−y)²]/(2v0²), and report square R(q)=mean_available[(a'(q−y))²/||a||²]/(2v0²), each plus kappa||theta||²/2. Sigmoid variants substitute f. This fixes link, loss and report-inclusion contrasts while preventing feature confounding. Report-augmented sigmoid objectives are generally nonconvex; no global-optimum claim or extra starts are granted. Any future solver/call budget must be prospective.

Keep V=A1/B1/D1/E1/F1/G2; C1 required-L=1/H1 no-anchor unavailability; four below working2SD stay. Preserve the all-seven-rival conjunction: positive rival MSE, candidate≤.90 rival MSE and≥4/6 strict wins, with complete computation. All-seen adaptive, ncal0, no calibration/confirmation.

The frozen310-fit SOFT result (.309542 versus ROW .230062) remains STOP_ABSORBED_ADAPTIVE. Saved residual dominance and A1 clipping mismatch motivate this control; clipping **reduced** E1 distortion, and selected configurations confound attribution. There is no evidence that the link change fixes the responsible transfer error. Adding report square trades convexity without establishing a new mechanism. Close this distinct-learner attempt; retain the complete GLM as a potentially useful matched control under a later root-owned card. No efficacy-based universal rejection, selected architecture, implementation or retry follows.

Primary reading: [Papke–Wooldridge1996](https://academicweb.nd.edu/~rwilliam/ndonly/readings/CDA/Fractional/Fractional_Response_Models_1996.pdf), Section2, journal pp621–623/equations4–11; [Gneiting2010v2](https://arxiv.org/pdf/0912.0902), selected Sections2.2–2.3/Theorem2.7/equation11 and3.1/Theorem3.1. Their known mean-loss/weighting results do not transfer independent-observation asymptotics to spatial sites. No full-paper, comprehensive-search or reproduction claim. Companion JSON retains exact prompt, reading depths, source pins and roles.