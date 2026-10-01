# Post-real bounded mean-loss feasibility review v001

2026-10-01. **Binary recommendation: YES, mathematically feasible as a known fractional-mean GLM/control.** This reviews the root's stated object; it proposes no learner and releases no implementation or scientific run. Fixed-design sigmoid mean loss can remove its own fitting/deployment clipping mismatch while retaining one native field and the unchanged report `beta_p=5000 a_p' f_p`. It does not establish a substantive contribution or patient-report improvement.

Entire USER_RESEARCH_PROMPT.md and PLAN4.56, then current PLAN4.57, were read without truncation; STATE top, D034/D120/D121 and live Git were reconciled. Root01a0f525 remains sole core/card/Git owner. Live source HEAD was630a9bd8bfdff7163a49160f6b14144be0a93e97; staged integration belongs to root. The new round permits one review, at most two subsequent equation/closure records and one critique/selection. This review consumes zero scientific compute. Inherited requested gpt-6.1-sol/ultra; separate runtime identity unavailable. No AI/CS proposal was read.

## Algebra and the exact claim

Let fixed legal features/offsets give `eta_pi=o_pi+phi_pi' theta`, and `f_pi=sigmoid(eta_pi)`. For the unscaled native fraction `y=C/L in[0,1]`, define

`ell(y,eta)=log(1+exp(eta))-y eta`; `dell/deta=f-y`; `d2ell/deta2=f(1-f)>=0`.

Nonnegative patient/native weights and a convex penalty preserve convexity in theta; where differentiable twice, `H=sum w f(1-f) phi phi' + lambda H_penalty >=0`. Features, weights and offsets must be fixed with respect to theta. Jointly learned couplings/features or report-MSE additions do not inherit this proof. Convexity alone guarantees neither a finite minimizer nor uniqueness.

For identical conditioning information X and `mu=E[Y|X]`, expected loss is `softplus(eta)-mu eta`, uniquely minimized at `f=mu` in the interior; endpoints0/1 are limiting logits. This is a conditional-mean loss for bounded responses, without a Bernoulli sampling-law assumption. Outcome-dependent weights instead target `E[wY|X]/E[w|X]`. Finite logits infer within(0,1), with no post-hoc field clipping; stable logit arithmetic still needs verification. All queries read the same field. Signed reports obey `5000 sum(a_negative)<=beta<=5000 sum(a_positive)`.

An unrestricted correctly conditioned mean field also supplies the Bayes mean of every fixed linear report. A restricted, penalized, finite-patient GLM need not attain it. Conditional report MSE is `5000^2[(a'(f-mu))^2+a'Cov(Y|X)a]`; native properness neither orders finite report losses nor calibrates this covariance, patient risk, capture or biology.

## Comparison with the frozen square fit

Source lines379-412 fit standardized preclip native residual squares plus norm-normalized preclip report squares and ridge. Lines639-644 deploy `clip(t+sigma psi theta,0,1)`. Projection reduces each squared native error for y in[0,1]. Signed aggregation can lose or regain error cancellation, so its report error can increase or decrease. The old loss is not universally invalid. Saved A1 preclip/deployed slopes−1.474435/−.037615 and E1+1.278978/+.790637 demonstrate a difference; clipping reduces E1 distortion. No matched outer intervention establishes an E1 cause. Candidate MSE.309542 still loses ROW.230062 on six valid patients; C1/H1 remain unavailable.

Native-only CE changes both link and objective from that frozen fit. Adding `(5000 a'sigmoid(eta)-beta)^2` generally destroys convexity: even one-site y=0 has squared-sigmoid second derivative `2 f^2(1-f)(2-3f)<0` when f>2/3. A convex native objective therefore cannot be called an unchanged convex report-fitting objective.

## One analytic adverse witness

Consider three deterministic sites with features x=(0,1,3), y=(.1,.2,.4), measured depths(0,1,2), and centered slope a=(-.5,0,.5). This is an unpenalized mathematical comparison, not a replica or experiment. Affine native squared fitting gives f=.1+.1x exactly; clipping is inactive and beta=750 has zero error. A two-parameter fractional-logistic fit has a finite unique optimum. Its intercept/slope score equations force errors `(2delta,-3delta,delta)`. Delta cannot be zero: affine logits would require `logit(.4)=3logit(.2)-2logit(.1)`, whereas their exponentials are2/3 and81/64. Thus its report is `750-2500delta` and squared error is strictly positive. Same information and parameter count do not make local properness dominate affine square fitting for this report. No delta was numerically solved.

## Essential controls and checks

The exact simple rival is ordinary fractional-logistic regression on the identical fixed design, offsets, legal context/donor information, native labels, patient weights, penalty/intercept convention, preprocessing roles and tuning rights. With these equal, a linear sigmoid head is that GLM, not a new family. Retain the existing strong rivals and all patient signs. Verify full catalogs/eligible L, fixed S/a, fitting-only representation/references, whole-patient exclusions and RNA-blind deployment; use existing audit evidence, without reopening counts here.

Keep y unscaled;5000 belongs to reports. CE on5000y loses the stated bounded-mean target. Old ridge values are not comparable across sigma-standardized square and CE units. Rare fractions imply small curvature, shrinkage sensitivity and saturation; all-zero/one responses can send an unpenalized intercept to infinity. Declare intercept treatment; an intercept score matches a weighted training mean, not held-out calibration. A shared sigmoid intercept can change gradients because sigmoid is nonlinear. Do not use class balancing, depth weighting, smoothing or clipping as silent target changes. Native/report weighting and link changes remain attribution confounders. HER2ST is adaptive, E-H seen, ncal0 and biological-law claims unsupported.

Selected primary reading: [Koh, Kim and Boyd2007](https://web.stanford.edu/~boyd/papers/pdf/l1_logistic_reg.pdf), Sections1.1-1.2 and2.1; [Gneiting and Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf), Section3.1/Theorem2/Examples1-3. They establish familiar logistic convexity and proper categorical scores. Fraction-mean derivations and the adverse witness above are authored here; exact reading depths and source pins are in the companion JSON. No full-paper or literature-completeness claim.
