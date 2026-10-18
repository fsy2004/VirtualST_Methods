# V014 — fitting-only patient effects: one original MeNets source

Status: COMPLETE_STOPPED; 2026-10-18. Owner `/root/v014_nuisance`; hub V013 `01a14d16-3552-7963-acbc-6944bf8f66ca`. This is a bounded literature/mathematical packet, not a selected mainline, scientific fit, card or success threshold. PLAN 8.07/D245 governs. Old experiments remain closed.

## Original, access and read depth

Yunyang Xiong, Hyunwoo J. Kim and Vikas Singh, **Mixed Effects Neural Networks (MeNets) With Applications to Gaze Estimation**, CVPR 2019. [Official CVF landing](https://openaccess.thecvf.com/content_CVPR_2019/html/Xiong_Mixed_Effects_Neural_Networks_MeNets_With_Applications_to_Gaze_Estimation_CVPR_2019_paper.html) identifies pp7743–7752; [official accepted-version PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Xiong_Mixed_Effects_Neural_Networks_MeNets_With_Applications_to_Gaze_Estimation_CVPR_2019_paper.pdf) is the accessed object. CVF says this is the accepted version except watermark, with copyright retained by rights holders; no general redistribution license is inferred. Full PDF/text/page images stay under ignored `work/cross_domain_literature_20261016/v014_patient_transfer/nuisance/`. PDF SHA256 `1c0741f66fcc4cc5c90f2b475cf3fc14757940f4a00f55b109fd74cbf8d2e024`, 3,733,575 bytes. Exact artifact pins are in `nuisance_sources.jsonl`.

Existing `literature/` registries and `knowledge/reading_index.jsonl` had no MeNets/title/gaze-estimation match. Read original Methods pp7745–7748, including equations and Algorithm 1, plus evaluation pp7749–7750; inspected actual page pixels pp7746–7750. Intro pp7743–7744 was read as context; bibliography/appendix were not audited. Text extraction omitted nearly all pp7746/7748, so those claims rely on rendered originals. Existing Poppler rendered them legibly despite font/glyph warnings. Web fetch returned 403; ordinary public direct HTTP acquisition succeeded without authentication or access-control bypass. The paper-linked [author repository](https://github.com/vsingh-group/MeNets) landing/README was viewed; implementation, appendix and mutable code revision were not verified, imported or run. No code claim below relies on that README.

## What the original computes

**Paper account;** locators refer to the accepted PDF. For scalar response notation, subject `p` has repeated eye images `X_p`, labels `y_p` and learned features `G_p=Γθ(X_p)`. Sections 2–3, Eqs3–6 define

`y_p = G_p β + G_p u_p + ε_p`, `u_p ~ N(0,D)`, `ε_p ~ N(0,R_p)`.

Subjects are independent; `u_p` and `ε_p` are independent. The random part is a **subject-specific slope on learned features**, not merely an intercept. General design `Z_p` can encode an intercept or slopes; MeNets uses the same `G_p` for fixed and random terms. Its within-subject covariance is `V_p=G_p D G_pᵀ+R_p` (p7747). Eq5 gives squared residual loss; Eq7 gives, up to constants/common factor, the complete-data/joint Gaussian criterion

`F = Σ_p [r_pᵀ R_p⁻¹ r_p + u_pᵀ D⁻¹u_p + log|R_p| + log|D|]`,
`r_p=y_p−G_pβ−G_pu_p`.

Calling Eq7 an observed-data marginal likelihood would omit integrating out `u_p`. Algorithm 1 (p7748) specializes residual covariance to `σ²I`, calls the procedure “Variational EM + SGD”, and iterates:

1. Eq8: form `y_p^fixed=y_p−G_p,old u_p,old`; use SGD on these pseudo-responses to update `θ,β`.
2. Eq9: `û_p=D_old G_pᵀ V_p⁻¹(y_p−G_pβ̂)`, where `V_p=G_p D_old G_pᵀ+σ_old²I` uses the updated features. Eq10: `ê_p=y_p−G_pβ̂−G_pû_p`.
3. Eq11: `σ_new²=(1/n)Σ_p[ê_pᵀê_p+σ_old²(n_p−σ_old² tr(V_p⁻¹))]`, `n=Σ_p n_p`.
4. Eq12: `D_new=(1/P)Σ_p[û_pû_pᵀ+C_p]`, `C_p=D_old−D_old G_pᵀV_p⁻¹G_pD_old`.

The posterior-covariance term `C_p` is essential; averaging only `û_pû_pᵀ` is a different variance estimator. Algorithm prose reverses the between/within variance names at step5; the formulas and covariance definition identify `D` as between-subject coefficient covariance and `σ²` as residual variance. The nonlinear feature SGD subproblem is not solved analytically; the paper's procedure is not a global optimum certificate for a neural mixed model.

**Prediction boundary, pp7747–7748:** an already-seen subject can use `Γ(H)β̂+Γ(H)û_p`, because `û_p` was computed using its labeled observations. For an unseen subject, Eq9 cannot produce a posterior update from `H` alone: the residual `y_p−G_pβ̂` is absent. The paper instead learns an extra fully connected `h(Γ(H))` to predict the fitted random-effect *contribution* using training images and fitted effects, then deploys `Γ(H)β̂+h(Γ(H))`. This is an additional supervised shared image predictor. It is not a new-group BLUP and the paper's integral analogy is not a proof of a calibrated conditional marginal mean. Fixed-only deployment is also evaluated (Fig5). Personalization in p7750 instead uses **200 labeled calibration samples per subject**; that information is outside H-only deployment.

## Evidence scale and balance

Section4 reports 213,659 MPIIGaze images from 15 users; UTMultiview has 50 users, 64,000 original images and 1,152,000 synthesized images; Real-video has 7 users with 1,711–7,605 images/user. The Fig5 comparison uses 1,500 left plus 1,500 right-eye samples/person. A universal patient-equal training objective is not established by these descriptions. MPIIGaze/Real-video are reported with leave-one-person-out; UTMultiview uses three-fold CV, whose exact subject grouping was not recovered here.

Table1 mean angular errors (degrees; source values, not VirtualST results):

| Evaluation | MeNet | Same-family ResNet | GazeNet+ |
|---|---:|---:|---:|
| MPIIGaze | 4.90 | 6.04 | 5.40 |
| Real-video | 6.72 | 6.98 | 6.90 |
| UTMultiview | 5.50 | 5.86 | 5.78 |
| UT→MPI cross-dataset | 9.51 | 9.84 | 9.80 |

Thus the original's transfer increment varies substantially by protocol/comparator. It provides no count-scale, spatial, biological or causal guarantee. Fig5 supports a training-only-effects ablation, while its full unseen-subject result also includes `h`.

## Native-count transfer: explicit task deductions

Our output remains `E[Y_native,captured | H, lawful geometry, fitting state]`; patient effects are not identified biological/technical factors. Three predictors must be distinguished:

- **Known group:** posterior effect conditional on labeled fitting data, e.g. `f(H)+Z(H)û_p`.
- **New group, additive mean:** `f(H)+Z(H)E[u_new|H]`; this equals `f(H)` only under the relevant conditional-zero assumption. Unconditional `E[u]=0` is insufficient if morphology predicts group effects.
- **New group, log link:** with conditional Gaussian `u|H ~ N(a(H),D(H))`, the mean is `exp(η(H)+Z(H)a(H)+0.5 Z(H)D(H)Z(H)ᵀ)`. Setting `u=0` generally predicts a different quantity. A mean-centered multiplicative model `μ=mθ(H) exp(Zu−0.5 ZDZᵀ)` has marginal mean `mθ(H)` only under its specified conditional Gaussian/independence law.

New-group H-only prediction cannot recover an independent, unobserved capture shift merely by naming it a random effect. An `h` learned from images is allowed, but then its capacity/information belongs in the shared predictor/control and its generalization must be evaluated across fitting patients. If patient effects encode tumor state, composition or morphology-associated biology, removing them can discard target signal. Separating capture, source, biology and image representation requires additional assumptions or identifiable measurements. Few independent patients make variance/covariance estimates unstable despite many spots; use neither spot count nor a rich `D` as evidence of many group draws. Patient aliases must stay grouped.

### A concrete, fitting-only change with the same deployable predictor

This construction is **our proposed raw-count working criterion**, not Eq7/EM copied into a count likelihood. Let `fθ,sg(H,A)>ε` be exactly the same native-support predictor in both arms. For fitting patient `p`, gene `g`, support `s`, mask/weights `w_psg≥0` are fixed from fitting information, and `π_p` defines the prespecified patient mixture. Fit a per-patient gene intercept `b_pg` through

`Q(θ,b)=Σ_pg π_p[Σ_s w_psg(Y_psg−fθ,psg−b_pg)²+λ_g b_pg²]+R(θ)`,
`Σ_p π_p b_pg=0`, `λ_g>0`.

Patient-equal risk uses normalized within-patient weights and equal `π`; this deliberately differs from an image-count-weighted iid score. At fixed `θ`, define `a_pg=Σ_s w_psg`, `r_pg=Σ_s w_psg(Y_psg−fθ,psg)`, `d_pg=a_pg+λ_g`. The exact centered quadratic solution is

`b_pg=(r_pg−κ_g)/d_pg`, `κ_g=(Σ_p π_p r_pg/d_pg)/(Σ_p π_p/d_pg)`.

If `f+b` is interpreted as a positive fitting count mean, add `b_pg≥ℓ_pg=ε−min_s fθ,psg`; then `b_pg=max(ℓ_pg,(r_pg−κ_g)/d_pg)` with a one-dimensional monotone root for centering. `b=0` is feasible. Empty patient/gene blocks require an explicit omission/prior-only rule. The unconstrained formula is a ridge/partial-pooling residual intercept; the positivity/centering/weighting version is not an exact Gaussian BLUP. Alternating this small solve with updates of the shared `θ` changes the residual directions seen by the image learner. It therefore can change the deployed mean even though no `b` is exported. A shared-only arm uses the identical `fθ`, regularization, support/panel and patient-equal native score with `b≡0`; information and fitting opportunity must be matched and all nuisance solves charged.

Deployment exports only `fθ(H,A)`, fitting preprocessing and the panel; it does not estimate `b_new` from held RNA or apply held mean/depth calibration. Any shrinkage/architecture choice uses inner held-*fitting*-patient native predictive risk, scoring that patient with **no fitted intercept**, before final fitting. This does not set a card, threshold or final mainline. Finite fitted centering `Σπb=0` does not establish `E[b|H]=0` or transport to new protocols. The proposed benefit is testable redistribution of fitting residuals toward shared transfer; failure remains plausible when between-patient mean differences are H-predictable target biology or new capture scale is unknowable.

The parent's saved-array mean-residual decomposition motivates asking this question; lower fitting loss plus worse held prediction, or a large held residual-mean component, does not identify its cause. No old output is recalibrated and no scientific efficacy is asserted here.

## Stop receipt

All owned writing and synchronous acquisition/rendering commands are complete; this delegate has no children, background helpers, active processes, fits or installs. Scientific models/author code were not invoked or imported. No server/GPU, credentials, biological pixels, scientific data/weights or new outcomes were accessed. Only the two assigned new text outputs and their ignored reading artifacts were written; no canonical/index/Git/app-chat/contact mutation occurred. An initial read-only `git status --short` was performed during recovery; no further Git operation or Git mutation occurred. ALL owned writers/helpers/processes STOPPED on handoff.
