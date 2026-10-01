# D129 AI feedback: joint metric fitting for a coherent field

2026-10-01. **AI_DIRECTIONAL_METRIC_FIELD_001/R2: one explicit parent-linked revision, proposed for criticism, unimplemented and unselected.** This is conventional convex kernel/regularizer learning adapted to the locked task; no new algorithm class or efficacy claim.

## What the feedback changes

The query-risk card stopped with 31 converged fits, 35 predictions and seven selections: V6 MSE .2440413104758248 versus ROW .230062252932589 and its .2070560276393301 threshold, despite four strict wins. All selected alpha=.01/q=1; fifteen numerical alias flags were false. Five affine and seven BND controls remain UNKNOWN. These observations close the tested menu, not identify q, compression, clipping or noise as its cause.

The parent AI proposal was never tested. Its separate off-diagonal report-Gram criterion can choose a metric without optimizing the subsequent field's prediction objective. The prior critic also identified normalized report contractions and dependent patient pairs. R2 removes that surrogate stage and conditions the metric on one joint native-plus-actual-report fitting objective. Its hypothesis is that a transferable H&E direction can benefit from a learned penalty beyond full-column isotropic ridge. Full-feature capacity alone may explain any gain; no observed result identifies missing information.

This is an explicit revision of the deferred AI object, not adoption of the tested CS residual head. It uses no ROW offset, psi76 substitution, new encoder or additional deployment inputs.

## Fit, conditioning and deployment

For F, use the existing frozen 768 encoder columns plus the already declared image/geometry metadata. Exact column identity is a later source-contract dependency. For valid native fitting rows I_p, P=|F|, n_p=|I_p|, define
\[
\mu_j=P^{-1}\sum_p\operatorname{mean}_{I_p}x_{pij},\quad
s_j^2=P^{-1}\sum_p\operatorname{mean}_{I_p}(x_{pij}-\mu_j)^2,\quad
U_{pij}=(x_{pij}-\mu_j)/s_j .
\]
Drop only F-zero-RMS columns under the same rule for every matched control; D is the retained dimension. Use the existing patient-equal global native scale
\(\sigma=\max(SD_F(y),10^{-6})\), \(r=y/\sigma\).
No within-patient response-scale substitution from the parent remains.

Let M>=2 available fitting reports define padded, unchanged zero-sum rows a_p of A, with complete support S validated including zero-a rows. Set
\[
W=\operatorname{blockdiag}(I_{n_p}/(Pn_p)),\qquad
c_F=M^{-1}\sum_p\|a_p\|^2>0,\qquad
H=W+A^\top A/(M c_F).
\]
This is one common geometry unit: the added loss is actual equal-patient gradient error divided by \(5000^2\sigma^2 c_F\). It never divides each patient's error by its own operator norm. Its weight is fixed at one, not tuned from the selected q result. Insufficient reports/nonfinite inputs fail entry; C/H do not acquire fabricated reports.

Learn slopes theta, free intercept b and positive diagonal metric d jointly:
\[
\min_{b,\theta,d}\ 
(r-b1-U\theta)^\top H(r-b1-U\theta)
+\frac{\alpha}{D}\sum_j\frac{\theta_j^2}{d_j}
+\alpha D\|d-1/D\|^2,\qquad
1^\top d=1,\quad d_j\ge1/(2D),\quad\alpha>0.
\]
The prior coefficient is tied to alpha, with no extra search axis. Both squared loss and quadratic perspectives \(\theta_j^2/d_j\) are convex; the metric prior, positive floor and native intercept curvature yield a unique minimizer. Convexity does not establish transfer.

Since \(U^\top W1=0\), \(A1=0\), \(1^\top W1=1\),
\[
b=\bar r=1^\top Wr,\quad G=U^\top HU,\quad v=U^\top H(r-\bar r1),
\quad \theta(d)=\{G+\tfrac{\alpha}{D}\operatorname{diag}(1/d)\}^{-1}v .
\]
Profile d using this solve and the declared prior. Its slope matrix has minimum eigenvalue at least \(2\alpha/(D+1)\); actual condition number still depends on G and requires fresh stationarity/resource checks.

Deployment freezes mu/s/sigma/b/theta/d:
\[
g_*=\sigma(\bar r+U_*\hat\theta),\qquad
f_*=\operatorname{clip}_{[0,1]}(g_*),\qquad
\hat\beta_*=5000a_*^\top f_*.
\]
The same native f supplies every legitimate query; target a affects evaluation, never fitting or prediction. Target RNA, validity values, means and feature adaptation cannot enter deployment. The raw objective/clipped-field mismatch remains.

## Exact conventional relationships

Uniform d gives exactly full-column native+raw-report ridge with penalty \(\alpha\|\theta\|^2\); RMS scaling makes the native feature-trace coefficient alpha. Positive d preserves the same affine class. A standard linear MKL solver with \(K_d(u,u')=D\sum_jd_ju_ju'_j\), the same simplex/floor/prior and weighted native/report pseudo-observations is an **exact implementation alias**, not a rival innovation.

For the mathematical relaxation without floor/prior, Cauchy–Schwarz gives
\(\min_{d\ge0,\sum d=1}\sum_j\theta_j^2/d_j=\|\theta\|_1^2\).
Thus this is closely related to conventional squared-l1 regularization; the relaxation is not another released candidate. Kernel/regularizer learning is established. The inspected paper's single-stage method retains an alignment term and different constraints; R2 omits that term and uses the task data loss. Its reported one-stage experiment did not show significant improvement over two-stage alignf on the two discussed datasets, a contrary result to keep explicit. [Cortes et al., sections 3.4/5.1](https://www.jmlr.org/papers/volume13/cortes12a/cortes12a.pdf)

Direct CGL uses \(H_C=W+\zeta WC\), C centering each patient block, with ordinary ridge and free intercept. It weights all centered directions; A'A targets the fixed gradient. Their exact two-site projector identity requires matching membership and scale; actual missing-report blocks prevent a blanket equality. [CGL primary study](https://arxiv.org/html/2609.32857v1)

ROW/current affine retain reference-offset/context terms. Their classes are not automatically contained in this reference-free full-column field. BND/CE impose different feature/output restrictions. No class inclusion orders held-patient loss.

## Supportive, null and adverse predictions

In an orthogonal two-column noiseless fitting problem with signal only in theta2, write d2=t, d1=1-t. The metric penalty is
\[
\alpha\{\theta_2^2/(2t)+4(t-1/2)^2\}.
\]
At t=1/2 its derivative is \(-2\alpha\theta_2^2<0\). An informative solution therefore reallocates weight toward column2, reducing its slope penalty below uniform ridge. If that relation transfers and clipping is inactive, gradient attenuation can decrease. This conditional algebraic case is not executed or an all-rival guarantee.

Null: D=1 or enforced uniform d is ridge; identifiable unregularized fitting has unchanged predictions. Adverse: native/query noise may favor a spurious feature, library/stain transfer can reverse it, and rotating an equivalent encoder basis changes this diagonal prior. A common full-feature benefit need not be metric benefit. Joint training may overfit fewer independent patients even though it uses many native rows. No calibration or biological-state claim follows.

## Decisive comparison and bounded feasibility

Retain all nineteen prior mandatory rivals/floors, including the twelve unrun treatments as fresh obligations, and add matched full-column uniform native+raw-report ridge, normalized-report ridge, native-only/report-only field ridge, direct CGL and conventional centered alignment. Squared-l1/elastic-net treatments challenge the regularizer explanation; exact MKL aliases need no duplicate scientific fit. Match full features, labels, F scaling, free intercept, clipping, trace/penalty units and four total tuning opportunities; references remain available to lawful reference methods. Comparison must distinguish full-column capacity from learned geometry.

A later R2 menu would contain only four alpha values {.001,.01,.1,1}, with report weight/floor/prior tie fixed. This is prospective for this revised learner, not extension of the closed CS menu. Root/critic must freeze all matched menus before outcomes. Preserve eight roles, A1→B1 and every other held→A1, and V6/C1-H1 policies. At most 40 task fits (8×[4 inner+1 selected outer]), or 36 unique only with explicit identical-role caching; at most 15 F preparations. No old 437/468 allowance is inherited.

One resource dependency is a later <=4-fit synthetic dimension fixture, if selected. A Gram uses 8D² bytes; at D=1024, three Grams use 24 MiB before workspaces/data/cache. Propose <=100 profile updates/fit, <=2000 line-search evaluations/fit and a provisional 2 GiB process ceiling, subject to measured feasibility and independent review. Count every profile solve/evaluation; no n×n Gram is required. Actual wall/CPU, feature availability and convergence are unknown here; inability to meet the contract stops entry, never truncates features/patients.

Use one new real card only after source/resource acceptance. Actual clipped reports must meet the unchanged >=5/common-V, all-required-rival ten-percent MSE and ceil(.60m) win conjunction; preserve scalar futility and numerical-failure priority. Absorption by matched uniform ridge/CGL/alignment or regularizer controls closes expansion; no endpoint/patient/q/alpha rescue.

The evaluator principle retained from [AlphaEvolve](https://arxiv.org/html/2506.13131v1) locks measurement, roles, rival/gate and counters while permitting this one parent revision. All seen outcomes remain adaptive. The whole-plan change is surrogate-metric fitting → joint conventional estimator → matched capacity falsification → independent-source work only after benefit. No implementation/card/mainline, risk calibration, assay-cost saving, confirmation or full N3 is achieved.
