# D126: report-contracted metric learning for one coherent field

**AI_DIRECTIONAL_METRIC_FIELD_001 — one proposed, unimplemented adaptive-development construction.** No scientific benefit, novelty or learner selection is established.

## Defect hypothesis and boundary

The conditional BND certificate closes unchanged accepted-state expansion: six-patient MSE is at least .817205115547 against ROW's .207056027639 gate; maximum wins are three, below four. V1 remains computational uncertainty after 17 fits, with no complete thirteen-rival result. Guard repair changes no accepted coefficients; no V2 card/run exists. These facts identify no failure cause.

The hypothesis is that variance-selected compression and fixed isotropic regularization can suppress image directions carrying a transferable signed gradient. Test the stronger alternative: task-directed regularization helps beyond simply retaining more image features. Neither hypothesis follows from B1/E1 losses. Keep the measured fraction, fixed gradient, all six report-valid patients and C1/H1 unavailability. Their valid fitting-native rows remain available under the existing contract.

## Complete construction

For fitting patients F, use the existing frozen H&E encoder columns and declared image/geometry-only metadata, retaining full columns instead of six PCs. No encoder training or extra deployment input. Let I_p denote valid native fitting rows, P=|F|. Define patient-equal feature mean and RMS:
\[
\mu_j=P^{-1}\sum_p\operatorname{mean}_{I_p}x_{pij},\quad
s_j^2=P^{-1}\sum_p\operatorname{mean}_{I_p}(x_{pij}-\mu_j)^2,\quad
U_{pij}=(x_{pij}-\mu_j)/s_j .
\]
Drop exactly zero-RMS columns by an F-only rule shared by controls; D is the retained dimension. Let y be the unchanged observed marker fraction and
\(\sigma_F^2=P^{-1}\sum_p\operatorname{mean}_{I_p}(y_{pi}-\bar y_p)^2\).
D=0 or a nonpositive/nonfinite response scale blocks fitting.

For M fixed-report-available fitting patients, pad the original gradient vector a_p with zeros outside its fixed support; \(a_p^\top1=0\), \(a_p\ne0\), and reported gradient is \(5000a_p^\top y_p\). Define
\[
r_p=a_p/\|a_p\|,\quad v_{pj}=r_p^\top U_{p:j},\quad
z_p=r_p^\top y_p/\sigma_F,\quad Q_j=v_{:j}v_{:j}^\top,\quad T=zz^\top .
\]
With \(\operatorname{off}(G)=G-\operatorname{diag}(G)\),
\[
c_F=\sqrt{D^{-1}\sum_j\|\operatorname{off}(Q_j)\|_F^2},\
t_F=\|\operatorname{off}(T)\|_F,\
A_j=\operatorname{off}(Q_j)/c_F,\
B=\operatorname{off}(T)/t_F,
\]
\[
\hat\gamma=\arg\min_{\gamma\ge0,\ 1^\top\gamma=1}
\frac{\|\sum_j\gamma_jA_j-B\|_F^2}{M(M-1)}
+\eta\|\gamma-1/D\|_2^2,\qquad \eta>0.
\]
For M<2 or c_F t_F=0, use uniform gamma. This removes diagonal self-products, not measurement noise; pairs sharing patients remain dependent. Do not center z across patients: a common nonzero inward gradient is relevant.

Fix \(\rho=1/2\), \(d_j=(1-\rho)/D+\rho\hat\gamma_j\). This positive, unit-sum metric retains the full affine span. Fit one common field:
\[
h_{pi}=b+U_{pi}^\top w,\qquad
(\hat b,\hat w)=\arg\min_{b,w}
\frac1P\sum_p\operatorname{mean}_{I_p}\frac{(h_{pi}-y_{pi})^2}{\sigma_F^2}
+\frac1M\sum_{p\in J_F}
\frac{\{a_p^\top(h_p-y_p)\}^2}{\sigma_F^2\|a_p\|^2}
+\lambda\sum_jw_j^2/d_j .
\]
The report term is zero when M=0. Intercept is unpenalized; lambda>0. Deployment applies frozen F objects:
\[
f_{pi}=\operatorname{clip}_{[0,1]}(\hat b+U_{pi}^\top\hat w),\qquad
\hat\beta_p=5000a_p^\top f_p.
\]
Other legitimate queries operate on that same f; query coefficients do not alter predictions. Deployment never reads target RNA or refits scaling/metric. Native-fraction support validation remains mandatory. Clipping retains a fitting/deployment mismatch and supplies no improvement guarantee.

## Conventional treatment and exact relationships

This is a task transfer of supervised kernel learning: \(K_d(u,u')=\sum_jd_ju_ju'_j\). Fixed d is ordinary anisotropic ridge. Uniform gamma, or the eta-to-infinity limit, gives exactly native+report affine ridge with penalty \(\lambda D\|w\|^2\), followed by identical clipping. Its function class is unchanged; the altered assumption is an F-report-learned penalty geometry, with contraction before metric learning. It differs from ordinary centered alignment's native kernel/label centering and normalized alignment objective. No priority claim is made. [Centered-alignment primary paper](https://www.jmlr.org/papers/volume13/cortes12a/cortes12a.pdf)

Direct CGL uses \(C_p=I-11^\top/n_p\) and the conventional objective \(L_{\rm native}+\zeta P^{-1}\sum_p\|C_p(h_p-y_p)\|^2/(n_p\sigma_F^2)+\lambda D\|w\|^2\), \(\zeta\ge0\). It weights all within-patient directions; this construction additionally targets \(a_pa_p^\top/\|a_p\|^2\) and learns feature penalties. For two-site zero-sum contrast, that report projector equals C_p: the loss-direction distinction vanishes, after matching patient/site weights. Unpenalized intercept is conventional shared CGL treatment. [CGL primary study](https://arxiv.org/html/2609.32857v1)

ROW uses a reference/context residual construction; PLAIN uses image/context alone. Bounded partition and CE16 retain a different basis/output restriction. None is declared weaker. Their full-feature versions, and ordinary native+report ridge, can absorb any apparent advantage.

## Supportive, null and adverse reasoning

An algebraic supportive case exists without a learned teacher: two orthogonal, unit-norm off-diagonal report Grams A1/A2 and B=A2. Writing gamma2=x and \(q=1/[M(M-1)]\), the criterion is
\(2q(1-x)^2+2\eta(x-1/2)^2\), so
\(x=(q+\eta/2)/(q+\eta)>1/2\).
Such Grams can use disjoint pairs of four patients. With stable noiseless signal solely in feature2, diagonal native curvature H2 and inactive clipping, its coefficient shrinkage is \(H2/(H2+\lambda/d2)\); larger d2 reduces gradient bias. This is a conditional witness, not a risk theorem.

Null: uniform gamma is the exact ridge identity; unregularized, identifiable least squares ignores metric choice. Adverse: noisy fitting gradients can select a nuisance feature, transfer can reverse its usefulness, and diagonal weights depend on encoder basis. Few patients, shared labels/pairs and clipping can erase or reverse gain. Keeping full columns alone may explain all benefit. No source theorem establishes patient-transfer improvement here.

## Evaluator, falsification and plan change

AlphaEvolve's inspected evaluator architecture motivates an actual restriction: only the F-metric constructor is editable; truth, roles, common-field projection, patient loss, strong rivals and compute counters are independently locked. Inner-validation RNA cannot enter any fitted constructor; once a later card is frozen, its outer results cannot select variants. This original already uses seen adaptive feedback. The accepted-state certificate is an algebraic early-stop evaluator, not an efficacy score. No automated LLM judge or evolution search is executed. [AlphaEvolve methods and limitations](https://arxiv.org/html/2506.13131v1)

Before any later card, the independent critic must retain all thirteen required rivals and add matched full-column ROW/PLAIN, native+report ridge, native-only/report-only ridge, bounded-partition/report-only/CE, direct CGL and conventional centered alignment. Share features, labels, F scaling, free intercept, deployment clipping, regularization units and four total tuning opportunities. Uniform-metric ablation is essential; centered-alignment controls receive the same v/z supervision and readout. Match \(\lambda D\) in raw coefficient coordinates for isotropic controls; implement source CGL regularization conversion explicitly.

A prospective candidate menu is eta in {1,10}, lambda in {.01,1}; fixed rho/report weight are not tunable. Preserve the eight patient-held roles: A1 validates B1; every other held patient validates A1. Eight tasks with four inner options and one selected outer fit imply at most forty task fits before explicit caching; each candidate fit has one metric optimization and one field fit, both charged. Total arm budget, wall/memory caps and implementation checks require a new root-owned contract; nothing is released here.

One small later adaptive-development comparison must retain V6 and C/H unavailable, evaluate actual clipped reports, and require unchanged ten-percent mean improvement and at least four strict wins against every required strong rival. Absorption by full-column ridge/CGL/alignment, unavailable complete outcomes or numerical failure stops expansion; no patient/endpoint/menu rescue. Incomplete or numerical outcomes remain uncertainty. A positive pilot only motivates independent-source testing.

The whole-plan change is from a nonadvancing guard-only rerun to supervised representation geometry plus strong conventional competition before broader S6. N3 remains the objective. Encoder overlap is unverifiable; this cohort is already adaptive. Calibration, physical cost, untouched confirmation and final mainline remain unmet dependencies.
