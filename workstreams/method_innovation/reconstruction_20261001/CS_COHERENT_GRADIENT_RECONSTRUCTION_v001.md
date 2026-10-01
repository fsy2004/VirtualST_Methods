# Coherent gradient reconstruction: one query-risk adaptation

2026-10-01, D126/PLAN4.62. **Original CS_QR_AFFINE_001: patient-equal query-risk affine residual field**, a conventional weighted-ridge transfer for independent criticism. No implementation or efficacy is claimed.

## Defect hypothesis and retained evidence

The current native-plus-report learners supervise \((a^\top e)^2/\|a\|^2\), whereas the endpoint compares unnormalized \(5000^2(a^\top e)^2\), equally across patients. Normalization changes relative fitting priority when operator norms vary. Hypothesis: that allocation can misalign finite shared-coefficient fitting with the measured gradient risk; replacing it by the actual rank-one report metric may help. This is a mathematical distinction, **not an identified cause** of B1/E1 failure, insufficient representation, clipping or noise.

Preserving BND's accepted A/B/D states forces six-patient MSE>=.817205 versus ROW's .207056 gate and at most3 wins<4. BND V1 remains 17-fit computational uncertainty, not a completed13-rival result; no V2 ran. SOFT's complete strong-control negative remains. C1/H1 unavailable and four low-working-signal patients stay retained; all source use is adaptive.

## Strong direct CGL treatment

[Nguyen et al., v1](https://arxiv.org/html/2609.32857v1) supplies patient-block centering and an affine loss transfer. The following fraction/offset/patient weighting is our derivation.

For fitting patients \(F\), \(P=|F|\), let \(V_p\) be existing valid native rows, \(n_p=|V_p|\), and \(M\ge2\) available reports. Use the unchanged fitting-only PCA/psi76 descriptors \(Z_p\), retaining depth/context/interactions. Let \(t_p\) be the lawful ROW offset: its bank excludes fitting recipient \(p\); new-patient deployment uses all \(F\). Preprocessing includes fitting recipients, so nuisance cross-fitting is not asserted. Fix common ROW temperature and total tuning opportunities prospectively.

Set \(\sigma=\max(SD_F(y),10^{-6})\), the existing patient-equal fraction scale, \(r=(y-t)/\sigma\), and
\[
D=\operatorname{blockdiag}(I_{n_p}/(Pn_p)),\quad
C=\operatorname{blockdiag}(I_{n_p}-11^\top/n_p).
\]
Restrict available \(a_p\) to \(V_p\); full required \(S_p\) is valid and unchanged, so \(a_p^\top1=0\). Unavailable reports add no query block. Define
\[
\bar z=1^\top DZ,\quad\bar r=1^\top Dr,\quad X=Z-1\bar z,\quad r_c=r-1\bar r,
\quad \rho=\alpha\,\mathrm{tr}(X^\top DX)/d,\quad\alpha>0.
\]
If the trace is zero, set \(\theta=0,b=\bar r\) as the fixed minimum-norm intercept-only case; otherwise require \(\rho>0\). For \(H_C=D+\gamma DC,\ \gamma\ge0\),
\[
\theta_C=(X^\top H_CX+\rho I)^{-1}X^\top H_Cr_c,\quad
b_C=\bar r-\bar z\theta_C.
\]
This is patient-equal offset CGL, with **unpenalized intercept**. The zero-offset case is the conventional affine baseline. With equal patient sizes, multiplication by the total fitting-row count recovers the source trace-scaled penalty convention. The trace remains independent of component/query weights. Pooled global centering alone would reduce to a ridge-penalty rescaling; patient-block centering generally does not.

## The sole candidate: replace all-direction emphasis by report risk

Let \(A\) have one row per available fitting report, equal to \(a_p^\top\) in its patient block. Use
\[
H_Q=D+\lambda A^\top A/M,\quad\lambda\ge0,
\]
\[
(\widehat b,\widehat\theta)=\arg\min_{b,\theta}
(r-b1-Z\theta)^\top H_Q(r-b1-Z\theta)+\rho\|\theta\|^2.
\]
Because \(H_Q1=D1\), the same intercept elimination applies:
\[
\widehat\theta=(X^\top H_QX+\rho I)^{-1}X^\top H_Qr_c,\qquad
\widehat b=\bar r-\bar z\widehat\theta.
\]
Thus the native term preserves other field directions; the additional term is the **patient-equal measured report loss divided by the common \(5000^2\sigma^2\)**, without per-patient \(\|a_p\|^{-2}\). Positive \(\rho\) yields a unique convex solution. This changes fitting geometry, not features, supervision, field class or biological assumptions. Weighted least squares is established mathematics; the task change is a testable allocation of prediction error.

For a new image:
\[
g_*=t_*+\sigma[\bar r+(Z_*-\bar z)\widehat\theta],\quad
f_*=\operatorname{clip}(g_*,0,1),\quad
\widehat\beta_*=5000a_*^\top f_*.
\]
One native field is produced before query evaluation; alternative linear reports use that same \(f_*\). Deployment uses only image/pathology/depth/count-ID metadata and \(F\)-fitted objects, never target numeric RNA, validity values or a target expression mean. Physical fraction bounds are guaranteed by clipping; signed-report bounds are \(5000[\sum_{a<0}a,\sum_{a>0}a]\).

The objective optimizes **preclip** risk. A raw constant shift is annihilated by \(a^\top1=0\), but after clipping its derivative is \(\sum_{\text{unsaturated }i}a_i\), generally nonzero. This unresolved fit/deploy mismatch is retained and tested, not concealed.

## Canonical comparisons and identities

| Treatment | Exact distinction |
|---|---|
| Existing residual ridge | Same offset-affine class; all77 coefficients penalized; query blocks \(aa^\top/(M\|a\|^2)\). Matching penalties/intercepts is essential |
| Direct CGL | Extra block \(\gamma C_p/(Pn_p)\), rank \(n_p-1\); candidate extra block \(\lambda aa^\top/M\), rank1 on fixed \(S\) |
| Report-only | Removing D removes query-null supervision; intercept is unidentified by A and needs the same fitting-only mean convention/prior rights |
| Support-centered loss | \(C_S=I-11^\top/|S|\) fits every within-S direction; one gradient fits only \(\mathrm{span}(a)\). No S substitution is proposed |
| Centered targets | \(\|g-Cr\|^2=\|Pg\|^2+\|C(g-r)\|^2\); centering targets alone is not centering residuals. Pure centered fitting drops mean supervision and needs an explicit deployment mean/penalty convention |
| Bounded coefficient field | Boxed Phi16 class is contained in clipped unrestricted Phi16; it is generally incomparable with this psi76 offset-affine class. Universal output bounds do not identify gradient risk |

Normalized and unnormalized query terms alias by a single weight mapping only when all available \(\|a_p\|^2\) are equal. Full CGL and rank-one query metrics agree on the entire centered space only in two-row blocks with matching scales/availability, or on restricted residual/design subspaces. Different metrics can still yield identical fitted coefficients on particular data. Raw estimator identity survives identical clipping; individual linear cancellation identities may not.

## Supportive, null and adverse reasoning

**Supportive analytic witness:** predetermined two-patient fields yield equal native quadratics \((\theta-\epsilon)^2,\theta^2\), query amplitudes/operator norms1 and2. Normalized-report/native fitting gives \(\theta=\epsilon/2\) at zero penalty. Candidate fitting gives
\[
\theta_\lambda=(1+\lambda)\epsilon/(2+5\lambda)\to\epsilon/5.
\]
The equal-report risk is \((\theta-\epsilon)^2+4\theta^2\), minimized at \(\epsilon/5\). Baselines can be placed strictly inside[0,1], avoiding clipping. This establishes risk-alignment potential in this restricted witness; report-only already achieves its optimum, so it proves no all-control advantage.

**Null:** exact shared fit, zero additional weight, or matching metric subspaces eliminates the distinction. Centering creates no missing image information.

**Adverse:** the same fitting observations can arise from noisy fields whose transferable coefficient is \(\epsilon/2\); reweighting moves away from it. Large operator norms can magnify unpredictable measurement noise. Few report patients, cross-fitted offset shift and saturation can worsen transfer. No CGL gradient-flow statement guarantees held-report improvement.

## Later falsification and whole-plan change

First an independent critic checks actual alias conditions and whether anything remains beyond direct CGL/unpenalized normalized-report ridge. Then, only if selected, root defines one new implementation/resource/card contract: same eight patients, roles, fixed gradient, C/H unavailable policy and common V; one invocation/no retry. Retain all13 existing opponents and add essential same-basis CGL, unpenalized normalized-report and report-only/native controls, collapsing only proven identities. Share offsets, features, native labels/priors, trace penalties, clipping and at most four joint configuration opportunities per fitted arm; no candidate search advantage. Save raw/deployed fields and same-configuration signed effects to separate allocation from clipping/tuning. New caps must be measured; no252-fit inheritance.

Advance only under the unchanged >=5/common-V, all-rival10%MSE/60%strict-win gate; complete failure stops this estimator/menu, numerical failure remains uncertainty. A pass is adaptive-source evidence requiring later independent patients. No filtering low signals, endpoint/menu/threshold rescue or causal attribution.

The route changes from state-preserving bounded expansion to matched conventional loss geometry -> finite real falsification -> broader evidence only after benefit. Final mainline/B/M2/server/public choices, calibration, confirmation, assay-cost benefit and full N3 remain unresolved. This record releases zero numerical work.

