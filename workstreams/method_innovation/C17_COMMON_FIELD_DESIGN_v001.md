# C17: separate section level and spatial moment energy

2026-09-27. **DESIGN ONLY; no implementation or experiment release.** One proposed estimator, `C17_SPLIT_ENERGY`, for root assessment under PLAN4.31/D093. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. This document and its JSON are the designer's entire write scope. All C15/C16 attempts remain closed.

## 1. Hypothesis, evidence and cheap explanation

C16-R4 completed its numerical checks and the full comparison, then failed its descriptive gate. Saved candidate C/G/H losses are 0.420276327689/0.155233658210/0.313178694262; FULL_NATIVE has C0.392405497888 and MOMENT_NO_CONDUCTANCE has H0.243463201565. The candidate's magnitude loss0.583917904530 exceeds FULL_NATIVE0.529392687968; its contrast loss is lower. No-conductance selected lambda0.1, versus1 for the other new arms. These adaptive observations suggest a tradeoff; they do not identify its cause. The nuisance's fixed ridge1 agrees with the saved FULL_NATIVE final choice.

Two exact algebraic facts motivate a changed estimator. First, all present H matrices and contrast/gradient vectors annihilate a spatial constant. Second, for C16's `M=bb'+Omega`, `Omega>=0`,

`||M||_F^2 = ||b||^4 + 2 b' Omega b + ||Omega||_F^2`.

Thus its penalty necessarily adds quartic mean shrinkage. A coordinate change alone cannot remove this penalty or create information. C16 already contains global level information in its uncentered `mu` and `nu-mu` columns; it did not omit level. Untying the coefficients of section averages from centered versions enlarges its mean class. **That enlargement is also an ordinary affine field blend.** The proposed distinction is joint query learning of a common spatial second moment, regularized by native field energy around the strong native predictor, with level outside the spatial PSD block. The unrestricted cheap blend and a tied-coefficient trace control below can absorb these explanations.

Prediction to test: retaining useful native level information while changing spatial structure and its second moment can lower C magnitude error without losing G, and improve H beyond the actual no-conductance result. Neither centering nor PSD guarantees any of those improvements. If the cheap blend or penalty-only control matches the candidate, abandon the stronger interpretation rather than rename the same gain. This is a regularized-estimator adaptation, not a new theorem or demonstrated innovation.

## 2. Information, roles and dimensionless basis

Keep the exact C16 packet: four fit/tune patients `BC24223, BC24044, BC23508, BC23450`; five already-adaptive evaluation patients `BC23270, BC23944, BC23895, BC23377, BC23903`; 26 sections, eight genes and inherited `s_g>0`, all native spots, normalization, quadrant masks, 13 questions, physical support and cost. There is no new RNA, feature encoder or gene selection. `mu` is the original frozen predictor; `nu_T` is the same FULL_NATIVE residual ridge with fixed lambda1, fitted anew on each three-patient inner role T and on the final four-patient role. All new controls receive the identical predictions. In-sample stacked nuisance features remain a declared limitation, equally shared; they are not honest out-of-fold residuals.

For section j/gene g, omit subscripts below. Form the four raw columns

`D=[mu/s, (P_sp mu-mu)/s, (P_he mu-P_sp mu)/s, (nu_T-mu)/s]`.

Use the existing fit-only spatial/image operators and bandwidth. Standardize each D column by its fitting-role global equal-patient/section/spot mean and population SD. If SD<=1e-12, use scale1 and retain `D-fit_mean` at fit AND deployment. Do not erase deployment deviations in a fit-constant column. This declared convention applies to every new arm; old frozen arms are unchanged. Call the result Z (n by4), and define using only the section's legal X/support

`L=[1, mean_spots(Z)]` (1 by5), `V=Z-1 mean_spots(Z)` (n by4).

Using equal-patient/equal-section weights `w_j`, compute on T only

`R=sum_j w_j L_j' L_j`, `Q=sum_j w_j V_j' V_j/n_j`;

`R_e=R+epsilon I_5`, `Q_e=Q+epsilon I_4`, **epsilon=1e-6 fixed**.

Retain every column, including exact/near-null modes: no whitening inverse, rank cutoff, projection, clipping or deployment-dependent refit. Save scalers, R/Q, their eigenvalue diagnostics and epsilon. The positive diagonal terms give a small explicit coordinate-dependent coercive penalty; native-energy terms are the principal geometry. Do not claim exact basis invariance with this stabilizer. Fit-null modes can vary at deployment, but absent training information cannot justify learning their behavior. A tiny stabilizer is not evidence of robustness to that shift.

## 3. One common object, all readouts

Per gene learn `alpha in R^5`, `b in R^4`, symmetric `M in R^(4x4)`, and `tau>=0`, with

`K=[[1,b'];[b,M]] >=0`, `Omega=M-bb' >=0`.

On each section define one real-valued field surrogate by

`Y*=nu_T+s[1(L alpha)+V u+e]`,

`E u=b, Cov(u)=Omega, E e=0, Cov(e)=tau I, Cov(u,e)=0`.

A Gaussian choice witnesses existence; no Gaussian likelihood, count-valid support or conditional-law identification is claimed. Its common mean/covariance are

`m=nu_T+s[1(L alpha)+Vb]`, `Sigma=s^2[V Omega V'+tau I]`.

Use independent gene blocks. The method has 20 free scalars/gene (5+4+10+1), 160 total, plus the common nuisances. A section-level random offset is unnecessary for these point readouts and is not estimated; uncertainty in it is not asserted absent biologically.

For a registered linear operator a, return `a'm`. For H with normalized quadrant weights w and `A=diag(w)-ww'`, return

`h=nu' A nu + 2s(V' A nu)'b + s^2 tr(V' A V M) + s^2 tau tr(A)`.

`A1=0`, so alpha cancels exactly. `tr(A)=1-1/n_region` for equal weights. Compute native-vector and 4-by4 products, never dense n-by-n matrices. Equivalently,

`h=m'Am+s^2 tr(V' A V Omega)+s^2 tau tr(A) >= m'Am`.

This unavoidable lower bound means a too-variable mean cannot be repaired by subtracting covariance. Save the mean, structured and nugget H contributions. Every C/G/H prediction derives from this one object, with no family-selected output model. A constant level update alone leaves contrasts/G/H unchanged, but joint refitting can also change b and M. A general quadratic operator with `A1!=0` is computable from the object, but is outside this convex training specification.

When `alpha[1:]=b`, the correction is `s[alpha0+Zb]`, the old unsplit affine mean span. Translating the anchor from mu to nu does not enlarge that span because `nu-mu` is already a raw column; it changes the shrinkage target. Untying alpha adds four mean degrees of freedom and allows section-average information to have different coefficients from spatial deviations. It does not establish that nonlinear image biology has been recovered.

## 4. Joint loss, energy penalty and bounded tuning

Use the unchanged patient/section/family/gene/question hierarchy and normalized MAE: C scale s, G scale s/d_q, H scale s^2; family counts (7,2,4). Let `L_T` be that equal-C/G/H loss. Minimize jointly

`L_T + (lambda/8) sum_g [alpha_g' R_e,g alpha_g + tr(Q_e,g M_g) + tau_g]`

subject to K>=0 and tau>=0. All readouts are affine in the fitted variables, so this is a convex epigraph/PSD problem. The penalty has no M-Frobenius term. Its principal part is exactly the fitting-role average dimensionless native squared residual energy of Y* around nu:

`alpha'R alpha + tr(QM)+tau = E_T,E* ||Y*-nu||^2/(n s^2)`.

Centering makes the level/shape cross term zero section by section. Also `tr(Q_e M)=b'Q_e b+tr(Q_e Omega)`: spatial mean shrinkage is quadratic, and extra covariance is priced by field energy. Linear trace regularization is standard; this task-specific application is the hypothesis. PSD still couples mean and second moment through feasibility; the method does not claim to remove that physical constraint.

No unique covariance or unique coefficient optimum is asserted. Coercivity bounds solutions, but unobserved covariance directions may share an optimum. The frozen deterministic solver and saved raw coefficients define the finite estimator; no best-deployment solution or extra optimization tie-break may be chosen. Numerical certificates validate a returned solution, not out-of-sample identifiability.

Select one common lambda from `{0.01,0.1,1}` by four-patient LOPO equal-C/G/H normalized MAE; ties within1e-10 prefer larger lambda. Refit once on all four. Each inner role independently fits its nuisance, bandwidth, scalers and R/Q. No additional level/covariance ratio or epsilon grid. New controls have the same three-lambda opportunity. The use of common lambda is a declared energy price, not evidence that its components transfer equally well. Write every role/choice/final object before fresh evaluation counts or saved reference rows are decoded.

## 5. Minimum fair controls

Retain all **14 saved scientific arms**: the ten C15 arms and all four C16-R4 arms, including both failed candidates. Thus the old C16 candidate itself is now the strongest saved G reference (0.155233658210), and no-conductance remains the H reference. Do not promote an ablation to candidate or drop DIRECT_FUNCTIONAL/FULL_NATIVE.

Fit four new genuine controls on the same lawful information:

| Control | Exact change and purpose |
|---|---|
| `SPLIT_FIELD_BLEND_NUGGET` | Same full mean class `nu+s[1 L alpha+Vb]`, with unrestricted signed coefficients, not a weak convex-only blend. Fit alpha,b by equal-C/G MAE plus `lambda(alpha'R_e alpha+b'Q_e b)`. Then, with that training-role mean fixed, fit tau>=0 by normalized H MAE plus `lambda tau`, predicting H(m)+s^2 tau tr(A). Select its shared lambda on all C/G/H LOPO errors. This is the strongest cheap affine level/shape blend with scalar variance completion. |
| `TIED_LEVEL_SHAPE_TRACE` | Exact candidate objective, PSD block and penalty with `alpha[1:]=b`. This keeps the old affine mean span while allowing the new anchor and energy/trace regularization. A matching gain here absorbs the claim that independent level/shape coefficients were necessary. |
| `SPLIT_ENERGY_FROBENIUS` | Same candidate basis, anchor, variables and joint loss; replace its penalty by `alpha'R_e alpha+b'Q_e b+tr(Q_e M Q_e M)+tau^2`. The matrix term equals `||Q_e^(1/2) M Q_e^(1/2)||_F^2` and introduces `(b'Q_e b)^2` when Omega=0. This holds field scaling fixed while testing the proposed penalty geometry/degree. |
| `DIRECT_SPLIT_MAE` | Separate family regressions containing every new readout, with no common PSD constraint. Linear feature row `[1,a'nu/a_qg,s(a'1)L/a_qg,s a'V/a_qg]` (11 entries). H row `[1,H(nu)/s^2,2V'A nu/s, c_kl(V'AV)_kl for k<=l,tr(A)]` (17 entries; c=1 diagonal,2 off-diagonal). Predict the base readout plus a_qg times the regression, with fit-only weighted family/gene scaling (constant SD ->scale1, retain deviations), coefficient ridge lambda, all coefficients penalized, and the same shared-lambda LOPO score. Preserve negative H. |

Here a_qg denotes the scalar normalization, distinct from vector a. Each direct family/gene regression uses patient/section/question-weighted MAE plus `lambda||beta||^2`; equivalently its combined objective is `L_T+lambda/(3*8) sum_F,g ||beta_Fg||^2`. The split direct control prevents new field features being withheld from a strong direct opponent. Its three family blocks can be solved in one per-gene convex problem. The blend uses two per-gene stages. Candidate H participates in its mean fit, whereas the blend's H cannot change its mean; their C/G are not algebraic identities. If they happen to tie, the strict gate fails. A mean-first candidate with a separately fitted covariance and an exactly shared-mean nugget control was considered but is **not selected**: demanding strict C/G superiority to that genuine control would be mathematically impossible. No comparator exemption or revised gate is used here.

## 6. Smallest finite falsification and abandonment

Propose one separate card: five new fitted arms above, fourteen immutable references, 19 scored arms and 18 genuine controls. With four inner roles times three lambdas plus one final fit, each single-stage arm needs13*8=104 gene solves; the blend needs208. **Maximum624 scientific gene solves, five shared nuisances, one tiny actual solver fixture, one compound invocation, zero retries.** No alternative estimator, extra fit or uncharged diagnostic is unlocked. Suggested prospective subcap250 whole-process CPU seconds/450 external wall seconds/1GiB/48MiB new outputs/one thread, within the live global balance; root must select and freeze the card before any invocation.

Reuse settled source/role/reference contracts. Ten bounded literal categories should cover: role/scaler exclusion; constant annihilation; PSD covariance identity and H lower bound; native/readout identity; tied-span identity; native-energy/trace and Frobenius identities including near-null columns; changed canonical-to-original objective mapping; truth/reference/evaluation boundary; control/tuning contracts; and one tiny d=2 backend solve with independently known optimum. The tiny problem minimizes `|b1|+|b2|+alpha^2+tr(M)+tau`, with K>=0, M-I>=0 in PSD order and tau>=0: optimum b=0,alpha=0,M=I,tau=0,objective2. Other acceptance branches use fabricated certificates, not more solver calls. These are implementation checks, not scientific evidence.

Retain R4's prospectively specified uniform finite-accuracy policy, settings and independent1e-7 feasibility/residual/gap/original-objective checks, including exact upper-triangle representation. The changed objective needs its own mapping check; settled solver defects need no renewed investigation. No clipping, fallback, status relaxation or precision search. Save full/approx statuses by arm; small observed ranks are not rigorous optimizer comparisons.

After all fits are checkpointed, verify exact saved reference identities/truth/scales/cost before scoring. **Strictly lower patient-mean normalized MAE than all18 genuine controls separately in each C/G/H** gives only `DESCRIPTIVE_SIGNAL_ONLY`; ties or any failed family give `FAIL_DESCRIPTIVE`. Preserve the existing invalidity, missing-truth and computational-uncertainty stop categories. There is no gate change and C16 remains failed. Record patient-paired effects, C magnitude/contrast, H components, training/LOPO scores, choices, raw coefficients, status and resources. No significance or causal mechanism claim from five adaptive patients.

Abandon this finite estimator on failure, before another grid, fold or feature expansion. If only H improves it still fails. If the affine blend absorbs the benefit, no useful structured-object advantage has been shown; if tied trace absorbs it, the level/shape split is unnecessary; if Frobenius absorbs it, the penalty diagnosis is unsupported; if direct split wins, common-object coherence has no demonstrated predictive advantage. If H's mean lower bound conflicts with measured H, adding PSD covariance cannot fix it. Even a full descriptive pass needs fresh prospective evidence, independent calibration and untouched confirmation; ncal=0, q=infinity, zero calibrated claims and the unmet original N3/real-S5 gates remain.

## Provenance and scope of this design

Read-only recovery covered AGENTS, full mandate and PLAN4.30 then full updated PLAN4.31, STATE, D034/D084-D093, C17 assignment, C16 design/cards, relevant R4 source, and saved summary/checkpoint metadata. The JSON binds the current recovery and evidence hashes. Root retains exclusive core/Git authority. No native arrays, evaluation function rows, optimizer, numerical imports, new data, source implementation or experiment were opened/run by this designer. Only standard common-moment algebra already documented in C16 is adapted here; no new external method or novelty search is asserted.
