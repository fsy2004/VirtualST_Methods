# CS post-query-risk reconstruction v001

2026-10-01, D129/PLAN4.65. **CS_PATIENT_CONDITIONAL_FIELD_001**, one parent-linked, unimplemented marginal-transfer residual field for independent criticism. Parent: CS_QR_AFFINE_001. This is a known-method task transfer; novelty, benefit and selection remain unknown.

## Feedback and exposure

The parent stopped after31 converged fits/35 predictions/7 selections: V6 MSE .2440413104758248 versus ROW .230062252932589 and fixed gate .2070560276393301; four wins satisfy only the win condition. All selected alpha=.01/q=1;15 alias flags were false. Five matched affine/seven BND treatments remain unrun. C1 is measurement-unavailable; H1 has no anchor and its fresh field was unprocessed/UNKNOWN. Saved raw/clipped diagnostics describe transformations, not an isolated failure cause. Close its menu and437 unused fits.

Entire mandate/PLAN4.65, AGENTS, STATE top/D129, contract, result JSON, prior CS/AI originals and critic were read. Prior R1/initial-family criticism and source receipts were reused. Current AI feedback original was not read; its existence and deferred lineage are known. This is exposed adaptive construction, not blindness. JSON retains exact prompt, hashes and reading depths. Root alone owns core/card/Git.

## Changed learned object and hypothesis

Learn a **patient-conditioned local coefficient function**, rather than one shared affine coefficient vector. Hypothesis: a patient's image distribution may indicate which local morphology-to-fraction relationship transfers. No current result establishes that defect. Full encoder columns and pooled context alone may explain any gain.

[Marginal transfer learning](https://jmlr.org/papers/volume22/17-679/17-679.pdf), sections3.1-3.2/5-5.2, uses an unlabeled dataset's feature distribution as a predictor input and a product kernel. We use a finite image-mean descriptor, a linear local kernel, a shared component, lawful ROW offsets and the fixed report metric. These are our task adaptations.

For fitting patients F, let J_p be all existing native image sites, independently of RNA validity, and V_p the existing valid native training rows. Use all frozen encoder columns e, without PCA or metric learning:
\[
\mu_j=P^{-1}\sum_p\operatorname{mean}_{J_p}e_{pij},\quad
s_j^2=P^{-1}\sum_p\operatorname{mean}_{J_p}(e_{pij}-\mu_j)^2,\quad
U_{pij}=(e_{pij}-\mu_j)/s_j .
\]
Drop exactly zero-scale columns by this shared F-only rule. Nonfinite inputs fail; no new encoder or feature selection. Let m_p=mean_{J_p}U_p. The local x concatenates U with the unchanged image-defined depth/compartment metadata, standardized by the same F-only image rule; exclude a constant. If no varying local columns remain, use the stated intercept-only case.

For P>=2 set h² to the mean unordered-pair squared distance between m_p; if all distances vanish, define k_P=1. Otherwise
\[
k_P(m,m')=\exp[-\|m-m'\|^2/(2h^2)],\qquad
K((m,x),(m',x'))=(x^\top x')[1+k_P(m,m')]/2.
\]
Thus h has no outcome-selected grid. P=1 also defines k_P=1. The kernel is positive semidefinite: a sum of linear and product kernels. The function can be written x'w(m); its context dependence is learned from fitting labels, without patient-ID lookup.

## Complete fit and deployment

Retain y=(CD3D+TRAC)/full-section published-catalog library, beta=5000a'y, complete fixed anchored support S, and a'1=0. Keep D=blockdiag(I/(P n_p)), M>=2 available fitting reports, A containing their fixed padded a', c_F=mean||a_p||², and
\[
H=D+A^\top A/(M c_F).
\]
Reports are dependent linear combinations of native labels. The fixed report multiplier is1; this is no extension of the closed q/alpha menu. Future regularization opportunities need a new common prospective contract.

Use unchanged fitting-only sigma=max(SD_F(y),10^{-6}) and ROW offsets t: recipient-excluding training banks, all-F deployment bank, fixed tau=.5. Image scaling includes fitting recipients; strict nuisance cross-fitting is not claimed. Let r=(y-t)/sigma, rbar=1'Dr. Center the kernel's feature map by its D-weighted fitting mean. Write K_c for its fitting Gram, T=tr(D K_c), and Kbar=K_c/T when T>0. All controls share this declared functional penalty convention.

Fit a free intercept and centered RKHS function:
\[
\min_{b,f\in\mathcal H_{\bar K}}
(r-b1-f_F)^\top H(r-b1-f_F)+\eta\|f\|_{\mathcal H_{\bar K}}^2,\quad\eta>0.
\]
Since H1=D1 and 1'Df_F=0, b=rbar. The canonical representer coefficients satisfy
\[
(\bar K+\eta H^{-1})c=r-rbar\,1.
\]
This system is positive definite even if Kbar is singular; the fitted function is unique. H inverse admits a rank-M Woodbury expression. T=0 fixes f=0/b=rbar; negative/nonfinite T fails.

For new z=(m_*,x_*), let k_c(z,z_i) center both arguments against the same fitting weighted feature mean:
\[
k_c=K(z,z_i)-\sum_lD_lK(z,z_l)-\sum_lD_lK(z_l,z_i)
+\sum_{lm}D_lD_mK(z_l,z_m).
\]
Return one field
\[
g_*=t_*+\sigma[\bar r+\sum_i c_i k_c(z_*,z_i)/T],\quad
f_*=\operatorname{clip}(g_*,0,1),\quad\hat\beta=5000a_*'f_*.
\]
T=0 omits the sum. Computing m_* uses the whole target image set: declared transductive image context, no parameter refit or target RNA/validity/mean. Queries never construct the field. Fit remains preclip; saturation can change report cancellation.

## Canonical identity and strong treatments

| Treatment | Relationship |
|---|---|
| ROW/current psi76 affine; full-column uniform ridge; direct affine CGL/native+report | Shared coefficients differ generally from w(m). More columns alone remain a confound; CGL changes loss, not this input-conditioned coefficient class |
| Deferred AI diagonal metric | Retains a common full-column affine span; this construction conditions coefficients on image context. No current AI feedback was consulted |
| BND/CE16 | Fixed partition/output restrictions differ; no universal class inclusion or risk order follows |
| Conventional marginal-transfer KRR with this kernel, offsets and loss | **Exact identity**, not a distinct rival or new algorithm claim. Native-only/source loss and same-kernel CGL are differing controls |
| R1/conditional DeepSets | Conditioned element decoding already covers this structural form when K_support=I. It adds no new support-integration principle; the finite kernel/prior, not set universality, defines this estimator |

If all m coincide, the kernel reduces exactly to centered, trace-normalized full-column ridge. Equal finite Gram matrices alone do not prove identical deployment functions. Essential equal-information treatments include full-column ROW/PLAIN/native/report/CGL, full interaction ridge on [x,x tensor m], and Gaussian KRR on concatenated [x,m] with the same maximal N coefficients. Share all image sets/context, labels, offsets, intercept/penalty units, clipping and tuning opportunities. Same-kernel native/CGL isolates loss; pooled linear kernels isolate conditioning. Capacity matching does not equalize priors.

## Contrary cases and finite next dependency

**Supportive analytic case:** query sites have identical local x across two patient contexts m=+/-v; elsewhere image markers distinguish their means. For an interior fraction field c0+epsilon sign(m)x, pooled affine coefficients cannot produce opposing slopes. Distinct Gaussian contexts can; bilinear interaction ridge or equally informed nonlinear KRR may also succeed. This establishes possible expressivity, not advantage over strong controls, ROW or real patients.

**Null/adverse:** identical means collapse to ridge; mean-preserving different image distributions collide. An unobserved molecular switch with identical complete H&E is unrecoverable. Stain/scanner context correlated with slopes only in F can reverse at deployment; many sites do not supply many patients. The source's agnostic model allows within-task dependence, but requires independent identically distributed tasks. Its stronger model adds within-task iid. Linear mean embeddings, linear local kernels, preclip squared loss, fitted preprocessing/offsets and few adaptive patients do not inherit its universal-consistency or risk guarantees.

Independent criticism precedes any selection. Retain all19 parent rivals and the matched full-information treatments; exact copies are correctness identities. Preserve A1→B1 tuning/others→A1, all8/V6/C-H unavailable/full-S policy and unchanged all-rival10%MSE/four-win gate. No low-signal filtering, endpoint or menu rescue.

A selected package needs new correctness/resource caps and one later real invocation/zero retries. With historical N<=3487, one dense float64 Gram is <=97,273,352bytes; fitting is O(N³), feature construction O(N²d). These are analytic ceilings, not measured feasibility. Full-column cache availability/dimension, complete-image joins and runtime remain unverified; failure to meet caps closes this form, without silently adding landmarks. No437-fit inheritance. Any pass remains adaptive and requires independent-source evaluation before user final mainline, calibration, physical cost or confirmation. This record releases zero code/numerical work.
