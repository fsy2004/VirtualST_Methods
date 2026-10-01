# CS actual-feedback reconstruction: one justified closure

2026-10-01. Record **CS_TR_GLOBAL_CLOSE_001**, parent TR_SOFT_R1. **Decision: close the tested K4/global-capacity/residual learner and its finite menu.** Generate zero replacement learners here. This closes one estimator, preserves N3, and leaves root to count/select remaining revision records. The real card's conjunctive gate failed; a new capacity law, region weighting or variance loss has no identified corrective mechanism yet. Do not consume another scientific invocation by renaming such a perturbation.

## Contract and actual finite learner

For the published section feature catalogue, \(y_i=(CD3D_i+TRAC_i)/L_i\). The estimand is the measured semantic gradient
\[
\beta_p=5000a_p^\top y_p,\qquad
a_i=(u_i-\bar u_S)/\sum_{j\in S}(u_j-\bar u_S)^2
\]
on count-ID-present anchored tumor support \(S\), zero elsewhere; \(a^\top1=0,a^\top u=1\). Graph depth is normalized cardinal distance, without a physical-distance claim. C1's required invalid library row and H1's missing anchor geometry remain unavailable.

The field and coupling use **all native sites**, including sites outside \(S\). Target deployment uses embeddings, pathology/depth/support metadata and fitting-only objects; target numeric RNA is unavailable. In each outer fold, one patient tunes on six fitting patients, followed by seven-patient refit. A1 tunes on B1; others tune on A1. A fitting recipient's bank excludes that recipient; deployment banks use all fitting patients. PCA/basis preprocessing includes fitting recipients, so reference cross-fitting does not imply fully cross-fitted nuisances.

With K4 fitting-only image centers, patient-equal image assignment masses \(b\), and weighted valid-site atom response means \(r\),
\[
\mu_i=N^{-1},\ c_{ik}=\|\phi_i-z_k\|^2/10,\quad
\nu=\operatorname{softmax}(\log b-\mu^\top c),
\]
\[
\Pi^\star=\arg\min_{\Pi1=\mu}
\langle\Pi,c\rangle+\tau KL(\Pi\|\mu\nu^\top)+KL(\Pi^\top1\|\nu),\quad
t=\operatorname{diag}(\mu)^{-1}\Pi^\star r.
\]
The candidate trains only the 77 residual coefficients, not a cost/capacity head. Let \(e_p=(t_p+\sigma\psi_pw-y_p)/\sigma\):
\[
\widehat w=\arg\min_w |F|^{-1}\sum_p\operatorname{mean}_{V_p}e_p^2+
M^{-1}\sum_{\text{available }p}(a_p^\top e_p)^2/\|a_p\|^2+
\lambda\|w\|^2,\quad
\widehat\beta=5000a^\top\operatorname{clip}(t+\sigma\psi\widehat w,0,1).
\]
The basis already contains depth, anchor/tissue indicators, global image context and local-context interactions. Working count variance does not whiten this loss.

## Saved outcome, including improvements

| Rival | Candidate MSE | Rival MSE | Strict wins | Gate |
|---|---:|---:|---:|---|
| ROW | .309542337 | .230062253 | 4/6 | fail |
| learned bias | .309542337 | .230160646 | 4/6 | fail |
| reference context | .309542337 | .230062263 | 4/6 | fail |
| HARD | .309542337 | .313768877 | 2/6 | fail |
| direct report | .309542337 | .870585263 | 4/6 | pass |
| plain context | .309542337 | .526015005 | 5/6 | pass |
| ZERO | .309542337 | .836629045 | 3/6 | fail |

All seven comparisons required at least 10% mean improvement and four strict wins. Candidate-minus-ROW losses, with selected \((\tau,\lambda)\):

| Patient | Difference | SOFT | ROW |
|---|---:|---|---|
| A1 | +.000057111 | (2,.01) | (2,.01) |
| B1 | -.000777855 | (2,.01) | (2,.01) |
| D1 | -.000968259 | (.5,.01) | (.5,.01) |
| E1 | +.543379779 | (2,.01) | (.5,.01) |
| F1 | -.009626259 | (.5,.01) | (.5,.01) |
| G2 | -.055184013 | (2,.01) | (.5,.01) |

Thus four improvements coexist with worse mean loss. E1 outweighs improvements elsewhere; different E1/G2 selections prevent a pure coupling ablation. E1 truth -.144350 is predicted +.790637 by SOFT, +.430819 by ROW; direct/plain losses .013874/.125325 also remain visible. Near-equal ROW/reference-context outputs are empirical absorption, not exact estimator identity: added columns and ridge penalties change the estimator.

Saved diagnostics record 310/310 CONVERGED fits, 288 validated tuning predictions and 72 validated final predictions. Maximum ridge residual \(2.26054\,10^{-15}\); 36 bias fits satisfy projected residual \(8.12662\,10^{-7}\) or lower, without a global-optimum certificate. All seven reference field arms exceed their atom-response range before final clipping on every outer patient; candidate A1 clipping is .879310. These are implemented residual behavior and possible confounders, not numerical failure or a discovered biological state.

## What changes in the assumption ledger

**Diagnosed facts:** full-native uniform mass and global capacity differ from report support; E1 has 61 measured anchored tumor sites among 587 native sites, with unanchored tumor retained. Image-derived \(b,\nu\) are assignment priors, not measured molecular mass. Atom responses are weighted means, not pooled count/library fractions. The supervised objective mixes native error with operator-normalized report error, while selection/evaluation use patient report MSE. Few independent available fitting reports coexist with many correlated sites. Source convergence does not establish patient transfer.

**Unresolved explanations:** global mass interference, reference mismatch, representation limitation, residual regularization/clipping, loss-target mismatch and tuning variability. The current card does not identify their contributions. Adding depth duplicates existing input; changing \(\kappa\), dropping unanchored regions or whitening with estimated count variance alone does not establish a corrective assumption. Global context can legitimately predict a local gradient; support dependence by itself is not evidence of harm.

Retire the presumption that a biologically useful global conservation correction is established. Any successor must instead justify why its changed restriction predicts lower *independent-patient* report risk beyond ROW, bias and reference context. This is an evidence requirement, not a new empirical law.

## Analytic counterexample: mass outside the report can change its contrast

For two reference atoms \(r=(0,1)\), fixed \(\nu=(1/2,1/2)\), positive \(\tau,\kappa\), KKT gives
\[
W_{ik}\propto\nu_k\exp[-c_{ik}/\tau-(\kappa/\tau)\log(q_k/\nu_k)].
\]
Choose two report rows with base log odds \(-h,+h\), \(h>0\), and report weights \((-1,1)\). Symmetry gives global log-odds bias \(b=0\) and contrast \(\Delta(0)\), where
\[
\Delta(b)=s(h+b)-s(-h+b),\qquad s(x)=(1+e^{-x})^{-1}.
\]
Append an outside-report row favoring atom1. At \(b=0\), \(q_1>1/2\), so the self-consistent optimum has \(b=-(\kappa/\tau)\log(q_1/q_0)\ne0\). The even function \(\Delta\) has its strict maximum at zero; therefore the unchanged report rows acquire a smaller contrast. This proves absence of support invariance for pure global coupling. Actual \(\nu\), context, residuals and clipping also vary; the witness neither reproduces E1 nor proves candidate failure causality.

## Measurement uncertainty does not reverse the observed ranking

A1/E1/F1/G2 lie below the fixed working2SD boundary. Under unbiased held-patient noise \(\beta_{\rm obs}=\beta^\star+\epsilon\), conditional independence and correctly specified \(V=E\epsilon^2\),
\[
E[(\widehat\beta-\beta_{\rm obs})^2-V]=E[(\widehat\beta-\beta^\star)^2].
\]
Regardless of calibration, subtracting the **same** \(V_p\) from each model's saved loss leaves paired differences and wins unchanged. Relative 10% ratios need not be invariant; no retrospective corrected gate is authorized. ROW's lower mean loss persists. Capture bias, feature-catalogue differences and spatial dependence remain outside this working calculation. No deletion or latent biological conclusion follows.

## One closure and the next finite decision

Accept the saved-output audit first; this advisory parses journals but does not independently reconstruct fields, count arithmetic or all89 raw locks. Preserve the card's STOP_ABSORBED_ADAPTIVE and all patient/configuration signs.

For a root-selected successor justified independently of E1, the next decisive comparison is **one prospective eight-patient development card**, one invocation/zero retry, unchanged measured gradient and unavailable policy, four configurations per fitted arm with tau aliases retained, and all seven current rivals. Equal fitting-only information and a new measured resource/call cap precede outcomes; do not inherit this card's 310-fit count. Require the same common-valid set \(V\ge5\), 10%/60% conjunctive gate, plus a prespecified same-configuration mechanism comparison. A plausible changed-assumption witness and bounded algorithm must exist before this card; none is supplied by this closure. If they do not exist, retain the closure rather than fit a rescue.

This moves the route from presumed conservation benefit to identified predictive restriction -> finite real falsification -> only then broader development. S6 efficacy, S7 calibration/confirmation, physical assay-cost benefit and manuscript claims remain unestablished; E-H are seen adaptive data. Final mainline/B/M2/server/public decisions remain with the user.

## Provenance and limits

Full mandate and PLAN4.56 were reread after compaction; latest D120 overrides retained D119 running snapshots. HEAD at read: 630a9bd8bfdff7163a49160f6b14144be0a93e97. Read card, protocol, final source-review MD, saved summary/losses/measurement and every selection/fit record; source-depth details and all exact input hashes are in the paired JSON. Fact-only internal extraction read the frozen learner/adapter/protocol without outcomes or proposals. No AI sibling proposal, new paper claim, fit, solve, RNA parsing, NPZ decoding, source/core edit, new card or cross-chat message occurred.

Card SHA256: ecb148f4c98f9dbdf1cea371c61ce77e6cfd8514a24d57b6008a00e374decc90.
Summary SHA256: c4d6f1b19c41dafb9e4f7233351cea93ff81ba9106ecc3c56c55d46065e82a67.

