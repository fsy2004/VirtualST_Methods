# AI reconstruction from the real soft-reference result v001

2026-10-01. One considered learner, **DCROW**, after the closed M1_SOFT_REFERENCE_REAL_V1 card. **REASONED CLOSURE BEFORE IMPLEMENTATION:** do not select it for another card on current evidence. Root alone decides any revision charge; no child slot or run is released here. Sole core/card/Git owner: 01a0f525. Earlier eight deliverables remain byte-frozen.

## Evidence that changes the assumption

The saved card completed 310 unique fits with all recorded fits CONVERGED. Candidate MSE .3095423 exceeded ROW .2300623 and BIAS .2301606. It passed the individual PLAIN/DIRECT comparisons but failed the seven-rival conjunction. Versus ZERO, its mean gain was approximately 63%, with only 3/6 patient wins. C1/H1 remain unavailable; their valid native training rows remain usable.

| Patient | Observed beta | SOFT loss | SOFT minus ROW loss | SOFT minus ZERO loss |
|---|---:|---:|---:|---:|
| A1 | -.021675 | .000254 | +.000057 | -.000216 |
| B1 | -2.178103 | .718084 | -.000778 | -4.026048 |
| D1 | -.484088 | .000307 | -.000968 | -.234034 |
| E1 | -.144350 | .874200 | +.543380 | +.853363 |
| F1 | -.136407 | .051442 | -.009626 | +.032835 |
| G2 | +.037240 | .212967 | -.055184 | +.211581 |

E1/G2 predictions have the opposite sign to measured beta; F1 overshoots. Their working margins exceed observed magnitudes, so this is descriptive measured-report error, not established biological direction. Four of six gradients are below working 2SD; none are removed.

SOFT/HARD selected tau=2 on E1/G2; ROW/BIAS/REFERENCE_CONTEXT selected .5. All these selected ridge=.01. D1's SOFT options 0/2 tie exactly on tuner A1 after producing zero reports. Final SOFT clipping fractions range from 0 to .8793, and all six have preclip reference-range violations. These observations leave selection, pooled reference levels, representation, residual fitting and clipping as competing explanations. They do not isolate mass-coupling failure. Bias projected-gradient residual max 8.1266e-7 supports recorded stationarity, not global optimality. The subsequent independent audit accepts the frozen STOP record; its saved-array reconstruction is reviewer evidence, not work reproduced here.

Root's shared decomposition arrived before this original froze: E1 pure SOFT=-.035283 and same-packet ROW=-.035848, while the residual contributes +1.314262; clipping reduces 1.278978 to .790637. A1's residual contributes -1.457934, and clipping changes -1.474435 to -.037615. B1, D1, F1 and G2 also have residual-dominated selected slopes. This weakens the motivating case for changing reference levels alone. It does not prove the residual's causal failure mechanism: no same-configuration outer intervention was performed. The known centering proposal below is therefore retained as a concrete rejected construction, with no efficacy fit. The pre-feedback draft and exact update are preserved in JSON.

## Exactly one changed learner: donor-centered reference rows

**Changed assumption:** absolute reference levels pool transferable morphology-response information with donor-level expression offsets. DCROW treats the latter as nuisance when constructing atoms. Initial losses suggested examining this assumption; the later decomposition provides insufficient support for making it the next correction.

Retain fraction y=(CD3D+TRAC)/published-catalog library, K=4 image-only atoms, fitting-only six-PC features, cost c, b, nu, psi77, sigma, native masks and whole-patient bank exclusion. For each recipient p, its reference patients R exclude p. Let valid native count be n_r, image-only atom membership z_ri, and h_ri=1/(|R|n_r). Define

\[
m_r=n_r^{-1}\sum_i y_{ri},\quad
d_k=\frac{\sum_{r,i}h_{ri}{\bf1}(z_{ri}=k)(y_{ri}-m_r)}
{\sum_{r,i}h_{ri}{\bf1}(z_{ri}=k)},\quad
m_F=|F|^{-1}\sum_{r\in F}m_r.
\]

No empty-atom imputation or restart is permitted. Use the unchanged image-only nu and row rule, with **no global column constraint**:

\[
W_{pik}=\operatorname{softmax}_k(\log\nu_{pk}-c_{pik}/\tau),\quad
t_{pi}=m_F+\sum_kW_{pik}d_k,\quad
f_{pi}=\operatorname{clip}_{[0,1]}(t_{pi}+\sigma\psi_{pi}^{T}w).
\]

Fit w through the same strictly convex, all-coefficient ridge objective:

\[
J=\frac1{|F|}\sum_{p\in F}\operatorname{mean}_{i\in I_p}
[(t_{pi}+\sigma\psi_{pi}^{T}w-y_{pi})/\sigma]^2
+\frac1{M}\sum_{\text{available }p}
\frac{[a_p^{T}(t_p+\sigma\Psi_pw-y_p)]^2}{\sigma^2\|a_p\|^2}
+\lambda\|w\|^2.
\]

Training recipients exclude themselves only from banks; common nuisances remain F-only, not fully cross-fitted. Deployment receives H&E/declared metadata and frozen fitting objects, never target RNA. Signed d are reference deviations; they are not absolute fractions or cell states. Clipping supplies the fraction range and may change gradients.

This is more than a uniform shift: d_k equals the old atom response minus its conditional donor-mean average, which can differ across atoms when donor occupancy differs. An image-only atom can therefore lose a between-donor contrast. This algebra is elementary centering plus reference regression. Neither a new transport theorem nor literature novelty is established; only useful finite-estimator gain could justify further study.

## Prediction, hostile treatment and bounded comparison

Retain the fixed report beta=5000a'f, with the original tumor-relative native-depth operator and a'1=0. It measures a restricted marker-fraction gradient, without physical-distance or clinical claims. The prediction is lower full-V patient MSE through removing spurious reference-level contrasts; E1/G2 motivate the hypothesis but are not a selected subgroup or an advance criterion. A null or adverse result is plausible.

**Null:** if every fitting donor mean equals m, then d=r-m and m_F=m, so DCROW equals original ROW for identical fits/configurations, including clipping. If each donor is spatially constant, its centered bank is zero; only the pure reference component's raw contrast is necessarily zero. The residual head may reintroduce contrast.

**Adverse:** donor means may carry useful H&E-linked state; centering discards it. Missing reference states, capture/catalog differences and spatial pairing errors persist. Saturated residuals can overwhelm the centered bank, and single-patient tuning can remain unstable.

The strongest new equal-information rival is **CENTERED_REFERENCE_REGRESSION**:
\[
f^{CR}_p=\operatorname{clip}_{[0,1]}(m_F+\sigma H_p\theta),\quad
H_p=[\Psi_p,W_p,(W_pd)/\sigma].
\]
Fit it with the same J after replacing the raw prediction, the same all-coefficient penalty and menu. Its 82-column linear family contains DCROW's raw fields through a coefficient of one on the last channel; penalties differ. Absorption by this ordinary regression closes any substantive candidate-specific benefit claim. ROW, HARD, independent BIAS, REFERENCE_CONTEXT, DIRECT, PLAIN and ZERO remain primary rivals; parent SOFT is retained diagnostically.

If independent criticism supplies a substantive justification and root reverses this closure, the bounded template would be one new prospective **adaptive development** card on the same eight sections and frozen roles: A tunes B; others tune A; no tuner substitution. Four configurations tau=(.5,2), lambda=(.01,1), ordered identically. Nine fitted arms replace the old two mean diagnostics with DCROW/CR, giving 344 task fits, 360 nominal opportunities and at most 310 unique fits with explicit unchanged-role caching. These are a new declared budget, not a retry of the closed card. Resource caps require prospective root measurement/lock; no implementation or invocation is released here.

Keep unchanged data-defined V>=5, unavailable rows, and require strict lower MSE, >=10% mean reduction and >=ceil(.6|V|) strict wins against every original primary rival plus CR. Report all configurations' signed effects as diagnostics without choosing a favorable matched-tau result afterward. Missing numerics or cap exhaustion is UNCERTAIN; complete absorption stops this learner. No effect promise or statistical significance follows.

## Whole-plan and discovery-loop reconstruction

Close the tested capacity/residual menu and accept the bounded saved-output audit. Close DCROW's current implementation route: familiar centering plus an unsupported offset explanation is insufficient. Freeze AI/CS originals before cross-critique; root then compares changed assumptions and may select neither. Resolve centering identities with deterministic algebra, without another artificial efficacy bridge. A surviving construction must address the residual/deployment/transfer evidence with its own changed assumption. Only a justified survivor receives implementation, independently fixed hostile/equal-information controls and one real development card.

Require the critic to ask whether gain comes solely from familiar centering, baseline shrinkage or clipped selection. Preserve every earlier negative and all E-H adaptive exposure. No patient deletion, new threshold, wider menu, favorable tuner, seed extension or old-card rescue. Another failure returns to the mechanism and measurement dependency instead of generating cosmetic descendants.

S6 independent-source benefit, S7 calibration/physical-cost/untouched confirmation and S8 claims remain dependent on actual evidence and user-reserved decisions. Ncal0/qInfinity, no calibrated release, no real efficacy/general-superiority claim and full N3 unmet remain unchanged. This scope writes only this new pair, reads saved metadata, and performs no fits, transport, PCA, new RNA or Git mutation. Exact prompts, hashes, full signed patient comparisons, selected options and reading-depth limits are in the companion JSON.
