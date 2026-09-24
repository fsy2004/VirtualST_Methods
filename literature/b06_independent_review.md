# B06 independent theory and implementation review

**2026-09-19; reviewer:** independent competition/counterexample agent. Inputs were D020, the full original `USER_RESEARCH_PROMPT`, the current PLAN, both `mechanism_b06` documents, and corresponding source. This round added no network access, ran no real data, and did not modify the method author's source. The conclusions concern computations and conditional propositions, not evidence that a real defect, efficacy, or novelty has been established.

## Review disposition and issue requiring repair

- N3's fixed-atom error-set budget yields a patient-level tail-FDP bound even after selection, subject to the conditions and strict inequality below. No algebraic blocker was found for the oracle. This is neither an RNA confidence interval nor a PAC guarantee conditional on the realized calibration set.
- N1's exact conditional four-cell likelihood, double-difference compatibility, equal-patient normalization, and gradient protection matched the inspected implementation. These ingredients have clear direct precedents. A substantive contribution still needs comparison with the same-network standard conditional model, an ordinary split-head model, and the cheap NB-compatible mean-moment alternative below.
- **P1, reproduced and independently checked after repair:** N3 `_ids` formerly accepted a string and counted its characters as patients, and accepted known unknown-ID placeholders. `calibrate_semantic_budget([0]*9, 'ABCDEFGHI', Fraction(1,10),` with all three declarations true formerly returned `n_patients=9,q=0`; `['N/A']`, `['UNK']`, `['unresolved']`, and `['not_audited']` also passed. The author changed the interface to require an explicit list/tuple and use the project's unknown-value rule. At 06:57 UTC, the reviewer reran all five invalid examples and saw rejection; nine valid patient IDs still gave `q=0`. The original bug could turn one ID into nine patients. Its negative record must remain; it was not merely a display issue.
- Disconnected N1 comparison graphs create additional gauge freedoms, an implementation-scope issue no GPU increase can solve. Returned source status now states `connected_spatial_and_gene_design_required` and `connectivity_audited_here=False`, releasing only relationships for disconnected designs. The execution entry must still bind design audit to any point-expression release.

## N3: proof for simultaneous post-selection control

For one patient, fix a finite candidate domain `U`, one prespecified reference/program, positive margins and scales, equal-area atoms, and fixed directions. Let the true error set be `E={i:d_i Delta_i<=tau}` and define

`I(E)=min_t[t^2/sR^2 + sum_(i in E) [m_i-d_i t]_+^2/s_i^2]`.

If `E1 ⊆ E2`, the cost at any fixed `t` does not decrease, hence `I(E1)<=I(E2)`. For any candidate report `S`, let `k=floor(eta*|S|)+1`. Finiteness permits interchange of minima:

`J_k(S)=min_(A subset S, |A|=k) I(A)`.

This is the oracle that chooses the `k` least costly hinge terms at each `t`. If `I(E)<=q` and `S` contains at least `k` errors, choose `A ⊆ E ∩ S` of size `k`. Then `J_k(S)<=I(A)<=I(E)<=q`. Consequently, **`J_k(S)>q`** excludes this error configuration and establishes `FDP(S)<=eta`. The argument holds simultaneously for every `S` in `U`, permitting selection using `X` and `q` without another Bonferroni correction over those reports. Equality cannot certify.

The current selector certifies disjoint regions separately and reports their union. Each certified region satisfies `FDP<=eta` on the same event `I(E)<=q`, so the union's FDP is their size-weighted average and also ≤`eta`; no independence of regional errors is needed. Region-by-region certification may be more conservative than directly certifying the union, and the implementation does not claim optimal retained area.

Assume independent fitting, fixed score/candidate rules, and exchangeability of `K` calibration patients with a new patient. Set `q` to the `ceil((K+1)(1-alpha))` order statistic, or infinity if out of range. Standard split-conformal ordering gives `P(I(E_new)<=q)>=1-alpha`, so `P(FDP(S_new)>eta)<=alpha`. Probability covers calibration sampling and the new patient; it is not a conditional guarantee for every realized calibration set. Also `E[FDP]<=eta+(1-eta)*alpha`, **not** generally ≤`eta`.

Atoms within a patient need not be exchangeable or independent, and probit/Gaussian geometry need not be the true generating law; geometry mismatch reduces utility. The same patient-episode generation rule must be fixed. One cannot calibrate an episode, try multiple programs/references/difficult regions, select the most attractive, and keep the same patient guarantee. Multiple output episodes per patient require redefining the score for the entire deployed patient output or explicitly controlling them jointly.

Bind `alpha`, `eta`, `tau`, domain choice, program, reference, score family, geometry-fit version, and calibration patients in the actual run manifest. Boolean declarations and a dataclass represent conditions; they do not verify data lineage. If too few patients yield `q=inf`, release nothing; spots, multiple slides, or repeated seeds cannot increase `K`. Equal-area atoms and at most 24 atoms describe this oracle's implementation range, not whole-slide reporting capacity.

## N3: containment versus a full-residual score

At fixed geometry, write the true contrast residual as `e_i=Delta_i-Deltahat_i`. A direct full-residual score is

`R(e)=min_t[t^2/sR^2+sum_(all i)(e_i+t)^2/s_i^2]`.

For `i` in the true error set, `d_i e_i<=-m_i`. At fixed `t`, `epsilon_i=e_i+t` obeys `d_i epsilon_i<=d_i t-m_i`; the minimum squared cost in that half-space is `[m_i-d_i t]_+^2`. Thus the full-residual cost at each `t` is at least the error-set cost, giving **`I(E)<=R(e)`**.

On the same calibration patients, candidate domain, geometry, and order-statistic rule, `q_semantic<=q_residual`. If both use the same `J` oracle, reports certified by the full-residual procedure form a subset of those certifiable by the semantic procedure. This fixed-geometry feasible-family containment does not need a true Gaussian law.

It does not guarantee that an arbitrary greedy selection order retains more area: a lower `q` could admit an early small overlapping candidate and exclude a later large one. Refit geometry also breaks a mechanical comparison; if `K` is too small and both thresholds are infinite, neither yields nonempty utility. The result is a direct projection/monotonicity argument, not a standalone original theorem or empirical advantage.

## N3: inexpensive semantic comparators that must remain

For one atom set `v_i=m_i^2/(s_i^2+sR^2)`. Two monotone set scores need no error independence:

1. `I_max(E)=max_(i in E) v_i`, zero for the empty set; its `k`-error oracle is the `k`th smallest `v` in `S`.
2. `I_sum(E)=sum_(i in E) v_i`; its oracle sums the `k` smallest values in `S`.

With their own patient-level calibration, the simultaneous tail-FDP proof applies. The author added `semantic_marginal_score`, `marginal_flip_energy`, and score-family dispatch. Compare shared-reference joint geometry against max/sum under the same mean, atom domain, training patients, and tuning opportunity to separate any joint-geometry gain from the general gain of penalizing semantic errors without penalizing large but still-correct residuals. If a simple score works as well, narrow the shared-reference contribution while retaining the N3 question.

A matched LTT comparator may use the patient indicator `1(FDP>eta)`. Its older `E[FDP]` guarantee targets a different object from the new tail guarantee and cannot be called inferior on the same endpoint. Mean heads and STFlow/full-residual heads must fit on separate training material; calibration error masks cannot flow back into score learning.

## N1: identifiable object and cost of protection

For an independent-Poisson four-cell table conditioned on row and column margins, the classical noncentral hypergeometric family has the upper-left cell as sufficient statistic and double log-contrast as parameter. NLL gradient is conditional expected minus observed cell; curvature is conditional variance. A sum over overlapping quartets is a composite likelihood, not a way to make quartets independent evidence units.

The shared-field design is `D(H)=B_s H B_g^T`. With connected spatial and gene graphs, its rank is `(n-1)(G-1)` and its kernel contains row plus column terms. With component counts `c_s,c_g`, rank becomes `(n-c_s)(G-c_g)` and additional invisible freedoms arise. Example: two disconnected blocks with two spots each and two genes; each spot in block one has mean `(1,1)`, each in block two `(2,1)`. All within-block double contrasts are zero, so `H=0` fits relationships, but row terms plus one whole-slide column term cannot recover the blocks' distinct gene ratios. Either release only within-block relationships or design and prove a component-aware gauge; connecting across tissue gaps just to manufacture identifiability is invalid.

`logmean=stopgrad(H_tilde)+row+column` preserves every double contrast exactly. Thus point-expression loss cannot repair an interaction error in the relationship field, and the field also loses that source of absolute-count supervision. Protection is a testable tradeoff, not a free gain. Strong direct comparators include a standard conditional network with the same encoder, parameters, and quartet design plus an ordinary separate level head; a jointly trainable model; simple centered/CLR; and conditional multinomial. Gains due only to capacity or training differences do not establish the protected mechanism.

A declaration of complete input support does not establish actual completeness. Double centering arbitrary minibatches changes the gauge. Detaching fixed image features/context blocks hidden encoder gradients, but the outside fit loop still has to operate on a complete source-section support and register patients/slides.

## N1: a cheap mean-moment comparator without a Poisson conditional law

The lead agent proposed a direct comparator using `A=Y_ig Y_jk`, `B=Y_ik Y_jg` and quasi-loss `l(delta)=A exp(-delta/2)+B exp(delta/2)`. Conditional on `X`, if `a=E[A|X]` and `b=E[B|X]` are positive and finite, expected loss is strictly convex with unique optimum `delta*=log(a/b)`. If the covariance within each cross-cell pair is zero, `a,b` equal products of means, so the optimum is the mean double log-contrast; independent NB also meets this condition. A mismatch of Poisson conditional law alone cannot justify a new mechanism without this simple moment comparison.

Boundaries and counterexamples:

- With nonzero cross covariances the target becomes `log((mu_ig mu_jk+cov_A)/(mu_ik mu_jg+cov_B))`, not the mean contrast.
- If one of `a,b` is zero, the optimum is at an infinite boundary; if both are zero, there is no information. Sparse, heavy-tailed finite-sample products and variance are efficacy issues to prespecify, not grounds to remove zero-information patients.
- Row/column levels multiply both `a,b`. The ideal pointwise optimum in `X` is invariant, but weighting across `X` changes the best shared model under misspecification. This is not nuisance removal in the conditional-likelihood sense.
- **Normalizing by the RNA-derived random `A+B` does not preserve the target by default.** Let `A` always be 1 and `B` be 0 or 3 with equal probability (three quartet cells fixed at 1, the fourth 0/3, with zero cross covariances). The original optimum is `log(2/3)`. After normalization, `E[A/(A+B)]=5/8` and `E[B/(A+B)]=3/8`, giving `log(5/3)`, a reversed direction. RNA-adaptive weights need their own proof; fixed image weights do not change the pointwise conditional target.

This was an analytic direct alternative; its special name/priority was not searched and originality is not claimed. The lead agent transparently implemented it as the small `src/n1_product_moment.py` comparator, without creating a new research branch. If the conditional mechanism beats only a misspecified Poisson baseline but not this comparator, narrow its contribution.

**Endpoint risk in the unified specification (document gap addressed after independent review).** Under non-Poisson observations, held-out Fisher conditional NLL and the mean double-log contrast target different estimands. For independent geometric NB counts with mean matrix `[[1,2],[3,6]]`, the mean contrast is zero; conditioned on all four margins equaling 1, true conditional odds are `6/7` and the Fisher NLL optimum is `log(6/7)`. It would penalize the moment parameter 0 even though that parameter is right for the mean target. The audited statistics section of `protocols/method_spec_v0.2.md` now distinguishes these objects, keeps this counterexample, requires R0 to choose an estimand based on scientific use and measurement, and freezes the endpoint before R1. It forbids outcome-based selection and treating noisy-count log ratios as truth. The matched matrix now explicitly includes product-moment and N3 marginal max/sum. The revised wording does not establish a real primary endpoint, its measurement basis, or real validation.

## Targeted verification actually run

On 2026-09-19 UTC, existing local Python/PyTorch was used with `python -B`; there was no scientific training and the entire test suite was not rerun.

- The ID error was reproduced and the fix independently accepted: five rejection cases and one valid path passed as specified above. Other identity declarations still do not substitute for accession/source auditing.
- With seed 611, ten new four-atom rational geometries and each `k=1..4` yielded 40 exact-oracle comparisons matching small subset/active-set exhaustive references. The reference solver came from an already inspected test module; these independently chosen fixtures are not a second production implementation.
- For four atoms with directions `++--`, two disjoint report segments, `eta=1/2`, and `q=3/4`, all 16 error masks were enumerated. Shared-reference, max, and sum budgets respectively admitted 3/4/3 masks, and every released union had `FDP<=eta`. This is a finite behavior fixture, not a replacement for the general proof.
- Seven targeted tests passed in 3.056 s: N1 two-table gradient, isolation of point/relation/encoder gradients, patient equality and retention of zero-information cases, complete support/no-RNA inference interface; N3 strict boundary/infinite budget and matched max/sum oracle.
- After the lead agent added the product-moment comparator, the reviewer read its source and four tests, then ran `python -B -m unittest discover -s tests -p test_n1_product_moment.py -v`: four passed in 0.905 s. An initial `tests.test_n1_product_moment` module invocation failed because `tests` is not an importable package; switching to discover resolved the invocation issue, not an implementation defect. Counts and gradients matched the derivation with no new major mathematical blocker.

The conditional derivation, runnable prototype, and falsification design were ready for the next layer. Patient exchangeability, data independence, scale matching, episode utility, available information, nonempty reports, generalization, and substantive originality were **not** certified. A first real falsification should match the simplest adequate alternative.
