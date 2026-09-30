# Shared-context conservative multiscale count field

2026-10-01 Asia/Shanghai. Independent mechanism construction under current N3/M1; requested/accepted gpt-6.1-sol / ultra without fallback. Root alone owns core/Git/cards. This is one implementable candidate, not a selected mainline or demonstrated innovation. Old M1A/C17, the failed count-measurement card and the fixed-basis S4 result remain closed; ncal0/qInfinity persist.

**Proposed change:** replace a fixed low-rank linear field or empirical coefficient law with a shared H&E-conditioned, bounded nonlinear predictor over a patient-specific spatial hierarchy. Fine details preserve declared spatial averages, while fitting uses native sparse counts and shrinks deeper shared parameters. The possible finite-sample benefit is a different bias/variance allocation between measurable coarse regions and H&E-visible fine structure. Neither conservation nor a count loss alone establishes that benefit. A flexible tree/count/context treatment may absorb it.

## 1. Reason for reconstruction and estimand

The previous fixed21-column ridge field lost to a flexible same-information field even in its own constructed span and failed sharply on oscillatory truth. Adding that control's anchor or another lambda does not repair the mechanism. T1's empirical law inherits projection/count noise and finite-reference limits; linear reports reduce to its mean and quadratic reports to its moments. Those failures motivate a mean-field estimator whose representational resolution can grow to measured support, with a count observation model rather than a distribution-specific tail endpoint.

For one externally justified marker/program count C_pj within a declared measured panel library L_pj, use the conditional marginal model C_pj | L_pj, X_p ~ Binom(L_pj, pi_pj). The object learned is the H&E-predictable native marker fraction pi(X_p), not latent abundance, biological cell state, or a calibrated distribution. Inference sees H&E features, source-validated geometry and spatial mass only. L and C are fitting/evaluation observations. A scale s, if used, is fixed by the assay/report contract; all linear reports are s A_Q pi on the same native field. Fine support beyond the assay is not identified.

Native equal-site/physical mass m_j defines the spatial estimand. It never equals target L by convenience. Nominal pitch does not establish capture area; use equal-site mass when that is all that is justified. Patient-specific axes/support are not anatomical alignment between patients.

## 2. Hierarchy, learner, and deployment equations

Build a deterministic binary hierarchy using only lawful native geometry and spatial mass. Split the axis with greatest coordinate range at the unique-coordinate boundary nearest half the node mass; use a fixed lower-coordinate tie rule with numerical tolerance. Tied locations are never split by row index. H&E feature means and signed child differences form node context. At a depth cap, all native members of the terminal node receive one probability; a complete tree can reach distinct native spatial atoms.

Let v have left/right children with r_v=M_left/M_v. Define mu_v as the parent spatial mean and a shared context score t_v=theta_depth(v)^T h_v(X_p). Root mu_root=epsilon+(1-2epsilon) sigmoid(theta_root^T h_root), epsilon=1e-8. At each split,

\[
\mu_L=\mu_v+(1-r_v)\delta_v,\quad \mu_R=\mu_v-r_v\delta_v.
\]

Thus r_v mu_L+(1-r_v) mu_R=mu_v exactly. To keep all values in [epsilon,1-epsilon], the detail interval is

\[
\ell_v=\max\{(\epsilon-\mu_v)/(1-r_v),\;(\mu_v-(1-\epsilon))/r_v\},
\quad u_v=\min\{((1-\epsilon)-\mu_v)/(1-r_v),\;(\mu_v-\epsilon)/r_v\}.
\]

For an interior parent, map the learned score to

\[
\delta_v=\ell_v+(u_v-\ell_v)\operatorname{sigmoid}\{t_v+\log(-\ell_v)-\log(u_v)\}.
\]

Zero score gives zero detail; nonzero scores provide bounded asymmetric departures. Degenerate endpoint intervals force zero detail. All leaves are reconstructed once, independent of Q. Reports apply their frozen operators to that one field. Reordering native rows or splitting an identical spatial/H&E atom into duplicated rows with mass divided accordingly preserves predictions.

The implemented contexts are root [1, weighted mean H, weighted second moment H] and node [1, mean H_parent, mean H_left-mean H_right, absolute difference, r_v, M_v/M_root, depth]. H&E center/scale is learned from fitting patients with equal patient mass only. Features can be replaced only prospectively; the minimal test uses a fixed declared contract. Details share parameters within depth across all nodes and patients. This is a learner for new-patient H&E context, not an interface supplied with oracle RNA node values.

**Expressivity identity.** On a fixed complete tree with free node details and one leaf per distinct support atom, every bounded native field has unique node spatial means and delta_v=mu_L-mu_R. Conversely the recursion returns those leaves. A free hierarchy is a bijective reparameterization, not extra information or automatically greater expressivity. The actual restrictions are the shared H&E score maps, finite depth, regularization and imperfect optimization. Co-located rows form one atom; arbitrary different values at identical locations are not representable without a genuinely finer lawful support descriptor. The epsilon interval excludes exact0/1 but approaches them numerically.

## 3. Fitting objective and sparse-count trap

For fitting patients only, let y_p=C_p/L_p and A_p be a fixed lawful linear operator bank. The initial implementation minimizes

\[
\mathcal J(\theta)=\frac1{N}\sum_p\left[
\frac{\sum_j\{-C_{pj}\log\pi_{pj}-(L_{pj}-C_{pj})\log(1-\pi_{pj})\}}{\sum_jL_{pj}}
+\frac1{|A_p|}\|A_p(\pi_p-y_p)\|^2\right]
+\lambda\sum_d(d+1)\|\theta_d\|^2+10^{-6}\|\theta_{root}\|^2.
\]

An empty operator bank contributes zero report term. Report weight1 and tiny root stabilization are fixed implementation choices; the two scientific tuning knobs are maximum depth and detail penalty lambda. Count likelihood is normalized per observed trial within each patient, then patients are weighted equally. It favors reliable measured trials; it is not the same weighting as equal-site report error. The report term aligns declared spatial functionals. The strongest controls must get precisely the same count observations, spatial masses, report labels and fitting/tuning opportunity.

This is a **native marginal composite likelihood** under spatial dependence, not an independent-coordinate joint-law or coverage theorem. Its expected marginal log score still targets each conditional mean when the binomial marginal model is valid; dependence changes statistical variation and cannot be counted as more independent patients. Conditional overdispersion, panel-specific capture, measurement error, and pairing error can invalidate the binomial model. They require an observation-aware rival/sensitivity, not automatic transfer of Poisson results to normalized fractions.

Do not fit additional parent binomial observations. With spatial masses(.5,.5), L=(10,100) and pi=(.9,.1), mu_root=.5, while E[C_sum]/L_sum=19/110=.172727. Even using the exposure-weighted average does not make a heterogeneous-trial sum binomial in general. Spatial conservation is conservation of a declared mean, not conservation of captured marker counts. Parent observations would duplicate evidence; all likelihood terms remain at the original assay support. Splitting a native observation into disjoint trial totals at identical pi preserves the likelihood; duplicating its full C,L does not create new measurements.

For fixed H&E-defined A, E[A y|X,L]=A pi. Squared linear-report training loss contains a measurement-variance term independent of the predictor. This permits mean-field learning without asserting unbiased risk estimation or independent-site report variance. Nonlinear heterogeneity g(pi) is a functional of the predictable mean fraction field; measured g(C/L) includes sampling variation and must not be silently relabeled as truth. An appropriate measured nonlinear reference/correction is still required before real evaluation. No distribution-only tail endpoint is needed for the proposed linear/report benefit.

## 4. Implementation and checks actually completed

New owned files: `src/m1_count_field.py`, `tests/test_m1_count_field.py`. `fit_count_field(CountFieldExample[], max_depth, detail_penalty)` supplies a shared-context fitting API using existing torch float64 autograd and scipy L-BFGS-B, maximum200 iterations, explicit failure on incomplete convergence. `predict_count_field(model, H, geometry, mass)` accepts no C,L,Q. Count inputs must be finite integers with0<=C<=L and L>=1; spatial masses must be positive finite. Upstream patient-role and source manifests remain necessary: a function accepting a list cannot certify that it contains fitting rather than test patients.

Six exact numerical/identity fixtures passed: all ancestor means/bounds; native permutation and duplicate mass preservation; zero details/feasible interval inverse; complete small-binomial score expectation; the spatial-vs-library pooling counterexample and input validation; local numerical derivative versus autograd of the decoded native count loss. The last fixture evaluates a constructed function, without parameter optimization. There is no scientific outcome simulation, efficacy result, real-data fit or scientific-card invocation.

One initial unittest module-route import failed and was replaced by discovery. The first actual fixture run exposed floating ties in weighted-median cuts choosing different trees under permutation; this was repaired with a fixed lower-coordinate tolerance rule. Final discovery ran6 tests in6.562s and passed. This repair and both failed attempts are retained in the JSON record. No frozen implementation was touched; import availability of scipy/torch/numpy was checked without installation.

After these tests, root explicitly authorized **one resource/optimizer-only constant fixture**, registered before invocation with source hashes in `work/research_20261001/count_field/optimizer_fixture_registered_v001.json`. It called the fitting API once on3 constructed fitting patients x8 sites, L=20 and C=3 everywhere, maximum depth2, lambda.01, maximum200 iterations. There were no predictive-test patients, real RNA, retries, tuning or scientific comparisons. The optimizer completed23 iterations; maximum fitted deviation from.15 was.0001902912113, below the registered.001 tolerance. Internal elapsed6.7691137s and process CPU.765625s include fit-time library imports; the shell/tool startup-inclusive observation was8.1574583s. Process RSS was sampled before and after fitting, with maximum observed480428032bytes; continuous peak is unknown. This cannot verify a512MiB peak cap. The fixture used no report operators, so it verifies constant native fitting and the interface's narrow computational feasibility, not report-loss optimization, broader convergence or a finite-sample mechanism. Registration, invocation, result and command receipt remain in the owned ignored cache; immutable source/test hashes are in the durable JSON. Parent retains scientific-card and resource-ceiling decisions.

## 5. Finite-sample mechanism and decisive prospective comparison

The mechanism is conditional: pooled coarse probabilities and shared node context can reduce sparse-count estimation variation; deeper details can preserve H&E-visible regional discontinuities that a fixed rank omits. Depth-weighted shrinkage lets finer structure incur a greater complexity cost. Keeping the same native field supplies consistent gradients, contrasts and mean-field heterogeneity. This does not promise a lower error than a flexible count model; hierarchy misalignment, overshrinkage, shared-context misspecification, rare features, poor optimization or an uninformative H&E signal can make it worse.

**Synthetic supportive construction:** Generate pi independently of this decoder, for example a fixed two-scale piecewise morphology-associated intensity with a broad tissue effect and a small image-visible island. Vary support density and library depths independently of the image truth; sample native binomial counts. Include cases with scarce marker trials and a depth discontinuity across the boundary. The useful target is a prespecified regional contrast/gradient, plus separately reported mean-field quadratic variation. Do not generate pi by choosing this candidate's parameters. If an ordinary multiscale/binomial/tree treatment wins or matches, record absorption.

**Null:** A constant or correctly specified local logistic pi(H) with no extra spatial context should favor/match the simple native binomial model; the hierarchy has no special information. A noise-only rare island should be shrunk rather than treated as signal. **Adverse:** Fine oscillations unaligned with the hierarchy or a same-H&E unpredictable patient molecular shift; flexible native/context and direct report treatments should expose approximation/information failure. **Exact observation counterexample:** The spatial/library pooling example above catches an otherwise apparently attractive but false parent likelihood. These proposed laws have not been simulated or fitted.

For one finite new synthetic card, keep one fixed seed and patient-grouped16 fit/8 tune/32 test roles, one externally fixed operator bank, and one lambda/depth selection criterion per family. Suggested menu depth={coarse, complete for the fixed native fixture}, lambda={small, moderate}; freeze exact values only after the parent resource check. At most four candidate fits per regime. The same frozen field must evaluate all report types. No favorable seed, endpoint or depth extension follows a failure.

Required strong treatments: morphology/composition; local/contextual native binomial GLM and flexible count field; actual H&E-support tree/count regression; multiscale kernel field with adaptive resolution; task/report-weighted native/context field; direct report heads with the same native-derived labels and full H&E/support summaries; unlogged-fraction Gaussian field and, for quadratic-law comparisons, conditional Gaussian moments. Include an exact same-parameterization identity check separately. Give tree/kernel/context controls the same hierarchy descriptors, global features, counts, report bank and preprocessing rights. Prior matching only a linear ridge arm would not be decisive. Counts versus Gaussian comparison isolates observation adaptation only with matched representation and prospective tuning; architecture/penalty changes require bounded attribution.

Stop this estimator if the strongest same-information treatment absorbs the prespecified paired report gain, the null overfits, the hostile loss is unacceptable, or the resource/numerical contract fails. A positive artificial result permits only a small real fitting/development comparison once the NCCHE/panel/denominator/patient/support contract and measurement headroom are independently closed. It neither releases an old stopped card nor supplies risk calibration, biological usefulness, external confirmation or a final mainline.

## 6. Attribution and rights

Conservation/Haar/tree algebra, count likelihood and multiscale shrinkage are established. Primary predecessors located in this round: Kolaczyk and Nowak2004, [Multiscale likelihood analysis and complexity penalized estimation](https://arxiv.org/abs/math/0406424); Nunes and Nason2009, [A multiscale variance stabilization for binomial sequence proportions](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A19n48.pdf); [tree-based multiscale regression2018](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2018.00063/full). Root separately reads relevant original sections. This stream located metadata/abstracts for the new predecessors and makes no full-read/minimax/theorem-transfer claim from them. Earlier LOCA/fDRF primary reading remains documented but this code copies neither implementation. No external source code, weights or copyrighted text were incorporated. New implementation is independent project code; the repository's public-release/license choice remains with root/user. The candidate-specific shared H&E learner, lawful mass, count/task objective and finite-patient estimation effect are empirical hypotheses, not a priority or novel-algebra claim.
