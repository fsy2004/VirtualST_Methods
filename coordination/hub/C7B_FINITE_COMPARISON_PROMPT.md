# C7 stage B: fixed small native-query comparison

Parent: PLAN v4.3 / D061 / S4 computational falsification. Owner: existing validation task, gpt-6-sol / ultra. Sole repository C:/Users/fsy/Desktop/VirtualST_Methods. Begin only after C7 stage A passes and its four files are frozen. This is a separately registered new artificial fitting comparison, not an extension of C6 or any historical run. No real data, server, installation, download or new search. Its purpose is to test a specific N3 behavior, not prove clinical utility or complete original real-patient S5.

## Question and frozen design

Does geometry-dependent native-null appearance uncertainty improve useful native-query reporting, at alpha=.05 and physical support cost at most two, beyond a fixed-lift model and simple equally informed joint-law controls? Does hard tying offer any extra effect beyond a stronger shrinkage-capable native mixture? D061 allows all borrowed machinery. Exact identity is a required control; source novelty is not a gate.

This first run intentionally fixes the same true nuisance information for every arm and learns only appearance scale(s). It tests the proposed covariance restriction, not the full ten-parameter learner, encoder training, unknown-nuisance robustness or real performance. This scope reduction is prospective and must be prominent in the result. Do not claim that a gain over these small controls beats STFlow, GPSA, or all existing methods.

Use C6 section 3: native intervals [0,1],[1,2],[2,3], two fine halves each, two channels, g=(1,1)/sqrt(2), d=1/4 and T_k(s)=s+k d sin(pi s/3), k=-1,0,+1. Compute inverse boundaries using brentq with xtol=1e-12, then exact interval overlap. Verify coverage, H L0=I, H N=0 and the declared norm before generation. Use physical N_sp columns(1,-1), and convert to the Euclidean C7A interface by N_E=N_full/sqrt(2), gamma_E=sqrt(2)gamma_phys. Store the compiled matrices and their hashes in the result.

Contexts x=(x1,x2) are the four pairs in {-1,+1}^2 with equal probability; h=(1,x1,x2). Freeze beta_- =(-0.5,0.8,-0.6), beta_0=(0,0,0), beta_+=(-0.5,-0.8,0.6). The common known native mean, node-major, is

`mu(x)=[[0.2*x1,0.2*x2],[1+0.2*x1,0.5+0.2*x2],[0.4+0.2*x1,1.2+0.2*x2]]`.

Common known noise: sigma1=.15, sigma2=.20, tau=.10, Omega as in C6. All arms get exact h, mu, pi, H/L0/W/N/g and Omega. No arm learns or uses a target-patient k. All legitimate query labels are computable from every training native vector.

Exactly three processes, all using the same centered component means:

1. SUPPORTIVE: C6 covariance Omega+gamma_k^2 K_k, gamma_-=gamma_+=.8, K_k=D_k D_k.T, K_0=0.
2. NULL: gamma_-=gamma_+=0.
3. HOSTILE-TYING: gamma_-=.15, gamma_+=1.2. This violates the candidate's tying while the stronger native comparator can model it. It is a native variance-mixture stress, not evidence of real biology. More general gene-specific/state shifts remain for a later card; do not add them now.

For each process and seed in exactly [1729,1730,1731], generate independent patient roles: fit48, tune48, calibration99, evaluation256. Use NumPy Generator/SeedSequence with fixed named role/process indices; no rerun or chosen seed. Each row is one artificial patient with its context, one common k and one native Gaussian draw. The same generated arrays go to all arms. No seed or patient-count expansion. Store role sizes, RNG specification and hashes; deterministic generation makes large raw arrays unnecessary.

## Actual fitted controls and opportunities

Use physical gamma grid {0,.1,...,2.0}. Mean/mixture weights/noise are the same frozen nuisance quantities. Fit by average native negative log likelihood divided by six; grid search is exhaustive within the declared finite grid, avoiding mixture-optimizer ambiguity. Retain every selected value and objective.

- TIED: one gamma for K_- and K_+ (candidate).
- FIXED-LIFT: gamma=0, no fit.
- UNTIED-NATIVE: separate gamma_-,gamma_+ on the same grid. Penalize average loss by lambda*(gamma_- - gamma_+)^2 for lambda in {0,1,10,+infinity}; +infinity is exact tying. Fit each on fit patients and select lambda by unpenalized tuning likelihood; deterministic ties prefer fewer free parameters, then lower scale, then lexicographic order. This deliberately strong control can select the candidate itself. Report that equality as shared-rule selection, not automatic failure or new superiority.
- ORDINARY-APPEARANCE: same three component means/pi, one gamma multiplying B_k=H_full W_full,k W_full,k.T H_full.T, scaled by one fixed positive constant so the uniform-over-k mean trace equals that of K_k. This is an isotropic unconstrained fine-appearance control with matched overall variance scale, an explicit microadaptation rather than reproduction of a published algorithm. Its nonzero identity-component appearance is allowed.
- NATIVE-ISOTROPIC: same three means/pi, one gamma times c I_6 in every component, where c makes its uniform-over-k mean trace equal that of K_k. It receives the same geometry and full fields, but uses an ordinary isotropic appearance restriction.
- MOMENT-GAUSSIAN: one Gaussian with mean mu and exact mixture covariance corresponding to the tied gamma, including between-component mean covariance. Fit its gamma on the same grid by its own native likelihood.
- IDENTITY: direct native reparameterization of the fitted TIED law. Likelihood/query probabilities must agree within 1e-9; it is an implementation control with the same predictions and fit cost reused honestly.

No tests or selected model may use calibration/evaluation outcomes for fitting/tuning. All fitting uses complete native fields. This card does not test withheld query-label information. Distinguish new patient draws from evaluation queries; do not call untrained query combinations inaccessible to the controls. Later full nonlinear/learned-basis and actual modern models remain required for a strong scientific comparison.

## Fixed report family and selector

Let p_v extract program g from native node v. Each report has unit utility weight. Events are absolute errors about the same frozen mu:

Q1,Q2,Q3: rows p1,p2,p3 respectively, tolerance .5, cost respective one-node support.
Q4: row (p1+p2)/2, tolerance .4, support{1,2}.
Q5: row p2-p3, tolerance .6, support{2,3}.
Q6: two-member event with rows p1,p3, each tolerance .5, support{1,3}.
Q7: row (e_gene1-e_gene2)/sqrt(2) at node2, tolerance .5, support{2}; this removes the chosen program-null appearance component and is retained as a null query.

Use r=P(all members within tolerance) from the common law. Univariate mixtures use the C7A exact tails. Q6 uses deterministic one-dimensional conditional-normal quadrature for the bivariate rectangle, epsabs=epsrel=1e-8; do not use stochastic multivariate CDF. Positive Omega and the independent Q6 rows give nondegenerate covariance; reject a violated condition. Preserve quadrature error estimates and require per-probability error <=1e-6; otherwise mark the affected run invalid, not a model failure. Precompute scores for the four contexts after each fit.

Calibration T is max score among bad Q, or -infinity if none. At alpha=.05 and m=99, fixed rank is ceil(100*.95)=95 in ascending order. Release only r>q. Among released reports, enumerate subsets with union support cost<=2; select maximum report count, then maximum sum of scores, then lexicographic IDs. The selector sees no evaluation outcomes. Utility is the number of actually adequate selected reports, with FWER indicator if any selected report is inadequate. Preserve abstention, selected count, wrong count and union cost. Numeric scores are used consistently at calibration and evaluation; no post-hoc threshold/tie changes.

Primary output is paired evaluation utility difference per process/seed versus every control, together with FWER and cost. Also report patient-averaged Brier loss across all seven events, true event-probability error (the generating law is known), fitted scales and full compute. Report each seed; three calibration replicates are insufficient for a strong uncertainty/real-world claim. Do not treat many queries or seeds as real patients. No pass/fail significance cutoff or achieved innovation is inferred from this artificial panel. A gain only over FIXED-LIFT is explicitly insufficient. Equality with an UNTIED control selecting the tied rule localizes rather than invalidates the contribution; no exclusive tying advantage is then claimed.

## Files, budget, attempts and stopping

Own only src/c7b_native_query_comparison.py, experiments/C7_NATIVE_QUERY/config.json, results.json, execution.json, and workstreams/validation_design/C7B_COMPARISON_v001.md/json. Existing C7A files remain frozen unless a concrete implementation bug prevents this exact card; report before a minimal documented fix and rerun only affected behavior checks. Save complete resolved config BEFORE the first generated outcome. Hub owns core integration.

One execution of the fixed nine process/seed blocks, zero scientific revisions or alternate panels. Deterministic implementation repairs may rerun affected blocks under the identical config, with initial failure preserved and all attempts/CPU counted. First checkpoint20 active minutes after recovery; scientific process CPU<=360 seconds, wall<=900 seconds, peak working set<=512 MiB, new files<=20 MiB. Use one BLAS/OpenMP thread for this tiny fixture. Check budgets between blocks and stop with completed/incomplete statuses rather than extending. Hash source/config before execution, record UTC/timing/runtime, commands/exit codes and all failures. No network, install, real outcomes, server, Git or subagent. If the budget prevents complete comparison, return an incomplete result without selecting favorable blocks. Stage B remains computational evidence; the original real-patient S5 and actual mainline advantage remain open.
