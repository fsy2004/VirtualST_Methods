# Independent registration evaluator: prospective formula and API freeze

2026-10-01, theory agent `/root/theory_readonly`. REG-R1 is selected for a correctness package only. Root owns integration, resource pilot, scientific card, runner and Git. This author did not author DISC-P1/V1 and did not read or call their implementation to define the teacher. Mandatory PLAN and SELECTION exposure is disclosed; this is independent evaluator authorship, not architecture-blind generation.

**Current evidence:** ten fixed `unittest` contract/formula tests pass. No scientific packet, outcome draw, fit, score, bootstrap, fresh check or source-RNA read was executed. Tests invoke only literal fixtures, literal formulas and generation guards that fail before any RNG call. `score_predictions` is a future, currently unexecuted API. Constructor formulas do not establish efficacy.

## Recovery and owned files

After compaction, the entire active USER_RESEARCH_PROMPT.md and PLAN4.51 were reread in bounded segments, with truncated combined outputs recovered. AGENTS.md, the complete reconstruction handoff, current STATE D113/D114, D034/latest D112-D114, selection and live Git were reconciled before code. Observed HEAD: `d92d0b034d52062ef316e0b0f8c47254d27edd3b`. Root/other agents' dirty files were preserved. Root's explicit formal transfer authorizes scoped writes; a historical prepared receipt alone would not.

Recovery source SHA256: prompt `4ead2d888bbf4a3841ffa52d923fc80a74ccaf8c22d5dc940f5ca65b4e983a69`; PLAN4.51 at read `04b0125ffbfb69b232a3634d84d1546d63f9a2ee580ad3a4be1bc8201e5365df`; AGENTS `dec48765891ca6931ddfd1c168ac35ee8734c0383913f30093b4e4e626f46044`. These bind this read snapshot, not all future root edits. Root alone saves the central recovery receipt.

Owned NEW files: `src/m1_registration_evaluator.py`, `tests/test_m1_registration_evaluator.py`, this MD and its JSON. No other new writes, downloads or Git mutations. Prior theory originals/critic remain separate unchanged lineage. Requested/accepted inherited model setting is gpt-6.1-sol / ultra; independent runtime model identity is unavailable. `test-driven-development` skill was read; the initial test failed because the evaluator source was absent, then passed after implementation. No install was needed.

## Native object and lawful image packet

Main prospective sizes are 12 fit, 6 tune, 24 test independent artificial patients, with 32 native sites each. Nominal native support is x_i=-1+2i/(n-1), i=0,...,n-1. The fixed bank has five offsets s_k=(k-2)h, h=2/(n-1), k=0,...,4. The analytic H&E image envelope is [-1.5,1.5]; every sampled stencil and every realized local pairing stays inside it. No interpolation, clipping or extrapolation defines a hidden extra field.

For each patient draw a H&E-visible landmark b~Uniform[-.25,.25] and phase phi~Uniform[-pi,pi]. These are image parameters, not RNA labels. The fixed normalized whole-image descriptor is G=tanh(.8 cos(phi)+.5b). At image position u=x_i+s_k, give ALL arms exactly five channels:

`z_ki = (d=u-b, t=sin(2*pi*u+phi), c=cos(2*pi*u+phi), G, x_i)`.

The sine/cosine pair and known u determine phi modulo 2pi; d and u determine b. Consequently the packet determines all image parameters used by the oracle. There is no unobserved H&E quantity behind an oracle claim. Support x is lawful metadata. G is a fixed H&E functional, not fitted to counts. No pretrained representation or reference donor is used.

Declared H&E-only prior rho is one-hot at s=0 in the aligned null; otherwise

`rho_k(X) = softmax_k[-((k-2)-.8G)^2/.9]`.

All arms receive the same full stencil bank, rho, support and global descriptor. The local-warp adverse law deliberately violates the shared-shift prior family. Its oracle uses its actual known nuisance law, not a fictitious correct rho.

Public API: `features[P,5,N,5]`, `prior[P,5]`, `counts[P,N]`, `totals[P,N]`, `operators[P,2,N]`, `truth_mean[P,N]`. Metadata adds unique `patient_ids[P]`, disjoint `roles[P]`, `support_x[P,N]`, `shifts[5]`, fixed envelope and SCALE=1. Optional `oracle_priorfield[P,N]` and `latent_delta[P,N]` are evaluation only. `truth_mean` names the realized binomial probability pi, not the deployment conditional mean. This naming distinction is intentional and explicit.

`deployment_view` whitelists only image/support/prior/IDs/scale and returns copies; counts, eligible totals, operators, realized truth, oracle and nuisance values are removed. Native fields therefore remain query independent. `supervision_view` permits only fit/tune counts/totals/operators and excludes oracle/latent truth. Test outcomes are evaluator-only. No RNA is used to choose features, priors, support, nuisance values or regions.

## Four independent main laws and one conditional fresh family

Write d=u-b and t=sin(2*pi*u+phi), sigmoid(v)=1/(1+exp(-v)). Teachers are ordinary explicit formulas; no fitted model, optimizer or candidate class supplies any teacher output.

1. **Aligned GLM null:** delta_i=0 and `pi(u)=sigmoid(-2.8+1.2d+.65t+.35G)`. N_i=64. This is a correctly specified ordinary image GLM with count noise; a registration advantage is unnecessary. One-hot rho makes the joint/independent/expected-log/mean-field likelihood modes exact identities if all numerical details agree.

2. **Shared-shift piecewise supportive hypothesis:** draw ONE delta_p from rho on the five shifts and reuse it at every patient site. `pi(u)=.03+.22*1[d>=0]+.07*1[.28<=d<=.55]+.015*(1+G)`. N_i=64. The whole-field pairing likelihood can use dependent count evidence about a training patient's shared nuisance; this is a hypothesis about finite estimation, not a guaranteed gain. Piecewise compartments are not candidate outputs. Same-stencil/context flexible and direct controls remain strong rivals.

3. **Local-warp smooth adverse:** draw independent patient signs a,b2 in {-1,+1}, each probability 1/2, and independent site signs j_i in {-1,+1}. Actual offsets are `delta_i=.09*a*sin(pi*x_i)+.045*b2*cos(2*pi*x_i)+.5h*j_i`. Teacher `pi(u)=.02+.30*sigmoid(-.8+1.3*sin(3*pi*d)+.5t+.4G)` and N_i=64. It combines smooth nonrigid patient deformation and site jitter. A single shared shift can fit a wrong nuisance and spread errors. Exact per-site prior mean averages the eight (a,b2,j) sign combinations; report dependence retains shared a,b2.

4. **Nonlinear plus informative-depth adverse:** one patient-shared delta~rho, but `pi(u)=sigmoid(-3+1.6*sin(3*pi*d)+t^2+.55G*t-.45d^2)`. Eligible N is determined by CENTRAL H&E features: `N_i=12+round(100*sigmoid(2*t_0i+1.2G-.7*d_0i))`. The nonlinear field can be misspecified by the compact candidate. Heterogeneous depth changes a misspecified count-weighted approximation relative to report loss. Informative depth by itself does NOT universally bias a correctly specified conditional binomial model. Here N depends on X only and supplies no extra latent-shift information beyond X.

For all laws, the native realized mean is pi_i=pi(x_i+delta_i); conditional on all pi/N, C_i~Binomial(N_i,pi_i) independently across sites. Marginalizing patient nuisance induces within-patient dependence. Counts are numerators within eligible N; use C/N directly, SCALE=1, then apply the linear report. No CP10k/log transform or unknown finer support is introduced. This artificial observation model does not assert capture/probe calibration or real spatial independence.

**Conditional fresh family:** after the root's frozen main-positive rule ONLY, use a different seed and the independent smooth teacher `pi(u)=sigmoid(-2.7+.8d+.6*cos(pi*d)+.35G+.2t)` with shared delta~rho and N=64. Fresh roles are 12 fit, ZERO tune, 24 check, 32 sites. Use each arm's previously selected configuration, with no fresh hyperparameter selection. `generate_packet` defaults fresh to zero-tune, rejects a positive tune size for fresh, and rejects zero-tune main packets before RNG. This is an adaptive artificial generality check conditional on selection, not untouched real confirmation. Failure cannot be repaired with extra laws/seeds.

Literal seed bank: aligned 610101, shared piecewise 610103, local warp 610107, nonlinear depth 610109, fresh smooth 610121. Separate role SeedSequences use `[seed, regime_index, role_index]`; role outcomes do not influence other role images. Seeds have not generated scientific outcomes. Root's card freezes one invocation and the allowed fresh condition.

## Honest deployment mean and oracle floor

The candidate's target native output at nominal x is the H&E-prior conditional mean, not the realized unknown delta's sharp field. For shared-shift laws the known evaluation oracle is

`f*_i(X)=sum_k rho_k(X)*pi(x_i+s_k;X)`.

The local-warp oracle integrates the stated finite signs. All hidden nuisance variables have explicitly specified laws. No extra unmodeled patient effect or hidden field process is smuggled into this oracle. N is fixed or X-determined, so `E[C_i/N_i|X]=E[pi_i|X]`. Boundaries in the prior mean can be blurred; this is a legitimate irreducible floor, not an implementation defect. A fit-time RNA-conditioned shift posterior is not allowed at deployment.

For each linear report A, conditional squared-loss Bayes risk is

`Var(A*pi|X) + E[sum_i A_i^2*pi_i*(1-pi_i)/N_i | X]`.

The first term includes shared nuisance covariance; it is generally not a sum of site variances. The conditional mean is optimal for both observed and latent linear-report squared loss, but realized oracle losses can still fluctuate. The oracle is a reference floor and never a fitting feature, nuisance estimate or configuration selector. No theorem, confidence calibration or universal comparison claim is inferred.

## Queries, evaluation and opposing controls

The two report rows are fixed from native support: right-minus-left mean, and centered-x least-squares slope `A_grad,i=(x_i-mean(x))/sum_j(x_j-mean(x))^2`. Both annihilate constants; gradient applied to x is one. All arms receive both queries and the same count supervision. Common-field outputs are saved in full. Direct heads receive lawful A-weighted full feature banks/global descriptors and are labelled direct-report controls.

For patient p and query q, primary loss is `(A_q*f_hat - A_q*(C/N))^2`; latent loss `(A_q*f_hat-A_q*pi)^2` is secondary. Retain signed patient-level differences candidate minus EVERY comparator for BOTH queries, with negative meaning improvement. Query-averaged MSE is only an additional summary and cannot replace a query-specific loss. Missing/failed arms remain unavailable/NaN with root-runner failure reasons; no arm silently disappears.

The optional pure future `score_predictions` returns targets, full native predictions, predicted reports, observed/latent per-query squared errors, per-query signed pairs, and query-average summaries. It has no fit, bootstrap, selection or scientific stop rule and was not invoked in current verification. Root may independently implement/reconstruct arithmetic in the runner.

Root's latest PRE-CARD draft has nine arms: shared marginal candidate, independent-site marginal, expected-log jitter, mean-field likelihood (average predictions before likelihood), nominal native likelihood, fit-only MAP registration, larger same-stencil/context field, augmented direct reports, and pooled-feature field (average features before the MLP). Mean-field and pooled-feature operations differ. All have four configurations over four main laws: 144 main fits; at most nine conditional fresh fits, total 153. Root freezes actual menus, optimizer caps, initialization, tuning criterion, 16 supportive rival/query comparisons, paired bootstrap and thresholds AFTER a measured computational fixture. This evaluator does not execute or silently release that draft card. Equal information and meaningful capacity/optimization controls are mandatory; null/adverse losses remain visible even if the supportive hypothesis passes.

## Verification, changes and remaining limits

The fixed fixture contains three literal patients, one per fit/tune/test, 16 sites, the same five-stencil contract, literal integer C/N, and explicitly arbitrary correctness-only truth. It contains no random draw or fitted output. Ten tests cover shapes/roles, query arithmetic, envelope, count/prior/ID rejection, teacher literal values, finite prior averaging/blur, H&E-only depth, seed/family separation, RNA/truth/query mutation exclusion, view copies and fresh guard rejection before RNG. Existing Python312 `unittest` was used with bytecode writes disabled. Last run: ten tests, 0.153s internal, exit0. This is computational correctness evidence only; full generators, fresh outcome construction and scoring have not been executed.

Pre-card contract revision: the initial checkpoint contemplated 12/6/24 for every law and eight arms. Root then specified fresh 12/0/24 with selected configurations, and added the distinct pooled-feature arm. Code/spec were corrected prospectively, before any draw. Feature checkpoint's early cosine wording was also refined to the matching sine/cosine phase pair, ensuring all oracle H&E information is visible in the packet. No outcome motivated these changes.

Implementation and test SHA256 at this freeze: source `52cf2909bbf46f0b1a8e9e6e769dccae46bcf11182cec1f8b261890ab8710356`; tests `6bee8bf802c37d655c8269c49c3efdc3a155cdfbe3bcd0d6dc5608f841a05d54`. Parent originals and exact literature/read-depth corrections are in INITIAL_THEORY_v001.md/json and INITIAL_THEORY_CRITIC_v001.md. No new source search was needed to assert these explicitly authored elementary teacher formulas.

Remaining dependencies: independent source/teacher review, root actual resource pilot and immutable scientific card; conditional fresh check only after a main signal; then a separately registered lawful patient-held-out real pilot. Artificial success would support only this finite entry comparison. No real registration tolerance, biological field recovery, final mainline, calibration, physical assay saving or publication-grade efficacy has been demonstrated.
