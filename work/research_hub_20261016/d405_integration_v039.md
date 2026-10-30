# D405 V039 current integration

2026-10-31. Sole owner V039 after actual-ID FINAL_ACK and 7 final pins verified.
Both complete goals ACTIVE/UNPROVEN; PLAN21.6. No real arrays, labels or scientific
fits opened. Old44fit terminal IOFAULT and S0 HELD remain unchanged.

## Changed complete operations

1. `d405_joint_controls_v039.py` now supplies actual same-parameter per-gene
   marginal NB teacher fitting. It shares the original initializer, count template
   parameterization, native functional, penalties and finite budgets. Independent
   marginal posteriors remove joint event coupling but preserve parameter sharing.
   Result: 28 named invented checks, both attempts retained in result JSON.
   All-missing surrogate geometry differs from the joint implementation; exact
   objectives and parameter equality do not imply identical finite trajectories.
2. `d405_programme_model_v039.py` / `d405_programme_fit_v039.py` implement the
   overlapping binary programme alternative: full-H learned simplex representation,
   bounded node AND edge heads, exact tree-tilted native means, hierarchical Gamma
   count noise, exact local profiling, sequential source updates and finite
   q-tree/model backtracking. Prediction-only reload excludes fitting private
   tensors. Root's `d405_programme_joint_v039_check.py` reports14 invented checks:
   independent full weighted objective enumeration, q derivative difference
   1.82e-13, monotone transactions, fresh-process new-H equality and P=1/edge0.
   Finite objective1.5927024640->1.5757229297 is conduct, not useful gain or
   adequate scientific optimization. Source hashes match author freeze4a4b459b/
   c9ddcc59. Source record is external; predictor ancestry is not embedded source
   byte attestation. No memory qualification, mainline selection or real release.
3. `d405_programme_exact_v039.py` supplies a bounded exact SMALL reference for a
   DIFFERENT finite-discrete mean-one source law. It retains joint source-wide
   posterior dependence and exact conditional programme configurations. It is
   not a full H learner or exact continuous-Gamma solver. Root first verified13
   properties; independent review found shape/overflow/zero-support failures.
   Repairs now pass20 targeted properties, preserving prior13/17 records and
   independent counterexamples. Full-support, shape and aggregate-finiteness
   guards fail closed; numerical shape>=1e-8 is a declared reference domain.
   Dense posterior/autograd cost is not streaming qualification.

`d405_programme_oracle_v039.py` independently verified15 tree/Gamma/profile
identities before implementation. These results settle finite equations only.

## Scientific change from source uncertainty

`d405_programme_learning_v039.md/json` constructs a complete independent
conditional-allocation learner. Auxiliary rates are D_i*pi_a(Z), with
D_i=T_s U_i L_s(H_i), block-shared local noise and scalar-vector/programme-vector
conditional independence. Conditioning on the FULL auxiliary block total removes
all these scalar factors even when shared T couples source totals. Gene-private
Gamma noise and arbitrary partial gene masks invalidate this cancellation.

Unknown binary emissions p0,p1 are population-identifiable up to permutation from
three factorial allocation moments under stated nondegeneracy and shared-function
conditions. This is not a finite-data guarantee or identified molecular cause.
The complete ALL-panel query is m_A=d(H)[(1-a)pi0+a*pi1] and m_B=(1-a)c0+a*c1.
H-only d(H) predicts population total; query receives no RNA total. All original
native observed entries remain in loss. Complete conditional-EM surrogate updates
must include A's native risk; a binomial-only emission update is insufficient.

D403 already has total/allocation foundations. Current candidate difference is
unknown-emission activity learning and a shared native target restriction, not a
new Poisson-multinomial theorem. Same teacher/representation/total plus free B head
and a full free native head are strong controls. Scalar/programme independence,
auxiliary-block adequacy, unknown-emission fitting stability and real usefulness
remain unverified. No arbitrary real gene block is admitted by this construction.

## Current work and next consumer

The conditional learner is being source-authored in separate
`d405_allocation_{model,fit,source}_v039` files; it is NOT stacked into either
Gamma programme or private-NB teacher and not yet executed. Root next integrates
the actual full-panel finite learner, independently checks its hard joint and
completes strong direct/removal counterparts. Same-source-law exact-versus-
variational comparison is needed before attributing any effect to posterior
approximation. Keep developing useful mechanisms, not a routine code-test queue.

Original joint-NB source and all7 parked dirty files remain unchanged. No current
reference ranking is established, and no scientific prototype/check/report
constitutes either full goal. Resources remain LOCAL/serverOFFLINE; no new
encoder/extraction/install/large download/deletion/publication/contact.
