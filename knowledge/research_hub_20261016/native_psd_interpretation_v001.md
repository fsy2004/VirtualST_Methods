# Native quadratic projection: first actual result

The prospectively fixed reference-profile candidate fails its useful engineering
screen: mean case-relative raw-MSE reduction is **-19.8058183886%** against
softplus_direct, versus the strictly greater than20% minimum and around30% target.
The primary arm/comparator/metric remain unchanged. This output is closed.

| Case | softplus direct MSE | PSD direct profile | PSD reference profile | PSD reference BP | Primary reduction % |
|---|---:|---:|---:|---:|---:|
| E1 |186.931939|210.023975|227.586173|208.933249|-21.748147|
| F1 |80.910851|69.872262|121.295610|82.008206|-49.912661|
| G2 |97.796800|64.746797|111.693969|104.340482|-14.210250|
| H1 |143.780175|129.250288|134.221979|143.638923|+6.647784|

Arithmetic mean MSEs are127.354941/118.473331/148.699433/134.730215 respectively.
The secondary ratio of means is distinct from the fixed primary. The exploratory
PSD-direct comparison improves mean case-relative MSE11.297479% (3/4 cases),
which remains below the useful minimum and does not replace the failed primary.
Reference-profile versus direct-profile is-39.578413% (0/4 wins); profile versus
same-forward factor BP is-14.331493% (1/4 wins). All case values are retained.

## Computation and interpretation

All36 planned fits returned:9 per arm,4 deployment exports/reloads,16 saved H-only
predictions sealed before4 once-only held-RNA traversals. SupervisorPASS1499.104s,
owned process-tree peak2113511424B; allocated CUDA0, no new image decode/backbone.
Pure-H parent extraction costs remain attributed separately, without a speedup claim.
285+272=557 Adam step attempts/executions;280+267=547 committed. Factor BP began276
transactions,4 cancelled before Adam.step; rollback receipts preserve all five
state components. PSDprofile performed130 head solves,19956 iterations attempted,
20048 spectral proposals including92 restarts,19916 iterations committed;101 outer
trials/53 accepted. Other costs and per-fit statuses are in the JSON result.

Final selected controls: softplus .01, PSDdirect rho.01, PSDreference-profile rho.001,
PSDreference-BP rho.01. Softplus/BP committed24/26 final Adam steps. PSDdirect
accepted4 outer steps and ended outer_step_limit; reference-profile accepted0,
ending time_cap with a saved old-head refinement at the initial adapter. This is
finite algorithm behavior, not evidence that the outer image model is optimal.
The final conditional mean head-gap bounds are .000774290/.000857863 for direct/
reference profile; these bound only their respective fixed-representation,
penalized convex heads. They do not certify held risk or neural convergence.

Latest saved training raw MSE: softplus243.309812 (reference off), directPSD135.806092,
reference-profile on175.183208/off175.333663/mixture175.213299, referenceBP
on212.811273/off216.547019/mixture213.558422. Lower fitting error with worse held
performance is observed for profile versus BP, but independently selected penalties,
reference dimensions, initial conventions and optimization trajectories confound a
pure solver or reference-effect attribution. No absent-H-signal conclusion follows.

The actual source counters are internally consistent. Saved-checker v001 wrongly
bounded spectral projections by iteration count; v002 then equated Adam history
with step attempts rather than transaction starts. NEW v003 repairs only these
units, passes6 focused tests and the full actual saved verification. Both failures,
all frozen216 source pins and all actual predictions remain unchanged. Local
saved-array arithmetic independently reproduces all16 MSEs and the primary.

Same8 repeatedly adaptive HER2ST cases,16fit/32score supports per case,train-only
128genes,one seed,one cohort. Frozen1536-D H features; no pixel adaptation,
independent confirmation,fine/cell truth or final scientific mainline. Clinical
F-H/source alias/capture-QC/pretraining limits persist. Earlier fusion-7.84698%
and native micros are immutable; no cross-version percentage superiority claim.

## Next authorized work

Preserve this failed card without cap/step/rank/seed rescue or broader validation.
Use saved inner/final objective, reference exclusion/shift and accepted-adapter
states to separate finite optimization, estimator restriction and patient transfer;
then develop a substantial changed mechanism before any NEW finite prospective
scientific card. Ordinary construction, original literature/theory and necessary
minimal validation remain authorized under D186/D223/D234; material direction or
resource choices remain user-owned. A successful direct-only arm is not selected
retrospectively. Full source/result paths and single-owner transfer are in HANDOFF_N3.
