# Native patient-predictive regression: NEW implementation slice

2026-10-18 / HUB V013 / continuing D234, D245-D246. Sole scientific repository
C:/Users/fsy/Desktop/VirtualST_Methods. All old source/cards/results remain frozen.
Construction: knowledge/research_hub_20261016/native_transfer_next_construction_v001.md
SHA30837fa0909318f4a486081aadb444fab6d7404da9004962e7e4441f7f48e9de
and JSON4661281b37ee2d8c53c68c1192c56a5756d88f3ca5b5d09624edc3ba2f35fcdc.
Root full mathematical intake is ACCEPTED at native_transfer_math_intake_v001.json.
Normative initialization/outer-update amendment:
knowledge/research_hub_20261016/native_transfer_initialization_amendment_v001.md.
Use deterministic whole-gene-union thinQR L0 and relative block directions with
actual projected-displacement Armijo, superseding constructionv001 section7 only.

## Ownership and immutable numerical dependency

Existing METHODV014 alone owns NEW src/virtualst/native_transfer_v001/,
tests/native_transfer_v001/, knowledge/method_construction_20261016/native_transfer_v001/
and work/method_construction_20261016/native_transfer_v001/, EXCLUDING root files
src/virtualst/native_transfer_v001/solver.py and tests/native_transfer_v001/test_solver.py.
Those are accepted immutable dependencies:
solver6461B SHA2a0a6ffd2067c5798f059cff954a117d13a58da873d15de2d709bb1b9e4f7ef5;
test4646B SHA4c84012321667fac3c5b8bfbf12a7af52a5049f0634c71147348f5a9e1dfa5d3.
Core completion native_transfer_core_completion_v001.json records5 unittest
methods PASS plus one invented shape profile;9 completed core calls/4 invalid
calls, no science or optimizer. The code uses row-major vec(V); its independently
checked dense coefficient system is equivalent to the construction's column-major
Kronecker notation. Do not transpose its program ordering by hand.

Root owns canonical/index/Git, real IO/runner/checker/card/server. This is NEW source
and necessary constructed checks only. No original RNA/pixels/Hcache/weights,
real fitting, server/GPU, installs or old test suites. Use PYTHONPATH=src canonical
imports. Existing Python312 has torch2.6.0+cu124 and standard-library unittest;
pytest is absent. Avoid requiring an installation for essential checks.

## Required computational API

Publish INTERFACES_v001.md before root runner integration. Reuse canonical
fused_native_v001.contracts.AtomicCase and bounded NPZ helpers when appropriate.

1. Fixed context pack: derive H-only normalized native support vectors from
   exact COO and positive mass, choose fixed16 supportIDs by the construction's
   metadata hash, store their IDs/context identity. A query subset must use the
   SAME full declared context pack, independent of prediction batch/support order.
   A tiny constructed context_size may be explicit; actual default16 and fewer
   supports must reject, with no duplicated padding. No query target read.
2. Fit S-only preprocessing: centered H patient means and within-case vectors;
   retain all numerically nonnull thin-SVD directions at the fixed float64
   tolerance, no tuned rank. Save RMS scales/mbar/rank/tolerance/singular values
   and exact ancestor patient/case IDs. Empty branches are valid; nonempty zero
   scale is invalid. Basis signs canonicalized; report borderline ranks.
3. Native features are mass*[intercept,beta_between*mean_projection,
   beta_within*local_projection]. Fit risk weights, q anchor and nuisance Z use
   original masks and mass exactly as equations1-3; never normalize query RNA.
4. Inner head calls root solve_hierarchical(X,y,W,L,Z,ridge=lambda,
   nuisance_ridge=gamma). Use its coefficients=B and diagnostics; D is fitting
   only and NEVER in the prediction state/API. Prediction max(0,mass*q+X*B),
   no positive floor, ReLU derivative0 at0. This is native-only, without arbitrary
   support additivity or positive-atomic-field claims.
5. Training must receive full permitted fitting assay gene arrays/IDs/masks,
   rather than only the outer128 panel. Each internal S-only episode refits its
   own top128 panel from S, then q/bases/scales/head. Final T-only128 panel is
   independent. L rows use the fixed gene-ID union; query RNA only supervises the
   outer objective, not its episode head/learned preprocessing/panel. Return
   explicit gene order and every panel identity/boundary. Root runner will align
   the full fitting gene union without treating missing genes as observations.
6. fit_model(cases,all_gene_ids,*,mode='meta'|'erm'|'ridge',panel_size=128,
   context_size=16,max_steps=20,seconds=...,seed=20261018) -> model/report.
   meta uses all whole-patient held episodes; erm scores the same all-T solved
   predictor without D; ridge fixes beta1/lambda1/L0zero and omits D, with no
   outer learning. q-only is a readout diagnostic. No actual control menu/card is
   frozen here. A model exposes gene_ids and predict_mean(case,context=...).
7. Use measured normalized projected outer steps from the complete construction,
   exact line objective recomputation and transactional deadline checks. Store
   latest verified theta and reserve time for a complete final all-T head;
   NO_COMPLETE_PREDICTOR must never become a scored partial model.
8. H-only save/load: exclusive bounded metadata.json+state.npz, exact schema,
   shapes/dtype/source/config/panel/preprocessing/context/array hashes before
   model construction. Persist only q/B/bases/scales/mbar/beta plus legal
   ancestry/identities. No D/training targets/L/optimizer/callback/pickle is
   necessary in prediction state. Fresh-process new-H roundtrip required.

## Costs and smallest meaningful evidence

Report all preprocessing SVDs/ranks, context/aggregation calls, panel construction,
gene/local and shared Cholesky counts, core solves, objective/gradient trials,
projection SVDs, accepted/rejected/expired proposals, final head/composition,
model constructions/reloads and actual measured times. Distinguish wrapper fit
calls from their many nested convex solves. A unit is explicit; no fabricated0.

Essential constructed checks: independent primitive already accepted, so do not
repeat its suite. Test changed pooling/mass/context/target-throwing inputs,
S-only panel/preprocessing/q ancestry, empty/rank-deficient branches, source
nuisance unavailable at deployment, complete through-solve gradients and native
rectification, atomic deadlines, bounded persistence/fresh new-input reload.
ONE real-shaped invented complete profile (including preprocessing, one meta
gradient, prediction, persistence) with bounded localCPU/memory precedes card caps.
One preregistered invented learning packet with H-predictable patient mean/local
signal and an equal-H-independent-scale losing law can test learnability; freeze
its small budget before generation, preserve all outcomes, no law/seed rescue.

Return exact source/constructed-evidence pins and ALL writers/helpers/processes
STOP. No source acceptance or actual efficacy follows from constructed checks.
Root independently integrates before any NEW finite actual card. Final scientific
mainline is user-owned. D246 cross-role APPcreation count1/next5; routine subagents
do not count, root actual-compaction count12/review10/next15 unchanged.
