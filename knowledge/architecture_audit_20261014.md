# Architecture audit for the next VirtualST model

2026-10-14. Read-only source audit; root owns scientific design, project edits and Git. Requested dispatch: gpt-6.1-sol/ultra; independent runtime identity unavailable. No algorithm selection or scientific effectiveness follows from this report.

## Recommendation

Build one short, target-specific implementation path alongside the frozen historical programs: **cohort → observation → estimator → development run**. Concentrate mathematical innovation inside the estimator module. Reuse identity, support, label isolation, weighting and numerical-diagnostic behavior selectively; do not inherit the old marker-fraction target, response kernel, patient menu, gate, or consumed card. Start with one actual public cohort adapter, one strong direct estimator and one new estimator. Additional generalization earns its place only when a second real adapter needs it.

The map supports a new model or inference paradigm and does not presume D-RESPONSE is selected. A changed estimand replaces observation/estimator without rewriting identity and execution records.

## Fresh evidence

* Live HEAD when scanning: `4de0d57`; the worktree already contains root-owned planning/knowledge changes. No repository file was changed by this audit.
* `git log -60 --name-only -- src tests tools`: recent repeated code edits concentrate in `src/verify_project.py` (5) and `tools/project_knowledge.py` (3). The latest numerical families arrived as separate learner/data/runner/test packages; the 12 latest code-touching commits include new aligned (3,859 lines), guarded (2,809), and relative-risk repair (1,132) packages.
* Fresh AST/import parsing covers **195 tracked Python paths: 116 src + 79 tests**. Fresh SHA-256 comparison with `knowledge/asset_reuse_20261012.json` matches **195/195**, with no added/missing/changed path. This validates continued source identity of the old asset map; it does not repeat its scientific assessment.
* No `GLOSSARY.md` or `docs/adr/` exists. Use the research mandate and current decisions for domain meaning. The audit uses module/interface/depth/seam/adapter/leverage/locality as architecture vocabulary.
* No scientific module imported; no array/image/model opened; no fit/simulation/test executed. No network, install, server, deletion or Git mutation occurred.

## 1. Cohort module — Strong

**Evidence.** `feature_io.py:38-132` already hides hash/ZIP/header/byte-budget behavior; `171-202` keeps feature and label reads separate. But `17-18` imports training types and private training validators, making storage depend on the old learner. N1 and N3 have separate task branches (`155-288`). `m1_aligned_relation_data_v1.py:123-165` instead locks eight HER2ST groups, marker target, ROW and exact software; its reader also owns BFS tumor depth and the old report operator (`299-372`). `m1_guarded_mean_cached_data.py` has another provider (584 lines; AST only in this audit).

**Deepening.** One cohort module owns source pins, conservative source-group roles, immutable native ID order, bounded feature loading and purpose-specific truth access. Its interface can be `open_cohort(manifest) → cohort`, `cohort.image(case_id)`, `cohort.training(role)`; evaluator truth access remains outside predictor calls. The interface includes exact ID alignment, declared fit ancestry, allowed inputs, resource limits and failures. Reader internals must not depend on any candidate model or old baseline.

**Adapter / seam.** TSV and CSC-HDF5 already vary in the repository (`m1_her2st_data.py:27-68`, `m1_visium_reader.py:5-24`), so a data-format seam is real. Implement only the first needed adapter initially. Pinned caches need the new physical-scale/overlap contract.

**Depth / deletion test.** Removing this module redistributes joins, byte caps and role isolation. Leverage: models share an image-only case. Locality: repair an ID/format rule in one reader. Do not preserve forwarding wrappers merely because they exist.

## 2. Observation module — Strong

**Evidence.** `m1_visium_reader.py:13` requires exactly two stable markers and returns their summed count plus a library total. `m1_count_measurement.py:10-36` fixes SCALE=5000 and two-marker fraction arithmetic. `m1_her2st_data.py:17,63-68` has four fixed genes and a log1p-CP10k transformation. `m1_aligned_relation_data_v1.py:27-32,394-428` freezes yet another fraction target and floating arithmetic. These are valid historical contracts, but a general native captured-mean task cannot use them unchanged.

**Deepening.** Put the chosen assay/support/target semantics behind one observation interface, e.g. `compile_observation(native_assay, target_spec) → observed_target`. Include stable gene IDs, native support IDs, declared exposure/denominator, missingness and the target units. Target RNA never enters image cases. Keep raw count/fraction/log-expression/report units distinct; no universal target registry.

**Adapter / seam.** Raw counts and transformed fractions demonstrate real observation variation. Implement one chosen target adapter, reject mismatched estimator units and retain historical arithmetic.

**Depth / deletion test.** Removal spreads denominator, missingness and units across callers. Its small interface creates leverage for candidate/controls and locality for assay corrections; forwarding a large target dictionary through shallow helpers would fail this test.

## 3. Estimator module — Strong, after mathematical specification

**Evidence.** `m1_aligned_relation_v2.py:229-306` already concentrates fit-only scaling, patient-equal weights and baseline fitting. Its `predict:683-714` accepts image only and returns a complete native field; state packing/reconstruction is pure (`717-750`). Yet its interface freezes 768 embedding columns, four HER2 metadata columns, one fraction, a fixed random projection, arms and lambdas (`75-113,249-269,652-680`). `m1_count_controls.py:121-183` likewise implements binomial/fraction controls with report loss. These are reusable patterns and matched historical controls, not a new-model definition.

**Deepening.** Give the selected new model a small external interface: `fit(training_cases, method_spec) → fitted_model`; `predict(fitted_model, image_case) → prediction`; persistence may use pure `state/from_state`. The prediction carries ordered native support, gene/target identity, mean/output units, model identity and diagnostics. All learned preprocessing, objective, gene priors/query representation, geometry and inner optimization live behind this interface. If gene queries are required, declare their training/deployment source in method_spec; do not allow target-RNA-derived queries.

**Adapter / seam.** A strong direct estimator and the new estimator form two real adapters at the same seam, with identical lawful inputs, target and output. Reuse patient weighting and solving logic from `r0_readout.py:342-420` selectively. `fit_direct/predict_direct` in `m1_count_controls.py:215-248` predict reports, not a coherent native field, so keep them as report controls where the task matches; do not falsely make them a native-field adapter.

**Depth / deletion test.** Removal must spread the algorithm and fitted state. Leverage: replace the mechanism without editing tuning code. Locality: equations and numerical checks stay together. A factory over every historical arm adds no useful depth; the old response kernel is not a required parent class.

## 4. Development-run module — Strong, keep narrow

**Evidence.** Three runners expose similar Engine/preparation/model/predict/select structures: aligned V2 (520 lines), guarded V1 (579) and relative-risk V2 (392), with repeated snapshots, caches, caps and gate logic. Actual aligned source mixes scheduling with a fixed tuner and eight/six-group sets (`130-139,184-211`), model serialization (`284-322`), scoring before field persistence (`324-336`), runtime/call caps (`373-457`), a hard-coded historical ROW MSE (`482-484`) and old futility branching (`485-509`). No leakage finding is inferred; this is coupling to one frozen historical experiment.

**Deepening.** One new `run_development(run_spec, cohort, estimator) → run_record` owns the finite schedule, fit/tune roles, deterministic seeds, runtime/output caps, failure capture, model/prediction records and patient-level scoring. Save complete predictions with IDs/model pins before opening evaluator outcomes. The new endpoint and decision rule come from the new run_spec, not an old gate. Store unavailable and failed attempts explicitly. No dashboard/workflow engine/general plugin registry is needed.

**Adapter / seam.** Candidate/direct model adapters use one fixed schedule with equal tuning opportunity; no generic experiment language.

**Depth / deletion test.** Removal duplicates ordering/resource/failure behavior across two estimators. Leverage: one discriminator compares algorithms. Locality: execution repairs do not edit objectives. Delete new wrappers that add no behavior.

## Reuse and retention map

| Existing source | Use in next path | Keep out of the new default |
|---|---|---|
| `method_contract.py:31-186` | Input-key, source-group and fitted-ancestry invariants | Old role names need explicit mapping; supplied lineage does not prove identity |
| `feature_io.py:38-132` | Bounded no-pickle storage/ZIP/header checks | Imports of training/private helpers; N1/N3 task switches |
| `evidence_provenance.py:14-45` | Confined path and exact recorded-byte resolution | Archive-specific lookup is historical provenance, not model input selection |
| `frozen_kaiko_encoder.py:194-234,335-381` | Local pinned model load, crop normalization, exact cache IDs | Its nominal scale and unknown overlap require the new data contract; avoid eager re-encoding |
| `r0_readout.py:342-420` | Patient-section weights, weighted scaler/ridge and direct context baseline | Fixed historical panel and normalization must not define the new target |
| `m1_count_controls.py:29-41,121-248` | Same-information scaling/controls/analytic-gradient pattern when target matches | Fraction likelihood/report-only output is not raw captured-mean inference |
| `m1_aligned_relation_v2.py:717-750` | Pure model state pattern | Fixed old mechanism/menu/feature width/counters are historical |
| `run_m1_*`, old cards/results/tests | Replay, failure examples, matched historical controls | Active invocation queue, old budget, automatic mainline inheritance |

Retain negative evidence, source snapshots/results and exact historical paths. Change navigation and the new implementation path first; do not mass-move 195 files.

## Executable dependency order

1. **T0 — Root chooses one mathematical method contract.** Specify the useful output, native assay/support, lawful information and exact objective/inference behavior. This is the scientific input to architecture; no old algorithm is locked by this audit.
2. **T1 — Add only shared data types** in proposed `src/virtualst/contracts.py`: image case, observed target, prediction, fit/run identities. Avoid metadata-driven object graphs and subclass trees. Depends on T0.
3. **T2 — Add one needed cohort/observation adapter** in `src/virtualst/data.py` + `observation.py`; adapt the selected actual source, reuse pins/IDs/budgets and preserve historical readers. Depends on T1. A second source adapter is deferred until needed.
4. **T3 — Implement the new mathematical estimator** in `src/virtualst/model.py`; alongside it implement one strongest matched direct control under the same external interface. Candidate mathematics is the substantive development work. Depends on T0/T1; can proceed independently of a large download via the specified contract.
5. **T4 — Add one finite development invocation** in `src/virtualst/development.py`, depending on T2/T3. Keep one config, deterministic schedule, complete model/predictions, actual resource receipt and concise paired patient report. Do not revive old cards or inherit old numerical thresholds.
6. **T5 — After applicable implementation/compute authorization, exercise the changed interface**, then run the smallest genuine discriminator. Expand only on its result. Broad benchmarking/manuscript automation is downstream, not a prerequisite for writing the new model.

T1/T2/T4 support T3: actual new-model implementation and comparison take priority. Exact source hashes and full/selected/AST-only reading depths are in the companion JSON. The interface is the test surface: future checks exercise ID joins, label isolation, unit compatibility, fit-only preprocessing, state round-trip, objective behavior, persist-before-evaluate and preserved failures. Existing selected assertions were read, never run.