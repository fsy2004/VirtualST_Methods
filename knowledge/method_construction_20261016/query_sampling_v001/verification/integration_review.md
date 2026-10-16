# Query sampling v001: focused integration source review

Date: 2026-10-17. Reviewer: registered method-worker delegate `/root/sampling_integration_review`.

## Result and evidence boundary

No open correctness finding remains within this bounded source review after the four reported integration issues were repaired. This is a source-review result, not real-data acceptance, a novelty assessment, a scientific effect, or authorization for a new actual invocation. The root owns the constructed behavioral checks and final completion evidence; this reviewer executed no tests, numeric-data loading, scientific fit, Git operation, or old 88-check rerun.

The full frozen construction note was read, including Sections 7, 11 and 12. Its SHA256 is `4e553db1df08862e6cbbcd518fa978d397df7c4549d27167560674f66bc2d7a4`. Current `AGENTS.md`, the method-worker registry entry and the live model policy were read. Review scope is the new namespace and the imported guard contracts needed to understand its boundaries. All production sources were read only. This report is the reviewer's sole write.

## Reported issues and repair recheck

| Initial issue | Final source evidence |
|---|---|
| Successful actual runs returned CLI exit code 1 because the accepted status was `ACTUAL_COMPLETE` | `__main__.py` accepts the runner's `SAMPLING_ACTUAL_COMPLETE` |
| Helper/direct normal-equation residuals were recorded but never rejected | `learning.py` enforces fixed `1e-8` relative residual tolerance at both solves and model validation; the tolerance is persisted and present in release/runner options |
| Full-truth retrieval and design-risk scoring had no separate stage timing or per-stage cap | `runner.py:325` defines the scoring closure; `runner.py:349` executes `separate_full_truth_scoring:<case>` through the budget stage |
| Each hypothetical acquisition rehashed every source/input byte and every model/field artifact twice | `real_adapter.py:173` freezes a session snapshot, and sparse observations check only output/lease/start-marker/seal-receipt stat identities. Full byte verification remains around held decode, case predictions, first truth evaluation and case completion. The explicit `INTEGRITY_POLICY` describes the boundary |

The last repair is a point-in-time workflow guard. It makes no adversarial external-writer guarantee, and its documentation states that limitation. This review makes no measured runtime claim.

## Integration contracts checked

- The fixed raw estimator remains unclipped. Its generic difference/RB path uses the original uniform edge population and a frozen helper; unavailable endpoints are rejected rather than zero-filled, resampled or removed from the denominator.
- Packet partitioning is geometry-only, retains every original edge exactly once, and pads uniformly from original active vertices to `B=min(4,n_active)`. Padded SRS uses the same endpoint budget. `FiniteObservationDesign` computes conditional final-S rows using the declared history probabilities and uses those final rows for its covariance/risk construction.
- Helper training uses source-equal/ROI-uniform weights and exact acquisition probabilities, one common H scaler, within-ROI centered descriptors and the design's own risk. Ordinary and RB fits receive the same family and fixed penalty. The 52 columns are PCA8 endpoint means, absolute differences and lexicographic symmetric outer-product svec coordinates with sqrt(2) off-diagonal scaling.
- The direct compiler supplies the fixed 362 columns, original lattice slots, catalogue/observation masks, all six observed per-position gene values, all determinable observed edges, both RB scalar features and the frozen helper field. Its standardizer uses the original weighted training rows; its intercept is unscaled and unpenalized. Fitted helper stacking is explicit and fixed before held decode.
- The added census wrapper is internally matched: whole-design active-population census laws return the exact observed query in the raw arms, while the direct comparator returns exact T whenever its current S contains every active vertex. Auxiliary loss is zero only for a whole-design census, preserving the variable-cost unpadded ordinary parent. Direct census-state loss is zero with original mass retained, without renormalization; its scaler still uses all original training rows. All-census direct fitting explicitly records the unpenalized intercept's rank loss and minimum-norm zero coefficients.
- Actual intake reuses the pinned historical PCA8, validates its B-D H-input/case ancestry and producer identity, and does not load an old mean-head checkpoint or fit an automatic replacement transform. Inherited preparation/storage cost is disclosed separately from new fits.
- The runner freezes all models, helper fields, H contexts and geometry/acquisition plans before opening any held simulator. The adapter permits one held count decode per case. Fresh inference receives typed requested-S counts; no full truth matrix, arbitrary-ID callback or simulator/evaluator pointer is passed into an inference function.
- Case prediction arrays and their receipt are persisted and hashed before the separate evaluator returns full edge truth. The evaluator verifies the corresponding prediction artifact. Acquisition replicates carry no target-derived fit state between masks. The budget is explicitly per hypothetical acquisition, while the simulator's full enumeration and single decode are separate computation.
- New fitting objects are recorded through completion callbacks before the post-stage resource check. New closed solves, learned components, inherited PCA cost, decode, predictions and separate scoring are distinguishable. Total wall/resource accounting includes the surrounding workflow.
- A1 and original unavailable ROIs remain represented in coverage; original active support requirements and six-gene/count units remain intact. The output is a fresh owned sampling invocation, with no reuse of the old pilot output path.

## Settled source pins

All paths below are relative to the sole repository. Pins were read after the root's all-writer-stopped settlement notice.

| Path under `src/virtualst/method_construction_20261016/query_sampling_v001/` | Bytes | SHA256 |
|---|---:|---|
| `__init__.py` | 88 | `9dd51076da20a934c1287a46a528ae68d53a13d2cc0b6b6c2d277bfcc8b19601` |
| `__main__.py` | 1961 | `21e5a93257038fb6e86c253ab7d529faafaaf2cf4fb2676654eba91d814565f7` |
| `features.py` | 27710 | `3baa151442d110f6ade2d75b19e08069ccb28a0c6a158d2fb326559fd9747be0` |
| `geometry.py` | 27477 | `c0a5776978708931515a082651674438659a8c12f066adb56f56448d7adb725a` |
| `inference.py` | 20242 | `c8118de61449ab3be9fb4f3b72af8db84b02487beeb1ff65c1b1dafa391d2642` |
| `learning.py` | 46430 | `c352f919eab4730e1c9a79a6ab989af698e7b19841f9b6b2f2d1a2c749e13018` |
| `packet.py` | 8553 | `a1f6492f335fc0edc0a31d14d69d324b85a6134d78442d21ec0c5518b52c4b20` |
| `real_adapter.py` | 19629 | `952b754067f0794064f5585e4f707aa76f85f4a8a5b94be2b3f762bfeea8b016` |
| `release.py` | 11044 | `f9f6217befd1edb0ddad7d59f0ffdda40eccc9eb3d04a63c978bbf475f029362` |
| `runner.py` | 26241 | `3a18b8ebdd1978bc32a3c902b0972c0f38dad7bfe8989faac59bb610744d66d3` |

## Remaining limits

Behavioral checks and final source-closure pinning belong to the root's completion record. The review did not independently establish that unrelated or historical files were globally unchanged, because Git was outside its scope. No real features/counts were opened, so no scientific accuracy, true resource consumption, physical assay cost or independent-patient generalization is established. The constructor's existing adaptive-case and provenance limitations remain.
