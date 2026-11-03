# Global-context ancestry and identifiable-response development

Status: reconstruction of an existing direction; OPEN_CONSTRUCTION. Admission 5cc7d0c6dcd8a768524f742e18e4b4028f922bdd98bb830580aac3b25acae3ea. No imports, model execution, patient data, network, or canonical edits.

## Direct answer

YES: fixed full-case H context, local response conditioned on that context, absolute amplitude learned in native units, and full-context-before-output-slicing already exist together in the native-image source. The earlier scale packet distinguished the proposal from D407's crop-level RFF but did not establish distinction from the older actual implementation. Its core should be called reconstruction/development of that existing direction, not a fresh candidate. The equations are not byte-identical, but the defining operation is already implemented. Existing work is a foundation to improve, not a veto.

## Exact operative ancestry

Paths below are relative to the sole repository.

| Ingredient | Actual source and operation | Evidence class and limits |
|---|---|---|
| Whole-case H context, not paired crop | `src/virtualst/native_image_learning/encoder.py:505–531`: contextual iterations pool `_moments(contextual, geometry.full_weights)`; `full=_moments(units,weights)` precedes capture summaries. | Implemented; actual production execution not established by this read. This directly defeats a claim that global scope is missing everywhere. |
| Local response depending on case context | `native_contextual.py:230–245`: state network receives local x, full summary s and component embedding. `:306–344`: response network concatenates x with expanded s, global mixture and basis depend on s. | Implemented nonlinear local/global conditioning, more general than a simple bilinear formula. |
| Shared global absolute amplitude | `amplitude_calibration.py`, `SharedLogAmplitude`, `normalized_amplitude`, `query_amplitude`; `native_amplitude_operation.py:193–199,445–472`. Bounded low-rank H-to-gene log amplitude uses `full_summary`; native prediction multiplies shape, amplitude and calibrated basis coefficients. Saved training log-RMS is reused, not query recentering. | Implemented full operation. Rank/bounds do not establish unseen-context identification. Unsupported genes bypass amplitude. |
| Native uncentered risk | `amplitude_calibration.py`, `native_statistics` and `calibrate_statistics`: weighted qbar squared, qbar*y, y squared produce the literal native quadratic with coefficient regularization. `native_amplitude_operation.py:212–293` differentiates global sufficient statistics and replays scene encoders. | Implemented finite learner. The operation can consume raw or surrogate training targets; raw-risk claims require raw target provenance. No assertion all historical runs used raw targets. |
| Full-field query consistency | `native_amplitude_operation.py:445–472`, `native_graph_operation.py`, `predict`: encode the full evidence, compute all outputs, then select native IDs. | Implemented. D405 result below independently records constructed subset equality; not a new scope-invariance contribution. |
| More expressive global/local interaction | `graph_response.py:252–275,307–308`: concatenated full/captured summaries affect receiver maps, gene queries, positive responses and neighborhood interactions. `native_graph_operation.py`, `statistics`: raw f enters native calibration with basis=1 and ell=0. | Implemented raw-response alternative; it already avoids normalized-shape-only output. Not proven scientifically beneficial by source existence. |
| Global H in training-only teacher | `crossfit_teacher.py`, `features_from_fresh_student:86`, `_fit_teacher`, `generate_crossfit_targets`: local/native moments and expanded full/capture summaries plus complementary RNA during fitting; group-excluded teachers; positive low-rank model; raw-unit masked risk; frozen surrogate target blend. | Implemented training-only teacher. Deployment is H-only student; teacher complementary RNA cannot be counted as query input. Metadata explicitly says biased surrogate risk and no full-H tower consistency proof. |
| Whole-field learned context | `work/research_hub_20261016/d405_countfield_context_v040.py`: `ContextNet.forward`/context blocks, `native_objective`, `refit_native`, `ContextNative.predict`. Full-domain contextual native response with fitting-only teacher. `d405_whole_tissue_operation_v040.md` develops conditional latent field and marginalized count-scale nuisance. | Implemented plus constructed tests. `d405_countfield_context_v040_result.json`: PASS_SHARED_TEACHER_ACTUAL_ADAPTER_ONLY, full-context subset equality, explicit constructed n2+n3/G3/K3 and no real scientific gain. `d405_countfield_whole_v040_result.json` records 105 constructed checks, not 105 biological validations. |
| Patient operator mixture | `work/research_hub_20261016/d407_patient_operator_v043f.py:61–108`: source-specific scalers/heads retained; equal arithmetic average of clipped source predictions at query. | Implemented source-operator ensemble, not a learned whole-query empirical-measure gate. Its real performance was not reverified here. |
| Crop distribution interaction | `d407_distribution_response_v045.py:133–182`: local/context RFF crossproducts and FE versus pooled gene design. | Implemented; prior packet and PLAN document real scientific negative. This turn did not reread full sealed results, so no new numeric claim. |

Read-depth qualification: amplitude_calibration.py and native_graph_operation.py were displayed in full; combined display of native_amplitude_operation.py/crossfit_teacher.py was truncated. Their load-bearing sections were recovered by targeted reads; remaining optimizer/validation lines were not exhaustively reread. Encoder/native_contextual/graph_response were targeted fresh reads only. D405 context source was function-indexed rather than completely read; constructed result headers were read. No complete 92-lineage audit, old scene_budget/molecular_native_measure source audit, or all seven parked-file audit is claimed. These limits do not weaken the direct YES, which is already supported by the actual amplitude consumer and its upstream full summary.

## What actually needs changing

A generic global head adds degrees of freedom that a small number of donors cannot identify. The changed joint must be its **prediction functional under unsupported global-context directions**, not another global head, extra pooled loss or batch-consistency rule. Source operator averaging fixes mixture weights by assumption; amplitude normalization fixes a scale gauge. Neither supplies missing donor-context information. A learned global gate with two source contexts has the same extrapolation ambiguity.

Take one gene's preactivation

  eta(x,z)=b+u^T a(x)+a(x)^T Bz.

For two fitting contexts z1,z2, choose any r with r^T(z2-z1)=0 and vector v. Set B'=B+v r^T and u'=u-v(r^T z1). Then

  eta'(x,z)-eta(x,z)=[a(x)^T v] r^T(z-z1).

Both fitting cases are exactly unchanged, at every possible local x. At a query zq outside their affine span the prediction can change. Applying softplus preserves equality on fitting cases and generally changes query predictions. Unlimited local spots, shared genes and exact native loss cannot remove this particular nullspace. Low rank also does not guarantee removal: the perturbation is rank one. Bounds may limit its size but do not identify it. With P contexts the same construction uses r orthogonal to span{zp-z1}; rank is at most P-1.

For a fixed finite linear design D whose rows concatenate 1, a, and z tensor a, an individual query functional dq is identified by fitting predictions iff Null(D) is contained in Null(dq), equivalently dq lies in Row(D). Full parameter identifiability requires full column rank after gauges and supported masks. Actual finite local support can create additional null directions beyond the global one. Each gene's missingness changes D. A shared-factor nonlinear learner needs its own global equivalence analysis; a local Jacobian rank condition alone is not global identification. A regularized unique minimizer is a selected extrapolation rule, not new empirical information.

## A substantive repair route and its cost

Define the fitting-context affine span S and its orthogonal projector P_S from H only. Restrict the context-dependent response to

  eta(x,z)=b+u^T a(x)+a(x)^T B P_S(z-z1).

Persist z1, P_S and all feature conventions; query is H-only, fixed-case pooling followed by the same projection. Set unsupported context directions to zero by explicit assumption. This removes the displayed ambiguity, not all design nullspaces. For the remaining supported design, choose a declared minimum-norm/ridge estimator and record that any query residual outside the full design row space is still prior-selected. With two donors S has dimension at most one: the model estimates a single global contrast modulation, not a general tissue-composition function.

A more scientifically useful extension is to decompose each query into supported and unsupported functional components and retain the baseline response for the latter, instead of letting an unconstrained global head invent an amplitude. This is a conservative identifiable-subspace construction, not evidence of benefit. Its concrete expected effect is reduced extrapolation variance when arbitrary global gates otherwise amplify donor-private fluctuations. It loses real signal when new biology lies outside S. An unrestricted global-context model and the original source-operator average are strong controls; neither may be weakened. This would be a changed learning/deployment rule relative to amplitude RMS normalization, source-head averaging and D407 crop FE. Before implementation, check older prediction-energy/null-coordinate and support controls for an exact prior equivalent; their calibration null columns are not automatically this global-context affine nullspace.

Alternative route: impose externally justified fixed global response directions or obtain additional independent contexts under future authorization. Fixed directions trade variance for assumption bias; more spots or artificial mixtures do not substitute for more donors. Local contrasts can constrain a(x)-dependent slopes within observed contexts, but cannot recover perpendicular global variation. Synthetic case mixing is particularly invalid when tissue context modulates the local molecular law.

Next mathematical completion: derive gene-mask-specific supported designs for the actual chosen compact representation and compare (i) fixed-span prediction, (ii) original amplitude/global gate, and (iii) equal source-operator averaging as linear functionals where possible. Produce exact conditions under which their predictions coincide and where the restricted estimator reduces worst-case unsupported-direction sensitivity. No new numerical experiment is warranted by this memo alone. This is constructive development of an existing direction, and its usefulness remains unproven.

