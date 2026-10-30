# D405 restricted count-core result

Status: PASS_RESTRICTED_MATHEMATICAL_CHECKS

Named prerequisite checks only; no real arrays, scientific fit, encoder, source-private refinement or benefit estimation.
Useful H-only native-ST prediction and >=20% real grouped gain remain UNPROVEN.

Shared product-NB emissions, linear H gates and all-parameter finite composite GEM are the implemented restricted core.
Current molecular documents additionally propose a source-private mean-conserving refinement, which this core does not implement.

Compute: 0.068534 seconds, CPU float64, one Torch thread. Prior attempts retained in JSON: 0.

- literal_component_enumeration_independent_NB_logpmf: PASS
- analytic_H_only_mean_known_mixture: PASS
- exact_posterior_normalization_and_missing_gene_marginal: PASS
- central_difference_full_frozen_composite_all_parameter_blocks: PASS
- one_preset_finite_GEM_step_independent_actual_observed_J: PASS
- input_contracts_and_training_query_boundary: PASS

Source read/execution/after hashes, frozen fixtures, settings, scalar independent evaluations and exact numerical errors are in d405_count_core_result.json.
NLL uses equal source means of vector losses; native MSE uses equal source means of observed-entry errors. No count-total normalization.
Source writes stopped before invocation. No production readiness, scientific efficacy, donor identity, global optimum or convergence is claimed.
