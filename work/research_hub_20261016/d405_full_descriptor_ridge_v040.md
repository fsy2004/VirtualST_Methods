# D405 direct full-descriptor native ridge reference

Status: **constructed reference API; both full goals ACTIVE_UNPROVEN**.
No real fitting, original prefix/RNA arrays, held H or held scores were accessed.
Only the explicitly authorized original image-only fourteen tail tensors were
read and verified by `load_original14`.

## Operation and APIs

`fit_full_descriptor_ridge(fields, contract, shared_original_front, ridge=...)`
accepts actual full-H training fields and the original shared normalization
front. The tail must exactly equal ORIGINAL14, while this arm freezes it. It
calls actual `FullHEncoder.derived` on complete local197 and context197 roles;
the result is original shared-tail weighted local mean768/std768, context
CLS768, geometry2 and RGB6, totaling2312. The saved original source-equal
normalization is reused unchanged and must match the exact fitting H signatures.
The default declared `whole_field_relative_xy` adds the existing H-only centered
and whole-field-max-scaled XY, giving2314 features. `position_mode='none'` is an
explicit2312 alternative. No random projection or pooled768 facade is used.
Random frontend projection/context parameters exist in the reused frontend class
but are never called and are omitted from saved state.

`solve_masked_ridge(X, counts, observed, source_ids, ridge=...)` is an independent
native-head implementation. For S sources and G panel genes,

`w_ng = observed_ng / (S * total_observed_entries_in_source(n))`

`F = sum_ng w_ng (y_ng-b_g-X_n beta_g)^2 + (ridge/G) sum_g ||beta_g||^2`.

Observed zeros contribute; masked NaNs do not. Intercept is unpenalized. Every
native H row is encoded, including rows with no observed counts. Every reported
gene must have at least one observed measurement; every source must have observed
entries. Otherwise fail closed, without dropping genes/sources. Caller supplies
one fixed positive finite numeric ridge; there is no data-driven lambda search.

For each distinct mask, weighted centering eliminates the intercept:
`Z=sqrt(w)*(X-weighted_mean_X)`, `T=sqrt(w)*(Y-weighted_mean_Y)`.
The primal solution is `(Z'Z+lambda I)^-1 Z'T`; the dual solution is
`Z'(ZZ'+lambda I)^-1 T`. Auto uses dual for fewer observed rows than dimensions,
otherwise primal. Identical masks share one Cholesky factor and output columns
are chunked. Two-axis advanced indexing materializes only observed-rows times
gene-chunk count values, without an intermediate observed-rows times full-panel
count copy. There is no default independent d-cubed solve per gene. Worst-case
unique masks still require separate factorizations of dimension min(n_observed,d);
actual mask count, solve dimensions and factorization work are reported. Positive
ridge supports rank-deficient X. Cholesky/nonfinite failures return no predictor.

`model.predict(new_full_H, target_ids=None)` accepts H only, derives all native
nodes, evaluates all panel genes, clips negative predictions to zero, then slices
by requested native support IDs. Clipping changes deployed predictions but does
not alter the fitting objective. Query requires the same raw recipe. It never
accepts RNA or an old pooled feature field.

`model.state()` / `FullDescriptorRidge.from_state(state)` store ORIGINAL14,
original provenance/config/scaler, declared positions, ordered panel, slopes,
intercept, compact fitting provenance and accounting. They omit training count
arrays, raw tokens and training feature matrices. State is compatible with
`torch.save` then `torch.load(weights_only=True)`. It reconstructs the same
frozen original frontend. The caller owns artifact-path and study-seal policy.
There is no artifact byte cap in this API. A caller must budget for
`8*d*G` slope bytes plus original14 weights and other state; at2314x13538,
slopes alone occupy250,615,456 bytes. An inherited256MiB total-state cap is
insufficient; use an explicit size-aware admission policy such as512MiB for
that panel, without claiming an actual full-panel save was executed here.

This is a strong simple frozen-original full-information linear reference.
It does not replace a trained full-H comparator or establish which is better.

## Constructed evidence

`python -m work.research_hub_20261016.d405_full_descriptor_ridge_v040_check`
passed19 properties in3.09s measured checker time on CPU after the chunk-indexing
repair, below180s. Independent
primal/dual and augmented weighted normal-equation solutions agree for uneven
masks/source entries, an all-zero gene and an unpenalized constant intercept.
The actual ORIGINAL14/full197 adapter, unchanged saved original normalization,
H-only new-input native query/slicing, weights-only persistence, zero clipping,
and original-tail/pooled-facade rejection are exercised. Two initial failures
(an overly exact floating assertion and the qualification buffer in state_dict)
and their repairs are retained in the result receipt. No real effect or ranking
is inferred from these contracts.
