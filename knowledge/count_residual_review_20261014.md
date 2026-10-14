# Version 0.5 anchored-residual static review

2026-10-14. **No substantive defect requiring a source repair was found in the inspected path.** Scope: `residual_state`, its custom implicit backward, `anchor_to_direct()`, compact inference/query semantics and the three constructed residual tests. No real arrays, fitted checkpoints, per-node truth, fits, new numerical checks or downloads were opened/run. Only this report was written. Version 0.4 retains run01's adverse scientific result; version 0.5 is an unfitted repair.

## Reviewed identities

**Nonconstant-base offset and chain rule.** With base a(H), current loading Q and intercept beta, `infer()` passes `offset=beta_A+a@Q_A.T` into the centered kernel. Its solved variable is delta, with spatial/skew terms acting only on delta. It then stores `state=a+delta`; `query()` returns `(a+delta)@Q_requested.T+beta_requested`. Thus the compact implementation is algebraically eta0+Q*delta, including for a nonconstant base.

The offset and loading are differentiable arguments to the custom root. The backward returns separate coefficient VJPs to both, after holding the accepted delta fixed. The outer autograd graph therefore adds (i) Q's moment-direction/exponent contributions, (ii) Q's contribution through `a@Q_A.T`, and (iii) the base contribution through that offset and the residual drive. There is no detach on the base/offset construction. Holding the offset independent inside the custom partial derivative is correct because its upstream chain is preserved outside the custom Function. This matches the required composition, rather than confusing beta with eta0.

**Zero-map base-gradient identity.** Both residual-head weight and bias are initialized/reset to zero. Hence d(H)=0 as a function, and its Jacobian with respect to a is zero. At delta=0 the centered offset derivative is alpha*q*(lambda-lambda0)=0; direction/spatial/skew implicit contributions likewise vanish. The output and its base-parameter gradient therefore equal the ordinary base output/gradient at this configuration, while the residual head still receives its adjoint-mediated learning gradient. The custom root remains in the graph even when its forward terminates in zero Newton steps. This identity assumes the base/offsets lie in the solver's finite arithmetic domain; it is neither an optimizer-history identity nor a guarantee after residual learning.

**Base inheritance.** `anchor_to_direct()` accepts the intended `direct_mlp` -> `residual_state` pair, checks the common observation/prior/architecture fields, copies the compatible model tensors and scaler fitting groups, and zeros the residual map. It skips `_extra_state`, preserving the recipient's residual family contract. The copied tensors include the current descriptor/adapter, output intercept/context map, MLP, scaler, alpha, mu and drive transform. This is a model-value copy, not shared trainable storage or an optimizer-state transfer. The current compatible CPU/float64 construction has matching latent/parameter shapes. No unrecorded freeze of base parameters is performed; a future frozen-base study must explicitly set that training contract.

**State and numerical certificate semantics.** `QueryState.state` and `Prediction.state` are the total predictive coordinates a+delta for this family, not delta alone. `correction_state_norm` refers to delta. Nested solver residuals/error bounds refer to the delta root. Since a is evaluated explicitly and unchanged by solver approximation, the same residual/mu state bound and requested-loading log-mean bound also apply to the total prediction's numerical solve error. These bounds concern approximation to this model's root, not biological accuracy or causal state interpretation.

## Compact query behavior and check limits

Inference forms anchor offsets of size N-by-M and compact base/residual coordinates of size N-by-K. `beta` is an expanded section/gene view; the code does not materialize a full N-by-G base mean field before a query. Requested outputs allocate N-by-requested_genes as needed. Fixed decoder storage and coefficient computation still depend on G through G-by-K loadings and gene parameters; full-field export/training still incurs N-by-G work. The refinement therefore removes the unnecessary full base-field allocation without claiming gene-universe-independent total memory.

The three inspected tests cover exact nonconstant-base output preservation, initial base-gradient preservation/nonzero residual-head learning gradient, and nonzero residual-bias finite differences plus common-state queries. The last test does not independently finite-difference base/Q parameters at a nonzero correction; that chain's correctness above is a static autograd-composition deduction, supported by the separately established coefficient-VJP implementation. No new test run or enlarged validation campaign was required for this review.

Root reports the complete 52 constructed checks passing in 8.194 seconds, followed by the three residual checks passing in 1.604 seconds after the compact-query change. These are supplied computational receipts, not reviewer reruns or measured scientific benefit. The repair note appropriately preserves the 0.4 negative result and makes no held-out no-harm claim. No second real invocation is authorized or performed by this review.

## Source snapshot

Hashes identify the actual text reviewed; subsequent edits require their own ordinary integration check.

| File | SHA-256 |
|---|---|
| `src/virtualst/model.py` | `d02547ec49175537ac9b408038b089da12685754cdc75bb66577be48e1884d73` |
| `src/virtualst/solver.py` | `9d1ec8f46a09e6fa5257d4460291998a2586ee76802ea08d5ac45ab19f98cf63` |
| `tests/test_virtualst_residual.py` | `44e6cc4174594abcc496b4258e53851684b900ecb62c54e0a85019f7b99e5c90` |
| `knowledge/count_residual_repair_20261014.md` | `3136ef18d38fef71c08424a1a099815e4b6311fd94391b7b30e07e0a7e07fc72` |
