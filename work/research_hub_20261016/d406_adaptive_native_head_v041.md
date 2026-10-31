# Adaptive native head V041

Status: implemented and synthetically checked; root integration pending. Sole
write scope was this document, the new module, checker and result JSON. The module
does not import/read Count, G, Q, model types, real data or prepared tensors.
Both full scientific goals remain **ACTIVE_UNPROVEN**. This supplies only a
fixed-feature conditional convex solver and software evidence.

## Interface and adapters

```python
from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head
# adaptive_native_head is an identical exported alias.
coefficients, summary = refit_native_head(
    features, counts, masks, source_ids, source_weights,
    ridge=native_ridge, upper=native_upper, gene_block=64,
    initial=None, warm=None, max_sweeps=4096, control=None,
    raw_risk_scale=None,
)
```

The four sequences align fields. `features[f]` is a nonempty CPU float64
strided `[N_f,K]` finite nonnegative simplex tensor (row sum absolute tolerance
1e-10); `counts[f]` is CPU float64 `[N_f,G]`; `masks[f]` is CPU bool of the same
shape. Noncontiguous strided tensors are accepted. Observed counts must be
finite and nonnegative, including observed zero. False-mask values are ignored
and may be NaN; infinity is rejected. Every reported gene needs observations.
`source_ids[f]` indexes the supplied positive finite original entry weights.
Repeated source IDs keep the same entry weight; no field/per-gene renormalization
occurs. Other valid source weights in the mapping do not alter the problem.

`ridge` means original `native_ridge`, with effective penalty `ridge/G`.
`upper` is the positive finite bound; all coefficients lie in `[0,upper]`.
`initial` and `warm` are mutually exclusive feasible CPU64 `[K,G]` tensors;
they are cloned, never mutated. Without either, the initial incumbent is zero.
Returned coefficients are CPU64 `[K,G]`, detached under no_grad.

Count/G adapters should first compute their lawful fixed H-only features using
their own existing controllers and then pass, schematically:

```python
features = gammas   # caller-computed exact fixed features, not recomputed here
counts = [f.y for f in fields]
masks = [f.mask for f in fields]
source_ids = [f.source for f in fields]
# source_weights is the unchanged original per-source entry-weight mapping
```

Caller owns atomic acceptance of the complete `(coefficients, summary)`. No
caller source was changed here. Module and certificate use canonical package
imports from sole repository ROOT; no script-directory sys.path workaround.

## Exact objective and stopping

For every gene, the operator builds the original masked objective
`sum_f,n weight[source_f] * mask[f,n,g] * (z[f,n] @ a_g-y[f,n,g])^2
+ (ridge/G) * ||a_g||^2`. All genes, masks, observed zeros and source weights
are preserved. Reference math was retrieved using immutable Git
`1ad65b5d51652b9d38cbeb6e5b4e93ed2165a41d:work/research_hub_20261016/d405_countfield_whole_v040.py`,
SHA256 `0d02c7b18083d45db65a950db4bff28d5f8eba25ad0e6e2609c31be3a18d885a`.
Live C/G were deliberately not read during concurrent ownership.

The existing `quadratic_box_certificate` is imported unchanged; its SHA256 is
`a5bf44d4492332030662c0493dd8115e1918a86cea9b7bde9659fd70a54e3f13`.
Its floating guards and conditional-only limitations still apply.

The original feasible unconstrained solve competes with zero/warm/initial using
the same expanded quadratic. Singular solves retain the incumbent. Certificate
probe zero happens immediately, before any projected-gradient sweep. Adequate
direct or warm solutions return zero sweeps. Otherwise the SAME fixed quadratic
uses monotone feasible projected-gradient sweeps and checks at 4,8,16,...4096,
also checking exactly at any smaller requested cap. `max_sweeps` is an integer
in [0,4096]; it changes finite work, never numerical acceptance.

Each block retains the original stronger early-exit conjunction:
aggregate guarded bound/reference energy <=1e-4; worst gene <=1e-3; block sum
guarded bound <=1e-3 * rawRiskScale * block_genes/G. The complete return requires
all three ORIGINAL global criteria: `U/E<=1e-4`, worst output <=1e-3 and
`U<=1e-3*rawRiskScale`. Blocks that exhaust a cap are still fully measured;
final global adequacy decides return. There is no partial-head return or salvage.

`rawRiskScale=max(1, weighted SSE of the weighted per-gene constant predictor)`
is computed by direct masked residuals, avoiding cancellation, in gene blocks.
An optional supplied `raw_risk_scale` is recomputed and checked (relative/absolute
tolerance 1e-10); the recomputed value governs. This option is a consistency
assertion, not a computation cache or alternate loss scale.

Controller uses `check(phase)` and `stop('HEAD_INCOMPLETE','native.head',summary)`.
Cancellation exceptions propagate. If a stop callback unexpectedly returns,
`HeadIncomplete` still raises and carries `.summary`, never coefficients.
Without a controller, incomplete heads also raise `HeadIncomplete`.

## Summary contract and work

Compatibility keys retained for C/G consumers: `outputs`, `observed_entries`,
`guarded_excess_upper_bound`, `reference_energy`, `maximum_output_normalized`,
`effective_penalty`, `scope`, `raw_risk_scale`, `aggregate_normalized`,
`worst_blocks` (gene_index/ratio), `sweeps`, `declared_sweep_cap`, `status`.
Status is exactly HEAD_ADEQUATE or HEAD_INCOMPLETE. `scope` stays conditional.

`blocks` covers each [begin,end) with observed-entry coverage, effective sweep
count, exact certificate probe schedule, selected direct-solve candidates,
accepted per-gene projected updates, sum U/E, normalized aggregate, normalized
worst-gene ID/U/E and maximum raw-bound gene ID/U. Global additions expose
`worst_gene_index`, `total_sweeps`, `certificate_calls`, `direct_solve_batches`,
`quadratic_gene_sweeps`. These describe nested numerical work, not model fits
or scientific endpoints. Block size may alter approximate iterates and work;
every returned result satisfies the unchanged global certificate.

## Verification

From repository ROOT, command:
`python -B -m work.research_hub_20261016.d406_adaptive_native_head_v041_check`.
Final result JSON records exact tested module/checker hashes and immutable-source
checks. Twenty-two constructed checks passed in 3.641 seconds measured inside
the checker, one CPU thread (process launch/import approximately 7.6 seconds).
The added check imports the canonical package in a fresh subprocess from ROOT
with PYTHONPATH containing ROOT only. Prior 21-check PASS evidence (earlier
module/checker source hashes and 0.375-second runtime) is retained verbatim under
`prior_source_scoped_evidence` in the refreshed result JSON.
No model fit, original data, resource job, download, install or server action.

Independent K=2/3 exhaustive active-set enumeration evaluates direct weighted
masked SSE plus ridge, and checks the actual optimum gap against returned U.
Checks cover all global thresholds, bounded direct solve zero sweeps, constrained
oracle warm zero sweeps, weights/ridge scaling, partition/source-field splitting,
observed zero, missing NaN/false-mask value invariance, rank-deficient ridge-zero,
strided inputs, declared dtype/layout guards, adaptive schedule [0,4], exact
non-power-of-two cap [0,1], cap failure through returning stop callback, and
cancellation after the first gene block without partial return.

No actual-data speedup or all-model adequacy is claimed. Root must integrate
only after concurrent source owners stop and validate the integrated seam.
