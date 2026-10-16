# Compile independent count-allocation bands into a fixed checkpoint row space

2026-10-16. Complete cost-oriented estimator mathematics and implementation
contract. Owned files: this note and
`literature/teaching_iteration_20261016/compiled_band_sources.jsonl`.
No earlier source, array, fitting result or frozen record was changed. This
delegate inspected source and derived arithmetic; it performed no scientific fit
or scientific-array intake. Key reasoning requested gpt-6-astra/ultra, no fallback;
independent runtime attestation is unavailable.

**Latest user steering:** percentage-level local increments are insufficient;
study the actual increments and capabilities of methodological papers first.
Root has stopped the proposed compiled-cost freeze/run. This construction and
its source implementation are preserved **unfit**; the exploratory screen below
is a historical proposal, not an active execution authorization or achieved result.

## Decision from the actual minimum test

**Preserve the independent-band checkpoint's initial function, then continue
learning in the complete row space of its stacked first-layer matrices. Compile
fixed image inputs once and merge the factorization for ordinary deployment.**
This is one changed cost/estimation mechanism, tested against the same checkpoint
with equally cached full-dimensional inputs. Rank selection, new teacher labels,
new images and another coarse-supervision attempt are unnecessary.

Root reports the minimum test COMPLETE: IF0.621609215438, IC0.651032392508,
SF0.635145306022, SC0.652740420567 and frozen all-fine tree0.650151349536.
IC loses IF by4.733% in all four sources; its0.2617% aggregate improvement over
SC favors only two sources, failing the preset useful-coarse-signal screen.
The100-update/5-object invocation persisted20fields before truth, with no failed
arm/retry,255.9459682seconds and768417792bytes sampled RSS. No CRC acquisition or
step/rank rescue follows.

IF's favorable direction over SF appears in all four sources for native deviance,
count MSE and graph error; its additional fit took11.4957seconds versus25.8528.
IF nevertheless has1187872parameters, about ten times the earlier118456-parameter
allocation model. Its4.39% aggregate gain over the old full-fine tree is not an
isolated architecture/efficiency effect. The present construction addresses the
large independent-band first layers while retaining the useful starting field.
These outcome facts were communicated by root, not independently recomputed here.

## 1. Exact checkpoint construction

For band b, write the existing preactivation and program output as

```
t_b(x) = W_b x + a_b,               W_b in R^(H x D)
h_b(x) = U_b SiLU(t_b(x)),          U_b in R^(K x H).
```

The input x concatenates fixed pooled child features, fixed pooled parent
features and the two geometry log ratios. Gene contrasts, conservative tree
probabilities, root mass and native count objective retain their current meaning.
Start from the exact **common fine20 checkpoint**, not the subsequently fitted
IF40 model. This preserves the same extra20-update opportunity for both arms.

Stack all B first-layer weight matrices, including an initialized band without
fine fitting evidence, and compute one full thin SVD:

```
W_stack = vertical_concat_b W_b                 # m x D, m=B*H
W_stack = U diag(s) V                           # r=min(m,D), V is r x D
V V^T = I_r
C_b,0 = W_b V^T
W_b,0 = C_b,0 V.
```

Retain **all r returned right-singular vectors**. r is the thin-SVD ambient
dimension, not an estimated numerical rank. Even zero singular directions are
retained; there is no cutoff, rank grid or data-dependent truncation rule. If
W_stack is rank deficient, the returned complement may be nonunique but still
contains its row space. Record and persist the exact V rather than recomputing it.

The candidate first layer is C_b V x+a_b. V becomes a frozen buffer; each C_b,
bias a_b, output projection U_b, gene contrasts and the root head remain independently
trainable. Biases are not appended to the SVD. At initialization all preactivations,
split probabilities and native means equal the checkpoint in exact arithmetic,
for every legal H input, not just the fitting examples. Finite arithmetic needs
reported reconstruction and output tolerances. With residual E_b=W_b-C_bV,
the preactivation error obeys ||E_b x||<=||E_b||_F||x||; a fixed output tolerance
on inspected cases is not a universal floating-point bound for arbitrary inputs.

The current implementation uses C_b=W_b V^T and dense projected caches. It checks
maximum weight, log-mean and log-split errors against its declared1e-12 absolute
tolerance, with nonfinite/failure handling. No alternative SVD or hidden clipping
is selected after failure. The fixed basis has A/B supervised checkpoint ancestry
and the same A-D H-only preprocessing ancestry. Untrained band9 contributes its
seeded initial rows; do not describe every retained direction as RNA-learned.

## 2. Changed future optimization and exact isolation

After initialization, this is a restricted nonlinear mean learner:

```
W_b in {C V : C in R^(H x r)}.
```

It preserves the starting function, not the unrestricted future optimum. For the
same downstream native count loss, if G_b=dL/dW_b then

```
dL/dC_b = G_b V^T
plain-SGD induced dW_b = -eta G_b V^T V.
```

Thus ordinary Euclidean SGD would project the full first-layer gradient onto
the fixed row space. **Coordinatewise Adam on C is not projected Adam on W.**
Even with r=D and an orthogonal coordinate change, Adam generally changes the
trajectory. For example, rotate two coordinates by45degrees and take full gradient
(1,0). An ideal first sign-normalized Adam step maps back with magnitude sqrt(2)
along that axis, while full-coordinate Adam has magnitude1. Small epsilon changes
the numbers, not the non-equivalence. The selected method uses fresh AdamW with
weight decay0 in both arms and records this optimization difference explicitly.

The frozen V shares allowed input directions without sharing trainable band
parameters. An inactive C_b, a_b, U_b and gene-contrast block can remain exactly
fixed under the same grad=None contract. Its entire conditional function then
remains fixed on every lawful image. The root/ancestor masses may still change
absolute finer means. Refitting V, the dictionary/scaler, or any shared trainable
feature path would invalidate that protection and the cache, and is forbidden.

This is not the earlier0.7 score-curvature ALS correction or0.8 nuclear-ball
Frank-Wolfe operator. Those learned a log-mean correction or output operator from
response scores and singular directions. Here the object being compiled is the
input row space of nonlinear independent first layers at an existing checkpoint.
There is no convexity, oracle gap, new RNA basis or local quadratic-risk claim.
It is not Nyström kernel landmark approximation. A random r-dimensional basis
would not in general preserve this checkpoint without an additional residual
construction; no such extra arm is included.

## 3. Compile fixed image work in both arms

Compute the existing dictionary and exact bottom-up region means once per fitting
case. Construct each band input X_b in the same node order and floating-point
arithmetic convention as the original source. Cache the fixed root input too.

```
full arm:   cache X_b;           train W_b X_b^T + a_b
basis arm:  cache Z_b=X_b V^T;   train C_b Z_b^T + a_b.
```

Caches bind case/source, complete support and topology, geometry bands, feature
producer/content, ordered panel, dictionary/offset and basis identity. They
contain no current case RNA values. The frozen basis contains lawful training
information through the checkpoint; it is not independent of all training RNA.
Only original A/B raw fine observations and masks enter the continued score.

Both arms retain the same source/section weighting and fixed observed descendant-
atom denominator. Use the same fresh optimizer, initialization, update order,
step count and finite arithmetic checks. Thus ordinary fixed-input caching is a
controlled computation change, not an advantage granted only to the candidate.
Cached full weights should reproduce the prior IF20 continuation within recorded
roundoff. A material disagreement must be resolved before attributing cost or
quality differences to the subspace.

Actual minimal interfaces in the new implementation:

```
initialize_compiled(common_fine_checkpoint, parameterization='full'|'basis', ...)
    -> initialized CompiledBandField + initialization receipts in report
model.cache_image(case) -> detached identity-bound BandImageCache
fit_compiled(common_fine_checkpoint, exact_original_fine_pairs,
             parameterization, steps=20, ...) -> sealed fitted field
model.infer(case); model.query(state, genes, node_queries=None)
model.save(path); CompiledBandField.load(path, expected_sha256=...)
```

The original fine supervision hash must match; a new RNA source is not admitted
through this cost experiment. Persist C,V,bias/head/root state, the exact base
checkpoint identity, SVD convention/dimension, H/RNA ancestry and measured costs.
No reconstructed full W is stored redundantly as an independent fitted parameter.

## 4. Merge for ordinary inference

After fitting, compose W_b^deploy=C_b V once and use the original full-input
forward graph. This avoids performing the r-dimensional projection separately
for every deployed edge. Cache those derived weights outside persistent state,
keyed to the sealed model content identity. Clear them on fitting, parameter
change or load; validate the model before serving a cached result. Reload can
recompose deterministically to its numerical tolerance.

The merged forward has the same arithmetic structure as the full-band model;
faster inference is not claimed. A training-state artifact retains V and C, so
smaller trainable count does not imply a smaller saved model. A separate lean
deployment-only export is outside this first implementation.

## 5. Cost ledger and plausible break-even boundary

For the supplied dimensions B10,H24,D4676,r240, the band first-layer trainables
change from1122240 to57600. Including unchanged modules, total trainables change
from1187872 to123232. Frozen V adds1122240 entries. These are source-dimension
arithmetic, not new fitted counts.

| Payload/working component | Full | Basis |
|---|---:|---:|
| Trainable parameters | 1187872 | 123232 |
| Float64 trainable+basis payload, before dictionary/metadata | 9502976B | 9963776B |
| Ideal weights+gradient+2Adam moments, with frozen basis | 38011904B | 12921344B |
| A/B split-input cache alone, E1282 edges | 47957056B | 2461440B |
| Extra merged inference weights retained alongside training state | 0 | 8977920B |

The table excludes temporary SVD workspaces, library/allocator overhead, tensors
for the count score, metadata and inherited checkpoint references. Measured peak
RSS remains authoritative. The candidate artifact is slightly larger in this
parameter payload accounting; its intended gain is continued fitting work/state.

Approximate leading multiplication counts for fixed inputs are

```
full first-layer forward+weight-gradient per step: 2*E*D*H
basis counterpart:                              2*E*r*H
dense cache projection:                         E*D*r
one deployment composition:                     B*H*r*D
thin SVD:                                      O(D*(B*H)^2), when B*H<=D.
```

Here forward+weight-gradient counts omit input backprop because H inputs are
fixed. Other layers, count outputs and tree work remain. For A/B E1282, the
first-layer counts are287742336 versus14768640 per update. Dense projection costs
1438711680 multiplications and one composition269337600. The projection-plus-
one-composition arithmetic alone is recovered after about6.26updates; this
**excludes** SVD, coefficient initialization, reconstruction checks, other work
and hardware effects. It is not a runtime prediction. Current C=W V^T adds an
initialization matrix product and the checks add their own work; measure all of it.

Time each additional fit from initialization through cache construction,
20updates and final inference composition/sealing. Include SVD and its numerical
checks. Give the full arm its own equally charged cache. Report common fine20
training and existing encoder costs separately: a2x reduction in the additional
stage is not2x from-scratch or whole-pipeline speed. The same host/thread policy,
timer boundary and invocation order must be recorded.

## 6. Established transfer and task-specific construction

One targeted query located LoRA-FA. The current primary PDF is
arXiv2308.03303v3,9May2026; Sections3-5 and Table1 were read, not the full
experiments or appendix proofs. Its useful mechanism freezes an input projection
and trains the output factor, reducing required activation storage. Our fixed
H&E dictionary permits caching that projection across optimization steps; the
whole checkpoint row space supplies an exact initialization, independent band
coefficients preserve the conditional-function separation, and inference merges
back to ordinary weights. [Primary version](https://arxiv.org/pdf/2308.03303v3).

No universal expressivity claim from freezing one full-rank factor is imported.
Two full-column-rank matrices need not have the same column space: e1 and e2 in
R2 cannot represent one another by scalar rescaling. Our initial equality is
instead proved by the specifically constructed containing row space. Likewise,
orthonormality simplifies a Euclidean gradient projection but supplies no Adam
trajectory or scientific-accuracy guarantee. This is established linear algebra
and fixed-factor adaptation specialized to the measured task bottleneck, not a
new general theorem or a field-wide novelty claim.

Two equivalent compiler simplifications were derived and communicated but are
**not in the handed-over first core**: C_stack=U*singular_values can avoid the
redundant W_stack V^T initialization product; and splitting V into child/parent/
ratio blocks permits projecting fixed leaf features before linear tree pooling.
The latter uses mean(V_child phi) and mean(V_parent phi), producing the same Z
with roughly half the dense projection work. They are future computation-only
repairs if a measured bottleneck warrants them, not extra learner candidates,
implemented speedups or automatically appended runs. Current cost attribution
must describe the actual dense-cache implementation.

## 7. One finite discriminator and interpretation

Root's prospective design is two additional20-update fits from the same saved
fine20 checkpoint: cached full and cached basis, plus frozen IF fields as a
reproduction reference. It supplies12planned prediction fields before held-out
truth. No new download or scientific input is needed. The owner-maintained
protocol controls exact freeze, resource ceilings and the current tolerances.

The proposed cost/quality screen requires at least2x faster **end-to-end additional
fitting** than cached full, aggregate native deviance at most1% worse, at least
three of four source deviations at most1% worse, and no source more than5% worse.
Report all source native/count-MSE/graph errors and compilation/buffer costs.
This is an exploratory engineering/scientific continuation screen on adaptive
data, not a significance or generalization test.

If the basis loses the quality or amortized-time bound, preserve that failure
without rank/epoch rescue. If both cached models substantially accelerate the
old IF computation but basis adds no useful benefit, credit the fixed-input
compiler rather than the subspace. If the screen passes, the supported result is
cheaper continued fitting of this predictor at the measured quality boundary;
unknown-source accuracy, biological programs and physical resolution do not
follow. Public CRC acquisition remains deferred under the user's minimal-first
instruction.
