# Exact F/Q accepted-postobjective encoder graph reuse

2026-10-29. **AUTHORED_UNEXECUTED.** Owned source is only
`src/virtualst/native_image_learning/function_fit.py`; this report and the new
`check_function_graph_reuse.py` are the other owned files. No scientific import,
tensor/header/prefix/count/weight read, checker, fit or resource measurement was
executed while implementing this source. Root owns wrappers, protocol, canonical
records and Git; the M/K7 author owns `native_fit.py`.

## Actual callable change

`FunctionSchedule.max_retained_encoder_scenes` accepts integer0 through4, default0.
The baseline retains the prior serial encoder replay. A proposed value4 means
first four canonical fitting scenes, bounded by the actual scene count; its real
memory and timing remain unmeasured here. It does not assert four graphs fit.

`_evaluate_no_grad(..., retain_encoder_graphs=False)` still uses exactly the
existing grad-enabled complete-scene encoder/features dispatch and detached
kernel-space objective calculation. When explicitly enabled, `_feature_cache`
also retains the selected first-K live feature roots. The initial evaluation
retains none. The fitter enables retention only for a nonfinal candidate
postobjective, and only a successfully committed candidate becomes the next
accepted cache. Final postobjective verification still runs, with the same
numerical dispatch, but retains no future roots.

`FunctionFeatureCache.encoder_graphs` is a volatile `AcceptedEncoderGraphs` owner,
separate from detached complete-scene contexts/features. It is not attached to
the model/predictor or placed in either deployment/training payload. Its
`__getstate__` explicitly refuses serialization/deepcopy. Predictor/training save
construct their previous explicit tensor/metadata payloads; those payloads never
include the feature cache. No verified trainer-resume interface is introduced.

## Whole derivative and consumption order

At fixed accepted parameters, write `X_j=features(encoder_theta(H_j))`, `Z=P X`,
and `J=sum_j ell_j(X_j,Z;psi)+Omega(theta,psi)`. The kernel-space leaf backwards
remain unchanged. Every data term contributes to the direct nonencoder gradient,
its feature covector and the common anchor covector. The complete anchor covector
is accumulated over ALL scene data terms before additive scatter into feature
rows. Repeated rows use `+=`, rather than overwrite.

Only then does canonical scene-order encoder adjoint consumption begin. A
selected root receives the final complete feature-plus-anchor covector in one
backward. Unselected scenes follow the original full-scene encoder replay and
unchanged `anchor_replay_rtol/atol` comparison. Because the selected roots are the
FIRST K scenes, no unselected replay begins while a later selected graph remains
live, and parameter-gradient accumulation order stays canonical. All global
summary, neighbor, local/context and selected-anchor derivatives remain present.
F KL or independent-Q coefficient ridge is added once after scene adjoints.
No `retain_graph=True`, truncated domain, frozen image tail, changed precision,
new objective, smaller gene panel or reduced fitting opportunity is introduced.

The retained graph saves only its next otherwise redundant encoder forward.
Nonreentrant local-checkpoint recomputation, encoder backward, kernel factors,
all direct/anchor gradients and terminal verification remain actual work.

## Ownership, deterministic state and failure lifecycle

Graph state is `LIVE -> IN_USE -> CONSUMED`, with `INVALID` on failure or an
explicit lifecycle boundary. Each selected root is removed from the root owner
BEFORE its backward, and its canonical scene index is recorded. Second use,
concurrent-use status and stale state reject before data work. Every normal or
failed gradient attempt drops all remaining roots in `finally`. Before any
optimizer mutation, before rollback and at fitter exit the caches are explicitly
invalidated. Failed postobjective evaluation also invalidates roots inside its
own wrapper, including the case where it cannot return a cache. A candidate
snapshot/source/deadline failure invalidates its already returned proposed cache
before restoring the accepted parameters/optimizer. Rollback never uses a tape
as state storage, and no old/new graph generations span optimizer mutation.

Semantic guards record model instance, every named parameter and buffer tensor
identity/version/storage metadata, module identities/forward class/modes/public
scalar attributes, stable instance forward override identity, ordered registered
module/tensor hook identities and forward kwargs/always-call flags, global forward
and backward hook maps, model and encoder configuration, scaler ownership/content,
full evidence/supervision/geometry/observation dataclass identity plus tensor
ownership/versions and cached-feature versions. They also record grad/inference,
CPU/CUDA autocast and dtypes, deterministic policy, matmul/SDPA/TF32/cuDNN flags,
matmul precision, CPU thread count and RNG state. RNG reads cover CPU and only
the model's CUDA device, never every GPU. Work counters and `.grad` accumulation
are permitted. Prefix/parameter payload bytes are NOT hashed or scanned by these
guards. RNG state bytes are small metadata and are counted separately.

These are cooperative versioned-ownership guards. Unsafe `.data` or foreign
storage writes that deliberately bypass PyTorch version counters are outside the
immutable input/model ownership contract; this is not a hostile-code sandbox.
Stochastic forward operations that advance the captured RNG reject retained
refresh instead of assuming `preserve_rng_state=False` can replay them faithfully.

Work receipts retain all original counters and add graph creation/consumption,
consumption returns, discarded remaining roots, peak retained scene count,
retained root value count, actual serial replay forwards, semantic guard checks
and RNG-state bytes. Root values and detached-cache logical bytes do not measure
autograd saved activations, CUDA reserved memory, checkpoint scratch or CPU
storage kept alive by closures; actual full-operation peak admission is required.

## Authored decisive small check

`check_function_graph_reuse.run_check(output=NEW_DIRECTORY)` is authored only and
must await root collective source freeze. It imports the existing invented
`check_shared_function.py` fixtures when invoked, with four complete tiny scenes,
F and independent Q, full summaries, coordinates/domain size and CPUfloat64.

The checker runs K0/K4 from the same initialization through TWO complete actual
updates for each family. It captures every named gradient, before/accepted
postobjectives, updated model tensors and Adam state, and compares fresh-query
and saved-reload predictions using the existing mathematical-check tolerances
`rtol=2e-7, atol=2e-9`. It confirms initial/final caches retain no roots and that
K4 consumes exactly four canonical roots and removes four replay forwards across
that two-update trajectory. No tolerance is relaxed.

A separate tiny low-level repeated-anchor calculation rebuilds the entire direct
encoder/anchor graph without the streamed scatter and compares every parameter
gradient. Production fit anchor-admission uniqueness remains unchanged. The
checker also verifies consumed/serialization rejection and invalidation after
parameter, buffer, configuration, scaler, input, module-mode, RNG, backend-policy
and cached-feature mutation, newly registered forward hooks and instance forward
overrides. An injected candidate-snapshot guard failure after
live proposed roots exist verifies rollback to the accepted initial state,
uncommitted optimizer work and root invalidation before rollback. These are six
actual fitting calls total: four successful two-update calls and two deliberately
failed proposals, plus bounded standalone derivative/lifecycle calculations.

This invented CPU calculation establishes neither proper-tail GPU performance
nor scientific efficacy. Root separately plans the full44fit/68field constructed
path with two updates per fit and the unchanged selected original14 ancestry,
then a fresh three-update compound resource qualification before any real
comparison. Only those later actual measurements can qualify K4 memory/time.
The scientific improvement goal remains unachieved.
