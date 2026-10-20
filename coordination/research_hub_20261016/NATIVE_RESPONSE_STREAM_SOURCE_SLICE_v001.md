# D283 / Finite-gradient whole-slide replay: first executable slice

Same sole repo/PLAN, hubV020. Latest user continues. Server OFFLINE; no probes,
credentials, actual data/weights/WSI/CUDA/card/job. All accepted source/results
are frozen. Implement NEW native_response_stream_v001, gradient mode F only,
under D282 fullslide_learning_construction_v001 and root intake. No all-RHS
implicit substitution, no scientific or whole-production completion claim.

This first complete vertical slice composes an already fitted v002 preparation
and same v002 model with full-case fixed observations/graph. It implements bounded
image activation replay and gene-block loss for complete B gradients/one atomic
optimizer step and same-model H-only predictions. Cold fitting/preparation remains
the accepted resident v002 routine. NEW fully streamed preparation, own saved-state
schema, real WSI reader and eco/four-arm streaming integration remain next modules;
the six-module mathematical frontier is not all declared implemented by this slice.

Exact production files: __init__.py,contracts.py,regions.py,prefix.py,learning.py.
ROOT contracts/learning/shared stream_fixture/test_learning/integration/canonical/Git.
Helper regions owns regions.py,test_regions.py,regions_completion.json only.
Helper prefix owns prefix.py,test_prefix.py,prefix_completion.json only.
Third independent source-only reviewer owns source_design_review.json only.
No helper project imports/AST/compile/tests/fits/Git/canonical/server/newagents;
ROOT executes only necessary NEW contracts after explicit ALLSTOP.

## Shared root contracts

Reuse exact v002 NativeResponseModel/ResponseConfig/ResponsePreparation and solver
as frozen dependencies, CPU only. StreamLimits frozen dataclass: support_block,
gene_block,max_prefix_bytes,max_work_bytes (positive finite int bytes). Defaults
2,2,256MiB,256MiB. No model/card/tolerance changes hidden in these controls.
Shared functions check_deadline(deadline), plain/canonical/identity/tensor_identity
reused from v002; named parameter snapshot/version guards in ROOT learning.

PreparedSlide(source,*,fixed,inventory,stain,graph,preparation_identity) stores
owned CPU64 detached fixed[n,f],inventory[n,C],stain[n,3], full graph clones and
count-free source. Complete summary is inventory.mean(0), graph is never rebuilt
from chunks. Exact original support roster/source metadata retained. validate()
checks tensor versions/hashes/source and its preparation binding. classmethod
from_slide(slide,model,*,source=None) performs existing full resident frozen
observation transform and build_graph once with no_grad, then owns only the source
and compact H-only state; its cold cost is explicitly resident and charged.
No RNA is stored. A source object implements the protocol below, not oldslide.

StreamTrainingCase(prepared,gene_ids,counts,observed) owns separate target state,
strict CPU64 counts/actual bool mask/NaN missing; panel may be subset/reordered.
block(start,stop,gene_ids)->(Y,M) creates only requested support/gene block, fills
missing genes NaN/False. validate() guards target versions and identities.
case_id/patient_id from prepared metadata. denominators(cases,panel,limits) pools
observed entries across ALL cases within patient before any neural backward.
Empty B patient rejects. Original counts/masks remain resident in this first slice;
no resident-NG activation/loss claim is conflated with assay storage.

## regions.py exact helper interface

ResidentViewSource(batch): exact NativeHOnlyBatch, borrowed full input with immutable
tensor-version/content identity. count-free. describe()->plain full original
case_id,patient_id,support_ids,input_recipe_id,geometry_feature_names,identity,
kind and resident_input_bytes. validate()->None; read_batch(start,stop)->owned
NativeHOnlyBatch for contiguous slice, validate before/after, input_versions guard,
read calls/bytes and max_materialized_supports via .costs plain property. Never
retain partial batch strongly after returning. bounds strict type int, nonempty.

RGBViewSource(rgb,*,case_id,patient_id,support_ids,centers_xy,recipe,
source_identity,coordinate_transform_id,max_work_bytes): bounded resident RGB
adapter using accepted image_views.make_h_only_views for requested rows only.
Validate full uint8 contiguous HWC RGB, global centers/roster/recipe before reads;
read_batch preserves original centers/nominal boxes/white padding/geometry. Source
RGB remains borrowed resident; no actual WSI reader. It exposes same protocol;
describe records full RGB/center content hashes and resident bytes, .costs counts
all full hashes/render/read work without claiming E-only or continuous RSS.
Compare resident full renderer and blocked RGB batches by actual IDs/arrays.

## prefix.py exact helper interface

PrefixStore.build(source,encoder,*,role,directory,limits,deadline=inf)->PrefixStore.
Exact NativeImageEncoder; role 'adaptive' requires adapt_late True, 'reference'
False. Exclusive directory; all shard metadata+NPY bounded/plain, manifest LAST.
Iterate source slices <=limits.support_block. Build legitimate encoder.prefix_cache
on each exact batch under no_grad (no inference_mode), copy full local197/context197
CPU32 plus native_weights64 to bounded disk shards. No serialized old cache objects
or fabricated old-cache owner. Return NEW typed live store bound to same source/
encoder/frozen versions/role/boundary. Loaded store restoration is not offered.
Source/encoder/frozen/array/header/hash/role checks before replay and after load.
Total prefix bytes <=max_prefix_bytes; maximum shard workspace <=max_work_bytes;
include both prefix arrays and weights/header metadata and memory used by cat views.
Failed build writes FAILED marker and no complete loadable manifest.

store.describe()->plain binding/shape/role/identity. store.validate()->None.
store.blocks()->tuple[(start,stop),...] complete ordered original roster.
store.features(start,stop,*,deadline=inf)->CPU64 a[B,2e]: load own exact shard;
apply encoder.backbone.blocks[11] then norm to complete local197; weighted local196
pool with native_weights64 normalized in the same order; concatenate context prefix
CLS beforeblock11. It is differentiable to selected encoder parameters only.
Only exact stored block boundaries accepted initially. Preserve canonical eval/
requires_grad flags, source input versions and frozen state. Selected weights may
change between transactions; ROOT rejects changes within replay transaction.
No full-view arrays/cache retained by store. .costs gives attempted/returned
prefix/replay/shard calls/bytes and actual max block, no all-slide peak guarantee.
close()->None releases live handles and makes features invalid; preserve files.
Read-only store.encoder/source/role/identity properties expose exact live bindings;
describe includes source_identity,case_id,support_ids,input_recipe_id,role.
Work byte limits bound specified per-buffer/planning/reference sums. They do not
constitute a continuous whole-process peak limit; full source/target/state hash
traversals and allocator workspace remain explicit additional costs.

## ROOT learning semantics

backward_native(model,cases,stores,*,limits,beta=0.,alpha=1.,deadline=inf,
objective='inverse')->plain
receipt. Exact model/cases, inverse or direct only, stores exact case map adaptive.
Full preparation/input/patient/panel/state guards. Never mutate parameters or
optimizer. Start with zeroed named-parameter grads; retain preexisting grads for
rollback on failure. Case-by-case no_grad features -> h/r compact CPU64 tables;
own complete A/omega/N/lambda/gamma graph -> same finite v002 solve on r leaf;
gene/support blocks compute actual softplus/ReLU/masked loss. Autograd each block
against detached h/z/output-row leaves supplies compressed barh,t and output
parameter grads, with actual threshold/subgradient. Reverse finite response graph
once with t, keeping live solver report. Replay every image chunk at identical
snapshot using <barh,h(theta)>+<barr,r(theta)>. Complete all B cases before return.
No gradient allocation for truly absent parameters; connected zeros preserved.
All same-patient cases use complete denominator. Missing NaNs never in arithmetic.
Failure retains raw work/solver report and restores prior grads. Reports contain
no live model/tensor/target, distinguish image passes/solver/gene work/maxblocks.
objective='inverse' uses the original training f expression (alpha must1), while
objective='deployed' uses exact d+alpha*(f-d). These expressions are not asserted
bit-identical at alpha1. loss_native/step_native accept the same explicit objective.
Owned step rollback restores values/optimizer/RNG/flags; changed immutable external
inputs and irreversible tensor version counters require a rebuild, not a claimed
restored source history.

loss_native uses same source blocked forwards without gradients and full declared
objective. step_native(model,cases,stores,optimizer,*,...): snapshot owned model
state/optimizer/RNG/grads; backward_native; one optimizer proposal; complete
no_grad loss verification; commit only finite/within deadline, else exact rollback
including parameter values, optimizer/RNG and plain partial-work receipt. Does not
assert monotonic descent. Prediction streams requested full-case outputs after
whole-case solve; no target object. Persistence uses existing v002 H-only export
only while its exact model/state is unchanged; NEW stream deployment schema pending.

Necessary NEW evidence after ALLSTOP: same-model fullgraph versus F replay every
active gradient and one optimizer update, nonuniform same-patient masks/NaNs,
cross-chunk edges, no observed genes in block, direct/inverse/alpha/beta, actual
image selected gradients, tiny/zero-RHS semantics, blocked output equivalence,
changed source/shard/frozen/selected flags, failure rollback/partial counts,
max live replay/gene blocks and complete invented RGB->prepare->store->step->
existing H-only export/reload roundtrip. Constructed CPU only, no efficacy.
