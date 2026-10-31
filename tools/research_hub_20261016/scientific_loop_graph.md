# D406 scientific graph engine: ROOT usage and actual reading record

Source/checker STOP at `6fd9102843b3725272d10c8f9ea4e60e27065c5c7c25108a38d01dc0b7928b60` /
`3a3a2f0d2abd1f8cb9b2a3e4f0869ed7f7f514697e315d60cac192a4b86063c4`.
61 public-interface metadata fixtures PASS in2.812s. This is NOT an actual
research loop, model execution, scientific gain or completion of either goal.
Only ROOT initializes/populates the canonical graph and actually dispatches work.
No Count/GNN/canonical/PLAN/registry/Git files were edited by this engine owner.

## Interface

`ScientificGraph.create(directory,owner,owner_epoch,plan)` creates one fresh
metadata store referencing the EXISTING PLAN. `read()` replays the journal only;
it never replays external effects. Use `ready()` for live pin/scope validity,
not raw historical status alone. Under `with graph.writer(actual_owner,epoch)`:
`apply(event,event_id,expected_revision)` handles NODE/EDGE/ARTIFACT/
ADOPT_EVIDENCE/MERGE/REOPEN_OPPORTUNITY; `begin`, `finish`, `invalidate`,
`transfer_owner` handle guarded transitions. `trace()` retains prior versions,
failures and attempts. CLI provides init/apply/ready/begin/finish/invalidate/
trace/transfer with bounded JSON payloads. No SDK/model/tool call is embedded.

The engine source has no execution subprocess or network calls. OS locks guard
one actual process writer plus durable owner/epoch. An fsynced hash-chain journal
is authoritative; state.json is an atomically replaced cache. Torn/corrupt
journals fail closed, never auto-truncate. Opening the rightful writer rebuilds
the view after a crash. Idempotent admission never re-grants dispatch, including
after ownership transfer or a produced source version. RUNNING means unknown
liveness: reconcile actual tools/process/output receipts, never infer a live job.

ROOT's first real cycle should adopt the current pinned COUNT source-test receipt,
ready-select the GNN authoritative-bundle consumer repair, actually dispatch it,
then finish with its real tool/source receipts. Next bind the produced GNN version
and route to joint-vs-composite KL/fair-reference repair. No automatic real fit.

## Minimal ROOT payloads (illustrative, not executed)

```python
from pathlib import Path
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph, metadata_pin
repo = Path('C:/Users/fsy/Desktop/VirtualST_Methods')
OWNER = '01a18f5c-38a6-7731-953c-439f1de72f06'  # actual current root ID
# ROOT chooses its canonical directory; do not create a second PLAN.
g = ScientificGraph.create(ROOT_CHOSEN_GRAPH_DIRECTORY, owner=OWNER, owner_epoch=40,
    plan=metadata_pin(repo/'PLAN.md', scope='EXISTING_CANONICAL_PLAN'))
source = metadata_pin(EXACT_IMMUTABLE_OR_PRE_REPAIR_SOURCE, scope='GNN_INPUT_SOURCE')
source['artifact_id'] = 'gnn-source'
node = dict(id='gnn-same-bundle', title='GNN consumer repair',
    semantic=dict(estimand='native_raw_count_MSE', information=['H_ONLY_QUERY','FITTING_COUNTS'],
        predictive_operation='context_native.v1', learning_operation='same_teacher_consumer.v1',
        truth_conditions=['authoritative_teacher_identity.v1','masked_native_endpoint.v1']),
    unresolved_joint='Does the GNN actually consume the same frozen COUNT bundle?',
    owner=dict(id=ACTUAL_DELEGATED_OWNER, role='implementation', model='gpt-6.1-sol',
        effort='high', write_scope=EXPLICIT_SOURCE_OUTPUT_PATHS),
    required_inputs=COUNT_BUNDLE_CONTRACT_PINS, source_pins=[source],
    assumptions=['lawful_H_only.v1'], controls=['same_teacher_reference.v1'],
    premise=dict(id='shared_teacher_consumer', version_sha=ACTUAL_PREMISE_SHA256),
    output_contract=dict(kind='SOURCE_TEST', scope='authoritative_bundle_consumer'),
    permitted_information=dict(numeric_cases=[], query_inputs=['H']),
    budget=dict(seconds=ROOT_APPROVED_SECONDS, bytes=ROOT_APPROVED_BYTES, fit_calls=0),
    action='REPAIR_SOURCE', route='MISSING_DISTINCT_CONTROL', required=True, status='OPEN')
with g.writer(OWNER,40):
    g.apply(dict(op='NODE',payload=dict(node=node)), event_id=UNIQUE_EVENT_ID,
        expected_revision=g.read()['revision'])
```

Every input/source pin has artifact_id, SHA256 and scope; path/bytes are optional
for an externally verified immutable Git/blob reference. When path is present,
only bounded source/metadata extensions are hashed, never .npy/.npz/.pt/models.
Live mutable outputs belong in receipt outputs, not immutable parent inputs.

Dependencies are explicit EDGE payloads:
`{id,producer,consumer,kind:'requires',producer_version:current[producer],
required_scope,acceptance:'VERIFIED_SCOPED'}`. RECORDED_FAILURE instead requires
an exact failure_type. Structural edges are acyclic; typed feedback edges remain
separate. ADOPT_EVIDENCE is `{node_id,evidence}` for a matching ALREADY executed
scoped receipt; it is not a new execution or scientific-progress claim.

`begin(node_id,job,event_id,expected_revision,authorization=None,ordinal=1)` takes
job `{card_sha,source_sha,input_sha,config_sha}`. source_sha must be a declared
source pin or the digest of its sorted source SHA list. The admitted input source
is the honest BEFORE version for source construction; do not substitute engine
SHA or COUNT SHA for the GNN source. ROOT invokes actual tools ONLY when the
fresh admission returns dispatch_allowed=True. Existing reservations reconcile.

Evidence payload:
`{id,kind,scope,source_sha,input_sha,config_sha,synthetic,tool_receipt,claims,outputs}`.
tool_receipt is a metadata pin plus executor/receipt_id. Output pins are bounded
source/metadata references; large private payloads use their producer's manifest,
not array reads by this engine. Standard receipt is
`{summary,external_execution_receipt,spent:{seconds,bytes,fit_calls},delta}`.
Delta needs kind OPERATION/TRUTH_CONDITION/CONSUMER/OPTIMIZER, changed-load-bearing
boolean, differing before_sha/after_sha, consumer_consequence and discriminator.
Unchanged memo/checks record MAINTENANCE and keep the unresolved joint.

## Source construction finish: BEFORE source -> actual NEW tested source

Ordinary CHECK_SOURCE and REAL_FIT remain source-frozen. Only REPAIR_SOURCE or
WHOLE_RECONSTRUCTION can include `receipt.output_source_binding`:

```python
binding = dict(before_sha=job['source_sha'], after_sha=NEW_TESTED_GNN_SHA256,
    before_ref=IMMUTABLE_BEFORE_GIT_OR_SOURCE_PIN,
    output_pin=NEW_SOURCE_PIN_WITH_ARTIFACT_ID_AND_AUTHORIZED_PATH,
    validation_receipt=ACTUAL_CHECKER_RESULT_JSON_PIN,
    tested_source_pointer=['hashes','d405_countfield_context_v040.py'],
    produced_node=NEW_NODE_CONTRACT_WITH_UPDATED_SOURCE_PINS_AND_STATUS_OPEN)
receipt['output_source_binding'] = binding
receipt['delta'].update(before_sha=job['source_sha'], after_sha=NEW_TESTED_GNN_SHA256)
evidence['source_sha'] = NEW_TESTED_GNN_SHA256
# evidence input_sha/config_sha remain the admitted immutable ones.
# evidence.tool_receipt must match binding.validation_receipt.
with g.writer(OWNER,40):
    g.finish(attempt_id, receipt, [evidence], event_id=UNIQUE_FINISH_ID,
        expected_revision=g.read()['revision'])
```

The JSON pointer must contain the actual new tested source SHA, not a narrative.
Produced node keeps the admitted ID, owner/scope, inputs, information, estimand
and output contract; it declares the new source. Finish atomically retains the
old attempt/source, records the produced version, attaches evidence to that NEW
version, invalidates descendants and publishes its source artifact. Changed
unrelated parents/receipts/inputs still invalidate the result. An intentional
authorized own-source output is not misclassified as a stale unrelated parent.
ROOT rebinds outgoing dependency producer_version before a downstream comparison.

## Scientific search and safety

`propose_merge(parents,child,operator=...)` plans compatible_merge,
abstract_shared_operation, counterexample_join, transport_operation,
refine_whole_operation, retain_incomparable or resurrect_by_changed_premise.
`apply(MERGE)` atomically creates OPEN child + versioned dependencies. No models
are stacked automatically. Every parent supplies compatibility:
`{estimand,native_units,panel_sha,mask_rule,query_inputs,source_weighting,
latent_coordinate_ancestry}`. Query contract must also agree with
permitted_information. Mismatches reject, never right-biased dict overwrite.
Latent mismatches may become an explicit DERIVE/WHOLE counterexample obligation,
never tensor splicing. Child validity/evidence/numerical claims are reset.
Retain-incomparable returns no scalar rank. Semantic keys preserve case, signs
and compatibility Unicode forms: NFC+whitespace only on stable concept IDs.
Explicit equivalence requires root derivation, not casefold/synonym inference.

Failures remain FAILED_EXECUTION/INVALID_EVALUATION/OPTIMIZATION_INCOMPLETE/
SCIENTIFIC_LOSS/ASSUMPTION_REFUTED/RESOURCE_NOT_ADMITTED. A source-test failure
cannot become a measured scientific loss. Stale versions invalidate descendants;
live file/receipt changes also block effective scope before promotion. No source,
resource, synthetic, score, round count or budget completion proves usefulness.
REAL development negatives AND positives require comparable native raw-count
MSE/source-group/panel/unit/protocol records matching pinned machine JSON. Adaptive
development can be recorded but cannot establish scientific goals. Goal review
requires current independent prospective confirmation and remains ROOT scientific
decision pending; this router never selects mainline or completes the goals.

An approved fitting-opportunity extension uses REOPEN_OPPORTUNITY only after
retained optimization/resource failure, a new frozen card/config, actual evidence,
root authorization, all-arm opportunity matching and no held-score access.
Unconsumed new job is reserved explicitly. It earns optimizer reliability, not
science; the old card/job never replays. Current C1/E-H seals and old44/S0 bans
remain. No arbitrary three-round stop or hypothesis renaming is required.

Continuation uses `transfer_owner(new_actual_owner,new_epoch,transfer_receipt_pin,
event_id,expected_revision)`. Receipt schema d406.scientific_graph.owner_transfer.v1
binds old/new actual IDs, epochs, same graph_directory/prior_journal_head, and
verified_single_successor/successor_verified_ready/final_ack_dispatched/
predecessor_allstop_after_event=True. Prepared-but-undispatched ACK is insufficient.
Epoch advances exactly1; predecessor cannot commit even through its open lease.
No chat creation/ACK dispatch is simulated. Only fixture transfers occurred here.

## Primary code actually read (not installed/copied)

GitHub connector failed with RemoteProtocolError. Official raw pinned files were
then fetched into transient memory; SHA256 and numbered sections were printed
and read. LangGraph commit/tree were independently verified with Git API:
e5c961d7fbe7ca6fdd4c94c84d90511372514d55 /
062d745559a21384d01b925ff8b710ae0d3e3e35. Read depth is these sections, not all
retrieved lines or proof of local library availability.

| Primary path at pinned LangGraph commit | Lines read | SHA256 |
|---|---|---|
| [graph/state.py](https://github.com/langchain-ai/langgraph/blob/e5c961d7fbe7ca6fdd4c94c84d90511372514d55/libs/langgraph/langgraph/graph/state.py) |131-199,928-982,1129-1260|d8c8021a93a8fc895d62335a9482e50d51353343bf885901e6487611dcd0d212|
| [pregel/_loop.py](https://github.com/langchain-ai/langgraph/blob/e5c961d7fbe7ca6fdd4c94c84d90511372514d55/libs/langgraph/langgraph/pregel/_loop.py) |461-558,650-780,921-1023,1237-1305,1811-1882|b122f38f691b41759c350480a481a12200bf19ece0359a5ca2a99febda1f5c64|
| [pregel/_algo.py](https://github.com/langchain-ai/langgraph/blob/e5c961d7fbe7ca6fdd4c94c84d90511372514d55/libs/langgraph/langgraph/pregel/_algo.py) |233-344,391-522,806-915|39a8eab7c318ca866b8b394447063444403ea668df6fd173af21bfcb5270e976|
| [checkpoint/base](https://github.com/langchain-ai/langgraph/blob/e5c961d7fbe7ca6fdd4c94c84d90511372514d55/libs/checkpoint/langgraph/checkpoint/base/__init__.py) |112-155,214-240,250-347|e1b412fb541b47cf9ab0657f5c160c955c71ce929d8ac786f0bcc94d356481e9|

State reducers/versioned triggering, deterministic write ordering, per-task
pending writes, resume/time-travel distinction and saved checkpoint loading
informed the original journal/admission design. LangGraph's re-execution is
deliberately NOT transferred to scientific fits. Official [graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
lines611-622 warns about node replay and side effects. [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
25-28 separates checkpoints/stores; [checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
75-114,294-334,418-432 covers pending writes, replay, durability and pre-invocation
admission. Our durable admission is explicit; no server/library was installed.

Additional current D406 GoT contract was read, then actual pinned GoT code at
3d9d9dbd8937d47a4441f681b8b40e3c5b054f16 was independently fetched/read:

| Primary path | Lines | SHA256 |
|---|---|---|
| [operations.py](https://github.com/spcl/graph-of-thoughts/blob/3d9d9dbd8937d47a4441f681b8b40e3c5b054f16/graph_of_thoughts/operations/operations.py) |38-122,563-609,635-668|fc784f32f0860e9ebb8b84c3a8bac4457b6b5a9d65cf10589e4adccaeff9de66|
| [thought.py](https://github.com/spcl/graph-of-thoughts/blob/3d9d9dbd8937d47a4441f681b8b40e3c5b054f16/graph_of_thoughts/operations/thought.py) |15-58|d274ee951bf78923c242bca522c8f8ff2d215758e2f99b09e63a85e020a99495|
| [controller.py](https://github.com/spcl/graph-of-thoughts/blob/3d9d9dbd8937d47a4441f681b8b40e3c5b054f16/graph_of_thoughts/controller/controller.py) |56-99|09439582951eca87fee6598d808a8d660b44572e8347671be91178f377228814|
| [graph_of_operations.py](https://github.com/spcl/graph-of-thoughts/blob/3d9d9dbd8937d47a4441f681b8b40e3c5b054f16/graph_of_thoughts/operations/graph_of_operations.py) |15-69|ae288617f3e2370a605062376868d03c6678d19aa39d9f3d17e6085b750d76ce|

Observed Aggregate's score-ordered overwrite and Thought's inherited flags led
to typed merge compatibility and reset child validity. Operation readiness is
dependency execution, not discovery policy. No GoT score becomes a science rank.
SakanaAI/OpenAI/Anthropic content was read through the root D406 contract; this
owner does not claim a fresh full-code read of those systems.

## Checked limits

This is a local single-host flat journal, not distributed exactly-once execution
or a cryptographic trust service. Root attests actual tool receipts; hashes cannot
detect a malicious caller fabricating and re-signing an entire history. Semantic
IDs/contracts require domain judgment. Metadata replay is O(journal length);
ready checks bounded metadata pins and DAG prerequisites, not research arrays.
File-system fsync/atomic replace and OS locks are exercised on this host; network
filesystem/power-loss guarantees were not tested. Corruption is retained for
explicit reconciliation, with no repair daemon. No cold scientific run, actual
canonical graph cycle, external dispatch or real ownership transfer occurred.
ROOT must now execute its actual GNN consumer cycle and provide the real receipt.
