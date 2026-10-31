# Current driver resource repair — V041

SOURCE REPAIR COMPLETE / NARROW CHECKS PASS / NO RERUN. Actual repair admission
attempt91f1b6807568a70f77ffdbccd308bbe9a8edf32677bcaa70a971bbd9e3366569,
owner01a19081-3bfd-7892-8b14-23aafb13e512, epoch2/revision41. Both full scientific
goals remain ACTIVE_UNPROVEN. Root owns new card freeze and any separate run02.

## Actual failure and narrow response

Root's preserved prep01 receipt records HARD_RESOURCE_STOP at9.719s, child private
2,231,054,336 bytes exceeding the original2GiB cap. No descriptor artifact or
phase trace existed. The subsequent root diagnostic, with exact H imports and
CUDA context but no H/weights/model, measured private1,686,642,688 bytes and
host physical available3,726,262,272 bytes. Torch alone contributed about1.45GB
private and403MB RSS. These are observed resource facts; neither identifies the
unknown interrupted allocation stage nor establishes a scientific loss.

The supervisor now samples host physical availability with stdlib OS APIs.
`execute` and `supervise` no longer import FitControl/Torch merely to monitor RAM.
`stdlib_memory` reports current Windows private commit, RSS, peak RSS, OS peak
commit and host physical available bytes; these quantities remain distinct.
The Linux fallback is explicitly labelled RSS rather than private commit.
Owned child sampling, deadlines, hard kill, immutable terminal authority,
fresh outputs, sticky I/O failures and no automatic restart/resume are retained.

The public worker now creates its phase directory and publishes bounded
IMPORTING_RUNTIME progress before heavyweight imports. Import exceptions produce
a failure receipt including last stage and current memory. The bounded128-row
stage history records Torch/runtime/H imports, CUDA initialization, H binding,
original14 read, front construction, normalization, per-field true original2312
derivation, feature save and front save, with before/after memory markers.
A killed worker therefore leaves the most recent allocation boundary, even if
it cannot write its own terminal result. The hard supervisor remains terminal
authority. Root-path insertion for direct script entry remains explicit; no
PYTHONPATH or extra repository is required.

## Prospective resource contracts and unchanged science

The independent H-only draft now proposes private3GiB instead of2GiB, based on
that actual import baseline and observed prep01 exceedance. Its other limits
remain300s/startup3GiB/live host available2GiB/GPU free4GiB/allocator60%/reserve15s,
frozen original14/full197/unit4/unchanged dtype and support universe. This is a
new source-only proposal, not a new execution admission; prep01 is terminal and
its original frozen card/output remain untouched.

The separate `run_resource_only` callable now requires prospective private3GiB,
live2GiB and240s. It still uses prepared actual H2314 and generated full952x13538
synthetic counts/masks, current Count E/surrogate/native backward and distinct G
composite/native backward, with zero optimizer updates, zero real RNA, no head
solve, no stored scientific model and no scientific score. No primitive was
invoked in this repair. Its timing is not a complete optimizer peak bound.

The full fitting card remains DRAFT with startup5GiB/private8GiB/live2GiB,
5400s total and bind300/teacher1200/Count900/context1800/ridge600 phase caps.
Only a separately authorized before-outcome rationale referencing a byte-pinned
CURRENT-source/prepared-input primitive receipt can revise startup within3..5GiB;
there is no automatic reduction or use of the old staged52s probe as admission.

The direct scientific path is unchanged: one canonical signed teacher, current
Count0d02c7b, unrestricted context40eac3b, shared controller5c1939f and actual
exact full2314 masked ridge; seed405/K8/lambda.01/Count delta.05. No staged learner,
A8 selection, descriptor/model/dtype reduction, support/gene removal or hidden
reference substitution was introduced. H-only normalization still caches the
unchanged public source-equal true2312 derivation once and adds relativeXY;
private features and front artifacts remain separated from fresh CPU workers.
Exact F3 count binding952H/947 measured rows/13538 ordered genes/12,820,486 entries,
original support keys, complete assays, source weights, masks and observed zeros
remain mandatory. No C1/E-H numerical query or score is permitted.

## Focused verification and preserved history

The current checker defaults to `run_resource_repair_only`, which passed
13 narrow checks in0.734s. It did not rerun unaffected
scientific suites. A fresh subprocess blocked every Torch import while actually
executing the stdlib supervisor, host/process memory sampling and public worker
entry. Supervisor completion succeeded without Torch; blocked worker import
failed after its IMPORTING_RUNTIME phase/memory marker had already been saved,
with a coherent failure receipt and zero accepted state. Tests also covered
sole ROOT insertion without PYTHONPATH, owned hard deadline termination, draft
no-execution, prospective3GiB/unchanged fit limits, stage-marker presence and
unchanged current/frozen source identities. Static marker presence does not
claim real Hprep stages executed successfully.

The exact prior b7 source and its26 constructed scientific checks are preserved
in Git commit46088762f836db5be905b428c01342c66ffc8dd4 and nested in
`result.prior_source_checks`; they are historical same-core evidence, not new
real fitting or a claim that the current real H path has passed. Historical b7
SHA wasb7c71c62ad5e17014048239d1c48f53c524fe99cb88456beb0a2d08e45abf81d.
The checker final extra blank line was trimmed.

Current runner SHA256: `088352faeaa74df28470b22624e512c82c6fa2a39d8030ee00ff4d7ce313f4bf`.
The current result/card carry the full runner+Count+context+helper hash mapping;
all four were unchanged across current checks. Source identity alone is neither
resource nor fit admission. Current actor performed zero actual H/original14/
prefix/RNA reads, actual resource primitives, fitting, held queries or scores.
Only the same five authorized durable paths were changed, plus owned synthetic
`work/research_hub_20261016/d406_current_qualification_v041_tmp_*` fixtures,
which were cleaned. No Git/graph/canonical metadata or parked source was edited.

Root must separately inspect/freeze the new source/card and authorize a fresh
output/run02 before any actual H preparation. No automatic follow-on action.
