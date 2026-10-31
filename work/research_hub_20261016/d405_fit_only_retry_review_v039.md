# Fitting-only run02 retry: independent static review

Status STATICALLY_CONSISTENT_FOR_ROOT_FREEZE, NOT_EXECUTED_BY_REVIEWER.
Reviewed after author completion: runner SHA256
fadd068482aa0ede3de12ec912fef4955e0852be0e9381a7c79355052fa4e41b and
NEW draft retry card8ffc9b7405215bbd70578d85ae7b00ca781d2b4670c0a0fdbf6f48489bd1dec4.
Only this MD/JSON were written. No model/data imports, execution, original bytes,
numeric arrays, source edits, staging, installs or new processes were used.

No material blocker was found in the changed resource formula or worker/deadline
lifecycle. The reviewed draft had one nonblocking text inconsistency:
artifact_policy.location still said run01, while runtime enforced fresh run02.
Root subsequently corrected that text while changing its freeze/approval flags.
This review did not edit the card or launch a process.

## Preserved failures and the evidence that can be used

Run01 supervisor26224/worker15604 terminated with exit1 after14.172s. Its
failure is MemoryError at the repeated absolute5GiB gate after binding/A8,
before model optimization. The saved failure reports free5260533760 bytes,
current RSS770707456 and GPU allocated0; its preceding progress reports
free5214867456/current RSS840912896. completed_artifacts is empty. Fitting
A/B/D RNA and A8 selection HAD already been consumed: NoFittingStarted is not
a claim of no RNA read. The old RUNNING progress is superseded by the failed
supervisor/failure receipt. No partial checkpoint is promoted to accepted fit.

Old card SHAe73a47b11be5283a694e22b606228e114e64bff81af5b489a06f7d590323cbbf,
run01 failure8e010874... and supervisor76ad7642... match the preserved pins.
The retry uses a new card/output, not overwriting run01 or reinterpreting it as
scientific failure/success. Historical executed source remains in the named
Git record; this reviewer did not mutate Git or inspect its model artifacts.

The FIRST full13538 probe was interrupted after the O(NG^2) backward problem;
its partial peak is not an upper memory bound. The repaired column assembly
at source02dbebd9c23fc676d52e20dcc9a98d73551341d2989f94357f4c6b1c26dfa93a
has the separate constructed receipt: original-order values bitwise identical,
gradient maximum error4.440892098500626e-16. This is an implementation repair,
not a new native functional or parameter selection.

The usable probe is the COMPLETED externally bounded attempt02: worker26192,
supervisor16740, returncode0, hard240s, worker24.656s/supervisor29.141s. It
processed A1/B1/D1, all952 full-H supports and all13538 outputs, with finite
gradients, parameters unchanged, RNA_read=false and optimizer_steps0. It is
real F-image resource evidence, not a scientific fit or actual RNA-loss memory
measurement. validate_completed_probe rejects partial/failed evidence and binds
the completed result, supervisor, node/gene counts, original-body02 hash and
matched original14-verified baseline.

## Postbinding RAM arithmetic and current RSS

The explicit incremental requirement is:

| New work component | Bytes |
| --- | ---: |
| Completed matched image peak2605944832 minus ctor/original14 RSS684879872 |1921064960|
| Eight additional state/constructor/save slots at72MiB |603979776|
| Four ADDITIONAL native-loss arrays, 4*952*13538*8 |412421632|
| R32 solver/teacher workspace envelope64MiB |67108864|
| OS/allocator/unmeasured-real-loss reserve1GiB |1073741824|
| Required ACTUAL free RAM after binding |4078317056|

This is arithmetically consistent with postbinding_headroom. The original dense
counts/mask already occupy952*13538*9=115993584 bytes in the measured current
postbinding baseline. The requirement adds them ZERO times, and takes ZERO
credit from current/peak RSS differences or allocator reuse. Actual current
RSS, peak RSS, free host bytes and GPU free bytes are separately recorded in
postbinding_resource_gate.json. Available RAM is compared with future NEW
incremental work, not with a peak that includes already-resident counts twice.

The initial5GiB host/4GiB GPU gate is retained for EACH fresh arm process. The
postbinding gate additionally requires the calculated4078317056 host bytes and
4GiB GPU free. The eight-state/real-loss/workspace/reserve terms are explicit
conservative estimates, not measured optimizer-memory bounds. The card correctly
says the actual qualification may still fail; no input reduction, fallback
panel or unproven resident-RSS credit follows. Completed image-only evidence
does not certify the R32 reference or whole RNA training memory.

## Actual lifecycle and deadline semantics

main captures invocation_started before reading/validating the card. The parent
sets ONE deadline=invocation_started+900, and gives that SAME absolute deadline
to separate C then R Popen workers. Repeated imports, pin checks, binding/A8,
normalization, warm/fit/publication and process startup consume the global
budget; R receives only the remaining time. Each worker exits before the next
is created, so retaining one worker's Python/CPU/CUDA allocator is not assumed.

The parent polls the actual owned Popen handle, not a progress file as a liveness
authority. At the original deadline it terminates that exact child and escalates
with bounded waits if required. This covers a C++ backward that never reaches a
Python/provider deadline check. The final five-second worker watchdog requests
interruption for best-effort evidence publication; it does not grant new compute
time. Administrative wait/kill and terminal receipt publication are distinct
from extending scientific work. There is no automatic retry or next-stage call.

Phase is set/published BEFORE initial and postbinding gates. Python failures
write failure.json and terminal progress even if GPU memory reporting fails.
Hard timeout/nonzero exit causes the parent to write terminal arm/root progress,
which overrides stale RUNNING. Failure stops before the next arm. Completed
initial frontend/warm/fit artifacts are kept in the failed run; active traceback
states are explicitly INTERRUPTED_UNVERIFIED, never relabeled accepted. No
runtime cleanup deletes old evidence. The filesystem output is fresh ignored
run02/C and run02/R, with immutable phase tensor paths and no run01 overwrite.

The parent aggregates ONLY successful workers. It compares the independently
computed complete input_binding and A8-selection dictionaries, including raw/
count signatures and ordered A8, before combining diagnostics. Source counts,
selection, masks, image recipe and raw SHA bindings are thus reproduced per arm
under fresh process lifetime, with their duplicated work charged. Aggregation
is not a method ranking or held endpoint calculation.

## Input/model/seal preservation and final consumer

The runtime loop is exactly A1/B1/D1. It retains952 H nodes,13538 genes,
947 count rows/5 missing H-count rows and12820486 observed native entries.
All raw local/context197 roles, original14, masks/zeros, numeric policies and
finite C/R budgets remain. Core assembly source02 is pinned both in the card and
completed resource evidence. C is the declared P3/R8 LOW Walsh operation; R is
the same-A8 generic R32/192-target conditional-moment reference. C1/E1/F1/G2/H1
numeric inputs and scores remain forbidden; metadata availability and previous
adaptive use do not become independent validation. No held prediction path or
primary/20percent adjudicator is invoked by this runner.

The reviewed8ffc draft had ROOT_DRAFT_RETRY_NOT_RUN/approval=false. After this
static read, root reported freezing card
733b2284b3b4930f60524583ab8be21854aea5966d553c6cf57b5b58890dbf6b
with only approval flags and artifact-location text changed, leaving runner
fadd/source fixed. Root's dispatch reported supervisor22276/C worker33412 at
initial-fullfront stage after a passed postbinding gate. This is a scoped root
status report, not independent live monitoring or a training result by this
reviewer. If the fitting-only qualification fails, preserve its own terminal
evidence and stop. No success, training ranking, memory theorem or scientific
goal follows from static review. Old44fit/S0 and primary/held remain closed.
