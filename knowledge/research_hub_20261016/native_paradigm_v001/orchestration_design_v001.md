# Native paradigm orchestration: five complete fitted arms

Status: WAVE1 source/design only, D274, HUB V018
`01a153a8-7814-7143-b4c6-9648fc7b805b`. This packet proposes the small interface
for ROOT's NEW `native_paradigm_v001`; it does not implement, fit, select a final
mainline, change an endpoint, or release a real study. Existing JCO, envelope,
controls, old tests and receipts remain frozen. The accompanying JSON records
the exact source/input pins and design completion receipt.

## 1. One operation with five independent fits

The useful operation remains H&E and lawful geometry to expected observed native
captured counts on a B-defined panel. It does not become a GRN/perturbation task.
One outer fitting population F contains whole-patient B and C. Held patients,
their RNA and any target-derived scale are absent from the fitting interface.
The same original B cases define the common panel; each arm then fits its own
weights and lawful scales. The core registry is ordered and explicit:

| NEW arm ID | Frozen fitting implementation | Actual returned complete object | Learned label ancestry |
|---|---|---|---|
| `jco_query` | Frozen `native_joint_operator_v001.training.fit_joint_dictionary(B, joint_config.mode='query')`, then NEW shared calibration below | Genuine `NativeJointOperatorPredictor` | B preprocessing/neural/operator/basis; C coefficients |
| `jco_readout` | Same frozen dictionary trainer, `mode='readout'`, then NEW shared calibration | Same predictor class | Independent B fit; exactly the same declared sensitivity scenarios; C coefficients |
| `joint_regression` | Frozen `native_joint_controls_v001.controls.fit_control_dictionary(B, kind='joint_regression')`, then NEW shared calibration | Genuine `NativeExplanationPredictor` | Independent B native regression/implicit gradient; same C/scenario calibration |
| `fixed_extra_read` | Frozen `native_joint_controls_v001.calibration.fit_control('fixed_extra_read', ...)`, explicit `panel_gene_ids` | Own `NativeExplanationPredictor` | ALL F weights/scales/LIVE independent code; no C calibration |
| `full_F_direct` | `native_joint_operator_v001.calibration.fit_joint_direct_control` | `training.FitResult.model`: genuine `NativeJointOperatorModel(mode='direct')` with empty `CompiledJointState` | ALL F weights/scales; no operator solve or C calibration |

ROOT's WAVE1 decision is a genuine NEW composed calibration module for the first
three arms, rather than calling the frozen full envelope wrappers that lack a
scenario hook. The first three are separate neural fits, not post-fit readout switches. The two
full-F arms explicitly receive additional fitting labels relative to B-only
dictionaries. The candidate's internal direct output is not the independent
full-F comparator. Fixed-extra has G*R extra active gene-code parameters and no
equal-active-capacity claim. All arms retain the bounded/product probe and common
direct adapter family. `full_F_direct` is neither a low-patient envelope object
nor an empty-basis impersonation of one.

The accepted patient-bank PMRI-RRE/envelope route stays available through a
separate optional arm registration. Its actual patient axis, B/C/full-F uniform
semantics, state and work are preserved. It is not inserted into the core five,
discarded, or selected as the mainline by this packet.

## 2. Exact existing interfaces and source facts

`native_joint_operator_v001/calibration.py:68` defines
`JointEnvelopeFitConfig(seconds, base_config, solver_config=SolverConfig(),
basis_anchors=1, finalization_fraction=.2, base_fraction=.6)`. Base config is the
same immutable `native_relation_v002.training.FitConfig`: seconds, positive
warmup/joint/terminal counts, image/new learning rates, gradient clip, one explicit
weight decay, and its own finalization fraction. `JointOperatorConfig` fixes
width/heads/probe/code widths/seed/mode/positive ridge/pooling, with D=3r.

Existing public calls are:

```python
fit_joint_envelope(cases, *, B_patient_ids, block_manifest,
    backbone_factory, base_reference, joint_config, panel_size, config,
    device='cpu', export_directory=None) -> JointEnvelopeFitResult

fit_joint_direct_control(cases, *, panel_gene_ids, backbone_factory,
    base_reference, joint_config, config, device='cpu') -> training.FitResult

fit_control(kind, cases, *, B_patient_ids, block_manifest, backbone_factory,
    base_reference, joint_config, panel_size, config, panel_gene_ids=None,
    device='cpu', export_directory=None) -> ControlFitResult
```

The exact control envelope config has the same field names, but is its own
`ControlEnvelopeFitConfig` class. Construct it explicitly from the shared recipe
fields; passing a JCO config object or an `asdict` nested dictionary is invalid.
All fit results have `model`, `report`, `checkpoint`. A checkpoint is fitting-only
memory, not a portable/resumable trainer artifact. Completion means a coherent
latest accepted state, and may accompany MAX_STEPS or a rejected proposal stop
reason; it is not an optimum or completed-schedule certificate.

Candidate/readout/control wrappers reserve:

```
main_deadline = entry + seconds * (1-finalization_fraction)
effective_base_seconds = min(base_config.seconds,
    seconds * (1-finalization_fraction) * base_fraction)
```

Their base trainers reserve their own compilation fraction inside that effective
base duration. This is nested accounting, not an additional free fit allowance.
Export requested through these wrappers is inside their total deadline. The
full-F direct wrapper has no export argument and starts its trainer clock after
its own panel restriction; its preparation and export require a NEW outer cap.
The NEW composed fit retains the same explicit reservation arithmetic while
dispatching the first three arms through base fitting plus shared calibration.

`native_joint_operator_v001/persistence.save_h_only` accepts the exact envelope
predictor class only. It cannot save the genuine direct base result. Controls
have an independent exact loader/schema. Both existing public loaders validate
plain bounded arrays/source/identity before the caller's factory. None accepts a
generic arbitrary leaf merely because it has a `predict_mean` method.

## 3. Common panel, split and identity preparation

Prepare the panel before C target inspection:

1. Validate metadata-only whole-patient/source-group split; derive B and C from
   F without aligning C counts. The five-arm B/C operation requires F>=3, B>=2
   and a nonempty C. Report `UNSUPPORTED_FIVE_ARM_SPLIT` before fitting otherwise;
   do not let `fit_joint_envelope` silently replace a core candidate with its
   existing low-patient direct mode. Independent direct remains separately usable.
2. Call frozen `native_relation_v002.preprocessing.fit_preprocessing` on the
   ORIGINAL complete B cases, with the declared `panel_size`. Record its ordered
   `gene_ids`, B case/patient IDs, input identities, recipe and preprocessing
   identity as `CommonPanelState`. This is one charged B preprocessing call,
   not a neural fit. Do not restrict B first: that changes its full-assay ancestry.
3. The three B dictionary trainers receive the same original B and must reproduce
   the panel/order. Their public calls accept panel size and do not inject a
   caller preprocessing object. Charge their repeated preprocessing. The NEW
   shared calibration then receives their frozen dictionary plus the same C.
4. Only full-F direct and fixed-extra restrict original F counts/masks by gene
   ID, preserving NaN/missingness and integer observed entries. Their accepted
   preprocessors require every requested gene to be observed at least once in
   EACH F patient. Unsupported conditions remain explicit; never shrink the
   common endpoint to make the comparator fit. These two arms may inspect all F
   labels, legitimately, after the common B panel is fixed.
5. Full-F preprocessing may reorder the same gene SET according to its own F
   labels. The handle's public order is always `CommonPanelState.gene_ids`;
   record leaf order plus the exact permutation. Do not call the two orders equal.

Bind one sample/cohort identity to ordered original case/patient/source/group/
assay/support/transform/hash records; count/mask identity is distinct from H input
identity. Preserve aliases and dependent sections as one outer unit. This packet
does not resolve actual clinical aliases or choose physical support units.
`NativeEvaluationPlan` and real adapters belong to the parallel data design.

The study identity binds source closure, exact per-arm resolved config (including
mode and effective durations), original cohort/split/block manifest, common panel,
arm order, initialization recipe, output units and the caller's finite evaluation
plan identity. Output paths/time stamps are invocation metadata, not biological
sample identities. No raw RNA, images, optimizer or credentials enter JSON state.

## 4. Small proposed NEW public interface

These are proposals for ROOT's shared contracts, not independently written source.
Reuse exact accepted input/config classes rather than inventing a second count
array/encoder protocol.

```python
FittingCohort(cases: tuple[NativeTrainingCase, ...], *, provenance: dict)
    # Own immutable metadata/identity; cases are fitting-only, never deployment.

NativeFitSplit(B_patient_ids: tuple[str, ...], block_manifest: dict)
    # C = all remaining F patients; exact original B case/support block mapping.

ParadigmFitConfig(envelope_config: JointEnvelopeFitConfig,
    total_seconds: float, export_reserve_seconds: float,
    arm_order: tuple[str, ...] = CORE_ARM_IDS)
    # Positive finite caps; exact core inventory/order; no auto variant search.

fit_paradigm(cohort: FittingCohort, *, split: NativeFitSplit,
    backbone_factory, base_reference, joint_config: JointOperatorConfig,
    panel_size: int, config: ParadigmFitConfig, device='cpu',
    export_directory=None) -> ParadigmFitResult

# Internal composition seam in NEW calibration.py; no neural refit here.
calibrate_native_arm(arm_id, dictionary, *, B_cases, C_cases, block_manifest,
    basis_anchors, solver_config, deadline=inf) -> NativeCalibrationResult

FittedArmHandle.predict_mean(H_batch: NativeHOnlyBatch,
    *, gene_ids=None) -> torch.Tensor  # detached CPU64 [N, requested_G]
FittedArmHandle.prediction_identity() -> str
FittedArmHandle.architecture() -> dict
FittedArmHandle.arm_id / gene_ids / operator_ids / provenance / costs

save_h_only(handle: FittedArmHandle, directory, *, deadline=inf) -> dict
prepare_h_only(directory) -> PreparedArm                 # pure preflight
construct_prepared(prepared, *, backbone_factory, device='cpu') -> FittedArmHandle

run_study(plan: NativeStudyPlan, *, fitting_loader, H_loader, truth_loader,
    backbone_factory, device='cpu', export_directory) -> NativeStudyResult
```

`NativeCalibrationResult` has `model|None, report, checkpoint|None`; the model is
the genuine family-specific completed predictor. The dictionary argument is an
exact compiled JCO base for query/readout, or an own `ControlDictionary` for
regression. The seam rejects other kinds and incomplete/stale dictionaries.

`NativeStudyPlan` contains the caller's finite fitting/evaluation specification;
its endpoint/source/held sampling rules come from ROOT and the data design, with
no invented default benchmark. `fit_paradigm` never takes held RNA, truth readers
or evaluation labels. `run_study` delegates the all-five prediction seal, once-only
truth opening, saved-array evaluation and independent saved recheck. No scheduler,
server command or actual scientific release is part of these functions by default.

The handle hides three real leaf kinds: JCO envelope, own explanation control,
and NEW full-F direct leaf. It delegates arithmetic and validation. For the last,
use the deployment helper's NEW `FullFDirectPredictor` around the genuine direct
base and genuine CPU64[0,G,R]/bool[0,G] compiled state. Its own mode is
`FULL_F_DIRECT`, and its artifact has no invented basis, coefficients, or finite-C
certificate. Existing base prediction returns model-device64; the direct wrapper
must count its real CPU bridge and restore the common panel order. Existing
envelope/control prediction already returns CPU64. Its proposed exact ten
provenance keys are `mode`, `F_patient_ids`, `F_case_ids`, `panel_B_patient_ids`,
`panel_B_case_ids`, `panel_gene_ids`, `panel_identity`, `study_identity`, `arm_id`,
`fit_ancestry_identity`. The last hashes a separately stored ID/hash-only record
of original full-F case inputs, actual restricted preprocessing and training
recipe; no raw values hide in provenance. ROOT owns the final shared whitelist.
Subset requests preserve full
accepted leaf arithmetic; do not claim a new gene-subset speedup or unseen genes.

One proposed exact in-memory result shape is:

```
ArmFitOutcome(arm_id, status, handle|None, report, checkpoint|None, artifact|None)
ParadigmFitResult(panel, arms: ordered mapping[str, ArmFitOutcome], report, ledger)
NativeStudyResult(status, fit_manifest, prediction_manifest, score_manifest, ledger)
```

Portable schemas: `virtualst.native_paradigm.fit.v001`, `.arm.v001`,
`.common_panel.v001`, `.scenario_declarations.v001`, `.calibration.v001`,
`.work_event.v001`, `.study.v001` and a direct-specific
schema owned by deployment. Persist metadata identities and leaf artifact refs,
not raw in-memory checkpoints. A study is COMPLETE only when every required arm
has a complete valid handle, all requested exports passed, all required H outputs
were sealed, and the requested saved scoring/checking stage completed. Individual
complete arm artifacts survive a partial study without becoming five-arm evidence.

## 5. Initialization and fitting opportunity, stated at the actual scope

Same architecture, seed, frozen base and named initialization streams are required.
The B arms share original B preprocessing/order, so their common initial tensor
recipe is aligned. The full-F arms intentionally refit q/scales; count-bias values
can differ. F can also rerank genes: equal position-indexed random embedding rows
are not proof of equal initialization for the SAME GENE. Current public fit calls
construct heads internally and expose no initialized-state injection/audit hook.
Record this limit instead of claiming all five initial full models are identical.

ROOT explicitly accepts this actual F/B initialization scope: no exact all-five
gene-keyed equality is claimed and no speculative initialized-state hook is
required. Do not mutate fitted heads, gene orders, B ancestry or frozen source
after a fit to manufacture equality. An explicit source-derived recipe audit is
weaker than a captured actual initialization identity and must be labelled so.

Use the same warmup/joint/terminal schedule, image/new rates, clip, explicit
regularizer, named seed, image inputs/transforms and core dimensions. Each arm
has the same predeclared total opportunity envelope; shared preparation is also
charged once to study total. For full-F direct, derive its config from the shared
base config with seconds capped by its remaining arm duration minus the declared
export reserve. Direct receives no narrower base allowance than the candidate's
effective neural cap when the prospective total permits it. Do not spend saved
operator time on undeclared extra steps, seeds, restarts or post-outcome search.
Finite unequal achieved updates under equal resource caps remain visible; they
are not convergence/equal-capacity evidence. No numerical caps are chosen here.

The first four wrappers' effective base duration is their actual nested formula;
record it before execution. If ROOT chooses another fair opportunity policy,
version the resolved config before outcomes. This packet does not select one
scientific runtime allocation or acceptance threshold.

## 6. Genuine common calibration for query/readout/regression

ROOT has selected NEW `native_paradigm_v001/calibration.py` to complete this
interface. It reuses accepted algorithms while making the three calibration
problems actually share their declaration, information, denominator and loss.

1. A metadata/H-only declaration driver validates exact original B case/support
   IDs and block labels before C targets. Emit `canonical`; for each sorted B
   patient emit its complete support deletion followed by its sorted block
   deletions. This order matches the accepted regression declaration driver.
   Keep empty genes/patients in the ORIGINAL B solve denominator. Use one exact
   ID recipe for all families: `delete:` plus identity of
   `{kind: 'patient'|'block', patient_id, block_id: null|block}`. Every scenario
   retains original trained theta/B ancestry; none is an OOF model.
2. Snapshot the genuine dictionary identity/flags/versions. Replay canonical
   compilation and require exact identity before building scenarios. For every
   declaration, call accepted `compile_contrast_moments` on original B with
   excluded original support IDs, then `solve_joint` with ALL original B patients.
   Preserve the actual two-pass moments, factors/solves and partial-error work.
3. Query/readout convert solved beta through the genuine base's code recipe,
   including its canonical null/availability handling; construct an exact
   existing `JointScenarioBank` with codes[S,1,G,R], available[S,1,G], the common
   scenario IDs, actual compiled-state canonical identity and original B axes.
   Do not install deletion codes or any fake state in the base. Its genuine
   compiled state stays unchanged. Regression uses raw native beta[S,G,D] with
   the same declarations, without scale/asinh/Phi. Its existing control bank may
   be reused when its complete declaration/ID recipe matches exactly.
4. Fit full-z B-only immutable basis using `fit_h_basis` for the genuine compiled
   JCO base and `fit_control_basis` for own regression dictionary. Both use D=3r,
   the same prospective anchor count and stable recipe; actual trained z/basis
   values differ across independently fitted arms. Preserve canonical flags.
5. Seal every C H-only full-G direct/branch/basis prediction before ANY C target
   alignment in the shared module. Then align C to that arm's B preprocessor;
   require the same common B gene order and same patient-total n_obs denominator.
   Use actual typed operator-axis numeric adapters, with exactly the same
   `fit_coefficients` objective/config and `repair_and_certify` stored-float
   recipe. Missing C genes get structural zero coefficients. Empty C patients
   are explicit; no usable C permits an explicit completed no-calibration mode
   only after successful final replay.
6. Repeat canonical compilation under exact original B/theta/flags and require
   dictionary/basis identity. Construct a genuine JCO predictor with its accepted
   six-key provenance, or genuine own control predictor with exact P10. Richer
   F/common-panel/NEW training/calibration recipe identities live in the NEW arm
   manifest and artifact provenance, not extra keys smuggled into old schemas.

Count neural fitting once, coefficient fitting once, and all canonical/deletion/
final replay primitives separately. A declaration mismatch, changed base,
incomplete scenario bank, unsealed C pass, failed certificate or final replay
returns no completed predictor; it cannot be relabelled a successful zero. The
new source/calibration recipe and declared scenario table are identity-bound to
the outer arm artifact. This completes the accepted patient/block construction
without changing old source or invoking a new scientific benchmark rule.

## 7. Work ledger: entries, neural fitting and numerical work are distinct

The orchestrator records a durable START before each public leaf entry and a
RETURN/ERROR after it, with study/arm/stage/span/parent IDs, monotonic timestamps,
exact source/config/sample identities and a bounded typed payload. A suggested
event record is `{schema, run_id, seq, span_id, parent_span_id, arm_id, event,
stage, elapsed_seconds, identities, observed}`. Real kernel counts come from
returned primitive/fit reports, not inferred fictitious callbacks.

Keep at least these separate counters and their evidence origin:

| Quantity | Authoritative evidence/meaning |
|---|---|
| Public function entries / returned / failed | Outer events, including prefit validation rejects |
| Returned base-fit reports / complete base states | Presence and fields of the nested base result |
| Neural attempts / complete accumulations / proposed / returned / committed / rejected updates | Exact base `costs` and phase rows; no entry-to-fit conversion |
| Models with >=1 committed update | Derived from each independent fit's committed count, with derivation label |
| Moment passes / patient-excluded solves / factors / backsolve calls and RHS columns / adjoints / reference VJP | Kind-specific returned work reports; partial `error.costs` when actually exposed |
| Basis/scenario/replay/C prediction/alignment/QCQP/strict rescore/export/load/predict work | Actual stage report or explicit wrapper event, separately named |
| Panel fitting/restriction / source bytes and AST checks / hashing / prefix preparation / bridges | Measure when implemented; otherwise UNKNOWN, not zero |
| Total wall/process-tree RSS/GPU peak/input traversals/artifact bytes | Supervisor/adapter measurement with unit and process scope |

Existing `_costed_call` counts attempts/returns/failures and retained error costs.
Operator reports contain unqualified returned aliases as well as attempted and
returned counters. Choose one documented canonical column per work quantity;
never add both aliases, or an aggregate and its per-stage children. Store the
unmodified raw report identity beside the normalized ledger view. Source-guard
AST/hash work is real overhead; no new caching/speed claim follows from a wrapper.

For a complete non-warmup B accumulation, there is a moment compilation, P
leave-query solves, P implicit adjoints and one complete reference replay, plus
query backwards. Warmup has none of this operator work. Final compilation,
scenario canonical replay, each deletion, and final identity replay are additional
work. Fixed-extra and full-F direct have zero operator work by their actual code
paths, but retain preprocessing/probe/image/optimizer/export work. A coefficient
stage is distinct from its gene/scenario QCQPs and certificate arithmetic.

Do not promote legacy `base_neural_fit_calls` entries to trained-model counts:
the accepted controls intake explicitly records that those include prefit rejects.
Likewise leaf `scientific_fits=0` values were authored for constructed source
checks and cannot establish that a future real run performed zero scientific
fits. NEW invocation purpose/release plus observed model/update events govern the
new ledger. This source-only design performed none. A killed child without a
terminal report leaves nested work UNKNOWN/known lower bounds; never synthesize
zero or a lifetime total. A test timeout/crash also stays in the failure history.

## 8. Deadlines, exports and failure completeness

Start study timing before panel preparation and arm timing before restriction,
factory construction, or source validation. Resolve an arm's effective cap as
the minimum of its prospective arm cap and remaining study duration. Check the
remaining positive compilation/export reserve before starting it. Source-level
deadline checks cannot preempt a blocking kernel or file read; a production
hard cap requires the NEW supervisor and its actual child tree.

Run independent arms sequentially by declared order unless an explicit resource
plan says otherwise. Parallel execution is not an implicit fair-resource policy.
Each arm receives an exclusive directory and its own failure record. A leaf
exception/unsupported panel/expired finalization/identity mismatch/unloadable
export returns `handle=None` for that arm, with checkpoints retained only where
actually returned. It never becomes an unlabelled zero/direct fallback. A fully
certified zero or complete `DIRECT_NO_CALIBRATION_MODE` remains explicit and
complete after canonical finalization. A completed fixed/direct result carries
`NOT_APPLICABLE_CALIBRATION`, not a finite-C safety certificate.

All started work and existing complete outputs survive failure. No automatic
retry, refit, cap extension, overwrite or replacement with another arm. Remaining
arms may proceed only under the same finite reserved plan; time exhausted arms
are NOT_STARTED with a cause. The fit result remains PARTIAL/INCOMPLETE if any
required arm is absent. No held scoring runs before the all-five valid prediction
barrier. Standalone valid leaf artifacts do not erase a study deadline violation.

## 9. Concrete API gaps and settled NEW composition requirements

1. **Direct leaf persistence:** real direct base is outside existing envelope
   persistence's accepted type. Use the deployment design's own direct leaf;
   retain empty compiled axes, no low-patient mode/schema spoofing.
2. **Panel order:** precompute B panel once, assert B fit consistency, preserve
   F gene-set and explicit output permutation. Public fit calls do not inject
   B preprocessing or a canonical F gene order.
3. **Initialization scope:** current fit calls lack a head initialization seam.
   ROOT accepts named streams/common family with explicitly different F/B scales
   and possible gene-row ordering; no unsupported all-five equality or unused
   hook is added.
4. **Scenario-set difference:** frozen JCO `dictionary.py:162+` emits canonical
   plus patient-specific BLOCK deletions; controls `calibration.py:235+` emits
   canonical plus WHOLE-PATIENT and patient/block deletions. Query/readout share
   exact scenarios, but regression does not share their entire set. Report actual
   IDs/counts of old leaves faithfully. Accepted math section10 describes
   patient/block deletion. ROOT has chosen actual common scenario/calibration
   composition in section6, reusing accepted moments/solve/basis/risk/certificate.
   The current public envelope call has no scenario-builder argument. NEW fits
   therefore do not use it for the first three arms. Do not edit frozen source,
   monkeypatch module globals, or silently pick different scenarios in a runner.
5. **Total deadlines/work observations:** direct preparation/export are outside
   its public fit clock; returned nested reports do not expose all started work
   after a native crash. Add outer events/supervision and preserve UNKNOWNs.
6. **Production H adapter:** current accepted behavior uses constructed
   per-support 196-token H inputs. The deployment design identifies that old
   global multiwindow `WindowEncoder` inputs and GPU-to-CPU head placement do
   not substitute directly. The current head is image32 -> head64 on the SAME
   model device, then CPU64 numeric moments/certificate/output bridges. A shared
   declared support/image recipe and same-source production literal are needed.

None of these gaps authorizes a source edit or a real study from this design
role. ROOT integrates the small contracts before disjoint implementation work.

## 10. Module maturity map and NEW implementation allocation

| Module | Accepted reusable parts | Remaining whole-paradigm work |
|---|---|---|
| M0 data/provenance | `native_query_v001.contracts.NativeHOnlyBatch/NativeTrainingCase`, `native_relation_v002.preprocessing`, exact ancestry checks | Typed cohort/split/source/support adapter, real alias/assay eligibility and common-panel manifest |
| M1 image | Frozen `native_query_v001.encoder.NativeImageEncoder`, selected block11/norm adaptation and bound prefix caches | Shared production per-support image/geometry recipe and measured same-source encoder/head bridge literal |
| M2 joint inference | `native_joint_operator_v001.moments/operator`, full Gram/Schur/partial pooling, exact implicit/reference gradients | NEW common canonical/patient/block scenario driver and actual-work ledger; no solver rebuild |
| M3 conditional read | JCO query/readout modes; native regression; LIVE fixed-extra; same-probe direct | Typed arm registry/handle and explicit parameter/information differences |
| M4 learning/calibration | Complete finite dictionary fits; B-only basis; sealed C predictions; strict stored-float certificate; full-F fit paths | Whole-cohort five-arm orchestration, common opportunity config, initialization audit and total deadlines |
| M5 persistence | Exact JCO and own-controls source-bound NPZ_STORED/metadata, before-factory preflight, new-H constructed reload evidence | Genuine full-F direct leaf codec, arm/study manifests, all-leaf pure preflight and handle dispatch |
| M6 evaluation | Native units/masks/patient denominators and saved-array principles are specified; existing scientific results remain separate | NEW all-five H seal, once-held truth, caller-fixed patient/source endpoints and saved-only independent checker |
| M7 production/ledger | Accepted fit transactions/error costs and old trace patterns supply primitives | NEW finite runner, source/config/sample IDs, durable events, process-tree resource cap, complete/partial/failure receipt |

ROOT can keep NEW `contracts.py`, `fit.py`, `calibration.py`, `ledger.py`, `runner.py` as the small
orchestration implementation. Parallel deployment and data/evaluation designs
own the needed `deployment.py`/direct codec and data/evaluation/checker adapters.
The common calibration implementation is required by ROOT's settled decision;
no speculative initialized-state hook is needed. Reuse actual accepted learning,
solve, certificate and state validators; no reconstruction of those algorithms.

## 11. Smallest meaningful integrated check

After source interfaces are complete and ALLSTOP, ROOT can run ONE finite invented
three-patient F with B two/C one, multiple cases for one patient, nonuniform masks,
one predetermined B panel and block manifest, and a fresh held H patient. Use
the same constructed backbone recipe, widths/seed and one warmup/joint/terminal
step per independent arm. This is one five-arm integrated check, not real efficacy.

The check must cross the public composed interface: panel is learned only on B;
all three B fits reproduce it; the NEW common scenario driver gives identical
declaration IDs/whole-patient and block exclusions/original-B denominators to all
three independent dictionaries; two full-F leaves retain its gene set and reorder
to its public order; all five independent fits have observed accepted-state work;
fixed codes change and never enter the base; direct remains compiled-empty-axis;
all required outputs seal before the throwing truth reader can open once; scores
use saved arrays with the caller's prescribed patient/source weighting. Export,
fresh-process new-H load/predict for every real leaf kind, and the saved-only
checker must agree exactly at the claimed precision. Check total/nested clocks,
distinct work counters and exact source/config/sample bindings through the same
interface. Reuse already accepted mathematical unit checks rather than rerunning
old suites.

One targeted injected incomplete arm/export must retain prior complete artifacts,
report PARTIAL, prevent the all-five scoring barrier, preserve work UNKNOWN where
the leaf did not return, and trigger no automatic refit. This is the minimal
integrated failure discriminator. A separate production encoder/bridge literal
is needed before any actual scientific invocation. No real card, data/weights,
server task, superiority claim or final-mainline choice is created here.

## Completion receipt

Source reading and these two design files only. No imports, AST parsing,
compilation, tests, fits, scientific input reads, base-weight loads, server,
credentials, Git writes, canonical/index edits or new agents. Explicit ALLSTOP
after the accompanying JSON is written; no remaining writer or process.
