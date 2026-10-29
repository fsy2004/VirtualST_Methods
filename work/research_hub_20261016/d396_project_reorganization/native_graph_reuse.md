# Native M/K7 accepted graph reuse

2026-10-29. AUTHORED_UNEXECUTED. Only native_fit.py and this new report/checker
are edited. No imports/checks/fits/material reads or Git actions occurred. Design
authority: exact_graph_reuse.md and exact_graph_reuse_contract.json (the requested
exact_graph_reuse.json filename does not exist). No four-graph memory pass or
throughput improvement is asserted.

NativeSchedule adds max_retained_encoder_scenes, integer0..4, default0. Existing
saved schedules lacking the field load with0. Root may prospectively select4
only with later actual memory/resource evidence. Volatile NativeAcceptedContexts
provides add/consume/clear; it is never attached to the model, predictor, receipt
or terminal training tensor state. It retains complete EncodedScene roots for
the FIRST K canonical scenes, preserving local/halo/neighbor/full-domain paths.

Both K0 and K>0 run postobjective encoder and head with grad enabled, preserving
the SAME deterministic operation dispatch as next training. Scalar raw/Poisson
acceptance metrics use detached head outputs and detached L2 terms. Head/loss
graphs are discarded immediately, leaving only selected encoder roots. The final
step still verifies every complete scene but retains no future root. This
deliberately unifies the older no_grad postobjective dispatch; mathematical
equivalence is conditional on deterministic backend/precision, not a bitwise
claim against a different historical MHA/SDPA fastpath.

Next update recomputes head/loss from the retained live context through existing
mean_from_context/assert_current, consumes it once and backpropagates in exactly
the original canonical scene order. Unselected scenes fully replay unchanged.
All old root references are cleared before L2/optimizer mutation. Missing data
gradient checks remain before explicit L2; group/mask weighting, clipping,
optimizer parameter roles/tail LR and postupdate accepted-state metrics remain.
Snapshot/deadline/numerical/MemoryError failures discard proposed and remaining
accepted roots before loading the last coherent model/optimizer snapshot.

Guards use named parameter/buffer ownership, versions, storage metadata and
dtype/device; submodule identities/types/train flags and scalar attributes;
model/encoder/head config and fitted scaler metadata; source evidence admission
and complete EncodedScene metadata/version guards; autocast/backend/TF32/SDPA and
deterministic dispatch settings. No full parameter SHA or prefix payload scan is
performed per consume. Counter/.grad changes are allowed. Source-pinned
operation guards also bind stable instance-forward override identity, ordered
forwardpre/forwardpost hook callback entries and their kwargs/always-called flags.
The checker includes an ordinary forward-hook registration negative; no unstable
bound-method identity is used.
Forward paths have zero dropout, no augmentation and no changing running statistics;
nonzero dropout/attention dropout or training BatchNorm is explicitly rejected.
Thus no RNG state is replayed. Arbitrary custom stochastic modules, hostile .data
or external writes bypassing tensor version counters are unsupported, as with the
existing admitted fixed-evidence contract.

Work reports roots_created/committed/consumed, replay_forwards_saved, live-root peak and
terminal count. The accepted/postobjective graph generation is memory only;
created counts include proposed roots later discarded on failure; committed
counts increase only with the coherent accepted model/optimizer snapshot.
copying rollback state does not serialize it. Terminal cleanup leaves zero roots.
Checkpoint backward recomputation remains necessary and counted; this saves only
the redundant encoder forward for selected accepted transitions.

check_native_graph_reuse.run_check() is authored, not run. Tiny four-scene M and
K7-Poisson two-update comparisons check every applied parameter gradient,
objective/history, updated model and Adam state, and fresh query predictions for
K0 versus K4. It requires four fewer encoder forwards, four created/consumed roots
and no final roots. It injects a failed second proposed snapshot after one accepted
step and compares rollback model/optimizer with the one-step reference. Separate
actual context helpers reject consumed and parameter-version-stale roots. The
root must freeze the complete source union and decide the single necessary
computational invocation; real4-graph resource feasibility remains unknown.
