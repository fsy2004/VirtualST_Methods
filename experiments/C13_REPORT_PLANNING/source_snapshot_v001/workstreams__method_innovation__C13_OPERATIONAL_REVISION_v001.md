# C13: complete local search states into feasible molecular reports

2026-09-26 Asia/Shanghai. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. Owner: `/root/c13_operational_revision`; assigned `gpt-6-astra`, effort `ultra` in the hub dispatch and ACTIVE_TASKS. Independent runtime model/effort telemetry is unavailable to this child. Design only; this document authorizes no implementation or experiment. Recovery ended at 2026-09-25 17:12:15 UTC; the 15-minute design deadline is 17:27:15 UTC. The companion JSON binds actual reads, limitations, timestamps and this document's hash.

## Decision

Prepare one new prospective **C13-B1** comparison of incumbent-completed mask DP, retaining the original root-only mask DP as an attribution ablation. First integrate the separately registered C13A exact shared initializer. Give the same generic completion operation and early feasible-root update to SET-DP. Keep warm/cached HiGHS and the full joint-risk greedy/exchanges. The three genuine controls remain mandatory; beating the root-only ablation alone cannot advance the method.

The revised computational hypothesis is specific: a useful native molecular subreport may become available long before all root frontiers finish. Combining it immediately with a feasible external incumbent may improve the delivered whole report within one second. The mask DP still retains several joint-failure patterns at a cost, whereas SET-DP optimizes one scalar frontier under each scenario envelope. Unlimited exact searches target the same optimum. No new learner, priority claim, superiority theorem or initial N3 effect is asserted.

This is an operational method revision, not C12's reserved bug repair. Preserve C12 source, attempts, results and failure interpretation. Do not change the field law, query operators, physical budget, risk limits, one-second cap, advancement bars or informativeness screens. Original N3 magnitude and nonlinear heterogeneity remain explicit; fitted-model, calibration and real-patient S5 evidence are still absent.

## Actual evidence and uncertainty

- C12's only scientific context is `SUPPORTIVE_62001_m16_c00`. Common preparation reached 1.0006346 seconds; `arms` is empty. There is no timed candidate/control comparison and no primary m32 cell. The status remains UNCERTAIN/computationally infeasible.
- The retained reference is numerically optimal according to HiGHS: utility `28428/400=71.07`, risk `18/400=.045`, cost128. Independent saved-native replay checks its truth, utility, risk and cost, not global optimality. It selects64 leaf regions; expected nonleaf utility is0. This is an applicability warning, not a failed candidate screen: no candidate report exists. Keep the unchanged candidate nonleaf screen.
- The accepted reference warm start has60 selected regions and utility `25324/400=63.31`. It is an incomplete common-stage incumbent, not the output of a completed greedy control. Its gap to the reference cannot establish comparative headroom or a computational effect.
- Sol's single saved-array profile reports compiler .0916014 seconds and incomplete greedy .9070060 seconds, with213432 conflict calls,3119 state reconstructions,103600 mask-mass calls and104797 clock checks. `validate_state` accounts for only .0194592 cumulative profile seconds. Instrumentation changes timing, and cumulative entries overlap. These observations support removing repeated interpreter work, not a measured speedup or a dominant whole-report-validation explanation.
- Source inspection confirms that C12 mask-DP evaluates root candidates only after recursively obtaining both child frontiers. An expensive descendant frontier can therefore consume the remaining deadline before any new root incumbent. This is a finite-work exposure established by code structure; it was not observed in a timed C12 arm, because none ran.

## Three operational formulations

| Formulation | Delivered object and useful action | Main limitation / disposition |
|---|---|---|
| Retain C12 root-only mask DP after shared acceleration | Exact bottom-up `(cost, failure union, utility)` frontier; improve only at the root | Correct and still untested. Retain as ablation. Shared acceleration alone might suffice, but root starvation remains possible. |
| Incumbent-completed mask DP | Each completed local antichain is immediately combined with the compatible part of a complete feasible incumbent | Selected. It changes when useful molecular combinations can be delivered, with extra completion/verification cost. No asymptotic improvement is promised. |
| Scenario-envelope conditional planning | Choose an allowed failure envelope; solve a scalar spatial knapsack and expose any feasible complete report immediately | This is the existing genuine SET-DP decomposition. Strengthen its anytime behavior with the same completion helper; do not rename it as the candidate. A learned envelope policy would introduce an unmotivated training dependency here. |

The immediate problem is finite report construction on an already supplied common field. Introducing another neural density or hazard head would not diagnose this failure. Exact shared acceleration is implementation enablement for every formulation, not candidate-specific innovation.

## Exact completed-report operation

Keep the C12 option universe, strict native `C>5/4` and `H>37/32` truths, nominal consistency witness, rational scenario masses, physical support union, and canonical incidence code. Write an option's cost, failure mask and integer utility as `b_a, F_a, z_a`; the law denominator is `D`. For a report `S`, let `b(S)=sum b_a`, `F(S)=OR F_a`, `z(S)=sum z_a`, and `w(M)=sum_(s in M) mass_num[s]`.

For each epsilon in the fixed ascending grid `.02,.05,.10,.20`, retain one independently verified incumbent `S_e`. For a spatial node `v` and a generated local antichain `T` contained in its subtree, define

```
D_v(S_e) = {a in S_e : node(a) is an ancestor or descendant of v, including v}
E_v(S_e) = S_e \ D_v(S_e)
S'       = E_v(S_e) union T
b'       = b(S_e) - b(D_v) + b(T)
z'       = z(S_e) - z(D_v) + z(T)
F'       = F(E_v) OR F(T)
feasible = (b' <= B) and (w(F') * epsilon.den <= epsilon.num * D)
```

Every region in `E_v` is disjoint from `v`, so `S'` is an antichain. **Remove a conflicting ancestor in full.** Its entire question utility and footprint disappear; do not credit an unreported sibling portion or automatically split its molecular statement. This conservative parent-overlap rule is the fallback. Reject a completion if its geometry falls outside this laminar contract.

Failure unions are not subtractive. Maintain world multiplicities `n_s(S)=sum_(a in S) 1{s in F_a}`. Removing `D_v` yields `n_s(E_v)=n_s(S)-n_s(D_v)` and `F(E_v)={s:n_s(E_v)>0}`. A shared failure bit must remain while any external option still uses it. A direct external OR is an equally exact implementation. Any external-summary cache is keyed by incumbent version and node; invalidate it on every accepted update.

Compare complete reports by the frozen tuple `(-z', b', w(F'), code(S'))`. Reject lower utility cheaply; equal utility still uses all frozen tie rules. Canonical code is a Python-size integer over the unchanged option universe, not a truncated uint64. Only reconstruct the selected list and perform full independent verification for a potentially improving feasible report. Check the clock before verification and immediately after it. Commit only if verification finished before the deadline; otherwise keep the earlier verified incumbent. A batch overrun never donates a later solution.

The local DP remains independent of the current external incumbent. Use the exact C12 merge and clarified merge-stable dominance. Do not prune a local state because it fails with today's incumbent: it can become feasible with another external report or at the root. If a state is globally impossible under `B` or the largest epsilon, the existing exact pruning remains valid.

### Deterministic callback schedule

Use coordinate left-first postorder for subtree merges, with the following explicit early emissions; no outcome-tuned priority, beam or additional sweep:

1. On entering a node, emit its empty/local C/H/CH states before descending. Process local kinds in C,H,CH order.
2. On return of the left child, emit each retained child state padded by an empty right child as a complete report within the parent. This reports only selected questions; omitted tissue is abstention, not assumed truth.
3. During the normal child Cartesian merge, emit each feasible generated state before global Pareto pruning. Use the frozen deterministic child frontier ordering. A cached exact subtree emits its remapped retained states in that same order.
4. Each emission calls the completion operation for all four epsilons in ascending order, using the latest incumbent for that epsilon. All scans, reconstruction, cache access and validation consume the arm's remaining time. Completion deduplication is allowed only at identical `(epsilon, incumbent version, spatial node, local state)`; seeing a local state under an earlier external incumbent cannot suppress its later callback. Its cost is charged.
5. Root emissions use `E_root=empty` and preserve the original exact root comparison. On fully completed search, the result is the same exact optimum with the clarified ties. With a deadline, only the best verified reports are promised. Earlier states need not be revisited after later incumbent changes; there is no local-search convergence claim.

No extra proposal enters final calibration: there remain at most four final reports. Before any later learned/calibrated experiment, freeze deterministic work quotas and cache initialization independently of calibration, as C12 already requires. A wall-time-dependent incumbent does not inherit exchangeability merely by using this helper.

### Possible action difference, not observed headroom

In the existing four-pair desk law, the two pairs A,B share a .03 failure world. Suppose a feasible incumbent reports their parent CH option, with cost4 and expected utility1.94, while external content is compatible. Replacing that parent by either one child CH has no positive utility gain, so the stipulated positive-value one-option exchange need not accept it. Replacing it by both child CH options retains cost4 and the same .03 failure event but yields3.88. The local DP can expose that pair and complete the external report before an unrelated root subtree finishes. Root-only DP cannot yet publish it.

This conditional arithmetic witness does not prove that the common three-lambda greedy reaches that incumbent on the registered generator. MILP and strengthened SET-DP can find the same pair. It demonstrates a valid operational action and an appropriate deterministic fixture, not candidate-specific superiority, biological value, or an experiment performed here.

## Strong rivals and absorption

The strongest structural rival is **SET-DP with the same completed-report helper** inside scalar tree knapsack. Its stored state still maximizes utility at a fixed cost under an envelope; it need not store the candidate's alternative failure-mask frontier. That scalar winner can fail the external-union risk check even when a lower-value local state would fit: reject it, without claiming that the decompositions became identical. Also check every optimistic *complete root report* immediately: if its actual exact union risk is feasible, update the relevant incumbent without waiting for a maximal envelope leaf. This is a lawful strengthening even when its branch-bound interpretation remains optimistic. All these operations are charged.

Keep actual warm-started/cached bundled HiGHS with its matrix reuse, presolve, four solves and predeadline feasible incumbents, and keep all four-epsilon/three-lambda/two-exchange common greedy semantics. Do not give a completed-report helper to the candidate while withholding it from the naturally compatible DP rival. No rival receives another arm's post-search incumbent for free; the separate reference alone retains the all-arm warm start.

Failure cases are explicit: common time can still exhaust one second; completion can cost more than it gains; useful local states may arise only after expensive dominance; the reference optimum may be leaf-only while the required nonleaf screen remains unmet; generic MILP or SET-DP may already attain the useful ceiling; dispersed adverse masks can expand the frontier exponentially. If strengthened SET-DP absorbs the effect, report that fact. A benefit only against root-only DP identifies an anytime implementation weakness and does not pass N3's advancement gate.

## Prospective next card: C13-B1

This is a concrete recommendation for the hub's next finite card, **not an active run authorization**.

**Dependencies and source scope.** Accept hash-frozen C13A equivalence/deadline results first. Reuse its exact shared initializer; keep the native truth compiler unchanged initially. Implement new `src/c13_report_planner.py`, `src/run_c13_report_planner.py`, `tests/test_c13_report_planner.py`, and `experiments/C13_REPORT_PLANNING/`, after the hub assigns their ownership. Import immutable C12 primitives or copy them with source hashes; never edit C12 files. Add one completion helper, versioned external summaries, emission hooks, SET early updates, and explicit root-only mode. Runner changes are five-arm rotation, provenance, per-stage clock/CPU fields, incumbent-update records and new run identity; generator and all scientific constants stay identical. Do not add further algorithm tuning parameters.

**Necessary deterministic checks.** Test ancestor removal without sibling credit, shared-world multiplicity removal, exact full-report ties, deadline rejection before/after validation, tiny full-work utility equality with exhaustive antichain truth, and a deterministic partial-search fixture showing a valid early update. Require the candidate's clarified canonical ties; do not require every genuine solver to return the same equal-objective report. Verify strengthened SET remains objective-exact when completed, and cache-hit callbacks reflect the current location and incumbent. Existing untouched solver-start evidence may be reused; do not repeat unrelated adapter tests. Proposed additional C13B correctness allocation: at most30 whole-process CPU seconds/90 external wall seconds, one thread,512MiB/8MiB, all attempts retained. The hub must register this allocation explicitly. C12's56.5786607-second conservative deterministic ledger and C13A's distinct allocation remain visible; none is reset or silently transferred.

**First scientific checkpoint.** After source/config freeze, run exactly one new five-arm attempt reconstructing the already observed `SUPPORTIVE_62001_m16_c00`, named `C13B1_SUPPORTIVE_62001_m16_c00_a1`. Verify the retained native-file hash `bfdf53eb349ea6fdcf77a111cab9749e95d07823cd29d30ce44f5912634e449b` before the attempt. Inside the common report clock call the original frozen `development_context('SUPPORTIVE', 62001, 16, 0)` builder: descriptor draws and native-field construction must be charged exactly as for later contexts. This reconstructs the same observed instance; it is neither a new sample nor untouched or independent. After timing, verify generated native C-order array SHA256 equals `66bdf8d47e9c51e75c0f6132e5d23dee2979cf8b25a2d9042daffab0ba14687d`; mismatch is a technical stop. Keep file and array hashes distinct. Reuse the retained NPZ without writing a duplicate. Charge the native builder, native compiler, acceleration tables, cache baselines and the entire completed common greedy to each arm's one-second allowance. Imports, pre-attempt file verification and post-timing hash guards remain in total resources. Loading prebuilt Y outside the clock cannot replace charged generation.

Use arm order `[completed_mask_dp, milp, completed_set_dp, greedy, root_only_mask_dp]`, rotated left by `(seed_index+context_index+scale_index) mod5`. Give each non-greedy arm the identical post-common primitive-cache baseline; all solver-private work stays arm-local. Root-only is an attribution ablation and is not a fourth superiority comparator. Retain all four proposals and all actual overhead. If common time exhausts one second, stop immediately with computational uncertainty; no solver-only win or extra latency is allowed.

The existing numerical reference at this exact native hash may be reused as a retained bound/feasible certificate for this first checkpoint, with its provenance and previous ten-second cost shown. Do not rerun it merely to improve a reference timing. A new exact feasible utility above its reported upper bound is a technical contradiction requiring diagnosis, not an automatic candidate win. New supportive contexts still require the frozen up-to-ten-second warm reference procedure. The old first context and new attempt are separate records; never select the better timing.

Record common completion/time, solver-entry status, first strict utility improvement and its verified timestamp/transition, count of completion proposals/accepted updates, time in dominance versus completion, final full selected IDs, native truth/risk/cost/type/granularity, and whether root completion was reached. These establish whether the proposed action was operationally possible. A missing improvement on this single context is a negative checkpoint, not a new effect gate or a license to retune. Invalidity, missing comparisons, cap failure or unverified output stop continuation. With valid completed comparisons, continue only under the hub's prospectively frozen finite campaign; do not require a favorable first-context gap to proceed.

**Campaign and unchanged decision.** Keep SUPPORTIVE62001/62002 at m16/32, eight contexts each; ADVERSE at m32; deterministic NULL;72001 unopened. The seen c00 remains one development context, not an added replicate. Require in each supportive m32 seed at least1 additional expected correct question and at least5% over each genuine control, the exact256-sign-flip rule at `.05/3` with its stated symmetry assumption, reference headroom including the combined absolute/relative ceiling, exact risk/cost, both C/H at least10% of candidate utility and nonleaf at least10%, unchanged precedence and NULL abstention. Do not choose an easier generator when a control or nonleaf constraint closes headroom. No pass can be inferred from the first checkpoint.

All new scientific attempts, ablation work, references, imports and startup remain charged against the original cumulative900 CPU/1800 wall-second science ceilings,512MiB/64MiB, one numerical thread. Latest retained C12 charge is4.27467 conservative CPU seconds/15.4200943 external wall seconds; re-read the ledger before allocation. This design adds no science budget and grants no automatic repair or reserved-seed opening. A candidate source change after outcomes requires another explicit prospective method record, preserving the failed attempt.

## Reading and claim boundary

The complete current mandate and PLAN4.13 were read in bounded segments; the plan/state were reread after concurrent D072 integration. D034/D067/D070-D072, the C13/C13A cards, complete C12 method/clarification/config, final-source acceptance, result metadata and report summary, full independent replay and full diagnostic records were inspected. Relevant planner source sections were read directly; the entire solver implementation was not reread and no source was imported or executed. The result's large selected-ID arrays were parsed for counts rather than individually audited; root's independent native replay remains the audit source. The JSON records precise read depth and hashes.

No network search or primary-paper read occurred. Existing C12 attribution to joint-chance DP, scenario grouping and decision-diagram methods is inherited only at C12's recorded abstract/documentation reading depth; no new literature completeness or novelty claim follows. No science, solver, timing efficacy rerun, source/core/Git edit, installation, download or server action occurred. The only authored files are this Markdown and its JSON receipt. This frozen design is ready for the hub's concrete next card, not evidence of an initial methodological effect.
