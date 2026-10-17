# Native micro: bounded diagnostic decision map

2026-10-17 / LITERATUREV003 v011 / D223. **COMPLETE_STOPPED; ALLSTOP; no children.**
This is prospective interpretation guidance, not a run result, release, source
freeze, new scientific mainline, or permission to extend a run. The companion
`literature/cross_domain_20261016/v011_native_micro/micro_decision_map.json` pins
small text as read at 12:03 UTC. METHODV013 is actively preparing micro source;
its interface pin identifies an inspected version, not final implementation.

## Current comparison and decision

PLAN7.9 supersedes the earlier five-arm execution proposal for the first real
screen: four fitting and four adaptive scoring cases, 128 fit-defined genes,
seeded H/geometry-only selection of 16 fitting/32 scoring supports per case;
`frozen_token_MIL`, `adapted_profile_BP`, `adapted_profile_observed`. Proposed
limits are 64 BP updates/12 observed outer cycles, 300 seconds/arm and 2400 seconds
overall. Exact source/card/support/release admission remains root-owned. All
three selected states and twelve H-only predictions precede held RNA opened once
per case for all arms. A valid saved artifact and independent root check precede
efficacy interpretation; partial execution has no primary result.

For each scoring case u, r_u=100(1-MSE_observed,u/MSE_frozenMIL,u), and
R_micro=mean_u r_u over all four cases. Target R_micro>=30%; useful requires
strictly >20%; <=20% misses the requested minimum. Retain unrounded values, every
case/arm, raw MSE, spread and costs. Win count and ratio-of-mean-MSE reduction are
descriptive; there is no 3/4 gate or strongest-internal primary veto. Zero-reference
handling is explicit: both zero gives zero reduction; positive candidate error
against zero reference makes the relative primary undefined, without dropping a
case. This is one adaptive sampled-support screen, not full-support or independent
confirmation.

Frozen MIL versus either adapted profile arm is a **pipeline** contrast combining
adaptation, family restriction and optimizer. Adapted unrestricted MIL is absent:
the micro cannot isolate adaptation from the profile-family effect. BP versus
observed shares the profile forward family and is an explanatory finite-optimizer
contrast. Its two different iteration counts do not certify matched convergence.

## Read the optimization evidence before assigning a cause

The training objective is a masked case-weighted Gamma-Poisson working score plus
profile barrier and original-anchor ridge. It is not raw observed-count MSE;
`data_loss` in the gradient helper is also a working score. Compare objective
changes within an arm; absolute MIL/profile objective values include different
profile-prior terms. A fresh gradient must name its parameter blocks and state:
BP logs pre-update gradients with a post-update score; observed may expose a
head-at-current-image diagnostic or fresh joint-state diagnostic. Missing fresh
diagnostics are UNKNOWN, never zero. The frozen backend guarantees objective/
history fields, not a raw training-MSE curve; use such a curve only if already
produced under the released fitting boundary. This document requests no refit or
extra outcome replay to manufacture it.

All heads start from fitting-only q=gene_mean+.01; epsilon alters initialization
only. The profile head has positive exponential amplitude and unequal positive
simplex gates/profiles, with the same constant gene mean as MIL; ridge anchors
are captured afterwards. Nonconstant terminal coefficients start at zero.
Consequently an initial zero image/fusion gradient is expected by the chain rule;
interpret image gradients after head feature coefficients have changed. Positivity
and common initialization do not establish adequate learned scale or family
capacity. The finite profile cone mu=A V B remains restrictive.

The image/fusion path is float32 and the affine/profile head float64 on CPU.
Observed head and image proposals test the full current objective. Accepted head
state survives a later image rejection/deadline. Tolerance-level acceptance can
be tagged NUMERICAL_PLATEAU, and BP accepts a completed transaction without a
monotonicity claim. Therefore accepted flags/counts are neither strict progress
nor joint stationarity. A hard interruption can preserve only the last committed
checkpoint, not an unexported in-flight inner head.

## Outcome branches and the corresponding changed algorithm

| Evidence in the admitted result/metadata | Supported diagnosis and next construction | Cause still unidentified |
|---|---|---|
| Stage0, identity/order/mask/A, replay, nonfinite, seal or checker failure | Implementation/interface validity is unresolved; repair the concrete adapter, precision, gradient or persistence invariant in a NEW version. Do not publish a partial primary. | Scientific idea, family capacity and H signal. A Stage0 pass alone also does not prove global fit feasibility. |
| Deadline/OOM/work cap before useful completed learning | Measured pipeline/resource limitation. Change the responsible algorithmic storage/replay/solver schedule in a NEW prospective version, preserving identical units and accounting for all work. | An optimum, scientific failure, or permission to enlarge the old cap. |
| Objective/raw training MSE flat; fresh nonzero gradient; few accepted useful steps or repeated rejections | Finite optimization remains limiting. Localize head root/CG/descent versus image trial/replay. A concrete conditioning, block scaling, preconditioning or acceptance mechanism is the relevant change. | Which mechanism dominates without the corresponding diagnostic. More steps alone do not identify it. |
| Objective flat with small or unavailable gradients | Check state freshness and initial zero image-gradient mechanism first. Small head gradient/IMAGE_GRADIENT_ZERO is at most block-local evidence; absent fresh joint gradients leaves convergence unknown. | Global optimum, family adequacy, or absent morphology signal. |
| Nonzero image gradient but numerically identical trial state/score, or repeated NUMERICAL_PLATEAU | Inspect already-recorded representable float32 displacement, replay identity and acceptance tolerance. A precision-aware parameterization/step and acceptance rule is a candidate NEW repair if that mechanism is evidenced. | Quantization versus flat loss, small steps, finite tolerance or a different stall; CPU64 head does not settle the image path. |
| Working objective improves but raw training MSE does not | Optimization of the declared score can succeed while finite-family/penalty/weight projection differs from raw-MSE utility. Derive a prospective primary-aligned or better noise/scale-aware estimator if this mismatch is material. | A coding fault or failure of unrestricted mean propriety; do not retune the old score after held outcomes. |
| BP learns while observed stalls/fails; same-family source/inputs valid | Observed solver/acceptance/finite-cost mechanism is implicated. Repair the failing head/image block or retain the simpler BP algorithm in the next construction. | A profile-family or whole-task impossibility. |
| Observed improves training objective faster than BP, but held MSE is equal/worse | Finite optimization benefit, if costs support it, has not supplied predictive solver utility. Change generalization/estimator structure rather than pursuing inner accuracy alone. | General solver superiority or a unique solver contribution. If both predict equally well, BP may explain the pipeline gain. |
| Training raw MSE improves, held raw MSE stays poor | Generalization, capture/source/assay shift, finite-sample overfit and representation remain candidates. Derive a specific fit-only regularization, transfer or scale-robust mechanism in a NEW version. | Which cause dominates; no held calibration, extra seed/panel or old-run rescue. |
| Frozen MIL succeeds while both healthy profile learners fail | The combined adapted-profile pipeline is weaker on this screen. A changed profile representation or adaptation mechanism is warranted only as a hypothesis. | Profile restriction versus adaptation versus fitting opportunity; the omitted adapted-MIL contrast is needed later for attribution, not added to this micro. |
| Row-mean/panel-mass error improves, within-row/spatial differences do not | Gain is consistent with scale/total correction; retain that attribution. A useful shape claim requires a changed coupled head/spatial representation with relevant evidence. | Biological composition/state recovery. The SSE split is mask-dependent algebra; mass covers observed panel genes only. |
| Both profile solvers are healthy yet raw fit and held errors remain poor | Finite family, features, support/assay and unresolved signal remain joint explanations. Reconstruct a specific responsible assumption using source and diagnostic evidence. | No-H-signal or task impossibility from one tiny negative screen. |

Spatial diagnostics use common observed-gene edges only. Seeded disconnected
micro supports may have no usable edge: report UNAVAILABLE, not zero spatial
error or smoothness. A helpful R_micro establishes a bounded development signal;
all adverse cases and BP/MIL attribution remain. A negative R_micro establishes
failure of this finite pipeline on this screen, with the above unresolved causes.

## Oracle/reference/known-law roles and next boundary

Known-law checks assess the implemented mathematics on their specified law;
success is not real H&E efficacy, and failure first localizes that check's
mathematics/implementation. An independent reference sharing the exact forward
object, mask, objective and fixed representation can test a conditional solver.
An oracle using privileged amplitudes/features is diagnostic only: oracle success
with learned-image failure points toward representation/learning/information
estimation; oracle failure needs reference/numerics/family checks before a
scientific interpretation. A representable oracle versus restricted-family gap
identifies a restriction only for that instance. Arbitrary factor recovery is
not the native-mean target. No oracle is an H-only primary comparator, and no
old oracle/teacher run is reopened here.

Every warranted repair means a concrete changed mechanism plus NEW prospective
source/card/output; it does not authorize retries, longer old runs, new bars,
new arms or a new scientific mainline. Positive micro evidence can motivate the
root's proposed full-support/strong-control study; material direction remains
the user's choice. This packet read/hash-pinned small text only: no author/model
imports, tests, fits, arrays, outcome replay, biomedical payload, weights,
credentials, GPU, server, downloads, Git, canonical/index edits or child agents.
