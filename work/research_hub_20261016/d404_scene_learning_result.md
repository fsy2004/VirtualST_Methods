# D404 frozen synthetic learning construction

PRE-RUN FREEZE: three cases, no sweep or search-until-win. This record was created
before the first invocation of `d404_scene_learning.py`. Only adjacent
`d404_math_scene.py` is imported from this project. Original core/result files
are not edited during this learning task.

Fixed design: three native rows, two genes; three fitting episodes and eight
fresh episodes per case. Every reference and query case has a distinct whole-case
group identifier. Fitting seeds404310/404410/404510; fresh seeds404910/405010/405110.
CPU float64, one Torch thread, at most180seconds of computation. Both learned
scene and contextual retrieval use twelve projected gradient updates, LR0.08,
initial plus twelve visited candidates, earliest minimum fitting penalized loss.
All model controls receive the same scalar exact gamma profile with positive
ridge0.08 count-squared. Gamma is never refitted on fresh labels.

Frozen cases:

1. H-visible niche signatures with rearranged physical layout. Native rates are
   attached to the H-supported state; raw coordinate order is changed.
2. Identical H/niche features for all sites and independent RNA-state permutations.
   Correspondence should remain ambiguous; prediction contrasts and/or gamma
   should vanish when the actual operation cannot distinguish the sites.
3. Low native rates, reference counts10*Poisson(rate/10), query Poisson(rate),
   plus independent probability0.5 RNA-private reversal. Copying reference counts
   can amplify noise; the construction does not assert this is an assay model.

Controls are explicit unlearned local H/niche retrieval, fixed fused niche,
fixed fused raw geometry, and learned full-context retrieval. Contextual retrieval
sees each row's original descriptors plus sorted relations to every query/reference
H descriptor and coordinate; it has the same full legal information. An unshrunk
fixed fused niche branch isolates the profiling effect. Pure H-nearest hard copy
is additionally a diagnostic, with both bank and query count noise integrated
analytically. Known rates live outside fitting inputs and are used only in those
analytic diagnostics. Query label counts are actual independent Poisson draws.

Results will be appended after the one frozen execution. Synthetic performance,
including any gain above20%, does not count toward the original real-data goal.

## Actual frozen execution

Executed once, exit0; all three cases completed in11.328seconds, within the
180second budget. No parameter sweep, changed settings, qualification tolerance
relaxation or repeated attempt was performed. The command was:

```powershell
python C:/Users/fsy/Desktop/VirtualST_Methods/work/research_hub_20261016/d404_scene_learning.py
```

Learning source SHA256:
`d5eac8b173a41c00ad19693a0a3ac53727ea131fe46f5ec196dcf6e1c0cfcd48`.
Reused mathematical core SHA256:
`0eece3572fc4dd99f566ee45a465fcb87970b8c936ac0e7a152e9827e0036bd5`.
Numeric records, every13-iterate learning trace and all realized native counts,
H inputs, diagnostic-only rates and whole-case group IDs are in
`d404_scene_learning_result.json`.

| Case | Scene initial -> selected fitting objective | Scene gamma | Theta movement L2 | Scene fresh count MSE | Context fresh count MSE |
|---|---:|---:|---:|---:|---:|
| Informative rearranged |32.7775 ->17.7942|0 ->0|1.4540|26.7510|26.5428|
| Symmetric uninformative |35.7037 ->35.7037|0 ->0|0|59.3403|77.7173|
| Noisy unreliable |25.7072 ->24.9329|1 ->0.04588|0.81525|6.2606|7.5069|

All fitting/fresh failed-state counts are zero. No failed qualification was
discarded or repaired by relaxing its condition. Initial scene gradient norms
are20.5815,1.25e-17 and1.53105 respectively. Informative/noisy selected iteration12;
the symmetric earliest tie selects iteration0. The raw12th-iterate gradient
need not vanish: this is a finite bounded learner, not stationary optimization.

Fresh observed-count risk for every frozen control:

| Case | Unlearned local | Profiled fixed niche | Profiled fixed raw geometry | Learned contextual | Unshrunk fixed niche |
|---|---:|---:|---:|---:|---:|
| Informative rearranged |44.4169|44.4169|44.4169|26.5428|47.2935|
| Symmetric uninformative |59.3403|59.3403|59.3403|77.7173|59.3403|
| Noisy unreliable |7.50695|7.06548|7.22163|7.50695|7.06548|

The profiled fixed controls in the first two cases choose gamma0, so this run
does not distinguish niche versus raw geometry there. Both collapse to local;
the favorable layout argument was not established by these outcomes. The
contextual control is supervised with the same finite update count and exact
gamma profiling. Its gamma is1,1,0 across cases. Its fitting penalized objective
changes29.3210->17.8341,35.5263->33.8506 and25.8525->25.8525. It is a genuine
full-query comparator, not a row-only surrogate.

Independent fresh query noise can be integrated exactly conditional on each
realized bank: mean[(prediction-known_rate)^2+known_rate]. Scene diagnostics are
18.0484,51.2361 and6.76824, versus contextual17.9621,68.2672 and7.83846.
These diagnostic rates never enter fitting or query computation. The empirical
fresh count MSE remains separately reported; the diagnostic is not substituted
for the observed endpoint. Three fitted and eight fresh cases per law do not
establish a stable method ranking.

The separate hard-copy diagnostic integrates reference and query count noise.
For noisy/unreliable law its marginal risk is22.8333, versus9.33333 for the
uniform reference mean; realized fresh hard-copy MSE is18.0625. In the symmetric
case, the respective analytic risks are93 and51.6667. In the informative law,
hard-copy analytic risk18.3333 is below uniformmean51.6667; its realized fresh
MSE23.5208 is also below our learned scene26.7510. This explicit losing outcome
remains recorded even though hard copy is a diagnostic rather than a tuned
scientific baseline.

## What learned, what collapsed, and the resulting mathematical repair

The informative result does NOT show correspondence learning. Gamma is exactly0
at every visited theta. Its initial gradient vector is
[-14.4796,0,0,14.6267,0,0,0,0]: only unary metric and entropy/temperature move
through the local branch. Their selected values become2.12442 and0.3; structural,
Pearson, relation and scene-gate parameters remain at initialization. Thus all
improvement over the unlearned local branch in this case is attributable to
learning a better local predictor. It is algebraically identical to that learned
local predictor. The stronger contextual control is slightly better, and H-nearest
copy also wins on the realized fresh draws. Local unary features here contain
the full visible niche signature, so this construction does not isolate a remote
landmark that is unavailable to unary matching.

Symmetric H produces the intended ambiguity: scene gamma0 and native row
prediction spread only8.88e-16, with no parameter movement. Contextual retrieval
has additional coordinate-context features, fits chance position associations
in the three training cases and worsens fresh count risk. Its extra information
is legally available to both methods but scientifically uninformative under this
constructed random molecular permutation. The failure is preserved, not hidden
by suppressing the control.

Noisy/unreliable inputs produce nonzero gradients in every scene parameter and
genuine scene/local/fallback learning. Gamma moves
1,1,1,1,0.9481,0.8487,0.7375,0.6170,0.4904,0.3624,0.2400,0.1320,0.04588.
Unary weight drops0.8->0.15949, entropy rises0.9->1.31007, and relation weight
drops0.7->0.43241. The selected native fitting risk24.93275 is below the initial
unlearned local25.85245, and fresh MSE6.26060 is below that local7.50695 and the
fixed fused niche7.06548 on these eight draws. These are limited observations of
an invented noise law; no contribution-specific or real-world gain follows.

The resulting material mathematical issue is an exact-profile training dead
zone. For parameters affecting only j, the envelope derivative is proportional
to gamma. At gamma0, every correspondence-only gradient is exactly0 even if
another distant theta would give a useful joint branch. The finite theta update
has no general mechanism to leave that face. This is not a derivative bug: it
follows from the exact objective. Positive-overlap projections prevent solver
rejection but do not remove this outer learning dead zone. A scene gate mixed
with fallback and fixed overlap0.72 can also make j a more attenuated version
of an already informative local mean, making gamma0 plausible.

A concrete repair for the next construction is a **finite auxiliary proposal**
rule, not an altered envelope derivative: at a profiled-gamma0 iterate, propose
a bounded theta update using the fully supervised joint-branch risk gradient,
then recompute exact gamma and evaluate the ORIGINAL profiled objective. Admit
only a lower original objective, with a prospectively fixed finite number/size
of such proposals and earliest-index ties. This can move a joint-only direction
despite the zero envelope gradient without pretending the auxiliary gradient is
the gradient of the profiled loss. It can still fail when every bounded proposal
remains gamma0; the proposal is neither a convergence guarantee nor evidence of
utility. Separately, a prospectively fixed overlap1 state and a correspondence-
necessary remote-landmark construction could distinguish forced attenuation
from inadequate coupled matching. They would change the frozen finite operation
and must retain this original negative record.

Neither proposed change was executed here. No new hyperparameters were chosen
from these fresh outcomes. The run supplied actual count-supervised learning
and an outer-optimization failure mechanism, while leaving scientific utility,
grouped biological generalization and the original real>=20% target unproven.
