# D405 V039 nuisance-conditioned overlapping-programme source

Status **UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION**. Standalone
implementation of the current sustained whole-operation transition in
`d405_programme_learning_v039.md`; not stacked with the Gamma/tree or one-bit
allocation prototypes. Only four new overlap files were authored. Existing
programme/allocation sources, original modules and Git were untouched. Only AST
parsing was executed; no import, fit, real data/labels, extraction, installation,
download, server or scientific execution was performed. Root/independent
checker owns actual integrated checks of these pinned bytes. Source existence
does not select a scientific mainline or prove broad useful innovation.

## Complete scientific operation

The predictor reuses actual canonical HField, TrainingField, FeatureScaler,
WholeHEncoder and PartitionContract. Native supports, recorded geometry, local
attention and all-key full-field context are retained; target-ID queries still
encode the complete supplied H. The reused H encoder returns a learned simplex
f, and bounded affine-plus-tanh heads provide BOTH node eta(H) and chain-edge
J(H) potentials. A separate positive bounded total head d(H) acts on the same
learned H representation. This is an explicit restricted H map; E0 descriptors
are not cells and unlabelled statistical programmes are not biological atoms.

For declared P<=6, all K=2^P configurations are enumerated lexicographically,
leftmost bit slowest. Their normalized probabilities are the exact bounded
chain energy softmax. The ordered fixed auxiliary block A may contain any
number >=2 of original panel genes; B contains EVERY remaining gene. Auxiliary
composition has shared unknown logits v+Uz, with the first ordered A row fixed
identically at zero to remove the softmax shift gauge. Unknown U and W are
small seeded nonzero values; no programme labels, known rates or emissions are
given to learning. Native all-panel prediction is

    m_A = d(H) sum_z p(z|H) softmax_A(v+Uz),
    m_Bg = sum_z p(z|H) exp(b_g+W_g z).

For structured mode the B expression is exactly the tilted tree-partition
mean, exp[b+A(eta+W,J)-A(eta,J)]. This implementation deliberately enumerates B
as well as A, so it also admits unrestricted flat state responses through the
same integration API. It does not claim the O(nP|B|) tilt implementation cost.
No log-rate or prediction clipping is performed; parameter boxes restrict the
actual model before scoring. Natural-rate/energy ranges have explicit finite
caps. Auxiliary predicted total equals d(H); query never uses measured N,
source multiplier, count, mask or private posterior.

## Teacher, full objective and finite learning

The conditional teacher is the exact K-component Multinomial(N,pi(z)) mixture.
Eligibility requires the ENTIRE fixed A block observed. Missing A genes are not
zeros and partial totals are never normalized into a fabricated teacher.
N=0 remains eligible and supplies conditional probability one. Native MSE uses
ALL original observed A+B entries including observed zeros and partial-A rows.
Within each source it divides by that source's original observed-entry count,
then averages sources equally. Conditional NLL averages complete rows within
each source, then averages the original source set equally. A source lacking
complete A rows contributes zero teacher by a fixed convention; its native
weight does not change. Inherited PartitionContract requires some fitting
observations for every reported gene and nonempty native entries per source;
entirely unmeasured panel genes are refused, not silently inferred.

This source-free allocation channel assumes conditionally independent programme
states across supports, JOINT conditional independence of the nuisance scalar
vector and programme vector given H/source, programme-independent auxiliary
total, and the same scalar capture/dispersion across A genes. Integrating a
shared source scalar may correlate totals while leaving the allocation product
intact. Gene-specific capture or independent per-gene Gamma noise violates this
simple cancellation. Complete-block selection must preserve the conditional
law. A native mean also requires the scalar conditional mean d(H); B needs its
separate conditional mean-one nuisance law. Source/H transport is unproven.
There are no source-private composition offsets whose new-source mean would
silently become undefined.

The fitting initializer uses fitting-only source-equal H preprocessing, seeded
small node/edge/U/W weights, zero potential biases, pooled complete-A logratios
relative to the reference gene with a fixed floor (uniform fallback), d from
complete-A total means (declared positive fallback), and b from masked fitting
B means. Bounds are applied before evaluating the objective. No held counts,
witness bits or known component assignments enter. Unknown latent meanings,
component permutations and hypercube embeddings are not certified by seeding.

Every finite M step refreshes the exact normalized K-state posterior, forms
the negative conditional EM surrogate INCLUDING q*log(q), and jointly updates
all H/potential/composition/total/native parameters by projected gradient with
bounded backtracking. Each trial includes the SAME full-panel native MSE and
sum-of-squares parameter penalty. Both the surrogate and actual full objective
must be finite and nonincreasing before accepting a changed proposal.
Likelihood-only multinomial MLE updates are not substituted. Rejected or
exhausted trials restore the incumbent and record their reason. Nonfinite
gradients retain the incumbent; a nonfinite initializer raises. The finite
budget is explicit; no global-optimum or stationarity guarantee follows.

## Strong sufficient-K flat competitor and removals

`OverlapConfig(free_flat=True)` retains EVERY structured parameter and operation
and adds: a K by (|A|-1) auxiliary-logit residual table (reference A row still0),
a K by |B| native-lograte residual table, and by default a (K-1)-output affine
energy head on f (reference configuration0 energy residual0). Optional
`flat_prior=False` freezes only this added gate route; it does not silently
claim a fully released prior. All optional coefficients start exactly0 and
optional head construction forks/restores the RNG. Thus same-seed shared
parameters, initial native/teacher predictions and complete initial objective
including ridge are paired. Extra parameters add exactly0 initial ridge.

Zero residual retains the complete structured family at its original bounds.
Nonzero residuals release every state emission/lograte and configuration
energy within their declared finite boxes, keeping the original tree energy
route as a retained subfamily. This is a substantive sufficient-K flat rival,
not an artificial P-state mixture. It has more parameters and finite work;
no universal categorical-map approximation, free capacity matching or better
finite optimizer is claimed. The affine energy residual is bounded by twice
its coefficient bound because f is a simplex; existing tree energy remains
bounded separately. The report counts actual optional parameters:

    K*(|A|-1) + K*|B| + (K-1)*(R+1)  [last term only if flat_prior].

`OverlapFitSpec(alpha=0)` is actual native-only teaching removal.
`OverlapConfig(edge_zero=True)` removes structured prior edges; with free_flat
enabled its additional configuration gate can still encode interactions, which
is stated explicitly rather than called a globally independent prior.
These controls supply lawful comparisons, not scientific results. The earlier
same-teacher smooth native residual control remains in its frozen one-bit
allocation source and is not stacked into this alternative.

## Persistence and cost

The strict prediction artifact contains H preprocessing, H/potential/total
heads, ordered full panel and A partition, v/U/b/W, canonical configuration order
and reference gauge, optional flat residual tables/head, bounds and fitting
ancestry. It excludes counts, masks, responsibilities, observed totals, source
posteriors and optimizer state. Reload checks exact key closure, dtype, shape,
finiteness, CPU location, parameter-specific bounds and equality of deterministic
configuration/edge-statistic buffers. Query requires HField only; target IDs
retain complete supplied H context. This is prediction persistence, not
training resume; caller file serialization/publication is outside the no-IO
learner. Exact source bytes are pinned by the external JSON; artifact ancestry
records implementation filenames.

Enumeration costs O(nK(P+|A|+|B|)) per pass plus the full H encoder, with reusable
O(K(|A|+|B|+P)) state tables and O(nK) responsibilities. Gene blocking avoids a
single n*K*|B| broadcast, but the implementation retains complete-field
responsibility tensors and autograd graphs. It does not claim streamed nK
storage, arbitrary-P scalability or actual memory/runtime qualification.
Flat mode adds its table storage, O(nKR) gate work, and charged gradients/trials;
finite backtracking multiplies objective passes for every mode.

## Consequential open scientific joints

The useful restriction is shared log-ratio and log-native effects across
overlapping configurations, allowing response pooling under correct reusable
effects. H-dependent coactivity must have actual repeated fitting support;
absent combinations do not determine held-H J. Unknown K-component multinomial
mixtures can be weakly identified or equivalent at small totals, redundant
bits/hypercube embeddings may preserve observables, and auxiliary identifiability
does not by itself identify B means. Sufficient mixture moment conditions in
the construction record are population assumptions, not finite-source evidence.
Gene-specific capture, source-varying composition, wrong target transport or
misspecified sharing can defeat the candidate. The flat rival contains the
structured family, so there is no information/expressivity advantage over it;
any gain must be finite-sample regularization/optimization under a useful shared
geometry. No >=20% gain, scientific mainline selection, resource admission or
biological programme identification is claimed. The next unresolved joint is
stable unknown-emission geometry and source-group native utility, not another
arithmetic identity.
