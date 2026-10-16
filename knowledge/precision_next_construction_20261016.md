# Native-count prediction by shared multiscale allocation contrasts

2026-10-16. Complete next-estimator mathematics; source-only construction.
This note owns no frozen execution source, scientific arrays or experiment.
The active owner has adopted the construction for a minimum implementation in
`allocation_field.py`, with a matched flat control; implementation/results are
owned and verified separately. The frozen precision experiment is unchanged.
Requested reasoning route: gpt-6-astra/ultra, without fallback; independent runtime
identity is unavailable. Source/depth records: `precision_next_sources.jsonl` in
`literature/teaching_iteration_20261016/`.

## 1. Decision and responsible change

**Learn each gene's native count mean by routing its H-only predicted section
mass down an image-defined tree. Share a small number of learned, signed program
contrasts across genes and tree splits. Fit the unchanged raw native-count mean
score.** This changes the conditional-mean family and learning coordinates. It
does not add another dependence model around an unchanged mean.

D172 records molecular raw deviance 0.717388675 versus old MLP 0.737185317, with
60830 versus 25872 parameters; soft teaching gives 0.783371503 and worsens all four
source primary scores. The constant wins the two squared-error averages. These
reported adaptive outcomes motivate changing the fitted mean and sharing rule;
they do not diagnose the causal reason for failure. This delegate read the
existing records, not prediction/count arrays, and performed no scientific fit.
The native/diagonal/full precision comparison remains a separate frozen result.

After the construction was selected, root reported that comparison COMPLETE:
native 0.719317788934, diagonal 0.810740342100, full 0.757550356411, frozen raw
0.717388675413 and constant 0.787603826649. Full improves diagonal by 6.5607% in
the source-mean aggregate and in each source, but worsens native by 5.3151% and
raw by 5.5983%, also in each source; its squared errors worsen. Seven new fits
used 400 updates; root reports 20 persisted fields before truth, no failure/retry,
102.111 seconds and 662401024 bytes sampled peak RSS. This is a root-communicated
receipt, not a new numeric intake by this delegate. The linked summary is
`experiments/PRECISION_DEVELOPMENT_20261016/summary_v001.json`, SHA-256
`9d39237a685de290c103af4e7e0f1f46f9183d259e992e2e87af758f28be1c4b`
(file hash verified here). Preserve that negative; no floor/epoch rescue or
expanded covariance comparison follows. It supports changing the mean family,
without proving why the finite covariance learner failed.

The existing molecular mean has a direct G-output local readout plus categorical
state mixing. Covariance teaching changes the residual metric but leaves that
mean family. B1/B2 protect a supplied mean and therefore cannot alone improve it.
The new family replaces the local G-output spatial readout with shared contrasts
on **regional count-allocation odds**, while retaining an independent G-output
section-mass head. Raw counts teach every scale through exact aggregated scores;
there is no external molecular teacher, replacement target or sampling chain.

## 2. Established lineage and the actual increment

The project's `substantive_vst_model_20261014.md` already derives H-only per-gene
mass times whole-support spatial softmax, exact partial-mask loss, disjoint
branches and the limited source-amplitude observation. Its proposed improvement
was gene-conditioned token reading. The present construction inherits that
mass/shape algebra; it is not a new discovery or a renamed token reader.

The added object is a low-dimensional **conditional split-odds field** shared
across locations, scales and genes. A gene's log probability accumulates local
normalizers along its tree path. This differs from a flat low-rank log-mean or
one final spot softmax: low rank is imposed on sister-region log odds, not on the
final log-mean matrix. K=4 is the adopted prospective first implementation
choice, not a result of a rank search. The matched flat control below tests whether that change
is useful. Merely conserving a positive field's total proves no benefit.

Kolaczyk and Nowak (2004), *Multiscale likelihood analysis and complexity
penalized estimation*, Annals of Statistics 32(2):500-527, provide the relevant
cross-field foundation. Original Sections2 and3 describe recursive likelihood
factorizations, Poisson totals and binomial child allocations; the child/parent
support-size ratio is the homogeneous reference. Their estimators reconstruct
intensities from observed counts using partition/threshold penalties. Our
predictor amortizes shared split contrasts from H&E across fitting sources and
retains raw-mean supervision for a new image. Their minimax results are not
transferred to this neural predictor. Targeted original Sections2.1-2.2 and3
through the start of Section3.1 were read, including the displayed factorization
and Poisson case; risk proofs and appendix were not read. [Primary author PDF](https://nowak.ece.wisc.edu/msla.pdf).

D155's two-way observed-margin/Fisher construction targets conditional table
association under an additional count-law assumption; its counterexample for
captured-mean odds remains valid. Here no row/column margins are conditioned away
from the training objective. The full raw mean score, including its mass term,
is retained. The binomial expression below is also a deterministic score
factorization, so its mean-target argument needs no independent-Poisson truth.
The older one-way conditional multinomial baseline in `mechanism_n1_b06.md`
already supplies the allocation idea; the new hypothesis concerns learned
multiscale sharing with complete H-only mass prediction.

## 3. Complete H-only mean construction

For a section, let the canonical native support contain N leaves. Use the existing
deterministic image/support tree with root r, two children for each internal node,
and one leaf for each native support ID. Let n_v be its number of descendant
leaves. This count is a computational measure, not molecular exposure or a claim
of physical area; unequal physical support requires an explicit future contract.

Fit the existing lawful image dictionary/scaler inside the fitting boundary.
Let phi_i be its fixed image features, and let

```
phi_bar_v = (1/n_v) sum_{i in descendants(v)} phi_i.
```

Pool bottom-up, avoiding per-node membership scans. The implemented allocation
branch first applies its own nonlinear encoder to every leaf, then pools those
hidden vectors: u_i=a_theta(phi_i), u_bar_v=sum_desc(v)u_i/n_v. This is explicitly
nonlinearity before regional pooling; applying one network after pooling raw
phi is a different variant. The total branch instead applies its separate
total encoder to phi_bar_r. Define disjoint mass parameters alpha and allocation
parameters theta,V:

```
log T_g(H) = log N + b_g + f_alpha(phi_bar_r)_g
h_vc = f_split,theta(u_bar_c, u_bar_v,
               log(n_c/n_v), log(n_c/N))                 # K signed coordinates
z_vcg = log n_c + h_vc^T V_g
log p_vcg = z_vcg - logsumexp_{a in children(v)} z_vag
log q_rg = 0
log q_cg = log q_vg + log p_vcg
log mu_ig = log T_g + log q_leaf(i),g.
```

The same f_split,theta and gene coefficients V_g operate at every depth. A common
child scoring function makes exchanging the two child labels equivariant. With
zero h, p_vcg=n_c/n_v and q_ig=1/N, including unbalanced trees. Consequently
T_g=N*exp(b_g) gives a constant per-native-support initial mean. One support is a
valid degenerate tree with q=1 and no allocation evidence.

At every node, predicted gene mass is M_vg=T_g*q_vg and

```
M_vg = sum_children M_cg;     sum_leaves mu_ig = T_g.
log[p_vLg/p_vRg] - log[n_L/n_R] = V_g^T(h_vL-h_vR).
```

The second equation is the precise shared-program restriction. Its rank is at
most K when split contrasts are arranged by split versus gene. The resulting
leaf log means need not have rank K because the path normalizers are nonlinear
functions of V_g. K is a shared contrast dimension, not a number of cell types,
RNA clusters or identified biological programs. Rotations of the coordinates
and compensating V changes preserve predictions. No biological interpretation
of an individual coordinate follows.

A K-component nonnegative mixture of fixed spatial density profiles was
considered and not selected: it would force all gene shapes into the same
K-profile convex hull. The selected flow shares conditional odds while allowing
different multiscale arrangements. Neither parameterization is assumed superior
without the matched finite comparison.

## 4. Raw mean objective and exact count teaching at every scale

Use the current fixed source/section/observed-cell weighting. For source p with
C_p sections and mask O_sig, the objective is

```
L = sum_p (1/P) sum_s_in_p (1/C_p)
        [sum_{i,g:O_sig=1} (mu_sig - Y_sig*log mu_sig) / n_observed_s]
    + declared parameter regularizer.
```

Native integer counts remain unchanged and zeros remain observed. Select the mask
before arithmetic with unobserved NaN placeholders. No training total is divided
out of this score; no depth-dependent or random count normalization is added.

For a completely observed gene, put S_vg=sum_desc(v)Y_ig. Up to outcome-only
constants, the gene's score equals

```
L_g = T_g - S_rg*log T_g
      - sum_{v internal} sum_{c in children(v)} S_cg*log p_vcg.
dL_g/dlog T_g = T_g-S_rg
dL_g/dz_vcg = p_vcg*S_vg-S_cg.
```

Thus a fine count contributes to the appropriate regional sums through the same
native score. A zero-count subtree has zero allocation gradient for that gene;
other genes train its shared image-to-program coordinates. These are reused
observations, not additional independent samples. No teacher posterior or
pseudo-label accuracy is needed. Backpropagating the original leaf score or this
exact complete-gene factorization gives the same derivative.

For arbitrary dependent counts with finite conditional means m_ig and fixed lawful
H, expectation of the unregularized native score is sum(mu-m*log mu). Its
unrestricted optimum is mu=m; for complete supports the equivalent unrestricted
coordinates are T_g*=sum_i m_ig and q_ig*=m_ig/T_g*. This is a proper-mean identity,
not a guarantee for the restricted shared-contrast family, finite optimization,
regularization or source shift. All-zero conditional genes have a boundary mass
zero and unidentified allocation; positive numerical outputs approximate that
boundary under the declared floor/finite arithmetic.

## 5. Partial supports: no false factorization or same-total claim

The canonical tree and q are always defined on the complete image support. For
gene g let Q_g=sum_{i:O_ig=1}q_ig, S_g=sum_{i:O_ig=1}Y_ig. The exact observed score is

```
L_g,obs = T_g*Q_g-S_g*log T_g-sum_{i:O_ig=1}Y_ig*log q_ig.
dL_g,obs/dlog T_g = T_g*Q_g-S_g.
```

Q depends on allocation. The mass and allocation objectives therefore couple
when a gene is only partly observed. Disjoint trainable branches prevent sharing
through the encoder but do not remove this legitimate mathematical coupling.
Gene absence gives zero score/gradient, not zero expression. Unobserved support
means remain model-based extrapolations; response-dependent masks are not fixed
by this construction.

An exact split derivative also works for arbitrary masks. Define observed
subtree fitted mass A_vg=sum_{i in O_g intersect descendants(v)}mu_ig and observed
subtree count S_vg over the same cells. Then

```
dL_g,obs/dz_vcg = (A_cg-S_cg)-p_vcg*(A_vg-S_vg).
```

The two child derivatives sum to zero. If the subtree is completely observed,
A_cg=p_vcg*A_vg and the count-only derivative of Section4 is recovered. This is a
useful independent arithmetic check for the implementation.

The selected MVP fits tree and flat models with the same total architecture,
seed and optimization opportunity. **It does not claim literally equal learned
totals:** partial masks can make their total gradients differ. Root explicitly
chose this complete-estimator comparison; no extra frozen total provider or
additional total fit is part of the minimum implementation. An identical frozen
H-only total could isolate flow later, but is not required or silently added.

## 6. Fitting, deployment, persistence and cost

Initialize b_g from the existing fitting source-balanced observed mean. Initialize
the final total adjustment to zero. Use seeded nonzero random V and zero final
allocation projection, so the starting field is constant and the split projection
can receive a nonzero first gradient when allocation error supplies a signal.
Zeroing both factors would stall that bilinear path.
The total and allocation paths own separate trainable parameters, including any
hidden image transforms. Fixed dictionary/scaler buffers may be shared.

For each predetermined update: obtain complete image features and pooled tree
descriptors; compute H-only log T and split log probabilities; propagate node log q
down depth batches; form leaf log mu; select observed cells; accumulate the exact
native score with fixed group weights; backpropagate and update. No expectation
maximization, posterior states, teacher folds, joint count likelihood or covariance
factorization is needed. Nonfinite values are an explicit failure, not clipping
or an outcome-selected restart. A finite optimizer schedule is a declared
computational opportunity, not an optimization theorem.

```
AllocationField.fit(training_cases, options) -> fitted model/report
AllocationField.infer(complete ImageCase) -> state with complete-support log means,
    H-only log totals, model identity and support identity
AllocationField.query(state, ordered trained_gene_ids) -> Prediction
conserved_tree_flow(parent, leaf_nodes, child_logits, topology=None)
    -> node/leaf log allocation masses and child log probabilities
```

The pure flow primitive starts the root at log q=0; the external total head adds
log T. Name these probability masses accurately. Queries slice a cached canonical
field. They must not rebuild a tree or renormalize on requested genes, ROIs,
observed RNA supports or inference minibatches. Region expected counts sum native
leaf means; a subtree can use its cached node mass. No finer-than-native support
is identified. Changing the canonical input support constitutes a different case
and can legitimately change all predictions.

Persist fitted scaling/dictionary, alpha/theta/V, intercepts, configuration,
gene order, feature producer identity, assay/native-support contract, fit
case/source ancestry and complete mode identity. Reuse existing no-pickle tensor
state and ordered-query conventions. Region/support ordering and topology must
be deterministic from the legal case. Models remain H-only at deployment; observed
totals or source RNA never become inference inputs.

Let F be dictionary width, H hidden width, K program width, G genes and V_tree<2N
tree nodes. The leaf allocation encoder costs O(N*(FH+H^2)) for two hidden
layers. Hidden pooling costs O(NH), with O(NF) for raw section pooling. Shared
split scoring costs approximately O(V_tree*(H^2+HK)); gene contrasts cost
O(V_tree*K*G); propagation costs
O(V_tree*G). The total head is evaluated once per section. Dense G-gene output
still costs O(NG). Memory is O(V_tree*(F+H+K+G)), before optimizer state; gene blocks
can reduce the G working dimension without changing the canonical tree.
These are arithmetic formulas, not measured speedups. There are no teacher fits
to amortize and no K-by-K categorical transition per tree edge. Existing encoder
and dictionary costs remain charged.

## 7. One decisive structural control and diagnostic

The flat control uses exactly the same trainable layer shapes, V, total branch,
initialization and fixed opportunity. Treat each leaf as a child of the root:

```
h_flat,i = f_split,theta(u_i, u_bar_r, -log N, -log N)
z_flat,ig = h_flat,i^T V_g                  # log n_i=0 for native equal units
log q_flat,ig = z_flat,ig-logsumexp_j z_flat,jg
log mu_flat,ig = log T_g+log q_flat,ig.
```

Both ratio inputs are -log N because both represent leaf/root fractions; using
zero in the first would change its stated meaning. This comparator controls
low-dimensional gene sharing, total architecture, raw objective and trainable
capacity. It does not match FLOPs: the tree evaluates about twice as many regions
and reads pooled intermediate context. The increment under test is the complete
multiscale allocation computation, not a pure algebraic normalization effect.

Use the same prespecified primary source-level native deviance. A diagnostic
decomposition can locate its improvement without changing the endpoint. On
observed cells for one gene let R_g=sum_O mu_ig, S_g=sum_O Y_ig. Then

```
D_native,g = D_Poisson(S_g,R_g)
             + 2*sum_{i in O} Y_ig*log[(Y_ig/S_g)/(mu_ig/R_g)].
```

The allocation term is zero when S=0; use standard 0*log0=0. It is nonnegative
mathematically. Sum/divide these terms with exactly the native endpoint's
section/source/cell denominators. R is the predicted **observed-gene mass**, not
the complete T when a mask is partial. This diagnostic requires no new prediction
or learned metric. For the tree, the same allocation deviance can be decomposed
by depth using observed-subtree proportions A_c/A_v, not the original p when the
mask is partial. Depth decomposition is optional, not a new MVP requirement.

The useful hypothesis is better out-of-source allocation at a useful total cost,
with enough native deviance gain to justify the new shared coordinates. If only
observed-mass calibration improves, do not credit the regional sharing mechanism.
If flat matches or wins at lower cost, prefer that result or return to the
conditional-mean representation; do not rescue with another program/epoch grid.
If both outperform prior means, the result can support this complete family while
leaving the tree-specific increment unproved. These adaptive sources cannot
supply an independent confirmation claim.

## 8. Assumption failures and useful boundaries

1. Section-wide gene scaling m'_ig=a_sg*m_ig leaves the normalized mean profile
   m_ig/sum_j m_jg unchanged. It does **not** leave the optimum of a shared finite
   network invariant: raw count allocation evidence is scaled by a_sg across
   sources/genes. This construction neither estimates hidden technical effects
   nor cures unseen source capture. Spatially varying capture changes the target
   allocation itself. H-only totals still cannot recover image-invisible scale.
2. K shared split contrasts may underfit rare or gene-specific locations. They
   share information only if H predicts consistent regional contrasts; count
   aggregation creates no information discarded by the image encoder. A learned
coordinate is not automatically a biological program.
3. A deterministic BFS partition is a computational hierarchy. Boundaries can
   split relevant morphology or combine unrelated regions; mean pooling can lose
   rare details. The matched flat computation is the immediate falsifier, not a
   reason to add segmentation, attention and a new encoder simultaneously.
4. Complete-support dependence is intentional. Predictions can change if tissue
   support is changed, even when a local patch is retained. Fixed-case query
   consistency and invariance to changing the biological image case are different
   properties. An outcome-retained native catalogue limits the target population.
5. Region mass conservation is exact algebra, not correct spatial localization,
   calibrated joint uncertainty or cell-resolution accuracy. Fitting a proper
   mean score does not establish a Poisson generative law or patient independence.

The minimum new behavior checks are conservation and nonzero initialization
gradient; dense native score versus the derived complete/partial-mask gradients;
child-swap and canonical query consistency; matched parameter shapes/initial
means for tree versus flat; and pure persistence. The implementation delegate
owns those checks. This note supplies no measured efficacy or test-pass claim.
