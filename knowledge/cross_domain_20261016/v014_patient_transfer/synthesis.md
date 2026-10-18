# V014 three-source synthesis: patient-predictive native expression

2026-10-18 / LITERATURE V004 / PLAN8.09-D247. Bounded source packet complete.
The accepted mathematical construction and implementation remain hub/method-owned.
This is evidence for mechanism design and its limits, not new scientific results,
a replacement plan, a novelty verdict or final-mainline selection.

## Source-to-task map

| Original and actual object read | Transferable foundation | Difference in the accepted native construction | Boundary and useful comparison |
|---|---|---|---|
| Argyriou/Evgeniou/Pontil, *Convex multi-task feature learning*,2008: undated author40-page manuscript; formal journal identity verified, journal30-page fulltext inaccessible. Fixed tasks share a learned input metric; eliminating it gives **squared** nuclear penalty. Details/pins in `multitask.md` and its JSONL. | Joint gene-function estimation can share predictive H directions; fitting-supported RKHS spans and explicit regularization geometry have established antecedents. Genes are the known tasks; new patients supply new inputs. | Hub uses B=C+VL^T with full residual C and Omega=I+LL^T, hence penalty lambda/2 tr[B Omega^-1 B^T] at fixed B after eliminating C,V. This bounded full-rank geometry is different from optimizing a trace-budget metric to obtain ||B||_*^2. No hard four-program bottleneck or PSD/nuclear solver is required. | Feature/output regularization does not identify biology or noise covariance. Exact convex block results for the source do not cover learned outer parameters. Direct ridge is an essential simple comparison; shared regularization can harm unrelated gene functions. |
| Xiong/Kim/Singh, MeNets CVPR2019: official accepted PDF; Methods/Algorithm1 and selected evaluation read, critical printed7746-7750 pixels. Details/pins in `nuisance.md` and its JSONL. | Repeated-subject structure can change shared fitting while effects are unavailable at deployment. Source random effects are feature SLOPES; labeled BLUP and H-only prediction are distinct operations. | Current masked ridge profiles shrunk fitting-patient native offsets after an H-context mean branch and deploys only shared B. It does not copy Gaussian EM, hard-center all RNA means or train the source's additional h on effect contributions. Excluded-patient loss explicitly evaluates no-offset deployment. | Finite fitted centering or E[u]=0 does not prove E[u|H]=0. Source full unseen-subject prediction adds h; labeled personalization uses200 labels/subject. Our deployment has none. Nuisance can absorb target biology; held calibration remains unavailable. |
| Blanchard et al., JMLR2021: official55-page version, targeted methods/assumptions plus8 actual original-page pixels5,6,10,14-16,22,24. Details/pins in `marginal.md` and its JSONL. | A new task can be predicted using its unlabelled covariate distribution plus local x, with task-equal risk. Independence is at task level under AGM; internal iid is an extra2SGM assumption. | Current fixed16-support H mean/context and within-case contrast provide a finite first-moment descriptor. Masked native squared loss, output coupling and patient-predictive differentiation are our construction. This is not their universal kernel implementation. | A finite feature mean is not an injective distribution representation. LB/universal-kernel/asymptotic assumptions do not certify raw-count squared loss or few-patient meta learning. Compare existing same-forward ERM with meta and direct ridge; no new source scope is implied. |

The helper notes retain their earlier PLAN8.07 snapshot and exploratory proposals;
their original hashes are unchanged. The current synthesis follows PLAN8.09 and
the accepted hub construction plus `native_transfer_initialization_amendment_v001.md`:
whole gene-union QR-L0 and relative projected block directions supersede only the
old small-factor initializer/update. No source paper is credited with that change.

## Connected estimator and evidence status

The current trace is: descriptive patient-mean residual error -> lawful image
context and local feature branches -> coupled full-residual masked regression ->
fitting-only nuisance shrinkage -> learn the shared geometry by predicting an
excluded fitting patient -> freeze one H-only native predictor. All learned
panels, anchors, spans/scales and outer parameters respect their nesting boundary.
The target is expected **observed captured counts** on declared native supports,
with source/patient grouping and patient-equal observed-entry raw risk. Zero counts
remain observations and missing values are masked before arithmetic.

The signed inner quadratic is solved conditionally; the scored output is
max(0,a*q+X*B). Projection weakly improves squared error for nonnegative Y, but
does not make the signed fit minimize rectified risk. Fitting offsets D are
omitted from query and persisted prediction state. The H-context mean branch
retains predictable patient variation; offsets need not be causal technical noise.
The output predicts the native protocol and does not promise arbitrary-support
additivity, fine/cell truth, absolute molecules or recovery of arbitrary capture
depth. Inner optimality certificates do not certify outer risk or transfer.

Three complementary sources justify investigating these ingredients. Their
combination, the exact masked hierarchy, fixed context contract and patient-held
raw-risk training are OUR deductions, with efficacy and priority unestablished.
The closest output-kernel/meta-solver sources already read by the hub remain its
separate intake; they are not a fourth or fifth new focal study in this packet.

## Corrections, assumptions and controls

The original Lemma9 gives P(Y|X)=F(P_X) as a **sufficient** condition for attaining
expected domain-wise Bayes risk. The predecessor's "needs" shorthand overstated
necessity. Distinct conditionals can share an optimal predictor for a particular
loss; identical lawful H/context with different count means still creates an
unresolvable prediction ambiguity. No source theorem identifies H-only depth.

Positive ridge makes the fixed inner system well-defined without imposing
four-patient biological rank. It does not solve meta-overfitting with only a few
independent fitting patients. More genes, spots or seeds do not add patient draws.
AGM's independent, identically distributed task law and representativeness of
sampled context remain assumptions about this deployment population, not verified
facts from the papers. Repeatedly used HER2ST cases remain adaptive development.

Existing matched direct ridge asks whether simple regression suffices;
same-forward ERM versus patient-meta learning examines the outer training change.
Both retain native units/information/preprocessing contracts and actual fitting
costs. Neither contrast by itself causally isolates every component. The hub's
fixed shared-signal/missing-output and unrelated-gene/equal-H-independent-scale
constructed cases can expose computation and losing regimes; they establish no
real efficacy and must not be tuned to force a synthetic win. This packet launches
no check, fit, control search or scientific invocation.

## Frozen evidence and completion

Closed NativePSD primary remains -19.8058183886%; explanatory direct gain
+11.2974785792% also remains below the useful minimum strictly>20%. The saved
gene-mean residual component accounts for about88.6% of reference-over-direct MSE
excess, without identifying a cause. These are hub-supplied saved-result facts,
not arrays opened or recalibrated by literature. No retrospective comparator swap,
old-card retry or source/result rewrite follows from the packet.

Three focal study lineages only. Source/version/access/read-depth limitations
remain explicit: unaccessed formal MTL PDF, uninspected author implementations,
unread/unaudited full experiments and appendix proofs, and no independent
VirtualST replication. Formal metadata, cached originals,8 new critical renders,
three note/JSONL pairs and this synthesis are pinned in the packet manifest.
All previous literature packets and scientific source/cards/results stay frozen.
The completion receipt stops this role's owned writes and records zero children,
jobs, models, fits, tests, scientific payload/array reads, server/GPU/credential
access, canonical/index/Git mutation, external contact and global-memory updates.
