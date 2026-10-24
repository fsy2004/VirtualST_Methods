# Mean-budget molecular spatial fields for native VirtualST

Current constructive frontier,2026-10-24. The first measured molecular-program
transfer into H learning failed against the constant fitting-group gene mean.
The operation preserves a lawful expected native-count budget for each gene
over a complete H scene. The current extension learns which bounded molecular
loading is actually predictive from H, using an equal-rank ordinary control
rather than comparing only a fixed rank-one prior with a free multi-gene head. Whole-scene derivatives, unchanged allocation and
cross-group learned shrinkage are part of the operation. This is a constructed
and F-internally trained candidate, not a selected mainline or a new H validation
release.

The target remains expected observed captured expression from lawful H&E and
geometry. A fixed fitting mean is a first-slice modeling restriction, not the true
mean of every future tissue. The method does not conserve absolute molecules or
identify biology/capture separately. Final scientific mainline and material
resources remain user-owned. All prior positive/negative outcomes stay intact.

## 1. Actual reason to reconstruct, without a causal story

The completed H-development run at e4836ffad78be01dab4353e7c9228751b2f41899 sealed
all28 H predictions before numerical H RNA. Equal-reported-Hgroup raw-count MSE
was1.4648280041191726 for the F-gene mean,3.115780257035672 for the anchor,
4.442312780076864 for identity continuation,4.588820243297471 for diagonal,
5.14890596404548 for full contrast,9.056425798119905 for endpoint and
3.758252409631067 for basal PC1. Full lost all four H groups to the mean and
three to identity. Defined forward support existed for every molecular dimension.

The earlier61722a8da48d9bac32ef895b34679b208e7d607e attempt failed on two NPZ key
names before fitting/H truth; it is an unscored engineering attempt. The fix
changed no model parameter. Completed runtime23.907s plus3.891s initial attempt
was27.798s total, peak138,612,736 bytes,1,500 Adam updates and zero encoder passes.
Exact inputs, configurations, arrays and outcomes are linked in construction.json
and work/research_hub_20261016/molecular_native_measure/measured_program_h_pilot/.
No original counts were reread for this reconstruction.

The saved independent decomposition is
work/research_hub_20261016/molecular_native_measure/measured_program_h_independent_check.json,
SHA25643b7cef55787275b7208b22810bba6eeb10835b91dab1023926806c5d2fb3988.
Full-minus-Fmean excess3.6841 decomposes algebraically into32.3691% mean-bias
excess and67.6309% centered-error excess. Full-minus-identity excess.70659 is
73.2502% mean-bias and26.7498% centered-error excess. These are error locations,
not evidence of a capture mechanism. Preserving a mean removes only one failure
mode; the majority excess versus the best constant is spatial/centered. The new
operation therefore bounds spatial variation and learns whether it transfers
across fitting groups, rather than claiming normalization alone solves the loss.

Earlier evidence remains separate. R11's constructed full metric beat equal-work
identity/diagonal in its known law, but did not establish measured H benefit.
The Kang CD14 donor-response full ridge lost to the population mean
(63.4631 versus24.2784 MSE). A subsequent held-donor program-direction check found
contrast and stimulated endpoint essentially tied in captured energy
(.99849676/.99848339). That supports a shared population axis, not a validated
Jacobian or individual response amplitude. Oracle subspace error was not forecast
error. Neither earlier result is erased or relabeled by this candidate.

## 2. Lawful state, native units and the mean budget

Let H_s be one complete scene's immutable image/context descriptors and native
support identities. Its N_s supports are native assay units, not inferred cells.
Let Y_dig and M_dig be fitting counts and assay mask in reported group d; all
slides from that group share denominator N_d=sum M_dig. Observed zeros remain
observed, missing values are selected before arithmetic, and spots are not donors.

Fit the common gene anchor from fitting groups only:

    mu_g = mean_d mean_(i observed for g in d) Y_dig.

Every fitted gene must have observations in every fitting group in this first
slice. Zero mu is allowed; that gene has zero predicted budget and zero allocation
gradient. No positive floor invents count mass. This constant is exactly the
strong F-mean predictor already retained in the real comparison.

For a complete scene define logits s_ig(H_s), probabilities and count allocation

    p_ig = exp(s_ig) / sum_(j in scene s) exp(s_jg),
    m_ig = N_s mu_g p_ig.

Use log-sum-exp stabilization. Then mean_(i in scene) m_ig=mu_g and m_ig>=0 for
all fitted parameters and future scenes. Equal logits reproduce the constant.
This is an expected native-count budget, not physical conservation of transcription.
Changing the declared scene extent changes the model input and normalization.

The model is fit by raw observed native risk, not by a conditional multinomial
teaching target:

    R(theta)=1/2 sum_d sum_observed (m_ig-Y_dig)^2/(D N_d)
              +lambda_theta ||theta||^2/2.

We do not replace E[total times composition|H] with a product of independently
estimated expectations. The formula is a constrained parameterization of the
native mean field. If the real conditional scene mean differs from mu, its error
cannot be removed by redistribution. If mu were correct and sufficient allocation
capacity were available, any positive field with that scene mean is representable.
The fixed anchor assumption is explicit and may be replaced by the separately
shrunk scene-mean alternative below; it is not a theorem about breast tissue.

## 3. Current extension: task-adapted structure at matched rank

The earlier fixed molecular field lost to the free-gene field in F-only evidence,
but those models had different output capacity. The present question separates
reference usefulness from that rank difference. Every rank-one arm uses the same
image architecture and scalar bounded activation,

    h_i=tanh(x_i U+a),  q_i=tanh(h_i w),  s_ig=q_i l_g.

The loading is now constrained to unit L2 norm on positive-budget genes. Thus
|l_g|<=1 and the existing exp(-2)<=m_ig/mu_g<=exp(2) allocation bound remains.
Fixed molecular, learned molecular and learned ordinary rank-one fields have the
same scalar q and logit range. Learned molecular and ordinary fields each have
G_active-1 loading degrees of freedom; the fixed reference has none. The free-gene
head remains a stronger, explicitly larger-capacity comparison, not the only
ordinary control. Old fixed-loading results used max-absolute normalization and
remain historical; the newly matched fixed arm uses L2 like the adaptive arms.

For a count-space direction v, conversion to log-allocation coordinates is

    r_g=v_g/mu_g on mu_g>0; r_g=0 for zero budget,
    l_0=r/||r||_2.

Zero-budget genes cannot carry a nonzero count displacement. For the molecular
initializer, use the fixed external response/control ratio and mask it only by
fold-local budget support. This is equivalent to v_fold=mu_fold*r and avoids
using an all-F native calibration inside excluded-group fits. If no direction
exists, the initializer is zero, no arbitrary axis is invented, and the constant
remains available. Near uniform allocation, delta m_ig=mu_g l_g times centered
activation, so the initial molecular tangent follows v up to a common scale.
It is not correct to feed count v directly as a dimensionless logit loading.

The ordinary basal-PC initializer is fitted inside the same training boundary.
Center observed native counts by their observed scene/gene mean, set missing
residual entries to zero, weight by the existing equal-group observed-entry
weights and take the leading right singular vector. This is a raw count-space
axis; divide its positive-budget coordinates by mu and normalize to unit L2.
Orient its largest-magnitude count coordinate positively for deterministic
initialization. A numerically zero residual matrix supplies no direction. This
uses only F native spatial variability, not H values or molecular response labels.
It is an initializer, not a claim that RNA variance is image-predictable.

The actual task-driven direction is learned through the image activation and
whole-scene count objective:

    L=R_native(m_theta,l)+lambda_theta||theta||^2/2
      +beta||l-l_0||^2/2,   ||l||_2=1, l_g=0 if mu_g=0.

The fixed prospective beta is.01. Molecular and PC-anchored learned controls use
the same beta, architecture, initialization distribution, loading norm, optimizer
steps and coefficient selection. Their differing prior direction is the intended
information difference. The API also permits beta0 as an explicitly declared
ordinary alternative, not a hidden extra arm or post-outcome search. The reference
penalty fixes one orientation of the (q,l) versus(-q,-l) sign symmetry; it does not
identify a biological latent program.

A zero activation makes the data loading gradient zero at initialization and can
leave a bilinear model at an unhelpful saddle. The matched rank-one arms therefore
start w from the same seeded normal distribution with standard deviation.01,
while the independent alpha0 predictor still contains the EXACT constant. No
initial random allocation is forced to be accepted. Hidden weights/scalers and
all other work are matched. This is a deliberate learning repair, not a seed sweep.

Let G_ig=partial R/partial s_ig be the full normalizer covector from section4. The
additional ambient derivative is

    g_l=sum_i q_i G_i + beta(l-l_0).

It changes direction only through variation correlated with the H activation;
its supervision remains native counts. Image and loading derivatives are computed
at the same parameter state. After the image Adam update is prepared, restrict
g_l to active genes, project to the sphere tangent and retract:

    g_tan=g_l-l(l^T g_l),
    l_new=(l-eta g_tan)/||l-eta g_tan||_2.

The loading step uses the same fixed learning rate as the image branch, with no
new loading optimizer/search. Inactive gene coordinates stay zero; zero loading
stays zero. The bound, scene mean and positivity hold after every retraction.
Finite projected optimization need not find the global optimum. Checkpoint
commit still uses actual native raw-risk reduction, not the prior objective.

The result is a task-adapted predictive loading, not a validated biological or
causal program. Save its initial reference, initialization boundary, prior weight,
selected loading and log-loading alignment. A large rotation can be useful for
prediction while weakening the biological reference interpretation. A loading
with high source relevance may still be invisible to the current H representation;
an ordinary learned axis may legitimately win. Tiny means can dominate coordinate
conversion, and four adaptive groups can support unstable rotations. These are
mechanism limitations to investigate, not claims erased by successful gradients.

Mairal et al.'s task-driven dictionary learning provides the important transfer:
learn a representation for its downstream predictive loss rather than reconstruct
reference variance alone. Their elastic-net active-set derivative is not copied:
our explicit H activation and scene normalizer give direct derivatives, with no
differentiated inner coding solver. Known factor learning and sphere-constrained
optimization are foundations; the proposed useful increment is image-predictable
adaptation of measured structure under a protected native budget.

## 4. Complete whole-scene derivative and finite fit

Let c_ig=partial R/partial m_ig, with c=w(m-Y) on observed entries and zero on
unobserved entries. For each complete scene and gene accumulate

    T_g=sum_i m_ig c_ig,
    partial R/partial s_jg = m_jg c_jg - p_jg T_g.

An unobserved row can have a NONZERO score derivative through the denominator.
Ignoring that term, detaching a scene mean or normalizing separate row blocks
would optimize a different function. Forward scores and the whole-scene sums
are evaluated at one parameter state before the optimizer step. For the molecular
network, sum the score covectors against l, multiply by(1-q^2), and backpropagate
through w and the hidden tanh. For ordinary allocation apply the same chain per
gene. Add the ridge derivative once per complete step, not once per row or scene.

The finite source configuration is hidden8,steps100,learning_rate.01,seed17,
ridge1e-6,checkpoint_every10,alpha_ridge0. These are construction defaults, not a
new real-data budget or a tuned rescue. The source accepts an explicit finite
configuration. Initialization and scheduled complete checkpoints are evaluated;
raw field training uses the exact gradient above.

At each checkpoint compare the uniform baseline b_ig=mu_g and the bounded field
m_theta. Let v=m_theta-b, e=Y-b and observed equal-group inner product w. Set

    A=<e,v>_w, B=<v,v>_w,
    alpha=clip(A/(B+lambda_alpha),0,1), alpha=0 if B=0,
    f=b+alpha v.

Retain the evaluated checkpoint/coefficient with greatest admissible actual raw
risk reduction, earlier ties winning. Reuse the existing stagewise line reducer:
float64 actual improvement must exceed64*u64*max(1,|R_old|,|R_candidate|).
The unchanged option alpha0 is always present. Positive convex mixing preserves
both the scene budget and nonnegativity. No admissible update returns STALLED_VALID
and the constant, not a forced learning success or an unlimited replacement loop.
Training-risk descent and exact scalar arithmetic do not validate H transfer.

## 5. Explicit spatial transfer control: group cross-fitting and shrinkage

Most excess versus the best constant was centered error, so a scene-mean constraint
alone is insufficient. The optional complete source wrapper learns an additional
transfer coefficient from group-excluded F predictions. For each reported group d:

1. Refit mu, feature scaler, loading support and the same finite field on F minus d.
2. Predict every COMPLETE scene in d using only those fitted parameters and its H.
3. Record the fold baseline b^(-d)=mu^(-d) and selected field f^(-d).

Pool e=Y-b^(-d),v=f^(-d)-b^(-d) using equal-held-Fgroup observed weights and compute

    gamma_CF=clip(<e,v>/(<v,v>+lambda_alpha),0,1),

with the same actual finite-risk predicate and gamma0 option. Refit the same
procedure on all F. If its selected coefficient is alpha_F, deploy

    mu_all + gamma_CF * (f_all-mu_all),
    equivalently alpha_final=gamma_CF*alpha_F.

This is part of learning, not a generic posthoc review gate. Four fitting groups
cost FOUR exclusion fits plus ONE all-F refit, not one. Every fold's source/scaler/
mean is local. The external ratio r is fixed before these folds. Complete scenes
cannot span different reported groups. Cross-fitted fitting outcomes legitimately
select gamma, but these four groups are few and adaptive; no independent-generalization
guarantee is claimed. A group-held average can still miss a harmful future case.

With complete observation, sum_scene v_ig=0, so mean residual offsets do not enter
the scalar covariance A; gamma targets transferable centered structure. Under
missingness, that cancellation applies to the full scene, not necessarily the
observed subset. The masked raw objective remains the specified target. The
bounded field limits, but does not identify, allocation to unobserved supports.
A valid gamma0 is a useful outcome when spatial transfer is unsupported.

`fit_transfer_spatial_field` implements this D+1-fit procedure and was subsequently
exercised once on F only, as recorded below. The analytic batch alone did not
exercise cross-group training. A valid normalized field or training improvement
does not establish H transfer. No paired-H card or H rerun follows automatically.

## 6. Deployment/state and the narrowly authorized internal check

Implementation is ONLY the new `src/virtualst/molecular_spatial_field.py`, reusing
FixedFeatures,NativeBatch,observed_weights,raw_risk and the existing scalar line
reducer. Old R11,bank intake,cached input readers and real-run sources remain
unchanged. Public operations:

- program_loading(mu,v); allocate_scores(scores,scene_ids,mu);
- allocation_score_gradient(m,p,covector,scene_ids);
- spatial_objective_gradient(params,x,Y,mask,groups,scene_ids,mu,loading,ridge);
- fit_spatial_field and fit_transfer_spatial_field for the retained fixed/free controls;
- loading_initializer,adaptive_spatial_objective_gradient,project_loading;
- fit_rank_one_spatial_field and fit_rank_one_transfer_field for matched learned structure;
- SpatialField.predict_scene(features,scene_id,complete_row_ids).

The caller supplies the complete native row-ID list from lawful scene metadata.
A subset that omits rows from that declared list is rejected. Predict the full
scene once and use ScenePrediction.select(row_ids) afterward. Recomputing a subset
softmax is not the same query. As with all input contracts, a caller-supplied
scene manifest must itself be truthful; naming a subset complete does not recover
unseen context. No RNA, source response or per-query fit enters inference.

The small artifact contains mu,feature scaler/order/base reference,gene order,
fixed/learned loading or ordinary mode,network tensors,final coefficient and
configuration. Adaptive fields also save reference/loading provenance. New
cross-fit results expose full F predictions, baselines and masks for independent
saved rescoring; earlier missing-CF-array limitations remain historical.
It does not contain foundation weights, optimizer state or copied source closure.
The runtime recomputes only image scores and scene normalization. Saved state
supports prediction reload, not trainer resume. Failures during a future actual
fit need its registered driver's receipts; this module does not clone the old
execution framework or claim unexecuted error paths have passed.

Four small analytic checks passed in0.460s at source
`d2504c76d46f3501883d4399f80975d0a9a4ab12`: scene budget/nonnegative/zero-mean and
tangent loading, complete normalizer derivative with an unobserved row, complete
parameter gradients, and full-scene/slice consistency plus a zero-step valid stall.
A targeted JSON serialization check also passed at3ed4af; the helper's bool/float
serialization repair changed no numeric acceptance rule. These checks establish
only their mathematical/interface scope.

The separate F-only runtime path completed once at
`3ed4af40076f44ada445cb6bf43aaef68563b527`, saved under
`work/research_hub_20261016/molecular_native_measure/spatial_f_internal/run01/`.
It used A-D only: molecular and ordinary free-gene families, each four excluded
group fits plus one all-F refit,10 fits/1,000 updates total,19.203s wall and
115,326,976-byte peak RSS. No H feature, count, inference or scoring access occurred.

| F-internal quantity | Molecular | Ordinary free gene |
|---|---:|---:|
| Cross-fitted transfer coefficient | .558086664652355 | .306930209644816 |
| Cross-fitted half-risk before shrinkage | 2.6090408603638 | 2.6090408603638 |
| Selected cross-fitted half-risk | 2.5959831344466426 | 2.5802449518544845 |
| All-F fitted MSE | 4.394181536290717 | 3.987068178675604 |

The all-F constant MSE was4.711842848704723. Both all-F refits selected inner
alpha1; the final coefficient is the cross-fitted shrinkage above. Maximum full
scene mean-budget error across both families was2.4424906541753444e-15. Both
runtime paths completed, but the ordinary free-gene control was better. This is
internal fitting/transfer-coefficient evidence, not a molecular advantage or new
H gain. These F groups are already adaptive; the cross-fitted risks are also used
to learn the reported coefficient and are not independent validation estimates.

The next constructive question is which molecular structure is actually
image-predictable and useful relative to ordinary allocation, while respecting
scene-budget uncertainty. The rank-one measured response direction may be too
restrictive or poorly aligned with morphology; its internal loss is not a reason
to repeat seeds or another decoder. Develop an image-predictable molecular basis
or the separately shrunk scene-mean alternative as a complete learning operation
before a future concentrated H comparison. The current rank-matched adaptation
implements that next structure question but has not yet been evaluated. Existing
constraints and alternatives
remain inspectable; no extra fitting, broad suite, data rerun or resource action
is released in this round.

## 7. Alternative mean model, losing regimes and prior mechanisms

A transferable fixed mu may be wrong. A complete alternative is a separately
shrunk H-scene mean: summarize each complete scene by image-only descriptors z_s;
fit a small positive mean predictor a_eta(z_s) to fitting-group observed mean
counts; choose its shrinkage toward the constant using group-excluded predictions,
then freeze it before allocation. Use

    mu_s(H)=(1-eta_CF)mu_F+eta_CF a_eta(z_s),
    m_ig=N_s mu_s,g(H) p_ig(H).

Fit the mean branch by group-level mean squared error with F-local preprocessing
and fixed ridge; obtain eta_CF from the same bounded quadratic line rule on
excluded-group mean predictions, refit all F and store its parameters/scaler/
coefficient. It costs its own group fits and must be counted. Separate fitting
prevents allocation gradients from silently moving the mean anchor. The independently owned scene_budget.py now constructs a related clipped dual-
ridge scene-mean alternative with fold-local preprocessing and five closed-form
solves. It remains a separate branch, not an automatic change to this allocation
comparison or a jointly validated predictor. Its actual execution evidence is
recorded by its owner/root; the rank-adaptation arms keep the fixed mean budget. Four F groups may support
only eta0. No product-of-independent-expectations interpretation is asserted.

Losing regimes are concrete. Real scene amplitude shift creates irreducible bias
under fixed mu. Weak or mismatched morphology can worsen centered error even
with the right budget. The molecular rank-one pattern can miss unrelated gene
localization; ordinary allocation can win. Rare/tiny-mean genes may dominate the
loading normalization and suppress useful amplitudes. Fine-scale sparse hotspots
outside the exp(2) range cannot be represented in this slice. Query-dependent
scene extent changes the normalization. Missing support expression cannot be
reconstructed by the mean constraint. Cross-group gamma can still overfit a small
adaptive F set. These motivate targeted mechanism changes, not a direction veto
or an immediate seed/cap/panel search on the prior H outcome.

The first-level earlier source was reread before this construction:
`mean_preserving_circuit.py` I-projects latent-state emission rates at EACH native
row to a prescribed H-only mean, with disjoint mean/dependence objectives.
`compiled_circuit.py` compiles exact hidden-tree messages by depth/degree. The
current normalization is across SPATIAL rows for each gene and learns a mean field;
it is not a renamed latent-dependence circuit. The normalization principle and
complete cross-row differentiation are inherited lessons. A hidden-tree count
law is unnecessary for this first allocation and is not quietly imported.

`balanced_program_circuit_20261016.md` preserves two expected state/gene margins;
current native spatial budgets are a different constraint. Earlier B06 conditional
allocation cancels a restricted common Poisson amplitude in a teaching likelihood;
current fitting retains raw-count risk and a declared baseline, not a changed
conditional estimand. The former tissue-state implicit operator jointly solves
H-conditioned spatial count moments; this field is an explicit normalized
forward map. Fixed programs,softmax allocation,convex mixing and cross-fitting are
known foundations. Useful improvement of them is eligible; no new-general-theorem
or biological conservation claim supplies missing scientific benefit.

## 8. Original sources and precise reuse

Selective primary reading; no independent reproduction/full novelty audit is
claimed. Full source-reading detail is preserved at Git9f98fc0 and in the existing
math_ai_transfer.md peer note. Essential current transfers and limits:

- CPA,DOI10.15252/msb.202211517: indexed Methods/Training plus
  [official model.py](https://raw.githubusercontent.com/facebookresearch/CPA/main/cpa/model.py)
  lines310-459. Dose-scaled condition addition and decoding; original query needs
  molecular input. Full direct paper open was challenged.
- CellCap,inspected2024preprint DOI10.1101/2024.03.14.585078:
  [primary text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10979976/) sections2.1,
  4.1.1-4.1.2,4.1.6 indexed text. State-dependent response amplitudes; missing
  displayed equations/supplement not fully read, no identifiability result imported.
- CellOT,DOI10.1038/s41592-023-01969-x: prior full-core index
  literature/direction_discovery_20261012/adjacent_sources.jsonl;
  [official source](https://raw.githubusercontent.com/bunnech/cellot/main/cellot/models/cellot.py)
  lines94-139 freshly read. Molecular transport does not identify H-to-RNA coupling.
- scGPT,DOI10.1038/s41592-024-02201-0:
  [generation source](https://raw.githubusercontent.com/bowang-lab/scGPT/main/scgpt/model/generation_model.py)
  forward192-224,pred_perturb271-321,decoder344-404. Gene values/perturbation flags
  and possible sampling enter; no automatic native calibration or perturbation truth.
- scFoundation,DOI10.1038/s41592-024-02305-7:
  [README](https://github.com/biomap-research/scFoundation/blob/main/model/README.md)
  and get_embedding.py input/output/loading sections. Gene/depth conventions
  constrain reuse; expression output marked not recommended. No weights loaded.
- Song et al.,ICML2009,
  [conditional embeddings](https://icml.cc/2009/papers/538.pdf),peer pp1-4,
  sections2-4/Eqs1-9. Observable expectations motivate the measure; signed RKHS
  coefficients do not supply positivity, causality or a neural tower identity.
- Lloyd,1982,[primary scan](https://pzs.dstu.dp.ua/ComputerGraphics/ic/bibl/lloyd-1982.pdf),
  pp130-131 sectionsIV-V centroid/partition conditions. Weighted observable
  compression is their task adaptation, not a new quantizer theorem.
- Mairal et al.,2012,
  [Task-Driven Dictionary Learning](https://www.di.ens.fr/~fbach/taskdriven_mairal2012.pdf),
  sections3.1-3.2,4.1 Proposition1/Eqs16-17,4.2 Algorithm1. Downstream-task geometry
  motivates learning; its elastic-net active-set solver is not the current trainer.
- CellOracle,DOI10.1038/s41586-022-05688-9:
  [article](https://www.nature.com/articles/s41586-022-05688-9) GRN/signal-propagation
  Methods and ED1; peer PMC9946838;
  [official oracle_core.py](https://raw.githubusercontent.com/morris-lab/CellOracle/master/celloracle/trajectory/oracle_core.py)
  lines595-788. Regulatory propagation motivates the supplier; our production/decay
  recurrence is a different proposed parameterization, not inferred biology.
- RENGE,[primary article](https://www.nature.com/articles/s42003-023-05594-4),main
  description/Fig1c only: time-indexed regulation-order propagation; full derivation
  and code not audited. EDMD,Williams et al.,2015,peer pp1314-1316 section2.2/Eqs10-13,
  K=G^+A: response-closed observable alternative, not established molecular closure.

## 9. Molecular/input evidence retained without repeating the full history

The molecular route is Kang GSE96583 batch2,8 donors and5,385 CD14+Monocyte
singlets on the prespecified16gene panel. Six separate official files total
58,735,516 bytes; explicit producer-supported313 stimulated barcode collision
mapping is retained. Raw counts,condition/group/state joins,integer-like sparse
values and F-only reference scale passed the tiny intake check and bounded pilot.
All exact metadata,source hashes,rights and exclusion rules remain in
resource_intake.json,construction.json and saved pilot receipts, not copied here.

The count-coordinate intake can fit positive moment alignment D from native F
and molecular F means. That alignment is not capture identification. A primal
program maps v to vD before normalization; a dual source observable maps with
D^-1, a different operation. The completed H pilot used a forward supported-
dimension rule and retained all15 native genes; no unsupported dimension occurred.
Its actual context transfer was PBMC/IFN to breast native expression, which failed
in that finite learning comparison despite a stable source direction.

The complete image-only Kaiko cache remains lawful raw feature input under its
existing provenance, with no new encoder/weight operations. Native IDs were joined
explicitly; six F count rows were NaN/false rather than zeros. Four F and four H
reported groups are adaptive, with global patient/pretraining overlap unresolved.
The former H prediction seal and truth arrays remain immutable. There is no new
unseen confirmation set in this reconstruction.

Historical complete derivations are recoverable in Git078bc4b,cede50b,9f98fc0 and
the later exact bank/H source commits recorded in construction.json. The current
file states one coherent new operation and its live alternatives; earlier full
result tables and source closures need not accumulate here. A substantive future
real comparison requires a matured operation and a new prospective question, not
an automatic one-version-to-real-run cycle. Current work remains internal
construction followed only by the bounded coupling check above.
