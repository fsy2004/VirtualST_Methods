# N1/N3 substantive method development blueprint v0.3

> Historical English reconstruction of the 2026-09-19 B08/D024–D025 proposal. It was not implemented in this version. Existing code remained at method_spec_v0.2/B07; this English rewrite adds no execution or new result.

The user had selected both N1 and N3 for investigation, so that choice did not need repeating. The final paper mainline and material scope changes remained the user's decision based on evidence. These were two mechanism proposals, not one combined architecture, and N3 would also need testing over a strong predictor other than N1.

## 1. One consequential bottleneck per mechanism

| Route | Core bottleneck | Explicit proposition | Substantive result sought |
|---|---|---|---|
| N1 | Reusable local morphological molecular relations and true context dependence become mixed across patients. Fully free fitting may transfer wrong relations; compulsory sharing may lock in wrong ones. | Learn the division between relation and context from transfer evidence in training patients, and selectively share and repair within one coherent complete expression field. | Improve the same new patient's complete spot×gene map, regional molecular differences, and heterogeneity localization, not only four-cell protected scores. |
| N3 | Predictive distributions or variances do not automatically make spatial conclusions reliable; shared errors, combined regions, and limited measurement budgets can yield false interpretation or useless rejection. | Make correlated molecular queries of a joint expression field the inferential target; calibrate error risk over the complete allowed operation family and use directionally safe bounds for scalable solving. | At the same risk and measurement budget, support whole-slide regional comparisons, heterogeneity discovery, and follow-up measurement with more real confirmation value. |

Important improvements may build on existing strong methods. A prior use of the same statistical tool, theme, or application is not itself disqualifying. Test mechanism difference, whole-task gain, and cost. The routes were not bundled as a network of modules.

## 2. N1: selective sharing and context correction

### Common estimand and permitted deployment inputs

The proposed first version targeted a complete spot field m(X)=E[T(Y)|H&E, coordinates, declared image context] under one prespecified measured-expression transform T. Every relation operator acts on that same m. Fit parameters of T and gene panel inside the corresponding training fold; apply frozen rules to evaluation labels. Before R0 fix units, physical support, and region/program aggregation. Training and evaluation may use RNA labels; deployment receives no target-patient RNA or derived features.

The B06 Fisher quartet target is a latent log-mean double ratio under Poisson-like assumptions; generally it is not D E[T(Y)|X]. Do not hard-lock its quartet head to a new point head with different units. Preserve that head and product-moment/count versions as observational/direct controls. If a quartet relation becomes the main new supervision, first derive a compatible complete-field target. This is a proposal for a later version, not a rewrite of prior code or results.

### Minimal structure and training sequence

1. On one legal strong image representation, combine local and whole-slide context. A shared relation head H predicts local relations within a complete field, while a strong context head C may correct level and local variation. The first version is deterministic. HistoGPA or a strong whole-field decoder may be used as a starting point; reuse does not itself reduce research value.
2. Construct a carrier D_X that can be reconstructed across patients: common gene/program contrasts, physical distance and region, and H&E context. Spot indices from different patients are not a shared coordinate system. Initially use prespecified common-gene contrasts and one scoring metric. If fold-specific cNMF/PCA bases are learned, map them back into the common full-gene field before comparing queries and actual projection risk. Never average equally numbered programs across folds without alignment. Save fold transform, scale, panel, deployment mapping, and an audit of program-basis oracle representation error.
3. In inner patient cross-fitting, obtain H and C predictions for patients excluded from their fit. For candidate P compute the actual patient-level relative risk of the complete field after Π_X(P)=(P D_X)†(P D_X) reconstruction. Learn set selection or shrinkage from this quantity. Overlapping or nonorthogonal queries cannot have their individual gains summed to choose P. An additive form is allowed only under a fixed common orthogonal or appropriately weighted orthogonal basis. Use between-patient variation and morphological support as diagnostics; neither model confidence, reconstruction variance, nor low patient variance alone is a substitute for predictive gain.
4. Freeze P inside its fitting boundary and set A_X=P_X D_X. A hard-protection direct version emits z=C+A_X†A_X(stopgrad(H)−C), a standard output projection satisfying A_X z=A_X H. For the first version, freeze the shared encoder, all upstream H parameters, and P/D construction during point-loss optimization; update only C-private parameters. Context corrections and any level head obey the same kernel constraint. stopgrad(H) alone does not block point gradients from indirectly changing H through a shared encoder. P/A cannot depend on deployment RNA. Verify parameter identities, optimizer membership, and stepwise protection.
5. Compare fixed direction selection with continuous shrinkage first. Add image-conditional P only if the fixed version demonstrably lacks capacity and patient evidence permits it. A soft mixture does not inherit the exact hard-orthogonal risk decomposition; specify its estimand and cost separately.

Patient cross-fitting avoids some information reuse; it does not grant DML, causal, or arbitrary new-source guarantees. A subsequent version must specify how fold-specific T and bases map to common evaluation units, how P is trained, and what deployment comprises. Do not silently replace OOF heads with an all-train refit: retain fold-based deployment ensembles or register and evaluate a refit separately. If OOF material selects the rule and also reports its generalization, add an outer patient evaluation. Check the distribution shift between cross-fitted conditions and a final all-train head to avoid a teacher-forcing mismatch.

### Potential and failure shown by exact algebra

For a single whitened target t and fixed orthogonal Π, let f=ΠH+(I−Π)C. Then ||f−t||²=||Π(H−t)||²+||(I−Π)(C−t)||². This is existing algebra, not the innovation. The proposed research asks whether a useful relative-error division can be learned from finite correlated multisource patients and improve a strong full-field model. Protecting all relations retains H's error floor; freeing all corrections may lose correct relations.

For t=(1,1), H=(1,−1), C=(0,1), full H squared error is 4 and full C error is 1. The right Π=diag(1,0) yields zero; the opposite Π yields 5. The example shows possible benefit and how selection may be worse than either head, not learned patient performance.

Independent review gave a further counterexample: t=0,H=(0,10),C=(1,0); two nearly parallel queries v±=(1,±0.05) each reduce squared query error from 1 to 0.25, yet jointly span the complete space. Protecting both raises full error from 1 to 100. Selection must optimize actual joint projection risk, not sum gains of individually improved queries.

### Cross-field transfer and direct competition

STFlow flow matching offers a strong joint-field carrier. Program-space Diffusion provides program coordinates and an oracle decomposition. PoissonNet suggests local relations combined with a coherent global field. Keep native methods as matched competitors. The proposed change is to condition sharing on training-patient transfer evidence and let the context model use complementary expression freedom, rather than discarding all basis-outside variation according to reconstruction variance.

A later complementary generative parameterization might be z=h_P+N_X ξ, with N_X spanning ker A_X. Training would use H&E cross-fitted predicted conditions, not true RNA relations. That spans only a fixed affine subspace, not the full RNA predictive distribution; uncertainty of protected coordinates and count noise would remain. Establish the deterministic full-field mechanism first, then ask whether generation adds independent value. Extra samples or parameters alone cannot substantiate novelty.

Compete against shared-encoder HistoGPA or an appropriate recent whole-field model, STFlow/GenAR, and a fixed program version. Cheap mechanism controls include ridge, within/context random-slope shrinkage, Poisson/NB/count targets, fixed scalar or directional mixing, stacking/gating with identical OOF information, full/zero/same-rank random protection, same-support weighting, and applicable PCGrad/GMP. If orthogonal coordinate selection is mathematically equivalent to ordinary coordinate-wise stacking, name it as the direct version; a "protection" label creates no new method.

Required evidence: the inner-trained relative-gain rule selects useful coordinates in new patients; complete maps improve; real context-dependent signal survives; prespecified regional molecular use improves. If a simple random-slope or fixed mixture achieves the same gain, it might still be a valuable simple method, but the complex selector explanation must be withdrawn. A gain restricted to a few highly expressed genes or inner-fold scores cannot support a complete-map claim.

## 3. N3: reliable spatial molecular queries of a joint field

### Wide scope, explicit semantics

Take any frozen H&E expression predictor and an error geometry learned independently of calibration. Still output the complete predicted expression map. A query may represent one region's program level, a contrast between regions, or a prespecified regional relation. The first derivable version uses linear Δ_i=a_i^T y from one shared field. Nonlinear enrichment, cell-state definitions, and resolution changes require their own operators and reference validation and are not included for free.

The permissible research-operation family F(X) could cover multiple regions, programs, and references across a whole section under real rules for physical sample size, number, mutual exclusion, and cost. F is the legitimate action space, not a convenient subset selected after results. B06's 24 atoms and one reference were solver restrictions, not the proposed final scope. Main utility was confirmed molecular heterogeneity and error tracing at a fixed total measurement budget, not certified area alone.

For a report S, define W(S,Y), the wrong-claim fraction at fixed directions and thresholds, and choose explicitly between query weights and union of tissue area. Querying several programs in one tissue area cannot count the same tissue area repeatedly and still be called a tissue error rate. Reference measurement belongs in total cost. Freeze programs, thresholds, reference, allowed operations, geometry, and primary risk before calibration.

### Joint-error geometry and calibration

Write e=L_X ξ with cost ||ξ||². L may be learned from training-independent residuals of a frozen predictor, joint references, and low-rank program structure. It is an attack/sensitivity geometry, not automatically a true Gaussian error model. For a wrong-claim set E, I_X(E) is its minimum joint perturbation cost. Shared field constraints capture the cost of co-occurring errors at a specified budget and reuse overlap and shared reference. With homogeneous linear queries and nonnegative thresholds, y=0 may make every query wrong if the full field is reachable; do not claim the construction automatically excludes logically impossible subsets. Requiring non-E claims to remain correct would change the target and require a new monotonicity audit; this proposal did not add that condition.

For a report S define J_η(S)=min_{E: W(E in S)>η}I_X(E), i.e. the cheapest way for its error weight to strictly exceed η. On a calibration patient with observed labels, define T_F=max{J_η(S):S∈F(X), W(S,Y)>η}; no bad report gives T_F=0. Use the standard split-conformal q quantile over independent exchangeable patients' T_F. Deployment chooses only S∈F with J_η(S)>q.

True error is d_iΔ_i≤τ_i, with ties wrong; a bad report has W>η; release requires J>q, so ties at q fail. Freeze η before calibration. Empty S has W=0, no bad report gives T=0, no feasible attack gives J=∞, and q=∞ bars every nonempty release; ∞>∞ is false. Selecting η after looking at the same calibration outcomes loses the fixed-η argument.

On the common event T_F(test)≤q, every released report in the frozen F meets its risk condition, permitting H&E-based utility choice within that F. This uses existing conformal and monotone binary-risk reasoning, not a new universal theorem. Compared with a full-error score, T_F≤I(E_actual); a smaller quantile expands potential feasibility but proves neither optimal utility nor a nonempty report.

### Safe bounds for a large query family

The proposed computational target was full-slide, multi-program combination and calibration tightness, rather than shrinking the estimand to a toy. The initial algorithm was detailed in literature/innovation_root_b08.md.

For calibration, a branch of reports has query union U_B and measured wrong set E_actual. T_B≤I(E_actual∩U_B). Any joint perturbation verified feasible for every relevant wrong-query constraint gives a safe upper bound. A true residual outside the range of low-rank L or a pseudoinverse residual without feasibility does not give one. With no feasible witness, retain ∞. A low-rank plus positive diagonal geometry might help, but its extra scales need training-only fitting and review. Branch using physical/spatial structure and reuse matrix work and feasible witnesses.

At deployment, route A asks whether any perturbation in the radius-q joint cost ball can create excessive errors. Use valid big-M values from that radius for convex feasibility relaxations. A verified relaxation-infeasible status proves J>q; a feasible status means undecided. A radius-truncated objective or ∞ result is not a global numerical lower bound for J. Route B may emit J_lower≤J only from another relaxation/dual covering the global optimum domain. Infinite q, singular unattainable sets, and numerical uncertainty need explicit handling.

With fixed T, geometry, and F, any calibration upper bound U_i≥T_i yields q_U≥q_T. Deployment may directly certify J>q_U by route A, or J_lower>q_U by a legitimate route B. Tightening computational bounds adaptively without changing score or semantics still uses one ordering event; it does not consume a new patient risk budget at every search node.

Strict excess error weight cannot be imposed by an arbitrary epsilon. For equal weights use k=floor(ηn)+1. For audited integer/rational weights use their exact attainable threshold; a generic conservative closed relaxation can use Σw_i z_i≥ηΣw_i at the cost of extra rejection. Replacing the strict condition with ≥ηΣw_i+1e−6 can omit genuinely bad sets and create false infeasibility. NaN, timeout, and ordinary solver unknown are not infeasibility certificates. Register residual tolerances and checkable conservative certificates. Floating solver status is not a theorem.

Convex QP, mixed-integer convex programs, branch-and-bound, and conformal prediction already exist. A contribution would require joint computation specific to spatial-query structure, correct bound directions, and measured tightness and runtime that improve real whole-slide use. Generic query graphs have no promised polynomial exact solver. If bounds stay vacuous or compute costs exceed measurement benefit, this algorithmic route fails; GPU capacity does not change the evidence.

### Strong starting comparisons and truth

UTOPIA/STimage studied uncertainty; TISSUE studied uncertain spatial completion and downstream differences/structure; STFlow modeled a joint field; excursion sets covered regional joint thresholds; 2025 RAC and 2026 AC-RAC/Everywhere-FDP/inverse CRC advanced decision risk control; S2-omics/SpatialFinder selected tissue ROIs. Three B08 literature tables detail their actual boundaries. Their existence raises the comparison standard but is neither project validation nor automatic disqualification.

At matched input, support, risk, and utility compare max/sum; low-rank or shrinkage covariance with full-field calibration; analytic single-relation cost m²/(a^TΣa); native decision calibration; and direct diversity or representative-ROI selection. Keep two factorial axes separate: same geometry with different score/solver, and same score with different geometry. At identical measurement budgets, compare real research benefit, not merely reject-all or a weak independent-marginal baseline.

Image-only region selection can be replayed blindly against an already measured complete field. Such retrospective use supports sampling-strategy assessment, not a claim that new wet-lab measurements occurred. ST measurement needs capture/count/registration error checks. Composition pseudo-labels, model broadcast, and residuals are not automatically state truth.

T_F protects only the declared operational error; the cost ball need not contain the whole true RNA field. Any future update after new RNA measurement needs a frozen complete measurement-policy episode and its own evaluation, or a separate full-field coverage and measurement-noise model. Intersection of the cost ball with observed RNA does not inherit posterior or adaptive coverage. Orthogonal RNA/protein and blinded pathology support different claims when actually available; no clinical utility should be invented.

## 4. Staged evidence and intended figures

| Stage | Required fact | Key control or figure | Failure or change |
|---|---|---|---|
| B09 mathematics and minimal algorithm | N1 common estimand, transferable operators, strict fit boundaries; N3 safe bound directions, joint field, and large-family solver contract. | Mechanism information flow, analytic counterexamples, complexity, small behavior records. | Fix equivalence or invalid guarantee first; passing code does not establish scientific gain. |
| R0 real defect | A problem remains after strong representation/preprocessing; measurement supports its estimand. | Patient maps and N1 wrong transfer; N3 joint errors and utility curve against direct risk controls. | If data error or a simple process explains it, do not expand the mechanism. |
| R1 mechanism falsification | N1 relative-error division transfers; N3 improves confirmed utility at same risk and cost. | Correct-retention versus wrong-repair diagnostic; geometry×score/solver factorial; every failed patient. | If a fixed mix/simple hierarchy or covariance/CRC explains gain, return to that simpler method. |
| R2 multisource development | Which gains survive different centers, tissue, and platform settings. | Paired patient effects, rare region/boundary/low-expression/registration stresses, cost and sample-size curves. | Record applicability; repeated source sections are not new cohorts. |
| R3 frozen confirmation | Final mainline and every rule frozen before independent sources. | Every prespecified endpoint, uncertainty, and failure map. | A method change demotes data to development; retain failure and seek new confirmation. |
| R4 manuscript/reproduction | Every main claim traces to data, output, and figure. | Claim–assumption–experiment–figure–limit map, independent review, environment, license. | Discussion cannot replace missing evidence; public release/submission need separate permission. |

A candidate N1 primary claim needs both complete-expression error and prespecified regional molecular use. N3 needs both patient tail error and confirmed benefit under fixed measurement budget. Endpoint order, effect tolerance, and patient number awaited real data and feasibility evidence and must be fixed before performance is viewed. No arbitrary PCC or combined innovation score was set.

## 5. Next-batch scope as proposed then

The next B09 was to remain within the two selected routes: common-target contract, N1 patient-OOF selector and direct projection, and N3 joint-field queries with exact small cases and provably directed bounds. At most two mechanism versions per route, no extra modules. At execution start, register a 60-minute research/implementation window, ≤5 minutes manual CPU checks, at most four directed CS searches and 12 primary reads if necessary, and ≤15 MiB cache. Raw data, weights, server, and terms were not automatically authorized. Leave precise gaps when budget expires. Generative versions, large query families, and real performance awaited proof that the direct version addressed the bottleneck.

Next audit resources, measurement, and genuine patient splits for R0. H800/RTX PRO 6000 might permit more training evidence, but actual machine use and run budget required checking. Hardware cannot fix too few independent patients, missing molecular information in H&E, or a failed theoretical assumption. The original mandate, frozen A1–A3, B06/B07 results, and negative findings remained intact; this blueprint did not relaunch an old queue.
