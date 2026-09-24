# B06/N3: shared-reference decision budget with fixed-atom semantics

**2026-09-19, D020.** This batch proposed one **unvalidated task mechanism**: calibrate the common perturbation cost of a patient's joint error pattern, then report the purity of restricted regions over a fixed atom-level effect. Region labels compress claims about same-direction atoms; they do not change the effect's measurement scale. This was not declared an original result, and generic conformal ranking was not called a new theorem. B05 expected FDP and fixed-report/LTT remained comparators.

## Defect hypothesis and close competitors

A whole-slide or regional report used for subsequent sampling/comparison might contain a concentration of wrong atoms. Average FDP and point-value error need not describe whether **this patient** has a badly erroneous report. This was a real-patient hypothesis, not an established common failure. Multiple atoms share one reference, so a reference bias may flip several contrasts together. Independent treatment or parent-region means may hide decision errors; no field-wide prevalence of this problem was claimed.

The consulted closest work prevents several cheap novelty claims:

- STFlow already models a joint whole-slide expression distribution from H&E. §3.2 uses flow matching and §3.3 a spatial denoiser. Joint generation or spatial covariance alone is not new. The read Methods/evaluation did not establish this exact atom-purity task, a bounded reading conclusion rather than exhaustive absence ([ICML 2025](https://proceedings.mlr.press/v267/huang25t.html), [text](https://arxiv.org/html/2506.05361v1)).
- Excursion sets select joint events that an entire region crosses a threshold; pure regions, joint error control, and maximal area have precedent. Compare excursion selection under the same predictive distribution ([author theory/implementation note](https://davidbolin.github.io/excursions/articles/theory.html)).
- Mortier et al., AISTATS 2026, constrain the node complexity of a hierarchical prediction set (§2.2 node count, §2.3 exchangeable nested-set coverage). Their object is a category set for one case, not simultaneous truth of multiple atoms; class probabilities cannot simply be relabeled tissue purity ([paper](https://proceedings.mlr.press/v300/mortier26a.html)).
- Principato et al. v4 (2026-05-27) use linear aggregation consistency/projection in multivariate conformal, in a family beginning 2024. Henderson et al. CCLE v2 (2025-06-27) use conditional residual covariance to form ellipsoids. Shared-support consistency and covariance calibration are established comparators ([hierarchical CP](https://arxiv.org/html/2411.13479v4), [CCLE](https://arxiv.org/html/2409.18508v2)).
- Patel–Tewari 2026 perform robust predict-then-optimize after function-space conformal. Their §3.2 needs IID functions, Sobolev regularity/known `B(A)`, spectral truncation and compensation; §3.4 regret needs a Lipschitz objective. Discrete ST counts, boundaries, and registration do not automatically meet these. This candidate handles finite actual supports only and borrows no continuous-tissue coverage theorem ([text](https://arxiv.org/html/2602.08215v2)).

## Seven-column transfer

| Source and original object | Conditions | Fit here? | Direct transfer | Target/assumption requiring change | Candidate modification | Testable consequence |
|---|---|---|---|---|---|---|
| STFlow: conditional whole-slide expression distribution | Fixed fitting/image features, count prior, spatial denoising. | Similar input; distribution accuracy, independent patients, and pretraining overlap unknown. | Sample whole expression maps and compute region-event probabilities. | Sample diversity/generative error is not patient-level reliability. | Fixed-atom joint-error score, compared with STFlow sample-based risk under the same report. | If native generation with equal calibration/reporting suffices, stop a new reporting-mechanism claim. |
| Excursion: largest region exceeding `u` everywhere | Given random-field distribution, commonly latent Gaussian/posterior joint probability. | Region-event idea transfers; no verified H&E-conditional posterior. | Whole-region threshold probability on one baseline field. | Permit a fixed small number of atom errors; use shared-reference effects without deployment RNA. | One-dimensional common-reference perturbation budget and partial-purity oracle. | At matched marginals, changing reference-direction coupling should change tail feasibility, not fixed expected FDP. |
| CCLE/hierarchical CP: joint regions under covariance/linear consistency | Exchangeable/IID calibration units; projection/estimation independent or symmetric. | Whole patients can be units; cross-source shift is not automatically covered. | Mahalanobis calibration of whole expression/contrast residual. | Large residuals that retain correct direction need not harm this report use. | Minimum cost of causing the measured error set, without paying for all RNA residual. | Match residual score completely and test retention under equal atom-purity risk. |
| Mortier: finite-node category-set encoding | Class hierarchy, nested sets, exchangeable calibration cases. | Tree compression is relevant; one category is not multiple atom truths. | Compress qualifying atom set by few nodes/fixed visit order. | Parent mean does not imply every leaf is right. | Parent output still expands to original leaf directions and `τ`; wrong area unchanged. | Pre/post compression of the same union has identical error fraction. |
| Functional predict-then-optimize: worst decision within a set | Covered function set, regularity and computable adversary. | Robust-decision idea transfers; continuous-field theorem conditions not met. | Optimize after predictive set on finite measured support. | General maximal-error combinatorics costly; a full residual ball may be vacuous. | Use shared reference plus diagonal geometry to reduce key oracle to piecewise quadratic in one dimension. | Small-case subset enumeration agrees; reject “exactly computable” claims outside equal-area/atom limits. |
| LTT/HCP/SCIP: expected risk, random new-group point coverage, post-selection reports | Distinct unit, exchangeability, p-value, and policy assumptions. | B04 audited each separately; guarantees cannot be merged. | Native baseline for matched object. | New target is tail of atom errors for a patient, not a tighter LTT by naming. | One whole-patient scalar score followed by any H&E-defined report selection within the same eligible error family. | Guarantee event uses independent patients, not more spots to inflate `K`; score differing from baseline needs separate evaluation. |

Draft 1, a low-rank whole-slide residual field with generic ellipsoid adversarial selection, was too close to STFlow, CCLE, and functional robust optimization; `q` may grow with full atom count and generic worst-area selection is combinatorial. It did not advance merely as “joint whole-slide prediction.” Draft 2, the **shared-reference semantic decision budget**, advanced to a small model/exact oracle: one reference induces specific rank-one coupling and only effect-threshold error combinations matter. The full residual score from draft 1 remained a direct falsifier. This was a choice for feasibility and task differentiation, not proof of novelty or superiority.

## Fixed object, risk, and fitting concept

Start with one frozen gene/program, common measurement scale, equal-area nonoverlapping atoms, and one image-prespecified reference. Atom effect is `Δ_i=Y_i−μ_R`. The image predictor gives `Δhat_i`. Fix direction `d_i∈{−1,+1}`; candidate atoms have `m_i=d_i Δhat_i−τ>0` with `τ≥0`; equality is not reported. `Y` is measured expression on matched support, not noiseless cell state.

H&E patch/context features would feed an expression/contrast mean head, atom scale `σ_i>0`, and reference scale `σ_R>0`. Reference mean/scale derive only from reference images and fixed weights. No target RNA at deployment. STFlow or a same-encoder direct head could be the whole-field base; N1 fusion is not automatic. Scales shape decision costs and are not necessarily true standard deviations.

One training route uses out-of-fold predictions on training patients, then a shared-factor probit geometry head. Given `t=σ_R z`, `z~N(0,1)`, error probability is `π_i(t)=Φ((d_i t−m_i)/σ_i)`. The joint patient error-mask likelihood is the one-dimensional integral `E_z product_i π_i(t)^b_i (1−π_i(t))^(1−b_i)`, approximated in log space with prespecified Gauss–Hermite nodes and differentiated. Compare independent probit, diagonal scale, and fixed scale. Gaussian likelihood/quadrature train a score geometry; conformal coverage does not require them as true biological generators, but misspecification may reduce utility. In-fit patient errors must not train a purported generalization geometry, and calibration masks must not refit the head.

The decision target is `P(FDP_atom>η)` for one new patient's reported atoms. Retain old `E[FDP]` separately. Expected FDP of a **fixed** report depends only on marginal error rates; covariance alone cannot improve it. Tail probability `α` is distinct from LTT's calibration-failure `δ`.

## Score, conditional propositions, and safe selection

Let `t` be reference error and `ε_i` atom perturbation, so a candidate true contrast is `Δhat_i+ε_i−t`. For error subset `E`, define

`I_X(E)=min_t { t²/σ_R² + Σ_{i∈E} [m_i−d_i t]_+²/σ_i² }`.

This is the least quadratic **decision-perturbation cost** to make the listed effect claims wrong. It neither constrains other atoms to stay correct nor reproduces exact expression residuals. Measured labels define `E_true={i:d_iΔ_i≤τ}` and calibration score `I_X(E_true)`, with empty-set score zero.

First direct algebra: `I_X` is monotone under set inclusion because adding nonnegative error costs at fixed `t`, then minimizing, cannot reduce the value. A common error added to atom and reference leaves `Δ` unchanged, a property of differences, not a new identifiability theorem.

Second, standard split-conformal ordering: with independent training and a fixed score, `τ`, directions, and candidate-atom rule, let `K` calibration patients and a new patient be exchangeable. Let `q` be the `ceil((K+1)(1−α))`th ordered calibration `I_X(E_true)`, or `+∞` if the index exceeds `K`. Then `P{I_Xnew(E_true,new)≤q}≥1−α`. Probability is marginal over calibration and new-patient sampling, not a PAC statement conditional on each realized calibration set.

For reported atoms `S`, set `k=floor(η|S|)+1`. With equal areas define

`J_X(S,k)=min_t { t²/σ_R² + sum of k smallest([m_i−d_i t]_+²/σ_i², i∈S) }`.

If `J_X(S,k)>q`, no error subset costing ≤`q` can have `k` errors in `S`. Because `I_X(E_true∩S)≤I_X(E_true)`, on the budget event `FDP_atom(S)≤η`. This holds simultaneously for reports chosen using `X` and `q`, giving `P{FDP_atom(S)>η}≤α` and `E[FDP_atom]≤η+(1−η)α`, **not** ≤`η`. At `η=0` it asks for all reported atoms correct and may yield no utility. Empty reports have FDP and utility zero.

Ranking, event containment, and risk decomposition are direct consequences of known tools; the project derives them for this score/report contract rather than claiming new conformal theory. The research question is whether the semantic shared-reference score, trainable geometry, and computable report mechanism address a real use. A missing patient-independence/fixed-policy/measurement/solver condition removes the practical guarantee.

## Exact oracle and restricted implementation

Ordering squared costs is equivalent to ordering `h_i(t)=[m_i−d_i t]_+/σ_i`. Breakpoints are hinge locations `m_i/d_i` and intersections of active linear pieces; unstable quadratic roots are unnecessary. Within each interval, active set and lowest-`k` order are fixed, so total cost is `A t²−2B t+C`, `A>0`; check the projected stationary point `B/A` and finite interval endpoints, then take the minimum.

A naive implementation uses `O(n²)` intervals and `O(n log n)` sorting each, total `O(n³ log n)` and `O(n²)` storage. Polynomial does not mean whole-slide ready. The first version permits **at most 24 candidate report atoms per patient episode, equal area, one fixed reference/program** and explicitly refuses other inputs. A calibration episode must use the same prespecified image/coordinate selection rule as deployment; labels cannot pick an easy 24. This supports restricted-region sampling reports, not all whole-slide spots. A future sweep or safe dual bound needs new implementation and proof.

`Fraction.from_float` can treat input floats as exact rationals for breakpoint, vertex, energy, and `q` comparisons. Ordinary float tolerance is not called certification. Exactness is relative to supplied finite-number semantics, not absence of biological measurement error. Unequal areas would need a weighted-knapsack-like oracle; averaging area into count purity is invalid.

Proposed APIs: `semantic_error_score(margins, directions, atom_scales, reference_scale, error_mask)`, `calibrate_semantic_budget(patient_scores, patient_ids, alpha, declarations)`, `minimum_flip_energy(..., k, equal_atom_areas)`, `select_semantic_reports(fixed_candidates, fixed_order, model_geometry, budget, eta)`. Inference has no `Y`; evaluation expands atoms then reads `Y`. Neural train/inference also separate; deployment returns positive scales and frozen direction without calibration labels.

## Counterexamples, falsifiers, cheap competitors

1. Prediction 10, true value 100, and `τ=1` gives a large expression residual but a still-correct positive directional claim. Semantic error cost should not pay for a direction error here; point accuracy must be separately reported.
2. Two regional atom effects `(3,−1)` at threshold 0 have positive parent mean 1, but a report of both atoms as positive has one error. Compression cannot erase it.
3. Independent and shared-reference-clustered errors can have equal marginal rates and `E[FDP]`, but different `P(FDP>η)`. Analytic possibility is not evidence of real patient coupling.
4. As `σ_R→0`, geometry reduces to independent atom cost `I(E)=Σ m_i²/σ_i²`; opposing common-reference directions should make a simultaneous flip costlier than concatenated marginal worst cases.
5. Misspecified geometry can make `q` large and all reports empty. Difficult patients cannot be discarded or `η` relaxed to manufacture success. At equal target, reference, atom budget, and tuning, compare fixed geometry/direct probit, native residual score, STFlow with same calibration, excursion, and applicable structured CP. Equal performance refutes a substantive gain.

First behavior checks: subset exhaustion for small oracles, inclusion monotonicity, equal-marginal/different-tail examples, compression invariance, strict tie/∞/unknown-patient/unequal-area/size gates. First real falsification: do shared-reference errors reproducibly concentrate in prespecified difficult regions, and does semantic scoring retain more atoms/rare regions under equal tail risk without simply refusing more or choosing easier episodes? Patient count, reference/encoder overlap, and independent calibration limits still follow the original prompt.

### Independent-review simple baselines

Define one-atom minimum flip energy `v_i=m_i²/(σ_i²+σ_R²)`. Monotone patient scores `I_max(E)=max_{i∈E}v_i` (empty zero) and `I_sum(E)=Σ_{i∈E}v_i` need no true-error independence; their `k`-error oracles are respectively the `k`th smallest and the sum of the first `k` values in `S`. They are cheaper and use the same split-conformal ordering. Shared-reference scoring must exceed them at matched object, geometry, patients, candidate domain, and tail risk, not only B05's conservative Hoeffding bound.

Retain the full contrast-residual score `R_X(r)=min_t[t²/σ_R²+Σ_i(r_i+t)²/σ_i²]`, computed by closed form `C−B²/A`. For the same geometry and measured error set `E`, `R_X(r)≥I_X(E)` because reproducing measured residuals is one feasible way to create `E`. Thus `q_sem≤q_res` on the same calibration patients, implying containment of eligible report families **only with the shared oracle**. Fixed-order greedy selection can admit one blocking early candidate, so actual output utility is not guaranteed monotone; containment is neither empirical superiority nor optimizer optimality.

### Implemented code and behavior record

The implementation was `src/n3_semantic_budget.py` with `tests/test_n3_semantic_budget.py`. Its central API example used artificial behavior only:

```python
from fractions import Fraction
from n3_semantic_budget import (
    SemanticGeometry, SemanticCandidate, calibrate_semantic_budget,
    semantic_error_score, select_semantic_reports,
)

# Artificial behavior only: margins come from a frozen predictor's d*Delta_hat-tau,
# not from measured RNA used to choose atoms.
geometry = SemanticGeometry(('a','b'), (1.,1.), (1,1), (1.,1.), 1., (1.,1.))
score = semantic_error_score(geometry.margins, geometry.directions,
    geometry.atom_scales, geometry.reference_scale, [False, False])
budget = calibrate_semantic_budget([score]*9, [f'P{i}' for i in range(9)],
    Fraction(1,10), fixed_before_calibration=True,
    patients_exchangeable=True, calibration_disjoint=True,
    score_family='shared_reference')
result = select_semantic_reports(geometry,
    [SemanticCandidate('AB', ('a','b'))], ('AB',), budget, eta=0.)
```

Budgets carry `score_family` and selectors use its matched oracle. Families are `shared_reference`, `residual_shared_reference`, `marginal_max`, and `marginal_sum`. `semantic_marginal_score(...,mode)` and `marginal_flip_energy(...,k,atom_areas,mode)` return exact `Fraction`s; `full_residual_score(r,scales,reference_scale)` is the residual comparator. These are necessary falsifiers for one candidate, not four claimed new methods.

`minimum_flip_energy(...,k,atom_areas)` returns a `FlipCertificate` with rational energy, reference witness, and atom IDs; record numerator/denominator scientifically, using float only for display, never safety. `select_semantic_reports` retains full atom IDs/directions and rejects duplicated supports, unequal area, mixed-direction compression, and overlapping output. Outer protocol must freeze `τ`, reference, program/preprocessing, and candidate-domain provenance; a geometry array alone is not enough.

`SharedReferenceGeometryHead(in_features,hidden_dim=32,scale_floor=1e-3)` accepts atom/reference features and optional fixed reference weights, then outputs atom/reference scales. `shared_reference_probit_nll` uses fixed Gauss–Hermite nodes; margins and directions must be detached to keep uncertainty fitting from changing candidate selection/effect sign. One likelihood per patient is then averaged equally outside. Infinite/NaN arithmetic errors are explicit. This is a head/inference module, not a completed scientifically trained data adapter.

Testing first failed for absent module, then direct max/sum/residual imports failed until implemented. A frozen-margin boundary initially passed when it should reject, prompting a check. Finally 13 tests passed, including an independent oracle enumerating error subsets and active sets, an exact `1e−30` boundary, unknown patient, infinite `q` for too-small `K`, same marginals/different tail under sharing, backpropagation, and double-precision gradcheck. Final suite time was 1.220 s. One artificial 24-atom oracle visited 301 intervals in about 0.139 s wall (`work/b06_n3/oracle_24_timing.json`): a single behavior timing, not server or whole-slide scaling evidence. There was no real-patient fit, selected scientific winner, or efficacy result.

An independent review then reproduced P1: a string ID container was counted by character as multiple patients, and `N/A`, `UNK`, `unresolved`, `not_audited` could pass. Added regression first failed six subcases; fixing the API to require a list/tuple and use `method_contract.UNKNOWN` applied across patient, atom, candidate, and order IDs. Fourteen tests passed afterward. The bug affected declared calibration size and was repaired, but a nonplaceholder ID still does not prove patient independence. Earlier 13 tests/integrated run01 remain historical pre-fix evidence; final rerun/hash were left to the lead agent.

## Search and implementation boundary

Seven keywords and 16 original-site/source-metadata reads, with two missing bodies, were not systematic search saturation. Six original texts/author notes and four repository metadata responses were cached with hashes in `work/b06_n3`. STFlow/excursions repository APIs did not expose license; reconciliation/FPO APIs identified MIT but LICENSE and pinned commits were not read, so no source reuse was authorized by this audit. The batch's own algorithm source was written transparently; third-party paper PDFs/caches stayed out of Git. Logs and extractions preserve lineage; a 2026 update to a 2024 family was not counted as a new independent study.
