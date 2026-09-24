# B12 identity gate: reject the within-field surrogate; retain a bounded correction

2026-09-24. Preimplementation mathematical audit, not a real-data result. Recovery: complete `USER_RESEARCH_PROMPT.md` and `PLAN.md`; current `STATE.md`, D034-D038, `B12_DESIGN_ENTRY.md`, B08 N3 evidence, and the exact-oracle contract. Ownership is this report and `literature/search_b12_identity.jsonl` only.

## Decision

**Reject unchanged B12 as the next learning mechanism.** Its within-field hinge can prefer a metric that loses 19 of 20 correct releases after independent calibration, even with full rank, identical determinant/conditioning, exact scores, identical information and cost, and no distribution shift. Implement only the small falsification receipt and the single cross-patient correction below before considering a larger comparison.

This is **not** a theorem that task-specific metric learning cannot help. Whitening equivalence identifies the computation; a shared metric family identifies the available policies. Neither proves equivalence of learning algorithms or rules out better generalization by a different selector. The rejection concerns the proposed surrogate's unsubstantiated connection to the actual calibrated utility, together with an exact contrary example. N3 remains selected.

## Exact identities and their limits

Let A contain sign-adjusted attack rows in the original field coordinates. With M positive definite,

\[
 I_M(E)=\inf_{A_Ee\ge m_E}e^TMe,
 \qquad J_M(S)=\min_{E\subseteq S:w(E)>\eta w(S)}I_M(E),
 \qquad T_M=\max_{S\text{ actually bad}}J_M(S).
\]

The empty maximum is zero; infeasible attacks have infinite cost. The calibration order is k=ceil((n+1)(1-alpha)), with an infinite threshold when k>n; release requires **J>q**, including ties.

1. **Whitening:** z=M^(1/2)e gives the existing Euclidean QP with rows A M^(-1/2). Its dual is sup over lambda>=0 of `2 m_E'lambda - lambda' A_E M^-1 A_E'lambda`. Thus the metric enters through K=A M^-1 A'. Equal K for every allowed field implies equal I/J/T. A metric change invisible to all these K matrices is unidentifiable for this task. Fixed-bank coincidences can be broader because some constraints never determine a minimum.
2. **Global scale:** for c>0, `(I,J,T,q)_(cM)=c(I,J,T,q)_M`; release and measured utility are identical. Patient-dependent scaling does not share this invariance because calibration pools different fields. With h_s(z)=z/(s+z), the surrogate is scale invariant only when s is scaled too. Fixed-s hinge improvements alone can therefore be artifacts unless scale is fixed.
3. **Coordinates and units:** under an invertible coordinate change e'=Re, use A'=AR^-1 and M'=R^-T M R^-1. Energies are identical. Positive rescaling of a constraint row and its margin also changes nothing. Changing only a matrix while retaining incompatible physical units is not this invariance.
4. **Score relabeling:** a common strictly increasing transform, applied to scores and their order-statistic threshold including infinity, preserves releases. It need not preserve a numerical margin loss. Neither arbitrary rotations of M with fixed physical queries nor report/query duplication is generally invariant.

Full-rank shape learning can genuinely change report orderings. Nevertheless, both B12 and the generic control map the same finite metric family into the same release policies. If the generic selector maximizes the declared inner calibrated utility exactly, its utility **on that same selection criterion** cannot be below B12's. There is no corresponding held-out dominance theorem. A useful distinct selector would need a defensible finite-sample inductive bias and held-out evidence, not a new name for the QP or CRC.

## Rational surrogate-versus-calibration counterexample

Use two coordinates, singleton reports, positive unit weights, eta=1/3, unit correct-report utility, and unit physical support-union cost per field. The two claims share their field's measured support. Prediction is zero. A claim with margin m asserts e_c<m and fails at e_c>=m. Every field has one false and one true claim:

| Field type | Coordinate | Margins | Observed residual | Count in each role |
|---|---:|---|---|---:|
| Common | 1 | (1,2) | (3/2,0) | 19 |
| Rare | 2 | (3,4) | (0,7/2) | 1 |

Give fitting, selection, final calibration and evaluation distinct artificial IDs, each with this fixed composition. These are deterministic mathematical fixtures, not independent patients or empirical coverage evidence. The type-conditioned query rule is frozen and available without the observed residual. Both policies may release the highest-utility passing singleton; no truth is used in deployment selection.

Compare M_A=diag(2,1/2) and M_B=diag(1/2,2). Both have determinant 1 and condition number 4. Original geometry is I; fix s=1 as its smallest positive fitting score, and kappa=1/4. A singleton's score is M_cc m^2. Since only the first report is bad, T is exactly its score.

| Metric | Common (T,J_good) | Rare (T,J_good) | Mean original hinge | Final q | Correct releases |
|---|---|---|---|---|---:|
| A | (2,8) | (9/2,8) | 7/198 | 9/2 | 20/20 |
| B | (1/2,2) | (18,32) | 571/50160 | 18 | 1/20 |

The hinge is `[1/4+h(T)-h(J_good)]_+`. For A its two losses are 1/36 and 71/396; for B they are 0 and 571/2508. Thus B has strictly lower mean loss. At alpha=.05 and n=20, k=20, so q is the maximum calibration T. Strict release produces the table, with **zero bad releases under both metrics**. Both obey the same cost cap. The failure is utility after calibration, not an invalid guarantee or weaker comparator. The generic calibrated-utility selector chooses A.

This example proves selectors can differ, contradicting exact-learning-equivalence claims. It also disproves any universal implication from lower proposed hinge to greater calibrated utility. It does not prove average harm on real residuals or eliminate every potential generalization benefit.

## One correction: cross-patient quantile-aligned margin learning

Replace the field's own T_i in the hinge by q_M estimated from **other fitting fields**, then score useful cost-feasible reports on the separate selection role:

\[
 L_{\rm cross}(M)=\sum_{i\in D_{sel}}\sum_{S\in F_i^{good}(C)}
 u_i(S)[\kappa+h(q_M(D_{fit}))-h(J_{i,M}(S))]_+.
\]

Freeze the utility normalization, report-allocation rule and support-union costs; overlapping alternative reports must not manufacture additive physical utility. Retain the full report family for T. Freeze the selected metric before untouched final calibration. This corrects the mismatch between within-field margins and the cross-field threshold. It neither creates additional calibration patients nor establishes conditional or shifted-distribution validity.

On the fixture, corrected mean loss for A is 71/396, while B is strictly larger; the correction chooses A. That is **repair validation only**, because direct calibrated utility also chooses A. The only further research hypothesis is that positive margins around an independently estimated tail threshold improve held-out utility stability with few fitting fields compared with direct empirical utility selection. That hypothesis remains unproved and may fail when rare errors are absent from fitting data.

The strongest controls are original/shrinkage geometry, exact inner calibrated-utility selection over the identical metrics, the original hinge, and a generic implementation of this exact corrected objective. Give all the same information, split IDs, search candidates, utility, costs, solver and verification rights. The last control must match the corrected selector: agreement demonstrates ordinary objective optimization, not a separate computational contribution.

**Smallest next test:** register the two-metric fixture above, a coordinate-swapped copy, and a homogeneous common-only negative control. Use exact rational arithmetic, two frozen cost caps that respectively admit and exclude the unit-cost report, and no optimizer search. Check scores, losses, q, ties, correct utility and cost directly; five CPU seconds and one MiB suffice as ceilings, not measured resource claims. Stop for any identity or arithmetic failure. If the correction merely matches direct utility, retain direct CRC as the operational baseline and close this repair without the six-regime/nine-metric expansion. Further geometry learning requires a registered, real-patient residual/utility observation showing a reproducible failure of that baseline or a separately justified finite-sample advantage; no more solver cuts are warranted.

## Source boundary

[Weinberger and Saul, JMLR 2009](https://www.jmlr.org/papers/volume10/weinberger09a/weinberger09a.pdf), equations 1-3 and introductory objective discussion, establish Mahalanobis/linear-transform equivalence and supervised margin metric learning. B12's nested attack scores are not literally the LMNN objective. [iCRC v2](https://arxiv.org/html/2510.07750v2), sections 3.1-3.3, supplies generic decision-risk evaluation and independent reassessment after selection; this audit does not extend its guarantee. [ConfTr](https://arxiv.org/abs/2110.09192), author abstract only, already trains with simulated conformalization; full proof not reviewed here. [RAC official record](https://proceedings.mlr.press/v267/kiyani25a.html) and local B08 evidence establish the relevant decision-theoretic control, not a reproduction.

Search budget used: two keyword queries and six primary-source opens, including two targeted repeat opens; four unique primary documents. External research operations are recorded in literature/search_b12_identity.jsonl; the nine local reads/checks are retained separately in work/b12_identity/local_operations.jsonl. No raw data, weights, install, server, model training, or scientific efficacy test was performed by this audit. The mathematical results above are analytic; the lead owns any independent execution receipt.
