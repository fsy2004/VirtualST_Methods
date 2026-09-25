# N3 learning continuation after D056: probability mass across query contracts

2026-09-25. Bounded Astra ultra diagnosis; no new scientific execution, real outcome read or network access. D056, its two versions and all older experiments stay closed. This is one candidate learning change and a solved prerequisite derivation, not a registered next experiment or an established new method.

## Why another compression repair cannot answer the remaining question

D056's final calibration contains a B observation with error (5,5,5). Under either registered margin vector it makes all seven reports bad. With n=24 and alpha=0.05, q is the maximum calibration T. For any frozen deterministic score receiving only the visible type and query contract, this observation forces q >= max_S score(B,S). Strict release therefore rejects every B report. A contributes at most one unit of utility and has half the evaluation mass: overall utility is at most 1/2. The simple risk table, full-support K4 and corrected constrained learner attain this **finite panel/information/calibration ceiling**. It is not a Bayes, population or biological impossibility result.

The K3 bottleneck was imposed by the artificial capacity contract; no actual memory, physical measurement or statistical constraint showed that retaining four residual atoms was infeasible. The fitting data already exposed every support atom in two discrete visible types. A lookup table therefore had essentially the complete relevant conditional error pattern, and there was no unseen image structure or spatial-support combination on which a learned representation had to generalize. The omission-case advantage is a measured inductive/tie-selection effect, not evidence that a patient risk learner needs geometry. Fixing query-contract mismatch was a useful method correction shared by direct ERM, not residual evidence of superiority.

Attack-active mode pruning is standard dominance reduction and does not change this ceiling. Changing ties, adding modes, reusing the panel or further relaxing coherence cannot identify the desired learning gain.

## One candidate change: learn shared conditional error mass by complete-report proper loss

Replace nearest-mode attack distance as the learned report score with a probability measure on the **joint regional residual field**, shared across all legitimate query operators. Learn its conditional mass using patient-balanced report prediction loss. This changes the learned object from support membership to relative frequency of joint failure events. Union-of-modes, conditional empirical distributions and proper scoring rules are inherited statistical devices; no novelty priority is claimed. The only candidate N3-specific improvement is fitting the shared measure to the full budget-valid report events that the downstream policy actually uses.

For fixed mean predictor, gene/scaling and image-only context x, let E_lsg be the four-region residual vector of fitting patient l, section s and gene g. Use the finite empirical family

`P_theta(dE | x,g) = sum_(l,s) w_theta,ls(x) delta_(E_lsg)(dE)`.

Every comparator receives the same full residual dictionary; there is no artificial K3 restriction. A concrete small family is patient-balanced conditional kernel weighting: w is proportional to `1/(L S_l) exp[-theta^T h(x,x_ls)]`, with h consisting only of predeclared H&E-summary distance and support-size distance, scaled inside fitting. The coefficient dimension and bounded parameter set must be frozen before any values are read. The point predictor stays unchanged. Region correspondence is the existing coordinate-defined four-region index, not a claim of anatomical registration between patients. Missing field truth is unknown, not a new atom or a zero error.

For a query contract Q=(A,m,S,weights,eta,support budget), compute its bad-event set B_Q in the joint residual space exactly. The score is `r_theta(x,Q)=1-P_theta(B_Q | x,g)`. Query margins, directions, reference changes and support unions affect B_Q, while the same conditional probability measure supplies all scores. The dictionary and weights must be frozen before calibration. Retain `T_i=max_(Q actually bad for i) r_theta(x_i,Q)` and the native patient quantile with strict release. Probabilities are not substituted for the calibrated threshold.

The proposed learner minimizes

`L(theta) = mean_patient [ mean_(Q in frozen complete budget-valid bank) (r_theta(x,Q)-1{Q is good})^2 ]`.

Within an inner held-out residual patient, exclude that patient's entire residual dictionary and outcomes from fitting/parameter selection. The bank must be generated from image, coordinates, the frozen predictor and a legitimate operation specification, never truth or observed model failures. Report count is not independent sample count. Compare on held-out patients and held-out **operation combinations**, with all underlying features and query descriptions available to every method. Do not manufacture an unseen lookup type or withhold a query descriptor from a baseline. This pass does not authorize expanding R0's query family or selecting a new threshold.

This is a concrete hypothesis: shared residual-event structure may pool scarce patient information across related operations more efficiently than separately learning report risk. It may fail because donor fields do not transfer, the conditional weights are uninformative, or an ordinary risk learner generalizes equally well. Its empirical usefulness and substantive distinction remain unknown.

## Strongest fair comparison and the original objective-mismatch risk

Use the identical dictionary, h, coefficient count/range, patient roles, query bank, evaluation solver and tuning budget for ordinary conditional empirical-distribution fitting by the full-field energy score E||Z-e|| - (1/2)E||Z-Z'|| and for direct optimization of actual calibrated policy utility. Also include a flexible query-risk learner receiving x, margins, directions and the complete support/operator description with a matched parameter/search budget. A lookup/kernel method evaluated on every report is mandatory; a categorical table deliberately unable to process supplied continuous descriptors is not a strong baseline. The direct risk learner must also receive known event-feasibility constraints: for a fixed finite query bank, every joint field induces a good/bad pattern and feasible risk vectors lie in the convex hull of those patterns. Projection onto that same probability polytope is a strong consistency control. Merely repairing an impossible positive-error cycle or inconsistent marginals is therefore insufficient. An unrestricted mixture over pattern cells and a direct risk vector in this polytope have the same representational range; the remaining question is the actual finite-sample estimator and inductive restriction, not a representation-identity claim of impossibility. Uniform full-support empirical risk is the untuned control. An identical implementation of the proposed loss remains correctness checking only.

This proposal does not escape B12 merely by using a proper loss. Smaller Brier error need not maximize calibrated utility. Direct calibrated-utility learning remains the decisive competitor when a valid calibration-and-selection design exists. No finite-q surrogate comparison may be fabricated from three or four patients by changing alpha or counting reports as calibration observations.

## Solved local prerequisite: what proper-risk accuracy can and cannot imply

Let r* be the true conditional probability that each report is good, given the allowed image and query inputs. Its policy is a reference policy, not asserted to be the utility-optimal policy. Suppose the learned and reference scores differ by at most delta for every report of every calibration patient and the test patient. Max over the same actually bad family is 1-Lipschitz, so |T_theta-T*| <= delta. An order statistic is also 1-Lipschitz, hence |q_theta-q*| <= delta, provided both use the same finite calibration rank. Thus each strict release decision agrees whenever `|r*(test,Q)-q*| > 2 delta`. If all release decisions agree, the shared utility/cost/canonical deployment rule selects the same report.

For a family of at most M reports per patient, let epsilon be the population excess Brier risk under equal-patient and uniform-within-family weighting. For a frozen learned score and n independent calibration patients plus one test patient drawn from that same evaluation law, a union bound and Markov's inequality give

`P(any score error > delta) <= (n+1) M epsilon / delta^2`.

Consequently, with utility bounded by Umax and `G=min_(test Q)|r*(test,Q)-q*|`,

`|E U_theta - E U_*| <= Umax [ P(G <= 2 delta) + (n+1) M epsilon/delta^2 ]`, capped by Umax.

Here proper-loss excess equals mean squared error to r* by conditional expectation; calibration/test equality of distribution and complete report truth are assumptions, not observed facts. The bound can be vacuous for a large bank, small patient count, calibration ties or many near-threshold reports. It gives no dominance over a direct risk classifier or direct utility ERM and no superiority over the reference policy. This is a standard stability derivation adapted to the exact max-bad/strict-release contract, not a claimed new theorem. A score common monotone transformation still supplies no gain after recalibration.

The next solvable mathematical dependency is to determine whether this shared probability family has a **testable structural restriction** on new legitimate report combinations that a same-budget direct risk learner does not already obtain from the same inputs, and whether any nonvacuous score-gap/generalization condition is plausible. If not, classify the candidate as ordinary conditional empirical risk and do not launch another favorable toy. That decision concerns this one learning change; it does not close N3.

## What existing real artifacts do and do not permit

The R0 protocol and source schema establish five frozen outer folds. Each has four residual-role patients withheld from the frozen mean predictor's fitting; three tuning patients entered mean refitting and therefore cannot be relabeled as independent residual/calibration observations. Each outer evaluation group has four or five patients. Gene panels/scaling and predictors differ by fold. Pooling cached residuals across folds can expose a target patient's RNA through another fold's mean fitting and changes the predictor/panel; it is not a ready common-model calibration sample.

The source writes four regional observed/predicted means, standardized regional errors, directions/margins and spot-prediction archives for every original role to `data/derived/R0_STNET/run01/fold_<k>.json` and `fold_<k>_spot_predictions.npz`. This was established from `src/r0_readout.py` and the output-writing source only; this pass read no array or real outcome. These frozen outputs could support a separately registered post hoc developmental **learning** comparison without rerunning the old ridge fits or changing old results. Inner leave-one-patient-out selection among the four residual-role patients leaves only three training patients, making estimation fragile. Whole-patient unknowns and unavailable complete fields must stay explicit.

There is no independent final-calibration role. At alpha=0.05 fewer than 19 eligible independent calibration patients force q=infinity under the stated split rule. Therefore the current cache cannot demonstrate a nontrivial guaranteed calibrated-utility improvement for this new learner. It can at most supply a newly registered development assessment of proper-risk/generalization behavior; that is not the final operational estimand. A future operational comparison needs enough calibration and evaluation patients under one frozen predictor/score/query pipeline. No server dependency follows from this requirement.

Disposition: retain one explicit probability-mass learning hypothesis for formal confrontation with the strong conditional-risk baseline. No new method superiority is defensible now. The local next work is the structural-restriction/generalization derivation above and a precise role/input contract; no new toy, data read, refit or source-audit cycle is registered by this document.
