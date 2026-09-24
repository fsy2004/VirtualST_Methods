# N1/N3 minimal method specification v0.1

> Historical English reconstruction of the 2026-09-19 B05/D018 snapshot. It describes direct baselines and computational behavior prototypes, not a frozen final method or a new run.

Associated code: src/n1_relations.py, src/n3_reporting.py, and src/method_contract.py. N1 and N3 served separately selected problems and were not automatically fused. The magnitude of any real defect, cross-patient performance, mechanism gain, real-data calibration, and originality remained unverified.

## Shared estimand and information contract

The observational support is a provenance-traceable spot or atom; the source patient is the outer statistical unit. Y is measured expression or a program value under a specified assay, matched physical scale, and processing rule. It is not error-free biological state. H&E-only deployment receives image features, allowed image context, and physical coordinates, with any whole-target-image access declared by the experiment. Target RNA, its mean, and its derived composition or compartment labels cannot enter the predictor. Register separate fitting boundaries for gene or program choice, expression transform, feature fit, reference, pairs, conditional groups, support decision, region hierarchy, and thresholds; rebuild each applicable contract inside an inner fold. Numerical APIs do not perform those workflows for the caller. Code defaults and artificial-fixture thresholds are neither frozen science endpoints nor tuning opportunities.

audit_contract(contract) requires nonempty records, artifacts, and prediction_artifact. Each record has record_id, source_accession, source_patient, source_group, section_id, identity_evidence, and role. source_group is an audited patient key merged across accessions, never a section-ID substitute for unknown identity. One source patient or section cannot have conflicting mappings. A group cannot span train, selection, calibration, development_test, or sealed_confirmation roles.

Each artifact declares artifact_id, kind, fit_record_ids, dependencies, and inference_inputs. train_fit, selection_fit, and calibration_fit may list only records in the respective role; fixed_rule and external cannot conceal local fitting. Record external-model version and pretraining overlap as verified absent, verified present, or unknown. Reject missing or cyclic dependencies and a predictor that implicitly depends on calibration records. A calibration root must explicitly depend on the actual predictor.

Before fitting, fit_row_groups(contract, artifact_id, row_record_ids) checks that declared fit records match those referenced by actual rows, then returns each row's source_group. Multiple rows may reference one registered section record. The caller still must verify that IDs align with real arrays; assigning compliant IDs to untraceable rows does not establish provenance. Independent B05 review added explicit rejection of common unknown-identity tokens such as NA, N/A, UNK, and ?, and duplicate records for the same accession and section under different record_id values. Several spots may still use one registered record. Cross-accession aliases require primary-source mapping; a string check cannot discover them.

validate_inference_payload(payload) requires image_features and permits only coordinates_um, image_context, record_ids, and section_ids in addition. Unknown keys fail; individual numerical APIs validate shapes. These checks confirm consistency of submitted declarations only. They cannot prove actual patient independence, absence of hidden RNA in image features, physical registration, or clean pretraining. Unknown patient identity remains unknown in the source manifest but cannot enter the current executable fold interface.

The intended flow is source evidence → patient role and fold → training-only transforms and fixed design matrix → N1 predictor → image-only prediction. N3's frozen reporting rule takes predictions; complete patient RNA enters only independent calibration or evaluation loss calculation. Final confirmation stays outside development.

## N1: point prediction and conditional local-relation diagnosis

Given a fixed local and context design matrix X, learn shared point prediction f(X). A within-section pair receives the consistent difference f(X_i)−f(X_j). Evaluate point level and local difference separately. More pairs do not produce more independent patients. This prototype has no separate freely predicted pair output.

fit_patient_ridge(X, y, patient_ids, *, alpha=1, gamma=1, relation=None, moment_strength=0) returns a LinearModel. X is a finite N×D matrix; y is N or N×G; patient IDs cannot be empty or unknown. model.predict(X) takes features of the same dimension only, never y, patient RNA means, or patient labels. Training inputs are copied rather than modified in place.

Set r_pi=y_pi−a−X_pi β and let rbar_p be the within-patient mean residual. For each output, minimize:

mean_p mean_i[(r_pi−rbar_p)^2] + gamma mean_p[rbar_p^2] + alpha ||β||² + eta mean_(p,b,q)[m_pbq²].

Patients have equal weight, as do spots within each patient. gamma=1 recovers patient-balanced ridge; gamma=0 gives within fitting; other nonnegative gamma values are patient-mean anchor objectives. These are known direct baselines. The external linear SEM and shift conditions of anchor methods have not been verified here, so their robustness results cannot be imported. Duplicating the entire empirical distribution of a patient proportionally leaves the objective unchanged; selectively duplicating spots changes it.

Restore the intercept by the training-patient equally weighted convention a=mean_p(ybar_p)−mean_p(Xbar_p)β. The within objective alone does not identify level, so within_level_unidentified=True records that fact; restoration is a global training convention. A False flag does not prove the intercept for a future patient is identified. If rank is deficient, numerical solving yields a minimum-norm solution without adding biological information.

The caller fixes RelationSpec(pairs, section_ids, condition_ids, psi, support_mask, pair_weights=None) in advance. pairs is an M×2 integer index array restricted to the same patient and section. Reject self-pairs, out-of-range pairs, duplicates, and reversed duplicates. psi is M×Q, support_mask must be explicitly Boolean, and weights must be positive and finite. Every retained condition needs support in every input patient and at least two patients overall. Reject zero or noncommon support. Physical locality and truly shared morphological support still need independent evidence.

conditional_relation_moments(residual, patient_ids, relation) returns patient-by-condition keys, pair counts, and m_pbq=weighted_mean[psi_q(i,j)(r_i−r_j)], with weights normalized within each patient-condition group. These diagnostic moments are neither intervals nor true cell state. Pair orientation must be fixed in the protocol. Reversing a pair and an antisymmetric psi such as X_i−X_j preserves the moment; psi=1 depends on orientation and is not a direction-free physical relation.

The specific claimed innovation of a fixed conditional-moment penalty was rejected in this round. With fixed X, pairs, psi, and support, a fixed matrix A exists such that m=A(y−Xβ). Appending sqrt(eta/n_m)AX and sqrt(eta/n_m)Ay to least squares yields exactly the penalty above. It is a generalized quadratic direct baseline, not a new objective. N1's local-relation problem remains open. All-pair separable squared loss likewise reduces to centered MSE, as analyzed in [PADRE](https://wenhao-gao.github.io/assets/publications/2021_PADRE_JCIM/paper.pdf).

A patient-mean anchor cannot detect a patient-varying slope when positive and negative X are balanced. A simple observed X×C interaction solves one artificial slope example. These are counterexample routes, not evidence of clinical necessity. A new mechanism would need to beat within, context, and direct robust learning at matched information and capacity. See the [N1 source transfer table](../literature/theory_n1_b04.md).

## N3: regional effect reports for complete patients

One call handles one patient and one prespecified scalar expression or program. Atomic supports must not overlap and have positive finite area w_a. For region R, measured μ(R)=Σ_a(w_aY_a)/Σ_a w_a. A comparison c=(A,B) has effect Δ_c=μ(A)−μ(B), with A and B disjoint. Changing support or scale changes the estimand.

Region(region_id, atom_ids, parent_id=None) and Comparison(comparison_id,target_id,reference_id) describe explicit support and reference. The region hierarchy must be truly nested: a child's support is strictly contained in its parent's, and unrelated nodes cannot overlap. Duplicate comparisons, including renamed or reversed copies, are rejected.

ReportPolicy(policy_id, ordered_comparison_ids, min_abs_predicted_effect=0, reject_all=False, max_region_area=None) freezes comparison order, effect-score threshold, and optional area ceiling; None explicitly means no ceiling. Only area is constrained. This implementation has no coordinate, physical diameter, shape, connectivity, registration, or rare-region constraint, so area cannot be equated to diameter or called complete resolution control.

generate_report(predicted_values, atom_areas, regions, comparisons, policy, *, tau, area_unit) does not receive measured expression. It uses area-weighted regional predictions. A comparison is eligible only when abs(predicted_delta)>max(tau, threshold), with equality rejected. Predicted magnitude is a simple selection score, not a calibrated probability.

The fixed greedy order keeps compatible, nonoverlapping distinct nodes. Exactly shared target or reference nodes may be reused, but parent and child nodes cannot coexist. The area limit applies to both target and reference. A merged region recomputes its own effect from its own support and explicit reference; a child's true value is not copied upward. This is a fixed-comparison, rejection, and coarsening baseline, not an optimally learned region merger.

evaluate_report(report, true_values) alone reads the complete measured field at the same atomic support. A direction d∈{−1,+1} asserts dΔ>tau for tau≥0. Error is d measured_delta≤tau, including a same-direction effect below threshold or a tie. The code does not model measurement noise in that reference or equate reference error with biological error.

For each patient, FDP=false_claims/max(1,n_claims); empty-report FDP is 0. Report target-area union, union of target plus reference support, target area divided by complete support, maximum target-region area, and target-area-weighted mean region area. Count a shared reference once. Zero area utility for an empty report does not show biological usefulness; these summaries also do not establish full spatial resolution.

Multiple genes or programs need a prespecified joint whole-patient report and loss, or separate risk families with explicit multiplicity. Each program, section, or spot cannot become an independent calibration patient. The API at this version accepts one scalar and does not merge programs.

## Direct N3 LTT and scope of its guarantee

calibrate_ltt(losses, *, patient_ids, strategy_ids, preregistered_strategy_ids, strategy_rank, alpha, delta, patients_iid, policies_fixed_before_calibration, calibration_disjoint_from_training) takes a complete K×M matrix. Each row is one independent source patient; each column is a strategy frozen before calibration; all values are patient losses in [0,1]. Missing entries or removed failing strategies are forbidden. Strategy IDs and ranking must exactly match preregistration.

For H_j:R_j>alpha, where R_j=E_new_patient[FDP_j], use the conservative Hoeffding p-value p_j=exp(-2K max(alpha−mean_patient_loss_j,0)^2). Test every M column against the Bonferroni threshold delta/M, comparing log values in code. Return every passing strategy and the first in the fixed rank, or selected_strategy_id=None if none passes.

Conditional on independent training and fixed strategies, if calibration and future patients are iid, losses are bounded, and the estimand is fixed, then with probability at least 1−delta over calibration sampling, every returned strategy has future-patient expected FDP≤alpha. A prespecified ranking may choose among them. This is not an FDP cap for every patient, a spotwise interval, or a guarantee under arbitrary source shift or conditional distributions. Within-patient spots may depend on one another because the full patient loss is the calibration unit. See [LTT](https://arxiv.org/html/2110.01052v5).

The three Boolean inputs assert assumptions but cannot establish iid sampling or independent fitting. Source, role, and data-use audits must support them. Changing the target distribution or reconstructing strategies adaptively with calibration labels invalidates a direct appeal to this guarantee.

If no strategy passes, analytical reject-all has FDP 0 and utility 0; it is not a calibrated discovery. Even a fixed reject-all column with all observed losses zero remains subject to the complete family test. In the artificial K=8, alpha=.1, delta=.05, M=1, all-zero case, p≈.852 and the conservative test cannot certify. That is a limitation of this implementation, not a universal patient-count lower bound.

This is a transparent project implementation of the Hoeffding–Bonferroni direct baseline, not a reproduction of a tighter LTT HB implementation or its published results. HCP, SCIP, and 2026 nonmonotone CRC were not implemented. A weak outcome from this conservative baseline cannot establish that a novel N3 mechanism is needed. See the [N3 transfer and assumptions table](../literature/theory_n3_b04.md).

## Comparator and failure ledger

| Object | Executable direct baselines at B05 | Fair comparators still needed | Stop or narrow when |
|---|---|---|---|
| N1 local relations | Patient-balanced ridge, within, mean anchor, explicit context design, fixed conditional-moment quadratic objective. | Within-between, appropriately matched DRO, PCC, and HistoGPA/CPNN/SEAL where resources and information permit. | Strong representation or simple context explains the gain, or only level improves; withdraw the corresponding new-mechanism claim. |
| N3 spatial reporting | Fixed comparisons, coarsening, threshold rejection, area ceiling, Hoeffding–Bonferroni LTT. | Same-scale fixed coarse regions, sharper native risk control, suitable HCP/SCIP, and later task-specific mechanisms. | Simpler reporting suffices at matched risk, information, search, and scale, or only reject-all has utility zero; stop expanding the complex reporting layer. |

Coarsening changes both the target region and its measured truth and must be matched to a baseline that starts at the same coarse scale. Parent success cannot be filled into children, and matching maximum area alone does not match resolution. Keep risk, utility, and rare-region failure by scale instead of inventing one overall score.

Computational acceptance established input boundaries, known algebra, and implementation consistency only: N1 pair identities, anchor blind spot, augmented objective, and orientation; N3 strict effect threshold, union area, nested nonduplication, nonmonotone FDP, and strategy multiplicity; and shared declaration/role checks. Real-patient defects, gains, stability, useful reports, pretraining contamination sensitivity, and independent confirmation had not been run. A later real protocol must prespecify cohort, fitting budget, opportunities, falsification, and stop criteria.