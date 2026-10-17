# Root native scoring contract / initial proposal and completed implementation

D222 status: implemented and constructed-checked; see native_scoring_source_v001.json
and native_execution_source_intake_v001.json. The following D219 proposal preserves
its original interface and historical startup state.

2026-10-17 / D219 INITIAL: Root had NOT written or tested the proposed scorer. This was an
early interface supplied to METHODV012 and preserved at actual HUB008 transfer.
New root-owned targets: src/virtualst/he_st_native_scoring_v001.py and
tests/he_st_native_scoring_v001/. Pure NumPy64, no I/O/models/fitting.

Proposed public calls:

    score_case(case_id, Y, M, predictions_by_arm, *, support_ids, gene_ids,
               source_key, expected_arms, neighbor_pairs=None) -> JSON dict
    aggregate_scores(case_scores, *, candidate_arm, primary_arm,
                     expected_case_ids, expected_arms,
                     target_percent=30., minimum_percent=20.) -> JSON dict

Optional H-only make_neighbor_pairs(centers_xy, window_side, radius_factor=1.5,
max_pairs=finite) returns unique canonical i<j edges from fixed geometry only.
Freeze this graph in the card before outcomes. Validate arrays/IDs/order and
identity hashes. Y float64 nonnegative on observed M bool; NaN exactly off M.
Clean with where BEFORE arithmetic. Predictions for every expected arm must be
float64 finite/nonnegative across all entries, even unobserved entries.

Per arm/case: raw observed-entry MSE and MAE; exact SSE partition into
sum_row(q*rbar**2) + sum_observed((r-rbar)**2), q observed genes in each row.
This is a mask-dependent algebraic decomposition, not biological allocation truth.
Observed panel-mass MSE uses active rows and labels partial panels. Spatial
difference errors use the H-only edges and genes observed at both ends; no valid
edge returns None/status, not zero. Preserve every arm/case/adverse result.

Aggregate validates exact expected cases/arms, no duplicates or dropping. Primary
R=mean_case[100*(1-MSEcandidate/MSEprimary)]. Target>=30; useful20<R<30;
R<=20 below minimum. No hard3of4 rule or strongest-control primary veto. MeanMSE
ratio remains descriptive separate from mean case-relative R. Reference0 with
candidate0 gives0; reference0/candidate>0 makes R undefined and cannot pass by
dropping that case. Wins/median/spread are descriptive, no population p-values.

Root independent verifier will use sealed predictions/truth plus config/source/
ordering pins. Original held count files are opened once by the runner after ALL
five fit seals and ALL20 H-only prediction seals, shared across arms; verifier
uses saved scored truth rather than decoding original held files a second time.
Constructed literal checks and one stub-output roundtrip suffice for this source
stage; no artificial learning campaign, biological intake or real release.
