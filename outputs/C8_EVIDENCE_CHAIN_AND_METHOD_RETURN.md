# C8: where advantage enters the evidence chain, and the N3 method return

2026-09-25; PLAN 4.5/D064. Decision: the current basic comparative advantage is not established, so return to method revision before full nuisance fitting. The checked implementation and all negative evidence remain reusable. N3 and the user's effect-centered innovation criterion are unchanged.

## Primary-paper comparison

These are author-reported findings from a bounded sample. “Early” describes the inspected presentation, not the authors' discovery chronology. The methods address different tasks and information regimes.

| Study | Early advantage-bearing evidence | What later evidence adds / key boundary |
|---|---|---|
| [TISSUE, formal 2024](https://www.nature.com/articles/s41592-024-02184-y), details in the [updated 2023 preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC10168375/) | Error-related variability and interval calibration (Figs1-2), then lower false discoveries in downstream testing (Fig3). | Later learning/clustering and biological examples add use. Target-tissue measured genes and a scRNA reference differ from H&E-only N3; gene-held-out calibration is not new-patient report validity. Formal main-text details were not fully accessible. |
| [STimage, formal 2026](https://www.nature.com/articles/s41467-026-68487-0) | Fig2 compares ensemble prediction and competing expression methods. | Fig3 adds platform/resolution and protein-marker evidence; downstream outcome associations add applicability. Section-level validation is not automatically independent-patient evidence. |
| [STFlow v1](https://arxiv.org/html/2506.05361v1) | Table1 compares expression prediction with strong alternatives; Table4 examines components. | Later biomarker and efficiency analyses address use/cost. Patient grouping differs across benchmarks; the formal proceedings text was not version-compared. |
| [GHIST, formal 2025](https://www.nature.com/articles/s41592-025-02795-z) | Fig2 checks reconstruction; Fig3 compares spot prediction with competing methods. | Later external cohorts and survival associations extend scope. Single-cell supervision/reference construction and reduced-resolution comparisons require task matching. Fourfold patient grouping and quantitative supplement ablations remain unaudited. |
| [iSCALE, formal 2025](https://www.nature.com/articles/s41592-025-02770-8) | Fig2 compares spatial segmentation; Fig3 tests expression using Xenium. | Fig4 adds another subject. Some early controls use individual captures while iSCALE integrates five: this supports the acquisition/reconstruction workflow, not equal-information architecture isolation. Detailed IHC and some metric-inclusion rules remain unverified. |

The transferable practice is to establish a useful difference on the central task, explain it with discriminating controls, then extend its scope and biological relevance. Downstream examples cannot supply a missing core comparison. These papers do not establish N3's patient-level joint risk/cost advantage or a field-wide absence of it. Full extraction/read logs are in workstreams/method_innovation/C8_EVIDENCE_CHAIN_v001.md/json and coordination/hub/C8_PRIMARY_EVIDENCE_NOTES.md/C8_SOURCE_READ_LOG.json.

## What the current basic test establishes

C7A's ten numerical checks support the implementation. In C7B, the candidate improves supportive artificial utility over fixed lift, but its difference from shrinkage-native controls changes sign across seeds. Moment-Gaussian matches utility/FWER/cost in 8/9 blocks. Thus the intended advantage has not been demonstrated beyond strong controls. This is a reason to revise the method, not proof of equivalence or impossibility.

The fixed seven-report family tests new artificial patients, without a registered disjoint held-out query-pattern bank. A read-only projection of saved scores/thresholds shows that the two-member Q6 report is never released by TIED/Gaussian in supportive/hostile cells; it is released only in NULL. This limits information about the joint-report mechanism. These are release masks, not selected report IDs, and no outcomes were regenerated.

Fair comparison uses the same prespecified valid patient-risk bound and physical-cost regime. Exact equality of realized FWER or consumed cost is unnecessary. Report realized risk uncertainty and cost; more use of an allowed budget can be useful without Pareto dominance. Do not tune alpha using evaluation results or invent retrospective success thresholds.

## Concrete method revision

Return to S3 method revision before any unknown-nuisance/full-learner expansion. Identify a specific joint inadequacy event for which the current score/selector loses useful report decisions beyond strong covariance and shrinkage-native controls. Specify the changed learning or inference step, its predicted decision/utility consequence, and a null or hostile case. A known-law separation is only potential headroom, not a learned or real-data gain. If no decision-relevant separation is available, revise the responsible assumption/objective within N3; do not add parameters to an unproved mechanism. A subsequent small comparison needs a new finite card and prospectively declared query-pattern/patient roles, controls, endpoints and stop rules. No new experiment is registered by C8.

For a selected set S, inspect R(S|X)=P(any report in S inadequate|X), expected adequate-report utility, and the physical union cost together. The current count-then-score policy must not be assumed to extract all useful distributional information. A revised rule must identify the misestimated event and the resulting changed action; equally informed native/Gaussian controls receive the same applicable policy improvements. Generic covariance, proper loss and joint-risk optimization remain inherited tools, not novelty claims.

The prospective basic gate passes only with a reproducible, useful effect against the strongest eligible controls under the common contract and intended patient/query roles. An informative comparison with no effect returns to the method. Insufficient precision or an insensitive report family is uncertain and requires the smallest resolving test. A code defect triggers repair before interpretation. Original real-patient S5 stays open in all cases.

## Execution and limits

Astra ultra performed the three-method primary review; Sol ultra audited frozen C7B; the hub integrated TISSUE/STimage and source cross-checks. C8 used ten total search queries and 24 primary web operations across hub/method scopes, including failed/unproductive accesses. No new source text cache, data download, installation, scientific run or patient outcome was generated. Frozen C7B bytes and prior negative records are unchanged. The first Sol dispatch produced no artifact and was resent once; completion is verified from the final files, not the empty task response. No scientific budget was extended.
