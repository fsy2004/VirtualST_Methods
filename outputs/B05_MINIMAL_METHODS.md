# B05: minimal N1/N3 prototypes and the real-data falsification gate

> Historical English reconstruction of the 2026-09-19 D018/D019 result. The rewrite did not rerun tests or models.

Stage 4 gained direct baselines and computational behavior checks, not real-model training, scientific performance, or proof of novelty. User-selected N1/N3 continued, A1–A3 stayed frozen, and no third route was added.

## Findings that changed the method choice

With pairs, conditions, and support fixed, N1's conditional residual-moment penalty is exactly augmented quadratic least squares, and code matched matrix calculation. The concrete claim that this fixed penalty alone was a new algorithm was stopped, while the patient-transfer local-relation question remained. In an artificial balanced-slope example, within and mean anchor could not recover opposing relations, but a simple observable context interaction did; that example cannot establish the need for a complex mechanism. Real data and strong representations would need to reveal a repairable error left by simple context.

N3 became a whole-patient regional effect report: a directionally correct claim below tau is wrong; parent and child regions cannot count simultaneously; a shared reference is counted once in union area; and coarsening recomputes both estimand and measured truth. Fixed greedy reporting, threshold rejection, and Hoeffding–Bonferroni LTT were direct controls. This LTT concerns expected loss for a new iid patient under fixed strategies, not every-patient or arbitrary-shift protection.

Artificial examples showed FDP rising from 0.5 to 1 as a rejection threshold rose from 0 to 0.8. Coarsening reduced FDP in another artificial example while changing target and scale. These were counterexamples, not patient results. Eight artificial all-zero-loss calibration groups were insufficient for this conservative Hoeffding construction, not evidence that all methods fail with eight patients. Sharper LTT/HCP/SCIP and 2026 nonmonotone methods required applicability review and direct comparison; a loose baseline could not manufacture novelty.

## Delivered artifacts and verification

- protocols/method_spec_v0.1.md gave estimands, APIs, information flow, and assumptions.
- src/method_contract.py checked declared source/roles/dependency graph, fitted-row binding, and inference fields.
- src/n1_relations.py implemented patient-balanced ridge, within, mean anchor, conditional relation moments, and quadratic control.
- src/n3_reporting.py implemented regional effects, union utility, and patient LTT.
- experiments/B05_behavior/ retained fixed artificial configuration, two behavior results, test log, and verification. The second run was needed for contract repairs after independent review, not chosen by outcome; first-run contract source snapshot and hash remained.
- protocols/n1_n3_pilot.md documented the real-data draft and unmet entry conditions.
- manifests/resources_b05.json and literature/resources_b05.md documented resource source, version, size, license, and missing fields.

All 67 tests passed: 19 existing, 18 new provenance-contract, 13 N1, and 17 N3. Independent read-only review constructed two actual contract failures: common NA/N/A/UNK/? patient placeholders could pass, and one source section could be duplicated under a new record_id. Five regression subtests first failed, repairs followed, and the suite passed. Duplicate outputs were rejected with earlier hashes unchanged. Tests establish code/declaration consistency, not whether declarations describe true sources or scientific validation.

Recorded replay with existing Python and NumPy, without installation:

    Set-Location 'C:\Users\fsy\Desktop\VirtualST_Methods'
    python -m unittest discover -s tests -v
    python src/run_b05_behavior.py --config experiments/B05_behavior/config.json --output work/b05_behavior_replay.json
    python src/verify_project.py

Use a new output path when one exists; the runner refuses overwrite. Timestamps and duration may vary, while fixed mathematical results should agree. Code/config SHA-256 values accompany behavior runs, and Git attributes preserve current bytes. Data and paper caches were not distributed through Git.

## Why real testing could not start then

[ST-Net Mendeley v5](https://data.mendeley.com/datasets/29ntw7sh4r/5) described 23 patients with repeated sections, mapping at a label level to HEST's 68 sections; original metadata.csv, per-file sizes, and physical scale still needed verification. HER2ST two sections for each of eight patients represented 162,467,399 additional bytes as a cost scenario, not selected or authorized acquisition.

A [fixed Phikon version](https://huggingface.co/owkin/phikon/tree/057cc0295895c2df3dd7681a89680da6015cbefe) offered one 345,579,424-byte weight format. The model card and linked license specified Owkin noncommercial/nonprofit institutional terms, which could not be replaced by a third-party library's Apache license. No weights were fetched and no terms accepted. Patient overlap in pretraining was unknown. SEAL additionally depended on a base encoder; its vision-head size was not total cost.

N1 regime B, with another section of the same test patient visible, is a declared diagnostic information budget. The strict independent-role contract did not implement it; a separate explicit diagnostic interface was needed, never a fake new patient ID. N3's usable K is not total cohort size; cross-fitted losses from different predictors cannot be fed directly into this version's LTT for one fixed predictor.

The next B06 proposal was to close ST-Net original inventory, geometry, and legal representation, then freeze real panel, pairs, regions, tau, and per-fold budget. A costed HER2ST alternative would be examined if preferred source failed. PLAN then set a 30-minute metadata limit with two searches and eight reads. Acquisition, terms, and installation required one concrete list before action. The final paper mainline remained the user's choice, while the two selected questions could continue without another direction decision.

Resource search used three keywords and 11 direct reads, 14 operations. Cumulative totals were 97 keyword queries and 363 operations, including failed accesses, metadata, and raw component reads; they were not 363 papers or independent searches. The registry still held 77 families. No literature saturation or independent reproduction was claimed. Official journal guidance was the September 18 check subject to B04 access limits, without a fresh complete audit.