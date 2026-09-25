# VirtualST_Methods

This project studies methods for predicting spatial gene expression from H&E or other histology images, with spot-level prediction as the central case. The aim is a new algorithm or a substantial methodological improvement that can support meaningful spatial molecular research. Nature Methods is a design target, not an achieved grade or publication promise. The full mandate is in USER_RESEARCH_PROMPT.md.

## Current route

As of 2026-09-25, the user has chosen N3, reliable spatial molecular queries, for deeper work. N1 is a backup; the earlier A1–A3 prototypes remain frozen in their original location. D034 authorizes an English editorial reconstruction of active research records, Chinese conversation, continued minimal algorithm tests, and public-source data preparation. PLAN.md and STATE.md give the live task and its limits.

The [D056 method comparison](outputs/N3_METHOD_REVISION_RESULTS.md) is complete: report-coherent compression and one query-contract-conditioned correction were evaluated against eight controls on four fixed artificial cases. The correction resolves a specified transfer failure and reaches this panel's deterministic utility ceiling, but simple report-risk lookup and full-support scoring match it. Independent exact reconstruction matched27,412 fields. D057 continues diagnosis of a substantive shared-structure learning difference; the artificial panel and old studies remain closed, and no server dependency is established.

B09 built exact small-instance and verified V1/V2 certificate tools. A direct OSQP baseline with warm starts, shared factorization, caching, and exact witness checks removed an apparent antipodal advantage. B10's restricted one-shared-scalar frontier computed exact J and T in its stated geometry, including the heteroscedastic J=9/4 and single-report T=3 examples; six new behavior checks and four oracle fixtures passed. In a fixed 99-report artificial run, the candidate and cached direct baseline each released 52/99, and the candidate took longer in that single run. These are mathematical and computational observations, not patient-level effectiveness, scalable whole-slide performance, or novelty.

B11's general correlated completion bound and ancestor-dual revision preserved checked safety but failed the net-gain gate. B12 then falsified its within-field geometry-learning hinge; the sole correction matched direct utility and was closed. No candidate has demonstrated scientific superiority.

The [R0 patient-held-out study](outputs/R0_DESCRIPTIVE_RESULTS.md) is complete: 67 eligible sections, 23 author-reported patient groups and 30,187 paired spots, with verified local Kaiko features and 40 ridge fits. Patient-mean contrast MAE improved over the mean control, but the registered descriptive mechanism-entry gate was not met; claims and inversion pairs were sparse and H&E comparisons unavailable. Its three-target matched-pair gate cannot identify off-diagonal query covariance. A single [ordinary amplitude diagnostic](outputs/R0_AMPLITUDE_RESULTS.md) reduced mean MAE from 0.219646 to 0.218327 while increasing wrong claims from eight to 14. These are adaptive development results, not a reliable-query or novel-method gain. Both experiments are closed; PLAN.md and STATE.md govern the next identifiable N3 question. No server requirement is established.

## Recovery and evidence

The [operation-identification entry](outputs/N3_OPERATION_IDENTIFICATION.md) is closed: covariance changed joint scores, but the identical direct method obtained the same effect. The [guarantee audit](outputs/N3_GUARANTEE_AUDIT.md) confirms uncertainty/downstream precedents while leaving a distinct useful N3 contribution unknown. The [UTOPIA correspondence check](outputs/N3_UTOPIA_CORRESPONDENCE.md) reproduces a current-source tied-null artificial counterexample without establishing patient harm or N3 novelty. D052-D053 closed source feasibility and both outer ZIP directory checks; exact cross-person derivatives remain unidentifiable. The [D054 half-depth audit](outputs/N3_COUNT_THINNING_RESULTS.md) is closed: no opposing directions among 41,496 available pairs, but 9,960 unknown and patient-balanced opposing bounds 0-20.003%; available discordance is 8.303%, all threshold-to-zero. Independent result reconstruction passed. D055 is a historical checkpoint superseded by the user-directed D056 method work and D057 closeout. No prediction refit, old gate replay, calibration or novel-method claim occurred.

The unique research workspace is C:\Users\fsy\Desktop\VirtualST_Methods. Follow AGENTS.md. At a new batch, after compaction or handoff, and before a key decision, read the entire USER_RESEARCH_PROMPT.md, current PLAN.md and STATE.md, D034 plus relevant earlier entries in DECISIONS.md, then the applicable protocols, code, configurations, and outputs. The English prompt is an authorized restatement of the original Chinese requirements; the historical Chinese bytes and original SHA-256 are retained under archive/20260924_pre_english/. manifests/research_prompt.json separately binds the original_source and active_english versions; both are verified. The old HANDOFF_N3.md is continuity context; current PLAN/STATE/D034 take precedence. Write active research evidence in English and communicate with the user in Chinese.

Relevant entry points include protocols/search_protocol.md, literature/search_coverage.md, literature/evidence_map.md, literature/candidates.md, literature/nature_methods_requirements.md, and outputs/. Earlier A1–A3 code and results must not be mixed with current work without a recorded fair comparison.

The matching private repository is [fsy2004/VirtualST_Methods](https://github.com/fsy2004/VirtualST_Methods); check its actual private state before each sync. A private collaboration repository is not the public reproducibility release needed for a paper. Raw data, paper full texts, model weights, credentials, and temporary caches must stay out of Git. Public release requires separate authorization.

## Reproducible local entry points and limits

Run commands from the project root:

    Set-Location 'C:\Users\fsy\Desktop\VirtualST_Methods'
    python src/build_registry.py
    python -m unittest discover -s tests -v
    python src/verify_project.py

build_registry.py composes the registry from retained literature/extractions, metadata_candidates, and title_screening, merging only established identifiers rather than titles or short method names. Its default preserves the registered search cutoff; use --as-of YYYY-MM-DD only after an actual incremental search. Search logs keep the original full URLs. src/search_metadata.py refuses to overwrite a previous run. A dynamic service replay cannot recreate a historical search snapshot.

verify_project.py checks historical material, source hashes, and record structure. It needs the local frozen old files and work/metadata cache, which a Git clone does not contain. Its original-prompt and historical-protocol checks resolve the preserved Chinese source snapshots; the English restatement has a separate identity. Tests check contracts and selected computational behavior, not biological effectiveness.

The B03 fixed-source/HEST crosswalk is manifests/data_candidates_b03.json; it corrects B02's commit/tree mislabel. manifests/her2st_b1_acquisition.json and experiments/B03_G0_B1/ retain B1 registration, hashes, observed results, and protocol snapshot. src/audit_data_contract.py reads without overwriting prior output. Raw B1 inputs live in ignored data/ and are absent from a Git clone; local access does not grant redistribution rights. protocols/development_defect_check.md remains an unrun optional G1 tool, not the default continuation queue.

For historical artificial behavior replay, use unique output names because runners refuse overwriting:

    python src/run_b05_behavior.py --config experiments/B05_behavior/config.json --output work/b05_behavior_replay.json
    python -m src.run_method_behavior --output work/b06_replay_unique
    python -m src.run_feature_behavior --config experiments/B07_behavior/config.json --output work/b07_replay_unique
    python -m src.run_b09_joint_field --output work/b09_replay_unique.json
    python -m src.run_b10_scalar_frontier --output work/b10_replay_unique.json

B05 uses fixed artificial fixtures, with source hashes and before/after repairs in experiments/B05_behavior/; its recorded environment was Python 3.12.5 and NumPy 2.4.6. B06's CPU float64 model behavior used PyTorch 2.6.0+cu124; that did not test CUDA or establish patient effects. The N1 feature/role training entry is src.method_training.fit_n1_sections. B07's artificial NPZ runner checks six N1 modes, N3 geometry and four score families, and save/restore; it begins with already audited features and does not provide raw WSI encoding or complete optimizer interruption recovery. The real-draft preflight is:

    python -m src.run_feature_experiment --config experiments/R0_R1_draft/n1_run.json --preflight

Use n3_run.json for N3. These draft manifests report missing fields and do not authorize training. Resource evidence is in outputs/B07_RESOURCES.md. src/server_preflight.py is read-only and neither installs software nor starts computation. B09 used Python 3.12.5, NumPy 2.4.6, SciPy 1.16.3, and OSQP 1.1.3; its rational certificates apply to the supplied finite values. B10 applies only to its explicitly checked scalar-local matrix structure. Neither runner is a real-patient experiment or a whole-slide speed benchmark.
