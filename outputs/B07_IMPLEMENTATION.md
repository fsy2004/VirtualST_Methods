# B07: matched controls, feature-file entry, and state replay

> Historical English reconstruction of the 2026-09-19 D022 implementation output. This rewrite adds no training, test run, or science conclusion.

For selected N1/N3 mechanisms, code could run from audited feature files, while a real H&E encoder, original-image registration, and scientific freeze remained incomplete. There was no real training, demonstrated method win, novelty proof, or Nature Methods grade.

| Part | Implemented in B07 | Claim boundary |
|---|---|---|
| N1 matched training | Same public network and initialization across conditional, Poisson, NB, product-moment, protected, and joint modes; optional product_protected. Patient-equal weighting, normal point gradients to relation branch in Poisson/NB/joint, active parameter count and extra G NB dispersion parameters. | Transparent native-objective controls, not official virtual-ST competitor reproduction. One artificial run at one learning rate is not adequate tuned comparison. |
| N3 role chain | Disjoint mean-fit, geometry-fit, calibration, evaluation patients; one common mean/geometry and separate calibration of shared-reference, max, sum, full-residual; keep empty episodes; save frozen prediction before reading evaluation RNA. | A per-family marginal guarantee is not a post-calibration family-selection guarantee. Four roles use independent patients. |
| File adapter | Separate feature/RNA NPZ; ordered IDs, bytes/hash, source and roles, complete support, program/reference/contrast transform; reject pickle, path escape, extra label keys, oversized expansion, false array dimensions, and in-memory manifest alteration. | Declarations and hashes cannot establish original image, true patient/scale, RNA truth, or pretraining nonoverlap. |
| Run and restore | Frozen configuration, manifest, source hashes; output to new nonoverwriting directory with failures preserved; step and cooperative wall limits and remaining budget passed to fit; tensor-only safe checkpoint restore; N3 quantile and episode lock restored. | Not mid-training optimizer resume or cross-hardware bitwise determinism. |

An N1 relation-only objective cannot release an untrained level. Full-point-supervision baselines must not inherit the protected model's disconnected-graph point-output restriction. Raw losses across objectives are not a common performance ranking. Protected relation parameters matching the direct conditional version are a computational equivalence to acknowledge; a level head or PCC improvement alone would not prove a new mechanism.

The first N3 version allowed one program and reference, one fixed episode per patient, ≤24 equal-area target atoms, ≤256 candidates, and ≤4096 reference atoms. Limits reject inputs rather than silently truncate and must freeze before calibration labels. GPU cannot solve too few independent patients or oracle complexity.

## Recorded commands and actual artificial acceptance

From project root, with no installation or download:

    python -m src.run_feature_behavior --config experiments/B07_behavior/config.json --output work/b07_replay_unique
    python -m src.run_feature_experiment --config experiments/R0_R1_draft/n1_run.json --preflight
    python -m src.run_feature_experiment --config experiments/R0_R1_draft/n3_run.json --preflight
    python -m unittest discover -s tests -v
    python src/server_preflight.py

The first command accepts only fixed artificial configuration, creates small artificial NPZ, runs six N1 objectives for two steps each and N3 geometry for two, totaling 14 optimizer updates, then saves, safely restores, and predicts without labels. These are not synthetic expression values disguised as human patients. The R0/R1 draft configurations intentionally fail readiness: preflight lists missing items and arrays_read=0; execution refuses scientific fit. Server preflight only reads the environment.

The actual file-based command was python -m src.run_feature_experiment --config <frozen_run.json> --output <new_output_dir>. The JSON schema, NPZ keys, numerical interfaces, and freeze fields are in the [B07 addendum to method_spec_v0.2](../protocols/method_spec_v0.2.md); the replay manifest is an example. Restore N1 via restore_n1(run_directory, mode) and N3 via restore_n3(run_directory), verifying source, snapshot, and checkpoint, plus full calibration metadata for N3. Weights and NPZ remained in ignored work/data directories outside Git.

The final full suite passed 142 tests, 110 old plus 32 new. The first full-suite run retained one failure: Windows monotonic clock was implemented with GetTickCount64 and reported 15.625 ms resolution, so a 1e−12-second test budget might not tick during a tiny fit. A controlled-clock test replaced it, without changing model or scientific budget. Original B06 source and test hashes remained.

Independent review reproduced and closed two interface gaps. String 'false' could be truthy and read labels; a modified in-memory manifest could point to a new feature file while retaining the old manifest hash. Strict Boolean checking and fresh frozen-signature checks at entry rejected both before array reading. Additional defenses checked NPY header sizes; blocked N1 zero-step model publication; protected N3 empty, repeated calibration, and changed predicted-episode cases; and verified full pipeline and snapshot restoration.

Artificial file integration run01 succeeded. After passing the remaining overall wall time into fit, a necessary same-configuration run02 was made, preserving both results and source hashes. All six modes shared public initialization. N3 evaluation labels remained unopened until prediction was saved, and restored full pipeline produced the same prediction signature. Four score families happened to choose the same result on this fixture, so no shared-reference superiority followed. Logs, summaries, provenance, and regression records remain in experiments/B07_behavior/; see [independent review](B07_INDEPENDENT_REVIEW.md).

## Real-study gate

The [resource record](B07_RESOURCES.md) closed an ST-Net source inventory at 273 files and 68 sections from 23 patients, and corrected *_Coords.tsv.gz as tumor annotations while spots_BT*.csv.gz contained spot coordinates. Two sections per patient plus metadata would cost 510,205,571 bytes, a cost scenario rather than selected scientific inclusion. A Phikon weight was 345,579,424 bytes, with entity, purpose, and acceptance eligibility unresolved; nothing was fetched or accepted. Physical scale, registration, and pretraining overlap remained to check; existing HER2ST B1 was not redownloaded.

Once prerequisites closed, R0/R1 would freeze estimand, genes/program/reference/tau, patient roles, and nested tuning, then test real defect and mechanism before scale-up. Fisher NLL under NB mismatch cannot alone decide a mean-relation question. For N3 α=.10, at least nine independent calibration patients are necessary for a finite split quantile, not sufficient for a useful report. There was no final confirmation material or full official-competitor training.

B07 improved reviewable implementation, not paper claims, selected routes, or frozen A1–A3. More interfaces or GPU cannot substitute for real defect evidence.