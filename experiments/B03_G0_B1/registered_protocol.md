# Minimal development defect check v0.1 — G0 registered snapshot

> Historical English reconstruction of the protocol executed for B03 G0 from the archived pre-rewrite bytes. This changes the readable file, not the original registered bytes: the archived snapshot and original executed hash remain the G0 provenance. No new G0 run, new G1 run, or retrospective amendment is claimed. The later v0.2 revisions belong to protocols/development_defect_check.md.

Registered 2026-09-18 / B03 / H-B03-3. At registration G0 intake could proceed under the specified data contract, while G1 performance assessment awaited entry conditions. It served Stage 1→2 candidate evaluation, not a new method, final mainline decision, independent confirmation, or clinical study. A1–A3 remained frozen.

## Question, measured target, and smallest evidence

With disjoint patients, training-only fitting, and H&E-only inference, would a transparent image baseline beat a training-derived mean on a prespecified gene set? If so, could it preserve within-patient spatial variation? This inexpensive test addressed part of N1, not A2 state beyond composition, A3 sensitivity sets, or N3 coverage.

The reference was measured counts transformed at each spot by log1p(10000 * count / library_size), with library_size computed from all genes of that source matrix. It is an observation, not latent noise-free expression. Target RNA could be a training label or offline scoring reference only. It could not enter image prediction, target-domain adaptation, test feature generation, or test-patient calibration. A zero-library column is undefined and could not silently become zero.

## G0 one-slide intake, no training

- Use source HER2ST patient B, slide 1. Patient identity follows the authors' naming explanation, not an independently invented filename identity. B1 was chosen for the small payload registered in B02 before project staff read its image or expression. It was neither randomly selected nor representative.
- Before acquisition, fix author commit and tree; paths, roles, bytes, and blobs of all three components; license scope; known local copies; development purpose; and storage location. Download at most 8 MiB, not the full repository or controlled raw sequencing.
- Preserve raw files read-only. Verify byte size, Git blob, and SHA-256 after download; first reuse and verify an existing copy if present. Retain missing or abnormal checks as failures rather than overwriting them with success.
- Parse original headers and types. Require unique gene/spot IDs; finite, nonnegative integer counts; one-to-one pairing between expression IDs and chosen spots; finite original coordinates and pixel columns within image bounds; and real image decoding with dimensions. Determine decimal grid-to-spot ID mapping from source evidence, never by trying transforms and selecting the best match rate.
- Keep unpaired IDs and exclusion reasons. Record upstream spot selection separately from RNA quality control. Small metadata, contract statistics, and necessary logs could enter Git; raw image, count matrix, pathology annotations, and downloaded full paper could not.
- G0 could establish that fixed files were read, which contract checks passed or failed, and whether inputs could be accurately joined. It could not establish complete patient independence, biologically correct alignment, H&E predictability, or algorithm gain. In-bounds coordinates are not proof of registration; a visual overlay could be a separate acceptance step.

## G1 eight-patient development diagnostic, unrun at registration

Candidate source slides were A1/B1/C1/D1/E1/F1/G1/H1, the first section per patient fixed without quality or outcome selection. B1 had been used for G0, so all eight would only be development material. B02 estimated 85,909,285 bytes across three components, requiring an immutable file manifest and local-copy check. The G0 8 MiB ceiling did not carry over. Source patients A–H were outer units; block identity was unknown. Their republication through aggregation did not make an external validation cohort.

Entry required all eight slide contracts, auditable image coordinates and physical scale, determination of whether counts were an originally processed count matrix and of upstream fixed filtering, environment versions, separately registered download/compute limits, and frozen code and configuration before performance inspection. A missing file or patient could not silently trigger replacement or a different panel.

| Component | v0.1 planned rule | Fit and viewing boundary |
|---|---|---|
| Outer | Leave one patient out for eight folds, one section per patient. | An outer result used to change method becomes adaptive development, never final confirmation. |
| Inner | Leave one of seven training patients out in turn; refit all learned steps. | The outer patient cannot affect gene ranking, scaling, hyperparameter, or epoch selection. |
| Target panel | Inside each training boundary require positive counts in at least 10% of training spots, rank genes by patient-equally averaged within-patient log-expression variance, retain 500, tie-break by gene ID. | This cheap diagnostic choice is not biologically optimal. Report fewer than 500 when fewer qualify; never supplement from test data. |
| Label | Fixed per-spot CP10k plus log1p, without cross-patient fitted batch correction. | Test RNA is a reference only. Investigate missing gene columns; unverified missing is not zero. |
| Image | Fixed transparent H&E color and texture descriptors, no external pretraining or additional RNA supervision. | Physical patch size and descriptor list awaited a separate G1 freeze, so performance could not run. No RNA-guided coloring or region filtering. |
| Feature scaling | Patient-equally weighted feature mean and variance. | Fit inside the corresponding training set. |
| M0 | Per-gene mean of training patients with equal patient weight; every test spot gets the same prediction. | No tuning. Mean and panel vary with the training fold. |
| M1 | Multioutput ridge with L2 candidates only 0.1/10/1000. Select by patient-equally weighted inner MAE, breaking ties toward larger L2. | No larger grid, seed choice, network, or composition labels. This is a transparent implementation, not a strong published-method reproduction. |
| M2 | Same M1 structure; within training sections shuffle image-expression pairing at seed 20260918. | Diagnoses pairing dependence. Spatial autocorrelation makes it an invalid randomization significance test and not a spatial-mechanism proof. |

The provisional cost was 8*(7*3+1)=176 ridge fits each for M1 and M2, or 352 total, with no search for M0. Refit panels and scaling in each inner fold. First time one inner run and measure memory without opening outer performance; then register a total limit. If over limit, version a protocol change before running instead of dropping adverse folds. No neural network, GPU, or extra labels were planned. This draft was not itself the compute execution manifest.

## Endpoints, statistics, and decision rules

For each patient and gene, average MAE over spots and then across that fold's training-selected panel. Record paired MAE(M0)−MAE(M1), positive for image gain, and all eight patient values, mean, median, and range. The fold panels may differ; the aggregate evaluates a patient-out training-selection procedure, not one universal 500-gene panel. Show panel union and intersection but do not choose a stable intersection afterward as the new primary endpoint.

For each patient and gene, calculate spot correlation and predicted versus measured spatial variation. A constant true or predicted vector has PCC=NA with counts reported, not zero or exclusion. M0's PCC is undefined, so M0-versus-M1 PCC difference is not the main test. One correlation pooled across all spots cannot demonstrate patient-out spatial recovery.

No multiple-gene significance or global FDR was planned. Eight cross-validation folds are not wholly independent randomized studies; extra seeds do not increase n. Future intervals would need a patient-level inference plan and sensitivity to overlapping training sets, not a spot bootstrap labeled patient uncertainty.

| Outcome pattern | Planned consequence and prohibited inference |
|---|---|
| Identity, coordinate, or hash failure | Stop performance analysis and diagnose data; no method-failure claim. |
| M1 beats M0 MAE in at least 6/8 patients, median paired difference >0, and M2 does not retain equal gain | Only a working gate for strong representations and competitors; 6/8 is not significance, a journal standard, or final success. |
| M2 retains a similar gain | Check mean, stain, source shortcuts, and scoring implementation. Withdraw local-pairing explanation; do not pile on models. |
| M1 unstable or no better than M0 | Only these descriptors plus ridge failed; do not infer no molecular image information or a field-wide defect. Retain the negative result and assess strong representation. |
| MAE improves but spatial structure does not | Narrow to average-level prediction clues; do not claim regional selection or spatial-program discovery. |
| Simple baseline suffices | Find a consequential remaining defect before complex modeling; stopping a new N1 algorithm is allowed. |

"Similar gain" would need a prespecified equivalence or noninferiority tolerance in a later strong test. In this small diagnostic, show differences without claiming equivalence at an unregistered threshold. Label any post hoc subgroup exploratory.

## Questions G0/G1 could not settle

A2 needed composition and state evidence independent of circular target-RNA construction; source stereoscope output was not error-free truth. Some signatures in the source paper were selected from the same cohort, so reuse would be only provenance-labeled exploration. A3 needed verifiable reference and tolerance; N3 enough patient-level calibration; N2 a separation of platform from patient/source confounding. B1 and eight first sections did not automatically provide those. Strong competitors and external patients were absent; any G1 outcome could only guide the next evidence task, not show a new method wins.

Source: [HER2ST original paper](https://www.nature.com/articles/s41467-021-26271-2), Methods sections Pre-processing, Normalization, Single-cell data, and TLS signature. The inventory is in manifests/data_candidates_b02.json and fixed B03 version records. The paper supports biological source provenance, not performance of this new protocol.